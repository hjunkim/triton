#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl


@dataclass
class DumpSummary:
    output_dir: str
    rank: int
    world_size: int
    device_name: str
    files: list[str]


@triton.jit
def get_tid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %tid.x;
        mov.u32 $1, %tid.y;
        mov.u32 $2, %tid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def get_ntid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %ntid.x;
        mov.u32 $1, %ntid.y;
        mov.u32 $2, %ntid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def get_flat_tid():
    tid_x, tid_y, tid_z = get_tid()
    ntid_x, ntid_y, _ = get_ntid()
    return tid_z * ntid_y * ntid_x + tid_y * ntid_x + tid_x


@triton.jit
def get_flat_bid():
    return (
        tl.program_id(2) * tl.num_programs(1) * tl.num_programs(0)
        + tl.program_id(1) * tl.num_programs(0)
        + tl.program_id(0)
    )


@triton.jit
def sync_threads():
    tl.inline_asm_elementwise(
        "bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def send_signal(addrs, sem: tl.constexpr):
    if sem == "relaxed":
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32   %tmp32_<1>;
                .reg .pred  %p<1>;
                send_signal:
                    atom.global.relaxed.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                    setp.eq.u32 %p0, %tmp32_0, 0;
                    @!%p0 bra send_signal;
            }
            """,
            "=r, l",
            [addrs],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    elif sem == "acq_rel":
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32   %tmp32_<1>;
                .reg .pred  %p<1>;
                send_signal:
                    atom.global.release.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                    setp.eq.u32 %p0, %tmp32_0, 0;
                    @!%p0 bra send_signal;
            }
            """,
            "=r, l",
            [addrs],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    else:
        tl.static_assert(False, "unsupported barrier semaphore")


@triton.jit
def wait_signal(addrs, sem: tl.constexpr):
    if sem == "relaxed":
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32   %tmp32_<1>;
                .reg .pred  %p<1>;
                wait_signal:
                    atom.global.sys.relaxed.cas.b32 %tmp32_0, [$1], 1, 0;
                    setp.eq.u32 %p0, %tmp32_0, 1;
                    @!%p0 bra wait_signal;
            }
            """,
            "=r, l",
            [addrs],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    elif sem == "acq_rel":
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32   %tmp32_<1>;
                .reg .pred  %p<1>;
                wait_signal:
                    atom.global.sys.acquire.cas.b32 %tmp32_0, [$1], 1, 0;
                    setp.eq.u32 %p0, %tmp32_0, 1;
                    @!%p0 bra wait_signal;
            }
            """,
            "=r, l",
            [addrs],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    else:
        tl.static_assert(False, "unsupported barrier semaphore")


@triton.jit
def blockwise_barrier(
    signal_pad_ptrs,
    block_id,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    sem: tl.constexpr,
):
    if block_id is None:
        block_id = get_flat_bid()
    flat_tid = get_flat_tid()
    remote_ranks = tl.arange(0, world_size)
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    remote_signal_pad_addrs = tl.load(signal_pad_ptrs + remote_ranks).to(
        tl.pointer_type(tl.uint32)
    )
    send_addrs = remote_signal_pad_addrs + block_id * world_size + rank
    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(
        tl.pointer_type(tl.uint32)
    )
    wait_addrs = local_signal_pad_addr + block_id * world_size + remote_ranks
    if flat_tid < world_size:
        send_signal(send_addrs, sem)
        wait_signal(wait_addrs, sem)


@triton.jit
def gemm_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + (k0 + offs_k)[None, :] * stride_ak
        b_ptrs = b_ptr + (k0 + offs_k)[:, None] * stride_bk + offs_n[None, :] * stride_bn
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & ((k0 + offs_k)[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=((k0 + offs_k)[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def fused_gemm_allreduce_kernel(
    a_ptr,
    b_ptr,
    buffer_ptrs_dev,
    signal_pad_ptrs_dev,
    out_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_symm_m,
    stride_symm_n,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    valid_tile = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + (k0 + offs_k)[None, :] * stride_ak
        b_ptrs = b_ptr + (k0 + offs_k)[:, None] * stride_bk + offs_n[None, :] * stride_bn
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & ((k0 + offs_k)[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=((k0 + offs_k)[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)

    buffer_ptrs_dev = buffer_ptrs_dev.to(tl.pointer_type(tl.uint64))
    local_base = tl.load(buffer_ptrs_dev + RANK).to(tl.pointer_type(tl.float32))
    local_ptrs = local_base + offs_m[:, None] * stride_symm_m + offs_n[None, :] * stride_symm_n
    tl.store(local_ptrs, acc, mask=valid_tile)

    sync_threads()
    blockwise_barrier(signal_pad_ptrs_dev, None, RANK, WORLD_SIZE, sem="acq_rel")
    sync_threads()

    reduced = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for peer in tl.static_range(WORLD_SIZE):
        peer_base = tl.load(buffer_ptrs_dev + peer).to(tl.pointer_type(tl.float32))
        peer_ptrs = peer_base + offs_m[:, None] * stride_symm_m + offs_n[None, :] * stride_symm_n
        reduced += tl.load(peer_ptrs, mask=valid_tile, other=0.0)

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, reduced, mask=valid_tile)


def dump_kernel_ir(kernel, out_dir: pathlib.Path, prefix: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    for stage in ["ttir", "ttgir", "ptx", "llir"]:
        if stage not in kernel.asm:
            continue
        suffix = ".txt" if stage == "llir" else f".{stage}"
        path = out_dir / f"{prefix}{suffix}"
        path.write_text(kernel.asm[stage])
        files.append(str(path))
    return files


def init_distributed() -> tuple[int, int, torch.device]:
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    return rank, world_size, device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/fused_gemm_allreduce_ir")
    parser.add_argument("--M", type=int, default=128)
    parser.add_argument("--N", type=int, default=128)
    parser.add_argument("--K", type=int, default=128)
    parser.add_argument("--BLOCK_M", type=int, default=32)
    parser.add_argument("--BLOCK_N", type=int, default=32)
    parser.add_argument("--BLOCK_K", type=int, default=32)
    parser.add_argument("--num-warps", type=int, default=4)
    parser.add_argument("--skip-runtime-check", action="store_true")
    args = parser.parse_args()

    rank, world_size, device = init_distributed()
    if world_size < 2:
        raise RuntimeError("Run with torchrun and world_size >= 2")

    torch.manual_seed(1234 + rank)
    M, N, K = args.M, args.N, args.K
    a = torch.randn((M, K), device=device, dtype=torch.float16)
    b = torch.randn((K, N), device=device, dtype=torch.float16)
    gemm_out = torch.empty((M, N), device=device, dtype=torch.float32)
    reduced_out = torch.empty((M, N), device=device, dtype=torch.float32)
    symm_buf = symm_mem.empty((M, N), device=device, dtype=torch.float32)
    hdl = symm_mem.rendezvous(symm_buf, group=dist.group.WORLD)
    hdl.barrier()

    grid = (triton.cdiv(M, args.BLOCK_M) * triton.cdiv(N, args.BLOCK_N), 1, 1)
    common_args = (
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
    )

    gemm_compiled = gemm_kernel.warmup(
        a,
        b,
        gemm_out,
        *common_args,
        gemm_out.stride(0),
        gemm_out.stride(1),
        grid=grid,
        BLOCK_M=args.BLOCK_M,
        BLOCK_N=args.BLOCK_N,
        BLOCK_K=args.BLOCK_K,
        num_warps=args.num_warps,
    )
    fused_compiled = fused_gemm_allreduce_kernel.warmup(
        a,
        b,
        hdl.buffer_ptrs_dev,
        hdl.signal_pad_ptrs_dev,
        reduced_out,
        *common_args,
        symm_buf.stride(0),
        symm_buf.stride(1),
        reduced_out.stride(0),
        reduced_out.stride(1),
        grid=grid,
        BLOCK_M=args.BLOCK_M,
        BLOCK_N=args.BLOCK_N,
        BLOCK_K=args.BLOCK_K,
        RANK=rank,
        WORLD_SIZE=world_size,
        num_warps=args.num_warps,
    )

    out_dir = pathlib.Path(args.output_dir).resolve()
    files: list[str] = []
    if rank == 0:
        files += dump_kernel_ir(gemm_compiled, out_dir / "baseline_gemm", "gemm")
        files += dump_kernel_ir(fused_compiled, out_dir / "fused_gemm_allreduce", "fused_gemm_allreduce")

    if not args.skip_runtime_check:
        gemm_kernel[grid](
            a,
            b,
            gemm_out,
            *common_args,
            gemm_out.stride(0),
            gemm_out.stride(1),
            BLOCK_M=args.BLOCK_M,
            BLOCK_N=args.BLOCK_N,
            BLOCK_K=args.BLOCK_K,
            num_warps=args.num_warps,
        )
        fused_gemm_allreduce_kernel[grid](
            a,
            b,
            hdl.buffer_ptrs_dev,
            hdl.signal_pad_ptrs_dev,
            reduced_out,
            *common_args,
            symm_buf.stride(0),
            symm_buf.stride(1),
            reduced_out.stride(0),
            reduced_out.stride(1),
            BLOCK_M=args.BLOCK_M,
            BLOCK_N=args.BLOCK_N,
            BLOCK_K=args.BLOCK_K,
            RANK=rank,
            WORLD_SIZE=world_size,
            num_warps=args.num_warps,
        )
        torch.cuda.synchronize()
        dist.barrier()

        ref = a.float() @ b.float()
        dist.all_reduce(ref)
        torch.testing.assert_close(reduced_out, ref, atol=1e-2, rtol=1e-2)

    dist.barrier()
    if rank == 0:
        summary = DumpSummary(
            output_dir=str(out_dir),
            rank=rank,
            world_size=world_size,
            device_name=torch.cuda.get_device_name(device),
            files=files,
        )
        (out_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2))
        print(json.dumps(asdict(summary), indent=2))

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
