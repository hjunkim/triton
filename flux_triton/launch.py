"""
Entrypoint for FLUX-style GEMM + AllReduce overlap experiments.

Usage:
    torchrun --nproc_per_node=2 flux_triton/launch.py --tp_size 2 --mode correctness
    torchrun --nproc_per_node=4 flux_triton/launch.py --tp_size 4 --mode benchmark
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist

from flux_triton.comm.symm_mem import init_symm_mem, allocate_buffers
from flux_triton.ops.gemm_rs_op import FusedGemmRS
from flux_triton.ops.ag_gemm_op import FusedAGGemm


# ---------------------------------------------------------------------------
# Test shapes for correctness: (M, N, K, name)
# ---------------------------------------------------------------------------

CORRECTNESS_SHAPES = [
    (4096, 4096, 4096, "square"),
    (2048, 4096, 4096, "attn_output_proj"),
    (2048, 11008, 4096, "mlp_up_proj"),
    (2048, 4096, 11008, "mlp_down_proj"),
    (1024, 4096, 4096, "decode"),
]


# ---------------------------------------------------------------------------
# Correctness runner
# ---------------------------------------------------------------------------


def run_correctness(tp_size: int) -> None:
    """Run correctness checks for GEMM+RS and AG+GEMM against torch reference.

    Initialises the TP group, then for each shape in CORRECTNESS_SHAPES
    compares the fused kernel output against a PyTorch reference:

    * GEMM+RS: reduce_scatter(torch.matmul(A.float(), B.float()).half())
    * AG+GEMM: torch.matmul(all_gather(A_shard).float(), B.float()).half()

    Tolerance is 1e-1 to accommodate fp32 atomic-add rounding.
    Prints PASS/FAIL per test and a summary at the end.
    """
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", str(tp_size)))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    tp_group = init_symm_mem(
        rank=rank,
        world_size=world_size,
        tp_size=tp_size,
        master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
        master_port=os.environ.get("MASTER_PORT", "29500"),
    )

    passed = 0
    failed = 0

    for M, N, K, name in CORRECTNESS_SHAPES:
        buffers = allocate_buffers(
            tp_group=tp_group,
            M=M,
            N=N,
            K=K,
            tp_size=tp_size,
            device=device,
        )

        # ----------------------------------------------------------------
        # Test 1: GEMM + ReduceScatter
        # ----------------------------------------------------------------
        torch.manual_seed(42)
        A = torch.randn(M, K, dtype=torch.float16, device=device)
        B = torch.randn(K, N, dtype=torch.float16, device=device)

        fused_rs_out = FusedGemmRS.apply(A, B, buffers, tp_group)

        # Reference: full fp32 matmul then reduce_scatter
        full_ref = torch.matmul(A.float(), B.float())
        M_shard = M // tp_size
        ref_rs_shard = torch.empty(M_shard, N, dtype=torch.float32, device=device)
        dist.reduce_scatter_tensor(ref_rs_shard, full_ref, group=tp_group)
        ref_rs_out = ref_rs_shard.half()

        rs_max_diff = (fused_rs_out.float() - ref_rs_out.float()).abs().max().item()
        rs_ok = rs_max_diff < 1e-1

        if rank == 0:
            status = "PASS" if rs_ok else "FAIL"
            print(
                f"[{status}] GEMM+RS  {name:20s}  "
                f"(M={M}, N={N}, K={K})  max_diff={rs_max_diff:.4f}"
            )

        if rs_ok:
            passed += 1
        else:
            failed += 1

        # ----------------------------------------------------------------
        # Test 2: AllGather + GEMM
        # ----------------------------------------------------------------
        M_shard = M // tp_size
        K_shard = K // tp_size

        torch.manual_seed(42 + rank)
        A_shard = torch.randn(M_shard, K_shard, dtype=torch.float16, device=device)

        torch.manual_seed(42)
        B_ag = torch.randn(K_shard, N, dtype=torch.float16, device=device)

        fused_ag_out = FusedAGGemm.apply(A_shard, B_ag, buffers, tp_group)

        # Reference: all_gather A shards then matmul
        all_shards = [torch.empty_like(A_shard) for _ in range(tp_size)]
        dist.all_gather(all_shards, A_shard, group=tp_group)
        A_full = torch.cat(all_shards, dim=0)
        ref_ag_out = torch.matmul(A_full.float(), B_ag.float()).half()

        ag_max_diff = (fused_ag_out.float() - ref_ag_out.float()).abs().max().item()
        ag_ok = ag_max_diff < 1e-1

        if rank == 0:
            status = "PASS" if ag_ok else "FAIL"
            print(
                f"[{status}] AG+GEMM  {name:20s}  "
                f"(M={M}, N={N}, K={K})  max_diff={ag_max_diff:.4f}"
            )

        if ag_ok:
            passed += 1
        else:
            failed += 1

    if rank == 0:
        total = passed + failed
        print(f"\nSummary: {passed}/{total} tests passed", end="")
        if failed == 0:
            print("  (all PASS)")
        else:
            print(f"  ({failed} FAIL)")

    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def run_benchmark(tp_size: int) -> None:
    """Delegate to flux_triton.bench.benchmark.main."""
    import sys

    # Inject --tp_size so benchmark.main() picks it up from sys.argv.
    sys.argv = [sys.argv[0], "--tp_size", str(tp_size)]

    from flux_triton.bench.benchmark import main as bench_main

    bench_main()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FLUX-style GEMM + AllReduce overlap experiments."
    )
    parser.add_argument(
        "--tp_size",
        type=int,
        default=2,
        choices=[2, 4],
        help="Tensor-parallel group size (default: 2).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="correctness",
        choices=["correctness", "benchmark"],
        help="Experiment mode: correctness or benchmark (default: correctness).",
    )
    args = parser.parse_args()

    # If not launched via torchrun, RANK will be absent or -1.
    rank_env = os.environ.get("RANK", "-1")
    if rank_env == "-1":
        # Re-launch with torch.distributed.run (torchrun equivalent).
        import torch.distributed.run as torchrun

        torchrun.main(
            [
                f"--nproc_per_node={args.tp_size}",
                __file__,
                "--tp_size",
                str(args.tp_size),
                "--mode",
                args.mode,
            ]
        )
        return

    if args.mode == "correctness":
        run_correctness(args.tp_size)
    else:
        run_benchmark(args.tp_size)


if __name__ == "__main__":
    main()
