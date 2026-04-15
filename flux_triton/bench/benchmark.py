"""
3-case benchmark: baseline (GEMM + AllReduce) vs GEMM+RS vs AG+GEMM.

Run via:
    torchrun --nproc_per_node=N flux_triton/bench/benchmark.py [--tp_size 2|4]
"""

from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from flux_triton.comm.symm_mem import init_symm_mem, allocate_buffers
from flux_triton.ops.gemm_rs_op import FusedGemmRS
from flux_triton.ops.ag_gemm_op import FusedAGGemm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WARMUP = 10
ITERS = 100

TEST_SHAPES: List[Tuple[int, int, int, str]] = [
    (4096, 4096, 4096, "square"),
    (8192, 8192, 8192, "large"),
    (2048, 4096, 4096, "attn_output_proj"),
    (2048, 11008, 4096, "mlp_up_proj"),
    (2048, 4096, 11008, "mlp_down_proj"),
    (1024, 4096, 4096, "decode"),
]

# ---------------------------------------------------------------------------
# Timing utilities
# ---------------------------------------------------------------------------


def timed(fn, warmup: int = WARMUP, iters: int = ITERS) -> List[float]:
    """Run *fn* under CUDA event timing and return a list of ms values.

    Parameters
    ----------
    fn:
        Zero-argument callable to benchmark.
    warmup:
        Number of warm-up iterations (not included in results).
    iters:
        Number of timed iterations.

    Returns
    -------
    List[float]
        Per-iteration latency in milliseconds.
    """
    # Warm-up
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    latencies: List[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        latencies.append(start.elapsed_time(end))

    return latencies


def compute_tflops(M: int, N: int, K: int, latency_ms: float) -> float:
    """Compute TFLOPS for a GEMM of shape (M, N, K) at a given latency.

    Formula: 2 * M * N * K / (latency_s) / 1e12
    """
    return 2 * M * N * K / (latency_ms * 1e-3) / 1e12


# ---------------------------------------------------------------------------
# Benchmark cases
# ---------------------------------------------------------------------------


def benchmark_baseline(
    A: torch.Tensor,
    B: torch.Tensor,
    tp_group: ProcessGroup,
) -> List[float]:
    """Unfused baseline: torch.matmul followed by dist.all_reduce."""

    def fn():
        C = torch.matmul(A, B)
        dist.all_reduce(C, group=tp_group)

    return timed(fn)


def benchmark_gemm_rs(
    A: torch.Tensor,
    B: torch.Tensor,
    buffers,
    tp_group: ProcessGroup,
) -> List[float]:
    """Fused GEMM + ReduceScatter via FusedGemmRS.apply."""

    def fn():
        FusedGemmRS.apply(A, B, buffers, tp_group)

    return timed(fn)


def benchmark_ag_gemm(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    buffers,
    tp_group: ProcessGroup,
) -> List[float]:
    """Fused AllGather + GEMM via FusedAGGemm.apply."""

    def fn():
        FusedAGGemm.apply(A_shard, B, buffers, tp_group)

    return timed(fn)


def benchmark_gemm_only(A: torch.Tensor, B: torch.Tensor) -> List[float]:
    """Isolated GEMM (no communication) for overlap ratio calculation."""

    def fn():
        torch.matmul(A, B)

    return timed(fn)


def benchmark_comm_only(
    tensor: torch.Tensor,
    tp_group: ProcessGroup,
) -> List[float]:
    """Isolated AllReduce (no GEMM) for overlap ratio calculation."""

    def fn():
        dist.all_reduce(tensor.clone(), group=tp_group)

    return timed(fn)


# ---------------------------------------------------------------------------
# Overlap ratio
# ---------------------------------------------------------------------------


def overlap_ratio(
    fused_latency_ms: float,
    gemm_only_ms: float,
    comm_only_ms: float,
) -> float:
    """Compute overlap ratio clamped to [0, 1].

    overlap = 1 - (fused - gemm_only) / comm_only
    """
    if comm_only_ms <= 0.0:
        return 0.0
    ratio = 1.0 - (fused_latency_ms - gemm_only_ms) / comm_only_ms
    return max(0.0, min(1.0, ratio))


# ---------------------------------------------------------------------------
# Table formatting
# ---------------------------------------------------------------------------

_COL_WIDTHS = {
    "shape": 22,
    "case": 16,
    "avg_ms": 9,
    "min_ms": 9,
    "max_ms": 9,
    "tflops": 9,
    "overlap": 9,
    "mem_mb": 9,
}

_HEADER = (
    f"{'Shape':<{_COL_WIDTHS['shape']}}"
    f"{'Case':<{_COL_WIDTHS['case']}}"
    f"{'Avg ms':>{_COL_WIDTHS['avg_ms']}}"
    f"{'Min ms':>{_COL_WIDTHS['min_ms']}}"
    f"{'Max ms':>{_COL_WIDTHS['max_ms']}}"
    f"{'TFLOPS':>{_COL_WIDTHS['tflops']}}"
    f"{'Overlap%':>{_COL_WIDTHS['overlap']}}"
    f"{'Mem MB':>{_COL_WIDTHS['mem_mb']}}"
)
_SEP = "-" * len(_HEADER)


def print_header() -> None:
    """Print the benchmark table header."""
    print(_SEP)
    print(_HEADER)
    print(_SEP)


def print_row(
    shape_label: str,
    case_label: str,
    latencies: List[float],
    M: int,
    N: int,
    K: int,
    mem_mb: float,
    overlap_pct: float = float("nan"),
) -> None:
    """Print one result row to stdout.

    Parameters
    ----------
    shape_label:
        Human-readable shape string, e.g. ``"4096x4096x4096 square"``.
    case_label:
        Benchmark variant name, e.g. ``"baseline"``.
    latencies:
        List of per-iteration latency values in ms.
    M, N, K:
        GEMM dimensions used to compute TFLOPS.
    mem_mb:
        Approximate memory footprint of A + B in MB.
    overlap_pct:
        Overlap percentage (0-100) or NaN if not applicable.
    """
    avg_ms = sum(latencies) / len(latencies)
    min_ms = min(latencies)
    max_ms = max(latencies)
    tflops = compute_tflops(M, N, K, avg_ms)

    overlap_str = f"{overlap_pct:>8.1f}" if overlap_pct == overlap_pct else f"{'N/A':>8}"

    print(
        f"{shape_label:<{_COL_WIDTHS['shape']}}"
        f"{case_label:<{_COL_WIDTHS['case']}}"
        f"{avg_ms:>{_COL_WIDTHS['avg_ms']}.3f}"
        f"{min_ms:>{_COL_WIDTHS['min_ms']}.3f}"
        f"{max_ms:>{_COL_WIDTHS['max_ms']}.3f}"
        f"{tflops:>{_COL_WIDTHS['tflops']}.2f}"
        f"{overlap_str}"
        f"{mem_mb:>{_COL_WIDTHS['mem_mb']}.1f}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark baseline vs fused GEMM+RS vs AG+GEMM kernels."
    )
    parser.add_argument(
        "--tp_size",
        type=int,
        default=2,
        choices=[2, 4],
        help="Tensor-parallel group size (default: 2).",
    )
    args = parser.parse_args()

    tp_size: int = args.tp_size

    # Read rank / world_size from environment (set by torchrun).
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", str(tp_size)))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # Initialise process group and TP sub-group.
    tp_group = init_symm_mem(
        rank=rank,
        world_size=world_size,
        tp_size=tp_size,
        master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
        master_port=os.environ.get("MASTER_PORT", "29500"),
    )

    if rank == 0:
        print(f"\nBenchmark: tp_size={tp_size}, world_size={world_size}")
        print_header()

    for M, N, K, label in TEST_SHAPES:
        shape_label = f"{M}x{N}x{K} {label}"

        # Memory footprint of A + B in MB (fp16).
        mem_mb = (M * K + K * N) * 2 / (1024 ** 2)

        # Full A and B matrices (fp16).
        A = torch.randn(M, K, dtype=torch.float16, device=device)
        B = torch.randn(K, N, dtype=torch.float16, device=device)

        # Shard of A for AG+GEMM: each rank holds [M // tp_size, K // tp_size].
        M_shard = M // tp_size
        K_shard = K // tp_size
        A_shard = torch.randn(M_shard, K_shard, dtype=torch.float16, device=device)

        # Allocate symmetric-memory buffers.
        buffers = allocate_buffers(
            tp_group=tp_group,
            M=M,
            N=N,
            K=K,
            tp_size=tp_size,
            device=device,
        )

        # ------------------------------------------------------------------
        # Case 1: Baseline — matmul + AllReduce
        # ------------------------------------------------------------------
        lat_baseline = benchmark_baseline(A, B, tp_group)

        # ------------------------------------------------------------------
        # Case 2: Fused GEMM + ReduceScatter
        # ------------------------------------------------------------------
        lat_gemm_rs = benchmark_gemm_rs(A, B, buffers, tp_group)

        # ------------------------------------------------------------------
        # Case 3: Fused AllGather + GEMM
        # ------------------------------------------------------------------
        lat_ag_gemm = benchmark_ag_gemm(A_shard, B[:K_shard, :], buffers, tp_group)

        # ------------------------------------------------------------------
        # Isolated measurements for overlap ratio
        # ------------------------------------------------------------------
        lat_gemm_only = benchmark_gemm_only(A, B)
        comm_tensor = torch.randn(M, N, dtype=torch.float16, device=device)
        lat_comm_only = benchmark_comm_only(comm_tensor, tp_group)

        gemm_avg = sum(lat_gemm_only) / len(lat_gemm_only)
        comm_avg = sum(lat_comm_only) / len(lat_comm_only)

        overlap_rs = overlap_ratio(
            sum(lat_gemm_rs) / len(lat_gemm_rs), gemm_avg, comm_avg
        ) * 100.0
        overlap_ag = overlap_ratio(
            sum(lat_ag_gemm) / len(lat_ag_gemm), gemm_avg, comm_avg
        ) * 100.0

        if rank == 0:
            import math

            print_row(shape_label, "baseline", lat_baseline, M, N, K, mem_mb)
            print_row(shape_label, "gemm+rs", lat_gemm_rs, M, N, K, mem_mb, overlap_rs)
            print_row(shape_label, "ag+gemm", lat_ag_gemm, M, N, K, mem_mb, overlap_ag)
            print(_SEP)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
