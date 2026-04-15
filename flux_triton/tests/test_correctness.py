"""
Multi-GPU correctness tests for fused GEMM+ReduceScatter and AllGather+GEMM kernels.

Run with:
    torchrun --nproc_per_node=N python -m pytest flux_triton/tests/test_correctness.py -v

Each test compares the fused kernel output against a PyTorch reference
(torch.matmul in fp32, then reduce_scatter / all_gather, converted to fp16).
The tolerance is 1e-1 to accommodate fp32 atomic-add rounding in the kernel.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist

from flux_triton.comm.symm_mem import init_symm_mem, allocate_buffers
from flux_triton.ops.gemm_rs_op import FusedGemmRS
from flux_triton.ops.ag_gemm_op import FusedAGGemm


# ---------------------------------------------------------------------------
# All test shapes: (M, N, K, tp_size, name)
# ---------------------------------------------------------------------------

TEST_SHAPES = [
    (4096, 4096, 4096, 2, "square_tp2"),
    (4096, 4096, 4096, 4, "square_tp4"),
    (8192, 8192, 8192, 4, "large_tp4"),
    (2048, 4096, 4096, 2, "attn_out_tp2"),
    (2048, 4096, 4096, 4, "attn_out_tp4"),
    (2048, 11008, 4096, 2, "mlp_up_tp2"),
    (2048, 11008, 4096, 4, "mlp_up_tp4"),
    (2048, 4096, 11008, 2, "mlp_down_tp2"),
    (2048, 4096, 11008, 4, "mlp_down_tp4"),
    (1024, 4096, 4096, 2, "decode_tp2"),
    (1024, 4096, 4096, 4, "decode_tp4"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_rank_and_world() -> tuple[int, int]:
    """Read RANK and WORLD_SIZE from the environment (set by torchrun)."""
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, world_size


def _shapes_for_world(world_size: int):
    """Filter TEST_SHAPES to those whose tp_size matches the available world_size."""
    return [s for s in TEST_SHAPES if s[3] == world_size]


def _shape_ids(shapes):
    return [s[4] for s in shapes]


# ---------------------------------------------------------------------------
# TestGemmRS: fused GEMM + ReduceScatter
# ---------------------------------------------------------------------------


class TestGemmRS:
    """
    Compares FusedGemmRS against:
        ref = reduce_scatter(torch.matmul(A.float(), B.float()).half())
    """

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Init distributed process group before each test; destroy after."""
        rank, world_size = _get_rank_and_world()

        # Skip entire class when no GPU or world_size < 2
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        if world_size < 2:
            pytest.skip("Requires multi-GPU (torchrun --nproc_per_node >= 2)")

        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(self.device)

        # Init NCCL + TP group (tp_size == world_size for these tests)
        self.tp_group = init_symm_mem(
            rank=rank,
            world_size=world_size,
            tp_size=world_size,
        )

        yield

        dist.destroy_process_group()

    @pytest.mark.parametrize(
        "M,N,K,tp_size,name",
        [s for s in TEST_SHAPES],
        ids=_shape_ids(TEST_SHAPES),
    )
    def test_gemm_rs(self, M: int, N: int, K: int, tp_size: int, name: str):
        """Fused GEMM+RS output must match the PyTorch reference within 1e-1."""
        if tp_size != self.world_size:
            pytest.skip(
                f"Shape '{name}' needs tp_size={tp_size}, "
                f"but world_size={self.world_size}"
            )

        rank = self.rank
        device = self.device

        # ------------------------------------------------------------------
        # 1. Allocate symmetric-memory buffers
        # ------------------------------------------------------------------
        buffers = allocate_buffers(
            tp_group=self.tp_group,
            M=M,
            N=N,
            K=K,
            tp_size=tp_size,
            device=device,
        )

        # ------------------------------------------------------------------
        # 2. Create input tensors (same seed on every rank for A and B)
        # ------------------------------------------------------------------
        torch.manual_seed(42)
        A = torch.randn(M, K, dtype=torch.float16, device=device)
        B = torch.randn(K, N, dtype=torch.float16, device=device)

        # ------------------------------------------------------------------
        # 3. Fused kernel
        # ------------------------------------------------------------------
        fused_out = FusedGemmRS.apply(A, B, buffers, self.tp_group)
        # fused_out: [M // tp_size, N] fp16

        # ------------------------------------------------------------------
        # 4. PyTorch reference: full GEMM in fp32, then reduce_scatter
        # ------------------------------------------------------------------
        full_ref = torch.matmul(A.float(), B.float())  # [M, N] fp32

        M_shard = M // tp_size
        ref_shard = torch.empty(M_shard, N, dtype=torch.float32, device=device)
        dist.reduce_scatter_tensor(ref_shard, full_ref, group=self.tp_group)
        ref_out = ref_shard.half()  # [M // tp_size, N] fp16

        # ------------------------------------------------------------------
        # 5. Correctness check
        # ------------------------------------------------------------------
        max_diff = (fused_out.float() - ref_out.float()).abs().max().item()
        assert max_diff < 1e-1, (
            f"[rank {rank}] {name}: max_diff={max_diff:.4f} >= 1e-1"
        )


# ---------------------------------------------------------------------------
# TestAGGemm: fused AllGather + GEMM
# ---------------------------------------------------------------------------


class TestAGGemm:
    """
    Compares FusedAGGemm against:
        ref = torch.matmul(all_gather(A_shard), B).half()
    """

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Init distributed process group before each test; destroy after."""
        rank, world_size = _get_rank_and_world()

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        if world_size < 2:
            pytest.skip("Requires multi-GPU (torchrun --nproc_per_node >= 2)")

        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(self.device)

        self.tp_group = init_symm_mem(
            rank=rank,
            world_size=world_size,
            tp_size=world_size,
        )

        yield

        dist.destroy_process_group()

    @pytest.mark.parametrize(
        "M,N,K,tp_size,name",
        [s for s in TEST_SHAPES],
        ids=_shape_ids(TEST_SHAPES),
    )
    def test_ag_gemm(self, M: int, N: int, K: int, tp_size: int, name: str):
        """Fused AG+GEMM output must match the PyTorch reference within 1e-1."""
        if tp_size != self.world_size:
            pytest.skip(
                f"Shape '{name}' needs tp_size={tp_size}, "
                f"but world_size={self.world_size}"
            )

        rank = self.rank
        device = self.device

        M_shard = M // tp_size
        K_shard = K // tp_size

        # ------------------------------------------------------------------
        # 1. Allocate symmetric-memory buffers
        # ------------------------------------------------------------------
        buffers = allocate_buffers(
            tp_group=self.tp_group,
            M=M,
            N=N,
            K=K,
            tp_size=tp_size,
            device=device,
        )

        # ------------------------------------------------------------------
        # 2. Create input tensors
        #    A_shard: unique per rank (seed = 42 + rank)
        #    B: same on every rank (seed = 42)
        # ------------------------------------------------------------------
        torch.manual_seed(42 + rank)
        A_shard = torch.randn(M_shard, K_shard, dtype=torch.float16, device=device)

        torch.manual_seed(42)
        B = torch.randn(K_shard, N, dtype=torch.float16, device=device)

        # ------------------------------------------------------------------
        # 3. Fused kernel
        # ------------------------------------------------------------------
        fused_out = FusedAGGemm.apply(A_shard, B, buffers, self.tp_group)
        # fused_out: [M, N] fp16

        # ------------------------------------------------------------------
        # 4. PyTorch reference: all_gather A shards, cat, matmul
        # ------------------------------------------------------------------
        # Gather all A shards onto every rank
        all_shards = [
            torch.empty_like(A_shard) for _ in range(tp_size)
        ]
        dist.all_gather(all_shards, A_shard, group=self.tp_group)
        A_full = torch.cat(all_shards, dim=0)  # [M, K_shard] fp16

        ref_out = torch.matmul(A_full.float(), B.float()).half()  # [M, N] fp16

        # ------------------------------------------------------------------
        # 5. Correctness check
        # ------------------------------------------------------------------
        max_diff = (fused_out.float() - ref_out.float()).abs().max().item()
        assert max_diff < 1e-1, (
            f"[rank {rank}] {name}: max_diff={max_diff:.4f} >= 1e-1"
        )
