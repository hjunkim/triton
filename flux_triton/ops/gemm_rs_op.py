"""
Host-side autograd wrapper for the fused GEMM + ReduceScatter kernel.

Usage
-----
    output = FusedGemmRS.apply(A, B, buffers, tp_group)

where
    A        : [M, K] float16
    B        : [K, N] float16
    buffers  : FluxBuffers (from flux_triton.comm.symm_mem.allocate_buffers)
    tp_group : torch.distributed.ProcessGroup (the TP sub-group)

Returns
-------
    output : [M // tp_size, N] float16  — this rank's reduce-scattered shard
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from flux_triton.comm.symm_mem import FluxBuffers, reset_signal_buffer
from flux_triton.kernels.gemm_rs import gemm_rs_kernel

# Fixed kernel tile constants
BLOCK_M = 128
BLOCK_N = 128
BLOCK_K = 64
NUM_STAGES = 3


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


class FusedGemmRS(torch.autograd.Function):
    """Fused GEMM + ReduceScatter via NVLink atomic-add epilogue.

    Forward pass:
        C_shard = ReduceScatter(A @ B)   [M//tp_size, N]  fp16

    Backward pass is not implemented (forward-only kernel for inference /
    custom training loops that handle gradients manually).
    """

    @staticmethod
    def forward(
        ctx,
        A: torch.Tensor,
        B: torch.Tensor,
        buffers: FluxBuffers,
        tp_group: ProcessGroup,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        A : [M, K] float16
        B : [K, N] float16
        buffers : FluxBuffers
        tp_group : ProcessGroup

        Returns
        -------
        [M // tp_size, N] float16 — this rank's RS output shard
        """
        M, K = A.shape
        _, N = B.shape
        tp_size = buffers.tp_size
        local_rank = buffers.local_rank
        M_shard = M // tp_size

        # ------------------------------------------------------------------
        # 1. Zero local RS buffer (atomic adds accumulate into it)
        # ------------------------------------------------------------------
        local_rs: torch.Tensor = buffers.rs_output_hdl.get_buffer(
            local_rank, (M_shard * N,), torch.float32
        )
        local_rs.zero_()

        # ------------------------------------------------------------------
        # 2. Reset signal buffer and barrier so all ranks are synchronised
        # ------------------------------------------------------------------
        reset_signal_buffer(buffers, tp_group)  # zeros signal + barrier internally

        # ------------------------------------------------------------------
        # 3. Compute 1-D grid
        # ------------------------------------------------------------------
        grid = (_cdiv(M, BLOCK_M) * _cdiv(N, BLOCK_N),)

        # ------------------------------------------------------------------
        # 4. Launch kernel
        # ------------------------------------------------------------------
        gemm_rs_kernel[grid](
            A,
            B,
            buffers.rs_buffer_ptrs,
            buffers.signal_buffer_ptrs,
            M, N, K,
            A.stride(0), A.stride(1),
            B.stride(0), B.stride(1),
            local_rank, tp_size,
            rs_stride_row=N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            NUM_STAGES=NUM_STAGES,
        )

        # ------------------------------------------------------------------
        # 5. Wait for all ranks to finish writing into each other's RS buffers
        # ------------------------------------------------------------------
        dist.barrier(group=tp_group)

        # ------------------------------------------------------------------
        # 6. Extract this rank's RS shard and convert to fp16
        # ------------------------------------------------------------------
        rs_output_flat: torch.Tensor = buffers.rs_output_hdl.get_buffer(
            local_rank, (M_shard * N,), torch.float32
        )
        return rs_output_flat.view(M_shard, N).to(torch.float16)

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError("Backward not implemented for FusedGemmRS")
