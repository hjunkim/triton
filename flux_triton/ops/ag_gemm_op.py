"""
Host-side autograd wrapper for the fused AllGather + GEMM kernel.

Usage
-----
    output = FusedAGGemm.apply(A_shard, B, buffers, tp_group)

where
    A_shard  : [M_shard, K_shard] float16  — this rank's activation shard
    B        : [K_shard, N] float16         — local weight shard
    buffers  : FluxBuffers (from flux_triton.comm.symm_mem.allocate_buffers)
    tp_group : torch.distributed.ProcessGroup (the TP sub-group)

Returns
-------
    output : [M, N] float16  — full GEMM output (after all-gather of A)
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from flux_triton.comm.symm_mem import FluxBuffers, reset_signal_buffer
from flux_triton.kernels.ag_gemm import ag_gemm_kernel
from flux_triton.kernels.utils import compute_num_tiles

# Fixed kernel tile constants
BLOCK_M = 128
BLOCK_N = 128
BLOCK_K = 64
NUM_STAGES = 3


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


class FusedAGGemm(torch.autograd.Function):
    """Fused AllGather + GEMM.

    Forward pass:
        C = AG(A_shard) @ B   [M, N]  fp16

    Backward pass is not implemented (forward-only kernel).
    """

    @staticmethod
    def forward(
        ctx,
        A_shard: torch.Tensor,
        B: torch.Tensor,
        buffers: FluxBuffers,
        tp_group: ProcessGroup,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        A_shard  : [M_shard, K_shard] float16
        B        : [K_shard, N] float16
        buffers  : FluxBuffers
        tp_group : ProcessGroup

        Returns
        -------
        [M, N] float16
        """
        M_shard, K_shard = A_shard.shape
        _, N = B.shape
        tp_size = buffers.tp_size
        local_rank = buffers.local_rank
        M = M_shard * tp_size

        # ------------------------------------------------------------------
        # 1. Reset signal buffer (zeros local signal + barrier)
        # ------------------------------------------------------------------
        reset_signal_buffer(buffers, tp_group)

        # ------------------------------------------------------------------
        # 2. Write local A shard to every peer's AG buffer at this rank's slot
        # ------------------------------------------------------------------
        shard_numel = A_shard.numel()
        a_flat = A_shard.flatten()

        for dst in range(tp_size):
            dst_ag_buf: torch.Tensor = buffers.ag_input_hdl.get_buffer(
                dst, (M * K_shard,), torch.float16
            )
            dst_ag_buf[
                local_rank * shard_numel : (local_rank + 1) * shard_numel
            ].copy_(a_flat)

        # ------------------------------------------------------------------
        # 3. Signal all peers: increment their signal counters for every tile
        # ------------------------------------------------------------------
        num_tiles = compute_num_tiles(M, N, BLOCK_M, BLOCK_N)

        for dst in range(tp_size):
            dst_sig_buf: torch.Tensor = buffers.signal_hdl.get_buffer(
                dst, (num_tiles,), torch.int32
            )
            dst_sig_buf += 1

        # ------------------------------------------------------------------
        # 4. Barrier so all ranks have written A shards and signals
        # ------------------------------------------------------------------
        dist.barrier(group=tp_group)

        # ------------------------------------------------------------------
        # 5. Allocate output tensor C [M, N] fp16
        # ------------------------------------------------------------------
        C = torch.empty((M, N), dtype=torch.float16, device=A_shard.device)

        # ------------------------------------------------------------------
        # 6. Launch kernel with 2-D grid
        # ------------------------------------------------------------------
        grid = (_cdiv(M, BLOCK_M), _cdiv(N, BLOCK_N))

        ag_gemm_kernel[grid](
            buffers.ag_buffer_ptrs,
            buffers.signal_buffer_ptrs,
            B,
            C,
            M, N, K_shard * tp_size, K_shard,
            B.stride(0), B.stride(1),
            C.stride(0), C.stride(1),
            local_rank, tp_size,
            signal_threshold=tp_size,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            NUM_STAGES=NUM_STAGES,
        )

        # ------------------------------------------------------------------
        # 7. Return the fully computed output matrix
        # ------------------------------------------------------------------
        return C

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError("Backward not implemented for FusedAGGemm")
