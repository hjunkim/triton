"""
GEMM + ReduceScatter Fused Triton Kernel
========================================

This module implements ``gemm_rs_kernel``, a Triton JIT kernel that fuses a
matrix multiplication (GEMM) with a ReduceScatter epilogue via remote atomic
adds over NVLink.

Architecture
------------
Each tile (pid_m, pid_n) of the output matrix C = A @ B is computed
independently by one Triton program. After accumulating the tile in fp32
registers, the epilogue:

1. Determines which tensor-parallel rank owns the output column range
   (``dst_rank``).
2. Loads that rank's pre-registered RS buffer address from a device-side
   pointer array (``rs_buffer_ptrs_ptr``).
3. Performs ``tl.atomic_add`` into the remote buffer — generating PTX
   ``atom.global.sys`` which routes the store over NVLink without any explicit
   fence.
4. Increments a per-tile signal counter so the receiver can detect completion.

Assumptions (documented here as required by the task spec)
----------------------------------------------------------
1. **NVLink atomic visibility:** ``tl.atomic_add`` to a peer-GPU fabric address
   generates PTX ``atom.global.sys``.  The ``.sys`` scope makes the result
   visible to the peer GPU's ``ld.global`` (or ``tl.load``) without an
   additional ``membar.sys`` because the atomic itself is ordered at system
   scope.

2. **No explicit fence needed:** Consumers on the peer GPU that poll the signal
   buffer and then ``tl.load`` the RS buffer observe a consistent view because
   (a) the atomic into the RS buffer completes before the atomic into the signal
   buffer (sequential program order within a warp), and (b) both atomics carry
   ``.sys`` scope, so there is no reordering across the NVLink interconnect
   visible to the receiver.

3. **int64 pointer array dereference:** The arrays ``rs_buffer_ptrs_ptr`` and
   ``signal_buffer_ptrs_ptr`` are device tensors of dtype ``torch.int64`` whose
   elements contain the raw 64-bit virtual addresses of each rank's buffer.
   ``tl.load(rs_buffer_ptrs_ptr + dst_rank)`` reads a scalar int64 from the
   local GPU's memory; ``.to(tl.pointer_type(tl.float32))`` reinterprets that
   integer as a typed Triton pointer, which the subsequent ``tl.atomic_add``
   dereferences.  This pattern works because Triton's LLVM backend emits an
   ``inttoptr`` followed by the atomic instruction, and CUDA's unified virtual
   addressing (UVA) ensures that peer-mapped addresses are valid in the current
   GPU's VA space.
"""

import triton
import triton.language as tl


@triton.jit
def gemm_rs_kernel(
    A_ptr,                    # fp16 [M, K]
    B_ptr,                    # fp16 [K, N]
    rs_buffer_ptrs_ptr,       # int64[tp_size] — each rank's RS output buffer address
    signal_buffer_ptrs_ptr,   # int64[tp_size] — each rank's signal buffer address
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    local_rank, tp_size,
    rs_stride_row,            # = N (elements per row in RS buffer)
    BLOCK_M: tl.constexpr,    # 128
    BLOCK_N: tl.constexpr,    # 128
    BLOCK_K: tl.constexpr,    # 64
    NUM_STAGES: tl.constexpr, # 3
):
    """Fused GEMM + ReduceScatter kernel.

    Computes one (BLOCK_M, BLOCK_N) tile of C = A @ B (fp16 inputs, fp32
    accumulation) and atomically adds the result into the destination rank's
    RS output buffer.

    Grid: 1-D, size = cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N).
    """
    # ------------------------------------------------------------------
    # 1. Tile decomposition
    # ------------------------------------------------------------------
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    pid_m = pid // num_pid_n
    pid_n = pid  % num_pid_n

    # ------------------------------------------------------------------
    # 2. Pointers into A and B for this tile
    # ------------------------------------------------------------------
    # Row offsets for A tile  [BLOCK_M]
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # Column offsets for B tile  [BLOCK_N]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # K-axis offsets  [BLOCK_K]
    offs_k = tl.arange(0, BLOCK_K)

    # Base pointers (updated each K-loop iteration)
    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    # ------------------------------------------------------------------
    # 3. GEMM inner loop — fp32 accumulation
    # ------------------------------------------------------------------
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=NUM_STAGES):
        k_remaining = K - k * BLOCK_K

        # Load A tile with masking on both M and K axes
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_remaining)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)

        # Load B tile with masking on K and N axes
        b_mask = (offs_k[:, None] < k_remaining) & (offs_n[None, :] < N)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)

        acc = tl.dot(a, b, acc, out_dtype=tl.float32)

        # Advance base pointers along K
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # ------------------------------------------------------------------
    # 4. Epilogue — ReduceScatter via remote atomic add
    # ------------------------------------------------------------------
    # Determine which rank owns this tile's row range.
    # Row partition: mirrors tile_to_dst_rank() in kernels/utils.py.
    dst_rank = tl.minimum(
        (pid_m * BLOCK_M * tp_size) // M,
        tp_size - 1,
    )

    # Load the destination rank's RS buffer base address (int64 → fp32 ptr).
    rs_base_int = tl.load(rs_buffer_ptrs_ptr + dst_rank)
    rs_base = rs_base_int.to(tl.pointer_type(tl.float32))

    # Compute the flat offset into the [M//tp_size, N] RS buffer.
    # Mirrors compute_rs_offset() in kernels/utils.py.
    M_shard = M // tp_size
    row_in_shard = (pid_m * BLOCK_M) % M_shard   # row within the shard
    col = pid_n * BLOCK_N                          # column in the full N

    # Build per-element pointer array for the (BLOCK_M, BLOCK_N) tile.
    rs_offs_m = tl.arange(0, BLOCK_M)
    rs_offs_n = tl.arange(0, BLOCK_N)
    rs_ptrs = (
        rs_base
        + (row_in_shard + rs_offs_m)[:, None] * rs_stride_row
        + (col          + rs_offs_n)[None, :]
    )

    # Mask: stay within the shard rows and within the output columns.
    rs_mask = (
        ((row_in_shard + rs_offs_m)[:, None] < M_shard)
        & (offs_m[:, None] < M)
        & ((col + rs_offs_n)[None, :] < N)
    )

    # Remote atomic add — PTX atom.global.sys via NVLink.
    tl.atomic_add(rs_ptrs, acc, mask=rs_mask)

    # ------------------------------------------------------------------
    # 5. Signal — notify destination rank that this tile is done
    # ------------------------------------------------------------------
    sig_base_int = tl.load(signal_buffer_ptrs_ptr + dst_rank)
    signal_ptr = sig_base_int.to(tl.pointer_type(tl.int32))

    tile_id = pid_m * num_pid_n + pid_n
    tl.atomic_add(signal_ptr + tile_id, 1)
