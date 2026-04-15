"""
AllGather + GEMM Fused Triton Kernel
=====================================

This module implements ``ag_gemm_kernel``, a Triton JIT kernel that fuses an
AllGather with a matrix multiplication (GEMM) via prologue signal polling.

Architecture
------------
Each tile (pid_m, pid_n) of the output matrix C = AG(A) @ B is computed
independently by one Triton program.  Before the GEMM, the prologue:

1. Computes which AllGather shard (``required_rank``) supplies the A rows for
   this tile's ``pid_m`` range.
2. Loads the local signal buffer for that shard and spin-waits until the
   signal value reaches ``signal_threshold``, confirming that the producer
   (``gemm_rs_kernel`` on the remote rank) has finished writing all tiles into
   the AllGather buffer.
3. Loads the base address of that rank's AG input buffer and constructs A
   pointers into the shard at the correct row offset.

The GEMM inner loop then computes the tile in fp32 and stores the result to
the output matrix C in fp16.

Assumptions (documented here as required by the task spec)
----------------------------------------------------------
1. **tl.load returns fresh values in the spin-wait loop:** Triton's ``tl.load``
   inside a ``while`` loop is expected to re-issue a device load each
   iteration.  Because CUDA does not guarantee that ordinary ``ld.global``
   bypasses the L2 cache, correctness relies on the producer flushing or
   invalidating the cache line before setting the signal, or on the underlying
   hardware providing sufficient coherence (e.g., via NVLink cache-invalidate
   semantics or the use of ``atom.global.sys`` for signal writes).  Users must
   ensure the producer writes signals with system-scope atomics (as
   ``gemm_rs_kernel`` does via ``tl.atomic_add``), which on Hopper/Ampere
   architectures makes the written value visible to subsequent ``ld.global``
   on any GPU in the system without an explicit ``membar.sys``.

2. **Triton compiler does not optimize away the spin-wait loop:** The Triton
   compiler and LLVM backend are assumed NOT to hoist the ``tl.load`` of the
   signal out of the ``while`` loop or cache its value in a register across
   iterations.  This assumption is fragile; in practice, ``volatile``-style
   semantics are only guaranteed if Triton emits ``ld.volatile.global`` (or an
   equivalent ``ld.global`` with ``cache::global::evict_first``).  No explicit
   volatile annotation is available in the public Triton API at the time of
   writing, so this kernel relies on the observed compiler behavior that loads
   inside loops are not reused across back edges.

3. **Signal writes from GEMM+RS kernel are visible to this kernel's tl.load:**
   The ``gemm_rs_kernel`` writes signal values with ``tl.atomic_add``
   (PTX ``atom.global.sys``).  The ``.sys`` memory scope guarantees that the
   written value is visible to any ``ld.global`` on any GPU in the system,
   including the local GPU running this kernel.  Consequently, once the
   spin-wait exits (signal >= threshold), all data written by the producer
   into the AG buffer prior to the signal write is also visible (due to
   program-order guarantee within the producer warp and the system-scope
   ordering of the atomic).
"""

import triton
import triton.language as tl


@triton.jit
def ag_gemm_kernel(
    ag_buffer_ptrs_ptr,       # int64[tp_size] — each rank's AG input buffer address
    signal_buffer_ptrs_ptr,   # int64[tp_size] — each rank's signal buffer address
    B_ptr,                    # fp16 [K_shard, N]
    C_ptr,                    # fp16 [M, N]
    M, N, K, K_shard,         # K = K_shard * tp_size
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    local_rank, tp_size,
    signal_threshold,          # = tp_size (number of producing ranks)
    BLOCK_M: tl.constexpr,    # 128
    BLOCK_N: tl.constexpr,    # 128
    BLOCK_K: tl.constexpr,    # 64
    NUM_STAGES: tl.constexpr, # 3
):
    """Fused AllGather + GEMM kernel.

    Waits for the required A shard to be ready (via signal polling), then
    computes one (BLOCK_M, BLOCK_N) tile of C = AG(A) @ B (fp16 inputs,
    fp32 accumulation) and stores the result to C in fp16.

    Grid: 2-D, shape = (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N)).
    """
    # ------------------------------------------------------------------
    # 1. Tile decomposition
    # ------------------------------------------------------------------
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # ------------------------------------------------------------------
    # 2. Prologue — determine required shard and spin-wait for signal
    # ------------------------------------------------------------------
    # Which AllGather shard supplies A rows for this tile?
    # Formula: required_rank = min((pid_m * BLOCK_M * tp_size) // M, tp_size - 1)
    required_rank = tl.minimum(
        (pid_m * BLOCK_M * tp_size) // M,
        tp_size - 1,
    )

    # Load the local rank's signal buffer base address (int64 → int32 ptr).
    # We poll the local signal buffer (written by the local copy engine or the
    # remote producer via NVLink) rather than a remote one.
    local_sig_base_int = tl.load(signal_buffer_ptrs_ptr + local_rank)
    local_sig_ptr = local_sig_base_int.to(tl.pointer_type(tl.int32))

    # Unique tile index used as the signal slot offset.
    tile_id = pid_m * num_pid_n + pid_n

    # Spin-wait until the signal for this tile meets the threshold.
    while tl.load(local_sig_ptr + tile_id) < signal_threshold:
        pass

    # ------------------------------------------------------------------
    # 3. Load A shard pointer and compute A base for this tile
    # ------------------------------------------------------------------
    # Load the base address of the required rank's AG buffer (int64 → fp16 ptr).
    a_shard_base_int = tl.load(ag_buffer_ptrs_ptr + required_rank)
    a_shard_ptr = a_shard_base_int.to(tl.pointer_type(tl.float16))

    # A shard layout: [M_shard, K_shard] row-major, stride_row = K_shard.
    M_shard = M // tp_size

    # Row within this shard for the first row of the current tile.
    row_in_shard = (pid_m * BLOCK_M) % M_shard

    # K-axis offsets [BLOCK_K]
    offs_k = tl.arange(0, BLOCK_K)
    # M-axis offsets [BLOCK_M]
    offs_m = tl.arange(0, BLOCK_M)
    # N-axis offsets [BLOCK_N]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Base pointer into A shard for this tile.
    # A shard is [M_shard, K_shard] with stride_row = K_shard (row-major).
    a_ptrs = (
        a_shard_ptr
        + (row_in_shard + offs_m)[:, None] * K_shard
        + offs_k[None, :]
    )

    # Base pointer into B for this tile.
    # B is [K_shard, N] with strides (stride_bk, stride_bn).
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # ------------------------------------------------------------------
    # 4. GEMM inner loop — fp32 accumulation over K_shard
    # ------------------------------------------------------------------
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in tl.range(0, tl.cdiv(K_shard, BLOCK_K), num_stages=NUM_STAGES):
        k_remaining = K_shard - k * BLOCK_K

        # Load A tile with masking on M and K axes.
        a_mask = (
            ((row_in_shard + offs_m)[:, None] < M_shard)
            & (offs_k[None, :] < k_remaining)
        )
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)

        # Load B tile with masking on K and N axes.
        b_mask = (offs_k[:, None] < k_remaining) & (offs_n[None, :] < N)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)

        acc = tl.dot(a, b, acc, out_dtype=tl.float32)

        # Advance A pointer along K (K_shard is contiguous, stride = 1 element).
        a_ptrs += BLOCK_K
        # Advance B pointer along K.
        b_ptrs += BLOCK_K * stride_bk

    # ------------------------------------------------------------------
    # 5. Store result to C in fp16
    # ------------------------------------------------------------------
    # Absolute row indices into C (shape [M, N]).
    c_offs_m = pid_m * BLOCK_M + offs_m
    c_offs_n = offs_n  # already absolute (pid_n * BLOCK_N + arange)

    c_ptrs = (
        C_ptr
        + c_offs_m[:, None] * stride_cm
        + c_offs_n[None, :] * stride_cn
    )

    c_mask = (c_offs_m[:, None] < M) & (c_offs_n[None, :] < N)

    tl.store(c_ptrs, acc.to(tl.float16), mask=c_mask)
