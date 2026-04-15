"""
Communication layer for FLUX-style fused kernels using SymmetricMemory.

Wraps ``torch.distributed._symmetric_memory`` to allocate peer-accessible
buffers (RS output, AG input, signal) and expose their raw device pointers
as int64 tensors that Triton kernels can dereference directly.

Assumptions / design notes
---------------------------
* All ranks in the TP group must call every function in the same order and
  with the same arguments (collective operations require symmetric execution).
* ``symm_mem.empty()`` allocates pinned symmetric memory on the current CUDA
  device.  The caller is responsible for setting the correct device before
  calling ``allocate_buffers``.
* ``symm_mem.rendezvous()`` performs an all-to-all handshake that exchanges
  device pointers; after it returns, ``handle.buffer_ptrs`` is a
  ``Tensor[int64, tp_size]`` where entry ``r`` is the device pointer owned
  by rank ``r``.
* The RS output buffer uses ``torch.float32`` because the FLUX reduce-scatter
  kernel accumulates partial GEMM results with atomic adds, which require
  fp32 precision.  The AG input buffer uses ``torch.float16`` because it
  stores the pre-sharded activation that is broadcast, not accumulated.
* Signal entries are ``torch.int32`` counters (0 = not yet written,
  1 = tile complete).  ``reset_signal_buffer`` must be called before each
  kernel launch to clear stale signal values from a previous iteration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

# SymmetricMemory lives in the private distributed API.
# It is available in PyTorch >= 2.3 (nightly) for CUDA.
import torch.distributed._symmetric_memory as symm_mem

from flux_triton.kernels.utils import compute_num_tiles


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class FluxBuffers:
    """
    All symmetric-memory handles and raw device-pointer tensors needed by the
    FLUX GEMM+ReduceScatter and AllGather+GEMM kernels.

    Attributes
    ----------
    rs_output_hdl:
        SymmetricMemory handle for the reduce-scatter output buffer.
        Shape when viewed as fp32: ``[M // tp_size, N]`` (row-major flat).
    rs_buffer_ptrs:
        int64 tensor of shape ``[tp_size]``; entry ``r`` is the device
        pointer to rank ``r``'s RS output buffer.  Passed directly to
        Triton kernels so they can write to remote peers.
    ag_input_hdl:
        SymmetricMemory handle for the all-gather input buffer.
        Shape when viewed as fp16: ``[M, K // tp_size]`` (row-major flat).
    ag_buffer_ptrs:
        int64 tensor of shape ``[tp_size]``; entry ``r`` is the device
        pointer to rank ``r``'s AG input buffer.
    signal_hdl:
        SymmetricMemory handle for the per-tile completion signal buffer.
        Length: ``compute_num_tiles(M, N, BLOCK_M, BLOCK_N)`` int32 values.
    signal_buffer_ptrs:
        int64 tensor of shape ``[tp_size]``; entry ``r`` is the device
        pointer to rank ``r``'s signal buffer.
    tp_size:
        Number of ranks in the tensor-parallel group.
    local_rank:
        This process's rank within the TP group (0-indexed).
    M:
        Total number of output rows (before reduce-scatter).
    N:
        Total number of output columns.
    K:
        Contraction dimension (shared inner dimension of the GEMM).
    """

    rs_output_hdl: object
    rs_buffer_ptrs: torch.Tensor  # int64[tp_size]

    ag_input_hdl: object
    ag_buffer_ptrs: torch.Tensor  # int64[tp_size]

    signal_hdl: object
    signal_buffer_ptrs: torch.Tensor  # int64[tp_size]

    tp_size: int
    local_rank: int
    M: int
    N: int
    K: int


# ---------------------------------------------------------------------------
# Process-group initialisation
# ---------------------------------------------------------------------------


def init_symm_mem(
    rank: int,
    world_size: int,
    tp_size: int,
    master_addr: str = "127.0.0.1",
    master_port: str = "29500",
) -> ProcessGroup:
    """
    Initialise NCCL process group and create the tensor-parallel sub-group.

    Parameters
    ----------
    rank:
        Global rank of this process.
    world_size:
        Total number of processes.
    tp_size:
        Number of ranks to include in the TP group (must divide
        ``world_size``).  The TP group is formed from
        ``list(range(tp_size))``, i.e. the first ``tp_size`` ranks.
    master_addr:
        IP / hostname of the rendezvous server.
    master_port:
        Port of the rendezvous server.

    Returns
    -------
    ProcessGroup
        The tensor-parallel sub-group that this process belongs to.

    Notes
    -----
    * Sets ``MASTER_ADDR`` / ``MASTER_PORT`` environment variables before
      calling ``init_process_group`` so that the default ``env://`` init
      method can find the rendezvous server.
    * Only the first ``tp_size`` ranks are placed in the TP group.  For
      multi-node setups with ``world_size > tp_size``, additional TP groups
      should be created accordingly (left as future work).
    """
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)

    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
    )

    # Build the TP sub-group from the first tp_size global ranks.
    tp_ranks = list(range(tp_size))
    tp_group = dist.new_group(ranks=tp_ranks, backend="nccl")

    return tp_group


# ---------------------------------------------------------------------------
# Buffer allocation
# ---------------------------------------------------------------------------


def allocate_buffers(
    tp_group: ProcessGroup,
    M: int,
    N: int,
    K: int,
    tp_size: int,
    device: torch.device,
    BLOCK_M: int = 128,
    BLOCK_N: int = 128,
) -> FluxBuffers:
    """
    Allocate symmetric-memory buffers for RS output, AG input, and signals.

    All three allocations follow the same pattern:
    1. ``symm_mem.empty(numel, dtype, device)`` — allocates a symmetric
       (peer-accessible) tensor on the current CUDA device.
    2. ``symm_mem.rendezvous(tensor, group)`` — all-to-all handshake that
       returns a handle whose ``.buffer_ptrs`` attribute is an
       ``int64[tp_size]`` tensor of device pointers.

    Parameters
    ----------
    tp_group:
        The tensor-parallel process group returned by ``init_symm_mem``.
    M:
        Total output rows.
    N:
        Total output columns.
    K:
        Contraction (inner) dimension of the GEMM.
    tp_size:
        Number of TP ranks (must match the size of ``tp_group``).
    device:
        CUDA device on which to allocate buffers (e.g. ``torch.device("cuda:0")``).
    BLOCK_M:
        Tile height used by the kernel (determines signal buffer size).
    BLOCK_N:
        Tile width used by the kernel (determines signal buffer size).

    Returns
    -------
    FluxBuffers
        Fully initialised buffer container.

    Buffer shapes
    -------------
    * RS output  — ``(M // tp_size) * N`` fp32 elements per rank.
    * AG input   — ``M * (K // tp_size)`` fp16 elements per rank.
    * Signal     — ``compute_num_tiles(M, N, BLOCK_M, BLOCK_N)`` int32 per rank.
    """
    local_rank = dist.get_rank(group=tp_group)

    # ------------------------------------------------------------------
    # 1. Reduce-scatter output buffer  (fp32 for atomic-add accumulation)
    # ------------------------------------------------------------------
    rs_numel = (M // tp_size) * N
    rs_tensor = symm_mem.empty(rs_numel, dtype=torch.float32, device=device)
    rs_output_hdl = symm_mem.rendezvous(rs_tensor, group=tp_group)
    rs_buffer_ptrs: torch.Tensor = rs_output_hdl.buffer_ptrs  # int64[tp_size]

    # ------------------------------------------------------------------
    # 2. All-gather input buffer  (fp16; broadcast, not accumulated)
    # ------------------------------------------------------------------
    ag_numel = M * (K // tp_size)
    ag_tensor = symm_mem.empty(ag_numel, dtype=torch.float16, device=device)
    ag_input_hdl = symm_mem.rendezvous(ag_tensor, group=tp_group)
    ag_buffer_ptrs: torch.Tensor = ag_input_hdl.buffer_ptrs  # int64[tp_size]

    # ------------------------------------------------------------------
    # 3. Tile-completion signal buffer  (int32 counters, 0 = pending)
    # ------------------------------------------------------------------
    num_tiles = compute_num_tiles(M, N, BLOCK_M, BLOCK_N)
    sig_tensor = symm_mem.empty(num_tiles, dtype=torch.int32, device=device)
    signal_hdl = symm_mem.rendezvous(sig_tensor, group=tp_group)
    signal_buffer_ptrs: torch.Tensor = signal_hdl.buffer_ptrs  # int64[tp_size]

    return FluxBuffers(
        rs_output_hdl=rs_output_hdl,
        rs_buffer_ptrs=rs_buffer_ptrs,
        ag_input_hdl=ag_input_hdl,
        ag_buffer_ptrs=ag_buffer_ptrs,
        signal_hdl=signal_hdl,
        signal_buffer_ptrs=signal_buffer_ptrs,
        tp_size=tp_size,
        local_rank=local_rank,
        M=M,
        N=N,
        K=K,
    )


# ---------------------------------------------------------------------------
# Signal buffer reset
# ---------------------------------------------------------------------------


def reset_signal_buffer(buffers: FluxBuffers, tp_group: ProcessGroup) -> None:
    """
    Zero out the local signal buffer and synchronise all TP ranks.

    Must be called before every kernel launch to clear completion flags
    written during the previous iteration.  The barrier ensures that no rank
    begins the next kernel before all ranks have finished resetting their
    own signal memory.

    Parameters
    ----------
    buffers:
        ``FluxBuffers`` instance returned by ``allocate_buffers``.
    tp_group:
        The tensor-parallel process group (same one used during allocation).

    Notes
    -----
    * Only the local rank's signal buffer is zeroed here.  Remote ranks must
      call this function themselves (symmetric execution).
    * ``signal_hdl.get_buffer(local_rank, ...)`` returns a view of the
      symmetric tensor for ``local_rank`` so that we zero exactly the right
      backing allocation rather than a stale CPU copy.
    """
    num_tiles = compute_num_tiles(
        buffers.M,
        buffers.N,
        # BLOCK sizes are not stored in FluxBuffers; reconstruct from the
        # signal buffer length.  Because BLOCK_M and BLOCK_N default to 128
        # in allocate_buffers the default matches here too.  If custom
        # block sizes were used, callers should zero the buffer manually.
        128,
        128,
    )

    # Obtain a device-side view of this rank's signal allocation.
    local_signal: torch.Tensor = buffers.signal_hdl.get_buffer(
        buffers.local_rank,
        [num_tiles],
        torch.int32,
    )
    local_signal.zero_()

    # Barrier: every rank must finish zeroing before any rank proceeds.
    dist.barrier(group=tp_group)
