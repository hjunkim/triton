"""
Pure Python helpers for FLUX-style fused kernel tile coordination.

These functions compute tile→rank mapping, remote buffer offsets, and signal
indices. They are used both by host-side launch code (ops/) and documented
in the explainer. The Triton kernels re-implement the same logic inline
using tl.constexpr arithmetic.
"""


def tile_to_dst_rank(pid_m: int, BLOCK_M: int, M: int, tp_size: int) -> int:
    """
    Determine which rank owns the RS output chunk that tile (pid_m, *) writes to.

    Row partition: the output matrix [M, N] is split into tp_size row shards.
    Each rank owns M//tp_size contiguous rows. Tile pid_m's starting row is
    pid_m * BLOCK_M, which falls into rank = (pid_m * BLOCK_M * tp_size) // M.

    This matches torch.distributed.reduce_scatter_tensor which partitions along
    dim=0 (rows) by default.

    Args:
        pid_m: tile row index (0-based)
        BLOCK_M: tile height in elements
        M: total output rows
        tp_size: tensor parallelism degree (2 or 4)

    Returns:
        Destination rank in [0, tp_size)
    """
    row_start = pid_m * BLOCK_M
    rank = (row_start * tp_size) // M
    return min(rank, tp_size - 1)


def compute_rs_offset(
    pid_m: int,
    pid_n: int,
    M: int,
    N: int,
    tp_size: int,
    BLOCK_M: int,
    BLOCK_N: int,
) -> int:
    """
    Compute the element offset into the destination rank's RS output buffer
    where this tile's contribution should be atomically added.

    The RS output buffer for each rank has shape [M//tp_size, N] laid out
    row-major as a flat array of (M//tp_size) * N elements.

    Row partition: dst_rank owns rows [dst_rank * M_shard, (dst_rank+1) * M_shard).
    The tile's global row is pid_m * BLOCK_M. Its row within the shard is
    (pid_m * BLOCK_M) % M_shard.

    Args:
        pid_m: tile row index
        pid_n: tile column index
        M: total output rows
        N: total output columns
        tp_size: tensor parallelism degree
        BLOCK_M: tile height
        BLOCK_N: tile width

    Returns:
        Flat element offset into the [M//tp_size, N] RS buffer
    """
    M_shard = M // tp_size
    row_in_shard = (pid_m * BLOCK_M) % M_shard
    col = pid_n * BLOCK_N
    return row_in_shard * N + col


def compute_signal_tile_id(pid_m: int, pid_n: int, num_pid_n: int) -> int:
    """
    Compute a unique signal buffer index for tile (pid_m, pid_n).

    Uses row-major linearization: tile_id = pid_m * num_pid_n + pid_n.

    Args:
        pid_m: tile row index
        pid_n: tile column index
        num_pid_n: total number of column tiles = cdiv(N, BLOCK_N)

    Returns:
        Unique tile index in [0, num_pid_m * num_pid_n)
    """
    return pid_m * num_pid_n + pid_n


def compute_num_tiles(M: int, N: int, BLOCK_M: int, BLOCK_N: int) -> int:
    """
    Compute total number of output tiles (for signal buffer sizing).

    Args:
        M: total output rows
        N: total output columns
        BLOCK_M: tile height
        BLOCK_N: tile width

    Returns:
        cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N)
    """
    num_m = (M + BLOCK_M - 1) // BLOCK_M
    num_n = (N + BLOCK_N - 1) // BLOCK_N
    return num_m * num_n
