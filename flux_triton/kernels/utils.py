"""
Pure Python helpers for FLUX-style fused kernel tile coordination.

These functions compute tile→rank mapping, remote buffer offsets, and signal
indices. They are used both by host-side launch code (ops/) and documented
in the explainer. The Triton kernels re-implement the same logic inline
using tl.constexpr arithmetic.
"""


def tile_to_dst_rank(pid_n: int, BLOCK_N: int, N: int, tp_size: int) -> int:
    """
    Determine which rank owns the RS output chunk that tile (*, pid_n) writes to.

    Column partition: the output matrix [M, N] is split into tp_size column chunks.
    Tile pid_n's starting column is pid_n * BLOCK_N. That column falls into
    rank = (pid_n * BLOCK_N * tp_size) // N.

    Args:
        pid_n: tile column index (0-based)
        BLOCK_N: tile width in elements
        N: total output columns
        tp_size: tensor parallelism degree (2 or 4)

    Returns:
        Destination rank in [0, tp_size)
    """
    col_start = pid_n * BLOCK_N
    rank = (col_start * tp_size) // N
    return min(rank, tp_size - 1)


def compute_rs_offset(
    pid_m: int,
    pid_n: int,
    M: int,
    N: int,
    local_rank: int,
    tp_size: int,
    BLOCK_M: int,
    BLOCK_N: int,
) -> int:
    """
    Compute the element offset into the destination rank's RS output buffer
    where this tile's contribution should be atomically added.

    The RS output buffer for each rank has shape [M//tp_size, N] laid out
    row-major as a flat array of (M//tp_size) * N elements.

    The tile at (pid_m, pid_n) writes a (BLOCK_M, BLOCK_N) block. Its position
    in the destination buffer depends on:
      - pid_m determines the row offset within the shard
      - pid_n determines the column offset, adjusted for the rank's column range

    Args:
        pid_m: tile row index
        pid_n: tile column index
        M: total output rows
        N: total output columns
        local_rank: this GPU's rank (used for row partitioning in RS)
        tp_size: tensor parallelism degree
        BLOCK_M: tile height
        BLOCK_N: tile width

    Returns:
        Flat element offset into the [M//tp_size, N] RS buffer
    """
    M_shard = M // tp_size
    # Row offset: pid_m * BLOCK_M gives the global row. For RS, each rank owns
    # M_shard rows. The tile's row within the shard:
    row_in_shard = pid_m * BLOCK_M % M_shard
    # Column offset: pid_n * BLOCK_N is the global column, but within the RS buffer
    # we store the full N columns (the reduce happens across ranks, not across columns)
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
