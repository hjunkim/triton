"""CPU-only tests for kernel utility functions. No GPU required."""

import pytest
from flux_triton.kernels.utils import (
    tile_to_dst_rank,
    compute_rs_offset,
    compute_signal_tile_id,
    compute_num_tiles,
)


class TestTileToDstRank:
    """Test that every output tile maps to exactly one destination rank."""

    def test_tp2_square(self):
        # M=N=4096, BLOCK_N=128, tp_size=2 → N/BLOCK_N=32 tiles per row
        # First 16 tiles → rank 0, last 16 tiles → rank 1
        assert tile_to_dst_rank(pid_n=0, BLOCK_N=128, N=4096, tp_size=2) == 0
        assert tile_to_dst_rank(pid_n=15, BLOCK_N=128, N=4096, tp_size=2) == 0
        assert tile_to_dst_rank(pid_n=16, BLOCK_N=128, N=4096, tp_size=2) == 1
        assert tile_to_dst_rank(pid_n=31, BLOCK_N=128, N=4096, tp_size=2) == 1

    def test_tp4_square(self):
        # N=4096, BLOCK_N=128, tp_size=4 → 32 tiles, 8 per rank
        assert tile_to_dst_rank(pid_n=0, BLOCK_N=128, N=4096, tp_size=4) == 0
        assert tile_to_dst_rank(pid_n=7, BLOCK_N=128, N=4096, tp_size=4) == 0
        assert tile_to_dst_rank(pid_n=8, BLOCK_N=128, N=4096, tp_size=4) == 1
        assert tile_to_dst_rank(pid_n=16, BLOCK_N=128, N=4096, tp_size=4) == 2
        assert tile_to_dst_rank(pid_n=24, BLOCK_N=128, N=4096, tp_size=4) == 3

    def test_tp4_mlp_up_proj(self):
        # N=11008, BLOCK_N=128, tp_size=4
        # cdiv(11008, 128) = 86 tiles
        # Tiles per rank ≈ 21-22 (not perfectly divisible)
        num_tiles_n = (11008 + 128 - 1) // 128  # 86
        for pid_n in range(num_tiles_n):
            rank = tile_to_dst_rank(pid_n=pid_n, BLOCK_N=128, N=11008, tp_size=4)
            assert 0 <= rank < 4

    def test_all_ranks_covered(self):
        """Every rank gets at least one tile for typical shapes."""
        for tp_size in [2, 4]:
            for N in [4096, 11008]:
                num_tiles_n = (N + 128 - 1) // 128
                ranks_seen = set()
                for pid_n in range(num_tiles_n):
                    ranks_seen.add(tile_to_dst_rank(pid_n, 128, N, tp_size))
                assert ranks_seen == set(range(tp_size)), (
                    f"N={N}, tp={tp_size}: ranks_seen={ranks_seen}"
                )


class TestComputeRsOffset:
    """Test that RS offsets stay within buffer bounds and don't collide."""

    def test_offset_within_bounds(self):
        M, N, tp_size, BLOCK_M, BLOCK_N = 4096, 4096, 4, 128, 128
        shard_size = (M // tp_size) * N  # elements in one rank's RS buffer
        num_pid_m = M // BLOCK_M
        num_pid_n = N // BLOCK_N
        for local_rank in range(tp_size):
            for pid_m in range(num_pid_m):
                for pid_n in range(num_pid_n):
                    offset = compute_rs_offset(
                        pid_m, pid_n, M, N, local_rank, tp_size, BLOCK_M, BLOCK_N
                    )
                    assert 0 <= offset < shard_size, (
                        f"offset {offset} out of bounds for shard_size {shard_size}"
                    )

    def test_no_overlap_same_rank(self):
        """Different tiles targeting the same destination rank must write to different offsets.

        RS partitions by rows: rank r owns rows [r * M_shard, (r+1) * M_shard).
        The destination row-rank for tile pid_m is (pid_m * BLOCK_M * tp_size) // M.
        Tiles that go to the same destination rank must not share an offset.
        """
        M, N, tp_size, BLOCK_M, BLOCK_N = 4096, 4096, 2, 128, 128
        M_shard = M // tp_size
        num_pid_m = M // BLOCK_M
        num_pid_n = N // BLOCK_N
        local_rank = 0
        offsets = set()
        for pid_m in range(num_pid_m):
            for pid_n in range(num_pid_n):
                # RS is row-partitioned: destination rank determined by the row shard
                dst_rank_m = min((pid_m * BLOCK_M * tp_size) // M, tp_size - 1)
                offset = compute_rs_offset(
                    pid_m, pid_n, M, N, local_rank, tp_size, BLOCK_M, BLOCK_N
                )
                key = (dst_rank_m, offset)
                assert key not in offsets, (
                    f"Collision at dst_rank_m={dst_rank_m}, offset={offset} "
                    f"(pid_m={pid_m}, pid_n={pid_n})"
                )
                offsets.add(key)


class TestComputeSignalTileId:
    """Test signal tile ID uniqueness and range."""

    def test_unique_ids(self):
        num_pid_n = 32
        ids = set()
        for pid_m in range(32):
            for pid_n in range(num_pid_n):
                tid = compute_signal_tile_id(pid_m, pid_n, num_pid_n)
                assert tid not in ids, f"Duplicate tile_id {tid}"
                ids.add(tid)

    def test_range(self):
        num_pid_n = 32
        num_pid_m = 16
        for pid_m in range(num_pid_m):
            for pid_n in range(num_pid_n):
                tid = compute_signal_tile_id(pid_m, pid_n, num_pid_n)
                assert 0 <= tid < num_pid_m * num_pid_n


class TestComputeNumTiles:
    """Test total tile count computation."""

    def test_exact_division(self):
        assert compute_num_tiles(4096, 4096, 128, 128) == 32 * 32

    def test_non_exact_division(self):
        # 11008 / 128 = 86.0 → 86 tiles
        assert compute_num_tiles(2048, 11008, 128, 128) == 16 * 86
