"""CPU-only tests for kernel utility functions. No GPU required."""

import pytest
from flux_triton.kernels.utils import (
    tile_to_dst_rank,
    compute_rs_offset,
    compute_signal_tile_id,
    compute_num_tiles,
)


class TestTileToDstRank:
    """Test that every output tile maps to exactly one destination rank (row partition)."""

    def test_tp2_square(self):
        # M=4096, BLOCK_M=128, tp_size=2 → M/BLOCK_M=32 row tiles
        # First 16 row tiles → rank 0, last 16 → rank 1
        assert tile_to_dst_rank(pid_m=0, BLOCK_M=128, M=4096, tp_size=2) == 0
        assert tile_to_dst_rank(pid_m=15, BLOCK_M=128, M=4096, tp_size=2) == 0
        assert tile_to_dst_rank(pid_m=16, BLOCK_M=128, M=4096, tp_size=2) == 1
        assert tile_to_dst_rank(pid_m=31, BLOCK_M=128, M=4096, tp_size=2) == 1

    def test_tp4_square(self):
        # M=4096, BLOCK_M=128, tp_size=4 → 32 row tiles, 8 per rank
        assert tile_to_dst_rank(pid_m=0, BLOCK_M=128, M=4096, tp_size=4) == 0
        assert tile_to_dst_rank(pid_m=7, BLOCK_M=128, M=4096, tp_size=4) == 0
        assert tile_to_dst_rank(pid_m=8, BLOCK_M=128, M=4096, tp_size=4) == 1
        assert tile_to_dst_rank(pid_m=16, BLOCK_M=128, M=4096, tp_size=4) == 2
        assert tile_to_dst_rank(pid_m=24, BLOCK_M=128, M=4096, tp_size=4) == 3

    def test_tp4_mlp_prefill(self):
        # M=2048, BLOCK_M=128, tp_size=4
        # cdiv(2048, 128) = 16 row tiles, 4 per rank
        num_tiles_m = (2048 + 128 - 1) // 128  # 16
        for pid_m in range(num_tiles_m):
            rank = tile_to_dst_rank(pid_m=pid_m, BLOCK_M=128, M=2048, tp_size=4)
            assert 0 <= rank < 4

    def test_all_ranks_covered(self):
        """Every rank gets at least one tile for typical shapes."""
        for tp_size in [2, 4]:
            for M in [4096, 2048]:
                num_tiles_m = (M + 128 - 1) // 128
                ranks_seen = set()
                for pid_m in range(num_tiles_m):
                    ranks_seen.add(tile_to_dst_rank(pid_m, 128, M, tp_size))
                assert ranks_seen == set(range(tp_size)), (
                    f"M={M}, tp={tp_size}: ranks_seen={ranks_seen}"
                )


class TestComputeRsOffset:
    """Test that RS offsets stay within buffer bounds and don't collide."""

    def test_offset_within_bounds(self):
        M, N, tp_size, BLOCK_M, BLOCK_N = 4096, 4096, 4, 128, 128
        shard_size = (M // tp_size) * N  # elements in one rank's RS buffer
        num_pid_m = M // BLOCK_M
        num_pid_n = N // BLOCK_N
        for pid_m in range(num_pid_m):
            for pid_n in range(num_pid_n):
                offset = compute_rs_offset(
                    pid_m, pid_n, M, N, tp_size, BLOCK_M, BLOCK_N
                )
                assert 0 <= offset < shard_size, (
                    f"offset {offset} out of bounds for shard_size {shard_size}"
                )

    def test_no_overlap_same_rank(self):
        """Different tiles targeting the same destination rank must write to different offsets."""
        M, N, tp_size, BLOCK_M, BLOCK_N = 4096, 4096, 2, 128, 128
        num_pid_m = M // BLOCK_M
        num_pid_n = N // BLOCK_N
        offsets = set()
        for pid_m in range(num_pid_m):
            for pid_n in range(num_pid_n):
                dst_rank = tile_to_dst_rank(pid_m, BLOCK_M, M, tp_size)
                offset = compute_rs_offset(
                    pid_m, pid_n, M, N, tp_size, BLOCK_M, BLOCK_N
                )
                key = (dst_rank, offset)
                assert key not in offsets, (
                    f"Collision at dst_rank={dst_rank}, offset={offset} "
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
