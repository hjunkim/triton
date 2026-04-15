# FLUX-style GEMM + AllReduce Overlap (Triton)

## Overview

Tensor-parallel (TP) training and inference pipelines traditionally serialize
GEMM computation with AllReduce communication.  FLUX decomposes AllReduce into
two cheaper collectives—**ReduceScatter** (RS) and **AllGather** (AG)—and then
fuses each with the adjacent GEMM in the forward pass:

- **GEMM + ReduceScatter (epilogue fusion):** Each GEMM output tile is
  atomically added (via NVLink `atom.global.sys.add`) into the owning rank's
  symmetric buffer immediately after it is computed.  Communication is
  overlapped with the remaining GEMM tiles.
- **AllGather + GEMM (prologue fusion):** Each rank writes its activation shard
  into every peer's symmetric buffer before the GEMM begins.  A per-tile signal
  counter lets GEMM tiles start as soon as the required A rows are available,
  hiding AG latency behind computation.

The result is that the collective latency is largely hidden inside the GEMM,
reducing the wall-clock cost of the linear layers that dominate transformer
inference.

## Usage

```bash
# Correctness check (2 GPUs)
torchrun --nproc_per_node=2 flux_triton/launch.py --tp_size 2 --mode correctness

# Correctness check (4 GPUs)
torchrun --nproc_per_node=4 flux_triton/launch.py --tp_size 4 --mode correctness

# Benchmark (2 GPUs)
torchrun --nproc_per_node=2 flux_triton/launch.py --tp_size 2 --mode benchmark

# Benchmark (4 GPUs)
torchrun --nproc_per_node=4 flux_triton/launch.py --tp_size 4 --mode benchmark
```

## Project Structure

```
flux_triton/
├── launch.py                   # Torchrun entrypoint (correctness + benchmark)
├── comm/
│   └── symm_mem.py             # SymmetricMemory allocation and TP group init
├── kernels/
│   ├── gemm_rs.py              # Triton kernel: GEMM + ReduceScatter epilogue
│   ├── ag_gemm.py              # Triton kernel: AllGather prologue + GEMM
│   └── utils.py                # Shared tile/shape utilities
├── ops/
│   ├── gemm_rs_op.py           # Host-side autograd wrapper for GEMM+RS
│   └── ag_gemm_op.py           # Host-side autograd wrapper for AG+GEMM
├── bench/
│   └── benchmark.py            # 3-case latency + TFLOPS benchmark
├── tests/
│   ├── test_correctness.py     # Multi-GPU pytest correctness suite
│   └── test_shapes.py          # Shape / tile-count unit tests (no GPU)
└── docs/
    └── llm_inference_tp_explainer.md   # Background explainer
```

## Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| **Reduce op** | `atom.global.sys.add` (fp32 atomic add via inline PTX) | Ensures correct accumulation across ranks without a separate reduction pass; fp32 avoids overflow that fp16 atomics would introduce |
| **Signal mechanism** | Per-tile int32 counter in symmetric memory; GEMM tile spins until counter reaches `tp_size` | Allows fine-grained overlap—a GEMM tile starts as soon as its A rows have arrived from all peers, rather than waiting for the full AG |
| **Grid layout** | 1-D grid for GEMM+RS (one CTA per output tile); 2-D grid for AG+GEMM (CTA per (M-tile, N-tile)) | Matches tile ownership: RS assigns each tile to a specific rank's buffer slot; AG+GEMM needs independent (row, col) indexing to check per-tile signals |
| **Tile size** | BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, NUM_STAGES=3 | Standard Hopper/Ampere-friendly tile sizes; 3-stage software pipeline hides global-memory latency without excessive SRAM pressure |

## Assumptions

| Assumption | Detail |
|---|---|
| **`buffer_ptrs` layout** | `symm_mem.rendezvous()` returns a handle whose `.buffer_ptrs` is a `Tensor[int64, tp_size]` where entry `r` is the device pointer to rank `r`'s symmetric allocation; Triton kernels dereference these directly via `tl.make_block_ptr` / pointer arithmetic |
| **`atom.global.sys` visibility** | PTX `atom.global.sys.add.f32` provides system-scope atomicity, guaranteeing that writes from a remote rank's store unit are visible to the local rank's load unit across NVLink without an explicit fence between the atomic and the subsequent read |
| **L2 staleness** | After the barrier in `FusedGemmRS.forward`, each rank's RS buffer is fully accumulated; subsequent `.get_buffer()` + `.view()` reads are coherent because symmetric memory is mapped as uncached (or flushed by the barrier) on CUDA |
| **Happens-before** | `dist.barrier(group=tp_group)` provides a happens-before edge: all atomic writes from all ranks complete before any rank reads the final RS output, and all AG shard writes + signal increments complete before any GEMM tile is allowed to proceed past its spin-wait |

## References

- FLUX paper: [FLUX: Fast Software-defined Tensor Parallelism on IB/NVLink Clusters](https://arxiv.org/abs/2406.06858)
- Design spec: `flux_triton/docs/llm_inference_tp_explainer.md`
- Background explainer: `flux_triton/docs/llm_inference_tp_explainer.md`
