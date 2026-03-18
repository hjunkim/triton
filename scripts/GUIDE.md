# GEMM + AllReduce IR Dump Guide

Use [`dump_fused_gemm_allreduce_ir.py`](/Users/hjun20.kim/Workspace/triton/scripts/dump_fused_gemm_allreduce_ir.py) on a multi-GPU CUDA server to dump:

- baseline GEMM `TTIR/TTGIR/PTX`
- fused GEMM + AllReduce `TTIR/TTGIR/PTX`

## Prerequisites

- CUDA-enabled PyTorch
- Triton importable in the same environment
- `torch.distributed._symmetric_memory` available
- At least 2 GPUs on one node

## Run

From the Triton repo root:

```bash
torchrun \
  --nnodes 1 \
  --nproc-per-node 2 \
  --rdzv-backend c10d \
  --rdzv-endpoint localhost:0 \
  python scripts/dump_fused_gemm_allreduce_ir.py \
    --output-dir /tmp/fused_gemm_allreduce_ir
```

Optional shape tuning:

```bash
torchrun \
  --nnodes 1 \
  --nproc-per-node 2 \
  --rdzv-backend c10d \
  --rdzv-endpoint localhost:0 \
  python scripts/dump_fused_gemm_allreduce_ir.py \
    --output-dir /tmp/fused_gemm_allreduce_ir \
    --M 128 --N 128 --K 128 \
    --BLOCK_M 32 --BLOCK_N 32 --BLOCK_K 32 \
    --num-warps 4
```

If you only want IR dumps and want to skip runtime correctness:

```bash
torchrun \
  --nnodes 1 \
  --nproc-per-node 2 \
  --rdzv-backend c10d \
  --rdzv-endpoint localhost:0 \
  python scripts/dump_fused_gemm_allreduce_ir.py \
    --output-dir /tmp/fused_gemm_allreduce_ir \
    --skip-runtime-check
```

## Output

The script writes:

```text
/tmp/fused_gemm_allreduce_ir/
  summary.json
  baseline_gemm/
    gemm.ttir
    gemm.ttgir
    gemm.ptx
    gemm.txt
  fused_gemm_allreduce/
    fused_gemm_allreduce.ttir
    fused_gemm_allreduce.ttgir
    fused_gemm_allreduce.ptx
    fused_gemm_allreduce.txt
```

`gemm.txt` and `fused_gemm_allreduce.txt` are `llir`.

## What To Check

In `fused_gemm_allreduce.ttgir`:

- `tt.dot` should appear inside the fused kernel
- barrier-related ops from the cross-rank synchronization path should appear in the same kernel
- peer-buffer load path should appear after the GEMM accumulation path

Compare against `baseline_gemm/gemm.ttgir`:

- baseline kernel should contain only GEMM-related compute/store
- fused kernel should contain GEMM plus reduction communication logic in one kernel body

## Notes

- This is a manual fused kernel, not proof of high-level graph auto-fusion.
- It uses symmetric memory and a blockwise barrier to combine per-rank GEMM outputs.
- If runtime fails, IR files may still be generated as long as compilation succeeded.
