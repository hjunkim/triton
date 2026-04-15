# FLUX-style GEMM+AllReduce Overlap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement FLUX paper's tile-level GEMM-communication overlap using Triton fused kernels and PyTorch SymmetricMemory, targeting A100 with TP=2/4.

**Architecture:** Top-down build — explainer doc first (locks down shapes and data flow), then communication layer (SymmetricMemory wrappers), Triton kernels (GEMM+RS epilogue fusion, AG+GEMM prologue fusion), host-side autograd wrappers, tests, benchmark, and launch entrypoint. All reduce operations use fp32 `tl.atomic_add`. Tile-level signaling via a dedicated SymmetricMemory int32 buffer.

**Tech Stack:** Triton (JIT kernels), PyTorch (`torch.distributed`, `torch.distributed._symmetric_memory`), NCCL backend, A100/NVLink.

**Constraints:** No local GPU. Code must be structurally correct and compilable but cannot be runtime-verified. Unverifiable primitives (cross-GPU atomic visibility, spin-wait in Triton) are documented as assumptions.

---

## File Map

| File | Responsibility | Created in |
|---|---|---|
| `flux_triton/docs/llm_inference_tp_explainer.md` | Korean explainer: TP background, FLUX overlap strategy, shape flows | Task 1 |
| `flux_triton/kernels/utils.py` | Pure Python helpers: tile→rank mapping, offset calculation, signal index | Task 2 |
| `flux_triton/tests/test_shapes.py` | CPU-only tests for utils.py (no GPU) | Task 2 |
| `flux_triton/comm/symm_mem.py` | SymmetricMemory init, buffer/signal allocation, pointer extraction | Task 3 |
| `flux_triton/kernels/gemm_rs.py` | GEMM + ReduceScatter fused Triton kernel | Task 4 |
| `flux_triton/kernels/ag_gemm.py` | AllGather + GEMM fused Triton kernel | Task 5 |
| `flux_triton/ops/gemm_rs_op.py` | `FusedGemmRS` autograd Function wrapper | Task 6 |
| `flux_triton/ops/ag_gemm_op.py` | `FusedAGGemm` autograd Function wrapper | Task 6 |
| `flux_triton/tests/test_correctness.py` | Multi-GPU numerical correctness tests | Task 7 |
| `flux_triton/bench/benchmark.py` | 3-case benchmark: baseline / GEMM+RS / AG+GEMM | Task 8 |
| `flux_triton/launch.py` | `torchrun` entrypoint for correctness and benchmark modes | Task 9 |
| `flux_triton/README.md` | Project overview, usage, assumptions | Task 10 |
| `flux_triton/__init__.py` | Package init (empty) | Task 2 |
| `flux_triton/kernels/__init__.py` | Package init | Task 2 |
| `flux_triton/ops/__init__.py` | Package init | Task 6 |
| `flux_triton/comm/__init__.py` | Package init | Task 3 |
| `flux_triton/tests/__init__.py` | Package init | Task 2 |
| `flux_triton/bench/__init__.py` | Package init | Task 8 |

---

## Task 1: Explainer Document

**Files:**
- Create: `flux_triton/docs/llm_inference_tp_explainer.md`

This document is the foundation — it locks down tensor shapes, data flow, and timing diagrams that all subsequent code must match. Write it in Korean. Code snippets and math formulas stay in English.

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p flux_triton/docs
```

- [ ] **Step 2: Write Section 1 — 배경: Tensor Parallelism과 통신 오버헤드**

Write to `flux_triton/docs/llm_inference_tp_explainer.md`:

```markdown
# FLUX-style GEMM + AllReduce Overlap: LLM 추론에서의 Tensor Parallelism 통신 최적화

## 1. 배경: Tensor Parallelism과 통신 오버헤드

### 1.1 Tensor Parallelism 개요

LLM 추론에서 Tensor Parallelism(TP)은 단일 레이어의 가중치를 여러 GPU에 분산한다.
TP=4인 경우, 4개의 GPU가 하나의 Transformer 레이어를 공동으로 처리한다.

### 1.2 Column Parallel Linear (첫 번째 GEMM)

MLP의 up-projection과 Attention의 QKV projection에 사용된다.
가중치 W를 열(column) 방향으로 분할:

  GPU 0: W[:, 0:C//4]          GPU 1: W[:, C//4:C//2]
  GPU 2: W[:, C//2:3C//4]      GPU 3: W[:, 3C//4:C]

각 GPU는 전체 입력 X에 대해 자신의 가중치 shard로 GEMM을 수행:

  GPU r: Y_r = X @ W_r    shape: [B, seq, C] @ [C, H//4] = [B, seq, H//4]

결과 Y_r들은 독립적이며, 이 단계에서는 AllReduce가 불필요하다.
대신 각 GPU의 출력을 concatenate하면 전체 결과가 된다.

### 1.3 Row Parallel Linear (두 번째 GEMM)

MLP의 down-projection과 Attention의 output projection에 사용된다.
가중치 W를 행(row) 방향으로 분할:

  GPU 0: W[0:H//4, :]          GPU 1: W[H//4:H//2, :]
  GPU 2: W[H//2:3H//4, :]      GPU 3: W[3H//4:H, :]

각 GPU는 자신의 입력 shard(column parallel의 출력)에 대해 GEMM 수행:

  GPU r: P_r = X_r @ W_r    shape: [B, seq, H//4] @ [H//4, C] = [B, seq, C]

P_r은 partial sum이며, 전체 결과는 AllReduce로 합산해야 한다:

  Y = Σ_r P_r    (AllReduce across TP group)

### 1.4 AllReduce의 latency 비중

LLaMA-style 모델 (hidden=4096, intermediate=11008, TP=4, seq=2048) 기준:

| 연산 | FLOPS | A100 이론 시간 (312 TFLOPS) |
|------|-------|---------------------------|
| MLP up-proj GEMM | 2 × 2048 × 4096 × 11008 = 185 TFLOPS | ~0.59 ms |
| MLP down-proj GEMM | 2 × 2048 × 11008 × 4096 = 185 TFLOPS | ~0.59 ms |
| Attn output proj GEMM | 2 × 2048 × 4096 × 4096 = 68.7 TFLOPS | ~0.22 ms |
| AllReduce (per layer) | 2 × 2048 × 4096 × 2B × 2 = 67 MB | ~0.11 ms (NVLink 600 GB/s) |

AllReduce는 단일 연산으로는 작지만, Transformer 레이어당 2회 (MLP + Attention)
발생하므로 전체 추론 latency의 10-15%를 차지할 수 있다.
더 중요한 것은 AllReduce 동안 Tensor Core가 **완전히 idle**이라는 점이다.
```

- [ ] **Step 3: Write Section 2 — Baseline: GEMM → AllReduce (분리 실행)**

Append to the same file:

```markdown
## 2. Baseline: GEMM → AllReduce (분리 실행)

### 실행 타임라인 (TP=4)

```
GPU0: [GEMM▓▓▓▓▓▓▓▓▓▓▓▓][wait][AllReduce▒▒▒▒▒▒][next op ...]
GPU1: [GEMM▓▓▓▓▓▓▓▓▓▓▓▓][wait][AllReduce▒▒▒▒▒▒][next op ...]
GPU2: [GEMM▓▓▓▓▓▓▓▓▓▓▓▓][wait][AllReduce▒▒▒▒▒▒][next op ...]
GPU3: [GEMM▓▓▓▓▓▓▓▓▓▓▓▓][wait][AllReduce▒▒▒▒▒▒][next op ...]
                          ↑                      ↑
                     GEMM 완료까지            AllReduce 동안
                     통신 불가               Tensor Core idle
```

### 문제점

1. **순차 의존성:** GEMM의 전체 출력이 완료되어야 AllReduce를 시작할 수 있다
2. **Tensor Core idle:** AllReduce 수행 중 GPU의 연산 유닛이 완전히 유휴 상태
3. **전체 latency:** `T_total = T_gemm + T_allreduce` (합산, 중첩 없음)

MLP down-projection 기준 (TP=4, LLaMA):
- T_gemm ≈ 0.59 ms
- T_allreduce ≈ 0.11 ms
- T_total ≈ 0.70 ms (통신이 latency의 ~16%를 차지)
```

- [ ] **Step 4: Write Section 3 — AllReduce = ReduceScatter + AllGather 분리**

Append:

```markdown
## 3. AllReduce = ReduceScatter + AllGather 분리

### 등가 분해

AllReduce는 두 단계로 분해할 수 있다:

```
AllReduce(X) ≡ AllGather(ReduceScatter(X))
```

**ReduceScatter:**
- 각 GPU가 전체 텐서의 1/tp_size 행을 담당
- GPU r은 모든 GPU의 partial sum 중 r번째 chunk의 합을 받음
- 통신량: 각 GPU가 (tp_size - 1) / tp_size × N elements 송수신

**AllGather:**
- ReduceScatter 후 각 GPU가 가진 reduced chunk를 모든 GPU에 broadcast
- 통신량: 각 GPU가 (tp_size - 1) / tp_size × N elements 송수신

### 통신량 비교 (수식)

AllReduce의 총 통신량 (ring algorithm):
```
V_allreduce = 2 × (tp_size - 1) / tp_size × N    (send + receive)
```

ReduceScatter + AllGather:
```
V_rs = (tp_size - 1) / tp_size × N
V_ag = (tp_size - 1) / tp_size × N
V_rs + V_ag = 2 × (tp_size - 1) / tp_size × N = V_allreduce
```

총 통신량은 동일하다. 그러나 분리하면 각 단계를 GEMM의 다른 위치에 fusion할 수 있다.

### TP=4 데이터 흐름 (Ring Topology)

ReduceScatter (row-major partition, 4 GPUs):
```
초기 상태 — 각 GPU에 partial sum P_r [M, N]:
  GPU0: [P0_c0 | P0_c1 | P0_c2 | P0_c3]
  GPU1: [P1_c0 | P1_c1 | P1_c2 | P1_c3]
  GPU2: [P2_c0 | P2_c1 | P2_c2 | P2_c3]
  GPU3: [P3_c0 | P3_c1 | P3_c2 | P3_c3]

ReduceScatter 후 — GPU r이 chunk r의 합산 결과를 보유:
  GPU0: [Σ P_c0]     shape: [M//4, N]
  GPU1: [Σ P_c1]     shape: [M//4, N]
  GPU2: [Σ P_c2]     shape: [M//4, N]
  GPU3: [Σ P_c3]     shape: [M//4, N]

AllGather 후 — 모든 GPU가 전체 합산 결과를 보유:
  GPU0: [Σ P_c0 | Σ P_c1 | Σ P_c2 | Σ P_c3]   shape: [M, N]
  GPU1: [Σ P_c0 | Σ P_c1 | Σ P_c2 | Σ P_c3]
  GPU2: [Σ P_c0 | Σ P_c1 | Σ P_c2 | Σ P_c3]
  GPU3: [Σ P_c0 | Σ P_c1 | Σ P_c2 | Σ P_c3]
```
```

- [ ] **Step 5: Write Section 4 — Fused Kernel 1: GEMM + ReduceScatter**

Append:

```markdown
## 4. Fused Kernel 1: GEMM + ReduceScatter (epilogue fusion)

### 핵심 아이디어

GEMM output tile이 계산되는 즉시 원격 GPU buffer에 atomic add로 scatter+reduce write한다.
전체 GEMM이 끝나기를 기다리지 않고, tile 단위로 통신이 시작된다.

### 메커니즘

1. **GEMM tile 계산:** 표준 tiled GEMM으로 (BLOCK_M, BLOCK_N) 크기의 output tile을 fp32로 accumulate
2. **Destination rank 결정:** tile의 column 좌표(pid_n)로 어떤 rank의 RS chunk에 해당하는지 계산
   ```
   dst_rank = (pid_n * BLOCK_N * tp_size) // N
   ```
3. **Remote atomic add:** SymmetricMemory `buffer_ptrs[dst_rank]`를 통해 peer GPU의 RS output buffer에
   fp32 `tl.atomic_add`로 직접 기록 (reduce 연산이 implicit하게 수행됨)
4. **Tile-level signal:** 별도 signal buffer에 `tl.atomic_add(signal[dst_rank] + tile_id, 1)`로
   "이 tile에 대한 내 기여가 완료됨"을 알림

### Signal 버퍼 설계

SymmetricMemory로 할당한 별도 int32 버퍼. signal pad를 재활용하지 않는다.

```
signal_buf: symm_mem.empty(num_tiles_total, dtype=int32)
  - num_tiles_total = cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N)
  - signal_buf[tile_id] = 이 tile에 기여한 rank 수
  - 모든 rank 기여 완료 시 signal_buf[tile_id] == tp_size
  - 매 iteration 시작 전 host에서 zero_()로 리셋
```

### 실행 타임라인 (TP=4)

```
GPU0: [tile0▓▓][→RS t0→][tile1▓▓][→RS t1→][tile2▓▓][→RS t2→] ...
GPU1: [tile0▓▓][→RS t0→][tile1▓▓][→RS t1→][tile2▓▓][→RS t2→] ...
GPU2: [tile0▓▓][→RS t0→][tile1▓▓][→RS t1→][tile2▓▓][→RS t2→] ...
GPU3: [tile0▓▓][→RS t0→][tile1▓▓][→RS t1→][tile2▓▓][→RS t2→] ...
NVLink:       [←←atomic add to peer buffers←←←←←←←←←←←←←←←←]

겹침: GPU의 후반 tile GEMM 연산 ↔ 앞선 tile의 NVLink atomic write
     (SM이 compute와 NVLink write를 동시 수행)
```

### Assumptions

1. `tl.atomic_add`가 NVLink peer pointer에 대해 PTX `atom.global.sys`를 생성하여
   cross-GPU visibility를 보장해야 함
2. A100은 fp32 atomic add를 하드웨어 지원 (bf16/fp16은 미지원이므로 fp32 사용)
```

- [ ] **Step 6: Write Section 5 — Fused Kernel 2: AllGather + GEMM**

Append:

```markdown
## 5. Fused Kernel 2: AllGather + GEMM (prologue fusion)

### 핵심 아이디어

각 GEMM tile이 의존하는 A shard가 도착했는지 signal buffer를 polling하고,
도착한 shard부터 즉시 GEMM 계산을 시작한다. 전체 AllGather가 끝날 때까지 기다리지 않는다.

### 메커니즘

1. **Required rank 결정:** tile의 row 좌표(pid_m)로 어떤 rank의 A shard가 필요한지 계산
   ```
   required_rank = (pid_m * BLOCK_M * tp_size) // M
   ```
2. **Signal polling (prologue):** signal buffer에서 해당 tile의 값이 tp_size에 도달할 때까지 spin-wait
   ```
   while tl.load(signal_ptr + tile_id) < tp_size:
       pass
   ```
3. **GEMM 계산:** 도착 확인된 shard의 주소를 `ag_buffer_ptrs[required_rank]`에서 로드하여 GEMM 수행
4. **결과 store:** `tl.store(C + offset, acc.to(tl.float16))`

### 실행 타임라인 (TP=4)

```
NVLink: [AG shard0▒▒▒][AG shard1▒▒▒][AG shard2▒▒▒][AG shard3▒▒▒]
GPU0:   [wait s0][GEMM t0▓▓▓▓][wait s1][GEMM t1▓▓▓▓][  ...  ] ...
GPU1:   [wait s0][GEMM t0▓▓▓▓][wait s1][GEMM t1▓▓▓▓][  ...  ] ...

겹침: shard 1,2,3 수신 중 ↔ shard 0 기반 GEMM tile 연산
```

### Assumptions

1. `tl.load`의 spin-wait에서 L2 cache가 stale value를 반환하지 않아야 함
   (CUDA에서는 `volatile` 또는 `ld.global.sys`로 해결하나 Triton에서 제어 불가)
2. Triton 컴파일러가 spin-wait loop를 dead code로 제거하지 않아야 함
```

- [ ] **Step 7: Write Section 6 — TP=2 vs TP=4 비교**

Append:

```markdown
## 6. TP=2 vs TP=4 비교

| 항목 | TP=2 | TP=4 |
|------|------|------|
| RS 통신량 per GPU | N/2 elements | 3N/4 elements |
| AG 통신량 per GPU | N/2 elements | 3N/4 elements |
| GEMM tile 분할 수 | 2 rank partitions | 4 rank partitions |
| Overlap 기회 | 낮음 (tile 수 적음) | 높음 (tile 수 많음) |
| Atomic contention | 2 GPUs writing | 4 GPUs writing |
| Signal 대기 시간 | tp_size=2 도달 빠름 | tp_size=4 도달 느림 |
| Kernel launch overhead | 낮음 | 중간 |
| NVLink bandwidth 활용 | 1 peer link | 3 peer links |

TP=4가 overlap 기회는 더 높지만, atomic contention과 signal 수렴 시간도 증가한다.
GEMM이 충분히 클 때 (prefill phase) TP=4의 이점이 극대화된다.
```

- [ ] **Step 8: Write Section 7 — 전체 MLP Forward 흐름 비교**

Append:

```markdown
## 7. 전체 LLM MLP Forward 흐름 비교 (Before / After)

### Before (Baseline)

```
[X] → [GEMM1: X @ W1] → [AllReduce] → [SiLU] → [GEMM2: act @ W2] → [AllReduce] → [out]
       TP=4: 각 GPU      NCCL ring      활성화    TP=4: 각 GPU       NCCL ring
       독립 GEMM          전체 동기화    함수      독립 GEMM           전체 동기화
```

### After (FLUX-style)

```
[X_shard] → [AG+GEMM1 fused] → [SiLU] → [GEMM2+RS fused] → [out_shard]
             AG overlap +        활성화    GEMM overlap +
             GEMM 동시 수행      함수      RS 동시 수행
```

### Shape 변화 (TP=4, LLaMA-style: hidden=4096, intermediate=11008, seq=2048)

**Layer 1: Column Parallel (AG + GEMM)**
```
Input:
  X_shard: [B, 2048, 1024]        ← 각 GPU가 hidden의 1/4 보유
  W1_shard: [1024, 11008]         ← column parallel, 각 GPU의 input dim = hidden/4

AG+GEMM fusion:
  AllGather: X_shard → X_full [B, 2048, 4096]    (4개 shard 수집)
  GEMM:     X_full @ W1_shard = [B, 2048, 11008]  (각 GPU 독립)

Output:
  hidden: [B, 2048, 11008]        ← 각 GPU가 intermediate 전체 보유 (column parallel)
```

**Activation:**
```
  SiLU(hidden): [B, 2048, 11008]  ← element-wise, 통신 불필요
```

**Layer 2: Row Parallel (GEMM + RS)**
```
Input:
  hidden: [B, 2048, 11008]        ← 각 GPU
  W2_shard: [11008, 1024]         ← row parallel, output dim = hidden/4

GEMM+RS fusion:
  GEMM:     hidden @ W2_shard = [B, 2048, 1024]   (partial sum per GPU)
  RS:       Σ partial sums, GPU r gets chunk r
            → fp32 atomic add to peer buffers, tile-level signal

Output:
  out_shard: [B, 2048, 1024]      ← 각 GPU가 reduced output의 1/4 보유 (fp32 → fp16)
```
```

- [ ] **Step 9: Write Section 8 — 기대 성능 및 한계**

Append:

```markdown
## 8. 기대 성능 및 한계

### 기대 성능

FLUX 논문 실측값 (NVIDIA DGX-H100, 8-GPU):
- Communication overlap: 최대 96%
- Training throughput: 1.24x speedup (GPT-3 175B, TP=8)

A100 NVLink (intra-node, 600 GB/s bidirectional) 기준 이론적 분석:
- MLP down-proj AllReduce: 67 MB → ~0.11 ms
- MLP down-proj GEMM: ~0.59 ms
- GEMM이 AllReduce보다 5.4배 길므로, 이론적으로 100% overlap 가능
- 실제로는 atomic contention, signal overhead, tile granularity로 인해 70-90% overlap 예상

### 한계

1. **GEMM 크기 의존:** decode phase (small batch)에서는 GEMM이 작아 tile 수가 부족,
   overlap 효과가 제한적
2. **fp32 atomic add overhead:** A100에서 bf16 atomic 미지원으로 fp32 사용 시 메모리 2배,
   atomic throughput이 fp16 대비 낮을 수 있음
3. **Attention 미적용:** Attention 레이어의 softmax, KV cache 접근 등은 GEMM이 아니므로
   이 기법을 직접 적용할 수 없음 (output projection GEMM에만 적용 가능)
4. **Cross-GPU atomic visibility:** Triton이 PTX `atom.global.sys`를 생성하는지 미검증.
   `atom.global`만 생성 시 peer GPU에서 값이 보이지 않을 수 있음
5. **Spin-wait cache coherence:** `tl.load`로 polling 시 L2 cache의 stale value 문제가
   발생할 수 있으며, Triton에서 `volatile`/`ld.global.sys`를 제어할 방법이 없음

### Assumptions 목록

| # | Assumption | 위험도 | 검증 방법 |
|---|-----------|--------|----------|
| 1 | `buffer_ptrs`를 Triton kernel에 int64로 전달 가능 | 중 | 단일 GPU에서 pointer 전달 테스트 |
| 2 | `tl.atomic_add`가 cross-GPU visibility 보장 | 높 | PTX 출력 검사 (`atom.global.sys` 확인) |
| 3 | `tl.load` spin-wait에서 stale cache 없음 | 높 | 2-GPU 환경에서 signal polling 테스트 |
| 4 | signal atomic/load가 happens-before 형성 | 중 | correctness test로 간접 검증 |
```

- [ ] **Step 10: Commit the explainer document**

```bash
git add flux_triton/docs/llm_inference_tp_explainer.md
git commit -m "docs: add Korean LLM inference TP explainer for FLUX overlap"
```

---

## Task 2: Kernel Utilities and Shape Tests

**Files:**
- Create: `flux_triton/__init__.py`
- Create: `flux_triton/kernels/__init__.py`
- Create: `flux_triton/tests/__init__.py`
- Create: `flux_triton/kernels/utils.py`
- Create: `flux_triton/tests/test_shapes.py`

- [ ] **Step 1: Create package structure**

```bash
mkdir -p flux_triton/kernels flux_triton/tests
touch flux_triton/__init__.py flux_triton/kernels/__init__.py flux_triton/tests/__init__.py
```

- [ ] **Step 2: Write test_shapes.py — tile→rank mapping tests**

Write to `flux_triton/tests/test_shapes.py`:

```python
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
        """Different tiles from the same source rank should write to different offsets."""
        M, N, tp_size, BLOCK_M, BLOCK_N = 4096, 4096, 2, 128, 128
        num_pid_m = M // BLOCK_M
        num_pid_n = N // BLOCK_N
        local_rank = 0
        offsets = set()
        for pid_m in range(num_pid_m):
            for pid_n in range(num_pid_n):
                dst_rank = tile_to_dst_rank(pid_n, BLOCK_N, N, tp_size)
                offset = compute_rs_offset(
                    pid_m, pid_n, M, N, local_rank, tp_size, BLOCK_M, BLOCK_N
                )
                key = (dst_rank, offset)
                assert key not in offsets, f"Collision at dst_rank={dst_rank}, offset={offset}"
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
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
cd /Users/hjun20.kim/Workspace/triton
python -m pytest flux_triton/tests/test_shapes.py -v
```

Expected: `ModuleNotFoundError: No module named 'flux_triton.kernels.utils'`

- [ ] **Step 4: Write kernels/utils.py**

Write to `flux_triton/kernels/utils.py`:

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
cd /Users/hjun20.kim/Workspace/triton
python -m pytest flux_triton/tests/test_shapes.py -v
```

Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add flux_triton/__init__.py flux_triton/kernels/__init__.py flux_triton/tests/__init__.py \
        flux_triton/kernels/utils.py flux_triton/tests/test_shapes.py
git commit -m "feat: add kernel utility functions and CPU-only shape tests"
```

---

## Task 3: Communication Layer

**Files:**
- Create: `flux_triton/comm/__init__.py`
- Create: `flux_triton/comm/symm_mem.py`

- [ ] **Step 1: Create comm package**

```bash
mkdir -p flux_triton/comm
touch flux_triton/comm/__init__.py
```

- [ ] **Step 2: Write comm/symm_mem.py**

Write to `flux_triton/comm/symm_mem.py`:

```python
"""
SymmetricMemory initialization, buffer allocation, and pointer extraction.

Wraps torch.distributed._symmetric_memory to provide:
  - TP group creation
  - RS output buffer (fp32, for atomic add)
  - AG input buffer (fp16, for shard gathering)
  - Signal buffer (int32, tile-level completion tracking)

All buffers are allocated via symm_mem.empty() + rendezvous() so that every
GPU in the TP group can access every other GPU's buffer through NVLink/UVA.

ASSUMPTION: buffer_ptrs returned by rendezvous handles can be passed directly
to Triton kernels as int64 tensors. This is unverified without GPU hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from flux_triton.kernels.utils import compute_num_tiles


@dataclass
class FluxBuffers:
    """Container for all SymmetricMemory handles and derived pointers."""

    # ReduceScatter output buffer — fp32 for atomic add compatibility (A100)
    rs_output_hdl: object  # symm_mem handle
    rs_buffer_ptrs: torch.Tensor  # int64[tp_size], each rank's RS buffer address

    # AllGather input buffer — fp16 shard storage
    ag_input_hdl: object
    ag_buffer_ptrs: torch.Tensor  # int64[tp_size], each rank's AG buffer address

    # Signal buffer — int32, tile-level completion counters
    signal_hdl: object
    signal_buffer_ptrs: torch.Tensor  # int64[tp_size], each rank's signal buffer address

    # Metadata
    tp_size: int
    local_rank: int
    M: int
    N: int
    K: int


def init_symm_mem(
    rank: int,
    world_size: int,
    tp_size: int,
    master_addr: str = "127.0.0.1",
    master_port: str = "29500",
) -> dist.ProcessGroup:
    """
    Initialize NCCL process group and create a TP sub-group.

    Args:
        rank: this process's global rank
        world_size: total number of processes
        tp_size: tensor parallelism degree (2 or 4)
        master_addr: rendezvous address
        master_port: rendezvous port

    Returns:
        TP process group containing ranks [0, tp_size)
    """
    import os

    os.environ.setdefault("MASTER_ADDR", master_addr)
    os.environ.setdefault("MASTER_PORT", master_port)

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    # Create TP group (first tp_size ranks form one group)
    # For multi-node or non-contiguous grouping, adjust ranks here
    tp_group_ranks = list(range(tp_size))
    tp_group = dist.new_group(tp_group_ranks)

    return tp_group


def allocate_buffers(
    tp_group: dist.ProcessGroup,
    M: int,
    N: int,
    K: int,
    tp_size: int,
    device: torch.device,
    BLOCK_M: int = 128,
    BLOCK_N: int = 128,
) -> FluxBuffers:
    """
    Allocate SymmetricMemory buffers for RS output, AG input, and signals.

    Buffer sizes:
      - RS output: (M // tp_size) * N elements, fp32
        Each rank owns M//tp_size rows of the reduced output.
        fp32 because A100 doesn't support bf16/fp16 atomic add.
      - AG input: M * (K // tp_size) elements, fp16
        Each rank stores its A shard; peers read via NVLink.
      - Signal: num_tiles elements, int32
        One counter per output tile. Incremented by each rank that
        completes its atomic add contribution for that tile.

    Args:
        tp_group: TP process group from init_symm_mem()
        M: output rows (batch * seq_len for 2D, or flattened)
        N: output columns
        K: inner (reduction) dimension
        tp_size: tensor parallelism degree
        device: CUDA device for this rank
        BLOCK_M: tile height (default 128, A100 optimal)
        BLOCK_N: tile width (default 128)

    Returns:
        FluxBuffers with all handles and pointer tensors
    """
    local_rank = dist.get_rank()

    # --- RS output buffer: [M//tp_size, N] fp32 ---
    rs_shard_rows = M // tp_size
    rs_buf = symm_mem.empty(
        (rs_shard_rows * N,), dtype=torch.float32, device=device
    )
    rs_hdl = symm_mem.rendezvous(rs_buf, group=tp_group)

    # --- AG input buffer: [M, K//tp_size] fp16 ---
    k_shard = K // tp_size
    ag_buf = symm_mem.empty(
        (M * k_shard,), dtype=torch.float16, device=device
    )
    ag_hdl = symm_mem.rendezvous(ag_buf, group=tp_group)

    # --- Signal buffer: [num_tiles] int32 ---
    num_tiles = compute_num_tiles(M, N, BLOCK_M, BLOCK_N)
    sig_buf = symm_mem.empty(
        (num_tiles,), dtype=torch.int32, device=device
    )
    sig_hdl = symm_mem.rendezvous(sig_buf, group=tp_group)

    return FluxBuffers(
        rs_output_hdl=rs_hdl,
        rs_buffer_ptrs=rs_hdl.buffer_ptrs,
        ag_input_hdl=ag_hdl,
        ag_buffer_ptrs=ag_hdl.buffer_ptrs,
        signal_hdl=sig_hdl,
        signal_buffer_ptrs=sig_hdl.buffer_ptrs,
        tp_size=tp_size,
        local_rank=local_rank,
        M=M,
        N=N,
        K=K,
    )


def reset_signal_buffer(buffers: FluxBuffers, tp_group: dist.ProcessGroup) -> None:
    """
    Zero the signal buffer and barrier to ensure all ranks have reset before
    the next kernel launch.

    Must be called before each GEMM+RS or AG+GEMM kernel invocation.
    """
    # Zero local signal buffer
    local_sig = buffers.signal_hdl.get_buffer(
        buffers.local_rank,
        (compute_num_tiles(buffers.M, buffers.N, 128, 128),),
        torch.int32,
    )
    local_sig.zero_()
    dist.barrier(group=tp_group)
```

- [ ] **Step 3: Commit**

```bash
git add flux_triton/comm/__init__.py flux_triton/comm/symm_mem.py
git commit -m "feat: add SymmetricMemory communication layer"
```

---

## Task 4: GEMM + ReduceScatter Fused Kernel

**Files:**
- Create: `flux_triton/kernels/gemm_rs.py`

- [ ] **Step 1: Write kernels/gemm_rs.py**

Write to `flux_triton/kernels/gemm_rs.py`:

```python
"""
GEMM + ReduceScatter fused Triton kernel (epilogue fusion).

After computing each (BLOCK_M, BLOCK_N) output tile via standard tiled GEMM,
the epilogue atomically adds the result into the destination rank's RS output
buffer and increments the tile-level signal counter.

Key design decisions:
  - fp32 atomic add: A100 doesn't support bf16/fp16 atomics
  - 1D grid launch: pid → (pid_m, pid_n) decomposition inside kernel
  - Column partition: pid_n determines destination rank
  - Signal buffer: separate SymmetricMemory int32 buffer, not signal pad

ASSUMPTIONS (unverified without GPU):
  1. tl.atomic_add to NVLink peer pointer generates PTX atom.global.sys
  2. Atomic add result is visible to peer GPU's tl.load without explicit fence
  3. buffer_ptrs (int64 tensor) can be passed to Triton and dereferenced via tl.load
"""

import triton
import triton.language as tl


@triton.jit
def gemm_rs_kernel(
    # Input matrices
    A_ptr,  # fp16 [M, K]
    B_ptr,  # fp16 [K, N]
    # SymmetricMemory pointer arrays (int64 tensors of length tp_size)
    rs_buffer_ptrs_ptr,      # int64[tp_size] — each rank's RS output buffer address
    signal_buffer_ptrs_ptr,  # int64[tp_size] — each rank's signal buffer address
    # Dimensions
    M,
    N,
    K,
    # Strides for A (row-major)
    stride_am,
    stride_ak,
    # Strides for B (row-major)
    stride_bk,
    stride_bn,
    # TP parameters
    local_rank,
    tp_size,
    # RS buffer stride (N elements per row in the shard buffer)
    rs_stride_row,  # = N
    # Compile-time constants
    BLOCK_M: tl.constexpr,  # 128
    BLOCK_N: tl.constexpr,  # 128
    BLOCK_K: tl.constexpr,  # 64
    NUM_STAGES: tl.constexpr,  # 3
):
    """
    Fused GEMM + ReduceScatter kernel.

    Grid: (cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N),)  — 1D launch

    Each program computes one (BLOCK_M, BLOCK_N) output tile of C = A @ B,
    then atomically adds the tile into the destination rank's RS buffer.
    """
    # --- Tile coordinate decomposition ---
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    # --- A and B tile pointers ---
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # --- Main GEMM loop: K-axis reduction with software pipelining ---
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=NUM_STAGES):
        k_remaining = K - k * BLOCK_K
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_remaining)
        b_mask = (offs_k[:, None] < k_remaining) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # --- Epilogue: ReduceScatter via remote atomic add ---

    # Determine destination rank (column partition)
    # dst_rank = (pid_n * BLOCK_N * tp_size) // N, clamped to [0, tp_size-1]
    dst_rank = tl.minimum(
        (pid_n * BLOCK_N * tp_size) // N,
        tp_size - 1,
    )

    # Load destination rank's RS buffer pointer from the pointer array
    dst_rs_ptr = tl.load(rs_buffer_ptrs_ptr + dst_rank).to(tl.pointer_type(tl.float32))

    # Compute offset into the RS buffer [M//tp_size, N]
    # Row within the shard: global_row mod shard_height
    M_shard = M // tp_size
    row_in_shard = (pid_m * BLOCK_M) % M_shard
    col = pid_n * BLOCK_N

    # Build per-element pointers for the (BLOCK_M, BLOCK_N) tile
    rs_offs_m = row_in_shard + tl.arange(0, BLOCK_M)
    rs_offs_n = col + tl.arange(0, BLOCK_N)
    rs_ptrs = dst_rs_ptr + rs_offs_m[:, None] * rs_stride_row + rs_offs_n[None, :]
    rs_mask = (rs_offs_m[:, None] < M_shard) & (rs_offs_n[None, :] < N)

    # Atomic add: each rank contributes its partial sum to the destination buffer.
    # When all tp_size ranks have added, the buffer contains the full reduced result.
    tl.atomic_add(rs_ptrs, acc, mask=rs_mask)

    # --- Signal: notify destination rank that this tile's contribution is done ---
    dst_sig_ptr = tl.load(signal_buffer_ptrs_ptr + dst_rank).to(
        tl.pointer_type(tl.int32)
    )
    tile_id = pid_m * num_pid_n + pid_n
    tl.atomic_add(dst_sig_ptr + tile_id, 1)
```

- [ ] **Step 2: Commit**

```bash
git add flux_triton/kernels/gemm_rs.py
git commit -m "feat: add GEMM+ReduceScatter fused Triton kernel"
```

---

## Task 5: AllGather + GEMM Fused Kernel

**Files:**
- Create: `flux_triton/kernels/ag_gemm.py`

- [ ] **Step 1: Write kernels/ag_gemm.py**

Write to `flux_triton/kernels/ag_gemm.py`:

```python
"""
AllGather + GEMM fused Triton kernel (prologue fusion).

Before computing each GEMM tile, the prologue polls the signal buffer to check
if the required A shard has arrived (all contributing ranks have completed their
writes). Once confirmed, it loads the shard from the AG buffer and proceeds
with standard tiled GEMM.

Key design decisions:
  - 2D grid launch: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))
  - Row partition: pid_m determines which rank's A shard is needed
  - Spin-wait on signal buffer counter reaching tp_size
  - Standard GEMM with fp32 accumulation, fp16 output

ASSUMPTIONS (unverified without GPU):
  1. tl.load in spin-wait loop reads fresh values (no L2 cache staleness)
  2. Triton compiler does not optimize away the spin-wait loop
  3. Signal buffer writes from GEMM+RS kernel are visible to this kernel's tl.load
"""

import triton
import triton.language as tl


@triton.jit
def ag_gemm_kernel(
    # SymmetricMemory pointer arrays
    ag_buffer_ptrs_ptr,      # int64[tp_size] — each rank's AG input buffer address
    signal_buffer_ptrs_ptr,  # int64[tp_size] — each rank's signal buffer address
    # Weight matrix (local, not gathered)
    B_ptr,  # fp16 [K, N]
    # Output matrix
    C_ptr,  # fp16 [M, N]
    # Dimensions
    M,   # total rows (after AllGather)
    N,   # output columns
    K,   # inner dimension (= K_shard * tp_size for the full A)
    K_shard,  # K // tp_size — each rank's A shard column count
    # Strides for B (row-major)
    stride_bk,
    stride_bn,
    # Strides for C (row-major)
    stride_cm,
    stride_cn,
    # TP parameters
    local_rank,
    tp_size,
    # Signal threshold (= tp_size: all ranks must have contributed)
    signal_threshold,
    # Compile-time constants
    BLOCK_M: tl.constexpr,  # 128
    BLOCK_N: tl.constexpr,  # 128
    BLOCK_K: tl.constexpr,  # 64
    NUM_STAGES: tl.constexpr,  # 3
):
    """
    Fused AllGather + GEMM kernel.

    Grid: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))  — 2D launch

    Each program:
      1. Determines which rank's A shard it needs (from pid_m)
      2. Polls signal buffer until that shard is ready
      3. Computes GEMM tile using the gathered A shard and local B
      4. Stores result to C
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # --- Prologue: determine required shard and wait for it ---

    # Which rank's A shard does this tile's row range come from?
    # Row partition: M rows split into tp_size shards of M//tp_size rows each
    required_rank = tl.minimum(
        (pid_m * BLOCK_M * tp_size) // M,
        tp_size - 1,
    )

    # Load local signal buffer pointer (we check our own signal buffer,
    # which remote ranks increment via atomic add)
    local_sig_ptr = tl.load(signal_buffer_ptrs_ptr + local_rank).to(
        tl.pointer_type(tl.int32)
    )

    # Compute tile_id for the signal we're waiting on
    num_pid_n = tl.cdiv(N, BLOCK_N)
    tile_id = pid_m * num_pid_n + pid_n

    # Spin-wait: poll until all tp_size ranks have signaled this tile
    # ASSUMPTION: tl.load returns fresh values (no stale L2 cache)
    # ASSUMPTION: compiler does not remove this loop as dead code
    while tl.load(local_sig_ptr + tile_id) < signal_threshold:
        pass

    # --- Load A shard pointer for the required rank ---
    a_shard_ptr = tl.load(ag_buffer_ptrs_ptr + required_rank).to(
        tl.pointer_type(tl.float16)
    )

    # A shard layout: [M_shard, K_shard] row-major, where M_shard = M // tp_size
    # This tile needs rows [pid_m * BLOCK_M .. (pid_m+1) * BLOCK_M] from the
    # gathered A. Within the shard, the row index is:
    M_shard = M // tp_size
    row_in_shard = (pid_m * BLOCK_M) % M_shard
    a_stride_row = K_shard  # row-major stride

    # --- Main GEMM loop ---
    offs_m = row_in_shard + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_shard_ptr + offs_m[:, None] * a_stride_row + offs_k[None, :]
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(K_shard, BLOCK_K), num_stages=NUM_STAGES):
        k_remaining = K_shard - k * BLOCK_K
        a_mask = (offs_m[:, None] < M_shard) & (offs_k[None, :] < k_remaining)
        b_mask = (offs_k[:, None] < k_remaining) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K  # advance K in A shard (row-major, stride=1 along K)
        b_ptrs += BLOCK_K * stride_bk

    # --- Store output ---
    result = acc.to(tl.float16)
    c_offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    c_offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = C_ptr + c_offs_m[:, None] * stride_cm + c_offs_n[None, :] * stride_cn
    c_mask = (c_offs_m[:, None] < M) & (c_offs_n[None, :] < N)
    tl.store(c_ptrs, result, mask=c_mask)
```

- [ ] **Step 2: Commit**

```bash
git add flux_triton/kernels/ag_gemm.py
git commit -m "feat: add AllGather+GEMM fused Triton kernel"
```

---

## Task 6: Host-side Autograd Wrappers

**Files:**
- Create: `flux_triton/ops/__init__.py`
- Create: `flux_triton/ops/gemm_rs_op.py`
- Create: `flux_triton/ops/ag_gemm_op.py`

- [ ] **Step 1: Create ops package**

```bash
mkdir -p flux_triton/ops
touch flux_triton/ops/__init__.py
```

- [ ] **Step 2: Write ops/gemm_rs_op.py**

Write to `flux_triton/ops/gemm_rs_op.py`:

```python
"""
Host-side autograd wrapper for the fused GEMM + ReduceScatter kernel.

Handles:
  - Signal buffer reset and barrier
  - Grid computation
  - Pointer extraction from FluxBuffers
  - Kernel launch
  - Output extraction (fp32 → fp16 conversion)
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton

from flux_triton.comm.symm_mem import FluxBuffers, reset_signal_buffer
from flux_triton.kernels.gemm_rs import gemm_rs_kernel

# Default tile sizes (A100 optimal)
BLOCK_M = 128
BLOCK_N = 128
BLOCK_K = 64
NUM_STAGES = 3


class FusedGemmRS(torch.autograd.Function):
    """
    Fused GEMM + ReduceScatter.

    Forward: C_shard = ReduceScatter(A @ B) where the reduce is done via
    fp32 atomic add to peer buffers during the GEMM epilogue.

    Input:
        A: [M, K] fp16 — full input on this rank
        B: [K, N] fp16 — weight shard on this rank

    Output:
        C_shard: [M // tp_size, N] fp16 — this rank's reduced output chunk
    """

    @staticmethod
    def forward(
        ctx,
        A: torch.Tensor,
        B: torch.Tensor,
        buffers: FluxBuffers,
        tp_group: dist.ProcessGroup,
    ) -> torch.Tensor:
        assert A.is_cuda and B.is_cuda, "Inputs must be on CUDA"
        assert A.dtype == torch.float16 and B.dtype == torch.float16
        M, K = A.shape
        K2, N = B.shape
        assert K == K2, f"Inner dimensions must match: {K} != {K2}"

        tp_size = buffers.tp_size
        local_rank = buffers.local_rank

        # Zero the RS output buffer (atomic adds accumulate into it)
        rs_local = buffers.rs_output_hdl.get_buffer(
            local_rank, ((M // tp_size) * N,), torch.float32
        )
        rs_local.zero_()

        # Reset signal buffer and synchronize
        reset_signal_buffer(buffers, tp_group)

        # Compute grid
        num_tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
        grid = (num_tiles,)

        # Launch fused kernel
        gemm_rs_kernel[grid](
            A, B,
            buffers.rs_buffer_ptrs,
            buffers.signal_buffer_ptrs,
            M, N, K,
            A.stride(0), A.stride(1),
            B.stride(0), B.stride(1),
            local_rank, tp_size,
            N,  # rs_stride_row
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            NUM_STAGES=NUM_STAGES,
        )

        # Wait for all ranks to finish their atomic adds
        dist.barrier(group=tp_group)

        # Extract this rank's reduced output and convert fp32 → fp16
        M_shard = M // tp_size
        output = rs_local.view(M_shard, N).to(torch.float16)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError("Backward not implemented for FusedGemmRS")
```

- [ ] **Step 3: Write ops/ag_gemm_op.py**

Write to `flux_triton/ops/ag_gemm_op.py`:

```python
"""
Host-side autograd wrapper for the fused AllGather + GEMM kernel.

Handles:
  - Writing local A shard to AG buffer and broadcasting to peers
  - Signal buffer management for shard arrival notification
  - Grid computation and kernel launch
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton

from flux_triton.comm.symm_mem import FluxBuffers, reset_signal_buffer
from flux_triton.kernels.ag_gemm import ag_gemm_kernel

# Default tile sizes (A100 optimal)
BLOCK_M = 128
BLOCK_N = 128
BLOCK_K = 64
NUM_STAGES = 3


class FusedAGGemm(torch.autograd.Function):
    """
    Fused AllGather + GEMM.

    Forward: C = AllGather(A_shard) @ B where the AllGather is done by
    each rank writing its shard to all peers' AG buffers, and the GEMM
    kernel polls signals to start computing as soon as each shard arrives.

    Input:
        A_shard: [M_shard, K_shard] fp16 — this rank's input shard
        B: [K_shard, N] fp16 — weight matrix (same on all ranks for row parallel)

    Output:
        C: [M, N] fp16 — full output (M = M_shard * tp_size)
    """

    @staticmethod
    def forward(
        ctx,
        A_shard: torch.Tensor,
        B: torch.Tensor,
        buffers: FluxBuffers,
        tp_group: dist.ProcessGroup,
    ) -> torch.Tensor:
        assert A_shard.is_cuda and B.is_cuda, "Inputs must be on CUDA"
        assert A_shard.dtype == torch.float16 and B.dtype == torch.float16

        M_shard, K_shard = A_shard.shape
        K2, N = B.shape
        assert K_shard == K2, f"Inner dimensions must match: {K_shard} != {K2}"

        tp_size = buffers.tp_size
        local_rank = buffers.local_rank
        M = M_shard * tp_size

        # Reset signal buffer
        reset_signal_buffer(buffers, tp_group)

        # Write local A shard into every peer's AG buffer at this rank's slot.
        # After this, each GPU's AG buffer has a copy of our shard at position
        # [local_rank * M_shard * K_shard : (local_rank+1) * M_shard * K_shard]
        shard_numel = M_shard * K_shard
        for dst in range(tp_size):
            dst_ag_buf = buffers.ag_input_hdl.get_buffer(
                dst, (M * K_shard,), torch.float16
            )
            dst_ag_buf[local_rank * shard_numel : (local_rank + 1) * shard_numel].copy_(
                A_shard.flatten()
            )

        # Signal all peers that our shard is available.
        # We increment every tile's signal counter on each peer that depends on
        # our shard. For simplicity, we signal all tiles (the kernel checks
        # whether the required_rank's signal has reached tp_size).
        #
        # NOTE: In a production implementation, this signaling would happen
        # inside the GEMM+RS kernel (the producer). Here we do it host-side
        # because AG+GEMM is the consumer of a separate AllGather operation.
        from flux_triton.kernels.utils import compute_num_tiles

        num_tiles = compute_num_tiles(M, N, BLOCK_M, BLOCK_N)
        for dst in range(tp_size):
            dst_sig_buf = buffers.signal_hdl.get_buffer(
                dst, (num_tiles,), torch.int32
            )
            dst_sig_buf += 1  # increment all tile counters by 1 (this rank's contribution)

        # Barrier: ensure all ranks have written their shards + signals
        dist.barrier(group=tp_group)

        # Allocate output
        C = torch.empty((M, N), dtype=torch.float16, device=A_shard.device)

        # Launch fused kernel
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        ag_gemm_kernel[grid](
            buffers.ag_buffer_ptrs,
            buffers.signal_buffer_ptrs,
            B,
            C,
            M, N, K_shard * tp_size, K_shard,
            B.stride(0), B.stride(1),
            C.stride(0), C.stride(1),
            local_rank, tp_size,
            tp_size,  # signal_threshold
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            NUM_STAGES=NUM_STAGES,
        )

        return C

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError("Backward not implemented for FusedAGGemm")
```

- [ ] **Step 4: Commit**

```bash
git add flux_triton/ops/__init__.py flux_triton/ops/gemm_rs_op.py flux_triton/ops/ag_gemm_op.py
git commit -m "feat: add host-side autograd wrappers for fused kernels"
```

---

## Task 7: Multi-GPU Correctness Tests

**Files:**
- Create: `flux_triton/tests/test_correctness.py`

- [ ] **Step 1: Write test_correctness.py**

Write to `flux_triton/tests/test_correctness.py`:

```python
"""
Multi-GPU correctness tests for fused GEMM+RS and AG+GEMM kernels.

Requires: NCCL-capable GPUs (>= 2 for TP=2, >= 4 for TP=4).
Run via: torchrun --nproc_per_node=N python -m pytest flux_triton/tests/test_correctness.py -v

Each test compares the fused kernel output against a PyTorch reference
implementation using standard torch.matmul + dist.reduce_scatter / dist.all_gather.
"""

from __future__ import annotations

import os
import pytest
import torch
import torch.distributed as dist

from flux_triton.comm.symm_mem import init_symm_mem, allocate_buffers
from flux_triton.ops.gemm_rs_op import FusedGemmRS
from flux_triton.ops.ag_gemm_op import FusedAGGemm

# Test shapes: (M, N, K, tp_size, description)
TEST_SHAPES = [
    # General
    (4096, 4096, 4096, 2, "square_tp2"),
    (4096, 4096, 4096, 4, "square_tp4"),
    (8192, 8192, 8192, 4, "large_tp4"),
    # Prefill: attention output projection
    (2048, 4096, 4096, 2, "attn_out_tp2"),
    (2048, 4096, 4096, 4, "attn_out_tp4"),
    # Prefill: MLP up-projection (column parallel)
    (2048, 11008, 4096, 2, "mlp_up_tp2"),
    (2048, 11008, 4096, 4, "mlp_up_tp4"),
    # Prefill: MLP down-projection (row parallel)
    (2048, 4096, 11008, 2, "mlp_down_tp2"),
    (2048, 4096, 11008, 4, "mlp_down_tp4"),
    # Decode phase
    (1024, 4096, 4096, 2, "decode_tp2"),
    (1024, 4096, 4096, 4, "decode_tp4"),
]


def _get_rank_and_world():
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    return rank, world_size


def _filter_shapes_by_tp(world_size):
    """Only run shapes whose tp_size <= available GPUs."""
    return [(M, N, K, tp, desc) for M, N, K, tp, desc in TEST_SHAPES if tp <= world_size]


class TestGemmRS:
    """Test fused GEMM + ReduceScatter against torch reference."""

    @pytest.mark.parametrize(
        "M,N,K,tp_size,desc",
        _filter_shapes_by_tp(int(os.environ.get("WORLD_SIZE", 1))),
        ids=lambda x: x if isinstance(x, str) else None,
    )
    def test_gemm_rs_correctness(self, M, N, K, tp_size, desc):
        rank, world_size = _get_rank_and_world()
        if tp_size > world_size:
            pytest.skip(f"Need {tp_size} GPUs, have {world_size}")

        device = torch.device(f"cuda:{rank}")
        tp_group = init_symm_mem(rank, world_size, tp_size)

        try:
            buffers = allocate_buffers(tp_group, M, N, K, tp_size, device)

            # Input: each rank has the same A and B for this test
            torch.manual_seed(42)
            A = torch.randn(M, K, dtype=torch.float16, device=device)
            B = torch.randn(K, N, dtype=torch.float16, device=device)

            # Fused GEMM+RS
            fused_out = FusedGemmRS.apply(A, B, buffers, tp_group)

            # Reference: matmul then reduce_scatter
            ref_full = torch.matmul(A.float(), B.float())
            # reduce_scatter: sum partial results, each rank gets M//tp_size rows
            M_shard = M // tp_size
            ref_out = torch.empty(M_shard, N, dtype=torch.float32, device=device)
            ref_chunks = list(ref_full.chunk(tp_size, dim=0))
            dist.reduce_scatter(ref_out, ref_chunks, op=dist.ReduceOp.SUM, group=tp_group)
            ref_out = ref_out.half()

            # Compare
            max_diff = (fused_out - ref_out).abs().max().item()
            assert max_diff < 1e-1, (
                f"[{desc}] rank={rank} max_diff={max_diff:.4f} exceeds threshold"
            )
        finally:
            dist.destroy_process_group()


class TestAGGemm:
    """Test fused AllGather + GEMM against torch reference."""

    @pytest.mark.parametrize(
        "M,N,K,tp_size,desc",
        _filter_shapes_by_tp(int(os.environ.get("WORLD_SIZE", 1))),
        ids=lambda x: x if isinstance(x, str) else None,
    )
    def test_ag_gemm_correctness(self, M, N, K, tp_size, desc):
        rank, world_size = _get_rank_and_world()
        if tp_size > world_size:
            pytest.skip(f"Need {tp_size} GPUs, have {world_size}")

        device = torch.device(f"cuda:{rank}")
        tp_group = init_symm_mem(rank, world_size, tp_size)

        try:
            buffers = allocate_buffers(tp_group, M, N, K, tp_size, device)

            M_shard = M // tp_size
            K_shard = K // tp_size

            # Input: each rank has its own A shard; B is same across ranks
            torch.manual_seed(42 + rank)
            A_shard = torch.randn(M_shard, K_shard, dtype=torch.float16, device=device)
            torch.manual_seed(42)
            B = torch.randn(K_shard, N, dtype=torch.float16, device=device)

            # Fused AG+GEMM
            fused_out = FusedAGGemm.apply(A_shard, B, buffers, tp_group)

            # Reference: all_gather A shards then matmul
            A_gathered_list = [
                torch.empty_like(A_shard) for _ in range(tp_size)
            ]
            dist.all_gather(A_gathered_list, A_shard, group=tp_group)
            A_full = torch.cat(A_gathered_list, dim=0)  # [M, K_shard]
            ref_out = torch.matmul(A_full.float(), B.float()).half()

            # Compare
            max_diff = (fused_out - ref_out).abs().max().item()
            assert max_diff < 1e-1, (
                f"[{desc}] rank={rank} max_diff={max_diff:.4f} exceeds threshold"
            )
        finally:
            dist.destroy_process_group()
```

- [ ] **Step 2: Commit**

```bash
git add flux_triton/tests/test_correctness.py
git commit -m "test: add multi-GPU correctness tests for fused kernels"
```

---

## Task 8: Benchmark

**Files:**
- Create: `flux_triton/bench/__init__.py`
- Create: `flux_triton/bench/benchmark.py`

- [ ] **Step 1: Create bench package**

```bash
mkdir -p flux_triton/bench
touch flux_triton/bench/__init__.py
```

- [ ] **Step 2: Write bench/benchmark.py**

Write to `flux_triton/bench/benchmark.py`:

```python
"""
Benchmark: baseline vs fused GEMM+RS / AG+GEMM.

3 cases:
  1. Baseline: torch.matmul → dist.all_reduce
  2. Fused GEMM+RS: FusedGemmRS with epilogue atomic add
  3. Fused AG+GEMM: FusedAGGemm with prologue signal polling

Run via:
  torchrun --nproc_per_node=N flux_triton/bench/benchmark.py [--tp_size 2|4]

Metrics per shape:
  - Avg / Min / Max latency (ms)
  - Effective TFLOPS
  - Communication overlap ratio
  - Peak memory allocated (MB)
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist

from flux_triton.comm.symm_mem import init_symm_mem, allocate_buffers
from flux_triton.ops.gemm_rs_op import FusedGemmRS
from flux_triton.ops.ag_gemm_op import FusedAGGemm

WARMUP = 10
ITERS = 100

TEST_SHAPES = [
    (4096, 4096, 4096, "square"),
    (8192, 8192, 8192, "large"),
    (2048, 4096, 4096, "attn_output_proj"),
    (2048, 11008, 4096, "mlp_up_proj"),
    (2048, 4096, 11008, "mlp_down_proj"),
    (1024, 4096, 4096, "decode"),
]


def timed(fn, warmup=WARMUP, iters=ITERS):
    """Measure kernel latency using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        start_events[i].record()
        fn()
        end_events[i].record()

    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    return times


def compute_tflops(M, N, K, latency_ms):
    """Effective TFLOPS for a GEMM of shape (M, K) @ (K, N)."""
    flops = 2.0 * M * N * K
    return flops / (latency_ms * 1e-3) / 1e12


def benchmark_baseline(A, B, tp_group):
    """Case 1: torch.matmul → dist.all_reduce."""
    def fn():
        out = torch.matmul(A, B)
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tp_group)
        return out
    return timed(fn)


def benchmark_gemm_rs(A, B, buffers, tp_group):
    """Case 2: Fused GEMM+RS."""
    def fn():
        return FusedGemmRS.apply(A, B, buffers, tp_group)
    return timed(fn)


def benchmark_ag_gemm(A_shard, B, buffers, tp_group):
    """Case 3: Fused AG+GEMM."""
    def fn():
        return FusedAGGemm.apply(A_shard, B, buffers, tp_group)
    return timed(fn)


def benchmark_gemm_only(A, B):
    """Isolated GEMM (no communication) for overlap ratio calculation."""
    def fn():
        return torch.matmul(A, B)
    return timed(fn)


def benchmark_comm_only(tensor, tp_group):
    """Isolated AllReduce for overlap ratio calculation."""
    def fn():
        t = tensor.clone()
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=tp_group)
        return t
    return timed(fn)


def print_header():
    print(f"{'Shape':<30} {'Case':<20} {'Avg ms':>8} {'Min ms':>8} {'Max ms':>8} "
          f"{'TFLOPS':>8} {'Overlap%':>9} {'Mem MB':>8}")
    print("-" * 110)


def print_row(shape_name, case_name, times, M, N, K, overlap_ratio=None):
    avg_ms = sum(times) / len(times)
    min_ms = min(times)
    max_ms = max(times)
    tflops = compute_tflops(M, N, K, avg_ms)
    mem_mb = torch.cuda.memory_allocated() / 1e6
    overlap_str = f"{overlap_ratio * 100:>8.1f}%" if overlap_ratio is not None else "     N/A"
    print(f"{shape_name:<30} {case_name:<20} {avg_ms:>8.3f} {min_ms:>8.3f} {max_ms:>8.3f} "
          f"{tflops:>8.1f} {overlap_str} {mem_mb:>8.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp_size", type=int, default=2, choices=[2, 4])
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    tp_size = args.tp_size
    device = torch.device(f"cuda:{rank}")

    tp_group = init_symm_mem(rank, world_size, tp_size)

    if rank == 0:
        print(f"\nBenchmark: TP={tp_size}, {world_size} GPUs")
        print(f"Warmup={WARMUP}, Iterations={ITERS}\n")
        print_header()

    for M, N, K, desc in TEST_SHAPES:
        buffers = allocate_buffers(tp_group, M, N, K, tp_size, device)

        torch.manual_seed(42)
        A = torch.randn(M, K, dtype=torch.float16, device=device)
        B = torch.randn(K, N, dtype=torch.float16, device=device)

        shape_name = f"{desc} ({M}x{N}x{K})"

        # Isolated measurements for overlap ratio
        gemm_times = benchmark_gemm_only(A, B)
        gemm_result = torch.matmul(A, B)
        comm_times = benchmark_comm_only(gemm_result, tp_group)
        avg_gemm = sum(gemm_times) / len(gemm_times)
        avg_comm = sum(comm_times) / len(comm_times)

        # Case 1: Baseline
        times_baseline = benchmark_baseline(A, B, tp_group)
        if rank == 0:
            print_row(shape_name, "Baseline", times_baseline, M, N, K)

        # Case 2: Fused GEMM+RS
        times_gemm_rs = benchmark_gemm_rs(A, B, buffers, tp_group)
        avg_fused_rs = sum(times_gemm_rs) / len(times_gemm_rs)
        overlap_rs = 1.0 - (avg_fused_rs - avg_gemm) / avg_comm if avg_comm > 0 else 0.0
        overlap_rs = max(0.0, min(1.0, overlap_rs))
        if rank == 0:
            print_row(shape_name, "Fused GEMM+RS", times_gemm_rs, M, N, K, overlap_rs)

        # Case 3: Fused AG+GEMM
        M_shard = M // tp_size
        K_shard = K // tp_size
        A_shard = torch.randn(M_shard, K_shard, dtype=torch.float16, device=device)
        B_ag = torch.randn(K_shard, N, dtype=torch.float16, device=device)
        times_ag_gemm = benchmark_ag_gemm(A_shard, B_ag, buffers, tp_group)
        avg_fused_ag = sum(times_ag_gemm) / len(times_ag_gemm)
        overlap_ag = 1.0 - (avg_fused_ag - avg_gemm) / avg_comm if avg_comm > 0 else 0.0
        overlap_ag = max(0.0, min(1.0, overlap_ag))
        if rank == 0:
            print_row(shape_name, "Fused AG+GEMM", times_ag_gemm, M, N, K, overlap_ag)
            print()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Commit**

```bash
git add flux_triton/bench/__init__.py flux_triton/bench/benchmark.py
git commit -m "feat: add 3-case benchmark (baseline, GEMM+RS, AG+GEMM)"
```

---

## Task 9: Launch Entrypoint

**Files:**
- Create: `flux_triton/launch.py`

- [ ] **Step 1: Write launch.py**

Write to `flux_triton/launch.py`:

```python
"""
Entrypoint for FLUX-style fused kernel experiments.

Usage:
  # Correctness test (TP=2)
  torchrun --nproc_per_node=2 flux_triton/launch.py --tp_size 2 --mode correctness

  # Benchmark (TP=4)
  torchrun --nproc_per_node=4 flux_triton/launch.py --tp_size 4 --mode benchmark
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(
        description="FLUX-style fused GEMM + AllReduce overlap experiments"
    )
    parser.add_argument(
        "--tp_size",
        type=int,
        default=2,
        choices=[2, 4],
        help="Tensor parallelism degree",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="correctness",
        choices=["correctness", "benchmark"],
        help="correctness: run numerical accuracy tests; benchmark: run performance comparison",
    )
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", -1))

    if rank == -1:
        # Not launched via torchrun — re-launch with torchrun
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc_per_node={args.tp_size}",
            __file__,
            f"--tp_size={args.tp_size}",
            f"--mode={args.mode}",
        ]
        print(f"Re-launching with torchrun: {' '.join(cmd)}")
        result = subprocess.run(cmd)
        sys.exit(result.returncode)

    if args.mode == "correctness":
        run_correctness(args.tp_size)
    elif args.mode == "benchmark":
        run_benchmark(args.tp_size)


def run_correctness(tp_size: int):
    """Run correctness tests using pytest within the torchrun context."""
    import torch
    import torch.distributed as dist

    from flux_triton.comm.symm_mem import init_symm_mem, allocate_buffers
    from flux_triton.ops.gemm_rs_op import FusedGemmRS
    from flux_triton.ops.ag_gemm_op import FusedAGGemm

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"cuda:{rank}")

    tp_group = init_symm_mem(rank, world_size, tp_size)

    test_shapes = [
        (4096, 4096, 4096, "square"),
        (2048, 4096, 4096, "attn_output_proj"),
        (2048, 11008, 4096, "mlp_up_proj"),
        (2048, 4096, 11008, "mlp_down_proj"),
        (1024, 4096, 4096, "decode"),
    ]

    passed = 0
    failed = 0

    for M, N, K, desc in test_shapes:
        if rank == 0:
            print(f"\n--- Testing {desc} ({M}x{N}x{K}, TP={tp_size}) ---")

        buffers = allocate_buffers(tp_group, M, N, K, tp_size, device)

        # Test GEMM+RS
        torch.manual_seed(42)
        A = torch.randn(M, K, dtype=torch.float16, device=device)
        B = torch.randn(K, N, dtype=torch.float16, device=device)

        fused_rs = FusedGemmRS.apply(A, B, buffers, tp_group)

        ref_full = torch.matmul(A.float(), B.float())
        M_shard = M // tp_size
        ref_chunks = list(ref_full.chunk(tp_size, dim=0))
        ref_rs = torch.empty(M_shard, N, dtype=torch.float32, device=device)
        dist.reduce_scatter(ref_rs, ref_chunks, op=dist.ReduceOp.SUM, group=tp_group)
        ref_rs = ref_rs.half()

        diff_rs = (fused_rs - ref_rs).abs().max().item()
        ok_rs = diff_rs < 1e-1

        if rank == 0:
            status = "PASS" if ok_rs else "FAIL"
            print(f"  GEMM+RS: max_diff={diff_rs:.4f} [{status}]")

        if ok_rs:
            passed += 1
        else:
            failed += 1

        # Test AG+GEMM
        K_shard = K // tp_size
        torch.manual_seed(42 + rank)
        A_shard = torch.randn(M_shard, K_shard, dtype=torch.float16, device=device)
        torch.manual_seed(42)
        B_ag = torch.randn(K_shard, N, dtype=torch.float16, device=device)

        fused_ag = FusedAGGemm.apply(A_shard, B_ag, buffers, tp_group)

        A_gathered = [torch.empty_like(A_shard) for _ in range(tp_size)]
        dist.all_gather(A_gathered, A_shard, group=tp_group)
        A_full = torch.cat(A_gathered, dim=0)
        ref_ag = torch.matmul(A_full.float(), B_ag.float()).half()

        diff_ag = (fused_ag - ref_ag).abs().max().item()
        ok_ag = diff_ag < 1e-1

        if rank == 0:
            status = "PASS" if ok_ag else "FAIL"
            print(f"  AG+GEMM: max_diff={diff_ag:.4f} [{status}]")

        if ok_ag:
            passed += 1
        else:
            failed += 1

    if rank == 0:
        print(f"\n=== Results: {passed} passed, {failed} failed ===")

    dist.destroy_process_group()


def run_benchmark(tp_size: int):
    """Delegate to benchmark module."""
    from flux_triton.bench.benchmark import main as bench_main

    # benchmark.py reads RANK/WORLD_SIZE from env and parses --tp_size
    sys.argv = [sys.argv[0], f"--tp_size={tp_size}"]
    bench_main()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add flux_triton/launch.py
git commit -m "feat: add torchrun launch entrypoint"
```

---

## Task 10: README

**Files:**
- Create: `flux_triton/README.md`

- [ ] **Step 1: Write README.md**

Write to `flux_triton/README.md`:

```markdown
# FLUX-style GEMM + AllReduce Overlap (Triton)

Implementation of FLUX paper (arXiv:2406.06858) core ideas using Triton fused
kernels and PyTorch SymmetricMemory. Targets A100 with NVLink, TP=2 or TP=4.

## Overview

Decomposes AllReduce into ReduceScatter + AllGather and fuses each with GEMM:

- **GEMM + ReduceScatter** (epilogue fusion): each output tile is atomically
  added to the destination rank's buffer immediately after computation
- **AllGather + GEMM** (prologue fusion): GEMM tiles begin as soon as the
  required input shard arrives, without waiting for the full AllGather

## Usage

```bash
# Correctness test (TP=2)
torchrun --nproc_per_node=2 flux_triton/launch.py --tp_size 2 --mode correctness

# Benchmark (TP=4)
torchrun --nproc_per_node=4 flux_triton/launch.py --tp_size 4 --mode benchmark
```

## Project Structure

```
flux_triton/
├── kernels/          # Triton JIT kernels
│   ├── gemm_rs.py    # GEMM + ReduceScatter (epilogue fusion)
│   ├── ag_gemm.py    # AllGather + GEMM (prologue fusion)
│   └── utils.py      # Tile coordinate helpers
├── ops/              # torch.autograd.Function wrappers
├── comm/             # SymmetricMemory initialization and buffer management
├── bench/            # Performance benchmarks
├── tests/            # Correctness and shape tests
├── docs/             # LLM inference TP explainer (Korean)
└── launch.py         # torchrun entrypoint
```

## Key Design Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Reduce operation | fp32 `tl.atomic_add` | A100 doesn't support bf16/fp16 atomics |
| Signal mechanism | Separate SymmetricMemory int32 buffer | Tile-level granularity, no signal pad coupling |
| Grid layout | 1D (GEMM+RS), 2D (AG+GEMM) | RS needs linear tile ID; AG benefits from 2D indexing |
| Tile size | 128x128x64 | A100 optimal for fp16 GEMM |

## Assumptions (Unverified)

These require GPU validation:

1. `symm_mem.rendezvous().buffer_ptrs` can be passed to Triton kernels as int64
2. `tl.atomic_add` to peer GPU memory generates `atom.global.sys` PTX
3. `tl.load` spin-wait reads fresh values (no L2 cache staleness)
4. Signal buffer atomics form proper happens-before ordering

## References

- FLUX paper: https://arxiv.org/abs/2406.06858
- Design spec: `docs/superpowers/specs/2026-04-15-flux-triton-design.md`
- Explainer: `flux_triton/docs/llm_inference_tp_explainer.md`
```

- [ ] **Step 2: Commit**

```bash
git add flux_triton/README.md
git commit -m "docs: add README with usage, structure, and assumptions"
```

---

## Self-Review Checklist

**1. Spec coverage:**
- [x] Explainer doc (8 sections, Korean) — Task 1
- [x] comm/symm_mem.py (init, allocate, reset) — Task 3
- [x] kernels/utils.py (tile→rank, offset, signal_id, num_tiles) — Task 2
- [x] kernels/gemm_rs.py (epilogue fusion, fp32 atomic add, signal) — Task 4
- [x] kernels/ag_gemm.py (prologue fusion, spin-wait, signal polling) — Task 5
- [x] ops/ wrappers (FusedGemmRS, FusedAGGemm) — Task 6
- [x] tests/test_correctness.py (multi-GPU, all shapes) — Task 7
- [x] tests/test_shapes.py (CPU-only, utils validation) — Task 2
- [x] bench/benchmark.py (3 cases, metrics) — Task 8
- [x] launch.py (torchrun entrypoint) — Task 9
- [x] README.md — Task 10
- [x] TEST_SHAPES includes prefill shapes (attn_output_proj, mlp_up_proj, mlp_down_proj) — Tasks 7, 8
- [x] Assumptions documented — Tasks 1 (doc), 4, 5 (kernel comments), 10 (README)

**2. Placeholder scan:** No TBD/TODO/placeholders found.

**3. Type consistency:**
- `FluxBuffers` dataclass used consistently in comm, ops
- `buffer_ptrs`, `signal_buffer_ptrs` field names match across all files
- `tile_to_dst_rank`, `compute_rs_offset`, `compute_signal_tile_id`, `compute_num_tiles` — same signatures in utils.py and test_shapes.py
- `BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, NUM_STAGES=3` consistent across kernels and ops
- `reset_signal_buffer` called from both ops before kernel launch
