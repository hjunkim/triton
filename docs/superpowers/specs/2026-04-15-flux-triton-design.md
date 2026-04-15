# FLUX-style GEMM+AllReduce Overlap via Triton Fused Kernels — Design Spec

## Overview

FLUX 논문(arXiv:2406.06858)의 핵심 아이디어를 Triton + PyTorch SymmetricMemory로 구현한다.
AllReduce를 ReduceScatter + AllGather로 분리하고, 각각을 GEMM의 epilogue/prologue에
tile 단위로 fusion하여 통신을 연산과 파이프라인 중첩한다.

- **타겟:** A100 (SM80, NVLink intra-node), TP=2 또는 4
- **제약:** 로컬 GPU 없음. 실행 없이 정확한 코드 작성 및 구조 완성에 집중.
- **접근법:** Option A — 스펙 그대로 컴파일 가능한 Triton 코드 작성, 검증 안 된 부분은 assumption 문서화.

---

## 결정사항 요약

| 항목 | 결정 |
|---|---|
| Signal 메커니즘 | 별도 SymmetricMemory 버퍼 + tile-level signaling (signal pad 재활용 아님) |
| Reduce 방식 | fp32 `tl.atomic_add` (A100 hw 지원, bf16 atomic 미지원) |
| 프로젝트 위치 | `flux_triton/` (리포 루트) |
| 벤치마크 | 3가지: Baseline, Fused GEMM+RS, Fused AG+GEMM (Megatron 방식 제외) |
| 문서 언어 | 한국어 (코드/수식은 영어) |
| 구현 순서 | Top-down: 문서 → comm → kernels → ops → tests → bench → launch |

---

## 프로젝트 구조

```
flux_triton/
├── kernels/
│   ├── gemm_rs.py          # GEMM + ReduceScatter fused Triton kernel
│   ├── ag_gemm.py          # AllGather + GEMM fused Triton kernel
│   └── utils.py            # tile→rank 매핑, offset 계산, signal 헬퍼
├── ops/
│   ├── gemm_rs_op.py       # torch.autograd.Function 래퍼 (host-side launch)
│   └── ag_gemm_op.py       # torch.autograd.Function 래퍼 (host-side launch)
├── comm/
│   └── symm_mem.py         # SymmetricMemory 초기화, buffer/signal 할당, rendezvous
├── bench/
│   └── benchmark.py        # 3가지 비교: baseline / GEMM+RS / AG+GEMM
├── tests/
│   ├── test_correctness.py # multi-GPU 수치 정확도
│   └── test_shapes.py      # shape/dtype 단위 테스트
├── docs/
│   └── llm_inference_tp_explainer.md  # 한국어 LLM 추론 TP 설명 문서
├── launch.py               # torchrun 진입점
└── README.md
```

---

## Section 1: 통신 계층 (`comm/symm_mem.py`)

### 초기화 흐름

```
init_symm_mem(rank, world_size, tp_size)
    → dist.init_process_group("nccl", ...)
    → tp_group = dist.new_group(tp_group_ranks)
    → return tp_group

allocate_buffers(tp_group, M, N, K, tp_size, dtype, device)
    → rs_output_buf: symm_mem.empty((M // tp_size) * N, dtype=fp32)
    → rs_output_hdl: symm_mem.rendezvous(rs_output_buf, tp_group)
    → ag_input_buf:  symm_mem.empty(M * (K // tp_size), dtype=fp16)
    → ag_input_hdl:  symm_mem.rendezvous(ag_input_buf, tp_group)
    → signal_buf:    symm_mem.empty(num_tiles_total, dtype=int32)
    → signal_hdl:    symm_mem.rendezvous(signal_buf, tp_group)
    → return {rs_output_hdl, ag_input_hdl, signal_hdl}
```

### 커널에 전달되는 포인터

```python
rs_buffer_ptrs = rs_output_hdl.buffer_ptrs       # int64[tp_size]
ag_buffer_ptrs = ag_input_hdl.buffer_ptrs         # int64[tp_size]
signal_buffer_ptrs = signal_hdl.buffer_ptrs       # int64[tp_size]
```

### Signal 프로토콜

- **GEMM+RS (송신):** tile GEMM 완료 → `tl.atomic_add(rs_buf[dst_rank] + offset, acc_fp32)` → `tl.atomic_add(signal_buf[dst_rank] + tile_id, 1)`
- **AG+GEMM (수신):** `while tl.load(signal_buf[local_rank] + tile_id) < tp_size: pass` → GEMM 시작
- **리셋:** 각 iteration 시작 전 host에서 `signal_buf.zero_()`

---

## Section 2: 커널 설계

### GEMM+RS (`kernels/gemm_rs.py`)

- **입력:** A `[M, K]` fp16, B `[K, N]` fp16, rs_buffer_ptrs, signal_buffer_ptrs
- **Grid:** `(cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N),)` — 1D launch
- **Tile:** BLOCK_M=128, BLOCK_N=128, BLOCK_K=64
- **Inner loop:** K축 reduction, `num_stages=3`, fp32 accumulation
- **Epilogue:**
  1. `dst_rank = pid_n * BLOCK_N * tp_size // N` (column partition)
  2. `tl.atomic_add(dst_ptr + offset, acc)` — fp32 remote atomic add
  3. `tl.atomic_add(signal_ptr + tile_id, 1)` — tile 완료 signal

### AG+GEMM (`kernels/ag_gemm.py`)

- **입력:** ag_buffer_ptrs, B `[K, N]` fp16, C `[M, N]` fp16, signal_buffer_ptrs
- **Grid:** `(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))` — 2D launch
- **Prologue:**
  1. `required_rank = pid_m * BLOCK_M * tp_size // M`
  2. spin-wait: `while tl.load(signal_ptr + tile_id) < tp_size: pass`
- **Inner loop:** 도착한 shard에서 GEMM
- **Store:** `tl.store(C + offset, acc.to(tl.float16))`

### 유틸리티 (`kernels/utils.py`)

```python
def tile_to_dst_rank(pid_n, BLOCK_N, N, tp_size) -> int
def compute_rs_offset(pid_m, pid_n, M, N, local_rank, tp_size, BLOCK_M, BLOCK_N) -> int
def compute_signal_tile_id(pid_m, pid_n, num_pid_n) -> int
def compute_num_tiles(M, N, BLOCK_M, BLOCK_N) -> int
```

---

## Section 3: Host-side 래퍼 (`ops/`)

### `ops/gemm_rs_op.py` — `FusedGemmRS(torch.autograd.Function)`

```
forward(A, B, rs_buffer_hdl, signal_hdl, tp_group, tp_size):
  1. signal_buf.zero_() + dist.barrier(tp_group)
  2. grid 계산, 포인터 추출
  3. gemm_rs_kernel[grid](...) launch
  4. return rs_buf[local_rank].to(fp16)  — (M//tp_size, N)
```

### `ops/ag_gemm_op.py` — `FusedAGGemm(torch.autograd.Function)`

```
forward(A_shard, B, C, ag_buffer_hdl, signal_hdl, tp_group, tp_size):
  1. 자기 shard를 AG 버퍼에 기록 + peer에 broadcast
  2. ag_gemm_kernel[grid](...) launch
  3. return C
```

### 전체 MLP Forward (`launch.py`)

```
# TP=4, LLaMA-style: hidden=4096, intermediate=11008, seq=2048
X_shard: [B, 2048, 1024]  →  FusedAGGemm(X_shard, W1_shard[1024, 11008])
                           →  hidden: [B, 2048, 11008]
                           →  silu(hidden)
                           →  FusedGemmRS(hidden, W2_shard[11008, 1024])
                           →  output: [B, 2048, 1024] per rank
```

---

## Section 4: 벤치마크 및 테스트

### `bench/benchmark.py`

3가지 비교:
1. **Baseline:** `torch.matmul` → `dist.all_reduce`
2. **Fused GEMM+RS:** `FusedGemmRS.apply(...)`
3. **Fused AG+GEMM:** `FusedAGGemm.apply(...)`

측정: latency (ms), TFLOPS, overlap ratio, memory

### 테스트 Shape

```python
TEST_SHAPES = [
    # (M, N, K, tp_size, description)
    # General
    (4096, 4096, 4096, 2, "square"),
    (4096, 4096, 4096, 4, "square"),
    (8192, 8192, 8192, 4, "large"),
    # Prefill: attention output projection
    (2048, 4096, 4096, 2, "attn_output_proj"),
    (2048, 4096, 4096, 4, "attn_output_proj"),
    # Prefill: MLP up-projection (column parallel)
    (2048, 11008, 4096, 2, "mlp_up_proj"),
    (2048, 11008, 4096, 4, "mlp_up_proj"),
    # Prefill: MLP down-projection (row parallel)
    (2048, 4096, 11008, 2, "mlp_down_proj"),
    (2048, 4096, 11008, 4, "mlp_down_proj"),
    # Decode phase
    (1024, 4096, 4096, 2, "decode"),
    (1024, 4096, 4096, 4, "decode"),
]
```

### 테스트

- **`test_correctness.py`:** fused vs `torch.matmul` + `dist.reduce_scatter`/`all_gather`, atol=1e-3
- **`test_shapes.py`:** GPU 불필요, tile→rank 매핑/offset/signal_id 검증

---

## Section 5: 문서 (`docs/llm_inference_tp_explainer.md`)

한국어, 8개 섹션:

1. 배경: TP와 통신 오버헤드
2. Baseline: GEMM → AllReduce (ASCII 타임라인)
3. AllReduce = RS + AG 분리 (수식 증명)
4. Fused GEMM+RS: fp32 atomic add + tile-level signal (TP=4 타임라인)
5. Fused AG+GEMM: signal polling + shard 도착 즉시 GEMM (TP=4 타임라인)
6. TP=2 vs TP=4 비교표
7. 전체 MLP Forward Before/After (LLaMA hidden=4096, intermediate=11008, seq=2048)
8. 기대 성능, 한계, Assumptions

---

## Assumptions (검증 필요)

1. `symm_mem.rendezvous()`의 `buffer_ptrs`가 Triton 커널에 int64로 직접 전달 가능
2. `tl.atomic_add`가 peer GPU 메모리에 대해 cross-GPU visibility 보장 (PTX `atom.global.sys`)
3. `tl.load` spin-wait에서 L2 cache가 stale value를 반환하지 않음
4. signal 버퍼의 `tl.atomic_add`/`tl.load`가 happens-before 관계를 형성
