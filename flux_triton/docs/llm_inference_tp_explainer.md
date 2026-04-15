# LLM 추론에서의 Tensor Parallelism과 FLUX 스타일 GEMM+AllReduce Overlap

**대상 독자:** GPU 커널 및 분산 통신에 익숙한 LLM 시스템 엔지니어  
**기준 하드웨어:** NVIDIA A100 (SM80), NVLink 600 GB/s bidirectional  
**기준 모델:** LLaMA-style (hidden=4096, intermediate=11008, seq=2048)  
**Tile 크기:** BLOCK_M=128, BLOCK_N=128, BLOCK_K=64

---

## 1. 배경: Tensor Parallelism과 통신 오버헤드

### 1.1 Tensor Parallelism 개요

Tensor Parallelism(TP)은 단일 레이어의 가중치 행렬을 여러 GPU에 분산하여 연산을 병렬화하는 기법이다. Megatron-LM 논문에서 제안된 방식을 기준으로, MLP와 Attention 레이어 각각에 대한 분산 전략이 다르게 적용된다.

**TP=4 환경에서 GPU 배치:**

```
GPU 0  |  GPU 1  |  GPU 2  |  GPU 3
  rank=0    rank=1    rank=2    rank=3
```

각 GPU는 NVLink로 연결되어 peer-to-peer 고속 통신이 가능하다.

### 1.2 MLP 레이어 분산 방식

LLaMA MLP는 SwiGLU 구조로 두 개의 linear projection이 포함된다:

```
MLP(x) = (W_gate · x  ⊗  σ(W_up · x)) · W_down
```

**Column Parallel Linear (W_gate, W_up):**

가중치를 열(column) 방향으로 분할한다. TP=4 기준:

```
W_gate: [hidden, intermediate] = [4096, 11008]
  → 각 GPU: W_gate_shard: [4096, 2752]  (11008 / 4 = 2752)

W_up: [hidden, intermediate] = [4096, 11008]
  → 각 GPU: W_up_shard: [4096, 2752]
```

입력 X는 모든 GPU에 복제(replicated)되어 있으며, 각 GPU는 서로 다른 출력 열을 계산한다. 이후 AllReduce 없이 다음 레이어로 넘어간다.

**Row Parallel Linear (W_down):**

가중치를 행(row) 방향으로 분할한다:

```
W_down: [intermediate, hidden] = [11008, 4096]
  → 각 GPU: W_down_shard: [2752, 4096]
```

각 GPU는 부분합(partial sum)을 계산하고, **AllReduce**를 통해 전체 합산 결과를 모든 GPU에 배포한다.

### 1.3 Attention 레이어 분산 방식

Multi-Head Attention(MHA)은 헤드(head) 단위로 분할된다. TP=4, num_heads=32이면:

```
각 GPU: 8 heads 담당
Q_shard: [B, 2048, 8, 128]
K_shard: [B, 2048, 8, 128]
V_shard: [B, 2048, 8, 128]
```

출력 projection(W_O)도 Row Parallel로 분할되어 AllReduce가 필요하다.

### 1.4 AllReduce 통신 비용 분석

AllReduce의 통신 비용은 Ring-AllReduce 알고리즘 기준:

```
T_allreduce = 2 * (tp_size - 1) / tp_size * data_size / bandwidth
```

LLaMA-style 기준 수치 (hidden=4096, seq=2048, batch=1, fp16):

```
data_size = B * seq * hidden * sizeof(fp16)
           = 1 * 2048 * 4096 * 2 bytes
           = 16 MB

TP=2:
  T_allreduce = 2 * (2-1)/2 * 16MB / (300 GB/s)
              = 1.0 * 16MB / 300GB/s
              ≈ 53.3 μs

TP=4:
  T_allreduce = 2 * (4-1)/4 * 16MB / (300 GB/s)
              = 1.5 * 16MB / 300GB/s
              ≈ 80.0 μs
```

NVLink 300 GB/s는 단방향 기준 (bidirectional 600 GB/s).

**T_gemm 추정 (W_down, Row Parallel, TP=4):**

```
GEMM 크기: [B*seq, intermediate/tp_size] × [intermediate/tp_size, hidden]
           = [2048, 2752] × [2752, 4096]

FLOPs = 2 * 2048 * 2752 * 4096 ≈ 46.2 GFLOPs

A100 peak (fp16 Tensor Core) = 312 TFLOPS
T_gemm ≈ 46.2G / 312T ≈ 148 μs  (효율 50% 가정 시 약 296 μs)
```

**AllReduce 비중:**

```
T_total = T_gemm + T_allreduce ≈ 296 + 80 = 376 μs
AllReduce 비중 = 80 / 376 ≈ 21.3%
```

W_gate, W_up (Column Parallel)까지 포함한 전체 MLP forward에서는 AllReduce가 1회 발생하므로 이 비중은 중요한 최적화 대상이 된다.

---

## 2. Baseline: GEMM → AllReduce (분리 실행)

### 2.1 기본 실행 흐름

현재 대부분의 TP 구현은 GEMM을 완전히 수행한 후, 별도의 NCCL AllReduce 커널을 순차적으로 실행한다.

```python
# Baseline 구현 (PyTorch + NCCL)
partial_out = torch.matmul(X_shard, W_down_shard)  # GEMM
dist.all_reduce(partial_out, op=dist.ReduceOp.SUM)  # AllReduce
```

### 2.2 ASCII 타임라인 다이어그램 (TP=4)

시간축은 왼쪽에서 오른쪽으로 흐른다. 각 행은 하나의 GPU를 나타낸다.

```
시간 →
         T0                    T1             T2
         |<------- T_gemm ------->|<- T_ar -->|

GPU 0:  [====GEMM (Tensor Core)====][==AllReduce==][ 다음 레이어 ]
GPU 1:  [====GEMM (Tensor Core)====][==AllReduce==][ 다음 레이어 ]
GPU 2:  [====GEMM (Tensor Core)====][==AllReduce==][ 다음 레이어 ]
GPU 3:  [====GEMM (Tensor Core)====][==AllReduce==][ 다음 레이어 ]
         ↑                          ↑
         GEMM 시작                  모든 GPU GEMM 완료
                                   (barrier 후 AllReduce 시작)

범례:
  [==GEMM==]      : Tensor Core 연산 (SM 활용)
  [==AllReduce==] : NVLink 통신 (Tensor Core idle)
```

**시간 공식:**

```
T_total = T_gemm + T_allreduce

TP=4, LLaMA-style 기준:
  T_total ≈ 296 μs + 80 μs = 376 μs
```

### 2.3 문제점

**1. 순차 의존성 (Sequential Dependency):**

GEMM의 마지막 tile이 완료되어야 AllReduce가 시작될 수 있다. GEMM과 AllReduce 사이에 암묵적 barrier가 존재한다.

```
GEMM tile 0,1,...,N-1 → 모두 완료 → AllReduce 시작
```

**2. Tensor Core idle:**

AllReduce 진행 중에 Tensor Core(SM의 연산 유닛)는 완전히 유휴 상태다. NVLink 통신은 별도의 DMA 엔진이 담당하므로 SM 자원이 낭비된다.

```
타임라인:
  SM:  [==활성==][===idle===]
  NIC: [====idle====][==활성==]
```

**3. 통신 완료 후 재시작 비용:**

AllReduce 완료 후 다음 레이어의 GEMM을 새로 launch해야 하므로 커널 launch overhead가 추가된다.

**4. 확장성 문제:**

TP 크기가 커질수록 AllReduce 비용이 선형에 가깝게 증가하지만, GEMM 크기는 1/TP_size로 감소하므로 통신 비율이 높아진다.

```
TP=8 기준 AllReduce 비중:
  T_ar = 2 * 7/8 * 16MB / 300GB/s ≈ 93 μs
  T_gemm ≈ 148 μs (tp_size=8이면 GEMM도 더 작아짐)
  AllReduce 비중 > 38%
```

---

## 3. AllReduce = ReduceScatter + AllGather 분리

### 3.1 등가 분해 원리

AllReduce는 논리적으로 두 단계로 분해할 수 있다:

```
AllReduce(X) = AllGather(ReduceScatter(X))
```

**ReduceScatter:** 모든 GPU의 partial tensor를 reduce하되, 결과를 각 GPU에 균등 분산.
**AllGather:** 각 GPU가 가진 shard를 수집하여 모든 GPU가 전체 텐서를 보유.

### 3.2 통신량 동일 수식 증명

입력 텐서 크기: `S` bytes per GPU

**AllReduce 통신량 (Ring 알고리즘):**

```
AllReduce 송신량 = 2 * (tp_size - 1) / tp_size * S
                 = 2S * (1 - 1/tp_size)
```

**ReduceScatter + AllGather 통신량:**

```
ReduceScatter 송신량 = (tp_size - 1) / tp_size * S
                     = S * (1 - 1/tp_size)

AllGather 송신량     = (tp_size - 1) / tp_size * S
                     = S * (1 - 1/tp_size)

합계 = 2S * (1 - 1/tp_size)  ✓ (AllReduce와 동일)
```

따라서 총 통신량은 동일하다. 분리의 이점은 **중간 단계(ReduceScatter 완료 시점)**에서 부분 결과를 활용할 수 있다는 점이다.

### 3.3 TP=4 Ring Topology 데이터 흐름

각 GPU는 4개의 chunk로 나뉜 partial sum을 가진다. 행렬의 N 차원을 4등분:

```
초기 상태 (각 GPU의 partial_out 행렬):

GPU 0: [A0|A1|A2|A3]   (A_i = chunk i의 부분합, GPU 0 기여분)
GPU 1: [B0|B1|B2|B3]   (B_i = chunk i의 부분합, GPU 1 기여분)
GPU 2: [C0|C1|C2|C3]
GPU 3: [D0|D1|D2|D3]
```

**ReduceScatter 단계 (3 rounds):**

```
Round 1: 각 GPU가 이웃에게 자신의 특정 chunk 전송 + 수신 후 accumulate

  GPU 0 → GPU 1: A3   GPU 1 → GPU 2: B0   GPU 2 → GPU 3: C1   GPU 3 → GPU 0: D2
  GPU 0 += D2    GPU 1 += A3         GPU 2 += B0         GPU 3 += C1

Round 2:
  GPU 0 → GPU 1: (A2+D2)  ...

Round 3 완료 후:
  GPU 0: [A0+B0+C0+D0] (chunk 0의 완전한 합)
  GPU 1: [A1+B1+C1+D1] (chunk 1의 완전한 합)
  GPU 2: [A2+B2+C2+D2] (chunk 2의 완전한 합)
  GPU 3: [A3+B3+C3+D3] (chunk 3의 완전한 합)
```

**AllGather 단계 (3 rounds):**

```
Round 1~3: 각 GPU가 자신의 완성된 chunk를 이웃에게 순차 전달

최종 상태 (모든 GPU 동일):
  [A0+B0+C0+D0 | A1+B1+C1+D1 | A2+B2+C2+D2 | A3+B3+C3+D3]
```

### 3.4 분리의 전략적 의미

ReduceScatter 완료 시점에서 각 GPU는 출력 텐서의 1/TP 크기 shard를 완전한 형태로 보유한다. FLUX의 핵심 아이디어는 이 shard를 **다음 GEMM의 입력으로 즉시 사용**하는 것이다.

```
W_down GEMM → partial_out (각 GPU)
  ↓ ReduceScatter
각 GPU: out_shard (완전한 reduce 결과, 1/TP 크기)
  ↓ AllGather (다음 레이어에서)
완전한 출력 텐서
```

---

## 4. Fused Kernel 1: GEMM + ReduceScatter (Epilogue Fusion)

### 4.1 핵심 아이디어

GEMM의 각 output tile이 계산되는 즉시, 그 결과를 해당 tile을 담당하는 원격 GPU의 버퍼에 **직접 atomic add**한다. 별도의 ReduceScatter 커널을 기다릴 필요가 없다.

```
GEMM tile 완료 → fp32 atomic_add → 원격 GPU 버퍼
                → signal buffer 업데이트
```

### 4.2 목표 rank 계산

출력 행렬 크기: `[M, N]` (예: `[B*seq, hidden] = [2048, 4096]`)

각 tile의 N 방향 offset이 어느 GPU의 shard에 속하는지 결정:

```python
# BLOCK_N = 128, tp_size = 4, N = 4096
# 각 GPU가 담당하는 N 범위: shard_size = N / tp_size = 1024

dst_rank = (pid_n * BLOCK_N * tp_size) // N

# 예시:
#   pid_n=0: (0 * 128 * 4) // 4096 = 0  → GPU 0
#   pid_n=2: (2 * 128 * 4) // 4096 = 0  → GPU 0 (같은 shard)
#   pid_n=8: (8 * 128 * 4) // 4096 = 1  → GPU 1
```

**일반화:**

```
shard_size = N // tp_size
dst_rank   = (pid_n * BLOCK_N) // shard_size
```

### 4.3 원격 버퍼 구조 (SymmetricMemory)

각 GPU는 두 종류의 버퍼를 NVLink로 접근 가능한 symmetric memory에 할당한다:

```
data_ptrs[tp_size]:   fp32 버퍼, shape [M, N // tp_size]  (reduce 대상)
signal_ptrs[tp_size]: int32 버퍼, shape [num_tiles_m, num_tiles_n_per_rank]
```

**Signal 버퍼 해석:**

```
signal[tile_m][tile_n_in_rank] == tp_size
  → 해당 tile에 대해 모든 tp_size개의 GPU가 atomic_add를 완료
  → 이 tile을 안전하게 읽을 수 있음 (AllGather 가능)
```

### 4.4 Triton 커널 구조 (Pseudocode)

```python
@triton.jit
def gemm_reducescatter_kernel(
    A_ptr, B_ptr,                    # 입력 행렬
    data_ptrs,                       # 원격 GPU의 fp32 output 버퍼 포인터 배열
    signal_ptrs,                     # 원격 GPU의 int32 signal 버퍼 포인터 배열
    M, N, K,
    tp_size, my_rank,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 이 tile이 어느 GPU rank의 shard에 속하는지 계산
    shard_size = N // tp_size
    dst_rank = (pid_n * BLOCK_N) // shard_size

    # GEMM accumulation (fp32)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(A_ptr + ...)  # [BLOCK_M, BLOCK_K]
        b = tl.load(B_ptr + ...)  # [BLOCK_K, BLOCK_N]
        acc += tl.dot(a, b)       # fp32 accumulation

    # 원격 GPU의 data 버퍼에 atomic add (epilogue)
    # dst의 local 좌표계로 변환
    n_offset_in_shard = (pid_n * BLOCK_N) % shard_size
    remote_data_ptr = data_ptrs[dst_rank] + pid_m * BLOCK_M * shard_size + n_offset_in_shard

    tl.atomic_add(remote_data_ptr + offsets, acc, sem='relaxed', scope='sys')

    # signal 버퍼에 1을 atomic add하여 tile 완료 알림
    tile_n_in_rank = n_offset_in_shard // BLOCK_N
    remote_signal_ptr = signal_ptrs[dst_rank] + pid_m * (shard_size // BLOCK_N) + tile_n_in_rank

    tl.atomic_add(remote_signal_ptr, 1, sem='release', scope='sys')
```

**핵심 포인트:**
- `acc`는 fp32로 누적 → atomic_add 정밀도 보장 (A100은 fp32 global atomic 하드웨어 지원)
- `sem='release'` signal: data write가 signal write보다 먼저 관찰됨을 보장
- `scope='sys'`: NVLink를 통한 cross-GPU atomic visibility

### 4.5 TP=4 타임라인 (GEMM + ReduceScatter Fused)

```
시간 →

GPU 0:  [tile(0,0) GEMM+RS→G0][tile(0,2) GEMM+RS→G0][tile(0,8) GEMM+RS→G1][...]
GPU 1:  [tile(0,0) GEMM+RS→G0][tile(0,2) GEMM+RS→G0][tile(0,8) GEMM+RS→G1][...]
GPU 2:  [tile(0,0) GEMM+RS→G0][tile(0,2) GEMM+RS→G0][tile(0,8) GEMM+RS→G1][...]
GPU 3:  [tile(0,0) GEMM+RS→G0][tile(0,2) GEMM+RS→G0][tile(0,8) GEMM+RS→G1][...]

         ↑                     ↑
         Tensor Core 연산      NVLink atomic add (epilogue에서 즉시 발생)

Signal Buffer (GPU 0의 관점):
  tile(0,0): 0 → 1 → 2 → 3 → 4  (4개 GPU 모두 완료)
             ↑ GPU0   ↑ GPU1  ↑ GPU3
                        ↑ GPU2

범례:
  [tile GEMM+RS→Gx]: tile 계산 후 GPU x의 버퍼에 atomic add
  →: epilogue 단계에서 NVLink 원격 write
```

**시간 절약:**

```
T_fused = T_gemm + T_epilogue_overhead
        ≈ T_gemm + (NVLink latency per tile)

T_saved = T_allreduce - T_epilogue_overhead
        ≈ 80 μs - ~5 μs (overlap으로 인해 대부분 숨겨짐)
```

---

## 5. Fused Kernel 2: AllGather + GEMM (Prologue Fusion)

### 5.1 핵심 아이디어

다음 GEMM(예: W_gate/W_up projection)에서 입력 X를 모든 GPU에서 broadcast(AllGather)하는 대신, 각 GEMM tile이 필요한 X의 shard가 도착했는지 **signal을 polling**하여 확인한 후 즉시 GEMM을 시작한다.

```
이전 단계(ReduceScatter)에서 shard 도착 알림
  ↓ polling (spin-wait)
shard 도착 확인 → 해당 shard를 사용하는 GEMM tile 즉시 실행
```

### 5.2 필요 rank 계산

입력 행렬 X의 M 방향이 TP로 분산되어 있다. 각 GEMM tile은 X의 특정 row 범위를 필요로 한다:

```python
# BLOCK_M = 128, tp_size = 4, M = 2048
# 각 GPU가 소유한 X의 row 범위: shard_size = M / tp_size = 512

required_rank = (pid_m * BLOCK_M * tp_size) // M

# 예시:
#   pid_m=0: (0 * 128 * 4) // 2048 = 0  → GPU 0의 shard 필요
#   pid_m=3: (3 * 128 * 4) // 2048 = 0  → GPU 0의 shard 필요
#   pid_m=4: (4 * 128 * 4) // 2048 = 1  → GPU 1의 shard 필요
```

**일반화:**

```
shard_size  = M // tp_size
required_rank = (pid_m * BLOCK_M) // shard_size
```

### 5.3 Triton 커널 구조 (Pseudocode)

```python
@triton.jit
def allgather_gemm_kernel(
    X_shard_ptrs,                    # 각 GPU의 X shard 포인터 배열
    W_ptr,                           # 가중치 (로컬)
    C_ptr,                           # 출력 버퍼
    signal_ptrs,                     # 이전 RS 단계의 signal 버퍼
    M, N, K,
    tp_size, my_rank,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 이 tile이 필요로 하는 X shard의 origin rank
    shard_size = M // tp_size
    required_rank = (pid_m * BLOCK_M) // shard_size

    # Signal polling: 해당 shard가 ReduceScatter에서 완료되었는지 확인
    tile_m_in_rank = (pid_m * BLOCK_M % shard_size) // BLOCK_M
    signal_addr = signal_ptrs[required_rank] + tile_m_in_rank * (N // BLOCK_N) + pid_n

    # Spin-wait: signal이 tp_size가 될 때까지 대기
    while tl.load(signal_addr, volatile=True) < tp_size:
        pass  # L1 cache miss → 최신 값 polling

    # Signal 확인 후 GEMM 실행 (happens-before 보장)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        # X는 required_rank의 shard에서 로드 (NVLink 또는 로컬)
        x = tl.load(X_shard_ptrs[required_rank] + ...)
        w = tl.load(W_ptr + ...)
        acc += tl.dot(x, w)

    # fp16으로 변환 후 로컬 출력 버퍼에 저장
    tl.store(C_ptr + ..., acc.to(tl.float16))
```

**핵심 포인트:**
- `volatile=True`: L1 캐시를 bypass하여 매번 최신 값을 L2 / 원격 메모리에서 읽음
- `signal_ptrs[required_rank]`: 이전 RS 단계에서 write된 signal 버퍼 (발신 GPU의 주소)
- Signal 조건 `== tp_size`: 모든 GP가 해당 tile에 대한 RS를 완료했음을 보장

### 5.4 TP=4 타임라인 (AllGather + GEMM Fused)

```
시간 →

이전 단계 (RS 완료 시점):
GPU 0: shard_0 완성됨 (signal[0] = tp_size)
GPU 1: shard_1 완성됨 (signal[1] = tp_size)  -- 약간 지연 가능
GPU 2: shard_2 완성됨 (signal[2] = tp_size)
GPU 3: shard_3 완성됨 (signal[3] = tp_size)

AG+GEMM 단계:

GPU 0:  [poll&wait shard0][== GEMM tiles needing shard0 ==]
               ↓ shard0 도착 즉시
        [poll shard1 → 아직][...wait...][shard1 도착][GEMM tiles needing shard1]

시간 축 확대 (GPU 0 기준):
  t=0:  tile(0, 0~7)  → required_rank=0 → shard 0 이미 완성 → 즉시 GEMM
  t=Δ:  tile(4, 0~7)  → required_rank=1 → shard 1 polling → 도착 시 GEMM
  t=2Δ: tile(8, 0~7)  → required_rank=2 → shard 2 polling → 도착 시 GEMM
  t=3Δ: tile(12,0~7)  → required_rank=3 → shard 3 polling → 도착 시 GEMM

범례:
  [poll&wait]: signal polling (SM 점유하지만 Tensor Core idle)
  [==GEMM==]:  Tensor Core 활성
  shard 도착과 GEMM 시작 사이 지연 ≈ polling 주기 (수 μs)
```

**시간 절약:**

```
T_fused_ag_gemm = T_allgather_latency + T_gemm
                (단, AllGather와 GEMM이 pipeline됨)

이상적인 경우: T_fused_ag_gemm ≈ max(T_allgather, T_gemm) < T_allgather + T_gemm
```

---

## 6. TP=2 vs TP=4 비교표

| 항목 | TP=2 | TP=4 | 비고 |
|------|------|------|------|
| **RS 통신량 (per GPU)** | 1/2 × S = 8 MB | 3/4 × S = 12 MB | S=16MB (fp16, hidden=4096) |
| **AG 통신량 (per GPU)** | 1/2 × S = 8 MB | 3/4 × S = 12 MB | RS와 동일 |
| **총 통신량** | 16 MB | 24 MB | TP=4가 50% 더 많음 |
| **Tile 분할 수 (N 방향)** | N/BLOCK_N = 32 | N/BLOCK_N = 32 | 동일 (full N=4096) |
| **RS 후 shard 크기** | [2048, 2048] fp16 | [2048, 1024] fp16 | TP=4가 절반 |
| **Overlap 기회** | 중간 | 높음 | shard 작을수록 fine-grained |
| **Atomic contention** | 낮음 | 높음 | tp_size개 GPU가 동일 버퍼에 write |
| **fp32 atomic overhead** | ~2 μs | ~5 μs | tile 수 × NVLink round-trip |
| **Signal 대기 시간** | 짧음 | 길어질 수 있음 | 느린 GPU 기다림 |
| **Kernel launch overhead** | 1회 | 1회 | Fused이므로 동일 |
| **NVLink 활용 패턴** | burst 2회 | burst 4회 더 분산 | TP=4가 bandwidth 활용 효율 높음 |
| **SM 효율** | 높음 | 낮아질 수 있음 | GEMM 크기가 작아 Tensor Core 활용률 저하 |
| **권장 사용 시나리오** | batch=1, decode | prefill, large batch | GEMM 크기에 따라 다름 |

**통신량 공식 요약:**

```
RS 통신량 = (tp_size - 1) / tp_size × data_size
AG 통신량 = (tp_size - 1) / tp_size × data_size

TP=2: (2-1)/2 = 0.5  → 각 8 MB
TP=4: (4-1)/4 = 0.75 → 각 12 MB
```

**GEMM 크기 비교:**

```
TP=2: W_down_shard = [5504, 4096]  → GEMM: [2048, 5504] × [5504, 4096]
TP=4: W_down_shard = [2752, 4096]  → GEMM: [2048, 2752] × [2752, 4096]

TP=2 FLOPs ≈ 92.4 GFLOPs → T_gemm ≈ 593 μs (50% 효율)
TP=4 FLOPs ≈ 46.2 GFLOPs → T_gemm ≈ 296 μs (50% 효율)
```

TP=4는 GEMM이 작아져 Tensor Core 활용률이 낮을 수 있으나, GEMM+RS overlap으로 통신 비용을 숨길 수 있다.

---

## 7. 전체 LLM MLP Forward 흐름 비교 (Before/After)

### 7.1 LLaMA-style MLP 구조

```python
# SwiGLU MLP
def mlp_forward(x, W1, W2, W3):
    gate = F.silu(x @ W1)   # [B, seq, intermediate]
    up   = x @ W3           # [B, seq, intermediate]
    return (gate * up) @ W2  # [B, seq, hidden]
```

TP=4 분산 시:
- `W1`, `W3`: Column Parallel → 각 GPU `[4096, 2752]`
- `W2`: Row Parallel → 각 GPU `[2752, 4096]`

### 7.2 Before: 순차 실행 (GEMM → AllReduce)

```
입력: X = [B, 2048, 4096] (모든 GPU에 복제)

단계 1: Column Parallel (W1, W3)
  X:          [B, 2048, 4096]        (replicated)
  W1_shard:   [4096, 2752]           (local, TP=4 column split)
  W3_shard:   [4096, 2752]           (local, TP=4 column split)

  gate_shard = X @ W1_shard          [B, 2048, 2752]  (local)
  up_shard   = X @ W3_shard          [B, 2048, 2752]  (local)

단계 2: SiLU + Element-wise Mul
  hidden_shard = SiLU(gate_shard) * up_shard   [B, 2048, 2752]

단계 3: Row Parallel (W2) + AllReduce
  W2_shard:    [2752, 4096]          (local, TP=4 row split)
  out_partial  = hidden_shard @ W2_shard        [B, 2048, 4096]  (partial sum)

  AllReduce(out_partial)  ────────── 통신 단계 ──────────
  out:         [B, 2048, 4096]       (모든 GPU 동일)

타임라인:
  [GEMM_W1][GEMM_W3][SiLU][GEMM_W2][===AllReduce===][ 다음 레이어 ]
   ~593μs    ~593μs  빠름  ~296μs       ~80μs
   
  T_total ≈ 593 + 593 + 296 + 80 = 1562 μs (batch=1 기준)
```

### 7.3 After: Fused Execution (AG+GEMM → SiLU → GEMM+RS)

```
시작 상태: X_shard가 이전 레이어의 RS 결과로 각 GPU에 분산

  X_shard:    [B, 2048, 1024]   (각 GPU, TP=4 row shard, fp16)
  signal_X[rank]: 해당 shard 준비 완료 여부

═══ Fused Kernel A: AllGather + GEMM (W1, W3) ═══

  입력 (logical): X_full = [B, 2048, 4096]  (AG로 조합, 물리적 복사 없음)
  W1_shard:   [1024, 11008]   ← 주의: X가 shard이므로 W1도 재배치됨
              실제로는 full W1 [4096, 11008]의 row shard

  ag_gemm 동작:
    for pid_m in range(M // BLOCK_M):
      wait signal[required_rank(pid_m)]  # X shard 도착 대기
      load X_shard[required_rank] rows   # NVLink 또는 로컬
      compute tile of (X @ W1_shard)

  gate_shard = AG_GEMM(X_shard_ptrs, W1_shard)   [B, 2048, 11008]
  up_shard   = AG_GEMM(X_shard_ptrs, W3_shard)   [B, 2048, 11008]

  Shape 변화:
    X_shard:    [B, 2048, 1024]
    W1_shard:   [1024, 11008]    (K=1024 = hidden/tp_size)
    output:     [B, 2048, 11008]

═══ SiLU + Element-wise Mul ═══
  hidden:     [B, 2048, 11008]  = SiLU(gate_shard) * up_shard

═══ Fused Kernel B: GEMM + ReduceScatter (W2) ═══
  hidden:       [B, 2048, 11008]  (local)
  W2_shard:     [11008, 1024]     (TP=4 column split of W2 [11008, 4096])

  gemm_rs 동작:
    for each tile(pid_m, pid_n):
      acc = GEMM tile                         # [BLOCK_M, BLOCK_N] fp32
      dst_rank = (pid_n * BLOCK_N) // 1024   # 어느 GPU의 shard인지
      atomic_add(data_ptrs[dst_rank], acc)   # 원격 버퍼에 직접 reduce
      atomic_add(signal_ptrs[dst_rank], 1)   # tile 완료 신호

  출력:
    out_shard:  [B, 2048, 1024]   (fp32→fp16, 각 GPU)
    signal 완료 시 → 다음 레이어의 AG+GEMM이 즉시 시작 가능

전체 Shape 변화 요약:
  X_shard:      [B, 2048, 1024]   입력 (TP=4 row shard)
  W1_shard:     [1024, 11008]     W1 weight (TP=4 row split)
  gate_full:    [B, 2048, 11008]  AG+GEMM 출력 (logically full)
  hidden:       [B, 2048, 11008]  SiLU 후
  W2_shard:     [11008, 1024]     W2 weight (TP=4 col split)
  out_shard:    [B, 2048, 1024]   최종 출력 (fp32→fp16)
```

### 7.4 Before/After 타임라인 비교

```
Before (순차):
  GPU 0: [GEMM_W1][GEMM_W3][SiLU][GEMM_W2][====AllReduce====]
         |<─────────────────────────────────────────────────>|
         T_total ≈ 1562 μs

After (Fused):
  GPU 0: [AG+GEMM_W1 / AG+GEMM_W3][SiLU][GEMM_W2+RS]
         |  NVLink 통신이 GEMM과 중첩   |  RS가 GEMM과 중첩  |
         T_total ≈ 1562 × (1 - overlap_ratio) μs

이상적 overlap (96% 기준, FLUX 논문):
  Saved ≈ T_allreduce × 0.96 ≈ 80 × 0.96 ≈ 76.8 μs per AllReduce

실제 speedup:
  After T_total ≈ 1562 - 76.8 ≈ 1485 μs
  Speedup ≈ 1562 / 1485 ≈ 1.052 (단순 MLP 기준)
  (논문의 1.24x는 Attention 포함 전체 transformer 기준)
```

---

## 8. 기대 성능 및 한계

### 8.1 FLUX 논문 실측값

FLUX (Fast LLM Inference Under X-device Communication with Overlap) 논문 (ByteDance, 2024)에서 보고한 주요 수치:

```
환경: A100 SXM 8× NVLink, TP=8, LLaMA-65B, batch=1

측정 결과:
  - AllReduce 통신 overlap 비율: 96%
    → 이론 최대: T_allreduce의 96%를 GEMM과 중첩
  - End-to-end throughput speedup: 1.24×
    → baseline (GEMM → AllReduce 순차) 대비
  - prefill phase 기준 (seq=2048, large GEMM에서 효과적)
```

**주요 전제 조건:**

논문에서 overlap이 효과적인 조건:
- GEMM이 충분히 커서 RS/AG 통신을 완전히 숨길 수 있음
- NVLink bandwidth가 충분히 높아 per-tile atomic write 비용이 낮음
- fp32 atomic add가 하드웨어 지원됨 (A100 SM80 이상)

### 8.2 A100 NVLink 이론적 분석

```
NVLink 3.0 (A100): 600 GB/s bidirectional = 300 GB/s 단방향

per-tile 통신량 (BLOCK_M=128, BLOCK_N=128, fp32):
  tile_size = 128 × 128 × 4 bytes = 65,536 bytes = 64 KB

per-tile NVLink 전송 시간:
  T_tile_comm = 64 KB / 300 GB/s ≈ 0.21 μs

전체 RS 통신량 (TP=4, M=2048, N=4096, fp32):
  total = (4096/4) × 2048 × 4 bytes = 1024 × 2048 × 4 = 8 MB
  T_rs_total = 8 MB / 300 GB/s ≈ 26.7 μs (단방향)
  T_rs_ring  = 3 × 8 MB / 300 GB/s ≈ 80 μs (ring, 3 hops)

GEMM vs RS 비교:
  T_gemm ≈ 296 μs
  T_rs   ≈ 80 μs
  T_gemm / T_rs ≈ 3.7×  → GEMM이 충분히 길어 RS를 숨길 수 있음
```

### 8.3 한계 및 미적용 사항

**1. Decode Phase에서 소형 GEMM 문제:**

```
Decode: batch=1, seq=1 (autoregressive 생성)
GEMM 크기: [1, 2752] × [2752, 4096] → 매우 작음
FLOPs: 2 × 1 × 2752 × 4096 ≈ 22.5 MFLOPs
T_gemm ≈ 0.07 μs (이론적) → 실제로는 memory-bound

T_rs ≈ 80 μs (통신량은 동일)
→ T_rs >> T_gemm : overlap 불가능, 오히려 overhead 증가
```

**2. fp32 Atomic Add Overhead:**

```
각 tile당 BLOCK_M × BLOCK_N = 16,384개의 atomic add 필요
A100 global atomic throughput: ~100 Gop/s (추정)
T_atomic_per_tile = 16384 / 100G ≈ 0.16 μs

총 tile 수: (2048/128) × (4096/128) = 16 × 32 = 512 tiles
총 T_atomic: 512 × 0.16 μs ≈ 82 μs (순차 실행 시)

→ 많은 tile이 병렬 실행되므로 실제로는 더 짧지만,
  atomic contention이 발생하면 stall 가능
```

**3. Attention 레이어 미적용:**

FlashAttention과 같은 fused attention은 이미 high memory bandwidth를 요구하므로 RS/AG overlap 적용이 복잡하다. 현재 FLUX 접근법은 주로 MLP (Dense) 레이어에만 적용된다.

**4. Cross-GPU Atomic Visibility 미검증:**

```python
# 가정: atom.global.sys 명령으로 NVLink를 통한 cross-GPU atomic이 즉시 보임
# 실제로는 PCIe 경로나 특정 NVLink 구성에서 visibility 지연이 있을 수 있음
# PTX: atom.global.sys.add.f32  (Hopper 이전에는 sys scope 제한)
```

**5. Spin-Wait의 Cache Coherence 오버헤드:**

```python
# signal polling 시 L1 cache staleness 문제
while tl.load(signal_addr, volatile=True) < tp_size:
    pass
# volatile 로드는 매 iteration마다 L2/원격 메모리 접근 → 높은 bandwidth 소모
# 많은 tile이 동시에 polling하면 NVLink bandwidth 경쟁 발생
```

### 8.4 Assumptions 테이블

다음 4가지 가정이 본 문서의 모든 설계에 내재되어 있다:

| # | 가정 (Assumption) | 내용 | 검증 필요 사항 |
|---|---|---|---|
| 1 | **buffer_ptrs 전달** | 모든 GPU의 data/signal 버퍼 포인터가 커널 launch 시점에 이미 교환되어 있음 (SymmetricMemory API 또는 수동 교환). 런타임 포인터 교환 비용은 무시. | CUDA IPC / SymmetricMemory 초기화 비용 측정 필요 |
| 2 | **atom.global.sys 지원** | A100 (SM80) 이상에서 `atom.global.sys.add.f32` PTX 명령이 NVLink를 통해 원격 GPU 메모리에 직접 원자적 write를 수행. Triton의 `tl.atomic_add(..., scope='sys')`가 이를 생성. | SM80 미만 GPU에서는 fallback 필요; Ampere 이전 미지원 |
| 3 | **L2 Cache Staleness 없음** | Signal 버퍼에 대한 `volatile=True` 로드가 항상 최신 값을 반환함. GPU L2 cache가 NVLink write를 즉시 반영하거나 volatile 로드가 L2를 bypass함. | 실제 NVLink coherence 모델에 따라 추가 fence 필요 가능 |
| 4 | **Happens-Before 보장** | Signal buffer write (`sem='release'`)가 data buffer write 이후에 관찰됨. 즉, `signal == tp_size`를 관찰한 측은 반드시 완전한 data도 관찰함. PTX memory ordering 모델에 의해 `atom.rel.sys` 후 `atom.acq.sys` 패턴이 happens-before를 보장함. | 복수의 warp에서 동시 write 시 wavefront 동기화 검증 필요 |

### 8.5 성능 요약

```
이론적 최대 speedup (LLaMA MLP, TP=4, prefill):

  Baseline T_total:  ≈ 1562 μs (GEMM + AllReduce, sequential)
  Fused T_total:     ≈ 1562 - T_allreduce × overlap_ratio
                     ≈ 1562 - 80 × 0.96
                     ≈ 1485 μs

  MLP layer speedup: ≈ 1.052×

  전체 Transformer layer (Attention 포함) 기준:
  FLUX 논문 reported: 1.24× (TP=8, larger model)

제약 조건:
  ✓ 효과적: prefill phase (large GEMM), TP=4/8, A100+
  ✗ 비효과적: decode phase (small GEMM), TP=1/2, 소형 모델
```

---

## 참고 문헌 및 관련 자료

- **FLUX 논문:** "FLUX: Fast Software-based Communication Overlap On GPUs Through Kernel Fusion" (ByteDance, 2024)
- **Megatron-LM:** "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM" (NVIDIA, 2021)
- **SymmetricMemory API:** PyTorch `torch.distributed._symmetric_memory` (nightly)
- **PTX ISA:** NVIDIA PTX ISA Reference, `atom.global.sys`, memory ordering semantics
- **NVLink:** NVIDIA A100 SXM4 Whitepaper, NVLink 3.0 specification
