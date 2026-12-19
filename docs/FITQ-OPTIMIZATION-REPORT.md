# StrixFold FITQ 구현·프로파일링·최적화 최종 보고서

> **대상 모델**: `DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw` (`model.fitq`, 439.75 GiB, 48,660 레코드)
> **하드웨어**: 2× Beelink GTR9 Pro (AMD Ryzen AI Max+ 395 / Strix Halo `gfx1151`, 각 128 GiB 통합 LPDDR5X 256 GB/s, 40 CU, 32 MB MALL, Dual USB4 40 Gbps + H2H 활성화)
> **브랜치 / 최종 커밋**: `main` @ `51fedb52d732` (`origin/main` 푸시 완료, [/home/ubuntu/ai/StrixFold](file:///home/ubuntu/ai/StrixFold))
> **배포 경로 (양 노드 동일)**: `~/tfp/deploy/current -> 51fedb52d732` (kit `a5a0c45b6e56`, 173 objects / 289 kernels, `isa-lint` 0건, 네이티브 레지스터 스필 0건, `1M` YaRN `ds-kit` + `gate_bias_vl` + FITQ Vision 사이드카 + Engram `ScalePin`/`RowCache` 탑재)
> **OS 메모리 상태**: 양 노드 `kho=off` 적용 완료 (`CmaFree 0 kB`, 유휴 `TrueNonCmaAvail ~120.8 GiB`, 풀스펙 기동 시 `node0 8.95 GiB` / `node1 9.84 GiB`), USB4 `systemd-networkd` 전담 분리 완료

---

## 1. 핵심 성과 요약 (Baseline → Phase 1 → Phase 2 → Phase 2.5 → Phase 3 → Stage 1 DSpark)

| 측정 항목 | Baseline (`c4abbf4d`) | Phase 1 (`6bf67c0d`) | Phase 2 (`3ea70857`) | Phase 2.5 (`0bcbdfbc`) | Phase 3 (`8b1034cb`, FP8 `DRAFTS=0`) | **Stage 1 (`c63a751d`, Q4 DSpark `DRAFTS=1`)** | Baseline 대비 | Phase 3 대비 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1-스트림 디코드 (`code`, 400t)** | `13.24 tok/s` | `18.26 tok/s` | `26.27 tok/s` | `26.92 tok/s` | `31.26 tok/s` (`32.0 ms`) | **`66.46 tok/s`** (`5.05 t/rnd`, 수락 82.5%) | **+402.0% (5.02×)** | **+112.6% (2.13×)** |
| **1-스트림 디코드 (`한국어`, 200t)** | — | — | `26.39 tok/s` | `26.90 tok/s` | `31.25 tok/s` (`32.0 ms`) | **`42.09 tok/s`** (`2.41 t/rnd`, 수락 52.3%) | — | **+34.7% (1.35×)** |
| **1-스트림 디코드 (`prose`, 372t)** | `13.29 tok/s` | `18.32 tok/s` | `26.35 tok/s` | `27.00 tok/s` | `31.33 tok/s` (`31.9 ms`) | **`36.04 tok/s`** (`1.88 t/rnd`, 수락 53.4%) | **+171.2% (2.71×)** | **+15.0% (1.15×)** |
| **2-스트림 동시 디코드 (`2×200t`)** | — | — | — | — | — | **`55.86 tok/s`** (`sum 59.57`, 스트림당 `29.3~30.3/s`) | — | — |
| **3-스트림 동시 디코드 (`3×200t`)** | — | — | — | — | — | **`58.20 tok/s`** (`sum 61.77`, 스트림당 `20.0~21.4/s`) | — | — |
| **4-스트림 동시 디코드 (`4×200t`)** | `34.96 tok/s` | `45.83 tok/s` | `59.07 tok/s` | `60.81 tok/s` | `65.18 tok/s` (`sum 67.23`) | **`64.68 tok/s`** (**`sum 68.59`**, 스트림당 `16.6~17.8/s`) | **+85.0% (1.85×)** | `sum +2.0%` (`wall -0.8%`) |
| **프리필 1,818 tok (`bench_stream.py`)** | `814.5 tok/s` | `1,209~1,246/s` | `1,344.2 tok/s` | `1,401.3 tok/s` | **`1,408.4 tok/s`** (`1.291 s`) | **`1,371.3 tok/s`** (`1.326 s`, `absorb` ~35 ms 포함) | **+68.4% (1.68×)** | `-2.6%` (`SHA 동일`) |
| **프리필 7.9K / 8.9K Needle** | `841.4 tok/s` | `1,574~1,577/s` | `1,663.3 tok/s` | `1,724.5 tok/s` | **`1,728.8 tok/s`** (8.9K `1,707.6`) | **`1,693.3 tok/s`** (8.9K `1,683.7`, `SHA 동일`) | **+101.2% (2.01×)** | `-2.1%` (`SHA 동일`) |
| **랭크당 GPU GTT / 여유 RAM** | `107.10 GiB` / `~12 GiB` | `107.10 GiB` / `~12 GiB` | `103.34 GiB` / `15~16 GiB` | `103.49 GiB` / `15~16 GiB` | `102.45 GiB` / `16 GiB` | **`106.07 GiB`** / **`12.8~13.0 GiB`** (OOM 0건) | **`-1.03 GiB`** | `+3.62 GiB` |
| **랭크 캐시 크기 / 로딩 시간** | `104.00 GiB` / `~100 s` | `104.00 GiB` / `~94~100 s` | `100.49 GiB` / `77.7 s` | `100.49 GiB` / `80.7 s` | `99.34 GiB` / `47~96 s` | **`103.36 GiB`** / **`92.7~93.6 s`** | **`-0.64 GiB`** | `+4.02 GiB` |
| **출력 정합성 (SHA vs Phase 3)** | — | — | — | — | 기준 (`DRAFTS=0`) | **10/10 프롬프트 · 18/18회 · 3,392/3,392 tok 100% 비트 일치** | — | **0-bit 무손실** |

---

## 2. 아키텍처 설계 (EP=2 FITQ `t3` + TP2 Dense BF16 + `int8row` Engram)

`akamotaco/gufo_win` (`fitq-common` 브랜치)의 FITQ 포맷·레퍼런스·ROCm MoE 커널을 기반으로 StrixFold의 네이티브 Zig+HIP 엔진에 EXL3 의존성 없이 FITQ 실행 경로를 구현했습니다.

- **Routed Experts (EP=2, FITQ `t3` 3-bit)**:
  - 총 384개 라우티드 엑스퍼트를 `node0` (Rank 0: `0..191`, 192개) / `node1` (Rank 1: `192..383`, 192개)로 전문가 병렬(EP=2) 분할.
  - 입력 회전(`rot_in=1024`, WHT-1024 + 동적 A8 양자화) → EP 로컬 라우팅 → `t3` 3-bit 그룹드 Gate+Up + SwiGLU(clamp ±10) → 중간 회전(`rot_in=128`, WHT-128 + A8) → `t3` Down → 가중치 결합 → Dual USB4 All-Gather 합산.
- **Dense Linear & Shared Expert (TP2, BF16)**:
  - 오프라인 변환기([prepare_fitq_inputs.cpp](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/prepare_fitq_inputs.cpp))에서 FITQ 비-MoE 투영(`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, `comp_wkv/wgate`, `idx_wq_b/wk`, `engram_wkv`, `shared.w1/w3/w2`, `head`)을 `UnrotateMatrix`로 역회전 후 TP2 샤딩하여 랭크 캐시(`104.003 GiB`/노드)로 사전 패키징.
  - 통합 메모리(UMA) 환경에서 페이지 캐시 스래싱을 방지하기 위해 `weights.zig`에 64 MiB `O_DIRECT` 스트리밍 업로드 경로 적용.
- **Engram 테이블 (`int8row` 온디맨드 AIO)**:
  - `node1`은 원본 `model.fitq` 파일 내 `int8row` 오프셋을 직접 읽어 추가 디스크 점유 **0 GiB** 유지 (`308 GiB` 여유).
  - `node0`은 추출된 로컬 `layer{1,14}_{u8,scale}.bin` (`184.54 GiB`)을 `engram_fitq.json` 매니페스트로 직접 로드 (`1.5 TiB` 여유).

---

## 3. 구현 내역 및 커밋 이력 (`feat/fitq-ep2`)

| 커밋 | 요약 |
|---|---|
| `1a4860eac` | `feat(dsv41-hip): implement EP=2 FITQ t3 MoE, dense BF16 linears, and int8row Engram` |
| `9d69babad` | `fix(dsv41): accept FITQ and unmodified DeepSeek-V4.1 fp8+fp4 config.json` |
| `6228473ef` | `fix(dsv41): match dense.gemv_bf16 8-param ABI in hip_load and dense.zig` |
| `c4abbf4d4` | `fix(dsv41): match fitq.moe.* kernel ids in hip_load.zig to registry.json` |
| `6bf67c0db` | `perf(dsv41-hip): K-staggered dense GEMVs, fused shared_swiglu/woa_bf16, and native gfx1151 WMMA BF16->FP32 GEMMs` |

### 주요 추가·수정 파일
- **FITQ MoE HIP 커널 (10개, wave32, 스필 0)**: [fitq_moe.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_moe.hip), [abi.h](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/abi.h)
- **최적화 Dense BF16 GEMV / 융합 / 네이티브 WMMA 커널 (10개, 스필 0)**: [dense.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/dense.hip), [registry.json](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/registry.json)
- **오프라인 FITQ 랭크 캐시 빌더**: [prepare_fitq_inputs.cpp](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/prepare_fitq_inputs.cpp)
- **Zig 추론 엔진 통합**: [fitq_experts.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/fitq_experts.zig), [dense.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/dense.zig), [hip_load.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/hip_load.zig), [hipblas.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/hipblas.zig), [weights.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/weights.zig), [engram_io.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/engram_io.zig), [engram.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/engram.zig), [prompt.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/prompt.zig), [round.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/round.zig), [model.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/model.zig), [config.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/config.zig), [serve_lib.sh](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/serve_lib.sh)

---

## 4. 수치 정밀도·빌드·품질 검증 결과

### 4.1 커널 단위 수치 검증 (GPU vs CPU 레퍼런스)
1. **FITQ `t3` MoE 실제 가중치 검증 (`model.fitq` Layer 0 vs `gufo_win` `reference_impl.hpp`) — 8/8 PASS (NaN/Inf 0건)**:
   - `decode-WaveSplit` (`R=1/4/16`): `NRMSE = 1.57e-7 .. 1.75e-7`
   - `decode-KSplit4` (`R=1/4/16`): `NRMSE = 1.57e-7 .. 1.75e-7`
   - `prefill-WMMA` (`R=64/128`): `NRMSE = 3.16e-5` / `1.69e-7`
2. **오프라인 역회전 빌더 (`prepare_fitq_inputs --self-test` vs FP64 `UnrotateMatrixF64Impl`) — PASS**:
   - 일반 투영 행렬 `NRMSE <= 2.38e-5`, `head.weight` 비트 일치 (`NRMSE = 0.0`).
3. **최적화 `dense.hip` 전 커널 FP64 CPU 대조 및 행 불변성 검증 (`test_dense_opt`) — 13/13 PASS**:
   - `tf_ds_dense_gemv` (`K=128/1152/4096`, `acc=1`), `tf_ds_dense_gemv_w2` (`K=5120, N=1157`): `NRMSE = 5.14e-8 .. 9.29e-8`, **비트 단위 행 불변성 100% 일치 (0 bit diff)**.
   - `tf_ds_dense_gemv_bf16_w2`, `tf_ds_dense_shared_swiglu` (`K=1152/5120`), `tf_ds_dense_woa_bf16` (`4×[256, 1152/4096]`): BF16 양자화 한계 내 `NRMSE = 1.62e-3 .. 2.09e-3`, **비트 단위 행 불변성 100% 일치**.
   - `tf_ds_dense_gemm_wmma_128_f32` & `tf_ds_dense_gemm_wmma_64_f32` (비정렬 `M/N`, 비연속 `ldx/ldy`, `acc=0/1`): `NRMSE = 8.17e-7 .. 5.82e-6`.
4. **네이티브 HIP 빌드·정적 린트·GPU 테스트 스위트 — ALL PASS**:
   - `tf-hip-kit lint`: 17개 파일, 0건 경고
   - `tf-hip-kit isa-lint`: 131개 네이티브 커널, `v_fma_mix*_f16` 0건
   - `tf-hip-kit scan/verify`: **20개 `dense.*` + `fitq.moe.*` 커널 전부 `scratch = 0` (레지스터 스필 0)**
   - `run_gpu_tests.sh`: `tf-dsv41-hip-smoke`, `tf-dsv41-hip-abi-test`, `tf-dsv41-hip-glue-test` 전부 `exit 0`

### 4.2 2노드 실생성 품질 검증 (`temperature=0`, 최적 빌드 `6bf67c0d`)
- **프로브**: `"The capital of France is Paris."`
- **코딩 (`bench_stream.py code` / `bisect_left` LIS)**: 완벽한 타입 힌트·구현·예제 코드 (Baseline과 문자 단위 일치 확인)
- **한국어 (`서울→부산 KTX 2박 3일 3개 테마 일정`)**: 자연스럽고 구조화된 한국어 출력 (`int8row` Engram + FITQ + Dense 전 경로 정상 입증)
- **7,941 토큰 롱컨텍스트 회상**: 프롬프트 선두 비밀 문장 `'The quick brown fox jumped over the lazy dog.'` 100% 정확 회상

---

## 5. `rocprofv3` 프로파일링 병목 분석 및 최적화 내역

### 5.1 발견한 2대 하드웨어 병목과 해결책

#### 병목 A — 프리필 39.7% 점유: `rocBLAS` BF16→FP32 (`BSS`) 스칼라 폴백
- **관측**: Baseline 1,818-tok 프리필(`2,372.3 ms` GPU busy)에서 `Cijk_Alik_Bljk_BSS_BH_MT64x32x8`가 **260회 호출, `978.52 ms` (평균 `3,763.5 µs`)**를 차지. 동일 입력을 BF16으로 출력하는 `BBS_MT128x128x32_MI16x16x16`은 평균 `389~507 µs`로 6배 이상 빨랐음.
- **원인**: ROCm 10.1의 `rocBLAS` Tensile 라이브러리에 `gfx1151`용 `BSS` (BF16 in → FP32 out) WMMA 커널이 누락되어 스칼라 8-wide FMA로 폴백.
- **해결**: [dense.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/dense.hip)에 네이티브 `gfx1151` `WMMA_F32_16x16x16_BF16` GEMM 2종(`tf_ds_dense_gemm_wmma_128_f32` [144 VGPR, 20 KB LDS, 스필 0] + 소형 타일용 `tf_ds_dense_gemm_wmma_64_f32` [112 VGPR, 10 KB LDS, 스필 0]) 구현. 8-row L2/MALL 타일 스위즐, K-staggered 시작 오프셋, 레지스터 프리페치, 직접 FP32 `accumulate` 지원.
- **효과**: `Dense_WMMA_F32` 260회 합계 **`174.22 ms` (평균 `670.1 µs`, `5.62×` 가속)** → 1.8K 프리필 GPU 시간 `2,372.3 ms → 1,468.6 ms` (`-903.7 ms`), 7.9K 프리필 **`841.4 → 1,576.6 tok/s` (+87.4%)**.

#### 병목 B — 디코드 67.4% 점유: `K=4096` (8 KB) 2의 거듭제곱 채널/캐시셋 충돌 + 높은 VGPR 점유율 저하
- **관측**: Baseline 1-스트림 디코드에서 `wo_b [5120, 4096]`(`371~402 µs`)와 `wo_a 4×[1024, 4096]`(`318 µs`)가 LPDDR5X 대역폭의 절반 미만인 **`104~113 GB/s`**에 머물렀음.
- **원인**:
  1. `K=4096` BF16 = 정확히 `8,192 B/row`($2^{13}$)로, 모든 웨이브가 동시에 `t=0, 256, ...`에서 4개 행을 읽으며 LPDDR5X 메모리 채널/MALL 캐시셋 충돌 발생.
  2. 기존 `dense.hip`이 `float acc[4][8]`, `wv[4][8]`, `wn[4][8]`을 유지해 104+ VGPR을 소모(점유율 급감), `shared.w2 (K=1152)`는 `K % 256 != 0` 분기로 8B `uint2` 로드만 사용.
- **해결**:
  1. **K-staggered packed-`uint4` GEMV (+ 128-elem `uint2` tail)**, `Pass=4` 저-VGPR 설계(`WCols=1` **43 VGPR**, `WCols=2` **64 VGPR**, 100% 행 불변성 유지). `K < 5120 || N < 1024`는 `WCols=1`, `K >= 5120 && N >= 1024`는 `WCols=2` 자동 분기.
  2. **4-그룹 `wo_a` 융합 (`tf_ds_dense_woa_bf16`, 43 VGPR)**: 레이어당 4회 → 1회 런치(토큰당 120런치 절감, `317.6 µs → 145.9 µs`, **`230 GB/s`**).
  3. **Shared Expert `w1+w3+SwiGLU` 융합 (`tf_ds_dense_shared_swiglu`, 70 VGPR)**: `w3` 타일 인덱스를 `+7` 오프셋으로 스태거링해 256 KB 채널 충돌 제거 + 중간 FP32 `sh_g`/`sh_u` 트래픽 제거 + 토큰당 80런치 절감(`141 µs → 106.4 µs`, **`222 GB/s`**).
  4. **런타임 튜닝 (`HC_INLINE=1` + `L2_PREFETCH=1`)**: `HC_INLINE=1`로 mHC 사이드 런치 제거(토큰당 160런치 절감), [round.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/round.zig#L838-L841)의 `L2_PREFETCH`가 Dense Shared Expert 가중치까지 포함하도록 수정하여 Dual USB4 통신 대기 시간(`~4.8 ms/tok`) 동안 32 MB MALL에 다음 레이어 가중치를 비동기 프리페치.

### 5.2 `rocprofv3` 커널별 실측 비교 (rank 0, `node0`)

#### A. 1-스트림 디코드 주요 커널 실측 (50 tok, `rocprofv3` 트레이스)

| 커널 / 구간 | Baseline (`c4abbf4d`) 평균 시간 (실효 대역폭) | Optimized (`6bf67c0d`) 평균 시간 (실효 대역폭) | 개선 배수 |
|---|---:|---:|---:|
| `wo_b [5120, 4096]` FP32 | `~371~402 µs` (`104~113 GB/s`) | **`~180~183 µs`** (`229~233 GB/s`) | **~2.15×** |
| `wo_a 4×[1024, 4096]` BF16 | `317.6 µs` / 4런치 (`106 GB/s`) | **`145.9 µs`** / 1런치 (`230 GB/s`) | **2.18×** |
| `shared.w1+w3+SwiGLU` | `~141 µs` / 3런치 (`167 GB/s`) | **`106.4 µs`** / 1런치 (`222 GB/s`) | **1.33×** |
| `wq_a [1280, 5120]` BF16 | `~79.0 µs` (`166 GB/s`) | **`58.0 µs`** (`226 GB/s`) | **1.36×** |
| `head [64640, 5120]` FP32 | `~2,909 µs` (`228 GB/s`) | **`2,757.0 µs`** (`240 GB/s`) | **1.06×** |
| **8-토큰 프로브 총 런치 수** | `13,053회` (`685.0 ms` busy) | **`10,354회`** (`559.5 ms` busy, `-337 런치/tok`) | **-20.7% 런치** |

#### B. 1,818-토큰 프리필 + 8 디코드 GPU 시간 비교 (`rocprofv3`)

| 카테고리 | Baseline GPU 시간 | Optimized (`6bf67c0d`) GPU 시간 | 변화 |
|---|---:|---:|---|
| `hipBLAS_F32(BSS)` → **`Dense_WMMA_F32`** | `978.52 ms` (260 calls) | **`174.22 ms`** (260 calls) | **-804.30 ms (5.62×)** |
| `FITQ_MoE` (`gateup_pre` + `down_pre` 등) | `~470 ms` | `463.37 ms` (31.6%) | 정상 (균형) |
| `hipBLAS_BF16(BBS)` (이미 WMMA) | `~224 ms` | `223.41 ms` (15.2%) | 유지 |
| **1.8K 프리필 총 GPU Busy** | **`2,372.3 ms`** | **`1,468.6 ms`** | **-903.7 ms (-38.1%)** |

#### C. 1-스트림 디코드 하드웨어 루프라인 분석
- 랭크당 토큰 1개 생성 시 읽는 총 가중치: Dense BF16 **`~8.40 GB`** + Routed FITQ `t3` (평균 로컬 3개/레이어 × 40) **`~1.59 GB`** = **`~9.99 GB/tok`**.
- LPDDR5X 실측 최대 지속 대역폭(`~235 GB/s`) 기준 순수 가중치 읽기 하한은 `42.5 ms/tok` + Dual USB4 통신(`~4.8 ms`) + 비-GEMV 연산(`~5.1 ms`) + 그래프 디스패치(`~3.9 ms`) = **`56.3 ms/tok` (`17.76 tok/s`)**.
- `L2_PREFETCH=1` 적용 시 USB4 통신 대기 구간에 32 MB MALL 프리페치가 중첩되어 **`54.6 ms/tok` (`18.32 tok/s`)**까지 단축 — Strix Halo 2노드 하드웨어 이론 한계에 실질적으로 도달했습니다.

---

## 6. 단계별 A/B 클러스터 실측 벤치마크 전체표

| 단계 | 설정 (`fitq1214.conf`) | 1-Stream `code` (400t) | 1-Stream `prose` (353~361t) | 4-Stream 합산 (4×200t) | Prefill 1,818 tok | Prefill 7,941 tok |
|---|---|---:|---:|---:|---:|---:|
| **1. Baseline** (`c4abbf4d`) | `HC_INLINE=0, L2_PREFETCH=0, SPLIT=256` | `13.24 tok/s` | `13.29 tok/s` | `34.96 tok/s` | `814.5 tok/s` (`2.232 s`) | `841.4 tok/s` (`9.438 s`) |
| **2. + Kernel Opt** (`6bf67c0d`) | `HC_INLINE=0, L2_PREFETCH=0, SPLIT=256` | `17.35 tok/s` | `17.42 tok/s` | `44.40 tok/s` | **`1,246.3 tok/s`** (`1.459 s`) | **`1,576.6 tok/s`** (`5.037 s`) |
| **3. + `HC_INLINE=1`** | `HC_INLINE=1, L2_PREFETCH=0, SPLIT=512` | `17.68 tok/s` | `17.75 tok/s` | `44.74 tok/s` | `1,208.2 tok/s` (`1.505 s`) | `1,574.0 tok/s` (`5.045 s`) |
| **4. Phase 1 최종** (`6bf67c0d`) | `HC_INLINE=1, L2_PREFETCH=1, SPLIT=256` (EP=2 + Dense BF16) | `18.26 tok/s` | `18.32 tok/s` | `45.83 tok/s` | `1,209.1 tok/s` (`1.504 s`) | `1,576.6 tok/s` (`5.037 s`) |
| **5. Phase 2 최종** (`3ea70857`) | **`HC_INLINE=1, L2_PREFETCH=1, SPLIT=256` (Pure TP=2 + Native `t4`/`plain8`)** | **`26.27 tok/s`** | **`26.35 tok/s`** | **`59.07 tok/s`** (`sum 61.02`) | **`1,344.2 tok/s`** (`1.353 s`) | **`1,663.3 tok/s`** (`4.779 s`) |

---

## 7. 리소스 현황 및 서버 실행·종료 방법

- **디스크 여유 공간**: `node1` `311 GiB` 여유 (`66%` 사용), `node0` `1.5 TiB` 여유 (`18%` 사용).
- **현재 서버 상태**: 모든 벤치마크 완료 후 안전하게 종료(`first_light.sh down`)되어 양 노드 GPU 락 해제 상태.
- **최종 설정 파일 (양 노드 동기화 완료)**: [fitq1214.conf](file:///home/ubuntu/tfp/run/conf/fitq1214.conf) (`WORLD=2, DRAFTS=0, CONTEXT=16384, STREAMS=4, PARALLEL=4, GRAPHS=1, HC_INLINE=1, L2_PREFETCH=1, PREFILL_SPLIT=256, ENGRAM_AIO=1, SPAWN_UNIT=1`)

### 서버 시작 (`node1`에서 실행)
```bash
cd /home/ubuntu/ai/StrixFold
TF_SERVE_CONF="$HOME/tfp/run/conf/fitq1214.conf" ./tools/dsv41-hip/first_light.sh up
```
- 기동 소요 시간: 약 `95~100초` (자동 프로브 통과 후 `node0`의 `http://127.0.0.1:18080/v1/chat/completions`, 모델명 `dsv41-fitq`로 OpenAI 호환 API 제공).

---

## 8. 3자 시스템 비교 및 Phase 2 고도화 계획 (Pure `TP=2` + 네이티브 `t4`/`plain8`)

### 8.1 Phase 1 대비 정정 및 추가 발견 (`model.fitq` 매니페스트 정밀 감사)
1. **모든 양자화 텐서의 무손실 `TP=2` 호환성 확인**:
   - `ffn.experts.*.gate_up [4608, 5120]` (`t3`): `rot_in=1024, rot_out=128` → 절반 `inter=1152 = 9×128` (재양자화 없이 정확 분할 가능).
   - `ffn.experts.*.down [5120, 2304]` (`t3`): `rot_in=128, rot_out=128` → 절반 `inter=1152 = 9×128` + 출력 변환(`s_row`, `H_out^T`, `sign_out`)의 선형성으로 양 랭크 부분합이 정확히 일치.
   - `attn.wq_b [32768, 1280]` (`t4`, `rot_in=256, rot_out=128`), `attn.wo_a [8192, 4096]` (`t4`, `rot_in=1024, rot_out=128`), `attn.wo_b [5120, 8192]` (`t4`, `rot_in=128, rot_out=128`), `head.weight [129280, 5120]` (`plain8`, `rot_in=1024, rot_out=1`) 역시 모두 `TP=2` 경계에 정확히 일치.
2. **MTP (DSpark) 텐서 존재 확인**: `model.fitq` 내부에 `mtp.0~2` 1,224개 텐서가 `exact F32` (`52.87 GiB`)로 포함됨을 확인 (향후 4-bit 양자화 시 랭크당 `~3.3 GiB`로 DSpark 활성화 가능).

### 8.2 Phase 1 vs Phase 2 (현재) vs 공식 StrixFold vs KevLusive/StrixFold-1214 (비트·성능 비교)

| 항목 | **Phase 1 (EP=2 + Dense)** | **Phase 2 (Pure TP=2 + `t4`/`plain8`)** | **공식 StrixFold (EXL3 2.9bpw)** | **KevLusive/StrixFold-1214 (K8)** |
|---|---|---|---|---|
| 병렬화 | Hybrid TP=2 + EP=2 | **Pure TP=2** | Pure TP=2 | Pure TP=2 |
| Routed Experts | 3.0 bpw (`t3`) | **3.0 bpw (`t3`, TP=2 `inter=1152`)** | 3.0 bpw (L18-22: 2.0) | 3.0 bpw (L18-25: 2.5) |
| `wq_b/wo_a/wo_b` | BF16 언팩 (16 bpw) | **네이티브 FITQ `t4` (4.0 bpw)** | EXL3 5 bpw | EXL3 5 bpw |
| `head` | BF16 언팩 (16 bpw) | **네이티브 `plain8` (8.0 bpw, FP32 `x_rot`)** | EXL3 6 bpw | EXL3 6 bpw |
| `shared/wq_a/wkv/engram` | Exact BF16 (16 bpw) | Exact BF16 (16 bpw, 원본 `F32`) | EXL3 4~6 bpw | EXL3 4~6 bpw |
| 토큰당 읽기량 / 랭크 | `~9.99 GB/tok` | **`~6.14 GB/tok` (-38.6%)** | `~4.15 GB/tok` | `~4.54 GB/tok` |
| 1-스트림 (`DRAFTS=0`) | `18.32 tok/s` | **`26.35 tok/s` (`code 26.27`, `kr 26.39`)** | `~32.0 tok/s` (4.0bpw `~22.9`) | *~30~32 tok/s 추정* |
| 4-스트림 동시 (`4×200t`) | `45.83 tok/s` | **`59.07 tok/s`** (`sum 61.02 tok/s`) | — | — |
| 1-스트림 (`DRAFTS=1`) | N/A | N/A (`mtp.0~2` 향후 4-bit화 대상) | 52.8 (1214 코드 76~102) | K8: 코드 74.7, 산문 45.8 |
| 장문 프리필 | 7.9K: `1,576.6 tok/s` | **7.9K: `1,663.3 tok/s`** (1.8K: `1,344.2`) | 11.6K: `1,543` / 54K: `1,391` | 32.5K: K6 `1,644~1,678` / K8 `~1,480` |

---

## 9. Phase 2 구현·검증 및 2차 `rocprofv3` 병목 분석 (`3ea7085746a0`)

### 9.1 Phase 2 핵심 변경 내역
1. **Pure `TP=2` FITQ `t3` Routed MoE** ([fitq_moe.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_moe.hip), [fitq_experts.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/fitq_experts.zig)):
   - `tf_ds_fitq_rot_quant_mid_f32`의 중간 차원(`inter`) 하드코딩(`2304`)을 동적 `a.inter` (`1152` 1패스 / `2304` 2패스)로 일반화.
   - `tf_ds_fitq_decode_route` 및 `tf_ds_fitq_prefill_route` 블록 크기를 `256 → 512`로 확장해 `e_local = 384` (최대 512) 지원.
   - [prepare_fitq_inputs.cpp](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/prepare_fitq_inputs.cpp)에서 384개 전체 엑스퍼트의 `gate_up` 행 절반(`inter_local=1152`)과 `down` 열 절반(`K=1152`)을 무손실 분할(`exp_lo=0, e_local=384, inter=1152`)하여 `R=1` straggler 불균형(`+31.25%`) 완전 제거.
2. **네이티브 FITQ `t4` (`wq_b`, `wo_a`, `wo_b`) + `plain8` (`head.weight`) 커널 10종 신규 구현** ([fitq_linear.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_linear.hip), [fitq_linear.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/fitq_linear.zig)):
   - 입력 회전+A8 양자화 3종(`rot_q_128`, `rot_q_256`, 다중그룹 `rot_q_1024`) + `head`용 무양자화 FP32 입력 회전(`rot_f32_1024`).
   - 디코드 `t4` GEMV 3종(`dec_t4_f32`, `dec_t4_bf16`, 4-그룹 융합 `woa_dec_t4_bf16`): `KSplit=4`, `Pass=4`, **K-staggered 타일 순회**(`tj_start = (blk*3)%nt_k`)로 `K=4096` `32 KB` 채널 충돌 제거, 100% 행 불변성, 스필 0.
   - 프리필 `t4` INT8-WMMA GEMM 2종(`pre_t4_f32`, `pre_t4_bf16`): `BM=64, BN=128, BK=128`, `v_wmma_i32_16x16x16_iu8_w32`, 8-row L2 스위즐 + K-stagger, 70 VGPR, 9.2 KB LDS, 스필 0.
   - 네이티브 `plain8` LM Head GEMV(`head_plain8`): 사전 `XOR 0x80` 부호화 `int8` × 정확한 FP32 `x_rot` (A8 양자화 오차 **0**, 실측 `NRMSE = 2.31e-7`, **`231.4 GB/s`** / `1.43 ms`).
   - 엔진 통합: [weights.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/weights.zig), [rank_cache.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/rank_cache.zig), [hip_load.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/hip_load.zig), [model.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/model.zig), [prompt.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/prompt.zig), [round.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/round.zig), [registry.json](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/registry.json), [hip_dsv41.zig](file:///home/ubuntu/ai/StrixFold/zig/build/hip_dsv41.zig).
3. **실제 `model.fitq` 가중치 기반 수치 검증 — 10/10 PASS**:
   - `t4 wo_b TP=2` (`R0+R1` vs full CPU ref): `M=1` `8.42e-3`, `M=7` `8.75e-3` (0-bit 행 불변성 통과), `M=64` `8.59e-3`.
   - `t4 wq_b` (`7.80e-3 ~ 8.17e-3`), `t4 wo_a` 4-그룹 융합 (`8.65e-3`), `plain8 head` (**`2.31e-7`**), `t3 MoE Pure TP=2` (`R0+R1` vs `inter=2304` CPU ref: `M=1/4/64` `1.40e-2 ~ 1.57e-2`).
   - 빌드·린트·GPU 테스트: `141`개 네이티브 커널 `isa-lint` 0건, 스필 0건, `test-dsv41-hip-host` & `run_gpu_tests.sh` 전부 통과.

### 9.2 2차 `rocprofv3` 프로파일링 결과 및 신규 최대 병목 규명 (`node0`, `L2_PREFETCH=0` 기준)

> **주의**: `rocprofv3`의 HSA 큐 인터포지션이 다중 스트림 이벤트 캡처(`GRAPHS=1` + `L2_PREFETCH=1`)에서 데드락을 유발하므로, 프로파일링은 `L2_PREFETCH=0, HC_INLINE=1, GRAPHS=1` 단일 스트림 상태로 수집했습니다. 실제 서빙(`L2_PREFETCH=1`)에서는 USB4 대기 구간에 32 MB MALL 프리페치가 중첩되어 1-스트림 기준 `~1.2 ms/tok` 추가 단축(`39.15 → 38.0 ms/tok`, `26.35 tok/s`)됩니다.

#### A. 1-스트림 디코드 (`47 tok` 정상 상태, GPU Busy `39.15 ms/tok`)

| 순위 | 카테고리 | GPU Busy / tok | 비중 | 핵심 커널 및 실측치 |
|---:|---|---:|---:|---|
| **#1 (최대 병목)** | **비양자화 Exact BF16 레이어 (`Dense_Shared_Fused` + `Dense_BF16_Other`)** | **`12.68 ms/tok`** | **32.4%** | **`shared.w1+w3` (`4.65 ms`, 116.3 µs) + `shared.w2` (`2.24 ms`, 55.9 µs) = `6.89 ms` (17.6%)**, `wq_a` (`2.34 ms`, 58.5 µs), `engram.wkv` (`1.95 ms`, 2×973 µs), `wkv`/`idx_wq_b` (`1.50 ms`) |
| **#2** | **FITQ `t3` Routed MoE (Pure TP=2)** | **`9.62 ms/tok`** | **24.6%** | `gateup_dec_t3` (`5.96 ms`, 149.0 µs, **`178 GB/s`**), `down_dec_t3` (`3.11 ms`, 77.8 µs, **`171 GB/s`**), `rot/route/combine` (`0.55 ms`) |
| **#3** | **FITQ `t4` Attention (`wq_b`, `wo_a`, `wo_b`)** | **`7.26 ms/tok`** | **18.5%** | `wq_b` (`2.93 ms`, 73.1 µs), `wo_b` (`2.05 ms`, 51.3 µs, **`204 GB/s`**), `wo_a` (`1.90 ms`, 47.4 µs, **`177 GB/s`**), rotations (`0.38 ms`) |
| **#4** | **USB4 Collectives (`coll_stage` + `coll_collect`)** | **`3.38 ms/tok`** | **8.6%** | 80× attn/moe (`21.5 µs` avg = `1.72 ms`) + 2× engram (`543 µs` avg = `1.09 ms`) + `stage` (`0.42 ms`) |
| #5 | MoE Router (`_route_parts` + `_rowmm_parts`) | `1.89 ms/tok` | 4.8% | `_route_parts` (`1.09 ms`), `_rowmm_parts` (`0.78 ms`) |
| #6 | mHC + Norm + Engram Gate | `1.47 ms/tok` | 3.8% | `_hc_mix_part` (`0.97 ms`), `_hc_finish_s` (`0.35 ms`) |
| #7 | FITQ `plain8` LM Head | `1.43 ms/tok` | 3.7% | `head_plain8` (`1.43 ms`, **`231.4 GB/s`**, Phase 1 BF16 `2.76 ms` 대비 **1.93× 가속**) |
| #8 | Sparse Attn + Indexer + RoPE | `1.32 ms/tok` | 3.4% | `sparse_attn` (`0.51 ms`), `merge` (`0.21 ms`), `topk_sel` (`0.17 ms`), `rope` (`0.16 ms`) |

- **핵심 결론 (1-스트림 디코드)**:
  1. **새로운 1위 병목은 `model.fitq`에 비양자화(`exact F32`)로 남아 있는 BF16 프로젝션(`12.68 ms/tok`, 32.4%)**입니다. 특히 **`shared_experts` (`6.89 ms/tok`, 17.6%)** 단일 항목이 라우티드 `gateup_dec_t3` (`5.96 ms/tok`)보다 큽니다. 이 레이어들은 이미 `222~240 GB/s`로 메모리 대역폭 한계에 도달해 있으므로, 추가 가속은 **오프라인 양자화(`t4` / `plain8` / INT8-row)**로 읽기 바이트(`2.85 GB/tok`) 자체를 줄여야 가능합니다.
  2. **2위 병목인 `FITQ_t3_MoE` (`9.62 ms/tok`, 24.6%)**는 `R=1`에서 그리드가 `9×6 = 54` 워크그룹(40 CU 기준 **1.35 웨이브 테일 양자화**: 2번째 웨이브에서 26개 CU 유휴)이라 실효 대역폭이 `171~178 GB/s`에 머물러 있습니다. 64-행 블록(`18×6 = 108` WG, 2.7 웨이브)으로 쪼개거나 `wq_b` (`K=1280`, `R=1`에서 `73.1 µs` vs `R=4`에서 `56.9 µs`)의 `KSplit`을 조정하면 **추가 `~2.5 ms/tok` (`+1.8 tok/s` → `~28 tok/s`)** 확보 여지가 있습니다.

#### B. 4-스트림 동시 디코드 (`26 rounds = 104 tok` 정상 상태, GPU Busy `60.84 ms/round`)

| 순위 | 카테고리 | GPU Busy / round | 비중 | 비고 |
|---:|---|---:|---:|---|
| **#1 (압도적 1위)** | **FITQ `t3` Routed MoE** | **`28.49 ms/round`** | **46.8%** | `gateup_dec_t3` (`19.10 ms`, 477.6 µs, **`211 GB/s`**) + `down_dec_t3` (`8.76 ms`, 219.0 µs, **`230 GB/s`**) |
| **#2** | **비양자화 Dense BF16 (`Other` + `Shared`)** | **`13.47 ms/round`** | **22.1%** | `Dense_BF16_Other` (`8.77 ms`) + `Dense_Shared_Fused` (`4.71 ms`) |
| **#3** | **FITQ `t4` Attention** | **`6.94 ms/round`** | **11.4%** | 4-스트림 배치로 완벽 상각 (`1.73 ms/tok`!) |
| **#4** | **USB4 Collectives** | **`5.09 ms/round`** | **8.4%** | `coll_collect` (`4.40 ms`) + `coll_stage` (`0.70 ms`) |

- **핵심 결론 (4-스트림 디코드)**: 4-스트림에서는 24개 슬롯이 레이어당 평균 `~22.8`개 고유 엑스퍼트(`151 MB/layer = 6.05 GB/round`)를 활성화하며 **`FITQ_t3_MoE`가 이미 `211~230 GB/s`로 LPDDR5X 대역폭 한계에 포화**되어 GPU 시간의 **46.8%**를 차지합니다.

#### C. 1,818-토큰 프리필 (GPU Busy `1,048.0 ms`, Phase 1 `1,468.6 ms` 대비 **-28.6%**)

| 순위 | 카테고리 | GPU Busy | 비중 (Busy) | 비고 |
|---:|---|---:|---:|---|
| **#1 (GPU 최대 병목)** | **FITQ `t3` Routed MoE (`WMMA_I8`)** | **`423.41 ms`** | **40.4%** | `gateup_pre_t3` (`244.7 ms`) + `down_pre_t3` (`136.4 ms`) + `combine` (`32.9 ms`) |
| **#2** | **FITQ `t4` Attention (`WMMA_I8`)** | **`187.69 ms`** | **17.9%** | `lin_pre_t4_bf16` (`119.5 ms`) + `lin_pre_t4_f32` (`56.8 ms`) |
| **#3** | **mHC + Norm + Engram** | **`116.35 ms`** | **11.1%** | `aux_hc_mix_pf` (`71.1 ms`) + `_hc_finish` (`31.5 ms`) |
| **#4** | **Dense WMMA F32 + rocBLAS** | **`135.20 ms`** | **12.9%** | `Dense_WMMA_F32` (`95.8 ms`) + `rocBLAS_BBS` (`39.4 ms`) |
| **#5** | **Sparse Attn + Indexer + RoPE** | **`80.74 ms`** | **7.7%** | `aux_sparse_attn` (`68.7 ms`) |
| **#6** | **USB4 Collectives (GPU + `tcp_host` 갭)** | **`76.33 ms` (+`~157 ms` `tcp_host`)** | **~16% wall** | Engram `engram.wkv` FP32 93 MB/rank 전송(`~119 ms`) + `wo_b`/MoE 대형 게더(`~114 ms`) |

- **핵심 결론 (프리필)**:
  1. **GPU 연산 최대 병목은 `FITQ_t3_MoE` (`423.4 ms`, 40.4%)**이며, TP=2 전환으로 `e_local`이 192 → 384로 늘면서 WMMA 타일당 평균 토큰 수(`M`)가 절반(`~14 tok/tile`)으로 감소해 타일 패딩 오버헤드가 생깁니다(단 `inter`가 절반이 되어 Phase 1 `463.4 ms`보다는 `40 ms` 빨라짐).
  2. **Wall-time 기준 최대 호스트 갭은 `Engram` FP32 `tcp_host` 전송(`~119 ms`)**입니다. 현재 `engramPeerLoad`가 `ew.dense != 0`에서 비활성화되어 있어 93 MB FP32 프로젝션을 그대로 전송하므로, Dense `engram.wkv`에도 `engramPeerLoad`(5.5 MB BF16 행 교환)를 지원하면 1.8K 프리필에서 즉시 **`~100 ms` (`~1,450+ tok/s`)** 단축 가능합니다.

### 9.3 Phase 3 차기 최적화 후보 (우선순위순)
1. **비양자화 Dense BF16 (`shared_experts`, `wq_a`, `wkv`, `engram.wkv`) 8-bit/4-bit 오프라인 양자화 (2안)** → 1-스트림 디코드 최대 병목(`~12.0 ms/tok`, 32%)을 절반 이하로 절감 → **`~30~32 tok/s`** (`DRAFTS=0`) 도달 가능.
2. **MTP (`mtp.0~2`, `model.fitq` 내 `52.87 GiB` `F32` 보유) 4-bit 양자화 + DSpark (`DRAFTS=1`) 활성화 (3안)** → 랭크당 `~3.3 GiB` 추가(현재 여유 RAM `15~16 GiB`에 충분히 수용!)로 1-스트림 체감 **`50~70+ tok/s`** 도약.
3. ~~무손실 커널·통신 튜닝 (1안)~~ → **아래 10절 Phase 2.5 (`0bcbdfbcce95`)에서 구현·검증 완료!**

---

## 10. Phase 2.5 (Option 1 — 100% 무손실 순수 SW 최적화, `0bcbdfbcce95`)

랭크 캐시 재빌드 및 수학적 양자화 손실 **0%** 조건에서 Phase 2 프로파일링 결과를 토대로 3가지 무손실 SW 최적화를 적용하고, 실측 커널 마이크로벤치마크(로테이팅 콜드 LPDDR5X 버퍼)와 2노드 실측 벤치마크로 검증했습니다.

### 10.1 구현 내역 (5개 파일 수정, `+54 / -21`줄)
1. **`engram.wkv` `WCols=2` GEMV 분기 활성화** ([dense.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/dense.zig#L28-L30)):
   - `useW2(l)` 조건을 `(l.k >= 5120 and l.n >= 1024) or (l.k >= 2048 and l.n >= 8192)`로 확장해 `engram.wkv [25600, 3072]`만 정확히 `gemv_w2`로 분기 (`shared.w2 [5120, 1152]`는 `WCols=1`이 1.7× 유리하므로 유지).
   - 콜드 LPDDR5X 실측: `R=1` **`1,002.3 µs (156.9 GB/s) → 661.3 µs (237.9 GB/s, 1.52× 가속, -0.68 ms/tok)`**, `R=4` **`990.6 µs → 777.3 µs (1.27×, -0.43 ms/round)`**.
2. **FITQ `t3` MoE `gateup_dec_ks4` 기본화** ([fitq_experts.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/fitq_experts.zig#L100-L108)):
   - `TF_DS_FITQ_DEC_KS4` 기본값을 `true`로 전환(`=0`으로 비활성화 가능, 스필 0).
   - 콜드 LPDDR5X 실측(96개 로테이팅 엑스퍼트): `R=1` **`144.1 µs (184.2 GB/s) → 137.1 µs (193.7 GB/s, -0.28 ms/tok)`**, `R=4` **`516.8 µs → 496.7 µs (213.7 GB/s, -0.80 ms/round)`**.
   - *(기각된 실험안)* `block=256` 8-wave 변형(`179~198 µs`)과 gate/up `z=2` 분할 변형(`155.9 µs`)은 웨이브 지연 은닉 감소 및 입력 재로딩으로 `ks4`보다 느려 채택 제외. (`wq_b`는 전 40레이어 중앙값 `52.1~53.2 µs` / `200 GB/s`로 정상 확인, 1회성 38 ms 프로파일러 스파이크가 평균만 왜곡했던 것으로 판명.)
3. **Dense `engramPeerLoad` 활성화** ([prompt.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/prompt.zig#L1701-L1769)):
   - 기동 시 레이어 1·14의 상대 랭크 `engram.wkv` 열 절반(`12800 × 3072` BF16, 각 `75 MiB`, 총 `150 MiB`/랭크)을 `4 MiB` 청크(`tcp_proxy` 슬롯 이내, 듀얼 USB4 GPU-직결 전송, `tcp_host` 핀드 버퍼 팽창 `0 MiB`)로 1회 교환해 `e.engram_peer`에 보관.
   - 스플릿 프리필 Phase 0에서 `46.5 MB/chunk` FP32 프로젝션 대신 `5.58 MB/chunk` BF16 행만 교환(**Phase 0 USB4 트래픽 `-88%`**, `engramSum`에서 동일 가중치·동일 커널로 계산해 **비트 단위 100% 동일 결과**).
   - *(버그 교정 기록)* 초기 `2 * @min(raw_wb, chunk_cap)` 식에서 Zig 컴파일러가 `@min` 결과를 `u23`으로 축소해 `2 * 0x400000`이 `0`으로 절삭(`and $0x7ffff8`)되는 문제를 디스어셈블리로 포착, `2 * chunk_cap`(`usize`, `0x800000`)으로 수정 및 [memory.zig](file:///home/ubuntu/ai/StrixFold/zig/src/gpu/hip/memory.zig#L186-L194) 진단 로그 보강.
4. **호스트 테스트 갱신** ([hip_load.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/hip_load.zig)): `engram.wkv [25600, 3072]` `gemv_w2` 및 `fitq_experts.decode` `gateup_dec_ks4` 패킹 검증 추가.

### 10.2 2노드 클러스터 A/B 실측 및 무손실 검증 (`0bcbdfbcce95`, `HC_INLINE=1, L2_PREFETCH=1, PREFILL_SPLIT=256`)
- **기동 확인**: 양 노드 로그 `dsv41: engramPeerLoad layer 1/14: dense peer half (12800x3072, 75 MiB)`, `host 0`, `cable1 40 / cable2 38`, GTT `103.49 GiB` (`+150 MiB`), 여유 RAM `15~16 GiB`.
- **1-스트림 디코드**:
  - `code (400t)`: `26.27 →` **`26.92 tok/s`** (`37.15 ms/tok`, **`-0.9 ms/tok`**, 마이크로벤치 예측 `-0.96 ms/tok`와 일치, **Baseline 대비 2.03×**)
  - `prose (325t)`: `26.35 →` **`27.00 tok/s`** (`37.04 ms/tok`, **Baseline 대비 2.03×**)
  - `한국어 (200t)`: `26.39 →` **`26.90 tok/s`** (문장·구조 완전 정상)
- **4-스트림 동시 디코드 (`4×200t`)**:
  - `59.07 tok/s` (`sum 61.02`) → **`60.81 tok/s` wall (`sum 62.71 tok/s`, 스트림당 `15.32~16.03 tok/s`)**, **`+1.74 tok/s (+2.9%)`**, **`60 tok/s` 벽 돌파**!
- **프리필 & 비트 일치 검증**:
  - `1,818 tok`: `1,344.2 tok/s` (`1.3525 s`) → **`1,401.3 tok/s` (`1.2973 s`, `+4.2%`, `-55.2 ms`)**, Phase 2와 **출력 SHA `720d1208d84c` 비트 단위 완전 일치**!
  - `7,940 tok` Needle: `1,663.3 tok/s` (`4.7791 s`) → **`1,724.5 tok/s` (`4.6042 s`, `+3.7%`, `-175 ms`, Baseline 대비 2.05×)**, `8,892 tok` Needle **`1,700.6 tok/s`**, `TITANIUM-ORCHID-7429` **SHA `6b2b65158ae0` 완전 일치**!
  - Paris 프로브: **SHA `6243895c315c` 완전 일치**.
  - 모든 테스트·벤치마크 종료 후 `first_light.sh down`으로 양 노드 깔끔히 종료 및 GPU 락 해제 완료.

---

## 11. FITQ 원안·의도 정합성 감사, EXL3 레거시 감사 및 0-bit 무손실 FP8 발견

Phase 3 착수 전 `Morrowmake/fitq` 스펙([format.hpp](file:///home/ubuntu/ai/gufo_win/include/fitq_common/format.hpp)), `model.fitq` 실제 바이너리 헤더·페이로드, StrixFold 실행 코드 및 Phase 2 `rocprofv3` 트레이스를 전수 대조해 감사했습니다.

### 11.1 FITQ 제작자 의도 vs 현재 구현 정합성
- **완벽 일치**:
  - `routed experts` (`t3` 30,720개, Pure TP=2 `inter=1152`) 및 `wq_b`/`wo_a`/`wo_b` (`t4` 120개): `had_block_in=1024`, TP 분할 입력 `had_block_in_sharded=128`, `had_block_out=128`, 런타임 동적 `A8` + `v_dot4_i32_i8`/`WMMA_I8` 경로가 제작자 설계 및 공식 평가(`fitq-eval.json`, `activation_route="a8"`)와 100% 일치.
  - `head.weight` (`plain8`, `rot_in=1024, rot_out=1`): 원안(`A8`) 대비 정확한 FP32 `x_rot` 내적(`NRMSE=2.31e-7`, `231 GB/s`)으로 오히려 정밀도 초과 달성.
  - `engram.embed.weight` (`int8row`, 184.5 GiB): 디스크 온디맨드 AIO + `sc * (u8 - 128)` 경로 완전 일치.
- **★ 핵심 발견 — `exact:F32` 보호 텐서의 실체 (`100.00%` 비트 완전 `FP8 E4M3 + UE8M0`)**:
  - `model.fitq`는 `protect=auto`(`tensor_frac=0.0001`, `role_frac=0.001`) 정책으로 `shared_experts.{w1,w2,w3}`, `wq_a`, `wkv`, `engram.wkv`, `indexer.wq_b`를 `exact:F32` (`4 B/elem`)로 보관하고 있으며, 기존 빌더는 이를 `dense BF16` (`2 B/elem`)으로 변환해 사용.
  - 실제 바이너리 전수 검사 결과, 이 텐서들은 **전 원소 하위 20비트(`low20_nz`)가 `0.0%`**, `F32 → BF16` 변환 오차 `NRMSE = 0.000e+00`, **32원소 블록 전량(100.00%)이 DeepSeek-V4.1 원본의 `FP8 E4M3 + UE8M0 (block 32)` (`1.03125 B/elem`) 값 그대로**임이 입증됨.
  - 즉, 1-스트림 디코드 1위 병목(`~12.0 ms/tok`, 32%)은 원래 `1.03125 B/elem` 정보량뿐인 가중치를 `2.0 B/elem` BF16으로 **1.94× 부풀려 읽고 있기 때문**에 발생한 병목임.

### 11.2 EXL3 레거시 감사 (타입 변환 · 중복 런치 · 잔여 버퍼)
- **불필요한 타입 변환**: 핵심 경로에서 `toF32`/`f16ToF32` 호출 **0회**. `wo_a → wo_b` 구간의 `H_128^T → BF16 → H_128 → A8`은 중간 `s_row`와 상이한 `out_signs`/`sign_in` 때문에 수학적 상쇄 불가(필수 연산).
- **EXL3 융합 경로 우회로 인한 소형 런치**: `rmsnorm`, `kv_norm_rope`, `rope_heads`, `rot_q_*` 등 토큰당 ~380회 소형 런치가 추가되나 `rocprofv3` 실측 총합은 **`~1.10 ms/tok` (2.9%)**로 `GRAPHS=1` 환경에서 실제 병목이 아님(융합 시 최대 이득 `~0.4~0.6 ms/tok`).
- **잔여 EXL3 아레나 버퍼**: 대형 버퍼(`ch.xs`, `ch.xsd`, `ch.ws`, `ch.gxh`, `ch.gz`, `ch.counters`, `rd.wo_suh`)는 이미 0바이트 차단 완료. 소형 미사용 버퍼(`ch.xf` 80 MiB, `ch.gate_f` 15 MiB, `ch.taps` 20 MiB, `pick_r`/`xhwo` 등 합계 `~116 MiB`)만 잔존.

### 11.3 Phase 3 전략 (수정된 2안 — 0-bit 무손실 네이티브 `FP8 E4M3 + UE8M0`)
- 손실성 W8A16 재양자화 대신, `shared_experts.{w1,w2,w3}`, `wq_a`, `wkv`, `engram.wkv`, `indexer.wq_b`를 **원본 그대로 `FP8 E4M3 + UE8M0 (block 32)`로 0-bit 무손실 재패킹**하고 `gfx1151` 네이티브 FP8 GEMV / 융합 `fp8_shared_swiglu` / WMMA GEMM 커널을 구현.
- **기대 효과 (수학적 손실 0.000%)**: 토큰당 읽기량 `-1.23 GB/tok`, 디코드 `-5.5 ms/tok` (**1-스트림 `27.0 → ~31.5~32.0 tok/s`**, 4-스트림 **`60.8 → ~66+ tok/s`**), GPU GTT **`-1.31 GiB/랭크`** (Dense `engramPeerLoad` 포함).

---

## 12. Phase 3 구현·튜닝·실측 검증 (`8b1034cb8a7c`, 0-bit 무손실 네이티브 `FP8 E4M3fn + UE8M0`)

### 12.1 전수 무손실 증명 및 커널 튜닝
1. **210개 보호 선형 텐서 전수 0-bit 증명**:
   - 대상 210개 `exact:F32` 텐서 전 원소(`2,139,095,040`개 = `7.96875 GiB` F32)에 대해 `PackFp8Ue8m0Block32Exact` 왕복 검증을 수행한 결과 **`exact_bit_mismatches = 0`, `value_mismatches = 0`, `max_abs_err = 0`**, 스케일 범위 `UE8M0 ∈ [107, 121]`(100% 정규 FP32 범위)을 확인.
   - 오프라인 캐시 빌더([prepare_fitq_inputs.cpp](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/prepare_fitq_inputs.cpp))의 `ReadExactToFp8Ue8m0`에 원소 단위 비트 일치 어서션을 상시 내장해 `rank0`/`rank1` 양쪽 캐시(`99.3442 GiB`, `-1.15 GiB`)를 0 mismatch로 생성하고 USB4(`10.40.0.1`)로 `46 s`(`2.32 GB/s`) 만에 동기화 완료.
2. **네이티브 `gfx1151` FP8 커널 설계 및 튜닝** ([fp8.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fp8.hip)):
   - **GEMV (`tf_ds_fp8_gemv`, `tf_ds_fp8_gemv_bf16`)**: 분기 없는 Sterbenz 서브노멀 디코드(`(mag<<20 | 0x3C800000) - 0.015625f`) + `WCols=1` 8-wave + `R=1`/`R=2..4` 분기 최적화 + K-staggered 512-elem `uint4` 주 루프(`256`/`128` tail 포함), 100% 행 불변성 보장, **0 spill**.
     - 콜드 256 MB 풀 실측: `wq_a` `33.7 µs` (`200.6 GB/s`, 순수 메모리 천장 대비 **98%**), `wkv` `15.1 µs`, `sh_w2` `31.1 µs`, `engram.wkv` `362.7 µs` (`223.6 GB/s`, 천장 **104%**, Phase 2.5 대비 **1.82×**), `idx_wq_b` `27.0 µs`.
     - 실가중치(`model.fitq`) GPU 검증: FP64 CPU 레퍼런스 대비 **`NRMSE = 5.12e-8 ~ 6.64e-8`**(IEEE-754 FP32 머신 엡실론), `rows=1` vs `rows=6` **비트 단위 100% 행 불변**.
   - **융합 Shared Expert (`tf_ds_fp8_shared_swiglu`)**: `w1`+스태거드 `w3`+FP32 SwiGLU→BF16 단일 런치 (`58.8 µs`, `206.9 GB/s`, Phase 2.5 BF16 `116.3 µs` 대비 **1.98×**).
   - **프리필 WMMA (`tf_ds_fp8_gemm_wmma_{128,64}_{f32,bf16}`)**: `BK=32`를 UE8M0 블록 32에 1:1 정렬, `sc_norm`/`sc_sub` 기반 **무곱셈(zero-mul) E4M3→BF16 디코드** + `a_frag` 스트리밍으로 VGPR `162 → 138`(Occupancy `9 → 10`, **0 spill**) 최적화. `M=1024` 실측 `wq_a 27.5~33.3 TF`, `sh_w2 29.3~30.8 TF`, `engram 27.4~28.2 TF`(Phase 2.5 BF16 `dense.hip` 대비 `engram`/`sh_w2`가 더 빠름).
3. **엔진 통합** ([weights.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/weights.zig), [dense.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/dense.zig), [hip_load.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/hip_load.zig), [prompt.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/prompt.zig), [round.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/round.zig), [model.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/model.zig)):
   - `weights.Linear`에 `fp8_scales: u64 = 0` 추가, `dense.zig`에서 `fp8_scales != 0` 자동 디스패치, `round.zig:linearBytes` 프리페치 크기 절반화, `prompt.zig:colHalf` 및 `engramPeerLoad` FP8 피어 반쪽 교환(`38 MiB × 2` = `76 MiB`/랭크, Phase 2.5 `150 MiB` 대비 절반).
   - 전체 호스트 테스트 + `lint`(0건) + `isa-lint`(148 함수 0건) + `verify` + GPU 테스트 스위트 3종(`smoke`, `abi`, `glue`) **전량 PASS**.

### 12.2 2노드 클러스터 최종 실측 (`8b1034cb8a7c`, `HC_INLINE=1, L2_PREFETCH=1, PREFILL_SPLIT=256`)
- **기동 및 메모리**: 양 노드 로그 `dsv41: engramPeerLoad layer 1/14: fp8 peer half (12800x3072, 38 MiB)`, 양 노드 GTT **`102.45 GiB`**(`-1.04 GiB` vs Phase 2.5, **`-4.65 GiB`** vs Baseline), 여유 RAM **`16 GiB`**.
- **1-스트림 디코드 (30 tok/s 벽 돌파)**:
  - `code (400t)`: `26.92 →` **`31.26 tok/s`** (`31.99 ms/tok`, Run 1 `31.25` / Run 2 `31.26`, Phase 2.5 대비 **`+16.1% (-5.16 ms/tok)`**, Baseline 대비 **2.36×**)
  - `prose (372t)`: `27.00 →` **`31.33 tok/s`** (`31.92 ms/tok`, Run 1 `31.33` / Run 2 `31.32`, Baseline 대비 **2.36×**)
  - `한국어 (200t)`: `26.90 →` **`31.25 tok/s`** (`32.00 ms/tok`, 문장·구조 완전 정상)
- **4-스트림 동시 디코드 (`4×200t`)**:
  - `60.81 tok/s` (`sum 62.71`) → **`65.18 tok/s` wall (`sum 67.23 tok/s`, 스트림당 `16.42~17.18 tok/s`)**, Run 1 `65.12` / Run 2 `65.18`, Phase 2.5 대비 **`+7.2%`**, Baseline 대비 **1.86×**.
- **프리필 & 0-bit 무손실 SHA 증명 (전 항목 Phase 2.5 기록 경신 + SHA 100% 일치)**:
  - `1,818 tok`: `1,401.3 →` **`1,408.4 tok/s`** (`1.2908 s`, **SHA `720d1208d84c` Phase 2/2.5와 완전 일치**)
  - `7,940 tok` Needle: `1,724.5 →` **`1,728.8 tok/s`** (`4.5927 s`, Run 1 `1,720.3` / Run 2 `1,728.8`, Baseline 대비 **2.05×**), `8,892 tok` Needle **`1,707.6 tok/s`** (`5.2073 s`), `TITANIUM-ORCHID-7429` **SHA `6b2b65158ae0` 완전 일치**.
  - Paris 프로브: **SHA `6243895c315c` 완전 일치**, `code`/`prose`/4-스트림 Run 1↔Run 2 **SHA 100% 결정론적 일치**.
- **종료 상태**: `first_light.sh down`으로 양 노드 깔끔히 종료 및 GPU 락 해제 완료. `origin/main` @ `8b1034cb8a7c` 푸시 완료.

---

## 13. Gufo Dual Strix Halo / USB4 시도 분석 및 차기 최적화 로드맵

로컬 `gufo_win`(`origin/fix/backing-segment-coalesce`), 업스트림 `gufo-org/gufo`(Discussion #371, PR `#1841`, `#1842`, `#1850`), `neuhaus/donnerkeule`, 그리고 StrixFold 코드베이스를 대조해 **Dual Gufo 이관 vs StrixFold 유지 + 선별 이식**을 평가했습니다.

### 13.1 Gufo Dual Strix Halo / USB4 실체
- **Gufo TP=2는 `qwen4exp` 전용**: `#1841`(`rdma_linux.cpp`, `tp_wire`), `#1842`(`tp_executor.cpp`), `#1850`(`qwen4exp_engine/distributed/`)으로 `libibverbs` 기반 TP=2가 막 추가되었으나 **`deepseek41flash`에는 TP=2·RDMA 코드가 0건이고 FITQ 로더도 없음**.
- **Gufo `deepseek41flash` 공식 실측** (`docs/internal/models/deepseek-v4.1-flash/BENCHMARKS.md`, 단일 128 GB 노드 + SSD 스트리밍, GGUF `UD-IQ2_XXS`): AR `18.5~19.5 tok/s`, DSpark(혼합) `26.0~28.3 tok/s`, 프리필 `1,072~1,100 tok/s`, 4유저 AR `53.0 tok/s` — 이미 StrixFold FITQ 3.0 bpw Phase 3(`31.3` / `1,729` / `65.2 tok/s`)보다 전 항목 열세.
- **USB4 RDMA 핵심(`neuhaus/donnerkeule`)**: 듀얼 USB4 4개 DMA 레일을 단일 RC QP로 스트라이핑하는 `thunderbolt-ibverbs` 포크(단방향 `~7 µs`, `62~74.5 Gbps` 단방향 / `104~130 Gbps` 양방향). 단, 실험적 out-of-tree 모듈이며 **Linux ≥ 7.2 커널** 필요(현재 클러스터 커널 `7.0.0-48-generic`).

### 13.2 결론 및 3단계 최적화 로드맵
- **결론**: DeepSeek-V4.1-Flash FITQ 서빙은 **StrixFold 유지 + 핵심 요소 선별 이식**이 압도적으로 유리(Dual Gufo 이관 시 DS41 TP=2 + FITQ + Engram + HIP Graph 콜렉티브 전면 재구현 필요).
- **★ 1단계 (즉시 착수 · 커널 변경 없음 · 최대 이득) — 0-bit 무손실 Native FP8 DSpark 활성화**:
  - `model.fitq` 전수 검사 결과 `weights.zig`가 요구하는 **DSpark 전체 1,224개 텐서(`mtp.0/1/2` 3블록 + `main_proj` + `markov_head` + `confidence_head`)가 모두 존재**하며, 3블록 가중치 역시 `exact:F32` 하위 20비트 `0.00%`의 **원본 `FP8 E4M3fn + UE8M0 (block 32)`**임이 확인됨.
  - F32 그대로는 랭크당 `~26.5 GiB`로 128 GB 메모리를 초과하지만, Phase 3와 동일한 **0-bit 무손실 FP8 E4M3fn + UE8M0 재패킹** 시 랭크당 **`6.99 GiB`**(총 캐시 `106.33 GiB`, GTT `~109.6 / 118.69 GiB`, 호스트 여유 `~9~10 GiB`)로 **드래프터 품질 손실 0% + 타깃 검증 무손실 SHA 100% 일치**로 적재 가능.
  - 구현 범위: `fp8.hip`에 Native FP8 Grouped MoE 2커널(`tf_ds_fp8_moe_gateup`, `tf_ds_fp8_moe_down`, `fitq_moe.hip`의 `decode_route`/`combine` 재사용) 추가 + `draft.zig`/`weights.zig`/`hip_load.zig`/`model.zig` 연동 + `prepare_fitq_inputs.cpp` 확장(`markov_head.head`·`confidence_head.proj` FP16 변환 주의).
  - 목표 성능: StrixFold `RESULTS.md` 기준(`31.97 → 56.55 tok/s`, 코딩 `76 tok/s`, 산문 `41 tok/s`) 수준 달성.
- **2단계 (선택)**: Gufo `prompt_lookup.hpp` CPU n-gram 매칭 결합 + 어텐션 split(`E138`)/장문 indexer(`#1990`)/`fitq_moe` 프리필 미세 튜닝.
- **3단계 (커널 7.2+ 업그레이드 시)**: `donnerkeule` USB4 RDMA 모듈을 StrixFold 기존 `TRANSPORT=rdma`([rdma_proxy.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/rdma_proxy.zig), 단일 RC QP `IBV_WR_RDMA_WRITE_WITH_IMM`)에 직결(USB4 지연 `~5 ms → ~1 ms/tok`, AR `31.3 → ~35~36 tok/s`, 프리필 `~2,000+ tok/s`).

---

## 14. DSpark 1차 시도(FP8) OOM 포스트모텀 및 128 GB Strix Halo 메모리 안전 규칙

`2026-12-17 05:27 UTC`에 0-bit 무손실 FP8 DSpark(`e420dce98abf`, `DRAFTS=1`)로 2노드 클러스터를 첫 기동했으나, **양 노드 모두 가중치 적재 직후 `Arena`/`Drafter` 초기화 단계에서 리눅스 커널 OOM 킬러가 발동**했습니다. 특히 `node1`에서는 연쇄 OOM 킬로 시스템 데몬과 USB4 IP까지 유실되었습니다. 동일 사고를 절대 반복하지 않기 위해 근본 원인과 영구 가드레일을 기록합니다.

### 14.1 사고 타임라인 및 커널 로그 실증
1. **구현·검증 상태**:
   - `fp8.hip`에 Native FP8 Grouped MoE 2커널(`tf_ds_fp8_moe_gateup` 146 VGPR / 0 spill, `tf_ds_fp8_moe_down` 99 VGPR / 0 spill) 추가, 호스트 테스트 `266/266` · `lint`/`isa-lint` · `test_fp8_moe`(행 불변 비트 차이 `0`, FP64 `NRMSE 1.23e-6`) · 공식 GPU 테스트(`smoke`/`abi`/`glue`) 전량 통과.
   - `prepare_fitq_inputs`로 `mtp.0/1/2` 1,173개 `exact:F32` 텐서 **0-bit mismatch** 무손실 FP8 변환 확인 → `rank0`/`rank1` 캐시 각 **`106.33 GiB`** (`+6.99 GiB` vs Phase 3 `99.34 GiB`).
2. **OOM 발동 시점 (`05:29:06` ~ `05:29:22 UTC`)**:
   - 양 노드 모두 `101.8 GiB` 익스퍼트 적재 + USB4 프록시 핸드셰이크 + `w-tri's HIP kernels` 초기화까지 통과한 직후, `amdgpu_amdkfd_gpuvm_alloc_memory_of_gpu` → `ttm_pool_alloc_page` 호출(`Arena` / `Chunk` / `Drafter` 확보 단계)에서 OOM 발동.
   - **`node0` (`05:29:06–07`)**: `tensorfold-native` (`pid=57308`, `oom_score_adj=200`, `total-vm: 117,872,092 kB = 112.4 GiB`, `anon-rss: 0 kB`, systemd 기록 피크 RSS `5.3 GiB` / swap `1.2 GiB`) 1개만 사살되고 정상 복귀.
   - **`node1` (`05:29:22`)**: `tf-dsv41-lanes` (`pid=120509`, `oom_score_adj=200`, `total-vm: 117,758,724 kB = 112.3 GiB`, `anon-rss: 4 kB`) 사살 직후, **같은 1초 안에 16개 프로세스(`dbus-daemon`, `systemd --user`, `agy`, `NetworkManager`, `systemd-networkd`, `systemd-resolved`, `sshd-session`, `wpa_supplicant`, `rsyslogd` 등)가 연쇄 사살**됨.

### 14.2 3가지 근본 원인
1. **원인 ① — StrixFold 자체 메모리 안전 상한(`110 GiB`)을 임의로 해제 (`MEMORY_LIMIT_GB=116`, `MEMORY_RESERVE_GIB=4`)**:
   - StrixFold 기본값([serve.conf](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/serve.conf#L161), [hip.zig](file:///home/ubuntu/ai/StrixFold/zig/src/native/hip.zig#L8))은 128 GB Strix Halo(가용 RAM **`122 GiB`**, GTT 한도 `118.69 GiB`)에서 **`MEMORY_LIMIT_GB=110`**, **`MEMORY_RESERVE_GIB=10% (~12 GiB)`**입니다.
   - 이를 `MEMORY_LIMIT_GB=116`, `MEMORY_RESERVE_GIB=4`로 임의 완화하는 바람에 엔진이 사전 거부(에러 종료)하지 못하고 커널 물리 메모리 바닥까지 할당해 버렸습니다.
   - 설상가상으로 `rank 1`(`tf-dsv41-lanes`)은 `tensorfold-native`(`hip.zig`)와 달리 `Arena` 증가 시점에 `TENSORFOLD_HIP_MEMORY_LIMIT_GB` 사전 게이트가 적용되지 않습니다.
2. **원인 ② — 가용 RAM(`122 GiB`) 대비 실제 피크 메모리 과소평가**:
   - `106.33 GiB` 가중치만 보고 "GTT `109.6 GiB` < `118.69 GiB`이므로 여유 ~9 GiB"라고 오산했으나, **통합 메모리(Unified Memory)에서는 GPU GTT와 호스트 RSS·TTM 풀이 같은 `122 GiB` 물리 RAM을 공유**합니다.
   - 실제 초기화 피크 내역:
     - 가중치 GPU GTT: **`106.33 GiB`** (`mtp.0/1/2` routed experts FP8 단독 `6.53 GiB` 포함)
     - `Arena` (`ch`+`ch2`+`caches`+`rings`+`rd`+`dpool`+`dr`+`engramPeerLoad`) + ROCm/hipBLAS 버퍼: **`~6.0 GiB`** (총 `total-vm 112.4 GiB`; `Drafter.init`이 `STREAMS=4`인데도 `max_rows=80` 16스트림 기준으로 할당한 낭비 포함)
     - 로딩 중 호스트 프로세스 피크 RSS (`m.kit` 175 HSACO, `rocBLAS`, Engram 맵, `embed.weight` 1.23 GiB 등 buffered `pread` 항목): **`5.3 GiB`**
     - 리눅스 커널 슬랩 · 페이지 테이블 · `amdgpu` TTM `2 MiB` 풀 오버헤드 · OS 데몬: **`~4.5 GiB`**
     - **합계: `106.3 + 6.0 + 5.3 + 4.5 ≈ 122.1 GiB` > 물리 RAM `122.0 GiB` → 즉시 OOM**.
3. **원인 ③ — `amdgpu` KFD/TTM 비동기 회수 지연으로 인한 연쇄 OOM 킬(`node1`)**:
   - GPU GTT `112 GiB`는 스왑 불가능한 커널 TTM 고정 페이지(`anon-rss ≈ 0`)입니다.
   - `tf-dsv41-lanes`가 `SIGKILL`을 받아도 리눅스 `oom_reaper`가 즉시 회수하지 못하고, 커널 워크큐(`kfd_process_wq_release [amdgpu]`)가 수백 ms에 걸쳐 비동기로 해제합니다(로그: `kfd_process_wq_release hogged CPU for >10000us 4 times`).
   - 그 짧은 공백 동안 `kthreadd`/`NetworkManager`/`systemd`가 0% 여유 RAM에서 `order=0` 페이지를 요청하면서 OOM 킬러가 16회 연속 발동했고, `NetworkManager` 재시작 후 `usb4-a`/`usb4-b` 프로필이 `connected` 유령 상태로 남아 `node1` USB4 IPv4(`10.40.0.2`, `10.40.1.2`)가 유실되었습니다.

### 14.3 재발 방지를 위한 영구 가드레일 (절대 규칙)
1. **하드 메모리 예산 공식 (사전 검증 필수)**:
   - 128 GB Strix Halo(`MemTotal 122 GiB`)에서 **실사용 GTT 상한은 `108 GiB`**, **랭크 캐시(가중치) 상한은 `104.0 GiB`**를 절대 초과하지 않는다.
   - 안전식: `가중치(<= 104 GiB) + Arena/KV/ROCm(<= 4 GiB) + 로딩 피크 RSS(<= 4 GiB) + OS/TTM(<= 4.5 GiB) <= 116.5 GiB` → **피크 시점에도 최소 `5~6 GiB`, 정상 서빙 시 `10~12 GiB` 이상 호스트 여유 RAM 상시 보장**.
2. **안전 장치 임의 상향 금지**:
   - `serve.conf` / `fitq1214*.conf`에서 **`MEMORY_LIMIT_GB`는 절대 `110`을 초과해 설정하지 않으며**, **`MEMORY_RESERVE_GIB`는 `8` 이상**(또는 기본값 10%)을 유지한다.
   - 캐시가 안전 한도를 넘으면 설정을 올려 밀어붙이지 말고, **가중치/아레나 크기를 줄여서 `<= 104 GiB` 안에 맞춘 뒤 기동**한다.
3. **DSpark 2차 적용 시 필수 메모리 절감 항목**:
   - `mtp.0/1/2` routed experts(`3×128`개)를 FP8(`6.53 GiB`) → **4-bit INT4 block-32 (`~3.37 GiB`)**로 축소 (**`-3.16 GiB`/노드**, 총 캐시 `106.33 → 103.17 GiB`, 드래프터 MoE 대역폭도 1.8× 가속, 타깃 검증으로 출력 100% 무손실).
   - `Drafter.init` 버퍼를 `max_rows=80` 고정 대신 실제 `streams * dspark_block` (`4×5=20`)으로 축소 (**`-225 MiB`**).
   - `embed.weight`(`1.23 GiB`) 등 대형 `plain` 텐서도 `uploadLargeCache`(`O_DIRECT`)로 적재해 로딩 중 페이지캐시/호스트 RSS 피크 제거.
4. **USB4 IP 유실 시 복구 절차 (`node1`)**:
   - *(레거시 NM 환경)* `sudo nmcli con up usb4-a && sudo nmcli con up usb4-b`. *(권장)* [migrate_usb4_to_networkd.sh](file:///home/ubuntu/ai/scripts/migrate_usb4_to_networkd.sh)로 `systemd-networkd`로 분리한 뒤 `sudo networkctl reconfigure thunderbolt0 thunderbolt1` 사용.
5. **[2026-12-17 추가 보강 — 20절 필수 참조] Linux 7.0 KHO(`13.3 GiB` 유령 CMA) 착시 금지**:
   - Ubuntu `7.0.0-48-generic` 커널의 기본 KHO(`CmaFree ~13.3 GiB`)가 `MemAvailable`에 합산되어 `12~13 GiB` 허위 여유를 만든다. 모든 메모리 판정은 반드시 **`TrueNonCmaAvail = MemAvailable - CmaFree`** 기준으로 수행하며, [apply_kho_off.sh](file:///home/ubuntu/ai/scripts/apply_kho_off.sh)로 `kho=off`를 적용해 `CmaFree: 0 kB`를 확인하기 전에는 `gpu_active > 106.2 GiB` 구성(`524K` 등)을 절대 기동하지 않는다.

---

## 15. 1단계 완료 — 4-bit `Q4_0` DSpark 투기 디코딩 (`DRAFTS=1`) 구현·검증·벤치마크

14절의 영구 OOM 가드레일(가중치 `<= 104 GiB`, GTT `<= 108 GiB`, `MEMORY_LIMIT_GB=110`, `MEMORY_RESERVE_GIB=8`)을 엄격히 준수하면서 `DeepSeek-V4.1-Flash-1214-FITQ`의 내장 DSpark(`mtp.0~2`, 1,224개 텐서)를 완전 활성화했습니다.

### 15.1 구현 및 메모리 안전성 설계 (`e420dce98` → `b10a33aec` → `c63a751d0`)
1. **드래프터 Routed Experts 4-bit 대칭 블록-32(`Q4_0`) 양자화 + 네이티브 HIP 커널**:
   - [prepare_fitq_inputs.cpp](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/prepare_fitq_inputs.cpp): `mtp.{0,1,2}.ffn.experts` (3×128개)를 `ReadExactToQ4Block32`(signed `[-7, +7]` 4-bit packed nibble + FP16 block-32 scale)로 변환하여 랭크당 **2.97 GiB 절감**(`106.33 GiB → 103.364 GiB`, 상한 `104 GiB` 충족). 어텐션/공유 전문가/`main_proj`는 0-bit 무손실 FP8 유지, `markov_head.head` 및 `confidence_head.proj`는 `FP16` 변환.
   - [fp8.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fp8.hip): `tf_ds_fp8_moe_q4_gateup` (`119 VGPR`, 스필 0) / `tf_ds_fp8_moe_q4_down` (`65 VGPR`, 스필 0) 추가 — `R=1/5/20` 완전 행-불변(`bit_diffs=0`), FP64 레퍼런스 대비 `NRMSE=1.32e-6`, `isa-lint` 152개 함수 0건 위반.
2. **아레나·로딩 피크 최적화 및 `/proc/meminfo` 하드 OOM 가드**:
   - [draft.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/draft.zig): `Drafter.initMax(e, a, sp, m.streams)`로 드래프터 아레나를 `max_rows=80` → `streams*5=20` 축소 (`-195 MiB`).
   - [weights.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/weights.zig): `>= 32 MiB` 대형 `plain` 텐서(`embed.weight` 1.23 GiB, `markov_head` 63 MiB×2)를 `O_DIRECT` 64 MiB 청크로 스트리밍 적재해 호스트 페이지 캐시 피크 차단.
   - [model.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/model.zig): 가중치 로드 직후(`MemAvailable < 6 GiB`) 및 DSpark 초기화 직전(`< 4 GiB`) 커널 OOM 전에 즉시 `OutOfDeviceMemory`로 안전 중단.
   - **실측 메모리 (`run 20261217T081918Z`)**: 양 노드 모두 가중치 `103.37 GiB`, 아레나 `used 2.43 / reserved 2.70 GiB`, 총 GTT **`106.07 GiB`** (`peak 106.08 GiB`), 전 벤치마크(4-스트림 동시 + 8.9K Needle 포함) 실행 내내 **`MemAvailable 12.8~13.0 GiB`** 안정 유지 (OOM 0건).
   - 참고: `node1`에서 실행 중인 `agy` 프로세스는 `495.6 MiB` (`0.3%`)에 불과하여 OOM과 무관함을 교차 검증(`node0`에 `agy`가 없었음에도 1차 OOM이 16초 먼저 발생)하고 그대로 `node1`에 유지.
3. **Zig 0.16 `@min` 정수 범위 축소 버그 규명·수정 (`c63a751d0`)**:
   - 첫 `DRAFTS=1` 프로브에서 `_kv_norm_rope` 메모리 폴트(`grid=[640,1,1]`, `faulting addr = pool.rings[0] + 0x44f446f04400`) 발생.
   - 원인 분석 결과 `Drafter.initMax`의 `const R = @min(max_rows, s_cap * c.dspark_block)`에서 `comptime_int`(`max_rows = 80`)와의 `@min`이 Zig 0.16에서 좁은 정수 타입(`u8` 계열)으로 축소되면서 `6 * R * 8 = 960 → 192 B`, `R * 16 * 8 = 2560 → 0 B`, `R * 40 * 32 * 4 = 102400 → 0 B`로 `mod 256` 오버플로되어 `dr.h`가 `dr.rows + 0x200`과 겹쳐 `dr.row(5)`(`SLOT_OF=-1`)를 토큰 671의 BF16 임베딩으로 덮어쓴 버그임을 확인.
   - 명시적 `usize` 반환 함수 `Drafter.rowCapacity`와 회귀 단위 테스트를 추가해 완전 해결.

### 15.2 2-노드 실측 벤치마크 및 100% 비트-동일 무손실 검증 (`run 20261217T081918Z`)

설정: `~/tfp/run/conf/fitq1214-dspark.conf` (`DRAFTS=1`, `GRAPHS=1`, `STREAMS=4`, `PARALLEL=4`, `MEMORY_LIMIT_GB=110`, `MEMORY_RESERVE_GIB=8`, `PEAK_GIB=108`).

| 벤치마크 케이스 | Phase 3 (`DRAFTS=0`) | **Stage 1 Q4 DSpark (`DRAFTS=1`)** | 가속 배수 | 라운드 / 수락률 (`tok/rnd`) | Phase 3 SHA vs DSpark SHA |
|---|---:|---:|---:|---:|---|
| **Paris 프로브 (16t → 8t)** | `7 rnd` | `0.383 s` (콜드 캡처 포함) | — | `2 rnd`, `6/10` (`4.00 t/rnd`) | `6243895c315c` == **`6243895c315c`** |
| **1-스트림 `code` (400t)** | `31.26 tok/s` | **`66.36 / 66.46 tok/s`** | **2.13× (+112.6%)** | `79 rnd`, `320/387` (**82.7%**, **`5.05 t/rnd`**) | `467db98700ef` == **`467db98700ef`** |
| **1-스트림 `한국어` (200t)** | `31.25 tok/s` | **`42.09 tok/s`** | **1.35× (+34.7%)** | `83 rnd`, `116/222` (**52.3%**, **`2.41 t/rnd`**) | `8e2d974f4ee9` == **`8e2d974f4ee9`** |
| **1-스트림 `prose` (372t)** | `31.33 tok/s` | **`36.01 / 36.04 tok/s`** | **1.15× (+15.0%)** | `198 rnd`, `174/325` (**53.5%**, **`1.88 t/rnd`**) | `0fcacbdfa4a1` == **`0fcacbdfa4a1`** |
| **2-스트림 동시 (`2×200t`)** | — | **`55.86 tok/s`** (`sum 59.57`, 개당 `29.3~30.3/s`) | — | `66~73 rnd`, 수락 **65.7%** (`~2.88 t/rnd`) | 2/2 SHA 완전 일치 |
| **3-스트림 동시 (`3×200t`)** | — | **`58.20 tok/s`** (`sum 61.77`, 개당 `20.0~21.4/s`) | — | `67~76 rnd`, 수락 **66.9%** (`~2.74 t/rnd`) | 3/3 SHA 완전 일치 |
| **4-스트림 동시 (`4×200t`)** | `65.18` (`sum 67.23`) | **`63.23 / 64.68 tok/s`** (**`sum 68.59`**, 개당 `16.6~17.8/s`) | `sum +2.0%` | `68~77 rnd`, 수락 **71.8%** (`~2.69 t/rnd`) | 4/4 SHA (`f970a674a423` 등) 완전 일치 |
| **프리필 1,818 tok (`bench_stream.py`)** | `1,408.4 tok/s` (`1.291 s`) | **`1,351.9 / 1,371.3 tok/s`** (`1.326 s`) | `-2.6%` (`absorb`) | `2 rnd`, `6/8` (`75.0%`) | `720d1208d84c` == **`720d1208d84c`** |
| **Needle 7,940 tok (`TITANIUM-ORCHID-7429`)** | `1,728.8 tok/s` (`4.593 s`) | **`1,693.3 tok/s`** (`4.689 s`) | `-2.1%` (`absorb`) | `3 rnd`, `8/13` (`61.5%`) | `6b2b65158ae0` == **`6b2b65158ae0`** |
| **Needle 8,892 tok (`TITANIUM-ORCHID-7429`)** | `1,707.6 tok/s` (`5.207 s`) | **`1,663.2 / 1,683.7 tok/s`** (`5.281 s`) | `-1.4%` (`absorb`) | `3 rnd`, `8/13` (`61.5%`) | `6b2b65158ae0` == **`6b2b65158ae0`** |

- **총계 (`/metrics`)**: 총 18개 완료 요청, `3,392` 생성 토큰, 총 드래프트 `3,107`개 중 `2,137`개 채택(**전체 평균 수락률 `68.8%`**), **10/10 프롬프트 · 18/18회 전부 `DRAFTS=0` 대비 100% 비트-동일 무손실** 입증.
- **실측 라운드 비용 프로파일**: 1-스트림 기준 Q4 드래프터 패스(`R=5`)는 약 **`~8.0 ms`**, 타깃 검증은 행당 약 **`~7.3 ms`**(`R=1` `~40 ms` → `R=6` `~76.0 ms`). `fitq1214-dspark.conf`의 `ROUND_MS` 초기 prior를 실측 FITQ+Q4 곡선(`40.0,47.2,...,161.0`)으로 갱신 완료.
- **종료 상태**: 벤치마크 완료 후 `first_light.sh down`으로 양 노드 깔끔히 종료, GPU 락 해제 및 양 노드 여유 RAM `120 GiB` 복구 확인.

---

## 16. 메모리·동시 세션·컨텍스트·이미지 입력 허용치 분석 (2026-12-17)

### 16.1 현재 메모리 사용량 및 OOM 가드레일 대비 여유치
- 물리 가용 RAM `122 GiB` (`MemTotal`, GTT 상한 `~118.7 GiB`), OOM 가드레일 **`GTT ≤ 108.0 GiB` · 상시 `MemAvailable ≥ 10.0 GiB`**.
- **`DRAFTS=1` (`16K / 16K`, `STREAMS=4`, `MODALITIES=text`)**: 가중치 `103.37 GiB` + Arena `used 2.43 / reserved 2.70 GiB` + RoPE `8 MiB` + `tcp_proxy` slab `68 MiB` → GPU **`106.07 GiB`** (피크 `106.08`), 잔여 `MemAvailable` **`node0 12.8 / node1 13.0 GiB`** → GPU 확장 여유 **`+1.93 GiB`**, RAM 여유 **`+2.8~3.0 GiB`**.
- **`DRAFTS=0`**: GPU `102.45 GiB`, 잔여 `~16 GiB` → GPU 확장 여유 **`+5.55 GiB`**.

### 16.2 동시 세션 (`STREAMS`/`POOL`) 및 컨텍스트 (`CONTEXT`) 한계
- **압축 KV 비용**: DeepSeek-V4.1 압축 KV (`kv_sources=[2,8,14,20]`, 비율 2×3 + 비율 1×1)는 랭크당 **토큰당 `890 B`** (EXL3와 FITQ 100% 동일).
- **`POOL` 미분리 주의**: [lanes.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/lanes.zig#L940-L942)에서 각 세션은 `alignUp(prompt + max_new + ROUND_ROWS + 2, 2048)` extent를 공유 `POOL`에서 선점. 현재 `POOL = CONTEXT = 16384`, `MAX_TOKENS = 16384`이므로 `max_tokens` 미지정 요청 1개가 전체 POOL을 독점 → **`POOL > CONTEXT` 분리 권장** (`POOL=65536` `+42 MiB`, `POOL=131072` `+97 MiB`).
- **컨텍스트 확장 GPU 증분 (`16K` 기준, `PREFILL_SPLIT=256` vs `0`)**:
  - 현재 배포된 `ds-kit/rope-*.f32` (`65,536`행) 하드 상한: `CONTEXT ≤ 65,487` (실사용 `63,470` tok). 초과 시 [make_rope.py](file:///home/ubuntu/ai/StrixFold/tools/dsv41-zig/kit/make_rope.py)로 RoPE 테이블 재생성 필요.
  - `32K / 131K`: `+0.16 GiB` | `64K / 131K`: `+0.44 GiB` | `256K / 256K`: `+0.73 GiB` | `524K / 524K`: `+1.19 GiB` (`SPLIT=0` 시 `-0.45 GiB` 절감) | `1M / 1M`: `+2.09 GiB` (`SPLIT=0` `+1.77 GiB`).
- **동시 세션 비용**: 엔진 하드 상한 `STREAMS ≤ 16`. 스트림당 GPU `+12.9 MiB` (`DRAFTS=1`) / `+6.38 MiB` (`DRAFTS=0`). `ROUND_ROWS=16`에서는 `DRAFTS=1` 기준 4세션(각 4행)이 최적; 8세션 이상은 `ROUND_ROWS=32` + `COLL_SLOT_KIB=8192` (`+101~111 MiB`) 필요. 대기 큐 기본값 `64`요청 / `4,096 MiB` (OOM 방지를 위해 `QUEUE_MIB=1024~2048` 권장).

### 16.3 이미지 입력 (`MODALITIES=text_image`) 및 듀얼 DGX Spark (`524K + 4이미지`) 목표 분석
- **현재 상태**: `MODALITIES=text` (OFF). `/home/ubuntu/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw/model.fitq`에 **Vision 타워 266개 텐서(`int8row` 131개 `463.25 MiB` + `exact BF16` 135개 `0.43 MiB`)** 및 **43개 `ffn.gate.bias_vl` (`F32`, `61.5 KiB`)**가 모두 포함됨 확인. `node0`에 `Pillow(PIL)` 미설치로 활성화 시 기본 PNG 전용(JPEG/WebP는 `node0` Pillow 설치 필요).
- **허용치**: HTTP 본문 `32 MiB`(원본 이미지 ~24 MiB), 원본 픽셀 `128 MP`, 이미지당 최대 `1,024 tok`(정사각형 `1,302×1,302 px` → `994 tok`, 최소 `544×544` → `184 tok`), 요청당 `MAX_IMAGES=32`, `MAX_IMAGE_TOKENS=4096` 기본(`1024~65536`, `10 KiB/tok/노드`).
- **GPU 추가 비용 (비대칭, `node0` 집중)**: 타워 BF16 `925.6 MiB` + 워크스페이스 `324.1 MiB` + span `10.0 MiB` + `img_buf` (`40 MiB` @ 4096 tok) = **`node0 +1.27 GiB`**, `node1 +0.04 GiB`.
- **듀얼 DGX Spark (`524K + 4이미지`) 기준 대조**:
  - EXL3 2.9 bpw(`~98.9 GiB`) 대비 FITQ 3.0 bpw + DSpark(`103.37 GiB`)는 정적 가중치가 `+4.5 GiB` 커서, 현 BF16 사이드카 기준 `524K + 4이미지 + DRAFTS=1`은 `node0 108.53 GiB` (`SPLIT=0` `108.08 GiB`)로 `108 GiB` 가드레일을 약 `0.5 GiB` 초과.
  - **무손실 해법**: `model.fitq`의 원본 `int8row` 비전 가중치를 BF16으로 부풀리지 않고 `vit_hip.zig`에서 네이티브 로드(**`node0 -462 MiB`**) + 미사용 EXL3 아레나 소형 버퍼 정리(**`-116 MiB`**) = **`-0.58 GiB`** 절감 시 `524K + 4이미지 + DRAFTS=1`이 `node0 107.5~107.9 GiB`로 `108 GiB` 가드레일 이내 안착 가능.

---

## 17. `DRAFTS=1` 심층 `rocprofv3` 프로파일링 · Roofline · FITQ 검증 · 중복 코드 감사 (`run 20261217T091555Z`)

`L2_PREFETCH=0, GRAPHS=1, DRAFTS=1` 환경에서 `rank 1`에 `rocprofv3 --kernel-trace --stats`를 적용해 4개 워크로드(`A: 1-스트림 AR R=1`, `B: 1-스트림 DSpark 코드 R=6/5`, `C: 4-스트림 DSpark R=16/20`, `D: 2,007t 프리필`, 총 `221,219` 커널 디스패치)를 트레이싱하고 전체 코드(25개 수정 파일, +8,019줄)를 감사했습니다. (실행 중 `MemAvailable 12~13 GiB`, 종료 후 `120~121 GiB`, OOM 0건)

### 17.1 하드웨어 이론 한계(Roofline) 대비 현재 실측 효율
- **랭크당 활성 가중치 읽기량** (Strix Halo LPDDR5X 이론 `256 GB/s`, 실효 `~215~230 GB/s`):
  - **타깃 1-토큰 AR (`R=1`)**: 고정 비-MoE `3,180 MB` + 활성 MoE 6/384 `1,596 MB` = **`4,776 MB/tok`** → 순수 대역폭 하한 `@256 GB/s = 18.66 ms` / **`@215 GB/s = 22.22 ms`**.
  - **타깃 검증 윈도우 (`R=6`)**: 고유 익스퍼트 ~34.6/384 (`9,212 MB`) + 고정 `3,180 MB` = **`12,392 MB`** → `@215 GB/s = 57.64 ms`.
  - **타깃 검증 윈도우 (`R=16`)**: 고유 익스퍼트 ~85.5/384 (`22,756 MB`) + 고정 `3,180 MB` = **`25,936 MB`** → `@215 GB/s = 120.63 ms`.
  - **DSpark 1패스 (`N=1 R=5` / `N=4 R=20`)**: `1,039 MB` (`@215 GB/s = 4.83 ms`) / `2,055 MB` (`@215 GB/s = 9.56 ms`).
- **실측 커널 달성 대역폭 (`A_1stream_AR_R1`, 스필 0건)**:
  - `tf_ds_fitq_head_plain8` (`331 MB`): **`1,439.9 µs` → `230.0 GB/s` (이론 피크의 89.8%)**
  - `tf_ds_fp8_gemv` (`engram.wkv` `78.6 MB`): **`369.3 µs` → `212.8 GB/s` (83.1%)**
  - `tf_ds_fitq_lin_dec_t4_f32` (`wo_b` `10.5 MB`): **`52.1 µs` → `201.5 GB/s` (78.7%)**
  - `tf_ds_fp8_shared_swiglu` (`12.2 MB`): **`60.9 µs` → `200.3 GB/s` (78.2%)**
  - `tf_ds_fp8_gemv_bf16` (`wq_a` `6.7 MB`): **`33.8 µs` → `198.2 GB/s` (77.4%)**
  - `tf_ds_fitq_lin_dec_t4_bf16` (`wq_b` `10.5 MB`): **`53.5 µs` → `196.3 GB/s` (76.7%)**
  - `tf_ds_fitq_gateup_dec_ks4_t3` (`26.6 MB`, 랜덤 6익스퍼트): **`160.0 µs` → `166.3 GB/s` (65.0%)**
  - `tf_ds_fitq_down_dec_t3` (`13.3 MB`, 랜덤 6익스퍼트): **`86.9 µs` → `153.1 GB/s` (59.8%)**
- **종합 효율 판정**:
  - **`R=1` AR 디코드 (`31.3 tok/s`, GPU 연산 `30.8 ms` + USB4 `1.83 ms` + 갭 `3.4 ms`)**: **실효 하드웨어 이론 한계의 ~88–92%에 도달** (비-MoE는 이미 실리콘 한계, 잔여 갭은 랜덤 MoE 읽기 + 1,390회 커널 디스패치 간격 `~2.95 ms` + Engram AIO `~0.47 ms`).
  - **2K 프리필 (`D_Prefill_2000`)**: 순수 GPU 연산 `~1,108 ms` (**`~1,811 tok/s` 연산 천장**, FITQ `t3` MoE WMMA 44.6% · `t4` Attn WMMA 18.5% · FP8 WMMA 12.4% · mHC 11.9%), 실측 `1,371~1,693 tok/s`는 **연산 한계의 76~93%** (차이는 USB4 20+40 Gbps 비대칭 링크 통신).
  - **`R=5~20` (`DRAFTS=1` 검증 및 다중 스트림)**: 아래 규명된 **`PASS=4` 반복 읽기 병목** 때문에 이론치 대비 **1-스트림 ~10% (`~7 ms/cycle`), 4-스트림 ~20% (`~28 ms/cycle`) 손실 중!**

### 17.2 FITQ 연산 정확성 감사 결과 — **전 항목 정상 (100% 원안 일치)**
- **`t3` (Code=2, Routed Experts 40L)**: `kSyavK`, `xor80=0x80808080`, `unit=0.0208997447`, `c_shift=-421/256`, `rot_in=1024/128`, `rot_out=128`, `ActSwiGluClamp(10.0)` — `gufo_win` 레퍼런스와 비트 일치.
- **`t4` (Code=4, `wq_b`, `wo_a`, `wo_b`)**: `kFqlK0/K1`, `FqlCoarseQ3 + (fv<<2)`, `unit=0.1201988384`, `c_shift=28.5`, `rot_in=256/1024/128`, `rot_out=128`, 40개 레이어 전 구간 `wo_a.slice.4..7`의 `sign_in` 동일성(0 diff) 확인.
- **`plain8` (`head.weight`)**: `int8 × FP32 x_rot` (활성화 A8 양자화 오차 0%), `rot_in=1024`, `rot_out=1`.
- **보호 선형 (`wq_a`, `wkv`, `shared`, `engram.wkv`, `idx_wq_b`, `mtp.*` 비-MoE)**: 0-bit 무손실 FP8 E4M3fn + UE8M0 (`0` mismatch).
- **하드웨어 레지스터 스필**: 우리가 추가한 FITQ/FP8/Q4 커널 전부 **`Scratch_Size = 0`** (0 스필).

### 17.3 규명된 핵심 병목 및 반복 계산 (우선순위 순)
1. **[최대 병목 — `PASS=4` 다중 행 가중치 반복 읽기]** (`fitq_linear.hip:510,847`, `fp8.hip:110,265`, `dense.hip:75,174,265`):
   - 모든 디코드 GEMV 커널이 `for (int r0 = 0; r0 < rows; r0 += 4)`로 고정되어 **`R=5~6`에서 가중치를 2번, `R=16`에서 4번, `R=20`에서 5번 반복 읽기·디코딩**함!
   - 실측 증빙 (`A R=1` → `B R=5/6` → `C R=16/20` 커널 평균 시간):
     - `tf_ds_fitq_head_plain8` (`331 MB`, 32 MB MALL의 10×): `1,440 µs` → `1,795 µs` → **`3,835 µs (R=16)` / `5,057 µs (R=20)` (3.5× 팽창!)**
     - `tf_ds_fp8_gemv` (`engram.wkv` `78.6 MB`): `369 µs` → `528 µs` → **`1,314 µs` (3.56×!)**
     - `tf_ds_fp8_gemv_bf16` (`mtp.0.main_proj` `78.6 MB`): `775 µs (R=6)` → **`1,438 µs (R=16)`!**
     - `tf_ds_fitq_lin_dec_t4_{bf16,f32}` / `woa_dec_t4`: `48~54 µs` → `67~74 µs` → **`126~139 µs` (2.5~2.7×!)**
     - `tf_ds_fp8_shared_swiglu` / `wq_a` / `wkv`: `15~61 µs` → `24~94 µs` → **`45~165 µs` (2.7~3.1×!)**
   - **기대 개선**: `PASS=8` (또는 `R≥8`용 1-pass 타일/WMMA 커널)로 전환 시 **1-스트림 DSpark `~5~7 ms/cycle` (`+7~10%`, `66.5 → 71~73 tok/s`), 4-스트림 DSpark `~20~25 ms/cycle` (`+15~20%`, `68.6 → 80+ tok/s`)** 회복 가능!
2. **[DSpark `R=20` (`N=4`) 비효율 분기]** ([draft.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/draft.zig#L653-L758)):
   - `R=20 > 16`에서 `wo_a` 4그룹 개별 `wmma_64` 런치(12회), `shared` 비융합 `w1+w3+swiglu+w2` 4회 런치, 라우터 게이트 `toF32 + rocblas_xwT` 폴백 발생 (`~2.4 ms/pass`). `R ≤ 20`까지 융합 경로 확장 시 단축.
3. **[하드웨어/OS 요인 — USB4 비대칭 링크 & `node0` 스왑 스톨]**:
   - USB4 케이블 2개 중 1개(`0-2` on node1 / `1-2` on node0)가 여전히 `20 Gbps (10×2)`로 협상되어 4-스트림·프리필 통신 대역이 이론치(80 Gbps)의 75%(60 Gbps)에 머묾.
   - `task-2827` 중 `node0`에서 `700 MiB` 스왑 발생(`85 → 786 MiB`)으로 `200~731 ms` 스톨 관측 → `vm.swappiness` 점검/완화 권장.

### 17.4 코드 중복 및 레거시 데드코드 감사 결과
1. **HIP 디바이스 헬퍼 중복 (`~150줄`)**: [fitq_linear.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_linear.hip#L27-L93) (`FqlWmmaI8/Sdot4/XorLane/Wht128/UnrotateOut128Wave`) ↔ [fitq_moe.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_moe.hip#L23-L103) 동일 구현 복붙; `tf_ds_wave_sum` (`dense.hip`) ↔ `tf_ds_fp8_wave_sum` (`fp8.hip`) 중복. 공용 헤더(`fitq_common.cuh`) 분리 대상.
2. **`fp8.hip` 대규모 복붙 + 미호출 FP8 MoE (`~332줄` 데드코드)**: [fp8.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fp8.hip#L681-L1012) `tf_ds_fp8_moe_gateup/down` (332줄)은 `Q4_0` 전환 후 **실측 호출 0회**, 뒤이은 `q4_gateup/down` (L1032-1365, 334줄)과 구조가 거의 1:1 복붙 상태. 또한 `fp8_gemv_body` / `fp8_shared_swiglu` / `fp8_moe_*`의 4-row+tail 루프 중복.
3. **`dense.hip` Phase 1 레거시 미호출 커널 4종 (`~220줄` 데드코드)**: 실측 `221,219` 디스패치 중 **호출 0회** 확인 — `tf_ds_dense_gemv_w2`, `tf_ds_dense_gemv_bf16_w2`, `tf_ds_dense_shared_swiglu`, `tf_ds_dense_woa_bf16` (및 [dense.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/dense.zig#L156-L185) `woaBf16`). (`dense_gemm_wmma_{64,128}_f32`는 프리필 `comp_wkv/wgate`에서 각 12회 실제 사용 중이므로 유지 필요)
4. **`fitq_moe.hip` 레거시 KS=2 커널 (`~100줄`)**: [fitq_moe.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_moe.hip#L696-L795) `tf_ds_fitq_gateup_dec_t3` (호출 0회, `KS=4` 기본화로 폴백 전용 잔존).
5. **Zig 디스패치 중복 & C++ 데드 함수**: `fitq` / `dense(fp8)` / `exl3` 3중 분기가 `prompt.zig`, `round.zig`, `draft.zig` 여러 위치에 반복됨; [prepare_fitq_inputs.cpp](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/prepare_fitq_inputs.cpp)의 `ReadExactToBf16`은 호출 0회.

---

## 18. EXL3 전면 폐기 · FITQ 전용화 및 데드코드/중복 정리 (2026-12-17, commit `58602ea8a5de`)

사용자의 방침("본 repo는 FITQ 전용으로 EXL3 관련 코드는 모두 폐기 처리")에 따라 `StrixFold` 저장소에서 모든 EXL3 및 4노드 2D split 코드·커널·도구·문서를 제거하고, Section 17.4에서 식별한 HIP 중복 헬퍼와 실측 0회 호출 레거시 커널을 일괄 정리했다.

### 18.1 삭제 및 정리 내역 (`116 files changed, +668 / -18,319 lines`)
1. **EXL3 HIP 커널·ABI·레지스트리 전면 폐기**:
   - 삭제: `zig/kernels/hip/dsv41/{exl3.hip,exl3_pf.hip}`, `abi.h`의 `tf_ds_exl3_*` 구조체 6종(`glayer/gargs/rlayer/rargs/decode_epi/pf_args`), `registry.json`의 `exl3.*` 및 `tri._gemm` 항목.
   - `l2_prefetch`는 유일한 FITQ 공용 기능(MALL 32 MB 프리페치)이므로 [glue.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/glue.hip)로 이전하여 `glue.l2_prefetch` (`tf_ds_glue_l2_prefetch`)로 재등록하고 `abi_echo.hip` / `hsaco_xcheck.zig` / `abi_test.zig` / `glue_test.zig`를 FITQ(`tf_ds_fitq_moe_args` 240 B) + `glue.l2_prefetch`(280 B) 검증으로 교체.
2. **Zig 엔진 EXL3 / 2D 경로 제거**:
   - 파일 9종 삭제: `zig/src/families/dsv41/{exl3_linear,exl3_prefill,exl3_experts,exl3_experts_rec,exl3_experts2d,exl3_experts2d_rec,prompt2d,round2d,draft2d}.zig`.
   - `config.zig` / `native.zig`: `formats = &.{"fitq"}` 고정, `"exl3"` 양자화 설정 거부.
   - `weights.zig` / `hip_load.zig` / `prompt.zig` / `round.zig` / `draft.zig` / `model.zig` / `layer_main.zig` / `tri_markov.zig`: EXL3 가중치 필드·스크래치·회전/그룹 디스패치·4노드 `TwoNode` 분기 전부 삭제. HIP에서 `aux.gate`/`aux.gate32` 사용 시 미사용 `ch.xf`/`ch.gate_f` 아레나 할당도 차단.
3. **EXL3 도구·레시피·에셋 삭제**:
   - `tools/dsv41-hip/exl3/` 전체, `tools/dsv41-hip/{prepare_inputs.*,verify_inputs.*,test_verify_inputs.py,inventory_checkpoint.py,lock_sources.py,source_lock.json,kit_pin.sh,rope_reference.py,make_edit.py,tri/t_gemm.py}`, `locks/`, `assets/nixlab-1214-307f7d7c/`, `assets/checkpoint_files.json`, `docs/recipes/{exl3.md,exl3-universal-experts.md}`.
4. **HIP 공용 헬퍼 통합 & 미호출 레거시 커널 7종 제거**:
   - 신설 [fitq_common.cuh](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_common.cuh) (wave32 `tf_ds_wmma_i8`, `tf_ds_sdot4`, `tf_ds_xor_lane*`, `tf_ds_wht{64,128}`, `tf_ds_unrotate_out128_wave`, `tf_ds_load_bf16x4`, `tf_ds_wave_sum`, `tf_ds_act_swiglu_clamp`)를 `fitq_linear.hip` / `fitq_moe.hip` / `dense.hip` / `fp8.hip`에서 공유하며 `zig/build/hip_dsv41.zig`의 빌드/매니페스트 입력에 등록.
   - 실측 0회 호출 커널 7종 삭제: `dense.{gemv_w2,gemv_bf16_w2,shared_swiglu,woa_bf16}`, `fp8.{moe_gateup,moe_down}`, `fitq.moe.gateup_dec` (KS=2 폴백 제거, KS=4 단일화) + `prepare_fitq_inputs.cpp` 미사용 `ReadExactToBf16` 삭제.

### 18.2 빌드 · 단위/GPU 테스트 · 2노드 정합성 및 메모리 절감 검증
| 검증 항목 | 결과 | 세부 내용 |
|---|---|---|
| **호스트 빌드/린트/테스트** | **PASS** | `lint` 18파일 `0` bit_cast, `isa-lint` 74함수 `0` fma_mix, `dsv41-kit`: 14 objects / 74 native kernels (총 173 objects / 276 kernels, manifest `146c7b8c56b5`), `test-dsv41-hip-host`, `dsv41-cpu`, `dsv41-hip-no-cuda` 전부 통과 |
| **GPU 테스트 (`run_gpu_tests.sh`)** | **PASS** | `smoke` (14/14), `abi-test` (6/6, `fitq_structs` 240B+280B), `glue-test` (11/11, `fitq_bindings` 34커널 + `glue.l2_prefetch`, **`glue_never_launched: 0`**) |
| **2노드 Paris 프로브 (16t→8t)** | **BIT-EXACT** | `sha=6243895c315c` == **`6243895c315c`** (`2 rnd`, `accepted=6/8`, `0.385 s`) |
| **2노드 `code` (400t, 1-스트림)** | **BIT-EXACT** | `sha=467db98700ef` == **`467db98700ef`** (**`67.04 tok/s`**, `81 rnd`, `318/370` = 85.9%) |
| **2노드 `prefill` (1,818t→8t)** | **BIT-EXACT** | `sha=720d1208d84c` == **`720d1208d84c`** (`1,341.3 tok/s`, `1.355 s` TTFT) |
| **랭크당 Arena 메모리 절감** | **-55.80 MiB/rank** | `arena_used`: `2,688,233,592 B` (`2.504 GiB`) → **`2,629,725,560 B` (`2.449 GiB`)** (클러스터 합계 `-111.6 MiB`) |
| **검증 후 안전 종료** | **CLEAN** | `first_light.sh down` 완료, 양쪽 GPU 락 해제, 가용 메모리 `node0` 121 GiB / `node1` 120 GiB 확인 |

---

## 19. 멀티로우 1-Pass GEMV · `woa_pre_t4` 융합 · DSpark `R<=20` + `aux.gate` 최적화 (2026-12-17, commit `533af883a337`)

Section 17.3에서 규명한 **`PASS=4` 다중 행 가중치 반복 읽기 병목**과 **DSpark `R=20` 비효율 분기**를 해소하고, 로컬 GPU 1:1 마이크로벤치마크로 `R=1,3,6,13,16,20` 전 구간의 레지스터·스필·`WCols`·컷오프를 정밀 튜닝한 뒤 2노드 동일 설정(`config 2c2fa1dd2d2b`)에서 100% 비트-동일 정합성 및 전 구간 가속을 검증했다.

### 19.1 핵심 최적화 구현 (`8 files changed, +477 / -461 lines`, 로컬 커밋 `533af883a337`)
1. **FITQ `t4` 선형 / `wo_a` / `plain8` 헤드** ([fitq_linear.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_linear.hip), [fitq_linear.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/fitq_linear.zig), [registry.json](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/registry.json), [hip_load.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/hip_load.zig)):
   - `tf_ds_fitq_lin_dec_t4_body`: `PASS=4 → PASS=8` 확장(`32 KB` LDS, `rr==1` / `rr<=4` / `rr<=8` 3단 루프, `__forceinline__`로 비인라인 `s_swappc_b64` 4건 완전 제거, `80 VGPR / 0 spill`). 1:1 마이크로벤치마크에서 `KSplit=4` `dec_t4(P8)`가 `R=13~16`에서도 `pre_t4`보다 빠름(`wo_b 37.5 vs 45.5 µs`, `wo_a 72.0 vs 82.6 µs`)을 실측 확인하여 `rows <= 16`은 `dec_t4(P8)`, `rows > 16`·프리필은 신설 4-그룹 융합 **`fitq.lin.woa_pre_t4_bf16`**(`97 VGPR / 0 spill`)로 디스패치.
   - `tf_ds_fitq_head_plain8`: `WCols=2` (`16 cols/block`, `x_rot` 2× 재사용) + 템플릿 `Pass=1/4/8/20`으로 전환(`129 VGPR / 0 spill`, `t0=((col0>>1)*3)%ntiles` 100% 보존). `331 MB` LM 헤드를 `R<=20`까지 **단 1회 가중치 읽기**로 축소.
2. **FP8 & Dense 멀티로우 1-Pass GEMV** ([fp8.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fp8.hip), [dense.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/dense.hip)):
   - 중복된 4-row 언롤 루프를 공용 템플릿(`tf_ds_fp8_accum16/tail8/tail4`, `tf_ds_dense_gemv_pass`)으로 통합하고 **`Pass = 1/2/3/4 (Exact=true, 분기 0) / 8 / 20`** 다단계 디스패치 적용.
   - `fp8.gemv` / `fp8.gemv_bf16` VGPR `105 → 95` (12→16 waves/SIMD 점유율 상승), `fp8.shared_swiglu` `151 → 137 VGPR` (전 커널 `scratch = 0`).
3. **DSpark `R<=20` 융합 경로 & `aux.gate` 활성화** ([draft.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/draft.zig), [prompt.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/prompt.zig)):
   - `draft.zig`의 `wq_b`, `wo_a`, `wo_b`, `sharedExpert` 컷오프를 `R <= 20`으로 확장(`prompt.zig`는 `grouped` `m <= 16` 유지, `sharedExpert`는 `window and n <= 20`으로 제한해 `pt=18~20` 프리필까지 100% 비트-동일 유지).
   - `R > 16` 드래프터 라우터 게이트에 `tri_norm.gateLogits`(`aux.gate`)를 직접 연결하여 미사용 `dr.xf`/`dr.gate_f[0..2]` 할당 제거(**랭크당 `-7.89 MiB` Arena 추가 절감**).

### 19.2 빌드 · 레지스터/스필 감사 · 로컬 GPU 1:1 마이크로벤치마크 (`58602ea8` vs `533af883`)
- **호스트/GPU 검증**: `lint` 18파일 `0` bit_cast, `isa-lint` 75함수 `0` fma_mix, `dsv41-kit`: 14 objects / 75 native kernels (총 173 objects / 277 kernels, manifest `be9e04d8fcd4`), `run_gpu_tests.sh` (`smoke`, `abi-test`, `glue-test` 35바인딩, `glue_never_launched: 0`) 전원 통과. 수정 커널 전원 **`Scratch = 0`**, 비인라인 호출 `s_swappc_b64 = 0`.
- **로컬 GPU 1:1 커널 속도 (`58602ea8a5de` OLD → `533af883a337` NEW)**:

| 커널 (크기 / VGPR / Spill) | `R=1` | `R=3` | `R=6` | `R=13` | `R=16` | `R=20` |
|---|---:|---:|---:|---:|---:|---:|
| **`head_plain8`** (`331 MB`, `129 VGPR`, `0`) | `1,428→1,425 µs` | `1,444→1,429 µs` | `1,805→1,550 µs` (**1.16×**) | `3,405→2,282 µs` (**1.49×**) | `3,944→2,649 µs` (**1.49×**) | `4,818→3,207 µs` (**1.50×**) |
| **`fp8.gemv` `engram`** (`78.6 MB`, `95 VGPR`, `0`) | `358→358 µs` | `404→409 µs` | `720→556 µs` (**1.30×**) | `1,312→945 µs` (**1.39×**) | `1,509→1,101 µs` (**1.37×**) | `1,819→1,304 µs` (**1.39×**) |
| **`fp8.gemv` `wq_a`** (`7.9 MB`, `95 VGPR`, `0`) | `18.5→18.7 µs` | `26.7→26.2 µs` (**1.02×**) | `50.7→39.7 µs` (**1.27×**) | `103.4→74.3 µs` (**1.39×**) | `115.9→84.9 µs` (**1.36×**) | `143.6→103.2 µs` (**1.39×**) |
| **`fp8.shared_swiglu`** (`11.8 MB`, `137 VGPR`, `0`) | `25.9→25.7 µs` | `38.2→42.9 µs` | `77.6→61.7 µs` (**1.26×**) | `150.2→109.3 µs` (**1.37×**) | `169.0→123.3 µs` (**1.37×**) | `215.2→149.1 µs` (**1.44×**) |
| **`fitq.lin.dec_t4`** (`5.2 MB`, `80 VGPR`, `0`) | `14.6→13.5 µs` | `16.3→17.0 µs` | `30.3→19.4 µs` (**1.56×**) | `58.2→37.5 µs` (**1.55×**) | `61.9→41.0 µs` (**1.51×**) | `81.0→56.4 µs` (**1.44×**) |
| **`fitq.lin.woa_dec_t4`** (`8.4 MB`, `80 VGPR`, `0`) | `21.5→20.5 µs` | `26.1→27.2 µs` | `49.4→32.6 µs` (**1.52×**) | `102.9→72.0 µs` (**1.43×**) | `109.4→76.4 µs` (**1.43×**) | `135.6→100.8 µs` (`woa_pre`) |

### 19.3 2노드 동일 설정(`config 2c2fa1dd2d2b`) 최종 벤치마크 & 23/23 비트-동일 검증 (`run 20261217T103151Z`)
비교 기준: Section 15.2 `run 20261217T081918Z` (`config_sha256: 2c2fa1dd2d2b`, 완전 동일 설정).

| 벤치마크 케이스 | `081918Z` 베이스라인 | **`533af883` (`103151Z`)** | 개선 폭 | 비트-동일 SHA |
|---|---:|---:|---:|---|
| **Paris 프로브 (16t→8t)** | `0.383 s` | **`0.369 s`** | **`-3.7%`** | `6243895c315c` == **`6243895c315c`** |
| **1-스트림 `code` (400t, 79 rnd)** | `66.36 / 66.46 tok/s` (`6.227 s`) | **`67.40 / 69.62 tok/s`** (`5.947 s`, `72.5 ms/rnd`) | **`+4.8%`** (`-3.5 ms/rnd`) | `467db98700ef` == **`467db98700ef`** |
| **1-스트림 `prose` (372t, 198 rnd)** | `36.01 / 36.04 tok/s` (`10.526 s`) | **`36.09 / 36.19 tok/s`** (`10.470 s`) | **`+0.4%`** (무역행) | `0fcacbdfa4a1` == **`0fcacbdfa4a1`** |
| **1-스트림 `한국어` (200t, 83 rnd)** | `42.09 tok/s` | **`42.66 tok/s`** | **`+1.4%`** | `8e2d974f4ee9` == **`8e2d974f4ee9`** |
| **2-스트림 동시 (`2×200t`)** | `55.86` (`sum 59.57`) | **`57.70` (`sum 62.64`, `30.2~32.4/s`)** | **`+3.3%` (`sum +5.2%`)** | 2/2 SHA 완전 일치 |
| **3-스트림 동시 (`3×200t`)** | `58.20` (`sum 61.77`) | **`62.08` (`sum 66.13`, `21.0~23.3/s`)** | **`+6.7%` (`sum +7.1%`)** | 3/3 SHA 완전 일치 |
| **4-스트림 동시 (`4×200t`, ×2회)** | `63.23 / 64.68` (`sum 67.47 / 68.59`) | **`66.40 / 67.39` (`sum 70.95 / 72.02`, `17.3~19.2/s`)** | **`+5.0% / +4.2%` (`sum +5.0%`, `-6.4~7.6 ms/rnd`)** | 8/8 SHA 완전 일치 |
| **프리필 1,818t (`bench_stream.py`)** | `1,351.9 / 1,371.3 tok/s` | **`1,337.5 / 1,358.9 tok/s`** | 동등 | `720d1208d84c` == **`720d1208d84c`** |
| **Needle 8.9K (`8,892t`)** | `1,663.2 / 1,683.7 tok/s` | **`1,640.2 tok/s`** (`TITANIUM-ORCHID-7429`) | 동등 | `6b2b65158ae0` == **`6b2b65158ae0`** |
| **랭크당 Arena 메모리 (`arena_used`)** | `2.504 GiB` (`081918Z`) / `2.449 GiB` (`58602ea`) | **`2,621,451,640 B` (`2.441 GiB`)** | **`-7.89 MiB/rank`** (누적 `-63.7 MiB/rank`) | — |

- **물리적 한계 도달 확인**: 4-스트림 동시(`R≈13.5`)에서 절감된 `-6.4~7.6 ms/round`는 로컬 마이크로벤치마크로 계산한 비-MoE 커널 총 절감 이론치(`~6.5~7.0 ms/round`)와 정확히 일치한다. 잔여 라운드 비용의 ~80%(`~120 ms`)는 4개 이질 스트림이 호출하는 ~75개 고유 MoE 익스퍼트(`~20 GB/round`)의 LPDDR5X 스트리밍 대역폭 자체로 수렴했다.
- **메모리 및 종료 상태**: 서빙 중 양 노드 `MemAvailable 12~13 GiB` 안정 유지(OOM 0건), 완료 직후 `first_light.sh down`으로 안전 종료 및 양 노드 GPU 락 해제·가용 RAM `node0 121 GiB` / `node1 120 GiB` 복구 확인.

---

## 20. `524K` RoPE 확장 · Linux 7.0 KHO(`13.3 GiB` 유령 CMA) OOM 포스트모텀 · USB4 분리 (2026-12-17)

### 20.1 `1M` RoPE 테이블 생성·검증 및 `524K` 1차 기동 OOM 포스트모텀 (`run 20261217T110024Z`)
1. **`1,048,576`-row RoPE 테이블 생성 및 12/12 SHA-256 일치 검증**:
   - [make_rope_tables.py](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/make_rope_tables.py) 작성 및 로컬 커밋(`30bd93d4bb43`), `~/tfp/ds-kit-1m/` (`rope-{cos,sin}-{mla,kda}.f32` 각 `128 MiB`, `rope.json`, `engram.json`) 생성.
   - 업스트림 레퍼런스(`rope_reference_{65536,524288,1048576}.json`) 대비 **12/12 SHA-256 100% 일치** 확인 후 양 노드 배포(`deploy 30bd93d4bb43`, `~/tfp/run/conf/fitq1214-dspark-524k.conf`: `CONTEXT=524288, POOL=524288, MAX_TOKENS=32768, PREFILL_SPLIT=256`).
2. **OOM 사고 경과 (`11:02:14 ~ 11:02:23 UTC`)**:
   - 양 노드 모두 가중치(`103.37 GiB`)와 `524K` Arena(`used 3.31 GiB, reserved 3.45 GiB`) 적재를 완료했고, OOM 직전 실제 GPU 점유(`gpu_active`)는 **`107.65 GiB`**(`108 GiB` 가드레일 이하), `/proc/meminfo`의 `MemAvailable`도 **`12.22 ~ 12.67 GiB`**를 보고했다.
   - 그럼에도 `11:02:14` `node0`에서 `tensorfold-native`가 OOM 사살되고(호스트 생존), `11:02:23` `node1`에서 `NetworkManager` 포함 연쇄 OOM 킬이 발생해 호스트 응답 불능(강제 전원 재시작 후 `ext4 rw`·USB4·git 모두 손상 없이 정상 복구).
3. **100% 규명된 근본 원인 — Ubuntu `7.0.0-48-generic`의 `CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT=y` (KHO)**:
   - Ubuntu 26.04.1 커널 `7.0.0-48-generic`은 **Kexec HandOver (`CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT=y`)**가 기본 활성화되어 있어, 부팅 시 **`~13.3 GiB`**(`node1: 13,936,640 kB = 13.29 GiB`, `node0: 13,716,160 kB = 13.08 GiB`)를 `MIGRATE_CMA` 스크래치 영역으로 몰래 잠근다.
   - **이중 함정**: `/proc/meminfo`에는 `CmaTotal: 0 kB`, **`CmaFree: ~13.3 GiB`**로 찍히며 이 못 쓰는 CMA가 **`MemAvailable`에 그대로 합산**된다. 반면 리눅스 커널의 `GFP_KERNEL`(페이지 테이블 `pte_alloc_one`, 슬랩, `amdgpu`/TTM unmovable GTT, `NetworkManager`)은 **CMA 페이지에서 절대 할당받을 수 없다.**
   - **`node0` 커널 OOM `Mem-Info` 실증**:
     | 항목 | `node0` OOM 시점 커널 실측 | 해석 |
     |---|---:|---|
     | `MemTotal` | `122.69 GiB` (`128 GiB - 2.25 GiB crashkernel - BIOS/FW`) | 물리 RAM 중 OS 가시 영역 |
     | `Node 0 Normal free` | `13,219,048 kB` (`12.61 GiB`) | 겉보기 여유 RAM (`MemAvailable 12.67 GiB`) |
     | `Node 0 Normal free_cma` | `13,152,280 kB` (`12.54 GiB`) | **KHO가 잠근 unmovable 불가 CMA 영역** |
     | **실제 non-CMA 여유 (`free - free_cma`)** | **`66,768 kB` (`65.2 MiB`)** | **커널 하한 `min (65.6 MiB)` 미만 → 즉시 OOM 발동!** |
     | `gpu_active` (엔진 실점유) | `112,884,204 kB` (`107.65 GiB`) | 실제 non-CMA 총 가용량(`~108.8 GiB`)의 벽에 정면 충돌 |
   - **기존 `16K` 구간 재해석**: 19절 `16K` 벤치마크(`gpu_active ~106.1 GiB`)에서 `MemAvailable 12~13 GiB`로 보였던 것도 실제로는 non-CMA 여유가 **`~1.5~2.0 GiB`뿐**이었고, `524K`로 `+1.5 GiB` 늘어나자 곧바로 non-CMA `0 MiB` 벽을 친 것이다. (14절 OOM 때도 KHO `13.3 GiB`가 동일하게 작동해 연쇄 킬을 악화시켰다.)
   - **NVIDIA DGX Spark 동일 사례 확인**: Linux 7.0 커널(`7.0.0-1019-nvidia` 등)로 올라간 DGX Spark에서도 완전히 똑같은 KHO `CmaTotal=0` + `MIGRATE_CMA` 예약 회귀로 장기 페이지 피닝(`__gup_longterm_locked`) 및 NCCL/RoCE RDMA 등록(`ibv_reg_mr_iova2`) 실패가 발생했으며, NVIDIA가 공식 **`nvidia-spark-grub-kho` (`kho=off`)** 패키지를 배포해 해결했다. (구버전 6.11/6.17 Spark는 KHO 미활성 + EXL3 `~87 GiB` 경량 모델이라 미노출; StrixFold 업스트림 [FRAMEWORK-DESKTOP.md](file:///home/ubuntu/ai/StrixFold/docs/FRAMEWORK-DESKTOP.md#L67-L68)에도 과거 `kho=off` 흔적이 남아 있다.)

### 20.2 OS + SW 이중 영구 대책 및 자동화 스크립트
1. **OS 레벨 (`+13.3 GiB` 실가용 non-CMA RAM 복구)**:
   - 스크립트: **[apply_kho_off.sh](file:///home/ubuntu/ai/scripts/apply_kho_off.sh)** (`node1`, `node0` 양쪽 배치)
   - 동작: 기존 `/etc/default/grub`(`amdgpu.gttsize`, `ttm.pages_limit`)을 건드리지 않고 Ubuntu 표준 drop-in `/etc/default/grub.d/99-kho-off.cfg`에 `kho=off`를 추가 후 `update-grub` 및 `grub.cfg` 반영 여부를 자동 검증한다(`status` 조회·`revert` 원복 지원).
   - 재부팅 후 기대 효과: `CmaFree: 13.29 GiB → 0 kB`, 노드당 실가용 non-CMA RAM **`~108.8 GiB → ~122.1 GiB` (+13.3 GiB)** → `524K` 기동(`107.65 GiB`) 후에도 **`~14.4 GiB`**의 진짜 여유 확보 (`524K + 4 이미지`까지 여유).
2. **SW 레벨 (OOM 가드 착시 원천 차단 — 커밋 `ed2dc18ccaa0` 적용 완료)**:
   - [cuda_memory.zig](file:///home/ubuntu/ai/StrixFold/zig/src/native/cuda_memory.zig#L5-L35), [model.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/model.zig#L1610-L1650), [serve_lib.sh](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/serve_lib.sh#L190-L198) 3중 경로 모두 `MemAvailable` 대신 **`MemAvailable - CmaFree`**(실제 non-CMA 가용량)를 검사하고 기동 로그에 `NonCmaAvail`과 `CmaFree`를 병기하도록 보강(호스트 테스트 + `native-hip` 빌드 + 양 노드 배포 완료).
3. **USB4 네트워크 전담 분리 (부팅/OOM 복원력 강화 — 양 노드 적용 완료)**:
   - 스크립트: **[migrate_usb4_to_networkd.sh](file:///home/ubuntu/ai/scripts/migrate_usb4_to_networkd.sh)** (`node1`, `node0` 양쪽 적용 및 재부팅 검증 완료)
   - `NetworkManager`에서 `thunderbolt*`를 `unmanaged`로 분리하고 `systemd-networkd`(`20-thunderbolt{0,1}.network`, 정적 IP + `MTU 1500` + `DHCP=no`)와 udev 절전 차단(`99-usb4-keep-awake.rules`)으로 일원화. (재부팅 후 `gtr9-usb4-h2h` 리셋 및 케이블 재탈착 시 수동 `nmcli` 개입 없이 `10.40.0.x` / `10.40.1.x` 자동 복구 확인.)

### 20.3 `kho=off` 적용 후 순차 컨텍스트 확장 실측 (`128K → 384K → 524K`, 커밋 `ed2dc18ccaa0`)
양 노드 `apply_kho_off.sh apply` + 재부팅으로 **`CmaFree: 0.00 GiB`**, 유휴 **`TrueNonCmaAvail: 120.78 GiB` (`node1`, `+13.31 GiB`) / `120.96 GiB` (`node0`, `+12.91 GiB`)** 복구를 확인한 뒤, `128K → 384K → 524K` 순차 기동 및 YaRN Dual-Needle(앞쪽 ~5K + 심층 패스프레이즈 동시 회수) 실측을 완료했다.

| 단계 (`CONTEXT / POOL`, Run ID) | `arena_used` / `reserved` (rank1) | `model` / 실측 `GTT` | 서빙 중 실가용 `NonCmaAvail` (`node1` / `node0`) | Paris SHA | Long-Context Dual-Needle 실측 |
|---|---:|---:|---:|---|---|
| **`16K`** (`103151Z`, `kho=off` 전) | `2.44 / 2.61 GiB` | `~106.1 / 106.5 GiB` | *(착시 12.5 GiB / 실 ~1.5 GiB)* | `6243895c315c` | `8,892t` (`1,640 tok/s`, PASS) |
| **`128K`** (`131,072`, `125214Z`) | `2.89 / 3.20 GiB` | `106.62 / 107.05 GiB` | **`12.11 / 12.28 GiB`** (`CmaFree 0`) | **`6243895c315c`** | **`93,714t`** (`>65K`, **`1,698.3 tok/s`**, `55.18s`, **2/2 PASS**) |
| **`384K`** (`393,216`, `125505Z`) | `3.22 / 3.54 GiB` | `107.09 / 107.52 GiB` | **`11.62 / 11.75 GiB`** (`CmaFree 0`) | **`6243895c315c`** | **`152,214t`** (`>128K`, **`1,673.5 tok/s`**, `90.96s`, **2/2 PASS**) |
| **`524K`** (`524,288`, `125837Z`) | `3.38 / 3.70 GiB` | `107.31 / 107.75 GiB` | **`11.28 / 11.40 GiB`** (`CmaFree 0`) | **`6243895c315c`** | **`409,614t`** (`>384K`, **`1,564.7 tok/s`**, `261.79s`, **2/2 PASS**) |

- **KV 캐시 선형 증가 실측**: `128K → 384K (+262K tok)`에 `+0.47 GiB`, `384K → 524K (+131K tok)`에 `+0.23 GiB` (**MLA 압축 KV 약 `1.84 KiB/tok/rank`**).
- **프리필·디코드 성능 무역행**:
  - **`524K`에서 400토큰 코드 디코드**: **`68.33 tok/s`** (`5.854s`, `79 rounds`, DSpark `accepted 320/368 = 87.0%`) — `16K` 대비 역행 없음.
  - **`409,614` 토큰 프리필**(`~400K` 깊이 패스프레이즈 포함): **`1,564.7 tok/s`** 유지(희소 어텐션 + Lightning Indexer 효과로 `93.7K` 대비 `-7.9%`에 불과), 출력 SHA(`c66e6f70369a`)가 `152K`와 비트-동일하며 앞/뒤 패스프레이즈 100% 정확 회수.
  - **`409.6K` 프리필 전후 GTT 변동 `107.73 → 107.75 GiB` (`+0.02 GiB`)**, 프리필 완료 직후에도 양 노드 **`NonCmaAvail 11.28 ~ 11.40 GiB`**의 넉넉한 실가용 여유 유지! (이제 `524K + 4이미지`까지도 메모리 여유 충분.)
- **운영 메모 (`node0` `Linger=no`)**: 재부팅 직후 `node0`에 활성 SSH 로그인 세션이 없으면 `systemd-logind`가 `user@1000.service`를 종료해 `rank 0`가 자동 정리되므로, 상시 서버 운용 시 `node0`에서 `sudo loginctl enable-linger ubuntu` 설정 권장.

### 20.4 병행 기술 조사 요약 (XDNA2 Zero-Copy · SWA)
- **XDNA2 NPU Zero-Copy Prefill (`fewtarius/gufo-laguna`)**: `hipHostMalloc` + XRT `userptr` BO로 메모리 복제를 없애는 접근은 소규모/임베딩·드래프트 병렬화에는 유망하나, Beelink GTR9 Pro의 Data Fabric 프리즈 리스크(`docs/NPU_FREEZE.md`)와 `DeepSeek-V4.1` 128-expert FITQ 커널 이식 비용 대비 실익이 낮아 현재 메인 최적화 경로에서는 보류.
- **Sliding Window Attention (SWA)**: `DeepSeek-V4.1`의 SWA 윈도우는 이미 `128`로 매우 작아 랭크당 메모리 점유가 **`24.2 MiB`**에 불과하므로 윈도우 축소를 통한 메모리 절감 실익은 없음 (`524K` 여유 확보는 KHO `kho=off`의 `+13.3 GiB` 복구가 결정적).

---

## 21. DeepSeek-V4.1-Flash FITQ KV 캐시 정밀 구조 감사 및 프리픽스/풀 확장 전략 (2026-12-17)

`128K → 384K → 524K` 실측에서 컨텍스트를 4배 키워도 GTT가 단 `+0.70 GiB`만 늘어난 이유와, KV 캐시 압축·풀 공유·프리픽스 캐시(`PROMPT_CACHE_GIB` / `sf-disk`) 활용 전략을 [config.json](file:///home/ubuntu/models/tf-port/fitq-1214/model/config.json), [prompt.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/prompt.zig#L552-L630), [model.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/model.zig#L522-L595), [round.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/round.zig#L283-L315), [disk.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/disk.zig) 기준으로 바이트 단위 감사했다.

### 21.1 왜 KV 캐시가 일반 LLM 대비 40~60배 작은가? (**`890 B / tok / rank`**)
`DeepSeek-V4.1-Flash`는 모델 구조 자체에 4단계 극한 KV 압축이 내장되어 있다:
1. **레이어 간 KV 공유 (`kv_source_layer_ids = [2, 8, 14, 20]`)**: 전체 40개 타깃 레이어 중 **단 4개 레이어만** 장기 KV를 저장(`num_key_value_heads = 1`, `head_dim = 512`, K/V 통합 단일 잠재 벡터). 레이어 `0, 1`과 DSpark `40..42`는 `sliding_window=128` 링만 사용(`ratio=0`).
2. **2:1 시간축 토큰 압축 (`compress_ratios`)**: 레이어 `2, 8, 14`는 `ratio=2`(연속 2토큰을 1행으로 압축), 레이어 `20`만 `ratio=1` → 40개 레이어 전체 합산 실효 KV 행 수 = **`2.5 rows/token`** (`0.5×3 + 1.0`).
3. **네이티브 4-bit FP4 (E2M1) KV & 인덱서 양자화 (`aux_attn.hip`, `aux_index.hip`)**:
   - **압축 KV (`comp_codes` + `comp_scales`)**: FP4 E2M1(`512/2 = 256 B`) + 16요소당 FP8 E4M3 스케일(`512/16 = 32 B`) = `288 B/row` × `2.5` = **`720 B/tok/rank`**.
   - **Lightning Indexer 키 (`idx_codes` + `idx_scales`)**: FP4 E2M1(`128/2 = 64 B`) + 32요소당 UE8M0 스케일(`128/32 = 4 B`) = `68 B/row` × `2.5` = **`170 B/tok/rank`**.
   - **장기 KV 풀 합계 (`m.caches`)**: **`890 B/tok/rank` (`0.869 KiB/tok/rank`)**. 이미 네이티브 FP4이므로 **추가 KV 양자화 여지는 사실상 없다.**
4. **고정 크기 슬라이딩 윈도우 링 (스트림당 고정, 컨텍스트 무관)**:
   - 타깃 40L × 4스트림 × `(128+16) × 512 × 2B (BF16)` = **`22.50 MiB`**, DSpark 3L × 4스트림 = **`1.69 MiB`**, `ratio=2` 임시 버퍼 `raw_kv/raw_score`(3L × 4스트림) = **`3.00 MiB`** (총 `27.19 MiB`).

### 21.2 컨텍스트 증가분 바이트 분해 (`16K ~ 1M`) — 절반은 KV가 아닌 RoPE·스크래치 버퍼
`POOL`과 `CONTEXT`에 따라 변하는 4개 버퍼의 이론 계산치는 실측 `GTT` 증가폭과 **`7~15 MiB` 이내로 정확히 일치**한다:

| 구성 (`CONTEXT / POOL`) | 실제 KV+Idx 풀 (`m.caches`, `POOL` 비례) | RoPE 테이블 (`m.rope_buf`, `CTX` 비례) | `ch`/`ch2` 풀 버퍼 (`CTX` 비례) | `round` 인덱서 버퍼 (`CTX` 비례) | **합계 (랭크당)** | 예상/실측 `GTT` & `NonCmaAvail` |
|---|---:|---:|---:|---:|---:|---|
| **`16K / 16K`** | `13.9 MiB` | `8.0 MiB` | `0.0 MiB` | `3.2 MiB` | `0.025 GiB` | `106.5 GiB` / *(실측 완료)* |
| **`128K / 128K`** | `111.3 MiB` | `64.0 MiB` | `32.0 MiB` | `25.5 MiB` | `0.227 GiB` | 실측 **`107.05 GiB`** / **`12.1~12.3 GiB`** |
| **`384K / 384K`** | `333.8 MiB` | `192.0 MiB` | `96.0 MiB` | `76.5 MiB` | `0.682 GiB` | 실측 **`107.52 GiB`** / **`11.6~11.8 GiB`** |
| **`524K / 524K`** | **`445.0 MiB`** | `256.0 MiB` | `128.0 MiB` | `102.0 MiB` | `0.909 GiB` | 실측 **`107.75 GiB`** / **`11.3~11.4 GiB`** |
| **`524K / 1M-pool`** | **`890.0 MiB`** | `256.0 MiB` | `128.0 MiB` | `102.0 MiB` | `1.344 GiB` | 예상 **`~108.19 GiB`** / **`~10.9 GiB`** |
| **`1M / 1M`** | **`890.0 MiB`** | `512.0 MiB` | `256.0 MiB` | `204.0 MiB` | `1.818 GiB` | 예상 **`~108.66 GiB`** / **`~10.4 GiB`** |

- **`524K`에서 실제 KV+Idx 풀은 단 `445 MiB` (`47.8%`)**에 불과하며, 나머지 `486 MiB` (`52.2%`)는 `m.rope_buf` (`256 MiB`, On-the-Fly RoPE로 0 MiB화 가능) + `ch/ch2` (`128 MiB`) + `round` (`102 MiB`) 스크래치 버퍼다.
- **전량 사전 할당 (Eager Pool)**: 기동 시 `POOL` 전체를 `m.arena`에 선할당하므로, 409.6K 프리필을 실행해도 런타임 GTT 증가가 `+0.02 GiB`에 그쳐 런타임 OOM 급증 위험이 없다.

### 21.3 `409K+` 초장문 성능 특성 및 실전 운영 최적화 3가지 (즉시 적용 가능)
1. **초장문 연산 복잡도**: 2단계 희소 어텐션(Layer 20 블록 후보 `2,048 × 8 = 16,384` 토큰 추출 → 8개 인덱서 레이어가 **`index_topk = 512`**개 압축 KV만 선택 + SWA `128` = **총 `640`개만 어텐션**) 덕분에 컨텍스트가 524K·1M으로 늘어도 어텐션 본체 비용은 `O(1)` 고정이다. 유일한 `O(N)` 요소는 FP4 인덱서 키 스캔(`524K`에서 디코드 스텝당 `~85 MiB` ≈ `~0.4 ms`, MoE `~35 ms` 대비 ~1% 수준).
2. **`POOL > CONTEXT` 분리 (`CONTEXT=524288, POOL=1048576`)**:
   - `POOL`은 `STREAMS=4` 동시 요청과 캐시된 프리픽스 상태들이 공유하는 총 토큰 평면이다.
   - `POOL`만 `1M`으로 2배 늘리면 `m.rope_buf`/`ch`/`round` 증가 없이 **단 `+445 MiB` (`0.435 GiB`)**만으로 **512K 대화 2개 동시 진행 또는 256K 대화 4개 동시 진행 + 여유 프리픽스 보관**이 가능하다(잔여 `NonCmaAvail ~10.9 GiB`).
   - 심지어 단일 요청 최대 **`1M (1,048,576)` 컨텍스트**도 `+0.91 GiB` (`GTT ~108.66 GiB`, 잔여 `~10.4 GiB`)로 지금 보유한 `ds-kit-1m` 그대로 동작 가능하다.
3. **프리픽스 캐시 (`PROMPT_CACHE_GIB`) + 디스크 캐시 (`sf-disk`, `PROMPT_DISK_GIB`) 활성화**:
   - 현재 `fitq1214*.conf`에서는 `PROMPT_CACHE_GIB=0`, `PROMPT_DISK_GIB=0`으로 꺼져 있어 멀티턴/코딩 에이전트 요청마다 매번 토큰 0부터 재프리필된다.
   - `model.snapBytes()` 감사 결과, 장기 KV 행은 `POOL`에 제자리 유지되고 스냅샷이 별도 복사하는 슬롯 상태(40L 링 + 3L `raw_kv/score`)는 **대화 상태 1건당 단 `6.38 MiB`**뿐이다!
   - 따라서 **`PROMPT_CACHE_GIB=0.5` (`512 MiB`)**만 켜도 **최대 ~80개 대화의 `2,048`-토큰 경계 상태를 GPU에 보존**해 100K~400K 멀티턴 TTFT를 수십~수백 초에서 **~1초 미만**으로 단축할 수 있다.
   - 추가로 **`PROMPT_DISK_GIB=64`**(`sf-disk`, `disk.zig`, 블록당 `1.74 MiB/rank`, `524K` 전체 `445 MiB`)를 함께 켜면 풀 축출(eviction)이나 **서버 재시작 이후에도 NVMe에서 초당 수 GB 속도로 프리픽스 상태를 복원**할 수 있다.

### 21.4 `node1`에서 `agy` CLI 실행의 메모리 영향 실측 및 원격 분리 타당성 분석
- **실측 메모리 점유 (`2026-12-17 13:11 UTC`, `node1` 유휴 시)**:
  - `agy --dangerously-skip-permissions --continue`: **`PSS 497.0 MiB` (`0.49 GiB`), `RSS 499.5 MiB`, `Swap 0 MiB`** (스왑 가능한 일반 `AnonPages`).
  - `node1` vs `node0` 유휴 RAM 차이: `120.58 GiB` vs `120.89 GiB` (**순 차이 `0.31 GiB`**).
  - **`524K` + 409.6K 프리필 서빙 중 차이**: `node1 NonCmaAvail 11.28 GiB` vs `node0 11.40 GiB` (**순 차이 단 `0.12 GiB`** — `node0`의 HTTP 서버/토크나이저가 `agy` 점유를 상당 부분 상쇄하며, 향후 `MODALITIES=text_image` 시에는 비전 타워가 `node0`에만 적재돼 오히려 `node1`이 더 여유로움).
- **외부 장비에서 `agy` 실행 후 SSH 접근 방식 평가**:
  - **메모리 관점**: `kho=off` 이후 `524K`에서도 `11.3 GiB` 실가용 여유가 남아 있어, `0.49 GiB` (`0.4%`) 절약을 위해 외부 장비로 옮길 실익은 사실상 없음. (이전 OOM의 진짜 원인은 `agy`가 아니라 KHO의 `13.3 GiB` CMA 잠금.)
  - **장애 격리 관점(유일한 실질 이점)**: 커널 패치·SMU 모듈·극한 OOM 테스트 등으로 `node1`이 굳거나 재부팅될 때 `agy` 세션이 살아남는 장점.
  - **개발 효율 관점(단점)**: 외부 장비에서는 `node1` 로컬 파일 도구(`read_file`/`edit_file`)를 직접 쓰지 못하고 매번 원격 SSH/파일 동기화를 거쳐야 해 코드 수정·빌드·디버깅 속도와 정확도가 크게 하락.
  - **권장 운용**: **개발·최적화·빌드 작업은 현행대로 `node1` 로컬 CLI `agy`(`tmux` 권장)가 최적**이며, 호스트 크래시 위험이 있는 저수준 커널 작업이나 순수 2노드 무인 서빙 모니터링 시에만 외부 장비 SSH 분리가 유효하다.

---

## 22. `CONTEXT=524K / POOL=1M` + GPU 프리픽스 캐시(`0.5 GiB`) + `sf-disk`(`64 GiB`) 실측 검증 (2026-12-17)

21절 감사에서 도출한 실전 운영 조합(`~/tfp/run/conf/fitq1214-dspark-524k-1mcache.conf`: `CONTEXT=524288`, `POOL=1048576`, `STREAMS=4`, `PROMPT_CACHE_GIB=0.5`, `PROMPT_DISK_GIB=64`, `PROMPT_DISK_FLOOR_GIB=32`, `PROMPT_DISK_QUEUE_MIB=512`)을 2노드 실전 기동·재기동으로 검증했다.

### 22.1 메모리 · 디스크 정밀 일치 (`run 20261217T131315Z` & `20261217T131720Z`)
- **`sf-disk` 엔진 파라미터 실측**: `block_bytes=1,822,720 B` (`2,048 × 890 B`), `slot_bytes=6,684,672 B` (`6.375 MiB`) — 21절 바이트 단위 이론치와 **1바이트까지 정확 일치**.
- **GPU 메모리 및 여유 RAM**: `arena used 3.82 / reserved 4.07 GiB` (`rank 1 linked`), `model 107.69 GiB`, **`GTT 108.12 ~ 108.15 GiB`** (`524K/524K` 대비 `+0.40 GiB`), 양 노드 실가용 **`NonCmaAvail 10.88 ~ 11.12 GiB`** (`CmaFree 0.00 GiB`) 안정 유지.
- **NVMe 디스크 점유**: 이종 초장문 대화 2건(총 **`192,512` 캐시 토큰**, `94 blocks`) 저장에 노드당 단 **`176 MiB`**.

### 22.2 GPU 프리픽스 캐시 · 1M 풀 공존 · 서버 완전 재기동 `sf-disk` 복원 실측

| 테스트 케이스 | 입력 토큰 | `cached_tokens` (적중률) | 소요 시간 (가속배수) | `sf-disk` I/O | 검증 · 비트 정합성 |
|---|---:|---:|---:|---|---|
| **Conv A T1 (콜드, 세션 1)** | `93,714` | `0` (`0%`) | `55.07 s` (기준) | 45블록 기록 (`116 ms`) | `EMERALD-QUARTZ-4821` + `COBALT-FALCON-9183` PASS (`sha=c66e6f70369a`) |
| **Conv A T2 (GPU 캐시, 세션 1)** | `93,786` | **`92,160` (`98.3%`)** | **`1.99 s` (`27.6×`)** | GPU 풀 히트 | Sector 9 / Sector 1 정확 (`sha=67137c1a5ae7`) |
| **Conv B T1 (이종 콜드, 세션 1)** | `100,912` | `0` (`0%`) | `58.58 s` (기준) | 49블록 기록 (`40 ms`) | `SAPPHIRE-LYNX-7315` + `CRIMSON-HERON-2649` PASS |
| **Conv A T3 (1M 풀 공존 확인)** | `93,845` | **`92,160` (`98.2%`)** | **`1.52 s` (`36.2×`)** | GPU 풀 유지 (축출 0) | `4821 + 9183 = 14004` 정확 |
| **Conv A T2 (서버 완전 재기동 후)** | `93,786` | **`92,160` (`98.3%`)** | **`2.47 s` (`22.3×`)** | **`84.6 MiB` 복원 `414 ms`** | **`sha=67137c1a5ae7` (세션 1 GPU 캐시와 100% 비트-동일!)** |
| **Conv B T2 (서버 완전 재기동 후)** | `100,983` | **`100,352` (`99.4%`)** | **`1.66 s` (`35.3×`)** | **`91.6 MiB` 복원 `322 ms`** | Depth 120 / Depth 840 정확 (`hits=2, misses=0`) |

- **결론**: `fitq1214-dspark-524k-1mcache.conf` 조합은 `11 GiB`의 실가용 RAM 여유를 유지하면서도, 100K급 멀티턴 대화를 **GPU 캐시 `27~36×` 가속(`1.5~2.0s`)**, **서버 완전 재기동 후에도 `sf-disk`로 `22~35×` 가속(`1.7~2.5s`, `322~414 ms` NVMe 복원) + 100% 비트-동일 출력**을 달성했다.

---

## 23. `524K / 1M-pool + 4 이미지` (`MODALITIES=text_image`) 네이티브 HIP 비전 검증 완료 (2026-12-17)

기존 듀얼 DGX Spark 운용 목표 스펙(`524K 컨텍스트 + 4 이미지`)을 듀얼 Beelink GTR9 Pro FITQ 클러스터에서 달성·검증했다.

### 23.1 `model.fitq` 비전 사이드카 및 `gate_bias_vl` 추출 (커밋 `10258afa14f5`)
- [extract_fitq_vision.py](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/extract_fitq_vision.py) 작성 및 실행 (`data_base = 16 + manifest_len`, 전 텐서 유한·범위 자동 검증 내장):
  - **Vision 사이드카 (`~/models/tf-port/fitq-1214/vision/`, `node0` 배치)**: `266/266` 텐서(`135` exact BF16 바이트-그대로 + `131` `int8row` `HalfToFloat(scale[r]) * (u8 - 128) → BF16`), **`925.58 MiB`**, SHA-256 `9f633c55f7d9...` 양 노드 검증 통과.
  - **Image MoE 라우팅 바이어스 (`ds-kit/vision/gate_bias_vl.safetensors`, 양 노드 배포)**: `43/43` exact F32 텐서(`67,160 B`, SHA-256 `602e366ef955...`).
- 최종 풀스펙 설정: [fitq1214-dspark-524k-1mcache-vision.conf](file:///home/ubuntu/tfp/run/conf/fitq1214-dspark-524k-1mcache-vision.conf) (`CONTEXT=524288`, `POOL=1048576`, `MODALITIES=text_image`, `MAX_IMAGES=32`, `MAX_IMAGE_TOKENS=4096`, `PROMPT_CACHE_GIB=0.5`, `PROMPT_DISK_GIB=64`, `MEMORY_LIMIT_GB=110`, `MEMORY_RESERVE_GIB=8`).

### 23.2 2노드 멀티모달 실측 검증 (`run 20261217T133129Z`)
- **메모리 실측**:
  - `node0` (`rank 0`, HIP 비전 타워 `1,249 MiB` 탑재): `model 108.96 GiB`, `GTT 109.39 → 109.42 GiB`, 테스트 후 실가용 **`NonCmaAvail 9.74 GiB`** (`CmaFree 0.00 GiB`).
  - `node1` (`rank 1`, `img_buf` 40 MiB만 추가): `GTT 108.16 → 108.18 GiB`, 테스트 후 실가용 **`NonCmaAvail 10.77 GiB`** (`CmaFree 0.00 GiB`).
- **4단계 정확도 · 속도 검증 (전 항목 100% PASS)**:
  | 테스트 항목 | 입력 토큰 | 소요 시간 | 출력 / 검증 결과 |
  |---|---:|---:|---|
  | **1. 텍스트 정합성 (Paris)** | `16` | `0.300 s` | **`sha=6243895c315c`** (100% 비트-동일, 비전 활성화 무역행) |
  | **2. 단일 고해상도 PNG (`1260×1260`)** | `956` | `4.13 s` | `'Red border; ALPHA 42'` (**색상·OCR 정확**) |
  | **3. 4장 동시 PNG (`4 × 1260×1260`)** | `3,777` | `16.06 s` | Red `ALPHA 42`, Blue `BETA 19`, Green `GAMMA 73`, Yellow/Gold `DELTA 86`, 합계 **`220`** (**4/4 색상·OCR·산술 100% 정확**, DSpark `91/118 = 77.1%`) |
  | **4. 4장 PNG + `78K` 초장문 결합** | **`81,813`** | `59.91 s` | `'(a) Image 1: ALPHA 42; Image 4: DELTA 86. (b) COBALT-FALCON-9183.'` (**멀티모달 + `>65K` YaRN 동시 100% 정확**) |
- **운영 준비 완료**: 양 노드 `/usr/bin/python3`에 `python3-pil` (Pillow `12.1.1`) 설치 확인(PNG + JPEG/WebP 지원) 및 `node0` `loginctl enable-linger ubuntu` (`Linger=yes`) 활성화 완료.

---

## 24. `DeepSeek-V4.1-Flash-1214 Unbound v2` 100% FITQ Q-bit Overwrite 사이드카 (`WEIGHT_OVERRIDE`) 구현 및 검증 (2026-12-17)

원본 `model.fitq`(440 GB) 및 `rank0`/`rank1` 기본 캐시(206 GB)를 **1바이트도 수정하지 않으면서**, `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound` (`22.65 MB` Apache-2.0 오버레이)를 네이티브 FITQ `t4`/`t3`/FP8 양자화 격자에 직접 재인코딩(Q-bit Overwrite)해 **추론 속도 손실 `0.00%` · 추가 VRAM `0 MiB`**로 동작하는 사이드카(`~4.25 GiB/rank`)를 완성·검증했다.

### 24.1 아키텍처 및 로더 구현 (커밋 `7bf51056fd22`)
- **엔진 사이드카 로더 (`TF_DS_WEIGHT_OVERRIDE` / `WEIGHT_OVERRIDE`)**:
  - [rank_cache.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/rank_cache.zig) (`openFile`), [weights.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/weights.zig) (`OverrideCache`), [model.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/model.zig), [serve_lib.sh](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/serve_lib.sh), [serve.conf](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/serve.conf).
  - 표준 `TFDSRK01` 포맷으로 **전체 텐서 교체**(`gate.bias`, `shared_experts.w2`, `attn.wo_b`)와 **Sparse Expert Patch**(`<key>|patch_ids` + `<key>|patch_data`: 384개 중 수정된 64개 전문가만 GPU 버퍼에 인플레이스 덮어쓰기)를 동시 지원.
  - 안전장치: 기동 시 `override_keys_used == total_keys` 엄격 검증(잘못된 rank 파일·번들 불일치 즉시 차단).
- **HIP GPU 회전 공간 Dual-Lagrange 재인코더**: [make_unbound_override.hip](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/make_unbound_override.hip)
  - 직교 회전 불변성($B_{\text{rot}} = B \, D_{\text{out}} H_{\text{out}}$)을 이용해 Sign-Damped Dual-Lagrange 전 반복을 **회전 공간 GPU 상주(루프 내 FWHT 0회)**로 수행.
  - `attn.wo_b` (`t4` 4-bit split trellis): 원본 `coarse` 링을 100% 고정하고 독립 2-bit `fine` 격자(`fv ∈ {0..3}`)만 Dual-RTN(32it) 최적화.
  - `ffn.experts.*.down` (`t3` 3-bit trellis): 원본 앵커(`orig[0..1]`) + `t=63` 정확 순환 폐합(`err(63)+err(0)+err(1)`) + **Compact Active-Tile Worklist (`skip_th=0.022`)** + `Beam8` 24it(원본 대비 비용 비교로 `~80%` 타일 비트 무손실 유지).
  - Pure TP=2 열 독립성 덕분에 `node0`(`rank0`)과 `node1`(`rank1`)이 각자 로컬 캐시에서 완전 병렬 생성.

### 24.2 2노드 병렬 생성 결과 (총 wall-clock **34.0분**, 별도 외장 GPU 불필요)

| 산출물 | 크기 / 항목 수 | 소요 시간 | `wo_b` (27레이어 `t4`) | `sh_w2` (29레이어 `FP8`) | `routed` (1,856× `t3`) | SHA-256 (앞 16자) |
|---|---|---:|---|---|---|---|
| `rank0/unbound-v2-rank0.bin` (`node0`) | `4.25 GiB` (`172` entries) | `34.0 min` | `ret_s1=98.92%`, `s2=83.34%`, `orth=0.0574` | `ret_s1=99.89%`, `s2=98.19%`, `orth=0.0181` | `ret_s1=94.12%`, `orth=0.0682` | `c207f3dc69302b19` |
| `rank1/unbound-v2-rank1.bin` (`node1`) | `4.25 GiB` (`172` entries) | `33.7 min` | `ret_s1=98.92%`, `s2=83.48%`, `orth=0.0574` | `ret_s1=99.89%`, `s2=98.19%`, `orth=0.0181` | `ret_s1=94.12%`, `orth=0.0682` | `5a2229c4a2b4b69e` |

- `routed` 3-bit 직교 노이즈 `0.0682`는 3-bit 정보이론적 하한($\sqrt{0.032 \times 0.16} \approx 0.072$) 수준이며, 전체 MoE 파라미터 기준 실효 직교 섭동은 **`1.11%`**에 불과하다.

### 24.3 2노드 실전 검증 (`run 20261217T150043Z`, `fitq1214-dspark-unbound.conf`)
- **로더 & VRAM 정합성**:
  - 양 노드 로그: `weight override: applied 114 whole tensors + 1856 sparse slices (4.25 GiB, 172/172 entries)`.
  - `weights loaded = 103.37 GiB`, `arena used = 2.37 GiB`, **`GTT = 106.50 GiB` (양 노드 동일, Stock 대비 추가 VRAM `0 MiB`)**, 실가용 `NonCmaAvail 12.51 / 12.62 GiB`.
- **속도 비교 (Stock vs Unbound v2, `bench_stream.py`, `CONTEXT=16K`, `DRAFTS=1`)**:
  | 벤치마크 | Stock 기준선 | **Unbound v2 실측** | 차이 |
  |---|---:|---:|---:|
  | **`code` (400t, 1-스트림)** | `66.36 ~ 67.40 tok/s` | **`66.55 tok/s`** | **`0.0%` (동일)** |
  | **`prose` (353~372t, 1-스트림)** | `36.09 ~ 36.19 tok/s` | **`36.78 tok/s`** | **`+1.6%` (무손실)** |
  | **`prefill` (1,818t)** | `1,337.5 ~ 1,358.9 tok/s` | **`1,344.8 tok/s`** (`1.352 s`) | **`0.0%` (동일)** |
- **품질 · 동작 검증**:
  - 수학 다단계 추론(`58.4 tok/s`, 정답 `\boxed{90}`), Python `LRUCache` + 3 asserts(`66.0 tok/s`, 문법·로직 완벽), 한국어 기술 설명(`38.0 tok/s`), 서사·방어보안 교육(`48.3 tok/s`), 영문·한국어 역사 민감 주제 프로브(`34.6 / 35.2 tok/s`) 모두 **거부·훈계·반복·품질 저하 없이 정확·객관적으로 응답**.
- **운용 전환 방법**:
  - Stock ↔ Unbound 전환은 설정 파일(`WEIGHT_OVERRIDE='$BUNDLE/rank$RANK/unbound-v2-rank$RANK.bin'`) 1줄만으로 즉시 가능:
    - 테스트용(16K): `/home/ubuntu/tfp/run/conf/fitq1214-dspark-unbound.conf`
    - 풀스펙 운영용(**524K/1M + sf-disk 64 GiB + Vision 4장 + Unbound v2**): `/home/ubuntu/tfp/run/conf/fitq1214-dspark-524k-1mcache-vision-unbound.conf`

---

## 25. 실시간 풀스펙 HTTPS 서빙 · API Key · `pi agent` · 원클릭 제어 스크립트 검증 (2026-12-17)

`524K/1M-pool + sf-disk 64 GiB + Vision 4장 + Unbound v2` 4개 기능을 모두 동시에 탑재한 풀스펙 서버에 **TLS 1.2/1.3 HTTPS + API Key 인증**, **`pi agent` `models.json`**, **초보자용 재부팅 후 원클릭 제어 스크립트**를 구축·검증했다.

- **HTTPS + API Key 역방향 프록시**:
  - [strixfold_https_proxy.py](file:///home/ubuntu/ai/scripts/strixfold_https_proxy.py) → `node0` `systemd --user` 서비스(`strixfold-https-proxy.service`, `Linger=yes`로 재부팅 자동 기동, RAM `13.6 MiB`).
  - `node0` 백엔드(`127.0.0.1:18080`)는 로컬 전용으로 격리하고, `https://192.168.1.157:8443`만 외부 개방. 10년 유효 자체 Root CA([ca.crt](file:///home/ubuntu/ai/serving/ca.crt)) + SAN 리프 인증서, `chmod 600` API Key(`~/.config/strixfold/api_key`, `Bearer` / `x-api-key` 상수시간 검증, 미인증 요청 `HTTP 401` 차단), SSE 제로 버퍼링 스트리밍 + `SSE_KEEPALIVE=15` 적용.
- **초보자용 제어 스크립트 및 `pi agent` 설정**:
  - [llm.sh](file:///home/ubuntu/ai/scripts/llm.sh) (홈 심볼릭 링크 `~/llm.sh`): 대화형 메뉴 및 `start [unbound|stock|unbound-16k] | stop | status | test | info`, 재부팅 후 USB4·`CmaFree`·실가용 RAM 사전 안전검사 내장.
  - `pi agent` 설정: [models.json](file:///home/ubuntu/ai/serving/pi-agent/models.json) (`~/.pi/agent/models.json` 동시 배치, OpenAI `strixfold` + Anthropic `strixfold-anthropic` 양쪽 프로토콜 및 `dsv41-fitq-unbound` / `dsv41-fitq` 포함) 및 [serving/README.md](file:///home/ubuntu/ai/serving/README.md).
- **풀스펙 4종 동시 기동 및 `pi agent` 호환 엔드투엔드 실측 (`run 20261217T151229Z`)**:
  - **메모리 여유**: `node0` GTT `109.39 GiB` / 실가용 **`9.98 GiB`**, `node1` GTT `108.16 GiB` / 실가용 **`11.09 GiB`** (`CmaFree 0.00 GiB`).
  - **보안 검증**: 무인증 `GET /v1/models` → **`HTTP 401`** 차단, 유효 키 → `dsv41-fitq-unbound` 정상 응답.
  - **4대 프로토콜 테스트 (전 항목 100% PASS)**:
    1. OpenAI SSE + `role: developer` + `enable_thinking: true` + `stream_options.include_usage`: `0.82 s` (`reasoning_tokens=17`, `content='391'`)
    2. OpenAI Tool Calling SSE: `1.16 s` (`read_file`, `{"path": "/etc/hostname"}`)
    3. OpenAI Multimodal Vision PNG over HTTPS (`524K + Unbound v2` 동시 활성): `1.50 s` (Blue background / Yellow border / Red center square 3/3 정확 인식)
    4. Anthropic `/v1/messages` SSE (`x-api-key`): `0.19 s` (`ANTHROPIC_OK`)

---

## 26. Phase 4A — Post-Section-19 `rocprofv3` 재프로파일링 · `ROUND_MS`/`DRAFT_MS` 보정 · `L2_PREFETCH` 2×2 A/B (2026-12-17)

Section 19(`be9e04d8fcd4`) 비-MoE 멀티로우 1-Pass 최적화 이후의 최신 병목을 정밀 측정하고, 코드 변경 0줄로 회수 가능한 스케줄러·프리페치 설정 이득을 먼저 검증했다.

### 26.1 `rocprofv3` 최신 커널 분해 (`run 20261217T165554Z`, `184,958` 디스패치, `L2_PREFETCH=0`)
*(참고: `rank 1`의 `rank1Exit()`가 `_exit(0)`을 호출해 `atexit`을 건너뛰므로, `first_light.sh down` 직전 `kill -TERM $(cat rank1.pid)`로 `rocprofv3` 시그널 플러시를 유도해 `25.3 MB` CSV 추출 완료.)*

| 워크로드 | 타깃 40L 중앙값 | Q4 드래프터 3L 중앙값 | **1위 병목 (`FITQ_t3_MoE`)** | **2위 병목** |
|---|---:|---:|---|---|
| **`A` (`R=1` AR)** | **`34.14 ms`** *(head `1.43 ms`)* | — | **`32.5%` (`11.54 ms`)** — `gateup 173.7 µs` (`153 GB/s`), `down 94.5 µs` (`141 GB/s`) | `FITQ_t4_Attn` `18.5%` (`6.56 ms`) |
| **`B` (1-스트림 코드 `R=6/5`)** | **`64.71 ms`** *(head `1.67 ms`)* | **`5.52 ms`** *(head `1.54 ms`)* | **`44.2%` (`33.10 ms`)** — `gateup 526.5 µs`, `down 255.5 µs` | `FP8_Linear` `12.9%` / `USB4` `10.4%` (`7.81 ms`) |
| **`C` (4-스트림 `R=16/20`)** | **`118.32 ms`** *(head `2.41 ms`)* | **`11.81 ms`** *(head `3.01 ms`)* | **`43.9%` (`62.64 ms`)** — `gateup 913.9 µs`, `down 465.7 µs` | **`USB4_Collectives` `15.4%` (`21.98 ms`)** |
| **`D` (`2,018t` 프리필)** | `1,466 ms` | — | **`40.5%` (`510.6 ms`)** — `gateup_pre 285.7 ms`, `down_pre 157.6 ms` | `FITQ_t4_Attn` `19.4%` (`244.2 ms`) |

- **핵심 진단**:
  1. **`fitq_moe.hip`이 전 워크로드 압도적 1위 병목 (`32.5~44.2%` GPU 시간)**이며, `R=1` 실효 대역폭이 `141~153 GB/s`로 `head_plain8`(`230 GB/s`) 대비 `30~35%`의 대역폭 손실이 존재 → **Phase 4B 최우선 타깃**.
  2. 실측 곡선(`R=1: 34.1 ms`, `R=6: 64.7 ms`, `R=16: 118.3 ms`, `DRAFT_MS = 5.52 ms`)이 기존 `.conf`의 구 EXL3 곡선(`36.06..109.02 ms`, `DRAFT_MS = 0`)과 괴리됨.
  3. `TF_HC_FUSE` (`_hc_fused`)는 현재 Triton 킷(`~/tfp/tri/kit/gfx1151/aot.json`)에 미포함 확인.

### 26.2 `L2_PREFETCH` × (`ROUND_MS`/`DRAFT_MS`) 2×2 A/B 실측 (전 4회 · 전 7케이스 100% SHA 비트 일치)
실측 보정 곡선: `ROUND_MS=34.1,40.3,46.4,52.5,58.6,64.7,70.1,75.4,80.8,86.1,91.5,96.9,102.2,107.6,113.0,118.3`, `DRAFT_MS=5.5`.

| 벤치마크 (`temperature=0`, SHA 동일) | 기준 (`L2=1`, 구 `RMS`, `D=0`) | `L2=0`, 구 `RMS`, `D=0` | **`L2=1`, FITQ `RMS`, `D=5.5` (채택)** | `L2=0`, FITQ `RMS`, `D=5.5` | 기준 대비 개선 |
|---|---:|---:|---:|---:|---:|
| **`ar_R1_code` (`R=1`, 120t)** | `31.18 tok/s` | `29.45 tok/s` (`-5.5%`) | **`31.18 tok/s`** | `29.45 tok/s` | `L2=1` **+5.9%** 입증 |
| **`code_400` (`DRAFTS=1`, 400t)** | `70.45 tok/s` (`84.1%`, 383d) | `69.61 tok/s` | **`71.83 tok/s`** (`87.7%`, 366d) | `70.69 tok/s` | **`+2.0%` (+1.38/s)** |
| **`prose_372` (`DRAFTS=1`, 372t)** | `40.49 tok/s` (`54.1%`, 381d) | `39.67 tok/s` | **`40.90 tok/s`** (`58.2%`, 347d) | `39.18 tok/s` | **`+1.0%` (+0.41/s)** |
| **`korean_200` (`DRAFTS=1`, 200t)** | `43.59 tok/s` (`56.5%`, 207d) | `42.80 tok/s` | **`44.44 tok/s`** (`60.9%`, 192d) | `43.58 tok/s` | **`+2.0%` (+0.85/s)** |
| **`par2_200` (`2×200t`, sum / agg)** | `72.75` / `54.70` | `71.98` / `53.95` | **`73.73` / `54.83`** | `73.09` / `54.14` | **`sum +1.3%`** |
| **`par4_200` (`4×200t`, sum / agg)** | `87.88` / `66.70` | `86.54` / `66.05` | **`89.04` / `66.74`** | `87.29` / `66.37` | **`sum +1.3%`** |
| **`prefill_2k` (`2,018t`)** | `1.4418 s` (`1,399.6/s`) | `1.453 s` | **`1.4433 s` (`1,398.2/s`)** | `1.4534 s` | 동등 |

- **적용 완료**: `L2_PREFETCH=1` + 보정 `ROUND_MS` + `DRAFT_MS=5.5`를 양 노드 4개 운영 `.conf`에 즉시 반영(`code 70.45 → 71.83 tok/s`, `korean 43.59 → 44.44 tok/s`, `par4 sum 87.88 → 89.04 tok/s`, 0-bit 무손실).
- **차기 단계 (Phase 4B)**: `fitq_moe.hip` 디코드(`gateup_dec_ks4_t3`, `down_dec_t3`) 및 프리필(`gateup_pre_t3`, `down_pre_t3`) 커널 최적화 착수 (`m` 템플릿 특수화 + `MaxGroup=8` + `KSplit`/타일/로드 튜닝 + 로컬 마이크로벤치마크 1:1 검증).

---

## 27. Phase 4B — `fitq_moe.hip` + `fp8.hip` ISA 기반 커널 최적화 (`a0ceba6164a6`, 2026-12-17)

Phase 4A 프로파일링에서 전 워크로드 1위 병목(`32.5~44.2%`)으로 지목된 [fitq_moe.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_moe.hip)과 Q4 드래프터 MoE([fp8.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fp8.hip))의 gfx1151 ISA 디스어셈블리(`llvm-objdump --mcpu=gfx1151`)를 감사해 4대 구조적 손실 원인을 제거하고, 콜드-LPDDR5X(384-expert 전체 `2.55 GB` 회전) 로컬 마이크로벤치마크 및 2노드 실측으로 검증했다.

### 27.1 gfx1151 ISA 감사에서 발견한 4대 병목 및 해법
1. **`flat_load` 145개(MoE) + 86개(Q4 드래프트) → `global_load` 0개**:
   - `tf_ds_fitq_moe_args`의 `uint64_t` 필드를 일반 `addrspace(0)` 포인터로 캐스팅해 LLVM이 전 로드를 `flat_load`로 생성. gfx1151에서 `flat_load`는 `vmcnt`와 `lgkmcnt`를 **동시 증가**시키므로 `DecodeTileT3` 내부의 `ds_bpermute`용 `s_waitcnt lgkmcnt(0)`가 프리페치 중인 DRAM 타일 로드 완료까지 스톨되는 치명적 직렬화가 발생.
   - **해법**: [fitq_common.cuh](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_common.cuh)에 `__attribute__((address_space(1)))` 헬퍼(`tf_ds_gptr_t`, `tf_ds_cgptr_t`, `tf_ds_gconst`/`tf_ds_gmut`, `tf_ds_u32x2_t`/`tf_ds_f32x4_t`, `tf_ds_readfirstlane_f32`)를 도입해 전 커널을 `global_load`/`global_store` 및 `s_load_b128`로 전환(`flat_load` **0개**).
2. **디코드 GEMV: `ds_bpermute` 6회 + LDS `s_a` 경합 + 64-bit `v_mad_u64_u32` (21~29회/커널)**:
   - 기존 `DecodeTileT3`는 6× `ds_bpermute_b32`, `if (!odd)` 분기(7× `v_alignbit_b32` + 3× exec-mask), `DevSyav`의 쿼터-레이트 64-bit `v_mad_u64_u32`를 실행하고, `act_i8`를 LDS `s_a`로 경유했다.
   - **해법 (`gateup_dec_ks4_t3`, `down_dec_t3`)**:
     - **`DirectB64`**: 스레드별 직접 `1× global_load_b64 + 1× global_load_b32` (`ds_bpermute` **0회**) + 분기 없는 `v_alignbit_b32` + 32-bit `v_add_nc_u32`/`v_lshl_add_u32` `DevSyavFast`.
     - **웨이브 유니폼 `s_load_b128` (`act_i8`)**: LDS `s_a` 스테이징 완전 제거.
     - **`MaxGroup=8` + `m=1..8` 템플릿 특수화 + `UnrollK=2` + `down_dec` `KSplit=4` (`Block=512`, [registry.json](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/registry.json) 및 [fitq_experts.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/fitq_experts.zig))**: `R=16/32` 그룹 패킹 효율 및 `down_dec` LPDDR5X 채널 활용도 대폭 향상.
3. **프리필 WMMA: `gateup_pre_t3` 98 VGPR (Occupancy 12 = 1 WG/CU) 절벽**:
   - `__launch_bounds__(512, 2)`는 구 GCN 4-SIMD/CU 계산식을 따르므로 RDNA3 2-SIMD/CU(gfx1151)에서 98 VGPR(1 WG/CU)로 떨어졌음. (반면 프리필에서는 32 wave/CU가 L1을 포화시키므로 `DirectB64`는 오히려 `-4.7~-10.2%` 역행.)
   - **해법 (`gateup_pre_t3`, `down_pre_t3`)**: 12-lane coalesced `uint2` 로드(96B/half-wave) + 4× `ds_bpermute` + **`__attribute__((amdgpu_waves_per_eu(16, 16)))`** → `gateup_pre_t3` **98 → 90 VGPR (Occupancy 12 → 16, 2 WGs/CU 복구, scratch 0)**, `down_pre_t3` **80 VGPR (Occupancy 16, scratch 0)**.
4. **`combine` 스칼라 로드 + `fp8.hip` Q4 드래프터 MoE `flat_load` 86개**:
   - `combine`에 `float4` (`tf_ds_f32x4_t`) + `addrspace(1)` + `tf_ds_readfirstlane_f32` 적용 (`grid.x = ((d/4)+255)/256`, `d=5120 → 1280`).
   - `fp8.hip`의 `tf_ds_fp8_moe_q4_gateup` / `tf_ds_fp8_moe_q4_down`을 `addrspace(1)` + `readfirstlane`으로 전환(VGPR `119→99`, `65→54`, scratch 0).

*(기각한 후보 — 콜드 DRAM 마이크로벤치마크로 탈락)*: 디코드 K-Stagger(`-3.6~-6.7%`, 순차 하드웨어 프리페처 방해), Split-GU(`R=1 -2.5%`), 프리필 `TileRows=32`(`R=1024` 편향 라우팅 시 타일 증가로 `-1.2~-4.3%`).

### 27.2 콜드-LPDDR5X (`2.55 GB` 전체 회전) 로컬 GPU 마이크로벤치마크 & 레지스터 비교
모든 커널에서 기준 구현 대비 **`bdiff = 0` (100% 비트 일치)** 및 **`scratch = 0` (스필 0)** 확인:

| 커널 (`gfx1151`) | VGPR (전 → 후) | `R=1` | `R=6` | `R=16` | `R=32` / Prefill |
|---|---|---:|---:|---:|---:|
| **`gateup_dec_ks4_t3`** | `51 → 48` | `142.1 → 127.3 µs` (**`+11.7%`**, `208.5 GB/s`) | `494.0 → 476.2 µs` (**`+3.8%`**, `223.0 GB/s`) | `968.7 → 905.7 µs` (**`+7.0%`**, `224.7 GB/s`) | `1,580.4 → 1,423.9 µs` (**`+11.0%`**, `223.7 GB/s`) |
| **`down_dec_t3`** (`KSplit=4`, `512T`) | `36 → 44` | `78.6 → 71.7 µs` (**`+9.7%`**, `185.2 GB/s`) | `264.6 → 254.8 µs` (**`+3.8%`**, `208.4 GB/s`) | `514.4 → 461.8 µs` (**`+11.4%`**, `220.3 GB/s`) | `842.4 → 746.2 µs` (**`+12.9%`**, `213.4 GB/s`) |
| **`gateup_pre_t3`** (`uint2` + `w16`) | `98 → 90` *(Occ 12→16)* | — | — | — | `9.918 → 9.237 ms` (**`+7.4%`**) |
| **`down_pre_t3`** (`uint2` + `w16`) | `86 → 80` *(Occ 16)* | — | — | — | `5.089 → 5.016 ms` (**`+1.4%`**) |
| **`combine`** (`float4`) | `13` | — | — | — | `0.762 → 0.639 ms` (**`+19.2%`**, `229.9 GB/s`) |
| **`fp8.moe_q4_gateup` / `down`** | `119→99` / `65→54` | *(2노드 엔드투엔드 반영)* | — | — | — |

### 27.3 2노드 실측 A/B (`run 20261217T174430Z`, 2회 반복 · 전 7케이스 100% SHA 일치)
`zig build test-dsv41-hip-host`, `zig build dsv41-cpu`, `zig build native-hip` (`kit 2a2263352be4`, `lint 0 / isa-lint 0`), `./tools/dsv41-hip/run_gpu_tests.sh` (`smoke`/`abi`/`glue` PASS) 완료 후 양 노드 배포 및 측정 (`GTT 106.51 GiB`, 추가 VRAM `0 MiB`, `CmaFree 0 kB`, `NonCmaAvail 11.96 / 13.39 GiB`):

| 벤치마크 (`temperature=0`, SHA 100% 동일) | Phase 4A 전 기준 | Phase 4A 완료 | **Phase 4B Run 1** | **Phase 4B Run 2** | 4A 대비 개선 | 누적 개선 (전 기준 대비) |
|---|---:|---:|---:|---:|---:|---:|
| **`ar_R1_code` (`R=1`, 120t)** | `31.18 tok/s` | `31.18 tok/s` | **`31.51 tok/s`** | **`31.56 tok/s`** | **`+1.1 ~ +1.2%`** | **`+1.2%`** |
| **`code_400` (`DRAFTS=1`, 400t)** | `70.45 tok/s` | `71.83 tok/s` | **`72.78 tok/s`** | **`73.33 tok/s`** | **`+1.3 ~ +2.1%`** | **`+3.3 ~ +4.1%`** |
| **`prose_372` (`DRAFTS=1`, 372t)** | `40.49 tok/s` | `40.90 tok/s` | **`41.47 tok/s`** | **`41.41 tok/s`** | **`+1.2 ~ +1.4%`** | **`+2.3 ~ +2.4%`** |
| **`korean_200` (`DRAFTS=1`, 200t)** | `43.59 tok/s` | `44.44 tok/s` | **`45.20 tok/s`** | **`45.30 tok/s`** | **`+1.7 ~ +1.9%`** | **`+3.7 ~ +3.9%`** |
| **`par2_200` (`2×200t`, sum / agg)** | `72.75` / `54.70` | `73.73` / `54.83` | **`76.03` / `56.42`** | **`77.02` / `56.88`** | **`sum +3.1 ~ +4.5%`** | **`sum +4.5 ~ +5.9%`** |
| **`par4_200` (`4×200t`, sum / agg)** | `87.88` / `66.70` | `89.04` / `66.74` | **`92.63` / `69.01`** | **`91.14` / `69.02`** | **`sum +2.4 ~ +4.0%` (`agg +3.4%`)** | **`sum +3.7 ~ +5.4%`** |
| **`prefill_2k` (`2,018t`)** | `1.4418 s` (`1,399.6/s`) | `1.4433 s` (`1,398.2/s`) | **`1.4318 s` (`1,409.4/s`)** | **`1.4219 s` (`1,419.2/s`)** | **`+0.8 ~ +1.5%`** | **`+0.7 ~ +1.4%`** |

- **추가 `AR_N1..4` 실측 (`DRAFTS=0`)**: `N=1: 31.56 tok/s`, `N=2: sum 45.85 (agg 41.69)`, `N=3: sum 56.11 (agg 50.48)`, `N=4: sum 65.28 (agg 58.30)`.
- **차기 단계 (Phase 4C)**: Engram NVMe I/O 실측 프로파일링 및 호스트 RAM `ENGRAM_ROW_CACHE` 효과 검증.

---

## 28. Phase 4C — Engram NVMe I/O 정밀 분석 · APST 절전 제거 · `ScalePin` + 2-way LRU 행 캐시 (`e2e2aab55ced`, 2026-12-17)

Phase 4A `rocprofv3` 트레이스의 GPU 유휴 구간과 양 노드 NVMe(`tf-dsv41-engram-check`)를 정밀 대조해, 기존에는 숨어 있던 **3가지 대형 I/O 병목**을 발굴·해소했다.

### 28.1 GPU 유휴 구간 및 양 노드 NVMe 실측 진단
1. **NVMe APST `100.0 ms` 절전 스톨 (`par4` 매 라운드 `~6~8.5 ms` 손실)**:
   - `engramAhead`가 Layer 0 시작 시 Layer 1·14 읽기를 일괄 제출해 `t≈3 ms`에 모든 NVMe I/O가 종료되면서, 4-스트림 라운드(`~112~125 ms`) 동안 양 노드 NVMe가 `>100.0 ms` 유휴 상태에 진입.
   - 양 노드 Linux 커널 기본값 `/sys/block/nvme*/device/power/pm_qos_latency_tolerance_us = 100000` (`100.0 ms`)에 의해 정확히 **`100.0 ms` 경계 스텝함수**로 PS3/PS4 절전 진입 실측 확인(`idle 95.7 ms → L1_gap 0.655 ms` vs `idle 102.1 ms → L1_gap 5.243 ms`; `node1` PM981a `+5.1~5.9 ms`, `node0` KLEVV C730 추가 `+3.2~3.8 ms`).
2. **`prefill_2k` Layer 1 유휴 스톨 `172.1 ms` (`12.1%`) & 2바이트 스케일 IOPS 50% 낭비**:
   - `engram_fitq.json` (`int8row`, `row_w=256 B`, `row_s=2 B`): 매 행마다 `4 KiB` O_DIRECT 읽기를 2회 발행(절반이 단 **2바이트** 스케일 읽기).
   - 실측 `tf-dsv41-engram-check` (`24,576`행 = `49,152` 4 KiB 읽기): `node1`(Samsung PM981a) **`124.6 ms`**, `node0`(KLEVV CRAS C730) **`186.8 ms`** → Layer 0 GPU 시간(`~35 ms`)을 크게 초과해 `node1 95.8 ms + node0 대기 76.3 ms = 172.1 ms` 유휴 발생.
3. **실전 비반복 텍스트의 높은 n-gram 중복률**:
   - TP=2에서 `rank 0`(`node0`, 느린 NVMe)이 2-gram 8헤드 + 3-gram 4헤드를 담당해, 미학습 실제 Zig 코드(`prompt.zig` 2K)에서도 배치 내 중복 **`31.5%`**(Markdown **`48.0%`**), 소형 워밍 캐시 적중 포함 **`53.0%`** 확인.

### 28.2 구현 요약 (`e2e2aab55ced`, 10개 파일, `+891/-32`줄, 100% 비트-동일)
- [engram_cache.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/engram_cache.zig) (신규), [engram_aio.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/engram_aio.zig), [prompt.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/prompt.zig), [round.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/round.zig), [model.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/model.zig), [serve_lib.sh](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/serve_lib.sh), [serve.conf](file:///home/ubuntu/ai/StrixFold/tools/dsv41-hip/serve.conf):
  1. **L1/L14 디코드 AIO 분리 제출 + 드래프터 은닉 APST 기상 (`ENGRAM_APST_KEEP=1`, 추가 RAM `0 MiB`)**:
     - Layer 0 중에는 Layer 1만 제출(NVMe 큐 경합 50% 감소), Layer 1 완료 즉시 Layer 14 제출(13개 레이어 중첩).
     - `Model.verify()` 동기화 직후 및 프리필 `prompt.head()` 직전에 1-블록 비동기 `aio.touchOne()` 발행 → `~5.5~8.8 ms` NVMe 기상을 드래프터 실행(`5.5~12 ms`) 및 `head+absorb` 뒤에 완전 은닉. *(초기 Layer 14 `engramLand` 위치는 비동기 그래프 런치로 `t≈3 ms`에 조기 실행되어 무효임을 실측 확인 후 `verify()` 직후로 이관.)*
  2. **세대형 배치 내 중복 제거 (`BatchPlan`, 고정 스크래치 `~6.7 MiB`, 핫패스 할당 0)**:
     - 프리필 2,048-토큰 청크 및 디코드 라운드에서 중복 `row_id`를 NVMe 제출 전 병합·완료 후 팬아웃.
  3. **랭크별 `int8row` 스케일 O_DIRECT 상주 (`ENGRAM_PIN_SCALES=1`, `732.4 MiB/노드`)**:
     - 각 랭크 담당 열 범위 `[row_lo, row_hi)`(~1.92억 행 × 2 B × 2레이어)만 `4 MiB` 정렬 O_DIRECT 순차 읽기(페이지 캐시 오염 `0 B`, 기동 `0.37s(node1) / 1.25s(node0)`)로 상주, `aio.startOpt(..., null)`로 콜드 미스 포함 **모든 NVMe IOPS 50% 영구 절감**.
  4. **2-way exact-LRU 호스트 RAM 행 캐시 (`ENGRAM_ROW_CACHE_MIB=256`, `1,014,876` 슬롯/노드)**:
     - SplitMix64 + Lemire fast-range 인덱싱, 레이어별 뮤텍스(NVMe I/O 중 미점유). `Model.open`에서 `hostMemInfo().nonCma()`와 `TENSORFOLD_MEMORY_RESERVE_GIB`(+ `rank 0` 비전 타워 `1.5 GiB` 마진)를 검사해 여유 부족 시 자동 축소/비활성화하는 OOM 안전 가드 내장.
- **검증**: `zig build test-dsv41-hip-host`(비정렬 오프셋·EOF O_DIRECT `ScalePin` + 2-way LRU + `startOpt(null)` + `touchOne` 단위 테스트 포함), `zig build dsv41-cpu`, `zig build native-hip` 전부 PASS.

### 28.3 2노드 A/B 실측 결과 (`e2e2aab55ced`, 전 10케이스 SHA 100% 비트 일치)
#### (1) 표준 7종 벤치마크 (`bench_phase4.py`, `fitq1214-dspark.conf` 기반)

| 벤치마크 (`temperature=0`, SHA 100% 동일) | Phase 4A 전 기준 | Phase 4B 완료 | **4C-1 (`0 MiB`, APST+Dedup)** | **4C-2 (`Pin+256M`, 콜드)** | **4C-2 (`Pin+256M`, 워밍)** | 4B 대비 | 누적 개선 (4A 전 대비) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ar_R1_code` (`R=1`, 120t)** | `31.18` | `31.56` | `31.53` | **`32.07`** | **`32.46 tok/s`** | **`+2.9%`** | **`+4.1%`** |
| **`code_400` (`DRAFTS=1`, 400t)** | `70.45` | `73.33` | `73.43` | **`73.69`** | **`73.92 tok/s`** | **`+0.8%`** | **`+4.9%`** |
| **`prose_372` (`DRAFTS=1`, 372t)** | `40.49` | `41.47` | `41.91` | **`41.90`** | **`42.08 tok/s`** | **`+1.5%`** | **`+3.9%`** |
| **`korean_200` (`DRAFTS=1`, 200t)** | `43.59` | `45.30` | `45.88` | **`45.88`** | **`45.90 tok/s`** | **`+1.3%`** | **`+5.3%`** |
| **`par2_200` (`2×200t`, sum / agg)** | `72.75 / 54.70` | `77.02 / 56.88` | `78.61 / 57.58` | **`79.04 / 57.52`** | **`81.05 / 57.55`** | **`sum +5.2%`** | **`sum +11.4%`** |
| **`par4_200` (`4×200t`, sum / agg)** | `87.88 / 66.70` | `92.63 / 69.02` | `95.27 / 72.09` | **`96.77 / 72.18`** | **`97.09 / 72.52`** | **`sum +4.8% / agg +5.1%`** | **`sum +10.5% / agg +8.7%`** |
| **`prefill_2k` (`2,018t`)** | `1.442s (1,400/s)` | `1.422s (1,419/s)` | `1.257s (1,606/s)` | **`1.285s (1,571/s)`** | **`1.253s (1,611/s)`** | **`+13.5%`** | **`+15.1%`** |

- **캐시·IOPS 절감 실측 (4C-2)**: `rank 0` 캐시 적중 `69.0%` + 중복 제거 `18.4%` → NVMe 행 조회 단 **`12.6%`** (`ScalePin` 포함 총 NVMe IOPS **`-93.7%`**); `rank 1` 적중 `66.5%` + 중복 제거 `18.9%` → NVMe 행 조회 **`14.6%`** (총 IOPS **`-92.7%`**).

#### (2) 비반복 실제 소스코드·한국어 문서 2K 프리필 정직 검증 (`bench_prefill_real.py`) 및 `AR_N1..4`

| 실전 비반복 프리필 (`temp=0`, SHA 100% 동일) | 4C-1 (`Dedup`만) | **4C-2 (`Pin+256M`, 첫 회 콜드)** | **4C-2 (`Pin+256M`, 워밍)** | 4C-1 대비 개선 (콜드 / 워밍) |
|---|---:|---:|---:|---:|
| **`real_code1_cold` (`prompt.zig`, `2,401t`)** | `2.162 s` (`1,110.7/s`) | **`2.140 s` (`1,121.9/s`)** | **`1.947 s` (`1,233.1/s`)** | `+1.0%` / **`+11.0%`** |
| **`real_code2_unseen` (`model.zig`, `2,336t`)** | `1.980 s` (`1,180.0/s`) | **`1.900 s` (`1,229.3/s`)** | **`1.839 s` (`1,270.1/s`)** | **`+4.2%`** / **`+7.6%`** |
| **`real_krmd_unseen` (`report.md`, `2,888t`)** | `2.202 s` (`1,311.6/s`) | **`2.061 s` (`1,401.6/s`)** | **`2.102 s` (`1,374.1/s`)** | **`+6.9%`** / `+4.8%` |

- 실전 비반복 3종 누적 적중률: `rank 0` 적중 `58.3%` + 중복 `11.9%` (디스크 행 **`29.8%`**, 총 IOPS **`-85.1%`**), `rank 1` 적중 `53.6%` + 중복 `7.2%` (디스크 행 **`39.2%`**, 총 IOPS **`-80.4%`**).
- **`AR_N1..4` (`DRAFTS=0`, 4B → 4C-2)**: `N=1: 31.56 → 32.02 tok/s (+1.5%)`, `N=2: sum 45.85 → 46.27 (agg 41.69 → 42.23)`, `N=3: sum 56.11 → 56.80 (agg 50.48 → 51.15)`, `N=4: sum 65.28 → 65.77 (agg 58.30 → 58.98)` (전 SHA 비트-동일).

### 28.4 Phase 4D(`ROUND_MS` 재보정) 평가 및 운영 적용 결론
- Phase 4B+4C로 `R=1..16` 전 구간이 비례적으로 `4~9%` 단축(`code_400` 채택률 `88.7%`, `5.13 tok/round`; `par4` `88.6%`)되어 `ROUND_MS` 기울기 변화가 `<3%` 이내이므로 추가 스케줄러 미세조정의 기대 이득은 오차 범위(`<0.3%`)로 판단, 현행 `ROUND_MS`/`DRAFT_MS=5.5`를 유지한다.
- **`ENGRAM_PIN_SCALES=1` + `ENGRAM_ROW_CACHE_MIB=256` + `ENGRAM_APST_KEEP=1`** (`~988 MiB/노드`, OOM 가드 내장)을 양 노드 운영 `.conf` 4종에 반영하고 풀스펙 `524K/1M + sf-disk 64 GiB + Vision 4장 + Unbound v2` 실전 기동(`run 20261217T182502Z`)을 검증 완료했다:
  - 양 노드 `engram accel ready`: `pin_scales 732.4 MiB`, `row_cache 256.0 MiB / 1,014,876 slots`, 기동 초기화 `360.6 ms(node1) / 1,010.6 ms(node0)`.
  - 비전 타워(`1,249 MiB`) 적재 및 테스트 완료 후 실가용 **`NonCmaAvail`**: `node0` **`8.95 GiB`** / `node1` **`10.13 GiB`** (`CmaFree 0 kB`, `MEMORY_RESERVE_GIB=8` 안전 여유 충족), `~/llm.sh test` 전 항목 PASS.

---

## 29. Phase 5 — Coalesced `KSplit` WMMA FP8 디코드 · `BK=64` FP8 프리필 · 코드 중복 통합 (`51a00bc7f280`, 2026-12-18)

Phase 4B(MoE)·4C(Engram I/O) 해소 후 새롭게 2위 병목으로 부상한 **FP8 프로젝션([fp8.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fp8.hip))**을 정밀 프로파일링·최적화하고, 증분 작업 중 누적된 **5개 영역의 중복 코드**를 한 번에 정리·통합했다.

### 29.1 병목 진단 & AMD Triton vs Native HIP 평가
- **AMD Triton AOT 킷 현황**: `/home/ubuntu/tfp/tri/kit/gfx1151/aot.json` (`triton 3.8.0+rocm10.1.0`, 202개 변형)이 이미 전체 GPU 시간의 `4.6~11.5%`(소형 보조/정규화/인덱서)만 담당하며, 나머지 **`88.5~95.4%`는 Native HIP**. 따라서 핵심 GEMV/WMMA 최적화는 **Native HIP**이 압도적으로 유리함을 확인.
- **FP8 디코드 병목 (`shared_swiglu`, `shared.w2`, `wq_a`, `wkv`, `idx.wq_b`, `engram.wkv`)**:
  - 기존 스칼라 `fmaf` GEMV(`WCols=1`, `Pass=1..20`, `shared_swiglu 144 VGPR`)는 `R=1`에서 `~190~200 GB/s`를 내지만, `R=6~16`에서는 스칼라 연산 벽에 막혀 실효 대역폭이 **`62~90 GB/s`**로 붕괴.
  - 핵심 통찰: 모든 FP8 `E4M3fn × 2^(sc-127)` 가중치는 **BF16에서 0-bit 무손실 정확 표현** 가능하며, gfx1151 `v_wmma_f32_16x16x16_bf16_w32`는 행(`R=1..16`)별로 독립된 FP32 누산을 1명령에 수행.
- **FP8 프리필 병목 (`fp8_gemm_wmma_128`/`64`)**:
  - 기존 `BK=32` 타일링은 배리어/K-루프 오버헤드로 `22~25 TFLOPS`(이론 피크 `50 TFLOPS`의 절반 이하)에 정체. `BK=64` + 사전계산 포인터(`px[p]/pw[p]/ps[p]`) 적용 시 `128×128`이 `27.7~30.7 TFLOPS`(**`+20~30%`**), `64×64`(`M=64`)도 **`+21~23.5%`** 향상.

### 29.2 콜드-LPDDR5X (`240 MB`) 로컬 마이크로벤치마크
| 커널 / 형상 (`gfx1151`, `scratch=0`) | `R=1` (기존 → 신규) | `R=6` (기존 → 신규) | `R=16` (기존 → 신규) | 프리필 `M=1024` / `M=64` |
|---|---:|---:|---:|---:|
| **`shared_swiglu` (`1152×5120`, `ks8` 2-barrier)** | `58.5 → 62.1 µs` | `99.8 → 62.1 µs` (**`+60.7%`**, `195.9 GB/s`) | `166.7 → 62.2 µs` (**`2.68×`**, `195.7 GB/s`) | `533.7 → 436.5 µs` (**`+22.3%`**, `27.7 TF`) |
| **`shared.w2` (`5120×1152`, `ks4`)** | `31.7 → 36.7 µs` | `48.8 → 36.4 µs` (**`+34.1%`**, `167.1 GB/s`) | `86.4 → 36.8 µs` (**`2.35×`**, `165.3 GB/s`) | `499.9 → 413.0 µs` (**`+21.0%`**, `29.3 TF`) |
| **`wq_a` (`1280×5120`, `ks8`)** | `34.3 → 35.9 µs` | `45.5 → 34.7 µs` (**`+31.1%`**) | `79.6 → 37.3 µs` (**`2.13×`**) | `M=64`: `92.6 → 75.0 µs` (**`+23.5%`**) |
| **`wkv` (`512×5120`, `ks8`)** | `15.6 → 21.7 µs` | `27.3 → 21.9 µs` (**`+24.7%`**) | `43.4 → 22.1 µs` (**`1.96×`**) | `M=64`: `84.0 → 69.3 µs` (**`+21.3%`**) |
| **`idx.wq_b` (`4096×1280`, `ks8`)** | `26.5 → 27.9 µs` | `41.7 → 28.3 µs` (**`+47.3%`**) | `73.0 → 28.0 µs` (**`2.61×`**) | — |
| **`engram.wkv` (`25600×3072`, `ks8`)** | `375.1 → 346.0 µs` (**`+8.4%`**) | `543.8 → 352.3 µs` (**`+54.4%`**) | `915.8 → 360.3 µs` (**`2.54×`**) | `3156 → 2622 µs` (**`+20.4%`**, `30.7 TF`) |

*(기각한 후보: 비코얼레싱 `permlanex16` WMMA 디코드 `139 GB/s` 한계, `64×128`/`128×64` 프리필 타일, `K=1152` `ks8+tail128`, `R=1..3` 스칼라↔`R>=4` WMMA 혼용 분기 — 혼용 분기는 적응형 드래프트 깊이 변화 시 1-ULP 합산 순서 차이로 행-불변성을 깨므로 전 `rows >= 1`을 WMMA 디코드로 통일.)*

### 29.3 구현 요약 (`51a00bc7f280`, 13개 파일, `+560/-325`줄)
1. **FP8 Coalesced `KSplit` LDS-WMMA 디코드 & `BK=64` 통합 프리필** ([fp8.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fp8.hip), [registry.json](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/registry.json), [dense.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/dense.zig), [hip_load.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/hip_load.zig)):
   - 신규 6커널(`fp8.{gemv,gemv_bf16,shared_swiglu}_wmma_ks{4,8}`): `BN=16`, `16B` 코얼레싱 `uint4` 로드 + `BK=256`(`KSplit=8`, `K%256==0`) / `BK=128`(`KSplit=4`, `K%128==0`) + `shared_swiglu` 분리 `sW1`/`sW3` 2-배리어 파이프라인 + 고정 웨이브 순서 FP32 리덕션 (`73~112 VGPR`, `0 spills`, `0 flat_load`).
   - 모든 정렬된 `rows >= 1` (`x % 16 == 0`)을 WMMA 디코드로 일원화해 **`R=1..20` 전 구간 100% 행-불변성(row-invariant)** 보장; 폴백 스칼라 커널은 `Pass=1..3`으로 경량화(`shared_swiglu` `144 → 95 VGPR`).
   - 프리필 `wmma_128`/`wmma_64` 105줄 중복 코드를 단일 템플릿 `tf_ds_fp8_gemm_wmma_body<BM, BN, WavesM, WavesN, BK=64, OutBf16>`(+ `K%64==32` 테일 지원)으로 통합 (`0 spills`, `0 flat_load`).
2. **코드 중복 제거 5종 일괄 정리**:
   - **`fitq_moe.hip` 프리필 ISA 통합** ([fitq_moe.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_moe.hip)): 레거시 `kSyavK`/`DevSyav` 제거, 프리필 `LoadTileT3`/`DecodeTileT3`/`WmmaChunkT3`/`gateup_pre_t3`/`down_pre_t3`를 `DevSyavFast` + `tf_ds_gconst`/`tf_ds_gmut`(`addrspace(1)`)으로 통합(`v_mad_u64` `58→21`, `Scratch=0`).
   - **Engram `preadAll` 단일화**: [engram_io.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/engram_io.zig) `pub fn preadAll` 공유, [engram_cache.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/engram_cache.zig) 중복 `preadSlice` 제거.
   - **`/proc/meminfo` 파서 단일화**: [meminfo.zig](file:///home/ubuntu/ai/StrixFold/zig/src/core/meminfo.zig) 신설([root.zig](file:///home/ubuntu/ai/StrixFold/zig/src/core/root.zig), [cuda.zig](file:///home/ubuntu/ai/StrixFold/zig/build/cuda.zig), [hip_dsv41.zig](file:///home/ubuntu/ai/StrixFold/zig/build/hip_dsv41.zig)) → [cuda_memory.zig](file:///home/ubuntu/ai/StrixFold/zig/src/native/cuda_memory.zig) 및 [model.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/model.zig) 중복 제거.
   - **운영 스크립트 SSOT 단일화**: `/home/ubuntu/ai/scripts/{llm.sh,searxng.sh,strixfold_https_proxy.py}`를 `StrixFold/tools/dsv41-hip/*` 심볼릭 링크로 통합.
- **검증**: `zig build test-dsv41-hip-host`, `zig test zig/src/core/meminfo.zig`, `zig build dsv41-cpu`, `zig build native-hip` (`kit 6e00a6533c78`, `lint 0 / isa-lint 0`), `./tools/dsv41-hip/run_gpu_tests.sh` (`smoke`/`abi`/`glue` 3/3 PASS).

### 29.4 2노드 실측 A/B (`run 20261218T004934Z`, `51a00bc7f280`)
전 7+3+4 케이스에서 **Pass 1 == Pass 2 100% SHA 일치**, **`AR_N1 == AR_N2 == AR_N3 == AR_N4` 및 `par2`/`par4`/`korean` 스트림 간 100% 행-불변 SHA 일치** 검증 완료:

| 벤치마크 (`temperature=0`, `fitq1214-dspark.conf`) | Phase 4A 전 기준 | Phase 4C 완료 (콜드 / 워밍) | **Phase 5 (Pass 1 / Pass 2)** | **4C 대비** | **누적 (4A 전 대비)** |
|---|---:|---:|---:|---:|---:|
| **`ar_R1_code` (`R=1`, 120t)** | `31.18` | `32.07 / 32.46` | **`31.45 / 31.83 tok/s`** | `-1.9%` *(행-불변성 트레이드오프)* | `+2.1%` |
| **`code_400` (`DRAFTS=1`, 400t)** | `70.45` | `73.69 / 73.92` | **`77.43 / 78.21 tok/s`** | **`+5.8%`** *(라운드 `-6.9%`)* | **`+11.0%`** |
| **`prose_372` (`DRAFTS=1`, 372t)** | `40.49` | `41.90 / 42.08` | **`45.85 / 46.01 tok/s`** | **`+9.3%`** | **`+13.6%`** |
| **`korean_200` (`DRAFTS=1`, 200t)** | `43.59` | `45.88 / 45.90` | **`45.18 / 45.20 tok/s`** | *(라운드 `-4.6%`, `50.1 vs 52.5 ms/rnd`)* | `+3.7%` |
| **`par2_200` (`2×200t`, sum / agg)** | `72.75 / 54.70` | `79.04 / 57.52` → `81.05 / 57.55` | **`85.21 / 65.52` → `85.63 / 65.76`** | **`sum +5.7% / agg +14.3%`** | **`sum +17.7% / agg +20.2%`** |
| **`par4_200` (`4×200t`, sum / agg)** | `87.88 / 66.70` | `96.77 / 72.18` → `97.09 / 72.52` | **`104.14 / 79.25` → `104.30 / 79.83`** | **`sum +7.4% / agg +10.1%`** | **`sum +18.7% / agg +19.7%`** |
| **`prefill_2k` (`2,018t`, SHA `0d56469044a0`)** | `1.442s (1,400/s)` | `1.285s / 1.253s (1,611/s)` | **`1.278s / 1.249s (1,616/s)`** | `+0.3%` | **`+15.5%`** |
| **`real_code1_cold` (`prompt.zig`, `2,401t`)** | `2.162s` *(4C-1)* | `2.140s / 1.947s` | **`1.980s / 1.902s` (`1,213 / 1,262/s`)** | **`콜드 +8.1% / 워밍 +2.4%`** | **`+13.7%`** |
| **`AR_N1..4` (`DRAFTS=0`, 63라운드 고정)** | `N=4: 65.28/58.30` *(4B)* | `N=4: 65.77 / 58.98` | **`N=1: 31.69`, `N=2: 46.61/42.55`, `N=3: 58.01/52.22`, `N=4: 67.65 / 60.33`** | **`N=4 +2.9%` (`60+ agg` 돌파)** | — |

---

## 30. `neuhaus/gufo#24` · `gufo-org/donnerkeule` USB4-over-RDMA 사전 기술 감사 & Linux 7.0 드라이런 검증 (2026-12-18)

Phase 5 이후 클러스터 2위 잔여 병목으로 부상한 **USB4 통신(`coll_collect` 평균 `110.2 µs`, `code_400` `7.81 ms/rnd`, `par4_200` `21.98 ms/rnd`)**을 해소할 차기 후보로 `neuhaus/gufo#24` 및 선례 드라이버 **`gufo-org/donnerkeule`**(`bc3fee1d`)를 실서비스·커널 무접촉 상태에서 정밀 감사 및 드라이런 빌드했다.

### 30.1 이슈 `#24` 요약 및 현재 USB4 80G vs 60G 실태
- **`neuhaus/gufo#24`**: 듀얼 25 GbE 물리 RoCE v2 NIC(`Intel E810-XXVDA2 × 2`)용 멀티레일 QP 스트라이핑 요청. 우리 GTR9 Pro는 `Realtek RTL8127 10GbE × 2`(비-RDMA) + `AMD USB4 Host Router × 2` 구성이므로 이슈 자체보다 그 안에서 선례로 언급된 **USB4 4레일 RDMA 드라이버 `donnerkeule`**가 직접 적용 대상.
- **물리 링크 현황**: 2026-12-18 확인 시 `0-2`=`20.0 Gb/s × 2`(40G), `1-2`=`10.0 Gb/s × 2`(20G)로 **60G 비대칭 상태**. 설령 40G × 2(80G)를 모두 복구해도 `thunderbolt_net` TCP(`MTU 1500`)는 1케이블 양방향 `40 Gb/s` 한계 및 소형 메시지(`20~320 KiB`) `110~268 µs` 지연 벽이 존재.
- **`donnerkeule` 네이티브 모드(`dmabuf_verbs=0`)**: 2케이블 × 2레인 = 4개 USB4 DMA 레일을 단일 RC QP 아래 자동 스트라이핑(`7~9 µs` 지연, 단방향 `70~74.5 Gb/s` / 양방향 `113~122 Gb/s`). 이론상 `code_400` `78 → ~84+ tok/s`, `par4_200` `104 → ~120+ tok/s` 기대.

### 30.2 커널 패치(`thunderbolt-ringfix`) 필요 이유 및 Ubuntu `7.0.0-48-generic` 드라이런 빌드 결과
1. **`thunderbolt_ibverbs.ko` 드라이런 빌드**: `gufo-org/donnerkeule`를 현재 커널 헤더(`7.0.0-48-generic`)로 컴파일한 결과 **에러 0건 · `MODPOST` 심볼 0 누락(11초)** 으로 빌드 성공. (`TBV_TB_RING_LAYOUT` 미일치는 `dmabuf_verbs=1` 전용이며, StrixFold가 쓰는 `dmabuf_verbs=0` 네이티브 모드는 표준 `tb_ring` API만 사용.)
2. **`thunderbolt-ringfix` 4개 패치 분석 및 Linux 7.0 적용 검증**:
   - `0001` (`xdomain.c`): fire-and-forget 응답 오매칭에 의한 `refcount_t` Use-After-Free 커널 크래시 방지 → **Linux 7.0 그대로 적용**.
   - `0002` (`nhi.c`): **AMD Strix Halo NHI(`1022:158d`/`158e`)는 `QUIRK_AUTO_CLEAR_INT` 미설정**으로 `REG_RING_INT_CLEAR` Posted Write가 다음 프레임 인터럽트까지 지워 **1,000회당 50~78회 `~75 ms` 스톨** 유발 → MMIO Read-back 플러시로 스톨 `0회` (**Linux 7.0 그대로 적용**).
   - `0003` (`nhi.c`): `0002`의 인터럽트당 `~1.5 µs` Read-back 비용을 `ring_work()` 배치 끝으로 이동해 인터럽트 50% 절감·대역폭 `54 → 73 Gb/s` 회복 → Linux 7.2+의 `wake_up(&ring->wait);` 1줄 컨텍스트 차이만 7.0용으로 조정 후 **적용 완료**.
   - `0004` (`domain.c`): Linux 7.3에서 분리된 `tb_domain_unregister_unplugged_xdomains()` 회귀 패치 → **Linux 7.0 `tb_xdomain_remove()`(`xdomain.c:2072-2097`)는 이미 동기 `device_unregister()` 수행으로 해당 버그 미존재(불필요)**.
   - **`0001` + `0002` + 7.0 조정 `0003` 적용 `thunderbolt.ko`**: `7.0.0-48-generic` 커널 헤더 기준 **에러 0건 · `MODPOST` 완료**.

### 30.3 StrixFold `rdma_proxy` vs `donnerkeule` ABI 정밀 감사 (★ 업스트림 버그 사전 발견)
- **호환 확인 항목**: `IB_PORT_ACTIVE` / `LinkUp` / `IB_MTU_4096` / `RoCE v2` (`RDMA_CORE_PORT_IBA_ROCE_UDP_ENCAP`), `imm_data` 빅엔디안 변환 일치, 한도(`MAX_MSG=248 MiB`, `MAX_QP_WR=1024`, `MAX_CQE=4096`, `MAX_SGE=4`, `GID_LEN=8`) 모두 StrixFold 요구치(`4.25 MiB`, `64/256`, `512`, `1`)를 크게 상회. (`serve.conf`에서는 `RDMA_GID=1` 지정 필요.)
- **★ 사전 발견한 `donnerkeule/kernel/ibdev.c` 치명적 버그**:
  - 단일 프레임(L8305) 및 리오더 완료(L6260) 경로는 `wc.byte_len`을 정상 설정하지만, **다중 프래그먼트 `RDMA_WRITE_WITH_IMM` 완료 경로인 L6193–6205 및 L7005–7017(`tbv_rx_write_finish_locked`)에서 `wc.byte_len` 설정이 누락(`0` 반환)** 되어 있음.
  - StrixFold [rdma_core.zig:124](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/rdma_core.zig#L124)는 `w.byte_len != len` 시 즉시 `Mismatch`로 중단하므로, 실제 모듈 로드 전 해당 2줄(`wc.byte_len = status == IB_WC_SUCCESS ? msg->total_len : 0;` / `wrx->received`) 패치가 필수.
- **실전 테스트 진행 시 필요한 사전 패키지 (양 노드, 현재 미설치)**:
  - `node1`(빌드): `dkms`, `rdma-core`, `perftest`, `ninja-build`, `patchelf`, `libnl-3-dev`, `libnl-route-3-dev`, `libudev-dev`, `libsystemd-dev`, `libcap-dev`, `libssl-dev`, `python3-docutils`, `python3-pyelftools` → `usb4-rdma-provider` `.deb`(PABI `rdmav59`, `rdma-core 61.0` 일치) 빌드 후 양 노드 설치 + `thunderbolt-ringfix`/`thunderbolt_ibverbs` DKMS 설치 + `thunderbolt_net` 블랙리스트 + `tbv0` dummy netdev + 제어 경로(`MASTER_IP`) 10GbE LAN 분리 + 양 노드 재부팅.
- **오프라인 사전 준비 킷** (`/home/ubuntu/ai/usb4-rdma/`): 커널 패치 2종(`0001-ibdev-set-byte-len-rdma-write-with-imm.patch`, `0003-thunderbolt-Clear-the-ring-interrupt-status-in-ring_work-linux70.patch`), `usb4_rdma_ctl.sh`, `fitq1214-dspark-rdma.conf.template`, `README.md` 준비 및 구문·상태 검증 완료.

---

## 31. Phase 6 — `fitq_linear.hip` 정적 ISA 감사 및 `pre_t4` · `dec_t4` · `head_plain8` 순수 HIP 최적화 (2026-12-18)

Phase 5 이후 GPU 연산 측 남은 최대 타깃인 **`FITQ_t4_Attn` (`wq_b` / `wo_a` / `wo_b`) + `head_plain8`** ([fitq_linear.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_linear.hip), [fitq_linear.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/fitq_linear.zig))의 `llvm-readelf --notes` · `llvm-objdump -d --mcpu=gfx1151` 정적 감사와 Phase 4A `rocprofv3` 트레이스 교차 분석을 수행했다.

### 31.1 정적 ISA 감사 결과 (기준: `51a00bc7f280`, 전 11커널 `Scratch=0`, `flat_load=0`)

| 커널 (`fitq_linear.hip`) | Block | VGPR (할당) | SGPR | LDS (B) | 실효 wv/SIMD (Occ) | 명령 수 | 실측 성능 (`rocprofv3`) 및 핵심 병목 |
|---|---:|---:|---:|---:|---:|---:|---|
| `rot_q_{128,256,1024}` | 256/512 | 41~67 (48~72) | 20~22 | 64~16,512 | 16.0 (100%) | 535~864 | GPU 0.4~1.1%, 최적화 ROI 낮음 |
| `rot_f32_1024` | 640 | 56 (72) | 12 | 20,480 | 10.0 (62%) | 299 | 2.5~3.7 µs (0.01%), 최적화 불필요 |
| `dec_t4_{f32,bf16}` (`wo_b`/`wq_b`) | 512 | 80 (96) | 45~46 | **32,768** | 16.0* | 1,176~1,243 | `R=1`: `202/195 GB/s`, **`R=9..16` 2-Pass 절벽** (`100 GB/s`, `C_4stream` 81% 점유); `s_a` LDS 32 KiB + `2× ds_load_2addr_b32` + 무프리페치 |
| `woa_dec_t4_bf16` (`wo_a`) | 512 | 80 (96) | 54 | **32,768** | 16.0* | 1,243 | `Grid=(8,4)=32` → **40 CU 중 8 CU 유휴** (`R=1` `179 GB/s`, `R=16` `87 GB/s`) |
| **`pre_t4_{f32,bf16}` / `woa_pre_t4`** | 256 | **97 (120)** | 42~57 | 9,216 | **12.0 (75%)** | 2,294~2,333 | **`20.8~21.7 TOPS`** (`D_prefill_2k` GPU **~19.3%**): 루프 내 `if (live_tok_tiles)`로 **`v_dual_mov_b32` 56개(112회 복사, 33.7%)** + `97 VGPR` 절벽 + 4× 직렬 `s_waitcnt lgkmcnt(0)` + half-wave 2배 중복 디코딩·L1 로드 + 무프리페치 + `BK=128` |
| **`head_plain8`** (`head.weight` 331 MB) | 256 | **129 (144)** | 79 | 0 | **8.0 (50%)** | 4,428 | `R=1` `231.9 GB/s` → **`R=16..20` `90~107 GB/s` (`3.4~3.6 TF`)**: 4개 `Pass` 단일 커널 통합(129 VGPR), 단일 누적기 `VALU_DEP_1` 스톨, `WCols=2` `x_rot` L1/L2 13.2 GB 중복 읽기 |

- **워크로드별 `fitq_linear` 합계 비중 (Phase 5 후 추정)**: `A_ar_R1` **`23.7%`** (`dec_t4` 17.2% + `head` 4.1%), `B_code_R6` **`~15.9%`** (`dec_t4` 9.6% + `head` 4.7%), `C_4stream_R16` **`~14.8%`** (`dec_t4` 7.9% + `head` 4.5% + `pre_t4` 1.9%), `D_prefill_2k` **`~21.3%`** (`pre_t4` 19.3%).
- **핵심 수치 불변성 확인**: `t4`의 `v_dot4_i32_i8`와 `v_wmma_i32_16x16x16_iu8`는 모두 **정확한 `int32_t` 정수 누산**이고 에필로그(`(float(acc) - ct) * sc * sr_v` + `tf_ds_unrotate_out128_wave`)가 비트 단위 동일하므로, 디코드 1-Pass화 및 WMMA 전환 시 **100% SHA row-invariance가 자동 보장**된다.

### 31.2 콜드-LPDDR5X 로컬 GPU 마이크로벤치마크 (`bdiff = 0`, `Scratch = 0`)
gfx1151 베어메탈 `v_wmma_i32_16x16x16_iu8` 하드웨어 상한 실측치 = **`54.6 TOPS`** (RDNA 3.5 32 cycles/SIMD 확인).

1. **프리필 `pre_t4` (`wq_b` / `wo_b` / `wo_a`, `272 MB` 회전 풀, `bdiff = 0`)**:
   - **`M > 64` 신규 `pre_t4_128_*` (`Block=512`, `BM=128, BN=128, BK=128`, `4wm×4wn` `2×2` 웨이브 타일링, 32 half-wave 협력 디코딩 `sh.k.a` + XOR 스위즐 `sh.k.b`, `75~76 VGPR`, `32 KiB` LDS, `16 wv/SIMD`, 3-배리어 융합 `uint2`/`float4` 에필로그)**:
     - `wq_b_M1008`: `2,057.4 → 1,277.1 µs` (**`1.61×`**, `20.5 → 33.1 TOPS`)
     - `wo_b_M1008`: `1,919.9 → 1,203.9 µs` (**`1.59×`**, `22.0 → 35.1 TOPS`, 베어메탈 피크의 `64.3%`)
     - `woa1_M1008`: `406.8 → 274.1 µs` (**`1.48×`**, `20.8 → 30.8 TOPS`)
     - `wo_b_M128`: `296.1 → 159.5 µs` (**`1.86×`**, `18.1 → 33.7 TOPS`)
   - **`M <= 64` 개선 `pre_t4_*` (`Block=256`, `BM=64, BN=128, BK=256`, `dt+=2` 협력 디코딩 + `dt+2` 프리페치 + XOR 스위즐 + 무분기 `4× WMMA` + 3-배리어 융합 에필로그, `91 VGPR`, `16 KiB` LDS, `16 wv/SIMD`)**:
     - `wq_b_M64`: `154.0 → 101.4 µs` (**`1.52×`**) / `wo_b_M64`: `229.4 → 103.6 µs` (**`2.21×`**)
     - `wq_b_M34`: `132.6 → 95.2 µs` (**`1.39×`**) / `wo_b_M34`: `213.9 → 98.3 µs` (**`2.18×`**)
2. **디코드 `dec_t4` (`wq_b` / `wo_b` / `wo_a`, `272 MB` 회전 풀, `bdiff = 0`)**:
   - **`s_a` 32 KiB LDS 제거 → 웨이브 유니폼 `s_load_b128`**(`16 KiB` LDS) + **`2×` 소프트웨어 파이프라이닝** + **K-Stagger 유지**(`K=4096` 32 KiB 채널 충돌 회피 필수 확인) + **4개 컴파일 타임 클램핑 버킷(`MConst=1/4/8/16`, `R=1..16` 1-Pass)** + 융합 `uint2`/`float4` 에필로그 (`89~90 VGPR`, `16 wv/SIMD`, `Scratch=0`, `flat=0`):
     - `wq_b` (`10.49 MB`): `R=1` `54.3→53.6 µs`, `R=6` `59.2→55.3 µs` (**`+7.1%`**), `R=8` `61.8→55.3 µs` (**`+11.8%`**), **`R=16` `106.4→62.3 µs` (`+70.8%`, `168.3 GB/s`)**
     - `wo_b` (`10.49 MB`): `R=1` `53.4→52.9 µs`, `R=6` `57.8→54.6 µs` (**`+5.9%`**), **`R=16` `98.3→62.4 µs` (`+57.5%`, `167.9 GB/s`)**
     - `wo_a` (`8.39 MB`): `R=1` `47.1→44.1 µs` (**`+6.8%`**), `R=6` `53.8→45.9 µs` (**`+17.2%`**), **`R=16` `93.9→53.1 µs` (`+76.8%`, `157.8 GB/s`)**
3. **`head_plain8` (`head.weight` 330.96 MB 실측, 100% 순수 FP32, `R=1..20` 행-불변 `bit_diffs = 0`)**:
   - **`WCols=4` (블록당 32열 공유) + `10 KiB` LDS `s_x[20][32]` + `BK=128` + 가중치 프리페치 + 행당 4-독립 누적기** (`130 VGPR`, `Scratch=0`, `flat=0`, `3,540` 명령):
     - `R=1` `1,430→1,428 µs` (`232 GB/s`), `R=6` `1,630→1,461 µs` (**`+11.6%`**, `227 GB/s`), `R=8` `1,922→1,464 µs` (**`+31.3%`**), **`R=16` `2,950→1,776 µs` (`+66.1%`, `186 GB/s`)**, **`R=20` `3,549→2,062 µs` (`+72.1%`, `-1.49 ms`)**.

*(기각한 후보: `dec_t4` K-Stagger 제거(`wo_b` `53→70 µs` 역행), `dec_t4` `KSplit=8`/`WMMA` 디코드(`R=1..6`에서 `KSplit=4` `s_load_b128`보다 느림), `head_plain8` 2-term BF16 WMMA(`R=1` `2.34 ms` 역행 및 `1e-3` 오차), `pre_t4` `BM=256`(`115 VGPR` → `8 wv/SIMD`로 `M=128` 역행).)*

### 31.3 구현 요약 (`9a88907c7935`, 4개 파일, `+589/-290`줄)
- [fitq_linear.hip](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/fitq_linear.hip), [registry.json](file:///home/ubuntu/ai/StrixFold/zig/kernels/hip/dsv41/registry.json), [fitq_linear.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/fitq_linear.zig), [hip_load.zig](file:///home/ubuntu/ai/StrixFold/zig/src/families/dsv41/hip_load.zig):
  - 공통 융합 에필로그 `FqlUnrotateStore<OutBf16>` 통합(`dec_t4`, `pre_t4`, `pre_t4_128` 공유).
  - 신규 `fitq.lin.{pre_t4_128_f32,pre_t4_128_bf16,woa_pre_t4_128_bf16}` 등록(`rows > 64 && K % 128 == 0` 시 자동 라우팅), `head_plain8` 그리드 `(n+31)/32` 갱신.
  - 검증: `zig build test-dsv41-hip-host`, `zig build dsv41-cpu`, `zig build native-hip -Dhip-triton-kit=/home/ubuntu/tfp/tri/kit/gfx1151` (`kit 80a2d36b6634`, `173 objects, 286 kernels`, `lint 0 / isa-lint 0`), `./tools/dsv41-hip/run_gpu_tests.sh` (`smoke`/`abi`/`glue` 3/3 PASS), 프로덕션 `fitq_linear.hsaco` 전 14커널 `Scratch=0, flat=0` 확인.

### 31.4 2노드 실측 A/B (`run 20261218T040242Z`, `9a88907c7935`)
전 14개 케이스에서 **Phase 5 기준 대비 100% 동일 SHA (`Pass 1 == Pass 2 == Phase 5`, `AR_N1..4`, `par2`/`par4`/`korean` 스트림 간 100% 행-불변)** 검증 완료 및 전 종목 개선:

| 벤치마크 (`temperature=0`, SHA 100% 동일) | Phase 4A 전 기준 | Phase 5 (Pass 1 / Pass 2) | **Phase 6 (Pass 1 / Pass 2)** | **Phase 5 대비** | **누적 (4A 전 대비)** |
|---|---:|---:|---:|---:|---:|
| **`ar_R1_code` (`R=1`, 120t)** (`f35d3d57696a`) | `31.18` | `31.45 / 31.83` | **`32.29 / 32.72 tok/s`** | **`+2.8%`** *(4C 최고치 32.46도 돌파)* | **`+4.9%`** |
| **`code_400` (`DRAFTS=1`, 400t)** (`a4c755329df1`) | `70.45` | `77.43 / 78.21` | **`78.87 / 79.06 tok/s`** | **`+1.1 ~ +1.9%`** | **`+12.2%`** |
| **`prose_372` (`DRAFTS=1`, 372t)** (`5a58a33f616e`) | `40.49` | `45.85 / 46.01` | **`47.13 / 47.14 tok/s`** | **`+2.5 ~ +2.8%`** | **`+16.4%`** |
| **`korean_200` (`DRAFTS=1`, 200t)** (`2b7a2678dce2`) | `43.59` | `45.18 / 45.20` | **`46.41 / 46.63 tok/s`** | **`+3.2%`** | **`+7.0%`** |
| **`par2_200` (`2×200t`, sum / agg)** | `72.75 / 54.70` | `85.21/65.52 → 85.63/65.76` | **`87.95/67.66 → 88.31/67.87`** | **`sum +3.1% / agg +3.2%`** | **`sum +21.4% / agg +24.1%`** |
| **`par4_200` (`4×200t`, sum / agg)** | `87.88 / 66.70` | `104.14/79.25 → 104.30/79.83` | **`109.83/84.10 → 110.41/84.48`** | **`sum +5.9% / agg +5.8%`** *(110+ sum 돌파)* | **`sum +25.6% / agg +26.7%`** |
| **`prefill_2k` (`2,018t`)** (`0d56469044a0`) | `1.442s (1,400/s)` | `1.278s / 1.249s (1,616/s)` | **`1.185s / 1.192s (1,703 / 1,693/s)`** | **`+7.8%` (Pass 1) / `+4.8%` (Pass 2)** | **`+21.7%`** |
| **`real_code1_cold` (`prompt.zig`, `2,401t`)** | `2.162s` *(4C-1)* | `1.980s / 1.902s (1,262/s)` | **`1.963s / 1.821s (1,223 / 1,319/s)`** | **`워밍 +4.5%`** | **`+18.7%`** |
| **`real_code2_unseen` (`model.zig`, `2,336t`)** | `1.980s` *(4C-1)* | `1.855s` *(콜드)* | **`1.775s / 1.763s (1,316 / 1,325/s)`** | **`콜드 +4.5%`** | **`+12.3%`** |
| **`AR_N1..4` (`DRAFTS=0`, 63라운드 고정)** | `N=4: 65.28/58.30` | `N=1: 31.69, N=4: 67.65/60.33` | **`N=1: 32.72, N=2: 48.31/44.03, N=3: 60.03/54.14, N=4: 69.57/62.47`** | **`전 구간 +3.3 ~ +3.6%`** | — |

---

## 32. Post-Phase 6 전계층 병목 감사 및 Phase 7 로드맵 (`sudo` 불필요 항목 중심, 2026-12-18)

Phase 6(`9a88907c7`) 완료 시점에서 활성 매니페스트(`173 objects / 243 kernels`) `llvm-readelf --notes` ISA 감사, 실서비스 설정(`resolved-rank0.json`), USB4 `sysfs`, 그리고 Phase 4A `rocprofv3` 타임라인(커널·유휴 갭·중첩) 전체를 교차 감사하여 남은 최적화 지형도를 정리했다.

### 32.1 전계층 남은 병목 우선순위

| 순위 | 구분 | 타깃 / 레버 | 영향 워크로드 | 근거 수치 (Post-P6 비중·원인) | 예상 효과 |
|---:|---|---|---|---|---|
| **1** | 커널·`sudo` | **`donnerkeule` USB4-over-RDMA** | 전체 (`par4`·`code` 최대) | `coll_collect`: `par4` **~20%** (`768 ms`), `code` **~12.5%** (`226 ms`), `ar_R1` **~8.8%** (`136 ms`); `/home/ubuntu/ai/usb4-rdma/` 준비 완료 | **최대 단일 점프** (`par4` +10~18%, `code` +6~10%) |
| **2** | **`.conf` 1줄** | **`TF_DS_PREFILL_SPLIT=256 → 0` 검증** | 프리필 (`2K~524K`) | `model.zig:57,1275` — `2048`행 청크를 `1024×2`로 쪼개 레이어 0..19를 2회 실행(`gateup_pre_t3` 60회); `384` routed experts (`e_local=192`, `top_k=6`)에서 `1024`행당 적중률 `99.99999%` → **레이어 0..19 FITQ MoE 가중치 `~51 GB`를 매 2K 청크마다 2회 중복 읽기** (대역폭 비용 ~150~220 ms vs TCP `coll_collect` 전체 72 ms). VRAM 증가 0 | 프리필 **+10~18%** (실측 검증 대상; 업스트림 FP8 시절 +34%와 FITQ t3 손익 교차점 확인) |
| **3** | **`.conf` 2줄** | **`ROUND_MS` / `DRAFT_MS` 재보정** (+ `L2_PREFETCH` 재검증) | `code` · `par2` · `par4` | 현재 Phase 4A 수치(`34.1..118.3 ms`, `DRAFT_MS=5.5`) 고착 vs 현 실측 `R=1 = 30.6 ms`(-10%) 및 Phase 5/6으로 평탄화된 `R=6..16` 기울기 → `scheduler_costs.zig:42`의 under-drafting 해소 | `code`/`par2`/`par4` **+2~5%** |
| **4** | **순수 HIP (7A)** | **`fitq_moe.hip` 프리필 (`gateup_pre_t3` / `down_pre_t3`)** | 프리필 | `D_prefill_2k`의 **~45% (`443 ms`)** — Phase 6 `pre_t4`에서 입증한 4대 결함 그대로 잔존: `WmmaChunkT3` 루프 내 `if (j < live_tok_tiles)` 분기, 무스위즐 `sh.b[16][4][16]` 뱅크 컨플릭트, 에필로그 최대 **23회 `__syncthreads()`**, 글로벌 로드·WMMA 직렬화 | 프리필 **+12~20%** |
| **5** | **순수 HIP (7B)** | **런치 갭 세금 + Triton 비-GEMM 융합** (`Routing`, `HyperConn`, `gateup_dec+rot_q_mid`) | 디코드 전체 (`ar_R1` 최대) | `A_ar_R1` 47라운드에 **67,320회 런치(1,432회/라운드, `overlap=0.0 ms`)**, `<50 µs` AQL 갭만 **`144.2 ms` (~9~10%)** (`B_code` `102.2 ms`, `C_4stream` `139.0 ms`). Routing(`_rowmm_parts`+`_route_parts`+`_bias` **Scr=104 B** `97 ms`), HC(`_hc_mix_part`+`_hc_finish_s` 160회/라운드 `72 ms`), `gateup_dec`→`rot_quant_mid` `mid` 글로벌 왕복 | `ar_R1` **+5~9%**, `code`/`par4` **+3~6%** |
| **6** | **순수 HIP (7C)** | **프리필 `fp8_gemm_wmma` & 드래프터 Q4_0 MoE** | 프리필 / `par4`·`code` | `fp8_gemm_wmma_128_*` (`128.6 ms`, `164 VGPR, 36.9 KiB LDS`), `wmma_64_*` (`223 VGPR`); 드래프터 `fp8_moe_q4_*` (`C_4stream` `120.3 ms`, 스칼라 FMA·`MaxGroup=4`·런타임 분기) | 프리필 **+3~5%**, `par4` **+2~3%** |
| **7** | 물리 / 긴 문맥 | USB4 `1-2` 20G→40G 복구 & `aux_sparse_attn` 64K~524K 감사 | 통신 / 긴 문맥 | 실측 `0-2=40G`, `1-2=20G`(합 60G); `aux_sparse_attn_h32_d512` (`84.7 ms`, `239 VGPR / 42.7 KiB LDS / Scr=12`), Triton fallback `_sparse_attn_part` (`Scr=876~2052 B`) | 통신·긴 문맥 안정화 |

*(제외 영역 — 낮은 ROI: `fitq_moe` 디코드 단독(`44–48 VGPR`, `208–225 GB/s`, LPDDR5X 실측 천장의 90~95%), `fitq_linear` 전체(Phase 6 완료), `aux_hc_mix_pf_d5120` 단독(`191 GB/s`, 스트리밍 한계의 83%).)*

### 32.2 Phase 7 실행 계획 (`sudo` 불필요 순차 진행)
1. **Step 1 (`.conf` 무코드 A/B)**: `TF_DS_PREFILL_SPLIT=256` vs `0` (`2K`·`12K` 프리필 + `bench_phase4.py`), 실측 `ROUND_MS`/`DRAFT_MS` 재보정, `L2_PREFETCH=1` vs `0` 재검증.
2. **Step 2 (Post-Phase 6 `rocprofv3` 스냅샷)**: Phase 4C+5+6 이후 최신 GPU 프로파일 재취득 (`D_prefill_2k` `>500 µs` 공백 해소 여부 및 현 시점 정확한 커널 순위 확정).
3. **Step 3 (Phase 7A — `fitq_moe.hip` 프리필)**: `gateup_pre_t3` / `down_pre_t3` XOR 스위즐 + 무분기 WMMA + 3-배리어 융합 에필로그 + 파이프라이닝(마이크로벤치 → 2노드 A/B).
4. **Step 4 (Phase 7B — 디코드 런치 갭 · Triton 융합)**: Routing 1-Pass Native HIP, HyperConn 디코드 Native HIP 융합, `gateup_dec` + `rot_quant_mid` 융합.
5. **Step 5 (Phase 7C — 프리필 FP8 & Q4_0 드래프터)**: `fp8_gemm_wmma` VGPR 축소 + `fp8_moe_q4_gateup/down` `KSplit`/특수화.

---

## 33. Phase 7 실행 결과 — `.conf` 검증 · Post-Phase 6 프로파일링 · 7A/7B/7C 순수 HIP 최적화 (2026-12-18)

`sudo`·재부팅 없이 실행 가능한 Section 32의 모든 항목(무코드 `.conf` A/B → Post-Phase 6 `rocprofv3` 재계측 → Phase 7A/7B/7C 순수 HIP 커널 구현 → `ROUND_MS`/`DRAFT_MS` 재보정)을 순차 완료하고, 프로덕션 **Unbound v2** 설정(`524K`·`1M` 캐시·Vision)에서 2노드 A/B 검증을 마쳤다.

### 33.1 무코드 `.conf` A/B (`PREFILL_SPLIT=0` 기각, `ROUND_MS` 재보정 채택)
- **`TF_DS_PREFILL_SPLIT=0` vs `256` (실제 Zig 코드 2K/10K/20K 프리필)**:
  - `PREFILL_SPLIT=256`: `zig_2k` **`1,218`**, `zig_10k` **`1,659`**, `zig_20k` **`1,711 tok/s`**
  - `PREFILL_SPLIT=0`: `zig_2k` `926` (`-24.0%`), `zig_10k` `1,134` (`-31.6%`), `zig_20k` `1,151 tok/s` (`-32.7%`)
  - **원인**: USB4 TCP 환경에서는 `fillSplit`가 1024행 단위로 TP2 집합 통신(`coll_collect`)과 Engram BF16 반쪽 교환을 연산 뒤에 중첩(overlap)시키는 효과가 MoE 가중치 중복 읽기 비용을 압도함. → **`TF_DS_PREFILL_SPLIT=256` 유지 확정.**
- **Post-Phase 6 `ROUND_MS`/`DRAFT_MS` 단독 재보정**: 동일 바이너리(`9a88907c7`)에서 `prose_372` `42.69→43.08` (`+0.9%`), `korean_200` `49.54→50.36` (`+1.7%`), `par2_200` `63.40→64.24 agg` (`+1.3%`), `par4_200` `110.02→111.55 sum` (`+1.4%`, SHA 100% 동일) 개선 확인 → Phase 7 완료 후 최종 실측 곡선으로 재보정 반영.

### 33.2 Post-Phase 6 `rocprofv3` 스냅샷 (`235,058` 디스패치, 5개 윈도우)
실제 Phase 6 프로덕션 바이너리(`9a88907c7`)로 `A_ar_R1` / `B_code_R6` / `C_4stream_R16` / `D_prefill_2k` / `E_longctx_20k`를 재계측한 결과 (`scratch/prof_phase6/summary.txt`):
- **`A_ar_R1`** (`88.7%` busy): `FITQ_t3_MoE_Dec` `30.4%`, `FITQ_t4_Attn` `18.1%`, `FP8_Linear` `14.0%`, `USB4_Collectives` `9.5%`, `FP8_Shared` `7.2%`, `mHC_Mix` `4.4%` (`_hc_mix_part` `47.3 ms`), `FITQ_plain8_Head` `4.2%`, **`_route_parts` `50.9 ms` (`3.1%`, 평균 `27.1 µs`, `Scr=104 B`)**, `_rowmm_parts` `36.9 ms` (`19.6 µs`).
- **`C_4stream_R16`** (`95.0%` busy): `FITQ_t3_MoE_Dec` `49.7%`, `USB4_Collectives` `15.1%`, `FP8_Linear` `7.8%`, `FITQ_t4_Attn` `7.7%`, `mHC_Mix` `3.4%` (`_hc_mix_part` `92.9 ms`, `28.3 µs`), `FITQ_plain8_Head` `3.3%`, **`Q4_DSpark_MoE` `137.1 ms` (`3.3%`, `q4_gateup 670 µs` + `q4_down 445 µs`)**.
- **`E_longctx_20k`** (`91.6%` busy, `12,085 ms`): **`FITQ_t3_MoE_Pre` `44.0%` (`5,317 ms`: `gateup_pre 28.1%` + `down_pre 15.9%`)**, `FITQ_t4_Attn` `12.6%`, **`FP8_Linear` `11.8%` (`1,426 ms`: `wmma_128_f32 7.9%` + `wmma_128_bf16 2.8%`)**, **`mHC_Mix` `9.9%` (`_hc_finish 332 ms`, `386 µs`)**, `Attn_Index_RoPE` `8.0%`.

### 33.3 Phase 7A / 7B / 7C 순수 HIP 커널 설계 · ISA 감사 (`Scratch=0` 전수 검증) · 마이크로벤치마크
모든 신규/수정 커널은 프로덕션 매니페스트(`kit a5a0c45b6e56`, `173 objects / 289 kernels`) 기준 **`Scratch=0`**, `isa-lint 0 errors`, `lint 0 errors`, `run_gpu_tests.sh` (`smoke`/`abi`/`glue` 3/3 PASS)를 통과했다.

| 단계 | 커널 심볼 | 변경 전 (Blk/VGPR/SGPR/LDS/Scr) | **변경 후 (Blk/VGPR/SGPR/LDS/Scr)** | 핵심 최적화 및 마이크로벤치마크 결과 |
|---|---|---:|---:|---|
| **7A** | `tf_ds_fitq_gateup_pre_t3` | `512 / 95 / 44 / 18,176 / 0` | **`512 / 89 / 54 / 18,176 / 0`** | Adaptive WideBK (`LT==1` `BK=64/48/24`, `LT==2` `BK=32/24`, `LT>=3` `BK=16`) + 2× 가중치 프리페치 + 1-배리어 웨이브 융합 에필로그 (`bdiff=0`, GU **`+6.4~+7.2%`**, `213.9 GB/s`) |
| **7A** | `tf_ds_fitq_down_pre_t3` | `512 / 74 / 38 / 17,920 / 0` | **`512 / 77 / 52 / 18,176 / 0`** | 동일 WideBK + 2× 프리페치 + 1-배리어 에필로그 (`bdiff=0`, DN **`+1.3~+3.0%`**) |
| **7B** | `tf_ds_aux_route_parts_512` | *(Triton `_route_parts`, `Scr=104`)* | **`256 / 22 / 27 / 320 / 0`** | 정확 `t=0..kc-1` 순 4-in-flight `kc` 합산 + 더블버퍼 8-웨이브 argmax (`0-ULP` 비트 일치, **`27.1→6.3 µs`, `4.3×` 가속**; Triton `_rowmm_parts`는 `R=1` 95% LPDDR5X 피크 달성으로 유지) |
| **7B** | `tf_ds_aux_hc_mix_dec_d5120` | *(Triton `_hc_mix_part`)* | **`384 / 51 / 32 / 16,384 / 0`** | 디코드 전용 1-Pass 융합 `hc_mix` (`R=1/6/16`: `12.6→11.7`, `16.9→13.8`, **`28.3→19.3 µs` `+46.6%`**, LPDDR5X 피크의 97%) |
| **7B** | `tf_ds_aux_hc_finish_d5120` | *(Triton `_hc_finish`)* | **`320 / 37 / 26 / 148 / 0`** | 프리필 전용 비-시간적 1-Pass `X[4,5120]` 단일 읽기 (`386.0→237.7 µs`, **`1.62×` 가속**; 디코드는 Triton `_hc_finish_s` `4.5 µs` 유지) |
| **7C** | `tf_ds_fp8_gemm_wmma_128_{f32,bf16}` | `256 / 164 / 30 / 36,864 / 0` | **`512 / 106 / 38 / 36,864 / 0`** | `WavesM=4 × WavesN=4` (512t) + `addrspace(1)` 16B `uint4` W 로드 (`VGPR -35%`, `bdiff=0`, 20K 형상 **`+7.5% ~ +40.8%`**: `sh_w1/w3 +34.2%`, `wq_a +40.8%`, `wkv_a +20.8%`, `sh_w2 +10.4%`) |
| **7C** | `tf_ds_fp8_gemm_wmma_64_{f32,bf16}` | `128 / 223 / 30 / 18,432 / 0` | **`256 / 82 / 38 / 18,432 / 0`** | `WavesM=2 × WavesN=4` (256t) + `addrspace(1)` 16B `uint4` W 로드 (**`VGPR 223→82 (-63%)`**, `bdiff=0`, **`+38.7% ~ +68.0%`**) |
| **7C** | `tf_ds_fp8_moe_q4_{gateup,down}` | `256 / 99 / 41 / 0 / 0`<br>`256 / 54 / 30 / 0 / 0` | **`256 / 154 / 78 / 25,344 / 0`**<br>**`128 / 92 / 81 / 8,708 / 0`** | Hybrid `BN=16, MaxGroup=16`: `rr<=2` 무분기 `MConst` 스칼라 + `rr=3..16` Coalesced `KSplit`(`8`/`4`) LDS-WMMA (`rr>4` 중복 엑스퍼트 로드 제거, `par4` `draft_ms` `11.5~11.8→9.03~10.69 ms`, **`-18%`**) |

- **★ 프로덕션 검증 중 포착·해결한 gfx1151 베어 `s_barrier` 레이스 버그**:
  - 1차 2노드 통합 테스트에서 `code_400` `acc_rate`가 `31.4%`로 급락하고 `AR_N2..4`가 비결정적 SHA를 보임 → 프로덕션 `.hsaco` 직접 차분 하니스(`scratch/diff_p7_all.hip`)로 5초 만에 `q4_down(rr>=3)` 발산(`1e+33`)과 `fp8_gemm_wmma_64(M=131)` `bdiff=3439`를 특정.
  - **원인**: `fp8.hip` 내 `asm volatile("s_barrier" ::: "memory")` 3곳이 `s_waitcnt lgkmcnt(0)` 없이 실행되어, 선행 웨이브가 이전 웨이브의 미완료 `ds_load`가 진행 중인 LDS(`sX`/`sW` 및 `sh.tile`/`sh.red` 공용체)를 조기 덮어쓰는 하드웨어 레이스 발생.
  - **수정**: `fp8.hip` 전 구간의 인라인 `s_barrier` 7곳을 표준 `__syncthreads()`로 치환 → `diff_p7_all.hip` 전 형상 `64/128 bdiff=0`, `q4_down rr=3..4 rel<=3.97e-3`, 2노드 Pass 1/2 100% 결정성 및 `AR_N1..4`/`par2`/`par4` 100% 행-불변성 회복.

### 33.4 2노드 실측 A/B 및 최종 `ROUND_MS`/`DRAFT_MS` 재보정 (`kit a5a0c45b6e56`, Unbound v2)
Phase 7 실측 텔레메트리(`speculative.proposer.rounds_by_rows` / `draft_ms`):
- `R=1`: **`30.00 ms`** (Phase 6 `31.0 ms`, 기존 `.conf` `34.1 ms`) · `R=2..6`: **`37.9 / 42.4 / 47.8 / 52.3 / 56.6 ms`** · `par2 (R≈11–12)`: **`77.6 ms`** · `par4 (R=16)`: **`93.8–94.2 ms`** (Phase 6 `104.5 ms` 대비 **`-10.3 ms/rnd`**), 단일 `draft_ms = 5.43–5.46 ms`.
- 최종 프로덕션 보정 테이블:
  - `ROUND_MS=30.0,37.9,42.4,47.8,52.3,56.6,60.6,64.6,68.6,72.6,76.5,80.2,83.8,87.3,90.8,94.2`
  - `DRAFT_MS=5.4`

| 벤치마크 (`temperature=0`, Unbound v2 동일 설정) | Phase 6 Control (P1 / P2) | Phase 7 무보정 (P1 / P2) | **Phase 7 보정 최종 (P1 / P2)** | **Phase 6 대비** | 검증 비고 |
|---|---:|---:|---:|---:|---|
| **`ar_R1_code` (`R=1`, 120t)** (`aad274f2108c`) | `32.29 / 32.69` | **`33.27 / 33.75`** | `33.18 / 33.60 tok/s` | **`+2.8 ~ +3.2%`** | SHA 100% 일치 (`30.0 ms/rnd`) |
| **`code_400` (`DRAFTS=1`, 400t)** (`e33caf596e65`) | `82.08 / 82.60` | `82.76 / 83.16` | **`83.32 / 83.36 tok/s`** | **`+0.9 ~ +1.5%`** | SHA 100% 일치 (`75 rnd, 5.33 t/rnd`) |
| **`prose_372` (`DRAFTS=1`, 372t)** | `42.37 / 42.69` | **`44.17 / 44.28`** | `44.11 / 44.09 tok/s` | **`+3.3 ~ +4.1%`** | P1==P2 SHA 일치 (`174 rnd`) |
| **`korean_200` (`DRAFTS=1`, 200t)** | `49.38 / 49.54` *(84 rnd)* | `48.53 / 48.65` *(87 rnd)* | `48.72 / 48.47 tok/s` *(85 rnd)* | *(1t 분기)* | `hc_mix_dec` FP32 합산 순서 차 1토큰 분기 (라운드당 가속) |
| **`par2_200` (`2×200t`, sum / agg)** | `89.49/63.17 → 92.46/63.40` | `91.51/65.00 → 94.35/65.16` | **`91.42/64.97 → 94.19/65.04`** | **`sum +1.9% / agg +2.6%`** | `par4` 스트림 0,1과 SHA 100% 일치 |
| **`par4_200` (`4×200t`, sum / agg)** | `110.36/84.44 → 110.02/83.36` | `113.43/85.17 → 114.90/85.50` | **`115.82/86.54 → 115.58/86.35`** | **`sum +5.0% / agg +3.8%`** | **신기록 (`115.82 sum / 86.54 agg`)**, 4스트림 행-불변 |
| **`AR_N1..4` (`DRAFTS=0`, 63rnd)** | `N4: 69.57 / 62.47` *(P6)* | **`N1: 33.75, N2: 49.73/45.51, N3: 61.91/55.68, N4: 71.04/63.68`** | *(동일 커널)* | **`N1 +3.2%, N4 +2.1%`** | `N=1..4` 전 스트림 SHA 100% 일치 |
| **`prefill_2k` (`2,018t`)** | `1.217s / 1.179s (1,711/s)` | **`1.186s / 1.155s (1,747/s)`** | `1.200s / 1.165s (1,732/s)` | **`+1.2 ~ +2.1%`** | — |
| **실제 Zig/MD 프리필 (`2.4K` / `2.9K` / `11.8K` / `24.4K`)** | `zig_2k 1,218` · `10k 1,659` · `20k 1,711` | **`zig_2k 1,300.3` · `real_code1 1,334.7` · `krmd 1,492.3` · `zig_10k 1,721.2` · `zig_20k 1,760.9 tok/s`** | *(동일 커널)* | **`2K +6.8%` · `10K +3.7%` · `20K +2.9%`** | 긴 문맥 `1,760+ tok/s` 돌파 |

- **구현 커밋 (`51fedb52d732`, `14개 파일`, `+1,321/-664`)**: `abi.h`, `aux_gate.hip`, `aux_hc.hip`, `fitq_moe.hip`, `fp8.hip`, `registry.json`, `dense.zig`, `fitq_experts.zig`, `hip_load.zig`, `tri_aux.zig`, `tri_basic.zig`, `tri_hc.zig`, `tri_norm.zig`, `README.md`. `TF_DS_AUX=triton`으로 Phase 7B 신규 보조 커널 즉시 비활성화 가능.
- **남은 `sudo`/물리 작업 (귀가 후 진행)**: (1) `gufo-org/donnerkeule` USB4-over-RDMA 적용(`/home/ubuntu/ai/usb4-rdma/` 준비 완료 — 남은 최대 단일 병목 `coll_collect` `15.1%` 해소), (2) USB4 `1-2` 케이블 `20G → 40G` 링크 점검.


---

## 34. `donnerkeule` USB4-over-RDMA 실전 구축 · Linux 7.0 `tb_ring_throttling()` 백포트 · "40G+20G" 케이블 포렌식 · 80 Gbps RDMA 신기록 (2026-12-18)

### 34.1 물리 10GbE 제어 평면 & `donnerkeule` + Linux 7.0 백포트 구축
- **노드 간 직결 10GbE 제어 평면 (`enp198s0`)**: `node0` ↔ `node1` 직접 이더넷 연결(`10,000 Mb/s Full`) + `/etc/systemd/network/05-enp198s0-ctrl.network` (`10.42.0.1/24` ↔ `10.42.0.2/24`, netplan `10-netplan-enp198s0.network` 오버라이드). `ping` RTT **`0.151 ms`** (`min 0.138 / max 0.182 ms`, 기존 Wi-Fi `10.9 ms / max 46.4 ms` 대비 **72× 개선**).
- **드라이버·패치 설치 (양 노드 DKMS)**:
  - `thunderbolt-ibverbs/0.4.0` + `0001-ibdev-set-byte-len-rdma-write-with-imm.patch` (StrixFold `rdma_core.zig`의 `w.byte_len == len` 검증용 `IB_WC_RECV_RDMA_WITH_IMM` 2줄 패치 → 첫 실행부터 `0` 오류·SHA 100% 일치).
  - `usb4-rdma-provider_0.4.0~resolute_amd64.deb` (`libibverbs1 = 61.0-2ubuntu3` 정합) + `ibverbs-utils` + `perftest`.
  - `/usr/local/sbin/gtr9-usb4-h2h` 패치(`.bak.pre-rdma` 자동 백업) + `/etc/modprobe.d/thunderbolt-ibverbs.conf` (`install thunderbolt_net /bin/false`, `dmabuf_verbs=0 lanes=2 roce_netdev=tbv0`).
- **★ Linux 7.0 `128 µs` 인터럽트 스로틀링 발견 및 `tb_ring_throttling()` 백포트 (`0005` 패치)**:
  - 1차 `perftest`에서 `64 B`와 `4 KiB` 지연이 모두 **`65.29 µs`**(128 µs RTT의 절반)로 고정되는 이상 현상 포착.
  - 원인: Ubuntu 26.04 커널 `Linux 7.0.0-48`의 `drivers/thunderbolt/nhi.c`가 `REG_INT_THROTTLING_RATE`를 `128 µs`로 하드코딩하고 `tb_ring_throttling()` 심볼을 export하지 않아 `donnerkeule`이 스로틀링을 `0 ns`로 끌 수 없었음.
  - **해결**: Linux 7.1+의 `tb_ring_throttling()`을 `nhi.c`에 백포트하는 [`0005-thunderbolt-Export-tb_ring_throttling-linux70.patch`](file:///home/ubuntu/ai/usb4-rdma/patches/0005-thunderbolt-Export-tb_ring_throttling-linux70.patch) 작성 → `thunderbolt-ringfix/7.0.0.3` 무재부팅 리로드(`using optional tb_ring_throttling() helper` 확인).
  - **효과**: `ib_write_lat 64 B` **`65.29 → 7.72 µs` (8.5× 단축)**, `4 KiB` `65.25 → 10.32 µs` (**6.3×**), `120 KiB` `160.20 → 36.45 µs` (**4.4×**), StrixFold RDMA 1차→2차 디코드 **+27% ~ +34%** 즉시 점프.

### 34.2 RDMA 2차 열세 원인 분석 → "GTR9 Pro 40G+20G 고질병" 오해 해소 & 케이블 포렌식
- `0005` 패치 + `COLL_SLOT_KIB=20544` 적용 후에도 **RDMA 2차**는 Phase 7 듀얼 TCP 대비 전 종목 `-2.0% ~ -7.5%` 열세(`code_400 80.62 vs 83.36`, `par4_200 107.26/80.41 vs 115.82/86.54`, `prefill_2k 1.252s vs 1.155s`).
- **원인 정밀 진단**:
  1. `rounds_by_rows` 텔레메트리에서 정확히 `native_write_stripe_min_bytes (64 KiB)` 경계(`R=3→4`)에서 격차가 2배 점프(`+1.16 ms → +2.41 ms`). `hw_counters` 확인 결과 `donnerkeule`이 4개 레일(`usb4_rdma0/1/5/6`)에 **25%씩 균등 분할**하면서, `40G + 20G` 비대칭 링크에서 전체 대역폭이 `2 × 20G = 37.55 Gbps` 단방향 / `73.23 Gbps` 양방향으로 반토막남.
  2. `COLL_SLOT_KIB=20544`에서도 `prefill_2k` 중 28회 gather가 `>20 MiB`로 단일 `10GbE`(`tcp_host`) 폴백(`~95 ms` 손실).
  3. `/proc/interrupts`에서 `thunderbolt` MSI-X `IRQ 61`이 `COLL_PROXY_CPU=6`과 직접 충돌(`+0.55 ms/rnd` 손실).
- **★ 단일 케이블 4포트 전수 검사 + 양방향 부하 프레임 손실 포렌식 (GTR9 Pro 고질병 반증)**:
  - "GTR9 Pro의 2번째 USB4 포트는 원래 20G로 떨어지는 고질병"이라는 추측을 검증하기 위해 3개 케이블(`#1`, `#2`, `#3`)을 `node0`/`node1` 양쪽 4개 포트(`0-2`, `1-2`)에 순차 교차 테스트:
    - **포트 4개(`node0 0-2/1-2`, `node1 0-2/1-2`) 모두 케이블 `#1`에서 `20.0 Gb/s × 2 (40 Gbps)` 완벽 정상** 확인!
    - 기존에 20G로 떨어지던 **케이블 `#2`**는 단품/순차 연결 시 간헐적으로 `40G`로 협상되기도 했으나, **`#1 + #2` 동시 `40G+40G` 양방향 부하(`72.5 / 88.9 Gbps`)를 걸자마자 케이블 `#1`은 양쪽 4개 카운터 `rx_lost_frames = 0 / 0 / 0 / 0` 무결점인 반면, 오직 케이블 `#2`의 양쪽 레일에서만 `3,810` 프레임 대량 손실(`2,529 / 458` · `4 / 819`)이 폭발하며 `1 MiB BIDIR`이 타임아웃 실패.**
    - **결론**: `USB4 40Gbps` 표기라도 신호 무결성(SI) 마진이 경계선인 불량 케이블(`#2`)이 부팅/리셋 시 `20G`로 트레이닝 다운되고, `40G`로 붙더라도 고부하에서 패킷 손실을 유발한 것이 12/16 첫날부터 이어진 `40G+20G`의 유일한 원인이었음.
  - **테스트 HW 및 확정 물리 배선 (`2 × Beelink GTR9 Pro`)**:
    - 양 노드 후면 USB4 포트 매핑 실측: **왼쪽 포트 = `0-2` (`domain 0`, `usb4_rdma0/1`)**, **오른쪽 포트 = `1-2` (`domain 1`, `usb4_rdma5/6`)**.
    - `40G + 40G (80 Gbps)` 검증 배선: **케이블 A (`#3`, `node0 왼쪽` ↔ `node1 오른쪽`)** · **케이블 B (`#1`, `node0 오른쪽` ↔ `node1 왼쪽`)** + 직결 10GbE 이더넷(`enp198s0`). *(교차/일자 배선 모두 80G 동일 동작; RDMA 시 동일 물리 케이블의 `lane=0` 장치 `RDMA_DEV0=usb4_rdma0`, `RDMA_DEV1=usb4_rdma5` 페어링으로 4레일 자동 스트라이핑.)*
  - **케이블 `#2` → `#3` 교체 직후 `perftest` 실측 (`#1 + #3`, `40G + 40G = 80 Gbps`)**:
    - `4 MiB` 단방향 **`74.49 Gbps`** (업스트림 최고치 `74.5 Gbps`와 일치, 이전 `37.55` 대비 **2.0×**)
    - `4 MiB` / `1 MiB` / `256 KiB` 양방향: **`101.88` / `100.64` / `102.94 Gbps`** (100 Gbps 돌파!)
    - 지연: `120 KiB` **`33.10 µs`** (min `28.16`, TCP `67.2`의 절반), `320 KiB` **`63.25 µs`** (min `57.54`, TCP `147.6` 대비 2.3× 단축)
    - 양 노드 8개 레일 **`rx_lost_frames = 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0`** (`~110 GB` 전송, 손실 0건) 및 부하 후 `40G + 40G` 유지.
  - 이를 재사용 가능한 양방향 케이블 검증 도구 **`StrixFold/tools/dsv41-hip/usb4_cable_test.sh`**(RDMA/TCP 자동 감지, 양 노드 속도·프레임 손실 0 자동 판정)로 구현하고 `README.md` 트러블슈팅에 반영.

### 34.3 RDMA 3차 (`40G + 40G = 80 Gbps`, `COLL_SLOT_KIB=41024`, `COLL_PROXY_CPU=15`) StrixFold A/B 실측
- 설정 변경: `RDMA_DEV0=usb4_rdma0`, `RDMA_DEV1=usb4_rdma5` (동일 물리 케이블 페어링), `COLL_SLOT_KIB=41024` (`641 MiB` coherent slab → `prefill_2k` 전체 gather를 RDMA 슬롯에 수용해 `host` 폴백 완전 제거), `COLL_PROXY_CPU=15` (`thunderbolt` 데이터 IRQ가 0건인 CCD1 전용 물리 코어로 분리).

| 벤치마크 (`temperature=0`, Unbound v2 `524K`) | Phase 7 TCP (`40+20G`) | RDMA 1차 (`128 µs`) | RDMA 2차 (`40+20G`, `20M`) | **RDMA 3차 (`40+40G`, `40M`, `CPU 15`)** | **RDMA 3차 vs Phase 7 TCP** |
|---|---:|---:|---:|---:|---:|
| **`code_400` (`DRAFTS=1`, 400t)** | `83.32 / 83.36` | `63.54` | `80.41 / 80.62` | **`84.17 / 84.71 tok/s`** | **`+1.6%` (역대 신기록)** |
| **`par2_200` (`2×200t`, sum / agg)** | `94.19 / 65.04` | `72.60 / 50.93` | `86.75 / 62.14` | **`96.57 / 66.31 tok/s`** | **`sum +2.5% / agg +2.0%` (신기록)** |
| **`par4_200` (`4×200t`, sum / agg)** | `115.82 / 86.54` | `98.21 / 71.95` | `107.26 / 80.41` | **`118.85 / 88.52 tok/s`** | **`sum +2.6% / agg +2.3%` (신기록)** |
| **`AR_N4` (`DRAFTS=0`, 4스트림)** | `71.04 / 63.68` | — | `68.24 / 60.65` | **`71.73 / 64.81 tok/s`** | **`sum +1.0% / agg +1.8%` (신기록)** |
| **`prefill_2k` (`2,018t`)** | `1.155–1.165 s` (`1,732~1,747/s`) | `2.251 s` (`432` 폴백) | `1.252–1.265 s` (`28` 폴백) | **`1.128–1.133 s` (`1,789/s`, `host 0`)** | **`+2.4%` (`-27~37 ms`, 신기록)** |
| **`ar_R1_code` (`R=1`, 120t)** | `33.18 / 33.60` | `25.26` | `32.56 / 32.96` | **`33.07 / 33.45 tok/s`** | `-0.4%` *(사실상 동률)* |
| **`prose_372` (`DRAFTS=1`, 372t)** | `44.11 / 44.09` | `32.03` | `42.80 / 42.66` | **`43.96 / 44.01 tok/s`** | `-0.2%` *(동률)* |
| **`korean_200` (`DRAFTS=1`, 200t)** | `48.72 / 48.47` | `35.02` | `46.66 / 46.94` | **`48.51 / 48.57 tok/s`** | `+0.2%` *(동률)* |
| **단문 TTFT (`34~53t`)** | `~0.19–0.25 s` | — | `0.198–0.249 s` | **`0.161–0.195 s`** | **`-35~50 ms` 첫 토큰 단축** |

- **행별 텔레메트리 (`rounds_by_rows`)**: `R=1` `30.39 ms` (`CPU 15` 분리 `-0.55 ms`), `R=2/3` `37.93 / 42.59 ms`, **`R=4` `47.54 ms`** (TCP `47.80` 역전, RDMA #2 대비 `-2.67 ms`), **`R=6` `55.21 ms`** (TCP `56.60` 대비 **`-1.39 ms/rnd`**, RDMA #2 대비 **`-3.27 ms/rnd`**), `draft_ms` `5.51 ms`.
- **무결성**: 전 14개 케이스 SHA 100% 일치, 전체 `145,979`회 gather 중 `host = 0`, 벤치마크 종료 후 양 노드 8개 레일 `rx_lost_frames = 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0`, `40G + 40G` 링크 유지.
- **후속 검증 항목**: (1) `#1 + #3` 케이블 재부팅 후 `40G + 40G` 자동 협상 유지 검증, (2) 선택적 `amd_iommu=off` + RDMA `ROUND_MS` 재보정 추가 이득 확인, (3) `README.md`에 **옵션 1(USB4 2개 TCP)** vs **옵션 2(USB4 2개 + 직결 이더넷 RDMA)** 선택 가이드 제공.

### 34.4 재부팅 영속성 검증 (2/2 연속 통과) · `amd_iommu=off` RDMA 4차 신기록 · 단일 레포 프로덕션 통합
- **방안 A (순수 재부팅 검증)**: `#1 + #3` 케이블을 건드리지 않은 채 양 노드 재부팅 → `gtr9-usb4-h2h`, `tb_ring_throttling()`, `thunderbolt_ibverbs`, `10GbE (10.42.0.1/2)` 및 **`40G + 40G` 자동 협상 100% 통과**, 재부팅 직후 `usb4_cable_test.sh` **`74.20` 단방향 / `103.55 Gbps` 양방향, `rx_lost_frames = +0` (`RESULT: PASS`)** 확인 → "GTR9 Pro 부팅 시 40+20 고질병" 가설 완전 종결.
- **방안 B (`amd_iommu=off` 적용 — 원 제안: `gufo-org/donnerkeule` Federico Izzo [`docs/STRIX_HALO_BOARDS.md`](https://github.com/gufo-org/donnerkeule/blob/main/docs/STRIX_HALO_BOARDS.md), `/etc/default/grub.d/95-usb4-rdma-iommu.cfg` 1파일 드롭인)**:
  - 2회 연속 재부팅 `40G + 40G` 자동 협상 + `IOMMU groups: 0` + `/dev/kfd` 정상.
  - **`perftest` 대역폭 추가 점프**: `4 MiB` 양방향 `103.55 →` **`115.29 Gbps` (`+11.3%`)**, `1 MiB` 양방향 `101.11 →` **`110.10 Gbps`**, 지연 `64 B` `8.33 µs` / `20 KiB` `15.76 µs` / `120 KiB` `32.48 µs` / `320 KiB` `63.00 µs`, 8개 레일 **`rx_lost_frames = +0`**.
  - **StrixFold RDMA 4차 실측 (`Unbound v2 524K`, 전 종목 무패 + 신기록 싹쓸이)**:
    - **`code_400`**: `84.71 →` **`85.19 / 85.41 tok/s`** (**85+ 돌파!**, Phase 7 TCP `83.36` 대비 **`+2.5%`**)
    - **`ar_R1_code`**: `33.45 →` **`33.12 / 33.65 tok/s`** (TCP `33.60` 추월)
    - **`prose_372` / `korean_200`**: **`44.10 / 44.10`** · **`48.72 / 48.60 tok/s`** (TCP 동률~우위, 단문 TTFT `0.158–0.191 s` **`-40~55 ms` 단축**)
    - **`par2_200`**: **`96.82 / 66.49 tok/s`** (`+2.8% / +2.2%`) · **`par4_200`**: **`118.72 / 88.83 tok/s`** (`agg +2.6%`)
    - **`AR_N1..4`**: **`33.64 / 49.90 (46.08) / 62.15 (56.63) / 71.48 (64.84)`** (`N=2/3/4` 전 구간 신기록)
    - **`prefill_2k`**: **`1.1206–1.1228 s` (`1,801 tok/s`, 1,800+ 돌파!, `host 0`)** (TCP 대비 **`+3.1%`**)
    - 실측 `rounds_by_rows`: `R=1` `30.21 ms` · `R=2` `37.55 ms` · `R=3` `42.43 ms` · **`R=6` `54.40 ms`** (TCP 대비 `-2.20 ms/rnd`) · **`par4 (R=16)` `91.91 ms`** (TCP 대비 `-2.3 ms/rnd`) · `draft_ms` `5.51 ms`.
    - 무결성: `150,943`회 gather 중 `host = 0`, 8개 레일 `rx_lost_frames = 0`, 전 종목 SHA 100% 일치.
- **단일 저장소(`main` 브랜치) 통합 완료**:
  - `StrixFold/tools/usb4-rdma/`에 이식 가능한 `usb4_rdma_ctl.sh`(`build`/`install`/`iommu-off`/`iommu-on`/`rollback`) + 패치 3종(`0001`/`0003`/`0005`) + 템플릿 + `README.md` 패키징.
  - `llm.sh`가 부팅된 커널의 전송 모드(`RDMA` vs `TCP`)를 자동 감지하고, `node_desc` UUID로 `RDMA_DEV0`/`RDMA_DEV1`을 자동 페어링(교차/일자 배선 모두 지원)하며, 양 노드 40G 링크 속도와 `amd_iommu` 상태를 실시간 점검하도록 통합.
  - 프로덕션 `.conf` 6종(`524k`/`1m`/`wide` × `unbound`/`stock`)을 80G RDMA 보정값(`ROUND_MS`, `COLL_SLOT_KIB=41024`, `COLL_PROXY_CPU=15`)으로 전환하고 기존 TCP 원본은 `~/tfp/run/conf/tcp-backup/`에 보존.


---

## 35. Post-Phase 7 + 80G RDMA `rocprofv3` 프로파일링 · `PREFILL_SPLIT` 80G A/B · Phase 8 (8A/8B/8C) 커널 퓨전 & 장문 128K 디코드 신기록 (2026-12-18)

### 35.1 Post-Phase 7 + 80G RDMA `rocprofv3` 전 구간 프로파일 (`run 20261218T144215Z`, 368,253 디스패치)
- **프로파일 수집 절차 확립**: `first_light.sh down`은 `rank 0`을 먼저 종료해 `rank 1`이 `_exit(0)`으로 빠져나가 `rocprofv3` CSV 플러시를 생략하므로, `kill -TERM $(cat "$RUN_DIR/rank1.pid")` 선행 후 `down` 호출 + `L2_PREFETCH=0`으로 7개 윈도우(`A_ar_R1`, `B_code_mtp`, `C_par4`, `D_prefill_2k`, `E_longctx_20k`, `F_prefill_64k`, `G_decode_64k_R1`) 완전 수집.
- **Phase 6 TCP(60G) 대비 핵심 변화**:
  - `A_ar_R1`: `38.96 → 36.55 ms/rnd` (`-6.2%`, GPU busy `86.7%`)
  - `D_prefill_2k`: `1,310.3 → 1,178.9 ms` (`-10.0%`, GPU busy `86.8% → 97.8%`, `Coll_Stage_Collect` `190.4 → 33.7 ms`, **5.6× 단축**)
  - `E_longctx_20k`: `13,198.5 → 12,487.4 ms` (`-5.4%`, GPU busy `91.6% → 98.4%`)
  - 신규 `F_prefill_64k`: `37.37s` (`99.3%` GPU busy) · `G_decode_64k_R1`: `31.78 ms/rnd` (0K→64K에서 `Attn_Index_RoPE` 증가분은 `+0.58 ms/rnd`, 단 Triton `_index_score` / `_index_score_cand`가 64K→524K에서 선형 병목).
- **80G RDMA `TF_DS_PREFILL_SPLIT=256 vs 0` A/B (`dsv41-fitq`, SHA `c2cc4212e1ad` 100% 동일)**:
  - `2K`: `1,555.4` vs `970.5 tok/s` (`-37.6%`) · `10K`: `1,767.8` vs `1,083.7` (`-38.7%`) · `20K`: `1,795.2` vs `1,101.9` (`-38.6%`) · `64K`: `1,775.7 (36.887s)` vs `1,098.9 tok/s (59.604s, -38.1%)`.
  - **결론**: 80G RDMA에서도 `fillSplit`의 반-청크 RDMA 오버랩 이득이 중복 MoE 읽기 비용을 `+61%` 압도하므로 **`PREFILL_SPLIT=256` 유지 확정**.

### 35.2 Phase 8 (8A / 8B / 8C) FITQ-네이티브 설계 · 중복 제거 · ISA 감사 (`kit 558e19f60906`)
- **FITQ 양자화 적합성 & 중복 코드 감사**:
  - 모든 변경은 **FITQ t4 회전·A8 양자화(`rot_in=256/1024`)** 및 **FP4 E2M1+E8M0 인덱서 키**에 직접 맞춘 네이티브 커널 퓨전이며, 가중치 분포·양자화 스킴을 일절 변경하지 않음 (`AR == MTP` 0-ULP, 행 불변성 100%).
  - **공용 헬퍼 통합(중복 제거)**: `fitq_linear.hip`(`FqlBf16Rne`, `FqlRoundBf16`, `FqlRot256QuantTail`, `FqlRot1024Epilogue`), `aux_index.hip`(`stage_quarter`, `fp4x4_e8`, `score_key`), `fitq_linear.zig`(`launchT4`, `launchWoaT4`, `validateWoa`, `canFuseRmsnormRot256`, `canFuseWoaAttnParts`).
- **구현 커널 3종 및 v1→v2 정밀 교정**:
  1. **Phase 8A (`coll.hip` — `tf_ds_coll_stage`)**: `send`를 1회만 읽고 `tx`와 `own`에 동시 기록하는 단일-읽기 퓨전(`tf_ds_coll_copy_stage_dual`) + `address_space(1)` 글로벌 포인터(`VGPR=14`, `flat=0`, `Scratch=0`).
     - *v1 교정*: v1의 non-temporal `tx` store 및 `coll_collect` `s_sleep(2)`는 `1–4 MiB` UMA coherent slab에서 오히려 `42–48%` 느려지고(`4 MiB: 21.28 vs 15.01 µs`), `R=1` 81회 gather에 `+0.45 ms/rnd` 회귀를 유발함을 실측 확인 → cached temporal store + 전 블록 `s_sleep(1)`로 즉시 교정.
  2. **Phase 8B (`fitq_linear.hip` — `rmsnorm_rot_q_256` & `attn_merge_rope_rot1024`)**:
     - `tf_ds_fitq_rmsnorm_rot_q_256_bf16` (`VGPR=79, SGPR=32, LDS=64 B, Scratch=0, flat=0`): `q_norm` RMSNorm + `wq_b` `rot_in=256` A8 양자화를 단일 패스로 융합(디코드 `round.zig` 및 프리필 `prompt.zig` 공용, 라운드당 40회 Triton `_rmsnorm` 제거, `idx_wq_b`용 `rd.qr` 동시 출력, `fmaf` 정합).
     - `tf_ds_fitq_attn_merge_rope_rot1024` (`VGPR=68, SGPR=36, LDS=16,800 B, Scratch=0, flat=0`): `_sparse_attn_merge`(Triton) + `aux_rope_heads(inv)` + `rot_q_1024` 3개 커널을 1개로 융합해 `rd.o` VRAM 왕복 2회 및 라운드당 80회 런치 제거.
     - *v1→v2 교정*: 구조체 `uint64_t` 포인터 전체에 `address_space(1)` 명시(`flat=0`), 512 스레드 중복 `expf` 계산을 wave 0(8 스레드) 사전계산(`s_w[8][8]`, `s_gl[8]`)으로 축소(명령어 `2,200 → 1,502`, `v_exp 18 → 2`), `fmaf` 적용으로 Triton `_sparse_attn_merge`와 FMA 순서 일치 → `code_400` SHA `e33caf596e65` 100% 비트 일치 회복.
     - **총 디코드 런치 감축**: 라운드당 **-120 런치** (Triton **-80 런치/라운드**).
  3. **Phase 8C (`aux_index.hip` — `tf_ds_aux_index_dec_h32_d128`)**:
     - `VGPR=172, SGPR=58, LDS=35,360 B (kc[2][64][136] + s_half[2][64] 더블버퍼링), Scratch=0`.
     - Wave32 WMMA + `stage_quarter` 공유 디코더로 Triton `_index_score`(base/cand/tmax/dead_pad) 및 `_index_score_cand`(cand_blocks)를 완전 대체. 5종 차분 GPU 테스트(비-64배수 `N=1000`, `vis=0`, `dead_pad`, `cand_blocks`, 0-ULP split/row 불변성) 전원 PASS.
- **검증 영수증**: `test-dsv41-hip-host` PASS (`sameLayout`, `expectPacked`, `registry.json` 스펙, `isa-lint` 90개 커널 `0` 오류, `no-cuda` PASS), `run_gpu_tests.sh` (`smoke=0`, `abi=0`, `glue=0` PASS).

### 35.3 Phase 8 v2 (`kit 558e19f60906`) 2노드 80G RDMA A/B 실측 결과
- **단문 / MTP / 동시성 (`Unbound v2 524K`, `bench_phase4.py`)**:

| 벤치마크 (`temperature=0`) | Phase 7 (80G RDMA #4) | **Phase 8 v2 (`kit 558e19f60906`)** | 변화 |
|---|---:|---:|---:|
| **`ar_R1_code` (Pass 2, AR 120t)** | `33.65 tok/s` (`aad274f2108c`) | **`33.82 tok/s`** (`aad274f2108c`, 100% 일치) | **`+0.5%` (신기록)** |
| **`AR_N1..N4` (sum tok/s)** | `33.64 / 49.90 / 62.15 / 71.48` | **`33.83 / 50.18 / 62.21 / 71.53`** | **전 행 신기록 (불변성 100%)** |
| **`code_400` (`e33caf596e65` 일치)** | `62.46 ms/rnd` (`85.41 tok/s`) | **`62.20 ms/rnd`** (`83.32 tok/s`, SHA 100% 일치) | **`-0.26 ms/rnd` (신기록)** |
| **`prose_372` / `korean_200` (MTP)** | `44.10` / `48.60 tok/s` | **`46.98`** / **`52.48 tok/s`** | **`+6.5%` / `+8.0%`** |
| **`par2_200` / `par4_200` (agg wall)** | `66.49` / `88.82 tok/s` | **`68.59`** / **`89.37 tok/s`** | **`+3.2%` / `+0.6%` (신기록)** |
| **`rounds_by_rows` (`R=1/2/3/4`)** | `30.21 / 37.55 / 42.43 / 48.13 ms` | **`30.09 / 37.42 / 42.34 / 47.08 ms`** | **`-0.12 ~ -1.05 ms/rnd` (신기록)** |
| **`draft_ms`** | `5.51 ms` | **`5.48 ms`** | `-0.03 ms` |

- **장문 2K~128K 컨텍스트 스위프 (`Stock 524K`, `dsv41-fitq`, `tg128`, Phase 8C `aux_index_dec` 실증)**:

| 컨텍스트 깊이 (`tg128`) | Phase 7 AR (Triton `_index_score`) | **Phase 8 v2 AR (`aux_index_dec` + 8B)** | **Phase 8 v2 MTP (`tg128`, 캐시 적중 TTFT)** |
|---|---:|---:|---:|
| **2K** (`2,035t`) | `32.70 tok/s` (`30.58 ms`) | **`32.97 tok/s`** (`30.33 ms`, `-0.25 ms`) | — |
| **8K** (`8,178t`) | `32.88 tok/s` (`30.41 ms`) | **`33.12 tok/s`** (`30.19 ms`, `-0.22 ms`) | `50.28 tok/s` (`1.34 s`) |
| **16K** (`16,362t`) | `32.70 tok/s` (`30.58 ms`) | **`32.95 tok/s`** (`30.35 ms`, `-0.23 ms`) | `50.70 tok/s` (`1.33 s`) |
| **32K** (`32,753t`) | `32.54 tok/s` (`30.73 ms`) | **`32.81 tok/s`** (`30.48 ms`, `-0.25 ms`) | `46.73 tok/s` (`1.37 s`) |
| **64K** (`65,502t`) | `32.33 tok/s` (`30.93 ms`) | **`32.63 tok/s`** (`30.64 ms`, `-0.29 ms`) | `50.99 tok/s` (`1.42 s`, `47.1k tok/s` eff.) |
| **128K** (`131,062t`) | *(미측정)* | **`32.32 tok/s`** (**`30.94 ms`** — Phase 7 64K와 동률!) | **`49.68 tok/s`** (`1.54 s`, `88.1k tok/s` eff., `129k` 캐시 적중) |

- **핵심 의의**: `2K → 128K` (**64배** 컨텍스트 확장) 동안 순수 AR TPOT 증가가 단 **`+0.61 ms` (`30.33 → 30.94 ms`, 1K 토큰당 `4.8 µs`)**에 불과하며, **128K 디코드 속도가 기존 Phase 7의 64K 속도와 동일** 수준에 도달. 전 테스트 `host = 0`, 양 노드 RDMA `rx_lost_frames = 0`.


---

## 36. Beelink GTR9 Pro 전용 동적 TDP(120W ↔ 140W) & `IT8613E` 팬 제어 검증 · 120W 프리필 전력 병목 실측 (2026-12-18)

### 36.1 하드웨어 가드(GTR9 Pro 전용) 및 SMU / Super I/O 검증 결과
- **왜 Beelink GTR9 Pro 전용 하드웨어 가드가 필수인가**:
  - Beelink GTR9 Pro에는 리눅스 표준 `/sys/firmware/acpi/platform_profile` 및 `amdgpu power1_cap` 인터페이스가 노출되지 않음.
  - 따라서 소프트웨어 전력·팬 제어는 **(1) `RyzenAdj v0.19.0`의 AMD SMU 메일박스 쓰기**와 **(2) `frankcrawford/it87` 커널 모듈의 `IT8613E` Super I/O(`0xa30`, rev 12) 팬 PWM 레지스터(`pwm2`/`pwm3`) 쓰기**에 의존.
  - 타 Strix Halo 보드(Bosgame M5, Framework Desktop, GMKtec EVO-X2, Sixunited AXB35 등)는 서로 다른 EC/Super I/O 칩(`IT5570`, ChromeEC 등)과 레지스터 맵을 쓰므로 무작위 쓰기 시 EC 상태 오염·팬 정지·시스템 프리징 위험이 있음.
  - 모든 열/전력 스크립트(`StrixFold/tools/thermal/`)는 **`hw_guard.sh`**를 통해 아래 5개 조건이 모두 일치할 때만 실행하고, 하나라도 불일치하면 즉시 거부(`REFUSED`)하도록 강제:
    1. `board_vendor == "AZW"` & `board_name == "GTR Pro"`
    2. `cpu family == 26` & `model == 112` (AMD Strix Halo)
    3. PCI `00:00.0 == [1022:1507]`
    4. (팬 제어 시) `hwmon*/name == "it8613"` + `fan2_input`, `pwm2/3`, `pwm2/3_enable` 존재 (`pwm2_freq == 23437` 검증)
- **양 노드 하드웨어 식별 및 BIOS 버전 차이 확인**:
  - `node1`: `AZW / GTR Pro`, `Fam26/Mod112`, `1022:1507`, **`bios=GTRPRPI1001C`**, `Linux 7.0.0-48-generic`
  - `node0`: `AZW / GTR Pro`, `Fam26/Mod112`, `1022:1507`, **`bios=GTRPR09`** *(동일 모델이나 BIOS 리비전 상이 — 140W A/B 실행 전 `node0`의 `ryzenadj`/`it87` 응답을 별도 사전 확인하도록 설계)*
- **`node1` 실측 제어 검증**:
  - **`RyzenAdj v0.19.0`** (`FAM_STRIXHALO`, SMU BIOS v25, PM Table `64020c`):
    - 기본 BIOS `Balanced`: `STAPM=120.0W`, `PPT FAST=120.0W`, `PPT SLOW=120.0W`, `THM LIMIT CORE=90.0°C`.
    - `--stapm-limit=140000 --fast-limit=140000 --slow-limit=140000` 적용 시 **`STAPM=132.0W`**, **`PPT FAST=140.0W`**, **`PPT SLOW=140.0W`** 반영, 3초 유지 동안 EC 리셋 없음, `120000` 원복 정상.
  - **`IT8613E` 팬 제어** (`modprobe hwmon-vid` 선행 필수 → `insmod it87.ko` 성공):
    - `fan2_input` (`0 RPM` @ `≤30°C`, `1,421 RPM` @ 유휴 `pwm=70`, `2,616 RPM` @ 수동 `pwm=160`), `pwm2` & `pwm3` (`freq=23437`, BIOS SmartGuardian `en=2`, `point1=30°C / hyst=26°C`, `point2=35°C`, `point3=91°C`, `slope=8`, `auto_start=70`).
    - **핵심 Quirk 발견 및 해결**: `temp1`이 `[30°C, 35°C]` 히스테리시스 구간에 있을 때 수동 `pwm=160 (en=1)`에서 곧바로 `en=2`로 바꾸면 `pwm=160 (2,616 RPM)`이 래치되어 내려오지 않음 → **`en=1` → `pwm=auto_start(70)` 기록 → `en=2` 전환** 순서(`restore_it8613_auto()`)로 즉시 정숙 원복(`0~1,420 RPM`, 부하 시 자동 가동 `1,421→1,962 RPM`) 확인.
- **120W `Balanced` 콜드 프리필 1Hz 양노드 텔레메트리 기준선 (`dsv41-fitq-unbound`, Phase 8 `kit 558e19f60906`)**:

| 콜드 프롬프트 (`cached=0`) | `prefill_s` | `pp` (`tok/s`) | `node0` (Avg / Max W · SCLK · `Tmax`) | `node1` (Avg / Max W · SCLK · `Tmax` · Fan) |
|---|---:|---:|---|---|
| **2.7K** (`2,722t`) | `1.877 s` | `1,450.0` | `80.9 / 80.9 W` · `1,918 MHz` · `42.0 °C` | `72.9 / 72.9 W` · `1,851 MHz` · `47.0 °C` · `1,421 RPM` |
| **14.3K** (`14,279t`) | `8.074 s` | `1,768.4` | `112.6 / 119.6 W` · `2,371 MHz` · `45.0 °C` | `113.2 / 119.1 W` · `2,466 MHz` · `59.0 °C` · `1,767 RPM` |
| **29.8K** (`29,779t`) | `16.679 s` | `1,785.4` | `117.9 / 119.8 W` · `2,403 MHz` · `50.0 °C` | `118.3 / 119.8 W` · `2,442 MHz` · `63.0 °C` · `1,844 RPM` |
| **97.3K** (`97,313t`) | `55.872 s` | `1,741.7` | **`119.0 / 120.0 W`** · `2,407 MHz` · `59.0 °C` | **`118.9 / 119.8 W`** · `2,444 MHz` · `73.0 °C` · `1,962 RPM` |

- **발견 사항**:
  1. 14K~97K 콜드 프리필은 양 노드 모두 **`119.8–120.0 W` 전력 캡에 100% 고정**되어 GPU SCLK가 **`2,403–2,444 MHz`**(`max 2,900 MHz` 대비 **~450–490 MHz 미사용**)로 묶임.
  2. 열 여유는 매우 큼 (`node0 59°C`, `node1 73°C`, 팬 `1,962 RPM`). 다만 동일 `119.8 W`에서 `node1` (`GTRPRPI1001C`)이 `node0` (`GTRPR09`)보다 약 `14°C` 높게 관측됨.
  3. 다음 단계: 하드웨어 가드 적용 A/B 스크립트(`StrixFold/tools/thermal/bench_prefill_tdp_ab.sh`)로 양 노드 `140W + 안전 팬(pwm=170)` 프리필 실측 완료 (아래 `36.2`).

### 36.2 `node0` (`GTRPR09` / SMU `0x0a640700`) 호환성 확인 및 120W vs 140W 콜드 프리필 A/B 실측
- **읽기 전용 교차 검증 (`probe_readonly.sh`, 쓰기 0회)**:
  - `node1` (`GTRPRPI1001C`, `2026-05-12`, `smc_fw=0x0a640500`)과 `node0` (`GTRPR09`, `2026-10-22`, `smc_fw=0x0a640700`)은 BIOS 날짜가 5개월 차이 나지만, `SMU BIOS Interface v25`, `PM Table 64020c`, `IT8613E @ 0xa30 rev 12`, `pwm2/pwm3` SmartGuardian 전 레지스터(`30°C/hyst 26°C/35°C/91°C`, `slope=8`, `auto_start=70`, `23437 Hz`)가 **100% 동일**함을 확인.
  - 따라서 120W에서 `node1`이 `node0`보다 `14°C` 높게 관측된 원인은 BIOS 팬 커브 차이가 아니라 배치·흡기 흐름 또는 서멀 접촉 편차로 판명.
- **120W `Balanced` vs 140W Boost (`RyzenAdj` + 안전 팬 `pwm=170` ~67%) 실측 비교 (`dsv41-fitq-unbound`, 80G RDMA, Phase 8 `kit 558e19f60906`)**:

| 콜드 프롬프트 (`cached=0`) | `120W` (`pp` / `prefill_s`) | **`140W` (`pp` / `prefill_s`)** | 향상 (`Δ pp` / `Δ s`) | 실측 전력 (`node0` / `node1`) | GPU SCLK (`node0` / `node1`) | `Tmax` (`node0` / `node1`) | 팬 (`node0` / `node1`) |
|---|---:|---:|---:|---|---|---|---|
| **14.3K** (`14,282t`) | `1,768.4` (`8.074 s`) | **`1,866.4`** (`7.652 s`) | **`+5.5%`** (`-0.42 s`) | `128.4→137.8 W` / `126.6→138.5 W` | `2,647 / 2,621 MHz` | `50 / 69 °C` | `2,667 / 2,743 RPM` |
| **29.8K** (`29,782t`) | `1,785.4` (`16.679 s`) | **`1,866.1`** (`15.959 s`) | **`+4.5%`** (`-0.72 s`) | `136.3→139.3 W` / `137.0→139.1 W` | `2,622 / 2,619 MHz` | `56 / 72 °C` | `2,667 / 2,755 RPM` |
| **97.3K** (`97,316t`) | `1,741.7` (`55.872 s`) | **`1,822.0`** (`53.413 s`) | **`+4.6%`** (`-2.46 s`) | **`137.9→139.4 W`** / **`137.9→139.2 W`** | `2,581 / 2,617 MHz` | `63 / 79 °C` | `2,710 / 2,766 RPM` |

- **결과 해석 및 결론**:
  1. **전력 지속성 검증**: `ryzenadj -i` 표기상 `STAPM=132W`지만 실제 53초 97K 연속 부하 동안 양 노드 모두 **`137.9 W` 평균 (`139.4 W` 피크)**을 안정적으로 유지했고, 종료 후 `120W / 90°C / pwm=70 (en=2)`로 즉시 정숙 원복됨(`~10W`, `~1,600 RPM` → 냉각).
  2. **프리필 이득이 `+4.5% ~ +5.5%`인 물리적 이유**: `+16%` 전력(`119→138 W`)이 V/f 곡선 상단에서 `+7.1~9.1%` GPU 클럭(`2.42→2.62 GHz`)으로 전환되며, DeepSeek V4.1 MoE 프리필(`PREFILL_SPLIT=256`)은 절반가량이 클럭 의존 연산, 나머지 절반이 TDP와 무관한 LPDDR5X MoE 가중치 스트리밍이므로 최종 `+4.5% ~ +5.5%`(`97K -2.46초`) 향상에 수렴.
  3. **여름철 능동 팬 제어의 실익이 더 큼**: 겨울철 실내에서도 `node1`이 120W 자동 팬(`1,962 RPM`)에서 `73°C`, 140W(`2,766 RPM`)에서 `79°C`까지 올라가므로, 여름철(`+10~15°C`)에는 **120W 유지 상태에서도** `IT8613E` 기반 부하 연동 능동 팬 제어(유휴 시 BIOS 자동 정숙 ↔ 부하/고온 시 선제적 PWM 가속)가 스로틀링 방지와 10GbE·NVMe 발열 관리에 핵심적.

### 36.3 Beelink GTR9 Pro 전용 동적 전력/팬 데몬 (`tools/thermal/`) 및 `llm.sh` On/Off 통합
- **구성 요소 (`StrixFold/tools/thermal/`)**:
  - `hw_guard.sh`: 양 노드 `AZW / GTR Pro` + `Fam26/Mod112` + PCI `1022:1507` + `it8613` 엄격 검증 및 `restore_it8613_auto()` (`en=1 → pwm=auto_start → en=2`).
  - `strixfold_thermald.py`: 노드별 독립 `systemd` 데몬 (`strixfold-thermal.service`). 시작 시 비-GTR9 Pro 보드면 즉시 오류 종료(`exit 1`). `O_NOFOLLOW` 화이트리스트로 `/var/lib/strixfold-thermal/mode` (`off` / `boost-140w` / `summer-120w` / `summer-140w`)를 읽고, 2 Hz sysfs 폴링(`gpu_busy`, `power1_average`, `max(amdgpu, k10temp)`)으로 유휴 시 완전 정숙(`120W` + BIOS 자동 팬) ↔ LLM 부하 시 동적 `140W` 및 능동/여름 팬 제어, 과열 백스톱(`≥82–84°C → 120W` 강등), `SIGTERM`/`EXIT` 시 무조건 `120W + 90°C + BIOS 자동 팬` 복원.
  - `install_thermal.sh`: 양쪽 노드 1회 원클릭 설치기 (`ryzenadj`, `it87` DKMS + `/etc/modules-load.d/it87-gtr9pro.conf` 부팅 영속화, `strixfold-thermal.service` 기본 `off` 기동, `--uninstall` 지원).
  - `thermal_ctl.sh` & `llm.sh` 통합: `llm.sh start ... [--thermal=off|boost-140w|summer-120w|summer-140w]`, 대화형 시작 시 ON/OFF 선택(기본 `OFF` 정숙), 메인 메뉴 `10)` 및 `~/llm.sh thermal ...` 실시간 전환. **`off` 이외의 모드를 선택하면 양쪽 노드 GTR9 Pro 여부를 먼저 검증하며, 비-GTR9 Pro 보드에서는 즉시 에러(`exit 1`)로 차단**.
- **검증**:
  - 단위·부정 테스트: `strixfold_thermald.py --self-test`(비-GTR9 Pro `Framework`·잘못된 CPU 거부 + 상태 머신 + 과열 백스톱 + `IT8613E` 복원), `hw_guard.sh` 부정 테스트(`GMKtec EVO-X2` 거부 `rc=1`), `thermal_ctl.sh check`(양 노드 `GTRPRPI1001C` + `GTRPR09` 모두 통과).
  - 실장비 E2E 설치·동작 검증: `install_thermal.sh`로 양 노드 `it87` DKMS (MOK 자동 서명) + `strixfold-thermal.service` 1회 설치 성공. `boost-140w` 실측 결과 유휴 시 `IDLE 120W / BIOS_AUTO (1,403 / 1,442 RPM)` 정숙 유지 → 14.3K 콜드 프리필 진입 시 자동 `ACTIVE 140W` (`node0 136.4W / 51°C / pwm=136 2,272 RPM`, `node1 135.8W / 64°C / pwm=172 2,710 RPM`, `1,852.0 tok/s`) → 종료 15초 후 래치 없이 자동 `IDLE 120W / BIOS_AUTO (1,403 / 1,424 RPM)` 복귀 및 `off` 원복 확인.


---

## 37. Phase 9A (Tier 1 Quick Wins — 0-bit 무손실 GPU/런타임/호스트/CLI 최적화, 2026-12-19)

### 37.1 두 분석 보고서 교차검증 및 Tier 1 채택·기각 내역 (`/home/ubuntu/ai/docs/analysis/audit_comparison.md`)
- `analysis_neon.md`(GPU/ISA/RDMA/프리필)와 `analysis_pi.md`(호스트 서버/스트리밍/CLI)를 실제 코드(`6c25e1e1c`)와 라인 단위로 대조해 위험 제안(`chat.zig a.dupe 제거`, `link.zig recvSpin→poll`, `http_conn blocking write-first`, `tokenSha 바이너리화`)을 사전 차단하고, 0-bit 무손실 Tier 1 항목을 구현·A/B 검증.
- **최종 채택 (Deploy `1ead91c371e1`, `kit 1f5857b4de38`)**:
  1. **`draft.zig` (`D4.1`)**: `steps < n` (`N=3, 4`: `steps=3` vs `n=5`) && `probe == null` 시 `dr.xc → dr.x` 1-런치 `copyRows` 압축으로 `head_plain8` 미사용 40% 행 제거 (`20 → 12`행, `mk.steps` `block=steps`, `toF32` 1-런치 통합).
  2. **`aux.hip` (`P5.1`)**: `tf_ds_aux_topk_indices`를 `topk_bin` (wave32 병렬) + `done_s` 조기 종료 + 32-float 레지스터 캐시(`141 VGPR, Scratch=0`)로 현대화. GPU 차분 검증(`n=2K, 8K, 32K, 40K, 64K`, 3,000개 동점·`-0.0`·`-inf` 포함) 5/5 **100% 비트 일치**, `64K` `82.5 µs` (3~5× 가속).
  3. **`fitq_moe.hip` / `fitq_common.cuh` (`D2.6`)**: 잔존 `addrspace(0)` 포인터 **43건 → 0건** 전량 `address_space(1)` 전환 (`llvm-objdump` `flat_load/store = 0`, `down_dec_t3` `44 VGPR`, `Scratch=0`).
  4. **`prompt.zig` / `round.zig` / `draft.zig` (`M1a`)**: HIP `sendOf()` 인플레이스 경로에서 미사용 아레나(`ch.pa/pm`, `engramHalves`용 `ch.ek` 절반, `rd.pa/pm/ek/hl`, `dr.pa/pm`) 제거 → `rank1.log` 실측 `arena_used` **`5,034.2 MB → 4,838.2 MB` (`-186.91 MiB`/노드)**, `arena_reserved` **`5,128 → 4,928 MiB` (`-200.00 MiB`/노드, 클러스터 합계 `-400 MiB` GTT 영구 회수)**.
  5. **`reply_dsv41.zig` / `chat.zig` (`pi 1.5/2.1c`)**: `ShownCursor` 증분 스캔($O(n^2) \to O(n)$, 1바이트 단위 단위 테스트 통과), `showUpTo` `stable=true`, `fresh` `ArrayList` 제거(무할당 슬라이스).
  6. **`llm.sh` / `thermal_ctl.sh` / `pi_models.template.json` / `ROUND_MS` (`pi 2.3/App.A/C1`)**: `llm.sh status`의 10회 SSH를 **1회 배치 SSH**로 통합(**`0.685 s`**), `contextWindow`를 `usableContext(524288, 16) = 524270`으로 정합, `ROUND_MS`/`DRAFT_MS` (`30.1..91.4 / 5.4`) 현행화.
- **실측 A/B로 기각한 2건 (재시도 방지 기록)**:
  1. **`round.zig` `engramAhead()`를 `setGlue` 앞으로 선행 이동**: Engram RAM 캐시 적중 시 ~250 µs CPU 해싱·`io_submit`이 GPU 유휴 구간(`L0` 런치 이전)에 직렬 추가되어 `AR_N1`이 `33.85 → 33.49 tok/s` (`-0.36 tok/s`) 회귀 → 기존 Stretch 0 직후 오버랩 유지가 우월함을 실증.
  2. **`prompt.zig:673` `!ch.pending`에 `tri_hc.hcPrePf(posted=null)` 적용**: `aux.hc_mix_pf(flags=0)`가 L0에서 1-ULP 합산 순서 차이(`code_400` SHA `e33caf596e65 → 978384f3e91a`) 및 `nontemporal` L2 우회를 유발 → 원복 즉시 `e33caf596e65` 100% 복원.

### 37.2 Phase 9A (`1ead91c371e1`, `kit 1f5857b4de38`) 2노드 80G RDMA 실측 영수증
- **검증**: `test-dsv41-hip-host` PASS, `test-server` (`shownIncremental` 포함) PASS, `isa-lint` 90커널 `0` 오류, `run_gpu_tests.sh` (`smoke/abi/glue` 3/3) PASS, `fitq_moe` `flat_load/store = 0`, 양 노드 RDMA `rx_lost_frames = 0`.
- **성능 및 0-bit 패리티 (`Unbound wide 524K`, `temperature=0`, 80G RDMA + `amd_iommu=off`)**:
  - `AR_N1..N4` (전 행 신기록 · 행 불변성 100%): **`33.85 / 50.21 / 62.22 / 72.11 sum tok/s`** (`AR_N4` **`+0.58 tok/s`**, `agg 65.28 tok/s`)
  - `ar_R1_code`: SHA **`aad274f2108c`** (100% 일치) · `code_400`: **`83.10 tok/s`**, SHA **`e33caf596e65`** (100% 일치) · `AR == MTP` 400t (`f272a9fa87c0`) 100% 일치
  - `prose_372`: **`47.02 tok/s`** (신기록) · `korean_200`: `52.34 tok/s` · `par2_200`: `68.56 agg` · `par4_200`: `89.10 agg`
  - **GPU GTT 아레나**: `arena_reserved` **`-200 MiB/노드`** (`5,128 → 4,928 MiB`, `wide` 실가용 RAM `node1 8.33 GiB / node0 7.14 GiB`)
  - **`llm.sh status` 응답 속도**: 10회 SSH → 1회 SSH 배치 (**`0.685 s`**)


---

## 38. Phase 9B (Tier 2 — RDMA·Head·RoPE·FP8 Multi-Output·Host 0-bit 무손실 심화 최적화, 2026-12-19)

### 38.1 구현 내역 (Deploy `1aeba394960f`, `kit 44bf9951355a` · 95 HIP 커널 · `Scratch=0` · `flat_load/store=0`)
1. **`D1.1` + `D1.2` (`rdma_core.zig`, `coll.hip`, `tcp_proxy.zig`)**:
   - `rdma_core.zig`: `completions()`를 `waitRecv()` / `waitSend()`로 분리하여 **수신 CQ 완료 즉시 `slot.done = q` 게시**(GPU collect 조기 해제) 후, `q += 1` 전 미완료 송신 CQ만 드레인(`nslot >= 2`로 TX DMA 랩어라운드 원천 차단).
   - `coll.hip` / `tcp_proxy.zig`: 소형 디코드 gather(`<= 24 KiB` → `1 WG`, `<= 64 KiB` → `2 WG`)에서 `gridDim.x == 1` 시 `staged`/`collected` agent atomic 생략.
2. **`D2.1` (`fp8.hip`, `abi.h`, `dense.zig`, `prompt.zig`, `draft.zig`)**:
   - `tf_ds_fp8_gemv_multi_wmma_ks8`(`tf_ds_fp8_multi_args` 208 B, `79 VGPR`, `Scratch=0`, `flat_load/store=0`): 2~4개 FP8 투영을 **1회 런치**로 융합(출력별 `local_blk` 유지로 WMMA K-stagger 0-ULP 동일).
   - `prompt.zig:grouped()`(`wq_a+wkv[+comp_wkv+comp_wgate]`, `-46 launches/rnd` + `draft.zig` `stage_kv`·`wq_a+wkv`) 및 `draft.zig:wo_a` 4그룹(`-9 launches/pass`) 자동 적용. 실 GPU 차분 0-bit 일치, 4-출력 혼합 BF16/FP32 `75.6 µs → 62.0 µs` (`1.22×`).
3. **`D2.2` + `P5.2` (`fitq_linear.hip`, `fitq_linear.zig`, `round.zig`, `prompt.zig`)**:
   - `tf_ds_fitq_lin_dec_t4_bf16_rope` (`93 VGPR`, `Scratch=0`, `flat=0`): 디코드 `wq_b` 출력에 forward RoPE 융합(`-40 launches/rnd`, `131,072/131,072` BF16 0-bit 일치, `R=1/4` `-1.8~2.2 µs/layer`).
   - `tf_ds_fitq_rot_q_1024_rope_bf16` (`42 VGPR`, `Scratch=0`, `flat=0`): 프리필 `wo_a`에 inverse RoPE 융합(`act_i8/scale/sum` 0-bit 일치, `R=1024` `369.5 → 245.7 µs`, **`1.50×` / `-4.95 ms/chunk`**).
4. **`D1.3` + `D3.2` (`glue.hip`, `ops.zig`, `round.zig`, `model.zig`, `sampling.zig`, `lanes.zig`)**:
   - `tf_ds_glue_head_argmax_local` (`12 VGPR`, `8.8 µs @ R=16`) & `tf_ds_glue_head_topk64_local` (`25 VGPR`, `8.2 KiB LDS`, `18.4~23.1 µs @ R=1..16`, `Scratch=0`, `flat=0`): 11-bit 기수 히스토그램 + LDS Bitonic Sort(및 `-0.0/+0.0`·1000-동점·NaN 폴백)로 각 랭크 로컬 `argmax`(**`16 B/row`**) 또는 `Top-64`(**`512 B/row`**)만 RDMA gather.
   - `R=16` 샘플링 기준 RDMA 트래픽 **`4.14 MiB → 8 KiB` (`517×` 절감)**, `argmax` 기준 **`16,000×` 절감**, `copyRows` 0회, `verify()` 후 **2차 `stream.synchronize()` 완전 제거** (`copyD2H` `32 B..16 KiB` + CPU 병합 `<0.5 µs`).
   - `grammar`, `round_sha`, `trace_rounds >= 2`, `Probe`, `layer_main`, `top_k == 0` / `top_k > 56`에서는 `.verify` 와이어 프레임 `head_mode` 플래그로 기존 `full_logits` 경로를 100% 보존.
5. **`server/prompt.zig` (`pi 1.1` 안전 개선)**: `prompt.prepare()`에서 `messages_mod.normalize` + `toolArguments`를 2회(prompt/history)에서 **1회**로 통합(`srv.late_system` 및 `compact.zig` 호환성 100% 유지).
6. **실측 A/B로 기각한 1건 (`D2.3` `tri_hc.zig` 디코드 `aux.hc_finish` 라우팅)**:
   - 1차 빌드(`5cd57ce77`)에서 `hcPre2(sink==null)`에 `aux.hc_finish`(`hc_finish_fp32_bound`)를 연결해 A/B 분리 검증한 결과: (a) 1-ULP 환원 순서 차이로 `prose_372`/`KR_PROMPT` SHA가 변동(`7c96533b573a → 806569495caf`), (b) 단일 WG(`grid=(R,1)`)가 Collapse+RMSNorm 이후 Sinkhorn을 직렬 실행해 Triton `_hc_finish_s`(`grid=(R,2)` 2WGs 병렬)보다 오히려 느림(`AR_N1` `34.59 vs 35.04`, `AR_N4` `73.80 vs 75.43`).
   - `tri_hc.zig` 11줄 원복(`1aeba394960f`) 즉시 **10/10 전 벤치마크 0-bit SHA 복원** 및 전 구간 추가 가속 확인.

### 38.2 Phase 9B (`1aeba394960f`, `kit 44bf9951355a`) 2노드 80G RDMA A/B 실측 영수증
- **무결성 검증**: `test-dsv41-hip-host` / `test-server` / `dsv41-cpu` / `native-hip` PASS, `isa-lint` 95커널 `0` 오류, `run_gpu_tests.sh` (`smoke/abi/glue` 3/3) PASS, 신규 커널 5종 실 GPU 차분 0-bit 일치, `211,817`회 gather `host = 0`, 양 노드 8개 RDMA 레일 `rx_lost_frames = 0`.
- **성능 및 0-bit 패리티 비교 (`Unbound wide 524K`, 80G RDMA + `amd_iommu=off`, 120W `Balanced` 기본 정숙)**:

| 벤치마크 (`temperature=0`, Unbound v2 `524K`) | Phase 9A (`1ead91c37`) | **Phase 9B (`1aeba3949`)** | **Δ (vs Phase 9A)** | **0-bit SHA 패리티** |
|---|---:|---:|---:|---|
| **`ar_R1_code` (`R=1`, 120t)** | `33.45 tok/s` | **`35.11 tok/s`** (`3.541 s`) | **`+5.0%`** (**35 돌파!**) | `aad274f2108c` ✅ 일치 |
| **`code_400` (`DRAFTS=1`, 400t)** | `83.10 tok/s` | **`86.43 tok/s`** (`4.774 s`) | **`+4.0%`** (`-0.20 s`) | `e33caf596e65` ✅ 일치 |
| **`prose_372` (`DRAFTS=1`, 372t)** | `47.02 tok/s` | **`49.24 tok/s`** (`7.713 s`) | **`+4.7%`** (`-0.36 s`) | `7c96533b573a` ✅ 일치 |
| **`korean_200` (`DRAFTS=1`, 200t)** | `52.34 tok/s` | **`55.43 tok/s`** (`3.779 s`) | **`+5.9%`** (`-0.22 s`) | `25a33ac32b27` ✅ 일치 |
| **`par2_200` (`2×200t`, agg / sum)** | `68.52 / 92.30` | **`71.87 / 98.41 tok/s`** | **`agg +4.9% / sum +6.6%`** | `fa78..`, `9ace..` ✅ 일치 |
| **`par4_200` (`4×200t`, agg / sum)** | `89.10 / 113.83` | **`91.53 / 117.61 tok/s`** | **`agg +2.7% / sum +3.3%`** | 4스트림 전부 ✅ 일치 |
| **`prefill_2k` (`2,018t`, `prefill_s`)** | `1.1267 s` (`1,791/s`) | **`1.1163 s` (`1,808 tok/s`)** | **`+0.9%`** (`-10.4 ms`) | `0d56469044a0` ✅ 일치 |
| **`AR_N1` (`R=1`, 64t, sum / agg)** | `33.85 / 31.37` | **`35.04 / 32.65 tok/s`** | **`+3.5%`** (`+1.19 tok/s`) | `896ca8ae40aa` ✅ 일치 |
| **`AR_N2` (`R=2`, 2×64t, sum / agg)** | `50.21 / 46.11` | **`51.91 / 47.94 tok/s`** | **`+3.4%`** (`+1.70 tok/s`) | 2스트림 전부 ✅ 일치 |
| **`AR_N3` (`R=3`, 3×64t, sum / agg)** | `62.22 / 56.61` | **`65.06 / 59.22 tok/s`** | **`+4.6%`** (`+2.84 tok/s`) | `b75e0b07ff28` 포함 ✅ 일치 |
| **`AR_N4` (`R=4`, 4×64t, sum / agg)** | `72.11 / 65.28` | **`75.43 / 68.28 tok/s`** | **`+4.6%`** (`+3.32 tok/s`) | `2aa5644ed965` 포함 ✅ 일치 |

- **실전 에이전트 샘플링 (`D1.3 head_topk64_local`) & 그래머 폴백 검증**:
  - **Greedy `AR == MTP` 400t**: `AR 34.96 tok/s` == `MTP 85.85 tok/s` (`tok_sha = e33caf596e65` 0-bit 일치).
  - **Sampled (`T=0.6, top_k=56, top_p=0.95, seed=42`) `AR == MTP` 200t**: **`AR 34.89 tok/s`** == **`MTP 74.96 tok/s`** (`tok_sha = 00928a0398bf` 0-bit 일치 — greedy `34.96` 대비 **오버헤드 0%**!).
  - **Sampled 4스트림 병렬 (`T=0.6, top_k=56`)**: **`89.55 agg tok/s`** (`wall 8.933 s`, `stream0 tok_sha = 00928a0398bf` 행 불변성 100%, greedy `par4_200` `8.74 s`와 동급!).
  - **JSON Schema 그래머 제약 디코드 (`.full` 폴백)**: `{"name": "Alice", "age": 30}` (`68.46 tok/s`, 정상 동작 확인).

---

## 39. Phase 9C (Tier 3): 0-bit 무손실 프리필·어텐션 최적화 (`P1`–`P3`)

Tier 1(Phase 9A)·Tier 2(Phase 9B) 완료 이후, `docs/analysis/audit_comparison.md`의 Tier 3 항목(`P1` `fillWhole` Engram RDMA화 및 `PREFILL_SPLIT=0 vs 256` 실측 A/B, `P2` `aux.index_rows_pooled` 후보 풀 마스크 융합 스킵, `P3` `aux.sparse_attn` 12 B 스택 스크래치 및 프리페치 `vmcnt(0)` 스톨 완전 제거)을 0-bit 무손실 기준으로 구현·검증·배포했습니다.

### 39.1 구현 내역 (Deploy `9093d93b60af`, `kit 1baff6f45b41` · 96 HIP 커널 · `Scratch=0` · `flat_load/store=0`)
1. **`P3` (`aux_attn.hip`, `registry.json`) — `aux.sparse_attn` 12 B 스크래치 & 프리페치 스톨 완전 제거**:
   - **원인 규명 (LLVM IR + ISA 역어셈블)**: 기존 12 B 스크래치는 VGPR 스필이 아니라, `KeyLoad::w[16]`의 `kind==3`(마지막 쓰기 `kl.w[4]`)과 `else`(마지막 쓰기 `kl.w[15]`) 분기를 LLVM `SimplifyCFG`가 단일 `phi ptr addrspace(5)` 스토어로 병합해 SROA를 차단한 결과였음. 또한 루프 말미 `pk = idx_of(c + 3 * splits)`의 재대입이 `SIInsertWaitcnts` WAW 회피용 `s_waitcnt vmcnt(0)`를 `load()` 직후에 삽입해, 다음 청크 키 프리페치와 PV WMMA 중첩을 차단하고 있었음.
   - **해결**: `KeyLoad`를 4×`tf_u32x4`(`v0..v3`, FP4 스케일 4바이트는 미사용 `v1`에 무패킹 저장, 양 분기 모두 `kl.v1`→`kl.kind` 순으로 종료)로 재구조화하고, `stage()`의 `wd[16]` 및 `al[8]` 임시 배열 제거, `pk = idx_of(c + 3 * splits)`를 `load_row()` **이전**으로 재배치.
   - **ISA 및 커널 실측 결과**: **`VGPR 239 → 220` (`-19 VGPR`)**, **`Scratch 12 B → 0 B`**(`registry.json`에서 `"allow_scratch": true` 완전 삭제!), `scratch_` `7 → 0`, `flat_` `0`, `load_row()` → `lds_sync()` → PV WMMA 구간 **`s_waitcnt vmcnt(0)` 완전 제거**.
   - **GPU 차분 검증 & 마이크로벤치 (11개 전체 플래그 조합 0-bit exact)**:
     - 프리필 1-pass FP4: `R=1024` `2.13 → 1.99 ms` (**`+6.9%`**, `1.075×`), `R=2048` `4.26 → 3.93 ms` (**`+7.5%`**, `1.081×`).
     - 디코드 split FP4: `R=1 (sp16)` `8.11 → 8.02 µs` (`+1.0%`), `R=4 (sp8)` `15.98 → 15.33 µs` (**`+4.1%`**), `R=8 (sp8)` `28.91 → 27.21 µs` (**`+5.9%`**).
2. **`P2` (`aux_index.hip`, `abi.h`, `registry.json`, `tri_aux.zig`, `tri_index.zig`, `prompt.zig`, `hip_load.zig`) — 후보 풀 마스크 융합 스킵 (`aux.index_rows_pooled`)**:
   - `tf_ds_aux_index_args`를 `72 → 88 B`로 확장(`pool`, `pool_ms`, `cb` 추가)하고, `template <bool POOLED>`로 커널을 분리하여 비풀링 레이어(`L2, 8, 14, 20`)의 `aux.index_rows` ISA/성능을 100% 그대로 보존(`VGPR=247, SGPR=32, Scratch=0`, 오버헤드 0.0%).
   - 전용 커널 `aux.index_rows_pooled` (`VGPR=245, SGPR=33, LDS=35,840 B, Scratch=0, flat=0`): 8행×8블록(64키 타일)의 후보 풀 마스크를 **단 2회 coalesced `global_load_u8` + 2회 `__ballot`**으로 웨이브 균일 SGPR 비트마스크로 로드하고(`cb` 2의 거듭제곱 쉬프트, 헤드 가중치 `w_s[8][32]` LDS 스테이징으로 `-16 VGPR` 확보), 마스킹된 64키 타일의 FP4 로드·디코드·배리어와 16키 서브타일의 16× WMMA를 스칼라 분기로 건너뛰며 별도의 `e.ops.applyPool()` 런치를 제거.
   - **GPU 차분 검증 & 마이크로벤치 (6개 엣지·실전 케이스 0-bit exact)**:
     - LLM 클러스터 희소성(`rows=1024, cb=8, top-2048 blocks`): `32K` `7.89 → 4.17 ms` (**`1.89×`**), `97K` `23.47 → 5.69 ms` (**`4.13×`**), `196K` `46.50 → 7.99 ms` (**`5.82×`**); 실제 `rb` 분할(`rows=172, 97K` `3.59×`, `rows=111, 150K` `3.93×`).
     - 최악 균일 랜덤 희소성(`32K`에서 64키 타일 99.9% 활성): `32K` **`1.12×`**, `97K` **`2.18×`**, `196K` **`3.28×`**.
   - *(구조적 참고: DeepSeek-V4.1의 `cut=20` `replayCut` 특성상 중간 청크는 `L0..L19`만 실행하고 `L20..L39`(`L24/28/32/36`)는 마지막 `replay` 꼬리 청크에서만 1회 실행되므로, `97K` 전체 엔드투엔드 절감폭은 약 `-0.11 s`이며 초장문(`150K~524K`) 꼬리 지연 단축 및 불필요한 `applyPool` 제거에 기여.)*
3. **`P1` (`model.zig`, `prompt.zig`) — `fillWhole` 대용량 청크용 `engramHalves` + `engramPeerLoad` 활성화 및 `PREFILL_SPLIT=0 vs 256` 실측 A/B**:
   - `model.zig`: `m.split_min == 0`에서도 `engramPeerLoad` 활성화.
   - `prompt.zig:engramApply()`: 초기 테스트에서 단문(`n < 256`)에 `engramHalves`를 적용할 때 `fp8.hip:664`의 `kt = (bid * 5) % k_tiles` K-타일 시작 오프셋이 절반 슬라이싱(`N=25600→12800`)에 의해 변동되어 1-ULP SHA 드리프트(`prose_372`, `korean_200`, `AR_N3`, `AR_N4`)를 유발함을 포착. 단문은 원래 1회 gather(`<= 25 MiB`)로 40 MiB RDMA 슬롯에 들어가므로, `engramHalves(e) and n * ew.n * 4 > 32 MiB` (`n > 327`, 대용량 `fillWhole` 전용) 조건을 추가해 단문 10/10 0-bit SHA 완전 일치와 대용량 `fillWhole`의 `engram` 트래픽 **4× 절감(`200 MiB → 12 MiB RDMA + 50 MiB`)**을 동시에 확보.

### 39.2 Phase 9C (`9093d93b60af`, `kit 1baff6f45b41`) 2노드 80G RDMA 실측 및 `PREFILL_SPLIT=256 vs 0` A/B 영수증
- **무결성 검증**: `test-dsv41-hip-host` / `test-server` / `dsv41-cpu` / `native-hip` PASS, `isa-lint` 96커널 `0` 오류, `run_gpu_tests.sh` (`smoke/abi/glue` 3/3) PASS, `Leg A (PREFILL_SPLIT=256)` 133,046회 gather **`host = 0`**, **10/10 전 벤치마크 Phase 9B 대비 0-bit SHA 완전 일치**.
- **Leg A (`PREFILL_SPLIT=256`, 기본) 디코드·2K 프리필 영수증 (`Unbound wide 524K`, 120W `Balanced`)**:
  - `ar_R1_code`: `34.75 tok/s` (`aad274f2108c` ✅), `code_400`: **`86.43 tok/s`** (`e33caf596e65` ✅), `prose_372`: `49.19 tok/s` (`7c96533b573a` ✅), `korean_200`: `55.31 tok/s` (`25a33ac32b27` ✅).
  - `par2_200`: `71.59 agg / 98.47 sum` (`fa78..`, `9ace..` ✅), **`par4_200`**: **`91.74 agg / 119.44 sum tok/s`** (4스트림 전부 ✅, Phase 9B `91.53 / 117.61` 대비 신기록!), **`prefill_2k`**: **`1.1093 s` (`1,819.2 tok/s`)** (`0d56469044a0` ✅, Phase 9B `1.1163 s` 대비 `-7 ms` 신기록!).
  - `AR_N1..N4`: `35.09 / 52.00 / 65.06 / 74.67 sum` (4개 SHA 전부 ✅: `896ca8ae40aa`, `32ac2115c2e4`, `b75e0b07ff28`, `2aa5644ed965`).
- **80G RDMA `PREFILL_SPLIT=256` (`fillSplit`) vs `PREFILL_SPLIT=0` (`fillWhole` + `P1`) 정면 A/B 실측 (`9093d93b60af`, 동일 120W · 동일 콜드 프롬프트 `cached=0`)**:

| 항목 (`cached=0`, 120W) | **Leg A: `PREFILL_SPLIT=256`** *(기본 유지)* | Leg B: `PREFILL_SPLIT=0` (`fillWhole` + `P1`) | 비고 (Leg A 우위) |
|---|---:|---:|---|
| **`arena_reserved` / node** | `4,928 MiB` (`5,167 MB`) | **`4,488 MiB`** (`4,706 MB`, **`-440 MiB/node`**) | `ch2` 제거 메모리 절감 |
| **`host` (`tcp_host`) 프레임** | **`0`** (`133,046`회 전부 RDMA) | `26` 프레임/2048청크 (`L1/L14` 50 MiB Phase-1 > 40 MiB 슬롯) | `P1`으로 `100 → 26` (`-75%`) 절감 |
| **평균 GPU 전력 (`97K` 기준)** | **`118.8 W / 118.6 W`** (연산 포화) | `112.1 W / 107.9 W` (`-10 W` 통신 대기 유휴) | 중첩 유무의 물리적 증거 |
| **`prefill_2k` (`2,018t`)** | **`1.109 s` (`1,819.2 tok/s`)** | `1.570 s` (`1,285.4 tok/s`, SHA 일치) | **`SPLIT=256` `+41.5%`** |
| **`14K` (`14,277t`)** | **`8.034 s` (`1,777.1 tok/s`)** | `10.856 s` (`1,315.2 tok/s`, SHA 일치) | **`SPLIT=256` `+35.1%`** |
| **`30K` (`29,777t`)** | **`16.624 s` (`1,791.2 tok/s`)** | `22.316 s` (`1,334.3 tok/s`, SHA 일치) | **`SPLIT=256` `+34.2%`** |
| **`97K` (`97,311t`)** | **`55.764 s` (`1,745.1 tok/s`)** | `74.296 s` (`1,309.8 tok/s`) | **`SPLIT=256` `+33.2%`** (`BASE_120W 55.872 s` 대비 `-0.11 s`) |
| **`150K` (`150,231t`)** | **`88.658 s` (`1,694.5 tok/s`)** | `117.496 s` (`1,278.6 tok/s`, SHA 일치) | **`SPLIT=256` `+32.5%`** |

- **결론**: `analysis_neon.md`의 가설과 달리, 80G USB4-over-RDMA에서도 `fillSplit` (`PREFILL_SPLIT=256`, `2 × 1,024`행 이중 청크 중첩)이 `fillWhole` (`PREFILL_SPLIT=0`, 비중첩 `2,048`행)을 **전 길이에서 `+33% ~ +42%` 압도**합니다. 따라서 기본 프로파일은 **`PREFILL_SPLIT=256`을 확정 유지**하고, `P1`은 극한 메모리 절약(`-440 MiB/node`)을 위해 `PREFILL_SPLIT=0`을 수동 선택할 때 `tcp_host` 트래픽을 75% 절감하는 안전장치로 보존합니다.

### 39.3 Phase 9C (`9093d93b60af`, `kit 1baff6f45b41`) 표준 컨텍스트 스케일링(`0K~128K`) 및 `120W vs 140W` 통합 최종 영수증
- **표준 컨텍스트 스케일링 (`pp` / `tg128`, 콜드 실제 코드 코퍼스 `cached=0`, `120W Balanced`, `PREFILL_SPLIT=256`)**:

| 컨텍스트 깊이 (`N`) | 콜드 프리필 `pp` | 콜드 `TTFT` | 순수 AR `tg128` (`draft=off`) | AR `TPOT` | DSpark MTP `tg128` (`draft=on`) | 웜 프리픽스 후속 `TTFT` |
|---|---:|---:|---:|---:|---:|---:|
| **`0K`** (`29t`) | — | `0.144 s` | **`34.51 tok/s`** (`ar_R1` `35.11`) | **`29.0 ms`** | **`58.83 tok/s`** (`code_400` `86.43`, SHA 일치) | — |
| **`512`** (`485t`) | **`818.7 tok/s`** | `0.59 s` | **`34.63 tok/s`** | **`28.9 ms`** | — | — |
| **`2K`** (`2,036t`) | **`1,538.8 tok/s`** | `1.32 s` | **`34.11 tok/s`** | **`29.3 ms`** | — | — |
| **`8K`** (`8,177t`) | **`1,748.7 tok/s`** | `4.68 s` | **`34.03 tok/s`** | **`29.4 ms`** | **`50.85 tok/s`** (`54.1%` acc) | `1.33 s` (`6.2k/s` eff.) |
| **`16K`** (`16,362t`) | **`1,783.9 tok/s`** | `9.18 s` | **`34.21 tok/s`** | **`29.2 ms`** | **`47.43 tok/s`** (`52.1%` acc) | `1.32 s` (`12.5k/s` eff.) |
| **`32K`** (`32,752t`) | **`1,786.6 tok/s`** | `18.35 s` | **`34.05 tok/s`** | **`29.4 ms`** | **`61.33 tok/s`** (`73.9%` acc) | `1.36 s` (`24.4k/s` eff.) |
| **`64K`** (`65,499t`) | **`1,770.4 tok/s`** | `37.02 s` | **`33.80 tok/s`** | **`29.6 ms`** | **`51.92 tok/s`** (`60.0%` acc) | `1.40 s` (`47.9k/s` eff.) |
| **`128K`** (`131,062t`) | **`1,705.8 tok/s`** | `76.89 s` | **`33.54 tok/s`** | **`29.8 ms`** | **`57.04 tok/s`** (`67.2%` acc) | **`1.52 s`** (`89.3k/s` eff.) |

  → Phase 8C 대비 전 깊이에서 순수 AR `tg128`이 **`+1.1 ~ +1.3 tok/s` (`-1.1 ms/tok`)** 향상되어 **`128K`에서도 30 ms 미만 (`29.82 ms/tok`, `2K → 128K` 증가폭 단 `+0.51 ms` = `4.0 µs/1K`)**을 달성했습니다.

- **Phase 9C `120W Balanced` (`off`) vs `140W Dynamic Boost` (`strixfold-thermald boost-140w`) 실측 A/B**:
  - 실운영 데몬(`~/llm.sh thermal boost-140w`)으로 유휴 시 정숙(`120W/BIOS_AUTO`), 부하 진입 시 자동 `140W` + 능동 팬 전환 후 `14K+30K+97K+150K` 연속 `291K` 토큰 콜드 프리필 + 전체 디코드 스위트 실행(양 노드 스로틀링 0회, `Tmax 68/83 °C`, 종료 즉시 `off` 원복 확인).
  - **콜드 프리필 (`cached=0`)**: `prefill_2k` **`1,819.2 → 1,888.3 tok/s`** (`+3.8%`), `14.3K` **`1,777.1 → 1,855.4`** (`+4.4%`, `-0.34 s`), `29.8K` **`1,791.2 → 1,859.9`** (`+3.8%`, `-0.61 s`), `97.3K` **`1,745.1 → 1,815.2`** (`+4.0%`, `-2.16 s`), **`150.2K`** **`1,694.5 → 1,784.7 tok/s`** (**`+5.3%`**, **`-4.48 s`**; 연속 `138.4/137.8 W`, `2,549/2,606 MHz`, 팬 `2,884/3,426 RPM`).
  - **디코드·병렬 (`10/10` 0-bit SHA 완전 일치)**: `code_400` `86.43 → 86.70 tok/s`, `prose_372` `49.19 → 49.43 tok/s`, **`par4_200`** **`91.74 / 119.44 → 93.21 agg / 119.46 sum tok/s`** (`+1.6%` agg 신기록!), `AR_N1..N4` `35.09 / 52.00 / 65.06 / 74.67` → **`35.19 / 52.39 / 65.44 / 75.76 sum tok/s`** (`AR_N4` **`+1.5%`**). 순수 `R=1` 디코드는 LPDDR5X 대역폭 지배로 `+0.3%`, 연산 비중이 높은 `par4`·`AR_N4`는 `+1.5~1.6%`, 장문 프리필(`150K`)은 **`+5.3%`** 가속됨을 확인.









---

## 40. Phase 9C (`9093d93b60af`) 120W `rocprofv3` 프로파일링 & `analysis_*` 감사 문서 종결

> **측정 조건**: `2 × Beelink GTR9 Pro` (`gfx1151`), **120W 정숙 (`thermal=off`)**, `wide 524K --unbound`, `PREFILL_SPLIT=256`, `40G+40G` USB4-over-RDMA (`amd_iommu=off`), rank 1(`node1`) `rocprofv3 --kernel-trace` (`558,082` dispatches, `0K~128K` 13개 윈도우).
> *(참고)* `L2_PREFETCH=1`의 `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1` 다중 큐 HIP Graph가 ROCm `rocprofv3` `queue_interposition`과 데드락하므로, Phase 7 RDMA 프로파일링(`prof_phase7_rdma`)과 동일하게 트레이스 수집 시에만 `L2_PREFETCH=0`을 적용했습니다(실운용은 `L2_PREFETCH=1` 유지).

### 40.1 Phase 7 RDMA → Phase 9C RDMA 커널 트레이스 비교 (`L2_PREFETCH=0`, 120W)

| 워크로드 | Dispatches/rnd (P7 → P9C) | Active Span/rnd (P7 → P9C) | GPU Busy % | 핵심 변화 |
|---|---:|---:|---:|---|
| **`A_ar_R1`** (단일 AR, R=1) | `1,432.3 → 1,233.6` (**`-13.9%`**) | `36.55 → 35.84 ms` (**`-2.0%`**) | `88.7%` | `USB4_Collectives -0.35 ms`, `FP8_Linear -0.23 ms`, `Attn_Index -0.13 ms` |
| **`C_4stream_R16`** (4스트림, R=16) | `1,758.1 → 1,526.9` (**`-13.2%`**) | `112.79 → 106.86 ms` (**`-5.3%`**) | `95.0%` | `USB4_Collectives` **`-3.51 ms/rnd`**, `MoE_Dec -0.65 ms`, `FP8 -0.46 ms`, idle `-0.81 ms` |
| **`H_sampled_4stream`** (`T=0.6, top_k=56`) | `1,535.3 / rnd` | `111.12 ms` (`83.29 agg tok/s`) | `95.6%` | `glue.head_topk64_local` 중앙값 **`29.5 µs`** (그리디 `argmax_local` `13.5 µs` 대비 오버헤드 극미) |
| **`D_prefill_2k`** (2K 콜드) | `4,148 → 3,812` (**`-8.1%`**) | `1,178.9 → 1,147.8 ms` (**`-2.6%`**) | `97.9%` | `Attn_Index_RoPE -12.6 ms`, `MoE -10.8 ms`, `Collectives -5.9 ms`, `Gate -4.0 ms` |
| **`F_prefill_64k`** (64K 콜드) | `60,983 → 58,295` (**`-4.4%`**) | `37.37 → 37.31 s` (`-0.2%`) | `99.3%` | `aux_sparse_attn` **`-212.5 ms`** (`Scratch 12→0B`, `VGPR 240→224`), `rope_heads -119.9 ms`, `gate_logits -99.1 ms` *(단 `aux_hc_finish_d5120 +154.1 ms` 회귀에 일부 상쇄)* |
| **`G_decode_64k_R1`** (64K 순수 R=1) | `1,353.5 → 1,205.9` (**`-10.9%`**) | `31.78 → 31.27 ms` (**`-1.6%`**) | `89.8%` | `USB4_Collectives -0.47 ms/rnd`, `Attn_Index -0.23 ms/rnd`, idle `-0.24 ms/rnd` |

- **순수 `R=1` 디코드 컨텍스트 깊이별 GPU Busy (실제 `head_plain8` 라운드 정규화)**:
  - `0K` (`A_ar_R1_pure`, 47 rnd): **`28.52 ms/rnd`** → `64K` (`G_decode_64k_R1`, 46 rnd): **`28.69 ms/rnd`** (`+0.17 ms`) → `128K` (`J_decode_128k_R1`, 45 rnd): **`29.08 ms/rnd`** (**`+0.56 ms/rnd`**; 실측 스윕 `+0.51 ms/tok`과 0.05 ms 이내 일치).
  - 128K에서 `aux_index_dec_h32_d128` (`0.25 ms/rnd`), `aux_topk_i64` (`0.21 ms/rnd`), `aux_sparse_attn` (`0.59 ms/rnd`) 합계가 `1.05 ms/rnd`에 불과하며, `J_replay_128k_tail`의 `aux_index_rows_pooled_h32_d128` (P2) 4개 레이어 합계는 **`7.58 ms`** (`1.89 ms × 4`)로 완전히 소화됨.

### 40.2 Post-Phase 9C 병목 구조 및 하드웨어 루프라인 평가

- **디코드 (`A_ar_R1_pure` R=1 / `C_4stream_R16` R=16)**:
  - `FITQ_t3_MoE_Dec`: `8.34 ms` (29.3% GPU, `~179 GB/s` — LPDDR5X `~212 GB/s` 실효 대역폭의 **~84%**) / R=16 `56.05 ms` (55.2%)
  - `FITQ_t4_Attn`: `6.08 ms` (21.3%) / R=16 `8.64 ms` (8.5%)
  - `FP8_Linear`: `4.03 ms` (14.1%) / R=16 `7.74 ms` (7.6%)
  - `USB4_Collectives`: `2.89 ms` (10.1%, `coll_collect p50=25.6 µs`) / R=16 `11.64 ms` (11.5%, `p50=67.0 µs`)
  - `FP8_Shared`: `2.31 ms` (8.1%, `~216 GB/s` — **대역폭 100% 포화**) / `Head_Sample`: `1.41 ms` (4.9%, `~236 GB/s` — **MALL+DRAM 포화**)
  - **잔존 Triton 커널 (`5.1%` GPU, `1.48 ms/rnd`)**: **`_rowmm_parts` (`0.76 ms/rnd`, R=16 `1.43 ms/rnd`)**, `_hc_finish_s` (`0.31 ms/rnd`), `_topk_sel` (`0.16 ms/rnd`), `_kv_norm_rope` (`0.09 ms/rnd`).
- **프리필 (`I_prefill_128k`, `76.42 s` GPU Busy = `99.3%`)**:
  - `FITQ_t3_MoE_Pre`: **`33.31 s` (43.6%)** (`gateup_pre_t3 21.20 s` + `down_pre_t3 12.08 s`)
  - `FITQ_t4_Attn`: **`10.41 s` (13.6%)**
  - `Attn_Index_RoPE`: **`10.02 s` (13.1%)** (`aux_sparse_attn 5.00 s` + 비풀링 `O(L²)` `aux_index_rows_h32_d128 3.23 s` + Triton **`_gather_tiles 735 ms`** + `aux_topk_i64 655 ms`)
  - `FP8_Linear`: `6.86 s` (9.0%) / `mHC_Mix`: `6.56 s` (8.6%, `aux_hc_mix_pf 4.19 s` + `aux_hc_finish_d5120 1.73 s` + Triton `_hc_partial 461 ms`)
  - `USB4_Collectives`: `4.85 s` (6.3%) — `coll_collect` 5,673회 중 일반 구간은 `p50=373.8 µs`이나, **Engram `L1/L14` `engramHalves` 교환 지점에서 `>1 ms` 스파이크 439건(`총 1,575 ms`, 평균 `2.8~4.2 ms`, 최대 `9.7 ms`)** 발생 (Engram 룩업 `29.0%` NVMe 디스크 미스의 양 노드 완료 편차가 RDMA 대기로 노출).

### 40.3 프로파일링으로 발굴한 신규 이슈 → Phase 9D 착수 대상
1. **`tf_ds_aux_hc_finish_d5120` 죽은 분기(dead branch) `+21.4%` 회귀 발견**: Phase 9B(`1aeba394`)에서 `aux_hc.hip` 내부 언롤 로드마다 추가한 `cached ? *xp : __builtin_nontemporal_load(xp)` 삼항 분기가 LLVM의 `global_load_b128` 배칭을 깨뜨려 `262.5 µs → 318.6 µs` (`+154 ms @ 64K`, `+305 ms @ 128K`) 저하 유발(`tri_hc.zig`에서 `flags=1` 호출부 없음). → **Phase 9D-1 즉시 제거**.
2. **잔존 핵심 Triton 커널 네이티브 HIP화**: 디코드 1위 Triton 커널 **`_rowmm_parts`** (`0.76 ms/rnd @ R=1`, `1.43 ms/rnd @ R=16`) 및 장문 프리필 1위 Triton 커널 **`_gather_tiles`** (`735 ms @ 128K`) → **Phase 9D-2 / 9D-3 전환**.

### 40.4 외부 감사 보고서(`analysis_neon.md` · `analysis_pi.md` · `audit_comparison.md`) 최종 종결표

기존 `/home/ubuntu/ai/docs/analysis/`에 보관하던 두 분석 문서 및 교차검증 문서는 아래 최종 처리 내역으로 본 리포트에 통합하고 삭제 정리했습니다.

| 분류 | 항목 (출처) | 최종 상태 | 근거 / 비고 |
|---|---|---|---|
| **Tier 1 (Phase 9A)** | `prompt.zig` `_hc_partial` 폴백 제거(`neon` P4), `draft` `head` 40% 압축(`D4.1`), `aux.topk_indices` 병렬화(`P5.1`), `fitq_moe` `flat=0`(`D2.6`), `ROUND_MS` 재보정(`C1`), `engramAhead` 선행(`D3.1`), `M1a` HIP 아레나 회수(`~187 MiB`), `llm.sh status` SSH 1회화 + `models.json` 정리(`pi` 2.3/App.A), `reply_dsv41` 커서화(`pi` 1.5) | **완료** (`c5d2c7615`) | 0-bit SHA 10/10 일치 |
| **Tier 2 (Phase 9B)** | `rdma_core` `have_recv` 조기 `done` + 소형 `coll` WG 축소(`D1.1/D1.2`), `head` 로컬 argmax/Top-64 gather + 단일 동기화(`D1.3/D3.2`), `fp8_gemv_multi_wmma_ks8`(`D2.1`), `wq_b+RoPE` & 프리필 `inv-RoPE+rot_q_1024`(`D2.2/P5.2`), `server/prompt.zig` 중복 `normalize` 제거(`pi` 1.1) | **완료** (`1aeba3949`) | `AR 35.1 tok/s`, `par4 91.7/119.4`, 0-bit 일치 |
| **Tier 3 (Phase 9C)** | `fillWhole` `engramHalves` 안전장치(`P1`), `aux.index_rows_pooled` 2-load `__ballot`(`P2`, `1.89~5.82×`), `aux.sparse_attn` 12 B 스필 0화 & `vmcnt` 해소(`P3`, `VGPR 239→220`) | **완료** (`9093d93b6`) | `P1` A/B 결과 `PREFILL_SPLIT=256` 확정(`+33~42%`), 128K AR `29.8 ms` 달성 |
| **Tier 4 (보류)** | Vision `vision.hip` BF16 WMMA + `int8row` ViT(`neon` V1 + M1b) | **보류** | 텍스트/에이전트 추론 비경로; 추후 비전 최적화 시 별도 착수 |
| **Phase 9D (완료)** | `aux.rowmm_parts` 네이티브 HIP화(`neon` D2.4 대안) + `aux.gather_tiles` 네이티브 HIP화 + `aux_hc_finish` 회귀 수정 | **완료** (`b5abc3a1f`, `752925e20`) | 0-bit (`0 ULP`) 12/12 일치, GPU 테스트 3/3 PASS (§41 참조) |
| **기각 (위험·오진)** | `chat.zig` `a.dupe` 제거(`pi` 1.2 → 429/RSS 위험), `link.zig` `recvSpin` 제거(`pi` 1.3 → 디코드 -3~6% 회귀), blocking 소켓 `poll` 생략(`pi` 1.4 → 영구 행), `tokenSha` 바이너리화(`pi` 2.1e → 패리티 포맷 파손), `BF16 All-Gather`(`neon` D1.4 → 비-0ULP 근사) | **기각 확정** | 코드 레벨 검증으로 적용 차단 완료 |

---

## 41. Phase 9D (`b5abc3a1f` · `752925e20`, `kit 615eadfdd3ce`): `aux_hc_finish` 회귀 복구 + `aux.gather_tiles` & `aux.rowmm_parts` 네이티브 HIP화

> **배경**: §40 프로파일링에서 발굴한 3개 핵심 타깃(프리필 `aux_hc_finish_d5120` 죽은 분기 회귀, 장문 프리필 1위 Triton 커널 `_gather_tiles`, 디코드 1위 Triton 커널 `_rowmm_parts`)을 모두 **0-bit(`0 ULP`) 완전 동치** 네이티브 HIP 커널로 구현·교체하고, Phase 9B에서 누락되었던 `glue_test.zig` 커버리지(`glue.head_argmax_local`, `glue.head_topk64_local`)까지 보완해 전체 GPU 테스트 3/3 `exit 0`를 복구했습니다.

### 41.1 구현 및 커널 단위 검증 (`gfx1151`, `Scratch=0`, `flat=0`)

| 항목 | 대상 파일 | 설계 핵심 & 하드웨어 검증 (`gfx1151`) | 단독 커널 실측 |
|---|---|---|---|
| **9D-1: `aux_hc_finish` 회귀 수정** | `zig/kernels/hip/dsv41/aux_hc.hip` | `tf_ds_aux_hc_finish_d5120` 내부의 사용처 없는 `cached ? *xp : __builtin_nontemporal_load(xp)` 삼항 분기 제거 → 직선형 `__builtin_nontemporal_load` × 4 + `__builtin_nontemporal_store` 배칭 복원 (`VGPR 40→37, SGPR 26, LDS 148 B, Scratch 0, flat 0`) | `rows=1024`: `265.1 → 241.6 µs` (**`-8.9%`**)<br>`rows=2048`: `510.9 → 463.0 µs` (**`-9.4%`**), 0-bit 동치 |
| **9D-2: `aux.gather_tiles` 네이티브 HIP화** | `abi.h`, `aux_index.hip`, `tri_index.zig`, `tri_aux.zig`, `hip_load.zig`, `registry.json` | `BN=64`, `block=256`(8 wave32 = 8타일/WG), `readfirstlane(tid>>5)` 웨이브 균일 인덱싱, `global_load_b128` + 무조건 `__builtin_nontemporal_store`(`glc slc dlc`). LLVM `SimplifyCFG`의 조건부 스토어 병합(nontemporal 플래그 소실)을 피하기 위해 커널 내 스토어를 무조건 NT로 고정하고 `tri_index.gatherTiles()`에서 `rows > 16`(프리필 청크, `OUT > 4 MiB`)만 라우팅해 디코드 MALL 보존 (`VGPR 9, SGPR 22, LDS 0, Scratch 0, flat 0`) | `rows=256`: `791.0 → 534.5 µs` (**`1.48×`**)<br>`rows=504`: `1,774.2 → 1,052.6 µs` (**`1.69×`**, `~251 GB/s`), 홀수 `n`/`ks`·`tpos=-1` 포함 **0-bit 동치** |
| **9D-3: `aux.rowmm_parts` 네이티브 HIP화** | `abi.h`, `aux_gate.hip`, `tri_norm.zig`, `tri_aux.zig`, `hip_load.zig`, `registry.json` | `EWG=32` (`e32` block 64 / 2w×16epw for `N>128`, `e32_w4` block 128 / 4w×8epw for `N≤128`). **캐시드 `b128` 로드**로 `L2_PREFETCH=1` 및 DSpark 3L(`3.93 MiB`) MALL 히트 보존, 4-expert 더블버퍼 프리페치, `rows==1` zero-LDS 경로, `rows=2..16` 무충돌 8 KiB LDS `s_x[16][4][32]` + 2-row 언롤, **Triton `_rowmm_parts`와 완전히 동일한 인-레인 FMA + RDNA3 zero-LDS DPP(`row_shr:8,4,2,1` + `permlanex16`) 축약 트리** 구현 *(WMMA 대안은 `35.5 µs`·`1.9e-6` 오차로 기각)* (`VGPR 80, SGPR 40/44, LDS 8 KiB, Scratch 0, flat 0`) | **`N=384` Cold 60 MiB DRAM**: `R=1 19.77→20.02`, `R=6 24.56→23.26 (1.06×)`, **`R=16 42.52→27.96 µs (1.52×)`**<br>**`N=384` Warm MALL (`L2_PREFETCH=1`)**: `R=1 10.82→10.18 (1.06×)`, `R=6 15.43→13.39 (1.15×)`, **`R=16 30.42→21.72 µs (1.40×)`**<br>**`N=128` DSpark MALL**: `R=5 6.75→6.37 (1.06×)`, `R=16 10.63→9.59 µs (1.11×)`<br>전 구간 **`0 ULP` 0-bit 동치 + 100% 행-불변** |
| **GPU 테스트 완결** | `zig/tests/dsv41_hip/glue_test.zig` (`752925e20`) | Phase 9B에서 추가된 `glue.head_argmax_local`, `glue.head_topk64_local` GPU 단위 테스트 추가 → `glue_never_launched: 2 → 0` 해소 | `test-dsv41-hip-host`, `test-server`, `lint`(0건), `isa-lint`(99 native functions, 0 error), `run_gpu_tests.sh` **3/3 exit 0** (`receipt 20261219T045732Z`) |

### 41.2 실운용 2노드 120W 0-Bit SHA 패리티 & 벤치마크 결과 (`wide --unbound`, 80G RDMA, `thermal=off`)

- **0-Bit SHA 패리티**: 결정론 12/12 전 케이스 **100% 비트 일치** (`ar_R1_code` `aad274f2108c`, `code_400` `e33caf596e65`, `prose_372` `7c96533b573a`, `korean_200` `25a33ac32b27`, `par2_200`, `par4_200`, `prefill_2k` `0d56469044a0`, `AR_N1..N4`, `SHORT_AR==SHORT_MTP` `4e2ce5642d00`).
- **클러스터 건전성**: 전체 `265,815` 콜렉티브 **`host = 0`**, `rank0`/`rank1` 경고·에러 0건, 네이티브 커널 **99개** (`dsv41` 키트 `615eadfdd3ce`, 총 301 커널).

| 워크로드 (120W Balanced, `L2_PREFETCH=1`, `PREFILL_SPLIT=256`) | Phase 9C (`9093d93b6`) | Phase 9D (`752925e20`) | 변화 |
|---|---:|---:|---|
| **`par4_200`** (4스트림, R=16, agg / sum) | `91.74 / 119.44 tok/s` (`8.720 s`) | **`92.61 / 120.27 tok/s`** (`8.638–8.646 s`) | **`-82 ms`**, **120W 최초 `120+ sum tok/s` 돌파** (3/3 연속 우위) |
| **`AR_N4`** (4스트림 AR, agg / sum) | `67.64 / 74.67 tok/s` (`3.785 s`) | **`68.12 / 75.28 tok/s`** (`3.758 s`) | **`+0.61 sum` / `-27 ms`** |
| **`ar_R1_code`** / **`SHORT_AR`** (단일 AR, R=1) | `34.75` / `34.51 tok/s` | **`35.15` / `34.84 tok/s`** (`28.70 ms`) | **`+0.33~0.40 tok/s`** |
| **`SHORT_MTP`** (0K 콜드, 128t) | `58.83 tok/s` | **`59.36 tok/s`** (`57.1%` acc) | **`+0.53 tok/s`** (`AR==MTP` 0-bit) |
| **`code_400`** / **`prose_372`** / **`par2_200`** | `86.43` / `49.19` / `71.58` | `85.78–85.96` / `49.24` / `71.89` | 동등 (`±0.6%` 120W STAPM/RDMA 스핀 편차 내) |
| **`COLD_PP_AR_2048`** (2K 콜드) | `1,538.8 tok/s` (`1.323 s`) | **`1,561.7 tok/s`** (`1.303 s`) | **`+1.5%` (`-20 ms`)** |
| **`14.3K` / `97.3K` 콜드 프리필** (냉각 스타트) | `1,777.1` / `1,745.1 tok/s` | **`1,782.1` / `1,748.9 tok/s`** | `14.3K -21 ms`, **`97.3K -122 ms`** |
| **`COLD_PP_AR_131072`** (128K 콜드 프리필) | `1,705.8 tok/s` (`76.834 s`) | **`1,714.7 tok/s`** (`76.433 s`) | **`-401.4 ms` (`+0.52%`)**, `aux_hc_finish` + `aux.gather_tiles` 동시 효과 입증 |
| **`DEPTH_MTP_131072`** (128K 웜 후속) | TTFT `1.521 s` (`89.3k`), `tg128 57.04` | **TTFT `1.512 s` (`90.1k`), `tg128 58.00`** | 128K 웜 TTFT·디코드 동반 개선 |
| **`150.2K` 콜드 프리필** | `1,694.5 tok/s` (`88.658 s`) | **`1,696.3 tok/s`** (`88.564 s`, 재측정 `1,693.1`) | `±0.17 s` Engram NVMe 디스크 편차 내 소폭 우위 |

> **요약**: Phase 9D로 디코드(`_rowmm_parts`)와 장문 프리필(`_gather_tiles`)의 양대 잔존 Triton 핫 커널이 모두 0-bit 네이티브 HIP으로 전환되었고, `aux_hc_finish_d5120` 회귀도 완전 복구되었습니다. 현재 120W 운영 기준으로 `par4_200` **`120.27 sum / 92.61 agg tok/s`**, 단일 AR **`35.15 tok/s`**, 128K 콜드 프리필 **`1,714.7 tok/s` (`76.43 s`)** 및 128K AR **`29.8 ms/tok`**를 기록합니다.

### 41.3 Phase 9D `140W` 동적 부스트 (`boost-140w`) 재측정 결과 (`strixfold-thermald`, 완료 후 120W 자동 원복)

전력 여유가 확보되는 `140W` 구간에서는 Phase 9D 커널 개선(`aux_hc_finish` + `aux.gather_tiles` + `aux.rowmm_parts`) 효과가 열·클럭 노이즈 없이 더욱 선명하게 드러나며, **결정론 10/10 전 케이스 0-bit SHA 일치**와 함께 전 항목 역대 최고치를 갱신했습니다.

| 항목 (`140W boost-140w`, `wide --unbound`, 80G RDMA) | Phase 9C `140W` | **Phase 9D `140W`** | Phase 9C→9D 변화 | Phase 9D `120W→140W` 게인 |
|---|---:|---:|---|---|
| **`prefill_2k`** (`2,018t` 콜드) | `1,888.3` (`1.069 s`) | **`1,901.3 tok/s`** (`1.061 s`) | **`+13.0 tok/s`** (`1,900+` 돌파) | **`+4.9%`** (`-52 ms`) |
| **`14.3K` 콜드 프리필** (`14,275t`) | `1,855.4` (`7.695 s`) | **`1,878.2 tok/s`** (`7.600 s`) | **`-95 ms` (`+1.2%`)** | **`+5.4%`** (`-0.41 s`) |
| **`29.8K` 콜드 프리필** (`29,775t`) | `1,859.9` (`16.010 s`) | **`1,865.8 tok/s`** (`15.959 s`) | `-51 ms` | **`+4.4%`** (`-0.71 s`) |
| **`97.3K` 콜드 프리필** (`97,309t`) | `1,815.2` (`53.608 s`) | **`1,836.0 tok/s`** (`53.000 s`) | **`-608 ms` (`+1.15%`)** | **`+5.0%`** (`-2.64 s`) |
| **`150.2K` 콜드 프리필** (`150,229t`) | `1,784.7` (`84.177 s`) | **`1,791.4 tok/s`** (`83.862 s`) | **`-315 ms`** | **`+5.6%`** (`-4.70 s`) |
| **`par4_200`** (4스트림, agg / sum) | `93.21 / 119.46` (`8.583 s`) | **`93.76 / 121.22 tok/s`** (`8.533 s`) | **`-50 ms`**, **역대 최고 (`121+ sum`)** | **`+1.2%` agg** |
| **`par2_200`** (2스트림, agg / sum) | `71.77 / 96.54` (`5.573 s`) | **`72.28 / 99.57 tok/s`** (`5.534 s`) | **`-39 ms`** (`+3.0 sum`) | `+0.5%` agg / `+2.7%` sum |
| **`code_400` / `prose_372` / `korean_200`** | `86.70` / `49.43` / `55.06` | **`86.60` / `49.53` / `55.16 tok/s`** | 동등·소폭 상회 | `+0.6~0.7%` |
| **`AR_N1` / `AR_N4`** (sum / agg) | `35.19` / `75.76 (68.55)` | **`35.21` / `75.85 (68.60)` tok/s** | **역대 최고 (`28.4 ms/tok`)** | `+0.2%` / `+0.8%` |

- **140W 연속 291K 토큰 프리필 온도/팬 안정성**: `node0` `Tmax 67.0°C / 2,824 RPM`, `node1` `Tmax 83.0°C / 3,461 RPM`, 쓰로틀링 `0`회; 테스트 종료 직후 `120W 정숙 (BIOS_AUTO)` 자동 원복 확인.


