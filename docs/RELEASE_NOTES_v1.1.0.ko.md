# CUDAXceed v1.1.0 릴리즈 노트 — 네이티브 FITQ 2.0, Hopper `sm_90a` (12-포크 생태계), Silicon Atlas Wave 1–4 및 H100 루프라인 수렴

<p align="center">
  <a href="RELEASE_NOTES_v1.1.0.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.0.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.0.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.0**은 `CUDAXceed`와 **12개 특화 파생 저장소 전체**(`VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, **`HopperXceed`**, `BlackwellXceed` 및 6개 경량 `*-Dense` 포크)를 아우르는 주요 마이너 릴리즈입니다. Dense·MoE·8-way AVX2 CPU 오프로드 전역의 네이티브 **`FITQ 2.0`**, H100 80GB SXM5 Cycle 5 루프라인 수렴을 달성한 **Hopper (`sm_90a`)** 네이티브 아키텍처 팩, **40-GPU Silicon Atlas Wave 1–4**(Blackwell `sm_100a`/`sm_103a` `tcgen05`/TMEM 및 하드웨어 1D TMA Reduce-Add Split-K 포함), **Phase 1 루프라인** 가속, **RTX 3090 회귀 7건 수정**, **커뮤니티 PR 3건**을 모두 포함합니다.

---

## 1. 릴리즈 핵심 하이라이트

### 1.1 전용 `FITQ 2.0` 양자화 엔진 (Dense, MoE, TP2, 비전, DFlash-2 및 AVX2)

- **완전한 `FITQ 2.0` 코어 코덱 및 Container v2 (`src/dense/quant/`, `src/gpu/gpu_fitq2_moe.cu`, `src/offload/cpu_fitq2_moe.cpp`)**: 15개 트렐리스 코드(`fq0p5..fq6`) 및 `plain8`, Block-128 A8 활성화 양자화, Container v2 리더, Dense/TP2/비전/DFlash-2 및 MoE(`qwen4exp`, `ds41`) 런타임, `vx-serve`의 Muse `to=self` 추론 분리, 적합성 픽스처(`vx-fitq2-conformance-fixture`, `vx-fitq2-moe-fixture`)를 구현했습니다. 동반 양자화기 [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) 저작권 고지를 `THIRD_PARTY_NOTICES.md`에 추가했습니다.
- **Volta `sm_70` 및 Ampere `sm_86` 물리 루프라인 수렴 (`296` Dense + `119` MoE 커널 `0 B` 스필)**:
  - **디코드 (`M=1` 및 소배치 `R=2..8`)**: 병합 `uint4`/`uint2` 2-deep 파이프라인 GEMV(융합 `inv_rot128`, 제로-IMUL 링 디코드, 융합 `postnorm+res+rmsnorm+rot128+A8`, 융합 `flash_combine+rot128+A8`, 융합 패킹 LM-헤드 argmax, CUDA Graph 캡처) 및 레지스터 블록 멀티-로우 GEMV(`1× V100` `Muse-Glimmer-1.5-30B`: `20.81 → 51.80 tok/s` [`2.49×`, `71.4 tok/s` HBM2 루프라인의 `72.5%`, GEMV `89.6%` HBM2]; `2× V100 TP2`: `31.11 → 74.39 tok/s` [`2.39×`]; `1× V100` 서빙 `C=2` `55.90 / 75.60 tok/s` [`7.62× / 9.00×`], `C=4` `66.48` [`5.13×`], `C=8` `78.65` [`3.75×`]).
  - **프리필 (`FITQ2-DirectRegTC`) 및 8-way AVX2 CPU 오프로드**: `sm_70` `HMMA.884` DirectRegTC(`1× V100` 4K 프리필 `152.4 → 626.2 tok/s` [`4.11×`]; `2× V100 TP2` 4K `296.6 → 1,133.3 tok/s` [`3.82×`]), `sm_80+` `cp.async`+`ldmatrix` IMMA(`0 B` 스필), `MPOL_BIND` NUMA 스트라이프 8-way AVX2 SIMD 링 디코더(`1× V100` + 64코어 EPYC 7452, `65.1%` FFN 오프로드: `0.42 → 9.60 tok/s` [E2E `22.9×`], CPU 커널 `1,580.3 → 47.3 ms/tok` [`33.4×`], PCIe H2D 루프라인 포화).

### 1.2 네이티브 Hopper (`sm_90a`) 아키텍처 팩, 12-포크 생태계 및 H100 Cycle 5 루프라인

- **신규 `HopperXceed` 및 `HopperXceed-Dense` 포크 (`src/arch/hopper/`, `fork/profiles/hopperxceed*.cmake`)**: 결정론적 SSOT 내보내기(`scripts/export_fork.py`, `tests/test_export_fork.py` **`12/12 PASS`** 검증)를 10개에서 **12개 특화 파생 저장소**(`6 MoE + 6 경량 Dense`)로 확장해 `HopperXceed`(`vx`)와 `HopperXceed-Dense`(`hxd` + `vx`)를 추가했습니다.
- **모놀리식 `sm_90a` WGMMA, TMA 2D, 228 KiB FA3/MLA, `W4A8-FP8` 및 그룹 `MXFP4` MoE**:
  - 3-워프그룹 `128×128` 핑퐁 모놀리식 WGMMA(`FP8`/`INT8`/`FP16`, `STL=0`, C7514 0건), 동적 `dlopen` TMA 2D(`libcuda.so` 링크 의존성 제로), 228 KiB 동적 SMEM FlashAttention-3 / MLA, 네이티브 `W4A8-FP8`(`NVFP4`/`MXFP4` -> E4M3 WGMMA), `FP8 E4M3` KV 어텐션, 그룹 `MXFP4` MoE QGMMA(`kBN=128`, 융합 스무스-tanh 클램프 `ReLU^2` Down, `amax > 1e-30f` 서브노멀 가드), PDL(`griddepcontrol`), 50 MiB L2 영속성(`VX_HOPPER_*`), 스트림 바인딩 스트립 스크래치를 구현했습니다.
- **실물 1× H100 80GB HBM3 SXM5 Cycle 5 최종 검증 (`CUPTI dropped=0`, `STL=0`)**:
  - `Muse-Glimmer-1.5-30B-FITQ2-16G-32k`: 4K/16K/32K 프리필 **`9,883.1 / 8,960.1 / 8,095.9 tok/s`**(Cycle 0 대비 `5.80× / 5.35× / 4.94×`), `M=1` **`125.71 tok/s`**, 순수-AR `C=16` 합산 **`677.23`** / 순수 **`764.40`**(`4.91×`).
  - `AX-Muse-Glimmer-1.5-30B-NVFP4`(`W4A8-FP8`): 4K/16K/32K **`10,067.4 / 8,938.4 / 8,074.0 tok/s`**(`5.41× / 4.91× / 4.55×`), `M=1` **`84.76 tok/s`**(`3.85×`), `C=16` 합산 **`789.15`** / 순수 **`870.93`**.
  - `VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw` + `DFlash2-B16`: 4K/16K/32K **`21,598.8 / 19,169.8 / 18,093.4 tok/s`**(`+20.0%`), 무손실 `DFlash2-B16` EN `T=0.0` Struct **`671.62`**(`E[τ]=9.07`), EN `T=0.7` Code **`640.66`**(`9.77`), KO `T=0.0` Struct **`630.33`**(`8.47`).
  - `BX-NemoChonk-Nano-95B-Uncensored-MXFP4`(100% HBM3 `47.92 GiB`): 4K/16K **`9,933.2 / 9,812.0 tok/s`**(`5.03× / 5.00×`, 4/4 결정론적), `T=0.0` Struct **`200.64 tok/s`**(최소 TTFT `61 ms`).

### 1.3 40-GPU Silicon Atlas Wave 1–4 및 Blackwell 특화

- **통합 런타임 실리콘 텔레메트리 및 전 세대 퓨즈 프로빙 (`vx-silicon-atlas-policy-fixture`)**: `l2_bytes`, `optin_smem_bytes`(`99/163/227 KiB`), 정밀 HBM/GDDR 대역폭 추정, `<30 us` 동적 `acc_f32_halved` 마이크로 프로브(`sm_75/86/89/120/121`), 동적 FlashAttention `acc_f32_halved` 디스패치, `B300 Ultra (sm_103a)` 인식 및 세대 간 최적화(Ada DC/WS `128×128` 타일, Turing DS41/VTQ 네이티브 `sm_75` TC, HY4 GeForce FP16 HMMA 경로)를 구현했습니다.
- **Wave 4 (`src/arch/blackwell/bw_{tma_reduce,datacenter_policy,tcgen05_sm100}.*`, `vx-blackwell-wave4-policy-fixture`)**:
  - 하드웨어 1D TMA Reduce-Add Split-K 에필로그(`sm_90a/100a/103a/120a`, `libcuda.so` 의존성 제로) 및 fail-closed 결정론 폴백(`plan_blackwell_splitk_tma_reduce`, `VX_BW_TMA_REDUCE_ADD`).
  - 소비자 `sm_120a` 단위 스케일 UE8M0(`0x7F7F7F7F`) `MXFP8` `2.00×` 처리량 감사(`BXD_MXFP8_NATIVE`) 및 FP6 `0.50×` 경계 게이팅.
  - 데이터센터 `sm_100a`(B200) & `sm_103a`(B300 Ultra) `tcgen05`/TMEM(`227 KiB` SMEM, 2-WG `LDTM`, PTX ISA 8.8 UTCCP 스케일 팩터 레이아웃, CLC `VX_BW_CLC`, `2× MUFU.EX2`, PTX ISA 8.7/8.8 가드 Ultra `K=96` FP4 `VX_BW_ULTRA_K96`).

### 1.4 Phase 1 루프라인, RTX 3090 회귀 7건 수정 및 릴리즈 도구 정합

- **Phase 1 루프라인 팩 (`vx-phase1-roofline-fixture`)**: `Gemma4Moe`를 `sm_70`(`HMMA.884`) 및 `sm_120a/121a`(`MXFP8`/`mxf4nvf4`/`IMMA`) 네이티브 특화로 승격했고, `SuperChunk-Auto` MoE 프리필 플래너, CUDA 12 폴백 포함 CUDA 13 `cudaMemcpyBatchAsync` 래퍼, 빌드 타임 `cuobjdump` 커널 스택 래칫(`vx-kernel-stack-ratchet`), 100% 무손실 2-bit 드래프트 헤드 프록시(`head_proxy.cuh`), 융합 32-슬라이스 `topk_sliced.cuh`, 오프로드/서빙 5-팩(라우터 바이어스 시딩, O(1) `EXCHANGE_ROTATION`, `DISJOINT_EXPERT_CACHE`, EPYC CCD 인터리빙, Radix LoRA 격리)을 추가했습니다.
- **RTX 3090 `v1.0.1` 회귀 7건 정밀 수정 (`A1–A4`, `B1–B3`)**: 단순 256 MiB THP 상한을 `/proc/buddyinfo` 정책(`src/tier/thp_policy.h`)으로 교체, RAM 상주 PLE 인라인 memcpy+DMA 복원, Ampere FITQ HC3 스키니 클램프 수정 및 Pass-1 기본 오토튜닝 `tc2_16816` 복원, Dense `AdaptiveDraftK` 기본 비활성(`AXD_ADAPTIVE_DRAFT_K=1` opt-in), DFlash VRAM 안전 마진 절감(`~112–128 MiB` 회수), Dense 하이브리드 PLE 직접 인라인 스테이징 전환을 완료했습니다.
- **버전, CLI 문서 및 패키징 일관화**: `CMakeLists.txt`, `src/core/version.h`, `src/core/env_registry.h`, `docs/CLI_AND_ENV.md`, 12개 `fork/profiles/*.cmake`, `scripts/{ci_cuda_shard.py,export_fork.py,install.sh,install.ps1,package_windows_release.ps1,sync_hf_catalog.py,vx_pull.py}`, `.github/workflows/ci.yml`, `docs/index.html`을 `VX_VERSION_STR = "1.1.0"`으로 통일했습니다.

---

## 2. 병합된 커뮤니티 Pull Request

`CUDAXceed v1.1.0`에 통합되어 12개 포크 전체로 전파된 커뮤니티 기여자 3분께 감사드립니다:

- **`@USSUERNAME`** (**`CUDAXceed#16`**, 병합 `b62f8b9`): 배치 크기·캐시 프리픽스 전반의 Volta `sm_70` `Q4_K` 배치 서빙 정합성 안정화, Tensor Core 기반 `Q4_K` 프리필(`33–192`행) 및 DFlash 드래프터 가속(`AXD_VOLTA_Q4K_MMQ_INT8`, `AXD_VOLTA_Q4K_TC_INT8`, `AXD_VOLTA_Q4K_DRAFT_TC`), KV 모드·활성 슬롯별 Volta DFlash 행 배정, 커뮤니티 Muse RoPE 레이아웃 준수, 검증 창 기반 DDTree 깊이 제한, 정렬 전 top-p 파티셔닝.
- **`@whguswka`** (**`CUDAXceed#17`**, 병합 `1bd492e`): 비전 스크래치 VRAM 예약, DSA 분할 및 스코어 행 압축, MXFP4 슈퍼청크 및 Tensor Core MoE 커널과 관련 합성/플래너 검증 및 런타임 스위치 추가를 통한 `Mistral 5` 장문 MoE·DSA 최적화.
- **`@SINANJJ-tech`** (**`VoltaXceed#76`**, 반영 `b8ca903`): `Mistral 5` `VTQ_T4` CPU 엑스퍼트 가속, 로더 안전성 강화 및 단일 Tesla V100 512K 컨텍스트 응답 품질 개선.

---

## 3. 실물 하드웨어 및 테스트 검증 매트릭스

아래 결과는 모두 실물 하드웨어에서 직접 기록된 1차 실측 데이터입니다(추정치 0건):

| 검증 대상 | 플랫폼, 하드웨어 및 조건 | 검증 결과 |
| :--- | :--- | :--- |
| **H100 `sm_90a` 풀 CUDA 빌드, CTest 및 Kcheck** | 1× NVIDIA H100 80GB HBM3 SXM5 (`sm_90a`), GCC 13.3 + CUDA 12.9 (`-DVX_WERROR=ON`) | **37/37 CTest PASS** (`47.02 s`), `vx dense kcheck` **`0 failure(s)`**, `vx gpu-kcheck --synthetic` **`0 failure(s)`**, `CUPTI dropped=0`, WGMMA `STL=0`, C7514 `0` |
| **FITQ 2.0 Volta & Ampere 빌드, 스필 및 루프라인** | Tesla V100 (`sm_70`, GCC 13 + CUDA 12.9) & RTX 3060 (`sm_86`, MSVC `/W4 /WX` + CUDA 12.9) | 경고 `0`, `296` Dense + `119` MoE FITQ 2.0 커널 전수 스필/스택 `0 B`(`sm_70` & `sm_86`), V100 및 RTX 3060 kcheck **`0 failure(s)`** |
| **호스트 전용 빌드 및 단위·정책 CTest 스위트** | Linux GCC `-DVX_CUDA=OFF -DVX_WERROR=ON` (Wave 4 & Silicon Atlas 픽스처 포함) | **173/173 타깃**, 에러/경고 `0`, **38/38 CTest PASS**, `vx-plan-fixture` **PASS 27**, `vx-hopper-policy-fixture` **PASS**, `vx-silicon-atlas-policy-fixture` **PASS**, `vx-blackwell-wave4-policy-fixture` **PASS**, `vx-export-fork-selftest` **`12/12` PASS** |
| **13-리그 / 14-프로필 실측 벤치마크 스위트** | 6대 네이티브 NVIDIA 아키텍처(`sm_70`, `sm_75`, `sm_80/86`, `sm_89`, `sm_90a`, `sm_120a`), `sparkDash` + `sparkDash-KO` | 전체 독립 실측 표: **[docs/BENCHMARKS.ko.md](BENCHMARKS.ko.md)** (추정치 `0`, 타 프로젝트 비교 `0`) |
| **릴리즈 전 PR 리뷰 게이트** | Codex PR Review Gate v2.1 (`gpt-6.3-astra`, `-s read-only`), 마일스톤 및 최종 릴리즈 diff | Hopper/FITQ2/Mistral5 R1 P1 종결(`a50f3c8`), Blackwell Wave 4 R1 P1-1..3 종결(`bf6c5ab`), 최종 릴리즈 diff **`P0=0 / P1=0`** |

---

## 4. 12-포크 생태계 버전 맵 (`v1.0.1 → v1.1.0`)

12개 특화 파생 저장소 전체가 `scripts/export_fork.py --target all --dest-root ../fanout --sync-existing`으로 `CUDAXceed v1.1.0`에서 결정론적 동기화됩니다(`tests/test_export_fork.py` — `ALL 12 TARGETS PASS` 검증):

| 저장소 | 스코프 | 대상 SM (`CX_ARCH_PACKS`) | 바이너리 / 별칭 | 버전 |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70` (`volta;portable`) | `vx` (+ 심볼릭 링크/스위트) | `v1.0.1` → **`v1.1.0`** |
| **`VoltaXceed-Dense`** | 경량 Dense/VLM | `sm_70` (`volta;portable`) | `vxd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`TuringXceed`** | MoE + Dense | `sm_75` (`turing;portable`) | `vx` (+ 심볼릭 링크/스위트) | `v1.0.1` → **`v1.1.0`** |
| **`TuringXceed-Dense`** | 경량 Dense/VLM | `sm_75` (`turing;portable`) | `txd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86` (`ampere;portable`) | `vx` (+ 심볼릭 링크/스위트) | `v1.0.1` → **`v1.1.0`** |
| **`AmpereXceed-Dense`** | 경량 Dense/VLM | `sm_86;sm_80` (`ampere;portable`) | `axd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`AdaXceed`** | MoE + Dense | `sm_89` (`ada;ampere;portable`) | `vx` (+ 심볼릭 링크/스위트) | `v1.0.1` → **`v1.1.0`** |
| **`AdaXceed-Dense`** | 경량 Dense/VLM | `sm_89` (`ada;ampere;portable`) | `adx` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`HopperXceed`** *(신규)* | MoE + Dense | `sm_90a` (`hopper;ampere;portable`) | `vx` (+ 심볼릭 링크/스위트) | **`v1.1.0`** *(최초)* |
| **`HopperXceed-Dense`** *(신규)* | 경량 Dense/VLM | `sm_90a` (`hopper;ampere;portable`) | `hxd` + `vx` | **`v1.1.0`** *(최초)* |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/103a/120a/121a` (`blackwell;ampere;portable`) | `vx` (+ 심볼릭 링크/스위트) | `v1.0.1` → **`v1.1.0`** |
| **`BlackwellXceed-Dense`** | 경량 Dense/VLM | `sm_100a/103a/120a/121a` (`blackwell;ampere;portable`) | `bxd` + `vx` | `v1.0.1` → **`v1.1.0`** |
