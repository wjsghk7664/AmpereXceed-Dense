# AmpereXceed-Dense (`axd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong>
</p>

<p align="center">
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/version-v0.8.1-2563EB.svg" alt="Version v0.8.1" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/CUDA-Ampere%20sm__86%20%7C%20sm__80-76B900.svg" alt="CUDA Ampere sm_86 | sm_80" /></a>
  <a href="#2-rtx-a6000-96gb-tp2-nvlink-30-nv4-93-gbs-표준-벤치마크-결과"><img src="https://img.shields.io/badge/2%C3%97%20A6000%20NVLink-1852%20E2E%20%7C%202700%20dec%20(C%3D16)-9333EA.svg" alt="2x A6000 NVLink 1852 E2E | 2700 pure dec C=16" /></a>
  <a href="#2-rtx-3090-48gb-tp2-pcie-40-x16-non-nvlink-표준-벤치마크-결과"><img src="https://img.shields.io/badge/2%C3%97%20RTX%203090%20TP%3D2-1591%20E2E%20%7C%202342%20dec%20(C%3D16)-7C3AED.svg" alt="2x RTX 3090 TP=2 1591 E2E | 2342 pure dec C=16" /></a>
  <a href="#rtx-3090-24gb-sm_86-풀-vram-표준-벤치마크-결과"><img src="https://img.shields.io/badge/RTX%203090%2024GB-1305%20E2E%20%7C%201930%20dec%20(C%3D16)-059669.svg" alt="RTX 3090 24GB 1305 E2E | 1930 pure dec C=16" /></a>
  <a href="#rtx-3060-12gb-sm_86-표준-벤치마크-결과"><img src="https://img.shields.io/badge/RTX%203060%2012GB-80.7%20tok%2Fs%20무손실-0284C7.svg" alt="RTX 3060 12GB 80.7 tok/s" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**AmpereXceed-Dense (`axd`)**는 **NVIDIA Ampere** (`sm_86` RTX 30시리즈 / A4000–A6000 및 `sm_80` A100 / CMP 170HX) 전용 네이티브 C++20/CUDA 추론 엔진입니다.

**공식 `FITQ 1.0` (`.fitq`)**, **`FITQ-128` / `VTQ-128` (`.gguf`)**, **GGML 30종 전체 포맷(표준 28종 + `MXFP4` + `GGML_NVFP4`)**을 호스트/GPU 네이티브로 지원합니다:

- **네이티브 듀얼 GPU 텐서 병렬화 (`TP=2` + `DP=2 DFlash-2`)**: **NVLink 3.0 (`NV4`, `93 GB/s` P2P)**, **PCIe P2P (`PIX`/`PHB` ACS-off)**, **Non-P2P 소비자 PCIe 4.0 x16 Host-DMA** 전반에서 2단계 라이브 P2P 안전 검증·자동 롤백과 3단계 그래프 캡처 컬렉티브로 풀-VRAM 샤딩 서빙.
- **풀-VRAM 루프라인 극한 서빙**: 연속 배칭(`C=1..32`), 무복사 Paged Radix KV, 4-bit FP4-KV 상용 서빙.
- **네이티브 멀티모달 & 에이전트**: Gemma 4 및 Muse-Glimmer 비전·Thinking·Tool Calling 기본 지원.
- **극한 3-Way 하이브리드 오프로딩**: `Static VRAM || Async PCIe H2D DMA || Multi-NUMA AVX2 CPU` 동시 중첩.

### 주요 성능 요약

- **2× RTX A6000 96GB NVLink (`sm_86` GA102, `NV4` `93 GB/s` P2P, `v0.8.1`)** — [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) (`3Tier-P2P-F16`, 자동 `WoMode=row-sharded+AG2`):
  - **100% 무손실 Batched `DP=2 DFlash-2` (`C=16`, 기본 FP16 와이어)**: **`1,852.48 tok/s` E2E / `2,699.60 tok/s` 순수 디코드** (`T=0.0`, `115.8 tok/s/user`, `TTFT 42.9 ms`, `parity=16/16`, 동일 머신 Host-DMA 대비 **E2E `+53.9%` / 순수 디코드 `+47.9%`**), **`1,813.08 / 2,621.55 tok/s`** (`T=0.7`), **`1,091.73 / 1,434.14 tok/s`** (`code_c16`).
  - **순수 AR (`C=32`) & 순수 프리필 (`4K / 16K / 32K`)**: **`951.31 / 1,404.40 tok/s`** (`C=32`, `TTFT 44.1 ms`, `parity=16/16`, 동일 머신 Host-DMA 대비 **`+50.1%`**); **`4,000.8` (`cta=16`: `4,073.7`) / `3,799.0` / `3,570.6 tok/s`** (`1× A6000` 대비 **`1.74×–1.78×`**, 동일 머신 Host-DMA 대비 **`+67.2%`**).
  - **단일 스트림 `DFlash-2` (`T=0.0` / `T=0.7`)**: **`583.73 / 625.84 tok/s` (영문)** · **`581.09 / 623.74 tok/s` (한국어)** (`lossless=yes`).
- **2× GeForce RTX 3090 48GB (`sm_86`, `--parallel tp`, PCIe 4.0 x16 `PHB`, NVLink 미사용, `v0.8.1`)** — [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) (`WoMode=replicated+AG1`으로 스텝당 통신 `156 → 104회` 절감, GPU당 `13.3–14.8 GiB` 여유):
  - **100% 무손실 Batched `DP=2 DFlash-2` (`C=16`, 기본 `3Tier-F16`)**: **`1,590.70 tok/s` E2E / `2,342.11 tok/s` 순수 디코드** (`T=0.0`, `99.4 tok/s/user`, `parity=16/16`, `v0.8.0` 대비 **`+10.4%`**), **`1,562.21 / 2,280.61 tok/s`** (`T=0.7`), **`946.34 / 1,252.81 tok/s`** (`code_c16`). *(옵트인 `AXD_TP2_WIRE_I8=1`: `C=16` **`1,733.27 / 2,512.24 tok/s`**, `parity=16/16`.)*
  - **순수 AR (`C=32` & `M=1`) & 순수 프리필 (`TP=2` vs `PP=2` 동일 머신 실측 대결)**: **`845.62 / 1,262.64 tok/s`** (`C=32`, `parity=16/16`, `PP=2` 대비 **E2E `+58.1%` / 순수 디코드 `2.10×`**); **`60.88–62.82 tok/s`** (`M=1`, `PP=2` 대비 **`+37.5%–42.9%`**); `4K / 16K / 32K` INT8 KV **`3,495.9 / 3,287.5 / 3,111.2 tok/s`** (`PP=2` 대비 **`+44.8%–46.5%`**).
  - **단일 스트림 `DFlash-2` (`T=0.0` / `T=0.7`)**: **`579.16 / 609.14 tok/s` (영문)** · **`571.41 / 610.85 tok/s` (한국어)** (`lossless=yes`); **`128K`** FP4-KV에서도 GPU당 **`9.22 / 23.07 GiB`** (**GPU당 `+13.85 GiB` 여유**).
- **24GB GeForce RTX 3090 (`sm_86`, 풀-VRAM)** — NVFP4급 이상 고품질 [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) (`15.70 GiB` VRAM, 실효 `4.84 bpw`):
  - **다중 요청 연속 배칭 (`v0.7.1`, `C=1..16`, `390W` 정격 TDP)**:
    - **100% 무손실 Batched `DFlash-2` (`structured_c16`)**: **`1,305.26 tok/s` E2E / `1,929.65 tok/s` 순수 디코드** (`81.6 tok/s/user`, `parity=16/16`, `v0.7.0` 대비 **`+75.6%`**).
    - **100% 무손실 Batched `DFlash-2` (`code_c16`)**: **`771.63 tok/s` E2E / `1,031.21 tok/s` 순수 디코드** (`v0.7.0` 대비 **`+57.8%`**).
    - **순수 AR & 라이브 SSE (`C=16`)**: **`546.67 tok/s` E2E / `628.60 tok/s` 순수 디코드** (`C=1` 대비 **`14.3×`**, `parity=16/16`); 16-클라이언트 Keep-Alive SSE **`383.09 tok/s`**.
    - **4-bit `NVFP4+FWHT-32` Paged KV**: 16K 풀 **`243.1 MiB`** (INT8 대비 `-45.5%`), 무복사 Radix 접두사 공유로 `C=8` **`716.98 tok/s`** 달성.
  - **단일 스트림 피크 (`C=1`)**:
    - **100% 무손실(`--no-relax`) `DFlash-2`**: 최대 **`527.56 tok/s` (영문)** / **`525.42 tok/s` (한국어)**.
    - **순수 AR & 순수 프리필**: 순수 AR **`45.54–45.62 tok/s`** (실효 DRAM 루프라인 **`85.9%`**); **`4K / 16K / 32K`** **`2,527.2 / 2,375.8 / 2,223.2 tok/s`** (`284.5 TOP/s` FFN IMMA).
- **24GB GeForce RTX 3090 (`sm_86`, `350 W` 정격 TDP, 풀-VRAM, `v0.8.0` R2)** — [`AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) (`30.70B` Dense, `60L = 50 SWA + 10 Global K==V`, `13.75 GiB`, 실효 `3.84 bpw` + `DFlash` `756 MiB`):
  - **단일 스트림 (`C=1`)**:
    - **100% 무손실(`--no-relax`) `DFlash`**: 최대 **`376.77 tok/s` (영문)** / **`355.20 tok/s` (한국어 `T=0.0`, `368.49` `T=0.7`)** (`257.05` 영문 코드, `252.65` 한국어 코드, `227.28 tok/s` 한국어 JSON 스키마).
    - **순수 AR & 순수 프리필**: 순수 AR **`40.93–41.49 tok/s`**; **`4K / 16K / 32K`** INT8 KV **`1,449.3 / 1,207.0 / 998.5 tok/s`** (FP4 KV `1,362.9 / 1,092.0 / 867.2 tok/s`).
  - **다중 요청 연속 배칭 (`C=16`) 및 장문 컨텍스트**:
    - **Batched `DFlash`**: **`794.39 tok/s` E2E / `876.56 tok/s` 순수 디코드** (`structured_c16`, `T=0.0`, `mean_ttft 31.2 ms`, `parity=16/16`), **`778.86 / 858.52 tok/s`** (`T=0.7`), **`400.09 / 434.22 tok/s`** (`code_c16`, `C=8`).
    - **순수 AR & `128K` FP4-KV**: 순수 AR **`392.70 / 410.75 tok/s`** (`C=1` 대비 **`11.0×`**); `FP4-KV` `C=16` **`554.27 / 594.04 tok/s`**; **`128K`** 풀-VRAM (`17.94 GiB` 플래너 / `~18.05 GiB` 실구동, 일반 FP16 대비 `106.85 GiB` 절감).
- **12GB GeForce RTX 3060 (`sm_86`, PCIe 3.0 x16, Windows WDDM)** — **27.85B Dense 30B 모델** (`Muse-Glimmer-1.5-30B`):
  - **100% 무손실(`--no-relax`) `DFlash-2`**: 최대 **`80.68 tok/s` (영문)** / **`78.76 tok/s` (한국어)**.
  - **순수 AR & 순수 프리필**: 순수 AR **`11.39–12.72 tok/s`**, `4K–32K` 순수 프리필 **`534.6–598.8 tok/s`**.

**빠른 이동:** [FITQ 모델](#허깅페이스-fitq-멀티-모델-허브-원본--비검열) · [빠른 시작](#빠른-시작) · [RTX 3090 (Muse-Glimmer)](#rtx-3090-24gb-sm_86-풀-vram-표준-벤치마크-결과) · [RTX 3090 (Gemma 4 31B)](#6-gemma-4-31b-it-fitq_t3p5_t4-풀-vram-표준-벤치마크-350-w-정격-tdp-v080-r2) · [2× RTX 3090 (Non-P2P TP=2 vs PP=2)](#2-rtx-3090-48gb-tp2-pcie-40-x16-non-nvlink-표준-벤치마크-결과) · [2× A6000 NVLink (sm_86)](#2-rtx-a6000-96gb-tp2-nvlink-30-nv4-93-gbs-표준-벤치마크-결과) · [RTX 3060 12GB](#rtx-3060-12gb-sm_86-표준-벤치마크-결과) · [아키텍처](#핵심-아키텍처-및-ampere-최적화) · [프로브 · 플래너](#하드웨어-프로브-및-오프로드-플래너) · [라이선스](#라이선스)

<p align="center">
  <img src="docs/bench_sm86_rtx3090.png" alt="AmpereXceed-Dense RTX 3090 24GB 벤치마크" width="760" />
</p>

---

## 허깅페이스 FITQ 멀티 모델 허브 (원본 & 비검열)

**Muse-Glimmer-1.5-30B**, **Gemma 4 12B / 31B**, **Qwen3-32B**, **Llama-3.3-70B-Instruct** 사전 변환 **공식 `FITQ 1.0` (`.fitq`)** 및 **`FITQ-128` (`.gguf`)** 번들이 HuggingFace에 게시되어 있습니다.

- **포함 구성**: `DFlash` / `Companion` 투기 드래프터와 `SHA256SUMS.txt`가 번들되어 있으며, 전 모델군 실기 E2E 무손실(`lossless=yes`) 검증을 마쳤습니다.
- **`Llama-3.3-70B` 아웃라이어 흡수**: `tools/fitq128/convert_hf_gemma4_fitq.py`의 **Constant-RMS Norm Absorption**을 적용했습니다.
  - 양자화 전 FP32 수학적 동치(FP32 반올림 오차 범위 내)로 `37.48×` 프리놈 아웃라이어를 흡수했습니다.

| 모델군 | 변형 | 허깅페이스 저장소 | 양자화 티어 및 드래프터 | 권장 Ampere GPU |
| :--- | :--- | :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | 공식 `FITQ 1.0` (원본 · 4종) | [`4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) · [`5.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw) · [`3.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw) · [`16G-32k`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k) | `11.08 / 12.77 / 15.70 / 18.63 GiB` + `DFlash-2 VTQ_T4` `1.49 GB` | **1× / 2× RTX 3090 / 2× A6000 NVLink** (`TP=2 3090`: **`1,591 / 2,342`** · `NVLink`: **`1,852 / 2,700`** @ `C=16`) |
| **Muse-Glimmer-1.5-30B** | 공식 `FITQ 1.0` (무검열 · 4종) | [`4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw) · [`5.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw) · [`3.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw) · [`16G-32k`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k) | `16G-32k` `11.08` · `3.5bpw` `12.77` · `4.5bpw` `15.70` · `5.5bpw` `18.63 GiB` | **1× / 2× RTX 3090 24GB / 16GB / RTX 3060 12GB** (`fitq verify` 통과) |
| **Gemma 4 12B** | 공식 원본 | [`karwin7664/AX-Gemma-4-12B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) | `FITQ_T4` `5.73 GiB` · `FITQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **1× RTX 3060 12GB / 3090 24GB** 풀-VRAM + DFlash (`lossless=yes`) |
| **Gemma 4 12B** | 비검열 (Heretic) | [`karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) | `FITQ_T4` `5.73 GiB` · `FITQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **1× RTX 3060 12GB / 3090 24GB** 풀-VRAM + DFlash (`lossless=yes`) |
| **Gemma 4 31B** | 공식 원본 | [`karwin7664/AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) | `FITQ_T3` `12.05 GiB` · `FITQ_T3P5_T4` `13.75 GiB` + `DFlash` `756 MiB` | **1× RTX 3090 24GB** 풀-VRAM (**`376.8`** EN / **`355.2 tok/s`** KO, `794 E2E` @ `C=16`, `128K` FP4-KV) |
| **Gemma 4 31B** | 비검열 (Heretic) | [`karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) | `FITQ_T3` `12.05 GiB` · `FITQ_T3P5_T4` `13.75 GiB` + `DFlash` `756 MiB` | **1× RTX 3090 24GB** 풀-VRAM / **RTX 3060 12GB** 3-Way 하이브리드 |
| **Qwen3-32B** | 공식 원본 | [`karwin7664/AX-Qwen3-32B-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) | `FITQ_T3` `12.46` · `FITQ_T3P5_T4` `14.28 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **1× RTX 3090 24GB** 풀-VRAM / **RTX 3060 12GB** 하이브리드 |
| **Qwen3-32B** | 비검열 (Abliterated) | [`karwin7664/AX-Qwen3-32B-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) | `FITQ_T3` `12.46` · `FITQ_T3P5_T4` `14.28 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **1× RTX 3090 24GB** 풀-VRAM / **RTX 3060 12GB** 하이브리드 |
| **Llama-3.3-70B** | 공식 원본 | [`karwin7664/AX-Llama-3.3-70B-Instruct-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) | `FITQ_T3` `26.63 GiB` · `FITQ_T3P5_T4` `30.61 GiB` + `Llama-3.2-1B` `615 MiB` | **A6000 48GB / A100 80GB** 풀-VRAM / **RTX 3090 24GB** 3-Way 하이브리드 |
| **Llama-3.3-70B** | 비검열 (Abliterated) | [`karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) | `FITQ_T3` `26.63 GiB` · `FITQ_T3P5_T4` `30.61 GiB` + `Llama-3.2-1B` `615 MiB` | **A6000 48GB / A100 80GB** 풀-VRAM / **RTX 3090 24GB** 3-Way 하이브리드 |

#### 실기 E2E 검증 및 번들 참고

- **Muse-Glimmer 원본 (`4.5bpw`)**:
  - **1× RTX 3090 24GB**: **`527.6 tok/s`** EN / **`525.4 tok/s`** KO (`lossless=yes`), **`45.62 tok/s`** AR, **`2,527 / 2,223 tok/s`** 4K / 32K 프리필, **`1,305 E2E / 1,930 dec`** @ `C=16`.
  - **2× RTX 3090 48GB (`TP=2`, PCIe 4.0 x16 Non-NVLink, `v0.8.1`)**: **`1,591 E2E / 2,342 dec`** @ `C=16` (`DP=2 DFlash-2`, 옵트인 I8: **`1,733 / 2,512`**), **`3,496 / 3,111 tok/s`** 4K / 32K 프리필, **`845.6 / 1,262.6`** 순수 AR @ `C=32` (`lossless=yes`).
  - **2× RTX A6000 96GB NVLink (`TP=2`, `sm_86` `NV4` `93 GB/s`, `v0.8.1`)**: **`1,852 E2E / 2,700 dec`** @ `C=16` (`DP=2 DFlash-2`, `T=0.0`, `parity=16/16`), **`4,001 / 3,571 tok/s`** 4K / 32K 프리필 (`cta=16` `4,074`), **`951.3 / 1,404.4`** 순수 AR @ `C=32` (`lossless=yes`).
  - 티어별 VRAM 용량: `16G-32k` `11.08 GiB` · `3.5bpw` `12.77 GiB` · `4.5bpw` `15.70 GiB` · `5.5bpw` `18.63 GiB`.
- **Muse-Glimmer 무검열**: `OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` 기반 (`apache-2.0`, `1,645/1,645` 텐서 `fitq verify` 통과).
  - 티어별 파일 용량: `16G-32k` `11.08 GiB` (`13.83 GB`) · `3.5bpw` `12.77 GiB` (`15.63 GB`) · `4.5bpw` `15.70 GiB` (`18.78 GB`) · `5.5bpw` `18.63 GiB` (`21.93 GB`).
- **Gemma 4 12B (원본 & 비검열)**: RTX 3060 12GB / RTX 3090 24GB 풀-VRAM + `DFlash` 실기 E2E 무손실(`lossless=yes`) 검증 완료.
- **Gemma 4 31B (`FITQ_T3P5_T4`, `350W` RTX 3090 24GB, `v0.8.0` R2)**:
  - 원본: **`376.8 tok/s`** EN / **`355.2 tok/s`** KO (`lossless=yes`), **`41.49 tok/s`** AR, **`1,449 / 999 tok/s`** 4K / 32K 프리필, **`794.4 E2E / 876.6 dec`** @ `C=16`, 최대 **`128K`** FP4-KV.
  - 비검열 (Heretic): RTX 3090 24GB 동일 `13.75 GiB` / `128K` FP4-KV 구성 또는 RTX 3060 12GB 3-Way 하이브리드 (`lossless=yes` 검증).
- **Qwen3-32B (V100 실기 E2E 검증)**:
  - 원본: `FITQ_T3P5_T4` EN Code **`139.85 tok/s`**, `FITQ_T3` **`110.51 tok/s`**.
  - 비검열: `FITQ_T3` EN Code **`112.14 tok/s`** (`E[τ]=7.50`).
- **Llama-3.3-70B (V100 32GB 실기 E2E 검증)**:
  - 원본: `FITQ_T3` EN Code **`37.16 tok/s`** (`E[τ]=5.50`), KO Prose **`21.46 tok/s`**.
  - 비검열: `FITQ_T3` EN Code **`28.33 tok/s`** (`E[τ]=4.40`), KO Prose **`24.42 tok/s`**.

---

## 빠른 시작

### 1. 빌드 및 검증 (Windows / Linux)

**CUDA Toolkit 12.x / 13.x**, **CMake 3.24+**, **Ninja**, **C++20 컴파일러**(MSVC 2022 또는 GCC 13+ / Clang 16+)가 필요합니다.

#### Linux (`x86_64`)

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# 호스트 단위 테스트 (27/27) 및 실장비 GPU/CPU 커널 정합성 검증 (0 failures)
./build-cuda/axd-host-tests
./build-cuda/axd kcheck --device 0
```

#### Windows (`x64`, VS 2022 Native Tools PowerShell)

```powershell
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# 호스트 단위 테스트 (27/27) 및 실장비 GPU/CPU 커널 정합성 검증 (0 failures)
.\build-cuda\axd-host-tests.exe
.\build-cuda\axd.exe kcheck --device 0
```

### 2. 모델 준비 (`.fitq` 또는 `.gguf`)

- **방법 A — 공식 `FITQ 1.0` (`.fitq`)**: [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) 또는 [`wjsghk7664/fitq-Volta`](https://github.com/wjsghk7664/fitq-Volta) (`--single-node`)로 HuggingFace 원본을 `./models/muse_glimmer_fitq/model.fitq`로 양자화합니다.
- **방법 B — `FITQ-128` (`.gguf`)**: 내장 GPU 변환 스크립트로 HuggingFace safetensors에서 직접 변환합니다.

```bash
python3 tools/fitq128/convert_hf_muse_glimmer_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B ./models/muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf

python3 tools/fitq128/convert_hf_dflash_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B-assistant ./models/muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf
```

### 3. 무손실 추론 · 벤치마크 · OpenAI 서버 실행

> Windows PowerShell에서는 `./build-cuda/axd` 대신 `.\build-cuda\axd.exe`, 줄바꿈 `\` 대신 `` ` ``를 사용하세요.

```bash
# 1. 공식 FITQ 1.0 (.fitq) + DFlash-2 단일 프롬프트 실행 (100% 무손실 T=0.0)
./build-cuda/axd run \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf \
  --prompt "파이썬으로 반복적 이진 탐색(binary_search) 함수와 엣지 케이스 테스트를 작성해줘." \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --device 0

# 2. 순수 AR 디코드 (M=1, 드래프터 미사용)
./build-cuda/axd run \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter none --prompt-file /path/to/sparkdash_ko/code_c1.json \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# 3. TTFT 분리 순수 프리필 (4K / 16K / 32K, Best-of-3)
./build-cuda/axd vx-prefill \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter none --ctx 32832 \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --device 0

# 4. 상용 OpenAI HTTP/1.1 Keep-Alive + SSE 서버
#    (연속 배칭, Paged Radix KV, FP4-KV, LoRA, 멀티 GPU)
./build-cuda/axd serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --max-slots 16 --paged-kv-tokens 16384 --kv-mode int8 \
  --host 127.0.0.1 --port 8080 --ctx 8192 --no-relax --device 0
  # 옵션: --kv-mode fp4 | --devices 0,1 | --lora adapter.gguf:0.8
  #       --mmproj gemma4_mmproj.gguf --vision-tokens 280 | --allow-remote-images

# 5. 다중 요청 연속 배칭 벤치마크 (sparkDash C=1..16, Best-of-3, 비트 일치 검증)
./build-cuda/axd bench-serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --prompt-file /path/to/sparkdash/structured_c16.json \
  --concurrency 1,4,8,16 --max-slots 16 --paged-kv-tokens 16384 \
  --ctx 4096 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --verify-parity --device 0

# 6. 대화형 터미널 REPL (`axd chat`, /reset, /clear, /stats, /temp, /sys 지원)
./build-cuda/axd chat \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 8192 --device 0

# 7. 듀얼 GPU 네이티브 텐서 병렬화 (TP=2 + DP=2 DFlash-2, PCIe/NVLink 자동 감지)
./build-cuda/axd bench-serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --devices 0,1 --parallel tp --tp-link auto \
  --prompt-file /path/to/sparkdash/structured_c16.json \
  --concurrency 1,4,8,16 --max-slots 16 --ctx 4096 --max-tokens 256 \
  --temp 0.0 --no-relax --reps 3 --verify-parity
  # 선택적 INT8 압축 PCIe 통신 와이어(약 +10~18% 추가 가속, 옵트인): AXD_TP2_WIRE_I8=1
```

- `FITQ-128` `.gguf` 백엔드 실행 시 `--model ./models/muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf`로 동일한 단일 GPU 플래그를 사용할 수 있습니다(멀티 GPU GGUF는 `--parallel pp` 또는 `--parallel auto`를 사용하세요; `--parallel tp`는 네이티브 `FITQ 1.0` `.fitq` 모델 전용입니다).
- 표준 `sparkDash` EN / KO 프롬프트는 [`AmpereXceed`](https://github.com/wjsghk7664/AmpereXceed/tree/main/benchmarks/prompts/qwen4_35b) 저장소에 포함되어 있습니다.

---

## RTX 3090 24GB (`sm_86`) 풀-VRAM 표준 벤치마크 결과

정격 TDP **RTX 3090 24GB** (`sm_86`, 82 SMs, Linux TCC, `GDDR 836–839 GB/s`)에서 표준 **`sparkDash` EN** 및 **`sparkDash-KO`** 세트로 실측했습니다.

- **측정 조건**: **Best-of-3** (`--reps 3`), `--no-relax` 100% 무손실, 디코드 `--ctx 8192`, `4K / 16K / 32K` 순수 프리필 `axd vx-prefill --ctx 32832`.
- **대상 모델**: [`karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) (`27.85B` Dense, `52L`, `H=6656`, `FFN=19968`, 실효 `4.84 bpw`, 활성 VRAM `15.70 GiB` — **100% 풀-VRAM 상주**).
  - **양자화 구성**: `Attn=t5/t6`, `FFN=t4/t5`, `Head=plain8`.
- **투기 드래프터**: `muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf` (`5L`, `B=16`, `1.49 GB` VRAM 상주 `VTQ_T4`).
- **TDP 표기**: `r4.1`–`r6`은 정격 `350 W` RTX 3090 (`GDDR 836.2 GB/s`), 최종 `r8`은 정격 `390 W` AIB RTX 3090 (`GDDR 838.9 GB/s`)에서 측정되었습니다.

### 1. 순수 프리필 (`axd vx-prefill`, `4K / 16K / 32K`, Best-of-3)

- `M=512` FFN에서 **`284.5 TOP/s`** (RTX 3090 INT8 Tensor Core 물리 상한 ~100%)를 유지합니다.
- 48 KiB 이중 버퍼 `FlashPrefill` + `exp2f` + `sm_86` 풀레이트 `mma.f16.f16`으로 `32K`에서도 **`88.0%`** 처리량을 유지합니다.

| 입력 길이 | `r4.1` (`350W`) | `r6` (`350W`) | **최종 `r8` (`390W`)** | `r8` 소요 시간 | `r6` / `r4.1` 대비 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | `2,172.2 tok/s` | `2,274.4 tok/s` | **`2,527.2 tok/s`** | `1.62 s` | **`+11.1%`** / **`+16.3%`** |
| **`16K`** (`16,384 tok`) | `1,946.3 tok/s` | `2,046.5 tok/s` | **`2,375.8 tok/s`** | `6.90 s` | **`+16.1%`** / **`+22.1%`** |
| **`32K`** (`32,768 tok`) | `1,729.5 tok/s` | `1,799.7 tok/s` | **`2,223.2 tok/s`** | `14.74 s` | **`+23.5%`** / **`+28.6%`** |

### 2. 순수 AR 디코드 (`M=1`, `--drafter none`, `T=0.0`, 100% 무손실)

종단간 **실효 DRAM 루프라인 활용률 `85.9%`** 달성(실측 `21.92 ms/tok` vs 0-오버헤드 DRAM 이론 하한 `18.82 ms`; `LM Head 100%`, `VRAM FFN 93.1%`).

| 프롬프트 (`sparkDash` EN) | `r4.1` (`350W`) | `r6` (`350W`) | **최종 `r8` (`390W`)** | 지연 시간 | `r6` / `r4.1` 대비 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `structured_c1` (`1→200`) | `41.79 tok/s` | `43.57 tok/s` | **`45.62 tok/s`** | `21.92 ms/tok` | **`+4.7%`** / **`+9.2%`** |
| `code_c1` (`binary_search`) | `40.94 tok/s` | `43.04 tok/s` | **`45.55 tok/s`** | `21.95 ms/tok` | **`+5.8%`** / **`+11.3%`** |
| `prose_c1` (`hash-map`) | `41.05 tok/s` | `42.84 tok/s` | **`45.54 tok/s`** | `21.96 ms/tok` | **`+6.3%`** / **`+10.9%`** |

### 3. 무손실 `DFlash-2` (`M=16`, `sparkDash` EN & `sparkDash-KO`, `T=0.0` & `T=0.7`, `20/20 lossless=yes`)

20개 케이스 평균 라운드 시간을 `33.43 ms`(`r6`)에서 **`30.95 ms`(`r8`, `+8.0%`)**로 단축(`Target M=16`: `28.33 → 26.03 ms`, `DFlash-2`: `5.45 → 5.25 ms`).

| 세트 및 프롬프트 | 유형 | `T=0.0` (`r8`, Best-of-3) | `E[τ]` (`T=0.0`) | `T=0.7` (`r8`, Best-of-3) | `E[τ]` (`T=0.7`) | 무손실 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `sparkDash` EN — `structured_c1` | 구조화 | **`527.56 tok/s`** | `15.94` | **`521.55 tok/s`** | `15.94` | 100% |
| `sparkDash` EN — `code_c1` | 코드 | **`417.03 tok/s`** | `12.14` | **`473.71 tok/s`** | `14.50` | 100% |
| `sparkDash` EN — `prose_c1` | 산문 | **`139.75 tok/s`** | `4.25` | **`157.43 tok/s`** | `4.81` | 100% |
| `sparkDash` EN — `json_c1` | 자유 JSON | **`232.59 tok/s`** | `7.08` | **`288.21 tok/s`** | `9.81` | 100% |
| `sparkDash` EN — `json_guided_c1` | JSON 스키마 | **`233.51 tok/s`** | `7.29` | **`272.24 tok/s`** | `8.50` | 100% |
| `sparkDash-KO` — `structured_c1` | 구조화 (KO) | **`525.42 tok/s`** | `15.94` | **`520.30 tok/s`** | `15.94` | 100% |
| `sparkDash-KO` — `code_c1` | 코드 (KO) | **`397.73 tok/s`** | `11.59` | **`393.00 tok/s`** | `11.59` | 100% |
| `sparkDash-KO` — `prose_c1` | 산문 (KO) | **`107.13 tok/s`** | `3.23` | **`95.99 tok/s`** | `2.93` | 100% |
| `sparkDash-KO` — `json_c1` | 자유 JSON (KO) | **`238.43 tok/s`** | `7.97` | **`333.98 tok/s`** | `10.20` | 100% |
| `sparkDash-KO` — `json_guided_c1` | JSON 스키마 (KO) | **`233.95 tok/s`** | `8.23` | **`326.76 tok/s`** | `10.20` | 100% |

### 4. 다중 요청 연속 배칭 (`v0.7.1`, `C=1..16`, Paged Radix KV & 4-bit FP4-KV)

<p align="center">
  <img src="docs/bench_sm86_rtx3090_batch.png" alt="AmpereXceed-Dense v0.7.1 RTX 3090 다중 요청 연속 배칭 및 FP4-KV 벤치마크" width="760" />
</p>

- **측정 환경**: 정격 **`390 W` RTX 3090 24GB** (`sm_86`, Linux TCC, `GDDR 837.5 GB/s`, `15.37–17.77 GiB` 100% 풀-VRAM).
- **실행 조건**: `axd bench-serve --max-slots 16 --paged-kv-tokens 16384 --ctx 4096 --max-tokens 256 --no-relax --reps 3` · 공식 **`sparkDash` `structured_c16.json` 및 `code_c16.json`**.
- **표기 기준**: **종단간 집계(`E2E`, 배치 프리필 포함)**와 **순수 디코드(`Pure Dec`, 정상상태 디코드 구간)**를 함께 표기합니다.

#### 4a. `sparkDash` `structured_c16` & `code_c16` — 순수 AR vs 100% 무손실 Batched `DFlash-2` (`INT8 Paged+Radix KV`, `445.8 MiB`)

| 워크로드 (`sparkDash`) | 동시성 | 순수 AR (`T=0.0`, E2E / 순수 디코드) | Batched `DFlash-2` (`T=0.0`, E2E / 순수 디코드) | `E[τ]` (`T=0.0`) | Batched `DFlash-2` (`T=0.7`, E2E / 순수 디코드) | `E[τ]` (`T=0.7`) | 무손실 / 패리티 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `43.57 / 44.09 tok/s` | **`437.47 / 520.06 tok/s`** | `15.94` | **`435.99 / 516.82 tok/s`** | `15.94` | 100% (`1/1`) |
| **`structured_c16`** | **`C=4`** | `160.81 / 167.06 tok/s` | **`910.05 / 1,184.99 tok/s`** (`227.5/u`) | `15.94` | **`899.06 / 1,163.86 tok/s`** | `15.94` | 100% (`4/4`) |
| **`structured_c16`** | **`C=8`** | `305.44 / 329.28 tok/s` | **`1,167.77 / 1,654.68 tok/s`** (`146.0/u`) | `15.94` | **`1,149.75 / 1,614.53 tok/s`** | `15.94` | 100% (`8/8`) |
| **`structured_c16`** | **`C=16`** | **`546.67 / 628.60 tok/s`** (**`14.3×`** 디코드) | **`1,305.26 / 1,929.65 tok/s`** (`81.6/u`) | `15.94` | **`1,277.68 / 1,869.41 tok/s`** (`79.9/u`) | `15.94` | 100% (`16/16`) |
| **`code_c16`** | **`C=1`** | `43.67 / 44.23 tok/s` | **`360.53 / 417.14 tok/s`** | `12.75` | **`306.41 / 459.14 tok/s`** | `14.50` | 100% |
| **`code_c16`** | **`C=4`** | `159.91 / 167.45 tok/s` | **`607.16 / 743.85 tok/s`** (`151.8/u`) | `10.62` | **`526.48 / 650.25 tok/s`** | `10.65` | 100% |
| **`code_c16`** | **`C=8`** | `301.92 / 330.06 tok/s` | **`725.68 / 923.96 tok/s`** (`90.7/u`) | `9.86` | **`685.11 / 878.83 tok/s`** | `9.96` | 100% |
| **`code_c16`** | **`C=16`** | **`487.81 / 573.98 tok/s`** (**`13.0×`** 디코드) | **`771.63 / 1,031.21 tok/s`** (`48.2/u`) | `9.83` | **`758.69 / 995.16 tok/s`** (`47.4/u`) | `9.56` | 100% |

**Ampere 고동시성 스케일링 전면 최적화 (`v0.7.1`, `C=16` E2E `+75.6%` / 순수 디코드 `2.6×`)**:

- **`2×4` 워프 타일 `128×128×64` FITQ IMMA + SM-Wave Split-K**:
  - 기존 `8×1` `K=32` 커널을 XOR-스위즐 더블버퍼 SMEM `sm.a[2][128][64]` + `cp.async` `sm.b[2][128][64]` 구조로 교체했습니다.
  - 단일 `__syncthreads()`당 32 IMMA와 FITQ 디코드를 완전 중첩합니다(B-SMEM 트래픽 4배 절감, 배리어 2배 절감, 레지스터 스필 `0 B`).
  - `K >= 12288`(`FFN Down`)용 SM-wave Split-K를 적용해 `M=256` 타깃 디코드를 **`102.6 ms`**(`attn 24.7 ms`, `vram_ffn 72.5 ms`, `head 3.3 ms`)까지 단축했습니다.
- **배치 프리필 + `max_batch=1024` + 안티-스태거 버스트 병합**:
  - `k_flash_batch_prefill_m16n8k16_d128_sm86`으로 다중 슬롯 프리필을 1~3회 텐서코어 패스로 압축합니다.
  - `C=16` 전 슬롯을 100% 락스텝(`avg_C=16.00`)으로 디코드에 진입시켜 프리필 지연을 약 2배 단축했습니다.
- **네이티브 Ampere `VTQ_T4` `64×64` IMMA + 퓨즈드 Plain8 LM-Argmax + 비동기 탭 중첩**:
  - 드래프터 스칼라 `dp4a` 병목과 202K 어휘 `d_logits` 글로벌 메모리 트래픽(`head 2.8–3.3 ms` @ `M=64..256`)을 전면 제거했습니다.
  - 타깃 탭→드래프터 동기화 대기를 제거해 `C=4` 드래프트를 `13.5 → 9.8 ms/rnd`로 단축했습니다.

#### 4b. 4-bit `NVFP4-E2M1 + FWHT-32` KV 캐시 (`--kv-mode fp4`) + 무복사 Radix 접두사 공유

- **실행 조건**: `code_c16.json`에 `--kv-mode fp4 --paged-kv-tokens 16384 --shared-prefix-repeats 4` 적용.
- **KV 메모리 절감**: 16슬롯 KV 풀 VRAM이 **`243.1 MiB`**로 감소(**INT8 `445.8 MiB` 대비 `-45.5%`**, **일반 FP16 `3.25 GiB` 대비 `-92.7%`**).
- **접두사 재사용 효과**: `C=16` 접두사 **`4,352 tok`**를 무복사 재사용(`50.9–58.0%` 적중률, `v0.7.0` 대비 `C=8` **`+55.3%`**, `C=16` **`+42.8%`**).

| 동시성 | `FP4-KV` 순수 AR (`T=0.0`, E2E / 순수 디코드) | `FP4-KV` Batched `DFlash-2` (`T=0.0`, E2E / 순수 디코드) | `E[τ]` (`DFlash-2`) | 요청당 분할 프리필 | 재사용 접두사 토큰 | Paged Radix 적중률 |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C=1`** | `40.64 / 40.67 tok/s` | **`312.61 / 321.71 tok/s`** | `12.14` | **`26.1 ms`** | `272 tok` | `42.1–58.0%` |
| **`C=8`** | `244.32 / 245.13 tok/s` | **`716.98 / 730.24 tok/s`** (`89.6/u`) | `11.61` | **`6.9 ms`** | `2,176 tok` | `48.8–51.1%` |
| **`C=16`** | `410.94 / 413.36 tok/s` | **`655.04 / 662.86 tok/s`** (`40.9/u`) | `10.23` | **`5.3 ms`** | **`4,352 tok`** | `50.9–52.2%` |

**라이브 `axd serve` v0.7.1 상용 기능 E2E 검증 (`10/10 PASS`, RTX 3090 24GB)**:

- **단일 HTTP/1.1 Keep-Alive 핵심**: `/health`, `/v1/models`, `/tokenize`+`/detokenize` 왕복, `/slots` (`16`슬롯), `/metrics` (Prometheus).
- **OpenAI API 커버리지**: `/v1/embeddings` (`batch=2`, `dim=6656`, L2 norm `1.00000`) 및 `/v1/chat/completions` (`n=2`, `logprobs=true`, `top_logprobs=5`).
  - `/v1/completions` 다중 프롬프트 및 토큰 ID 배열도 실기 검증했습니다.
- **Tool Calling & 스키마 공존**: 강제 문법 제약 Tool Calling + `response_format` 공존(`{"city":"Seoul","unit":"celsius"}`).
- **동시 SSE & 즉시 취소**: **16-클라이언트 동시 Keep-Alive SSE (`383.09 tok/s` 종단간 HTTP SSE, `v0.7.0` 대비 `+36.9%`)**.
  - 클라이언트 연결 끊김 즉시 취소 검증 완료(`axd_requests_cancelled_total=1`, `active_slots=0`).

### 5. 24GB 풀-VRAM 배치 및 최대 KV 캐시 용량 (`Muse-Glimmer 30B 4.5bpw`)

- **하이브리드 KV 배치**: 52레이어 중 **39개 SWA 레이어(`W=2048`)** 링 버퍼(`~52 MiB` INT8 / `~29 MiB` FP4 고정).
  - **13개 Global 레이어**: INT8 (`6.60 KiB/tok`) 또는 4-bit `NVFP4+FWHT-32` (`3.66 KiB/tok`).
- **일반 FP16 대비 절감**: 최대 **7.7배(INT8)** 또는 **13.9배(FP4)** 절감(`52.00 GiB → 6.75 GiB` INT8 / **`3.74 GiB` FP4** @ 1M).
- **고정 드래프터 점유**: `DFlash-2` 5레이어도 전부 SWA(`W=2048`)이므로 문맥 길이와 무관하게 **`1.57 GiB` (`1,605.7 MiB`) 고정**입니다.
- **고정 VRAM 점유**: **`14.81 GiB`** (Pure AR: 가중치 `14.45 GiB` + 워크스페이스 `0.36 GiB`) / **`16.38 GiB`** (`DFlash-2` 포함).
- **KV 캐시 여유 용량**: Linux (`23.05 GiB` 가용) **`8.24 GiB`** (Pure AR) / **`6.67 GiB`** (`DFlash-2` ON) · Windows WDDM (`~22.1 GiB` 가용) **`7.29 GiB` / `5.72 GiB`**.

| 문맥 길이 (`ctx`) | **FP4 KV (`--kv-mode fp4`)** | INT8 KV (`axd` 기본) | FP16 SWA KV | 일반 FP16 KV | `DFlash-2` 총합 (INT8 / FP4) | 24GB 풀-VRAM 여유 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`8K`** (`8,192`) | **`0.06 GiB`** | `0.10 GiB` | `0.20 GiB` | `0.41 GiB` | `16.48 / 16.44 GiB` | 여유 `+6.6 GiB` |
| **`32K`** (`32,768`) | **`0.14 GiB`** | `0.26 GiB` | `0.50 GiB` | `1.62 GiB` | `16.64 / 16.52 GiB` | 여유 `+6.5 GiB` |
| **`128K`** (`131,072`) | **`0.49 GiB`** | `0.89 GiB` | `1.72 GiB` | `6.50 GiB` | `17.27 / 16.87 GiB` | 여유 `+6.2 GiB` |
| **`256K`** (`262,144`) | **`0.96 GiB`** | `1.73 GiB` | `3.35 GiB` | `13.00 GiB` | `18.10 / 17.34 GiB` | 여유 `+5.7 GiB` |
| **`512K`** (`524,288`) | **`1.89 GiB`** | `3.40 GiB` | `6.60 GiB` | ~~`26.00 GiB`~~ | `19.78 / 18.27 GiB` | **Win/Linux 여유** |
| **`1M`** (`1,048,576`) | **`3.74 GiB`** | `6.75 GiB` | `13.10 GiB` | ~~`52.00 GiB`~~ | **`20.12 GiB` (FP4 + DFlash-2!)** | **Win/Linux 1M DFlash-2 가능(FP4) · AR 1M(INT8)** |

- **FP16 KV (`--kv-f16`)**: 24GB 풀-VRAM에서 **`DFlash-2` 최대 `518K` / Pure AR `641K`** (Windows `443K` / `567K`)까지 구동 가능합니다.
- **4-bit `FP4 KV`**: `DFlash-2`를 켠 상태로도 **Win/Linux 모두 `1M+` 컨텍스트(Linux `~1.8M` / Windows `~1.5M`)**가 여유롭게 들어갑니다.

### 6. Gemma 4 31B IT (`FITQ_T3P5_T4` 풀-VRAM 표준 벤치마크, `350 W` 정격 TDP, `v0.8.0` R2)

정격 **`350 W` RTX 3090 24GB** (`sm_86`, 82 SMs, Linux TCC, `GDDR 835–837.5 GB/s`, 가용 VRAM `23.10 GiB`, 열 스로틀링 0회)에서 실측했습니다.

- **측정 조건**: 표준 **`sparkDash` EN** 및 **`sparkDash-KO`** (**Best-of-3**, `--reps 3`, `--no-relax` 100% 무손실, `--kv-mode int8` & `--kv-mode fp4`, 디코드 `--ctx 8192`, 순수 프리필 `axd vx-prefill --ctx 32832`).
- **대상 모델**: [`karwin7664/AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) — `gemma4_31b_it_fitq_t3p5_t4.gguf` (`30.70B` Dense, `60L = 50 Local SWA (D=256) + 10 Global K==V (D=512)`, Tied Head).
  - **양자화 및 점유**: `Attn=FITQ_T4`, `LocalFFN=FITQ_T3P5`, `GlobalFFN=FITQ_T4`, 실효 `3.84 bpw`, 가중치 `13.74 GiB` / 파일 `13.75 GiB` (**100% 풀-VRAM 상주**).
- **투기 드래프터**: `gemma4_31b_it_dflash_fitq_t4.gguf` (`5L`, `B=16`, 파일 `756 MiB`, VRAM 점유 단일 슬롯 `963.7 MiB` / 16슬롯 `1,895.4 MiB`).

#### 6a. 순수 프리필 (`axd vx-prefill`, `INT8` & `FP4` KV, `max_batch=4096`) 및 24GB 풀-VRAM 최대 컨텍스트 용량

Ampere `sm_86` 텐서 코어 `D=256/512` `FlashPrefill` (`axd kcheck` Suite 9 실측 **`5.8×` / `2.7×`**) 및 R2 Zero-SMEM `QKV-Prep` · `4-Norm` · `GeGLU`(`K=21504`) · `2×4` `128×128×64` IMMA 융합 실측치입니다.

| 입력 길이 (`axd vx-prefill`) | INT8 KV (`1,959.1 MiB`, Best-of-3) | INT8 소요 시간 | FP4 KV (`1,068.6 MiB`, Best-of-3) | FP4 소요 시간 |
| :--- | ---: | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | **`1,449.3 tok/s`** | `2.83 s` (`2,826.14 ms`) | **`1,362.9 tok/s`** | `3.01 s` (`3,005.26 ms`) |
| **`16K`** (`16,384 tok`) | **`1,207.0 tok/s`** | `13.57 s` (`13,574.16 ms`) | **`1,092.0 tok/s`** | `15.00 s` (`15,003.48 ms`) |
| **`32K`** (`32,768 tok`) | **`998.5 tok/s`** | `32.82 s` (`32,815.83 ms`) | **`867.2 tok/s`** | `37.78 s` (`37,784.83 ms`) |

| 문맥 길이 (`ctx`) 및 KV 모드 (`axd plan`, `DFlash` ON) | KV 캐시 VRAM | 일반 FP16 KV 대비 절감 | 총 VRAM (`23.10 GiB` Linux) | 24GB 풀-VRAM 여유 |
| :--- | ---: | ---: | ---: | :---: |
| **`8K`** (`8,192`, INT8 KV — 실구동) | `966.5 MiB` | `5.93 GiB` (vs `6.88 GiB`) | `15.84 GiB` (`+7.26 GiB` 여유) | **Win/Linux 여유** |
| **`8K`** (`8,192`, **FP4 KV** — 실구동) | **`527.2 MiB`** | **`6.36 GiB`** (vs `6.88 GiB`) | **`15.41 GiB`** (`+7.69 GiB` 여유) | **Win/Linux 여유** |
| **`32K`** (`32,768`, INT8 KV) | `1,956.5 MiB` | `25.59 GiB` (vs `27.50 GiB`) | `16.70 GiB` (실구동 `~16.81 GiB`) | **Win/Linux 여유** |
| **`64K`** (`65,536`, INT8 KV) | `3,276.5 MiB` | `51.80 GiB` (vs `55.00 GiB`) | `17.98 GiB` (실구동 `~18.09 GiB`) | **Win/Linux 여유** |
| **`64K`** (`65,536`, **FP4 KV**) | **`1,787.2 MiB`** | **`53.25 GiB`** (vs `55.00 GiB`) | **`16.53 GiB`** (실구동 `~16.64 GiB`) | **Win/Linux 여유** |
| **`128K`** (`131,072`, **FP4 KV**) | **`3,227.2 MiB`** | **`106.85 GiB`** (vs `110.00 GiB`) | **`17.94 GiB`** (실구동 `~18.05 GiB`) | **24GB 내 +5.0 GiB 여유!** |

#### 6b. 단일 스트림 순수 AR (`M=1`) 및 100% 무손실 `DFlash` (`M=16`, `sparkDash` EN & `sparkDash-KO`, `T=0.0` & `T=0.7`)

- **무손실 검증**: **`DFlash` 20/20 전 케이스(`T=0.0` 10종 + `T=0.7` 10종)**와 순수 AR 7종 모두 **`100% lossless=yes`** 통과했습니다.
- **R2 극한 최적화 성과**: 단일 스트림 `DFlash` 처리량이 EN/KO 전반에서 **`+10.4% ~ +24.6%`** 상승했습니다(`structured_c1`: `336.77 → 376.77`, `code_c1`: `219.16 → 257.05`, `prose_c1`: `98.20 → 119.38`, `KO prose_c1`: `67.10 → 83.60 tok/s`).

| 세트 및 프롬프트 | 유형 | 순수 AR (`M=1`, `T=0.0`) | `DFlash` `M=16` (`T=0.0`, Best-of-3) | `E[τ]` (`T=0.0`) | AR 대비 | `DFlash` `M=16` (`T=0.7`, Best-of-3) | `E[τ]` (`T=0.7`) | 무손실 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sparkDash` EN — `structured_c1` | 구조화 | `41.49 tok/s` | **`376.77 tok/s`** | `13.42` | **`9.08×`** | **`372.76 tok/s`** | `13.42` | 100% |
| `sparkDash` EN — `code_c1` | 코드 | `41.14 tok/s` | **`257.05 tok/s`** | `8.79` | **`6.25×`** | **`236.70 tok/s`** | `8.50` | 100% |
| `sparkDash` EN — `prose_c1` | 산문 | `40.96 tok/s` | **`119.38 tok/s`** | `3.70` | **`2.91×`** | **`93.62 tok/s`** | `3.40` | 100% |
| `sparkDash` EN — `json_c1` | 자유 JSON | `40.93 tok/s` | **`181.39 tok/s`** | `6.22` | **`4.43×`** | **`167.77 tok/s`** | `6.07` | 100% |
| `sparkDash` EN — `json_guided_c1` | JSON 스키마 (유효) | `40.93 tok/s` | **`169.54 tok/s`** | `5.43` | **`4.14×`** | **`143.56 tok/s`** | `4.81` | 100% |
| `sparkDash-KO` — `structured_c1` | 구조화 (KO) | `41.07 tok/s` | **`355.20 tok/s`** | `12.75` | **`8.65×`** | **`368.49 tok/s`** | `13.42` | 100% |
| `sparkDash-KO` — `code_c1` | 코드 (KO) | `40.93 tok/s` | **`252.65 tok/s`** | `8.79` | **`6.17×`** | **`241.94 tok/s`** | `8.79` | 100% |
| `sparkDash-KO` — `prose_c1` | 산문 (KO) | — | **`83.60 tok/s`** | `2.60` | **`~2.04×`** | **`58.10 tok/s`** | `2.14` | 100% |
| `sparkDash-KO` — `json_c1` | 자유 JSON (KO) | — | **`187.58 tok/s`** | `6.54` | **`~4.58×`** | **`177.99 tok/s`** | `6.54` | 100% |
| `sparkDash-KO` — `json_guided_c1` | JSON 스키마 (KO, 유효) | — | **`227.28 tok/s`** | `7.97` | **`~5.55×`** | **`215.48 tok/s`** | `7.73` | 100% |

#### 6c. 다중 요청 연속 배칭 (`axd bench-serve`, `C=1..16`, `INT8` & `FP4` Paged Radix KV)

- **실행 명령**: `axd bench-serve --max-slots 16 --paged-kv-tokens 8192 --ctx 4096 --max-tokens 256 --no-relax --reps 3 --verify-parity`.
- **VRAM 점유 & R2 성과**: 순수 AR `17.90 GiB` / Batched DFlash INT8 `19.75 GiB` / FP4 `18.02 GiB` (16슬롯 INT8 Paged KV `3,913.6 MiB`, 일반 FP16 `55.00 GiB` 대비 `51.18 GiB` 절감). R2 최적화로 `C=16` E2E 처리량이 **`+25.2%`** (`634.50 → 794.39 tok/s`) 상승하고 평균 TTFT가 **`2.48×`** (`77.4 → 31.2 ms`) 단축되었습니다.

| 워크로드 (`sparkDash`, `INT8 PagedRadix`) | 동시성 | 순수 AR (`T=0.0`, E2E / 순수 디코드) | Batched `DFlash` (`T=0.0`, E2E / 순수 디코드) | `E[τ]` (`T=0.0`) | Batched `DFlash` (`T=0.7`, E2E / 순수 디코드) | 평균 TTFT (AR / DFlash) | 무손실 / `C=1` 패리티 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `37.26 / 37.44 tok/s` | **`311.27 / 334.60 tok/s`** | `12.75` | **`323.38 / 348.54 tok/s`** | `60.0 / 60.2 ms` | 100% (`1/1` / `1/1`) |
| **`structured_c16`** | **`C=4`** | `136.86 / 139.19 tok/s` | **`614.23 / 674.49 tok/s`** (`153.6/u`) | `13.42` | **`606.06 / 665.04 tok/s`** | `38.5 / 38.6 ms` | 100% (`4/4` / `4/4`) |
| **`structured_c16`** | **`C=8`** | `249.61 / 256.67 tok/s` | **`759.29 / 836.46 tok/s`** (`94.9/u`) | `13.51` | **`746.51 / 821.55 tok/s`** | `32.1 / 32.2 ms` | 100% (`8/8` / `8/8`) |
| **`structured_c16`** | **`C=16`** | **`392.70 / 410.75 tok/s`** (**`11.0×`** 디코드) | **`794.39 / 876.56 tok/s`** (`49.7/u`) | `13.47` | **`778.86 / 858.52 tok/s`** (`48.7/u`) | **`31.1 / 31.2 ms`** | 100% (**`16/16` / `16/16`**) |
| **`code_c16`** | **`C=1`** | `36.66 / 37.06 tok/s` | **`232.67 / 255.28 tok/s`** | `9.81` | **`202.16 / 218.61 tok/s`** | `100.9 / 101.2 ms` | 100% (`1/1` / `1/1`) |
| **`code_c16`** | **`C=4`** | `132.77 / 136.67 tok/s` | **`314.84 / 339.48 tok/s`** (`78.7/u`) | `7.73` | **`306.31 / 329.76 tok/s`** | `62.3 / 61.9 ms` | 100% (`2/4` / `2/4`) |
| **`code_c16`** | **`C=8`** | `238.65 / 249.85 tok/s` | **`400.09 / 434.22 tok/s`** (`50.0/u`) | `7.73` | **`376.88 / 406.92 tok/s`** | `52.1 / 52.3 ms` | 100% (`5/8` / `7/8`) |
| **`code_c16`** | **`C=16`** | **`364.96 / 390.98 tok/s`** (**`10.5×`** 디코드) | **`367.74 / 394.72 tok/s`** (`23.0/u`) | `6.73` | **`360.86 / 386.83 tok/s`** (`22.6/u`) | `48.7 / 49.1 ms` | 100% (`11/16` / `13/16`) |
| **`structured_c16` (`FP4-KV`)** | **`C=8` / `C=16`** | — | **`538.43 / 576.14`** · **`554.27 / 594.04 tok/s`** | `12.52` / `12.40` | *(단일 FP4: `300.16` 구조화 / `209.82` 코드)* | `32.8 / 32.4 ms` | 100% (`lossless=yes`) |

- **무손실 & `structured_c16` 패리티**: 전 구간 `lossless=yes`이며 `structured_c16`은 `C=1..16` 전 슬롯 `100%` 비트-일치(`16/16`)를 달성했습니다.
- **`code_c16` 참고 (`C>=4`)**: 일부 슬롯(`C=16` 기준 `AR 11/16`, `DFlash 13/16`) 차이는 `M=1` GEMV와 배치 `M>=4` 텐서코어 GEMM 간 FP32 누적 순서에 따른 근소 로짓 동률 분기에서 기인합니다.

---

## 2× RTX 3090 48GB (`TP=2`, PCIe 4.0 x16 Non-NVLink) 표준 벤치마크 결과

소비자용 듀얼 GPU **`2× RTX 3090 48GB`** 노드(`sm_86`, 양쪽 정격 **`350 W / 350 W`** TDP, Linux TCC, `GDDR 843 GB/s`, `PCIe 4.0 x16` `26.7 GB/s`, **`PHB` Non-P2P 연결 — NVLink 미사용**, GPU당 가용 `23.07 GiB` / 총 `46.15 GiB`, 측정 전·후 스로틀링 0회)에서 **[`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** + `DFlash-2`(`VTQ_T4`)를 `--devices 0,1 --parallel tp --tp-link auto`로 실측했습니다(**Best-of-3**, `--reps 3`, `--no-relax` 100% 무손실, **`v0.8.1`**).

- **100% 무손실 기본 통신 (`Link=PCIe-Host-DMA`, `Wire=3Tier-Host-F16`, `WoMode=replicated+AG1`)**: 2단계 라이브 P2P 안전 게이트가 Non-P2P 환경에서 강제 `--tp-link p2p`를 안전하게 거부하고 실패 시 피어 액세스를 자동 롤백하며, `--tp-link auto`는 호스트 동기화 없는 3단계 그래프 캡처 `PCIe-Host-DMA`로 폴백합니다. Non-NVLink 링크에서는 `Wo` 복제(`~0.44 GiB/GPU`)로 52개 2차 `AllGather(n_embd/2)`를 제거(**스텝당 통신 `156 → 104회`**, `attn_comm` **`-53%`**)하며, 다중 슬롯 서빙 시 **듀얼 GPU 데이터 병렬 `DFlash-2` (`DP=2`)**가 GPU 간 통신 0으로 자동 활성화됩니다.

### 1. 순수 프리필 (`axd vx-prefill`, `4K / 16K / 32K`) 및 Non-P2P `TP=2` vs `PP=2` 실측 대결

검증된 `350 W` `2× RTX 3090` (`PHB` Non-P2P, INT8 KV, Best-of-3) 동일 머신 비교:

| 입력 길이 (`axd vx-prefill`) | 동일 머신 **`PP=2`** (`--parallel pp`) | `v0.8.0` `TP=2` (`row-sharded+AG2`) | **`v0.8.1` `TP=2` (`replicated+AG1`)** | `v0.8.1` vs `v0.8.0` | **`TP=2` vs `PP=2`** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | `2,413.8 tok/s` (`1.70 s`) | `3,195.0 tok/s` (`1.28 s`) | **`3,495.9 tok/s`** (`1.17 s`) | **`+9.4%`** | **`+44.8%`** |
| **`16K`** (`16,384 tok`) | `2,269.0 tok/s` (`7.22 s`) | `3,055.8 tok/s` (`5.36 s`) | **`3,287.5 tok/s`** (`4.98 s`) | **`+7.6%`** | **`+44.9%`** |
| **`32K`** (`32,768 tok`) | `2,123.5 tok/s` (`15.43 s`) | `2,917.4 tok/s` (`11.23 s`) | **`3,111.2 tok/s`** (`10.53 s`) | **`+6.6%`** | **`+46.5%`** |

### 2. 순수 AR (`M=1`, `TP=2` vs `PP=2`) 및 단일 스트림 무손실 `DFlash-2` (`M=16`, 영문·한국어 `20/20 lossless=yes`)

Non-P2P `2× RTX 3090`에서 **`TP=2 Host-DMA (replicated+AG1)`는 모든 `M=1` AR 프롬프트에서 `PP=2`를 `+37.5% ~ +42.9%` 상회**하며(`60.88–62.82` vs `43.88–44.29 tok/s`, 토큰 출력 100% 일치), 단일 스트림 `DFlash-2`는 영문 **`579.16 / 609.14 tok/s`**·한국어 **`571.41 / 610.85 tok/s`**에 도달했습니다:

| 세트 및 프롬프트 | 유형 | 동일 머신 **`PP=2`** (`T=0.0`) | **`2× 3090` `TP=2` (`T=0.0`, Best-of-3)** | `E[τ]` (`T=0.0`) | `TP` vs `PP` | **`2× 3090` `TP=2` (`T=0.7`, Best-of-3)** | `E[τ]` (`T=0.7`) | 무손실 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sparkDash` EN — `structured_c1` (AR) | 순수 AR (`M=1`) | `43.95 tok/s` | **`62.82 tok/s`** | `1.00` | **`+42.9%`** | — | — | 100% |
| `sparkDash` EN — `code_c1` / `prose_c1` (AR) | 순수 AR (`M=1`) | `44.16 / 43.88` | **`61.64 / 62.35 tok/s`** | `1.00` | **`+39.6% / +42.1%`** | — | — | 100% |
| `sparkDash-KO` — `structured_c1` / `code_c1` (AR) | 순수 AR (`M=1`) | `43.93 / 44.29` | **`62.00 / 60.88 tok/s`** | `1.00` | **`+41.1% / +37.5%`** | — | — | 100% |
| `sparkDash` EN — `structured_c1` | 구조화 (`DFlash-2`) | *(PP 미지원)* | **`579.16 tok/s`** | `15.94` | *TP 전용* | **`609.14 tok/s`** | `15.94` | 100% |
| `sparkDash` EN — `code_c1` | 코드 (`DFlash-2`) | *(PP 미지원)* | **`461.41 tok/s`** | `12.14` | *TP 전용* | **`553.58 tok/s`** | `14.50` | 100% |
| `sparkDash` EN — `prose_c1` | 산문 (`DFlash-2`) | *(PP 미지원)* | **`161.18 tok/s`** | `3.92` | *TP 전용* | **`148.12 tok/s`** | `3.92` | 100% |
| `sparkDash` EN — `json_c1` | 자유 JSON (`DFlash-2`) | *(PP 미지원)* | **`296.80 tok/s`** | `7.97` | *TP 전용* | **`364.14 tok/s`** | `9.11` | 100% |
| `sparkDash` EN — `json_guided_c1` | JSON 스키마 (유효) | *(PP 미지원)* | **`306.64 tok/s`** | `7.97` | *TP 전용* | **`301.15 tok/s`** | `7.97` | 100% |
| `sparkDash-KO` — `structured_c1` | 구조화 (KO) | *(PP 미지원)* | **`571.41 tok/s`** | `15.94` | *TP 전용* | **`610.85 tok/s`** | `15.94` | 100% |
| `sparkDash-KO` — `code_c1` | 코드 (KO) | *(PP 미지원)* | **`418.57 tok/s`** | `11.09` | *TP 전용* | **`487.25 tok/s`** | `12.14` | 100% |
| `sparkDash-KO` — `prose_c1` | 산문 (KO) | *(PP 미지원)* | **`129.30 tok/s`** | `3.19` | *TP 전용* | **`92.95 tok/s`** | `2.43` | 100% |
| `sparkDash-KO` — `json_c1` | 자유 JSON (KO) | *(PP 미지원)* | **`276.11 tok/s`** | `7.29` | *TP 전용* | **`432.71 tok/s`** | `11.09` | 100% |
| `sparkDash-KO` — `json_guided_c1` | JSON 스키마 (KO, 유효) | *(PP 미지원)* | **`294.45 tok/s`** | `7.73` | *TP 전용* | **`361.51 tok/s`** | `9.44` | 100% |

### 3. 다중 요청 연속 배칭 (`TP=2` vs `PP=2` 순수 AR `C=1..32` & `DP=2 DFlash-2` `C=1..16`)

검증된 `350 W` `2× RTX 3090`에서 `axd bench-serve --devices 0,1 --ctx 4096 --reps 3 --verify-parity` 실측(순수 AR: `--max-slots 32 --concurrency 1,4,8,16,32 --max-tokens 128`; `DP=2 DFlash-2`: `--max-slots 16 --concurrency 1,4,8,16 --max-tokens 256`, GPU당 여유 `13.3–13.6 GiB`):

| 워크로드 (`sparkDash`) | 동시성 | 동일 머신 **`PP=2`** AR (`T=0.0`, E2E / Dec) | **`2× 3090` `TP=2` 순수 AR (`T=0.0`, E2E / Dec)** | `TP` vs `PP` AR | **`2× 3090` `DP=2 DFlash-2` (`T=0.0`, E2E / Dec)** | `E[τ]` (`T=0.0`) | **`2× 3090` `DP=2 DFlash-2` (`T=0.7`, E2E / Dec)** | 무손실 / 패리티 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `41.81 / 42.83 tok/s` | **`61.43 / 63.35 tok/s`** | **`+46.9% / +47.9%`** | **`510.82 / 604.45 tok/s`** | `15.94` | **`511.13 / 603.09 tok/s`** | 100% (`1/1`) |
| **`structured_c16`** | **`C=4`** | `145.08 / 151.03 tok/s` | **`207.42 / 225.19 tok/s`** | **`+43.0% / +49.1%`** | **`1,083.75 / 1,393.65 tok/s`** (`270.9/u`) | `15.94` | **`1,073.04 / 1,377.40 tok/s`** | 100% (`4/4`) |
| **`structured_c16`** | **`C=8`** | `251.84 / 266.82 tok/s` | **`356.82 / 414.31 tok/s`** | **`+41.7% / +55.3%`** | **`1,411.13 / 1,979.52 tok/s`** (`176.4/u`) | `15.94` | **`1,391.75 / 1,942.79 tok/s`** | 100% (`8/8`) |
| **`structured_c16`** | **`C=16`** | `396.68 / 431.43 tok/s` | **`580.40 / 750.30 tok/s`** | **`+46.3% / +73.9%`** | **`1,590.70 / 2,342.11 tok/s`** (`99.4/u`) | `15.94` | **`1,562.21 / 2,280.61 tok/s`** (`97.6/u`) | 100% (**`16/16`**) |
| **`structured_c16`** | **`C=32`** | `534.99 / 601.80 tok/s` (`TTFT 97.2 ms`) | **`845.62 / 1,262.64 tok/s`** (`TTFT 50.8 ms`) | **`+58.1% / 2.10×`** | — | `1.00` | — | 100% (**`16/16`**) |
| **`code_c16`** | **`C=1` / `C=4`** | — | — | — | **`420.26 / 486.11`** · **`737.32 / 894.02 tok/s`** | `12.75` / `10.74` | — | 100% (`1/1`, `3/4`) |
| **`code_c16`** | **`C=8` / `C=16`** | — | — | — | **`887.97 / 1,125.55`** · **`946.34 / 1,252.81 tok/s`** | `9.90` / `9.73` | — | 100% (`8/8`, `11/16`) |
| *옵트인 `AXD_TP2_WIRE_I8=1`* | **`C=16`** (`structured_c16`) | — | — | — | *`1,733.27 / 2,512.24 tok/s`* (`108.3/u`, `TTFT 45.5 ms`) | `15.94` | *(128-원소 블록 스케일 INT8 PCIe 통신)* | `16/16` (`옵트인`) |

- **실측 기반 Non-P2P `--parallel auto` 정책**: `TP=2 Host-DMA (replicated+AG1)`가 **모든 워크로드에서 `PP=2`를 압도**하므로(프리필 `+45%`, `M=1` AR `+41%`, `C=32` E2E `+58%` / 순수 디코드 `2.10×`, TTFT `-47.7%`, `DFlash-2` 단독 지원), `--parallel auto`는 P2P/NVLink가 없는 대칭 Full-VRAM 2-GPU FITQ 1.0 조합에서도 **`TP=2`**를 자동 선택하고, 비대칭 GPU(여유 VRAM 비율 `<70%`)·Full-VRAM 초과·GGUF·`>2` GPU에서만 **`PP`**로 자동 폴백합니다.
- **기본 무손실 통신 정책**: `TP=2` 기본값은 **`3Tier-F16`**으로 전 구간 `lossless=yes` 및 **`structured_c16` `C=1` 기준 100% 비트-일치(`16/16`)**를 달성합니다(`code_c16` `C>=4`의 일부 슬롯 차이는 `M=1` GEMV와 배치 `M>=4` 텐서코어 GEMM 간 FP32 누적 순서에 따른 근소 로짓 동률 분기에서 기인). `AXD_TP2_WIRE_I8=1`(`blk128` INT8 와이어)는 옵트인 전용입니다.

### 4. GPU당 VRAM 배치 및 샤딩 KV 용량 (`axd plan --devices 0,1 --parallel tp`)

가중치·KV 헤드(`sharded-2x`)·LM 헤드를 두 24GB GPU에 균등 분할해 GPU당 점유 VRAM을 `16.41 GiB`(`1× 3090` @ `32K`)에서 **`9.05–9.42 GiB/GPU`**로 대폭 절감했으며, **`128K` 컨텍스트에서도 GPU당 `+13.65 ~ +14.02 GiB`(총 `27.3 GiB+` 여유)**를 확보합니다.

| 문맥 길이 (`ctx`) | KV 모드 (`sharded-2x`) | GPU당 KV VRAM | 일반 FP16 KV 대비 절감 | GPU당 총 VRAM (`23.07 GiB`) | GPU당 여유 VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`32K`** (`32,768`, `1× 3090` 기준) | INT8 KV | `265.8 MiB` | `1.37 GiB` (vs `1.62 GiB`) | `16.41 / 23.07 GiB` | `+6.66 GiB` |
| **`32K`** (`32,768`, `2× 3090` `TP=2`) | INT8 / **FP4** | `132.9` / **`72.5 MiB`** | `1.50` / **`1.55 GiB`** | `9.11` / **`9.05 GiB`** | **`+13.96` / `+14.02 GiB`** |
| **`64K`** (`65,536`, `2× 3090` `TP=2`) | INT8 / **FP4** | `240.2` / **`131.0 MiB`** | `3.02` / **`3.12 GiB`** | `9.21` / **`9.11 GiB`** | **`+13.86` / `+13.96 GiB`** |
| **`128K`** (`131,072`, `2× 3090` `TP=2`) | INT8 / **FP4** | `454.7` / **`248.0 MiB`** | `6.06` / **`6.26 GiB`** | `9.42` / **`9.22 GiB`** | **`+13.65` / `+13.85 GiB`** |

---

## 2× RTX A6000 96GB (`TP=2`, NVLink 3.0 `NV4` `93 GB/s`) 표준 벤치마크 결과

검증 완료된 **`2× NVIDIA RTX A6000 96GB NVLink`** 노드(`sm_86` GA102 — `2× RTX 3090 NVLink`와 동일한 아키텍처 및 2-브리지 `NV4` NVLink 3.0 인터커넥트, 양쪽 정격 **`300 W / 300 W`** TDP, `GDDR6 682 GB/s`, `PCIe 3.0 x16` `11.8–13.2 GB/s`, `NV4` `P2P_BIDIR_BW = 101.9 GB/s`, Stage-2 실측 **`92.2–93.2 GB/s`**, 측정 전·후 스로틀링 0회)에서 **[`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** + `DFlash-2`(`VTQ_T4`)를 실측했습니다(**Best-of-3**, `--reps 3`, `--no-relax` 100% 무손실, **`v0.8.1`**).

- **3단계 그래프 캡처 NVLink-P2P (`Link=NVLink-P2P(93 GB/s)`, `Wire=3Tier-P2P-F16`)**: `1-CTA Direct-Push`(`<= 16,384` 원소), 데드락 없는 `Bounded-CTA <=32 Direct-Push`(`<= 524,288` 원소), **그래프 캡처 가능 UVA D2D P2P DMA**(`> 524,288` 원소, `cudaMemcpyAsync(D2D)` + 1-스레드 VRAM 플래그)를 자동 선택합니다. NVLink에서는 `WoMode`가 **`row-sharded+AG2`**로 자동 전환되어 `M=1` AR `+2.2%`, `C=1..32` 전 구간 우위 및 GPU당 `0.51 GiB` VRAM 절감을 달성합니다.

### 1. 동일 머신 스케일링: `1× A6000` vs `2× PCIe 3.0 Host-DMA` vs `2× NVLink-P2P` (프리필 & 순수 AR `C=1..32`)

| 워크로드 (`Muse-Glimmer-30B 4.5bpw`, INT8 KV) | 동일 머신 `1× A6000` | 동일 머신 `2× Host-DMA` (`--tp-link host`) | **`2× NVLink-P2P` (`--tp-link auto`)** | `NVLink` vs `Host-DMA` | `NVLink` vs `1×` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **순수 프리필 `4K`** (`vx-prefill`) | `2,302.2 tok/s` | `2,393.5 tok/s` | **`4,000.8 tok/s`** *(`cta=16`: **`4,073.7`**)* | **`+67.2%`** (`1.67×`) | **`1.74×–1.77×`** |
| **순수 프리필 `16K`** (`vx-prefill`) | `2,163.1 tok/s` | `2,323.0 tok/s` | **`3,799.0 tok/s`** *(`cta=16`: **`3,859.9`**)* | **`+63.5%`** (`1.64×`) | **`1.76×–1.78×`** |
| **순수 프리필 `32K`** (`vx-prefill`) | `2,012.9 tok/s` | `2,244.2 tok/s` | **`3,570.6 tok/s`** | **`+59.1%`** (`1.59×`) | **`1.77×`** |
| **순수 AR `M=1`** (`structured` / `code` / `prose`) | `37.87 / 37.80 / 37.78` | `53.43 / 52.64 / 53.16` | **`55.34 / 54.51 / 55.12 tok/s`** | **`+3.6%`** | **`1.46×`** |
| **`bench-serve` 순수 AR `C=1`** (E2E / Dec) | `34.89 / 35.65` | `52.60 / 54.45` | **`55.54 / 56.78 tok/s`** (`1/1`) | **`+5.6%`** | **`1.59×`** |
| **`bench-serve` 순수 AR `C=4`** (E2E / Dec) | `129.50 / 138.91` | `180.22 / 200.09` | **`198.19 / 212.02 tok/s`** (`4/4`) | **`+10.0%`** | **`1.53×`** |
| **`bench-serve` 순수 AR `C=8`** (E2E / Dec) | `238.81 / 272.80` | `296.12 / 354.65` | **`359.61 / 409.42 tok/s`** (`8/8`) | **`+21.4%`** | **`1.51×`** |
| **`bench-serve` 순수 AR `C=16`** (E2E / Dec) | `412.11 / 525.31` | `453.20 / 607.92` | **`616.45 / 778.07 tok/s`** (`16/16`) | **`+36.0%`** | **`1.50×`** |
| **`bench-serve` 순수 AR `C=32`** (E2E / Dec) | `628.87 / 934.60` | `633.93 / 989.69` (`TTFT 73.6 ms`) | **`951.31 / 1,404.40 tok/s`** (`TTFT 44.1 ms`, `16/16`) | **`+50.1% / +41.9%`** | **`1.51×`** |

### 2. NVLink 단일 스트림 & Batched `DP=2 DFlash-2` (`T=0.0` & `T=0.7`, 100% 무손실, 기본 FP16 와이어)

| 세트 / 워크로드 (`sparkDash` EN & KO) | 동시성 / 모드 | 동일 머신 `Host-DMA` (`T=0.0`, E2E / Dec) | **`2× A6000 NVLink-P2P` (`T=0.0`, Best-of-3)** | `E[τ]` (`T=0.0`) | **`2× A6000 NVLink-P2P` (`T=0.7`, Best-of-3)** | `E[τ]` (`T=0.7`) | `NVLink` vs `Host-DMA` / 패리티 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c1` (영문 / 한국어)** | `C=1` 단일 스트림 | — | **`583.73`** / **`581.09 tok/s`** | `15.94` | **`625.84`** / **`623.74 tok/s`** | `15.94` | `lossless=yes` |
| **`code_c1` (영문 / 한국어)** | `C=1` 단일 스트림 | — | **`466.65`** / **`442.94 tok/s`** | `12.14` / `11.59` | **`567.02`** / **`489.52 tok/s`** | `14.50` / `12.14` | `lossless=yes` |
| **`prose_c1` (영문 / 한국어)** | `C=1` 단일 스트림 | — | **`158.85`** / **`121.68 tok/s`** | `4.32` / `3.31` | **`149.23`** / **`92.04 tok/s`** | `3.81` / `2.34` | `lossless=yes` |
| **`json_c1` (영문 / 한국어)** | `C=1` 자유 JSON | — | **`282.19`** / **`287.36 tok/s`** | `7.50` / `7.73` | **`382.55`** / **`426.72 tok/s`** | `9.44` / `10.62` | `lossless=yes` |
| **`json_guided_c1` (영문 / 한국어)** | `C=1` JSON 스키마 | — | **`285.11`** / **`320.71 tok/s`** | `7.29` / `8.23` | **`310.14`** / **`342.13 tok/s`** | `7.97` / `8.79` | `lossless=yes` |
| **`structured_c16`** (`DP=2 DFlash-2`) | **`C=1`** (E2E / Dec) | `426.00 / 510.47 tok/s` | **`542.54 / 630.62 tok/s`** | `15.94` | **`534.07 / 620.34 tok/s`** | `15.94` | **`+27.4%`** (`1/1`) |
| **`structured_c16`** (`DP=2 DFlash-2`) | **`C=4`** (E2E / Dec) | `868.19 / 1,156.40 tok/s` | **`1,259.14 / 1,610.64 tok/s`** (`314.8/u`) | `15.94` | **`1,225.31 / 1,562.88 tok/s`** | `15.94` | **`+45.0%`** (`4/4`) |
| **`structured_c16`** (`DP=2 DFlash-2`) | **`C=8`** (E2E / Dec) | `1,030.18 / 1,461.41 tok/s` | **`1,655.87 / 2,318.14 tok/s`** (`207.0/u`) | `15.94` | **`1,619.17 / 2,250.22 tok/s`** | `15.94` | **`+60.7%`** (`8/8`) |
| **`structured_c16`** (`DP=2 DFlash-2`) | **`C=16`** (E2E / Dec) | `1,203.65 / 1,825.45 tok/s` (`TTFT 72.2 ms`) | **`1,852.48 / 2,699.60 tok/s`** (`115.8/u`, `TTFT 42.9 ms`) | `15.94` | **`1,813.08 / 2,621.55 tok/s`** (`113.3/u`) | `15.94` | **`+53.9%`** (**`16/16`**) |
| **`code_c16`** (`DP=2 DFlash-2`) | **`C=1` / `C=4`** | — | **`442.25 / 504.26`** · **`872.15 / 1,063.29 tok/s`** | `12.75` / `10.97` | — | — | 100% (`1/1`, `4/4`) |
| **`code_c16`** (`DP=2 DFlash-2`) | **`C=8` / `C=16`** | — | **`1,051.68 / 1,337.01`** · **`1,091.73 / 1,434.14 tok/s`** (`TTFT 50.4 ms`) | `10.30` / `9.75` | — | — | 100% (`7/8`, `11/16`) |

---

## RTX 3060 12GB (`sm_86`) 표준 벤치마크 결과

<p align="center">
  <img src="docs/bench_sm86_rtx3060.png" alt="AmpereXceed-Dense RTX 3060 12GB 벤치마크" width="760" />
</p>

표준 **`sparkDash` EN** 및 **`sparkDash-KO`** 세트 기준으로 실측했습니다(**Best-of-3**, `--reps 3`, `--no-relax` 100% 무손실).

- **컨텍스트 설정**: 디코드 `--ctx 8192`, `4K / 16K / 32K` 순수 프리필 `--ctx 32832`.
- **측정 시스템**: RTX 3060 12GB (`sm_86`, 28 SMs, GDDR6 ~325 GB/s, PCIe 3.0 x16 ~13.16 GB/s, Windows WDDM) + Threadripper 2970WX (24코어/48스레드, 4 NUMA 노드, DDR4).
- **대상 모델**: `Muse-Glimmer-1.5-30B` (`27.85B` Dense, `52L`, `H=6656`, `FFN=19968`) + VRAM 상주 `DFlash-2` (`5L`, `B=16`, `1.23 GiB`).
  - **공식 `FITQ 1.0` (`.fitq`)**: `11.09 GiB` (실효 `3.42 bpw`; `Attn=t3p5/t4/t5`, `FFN=t2p5/t3/t3p5`, `Head=plain8`, `Embed=int8row`).
  - **`FITQ-128` (`.gguf`)**: `12.10 GiB` (실효 `3.73 bpw`; `Attn=FITQ_T4`, `FFN=FITQ_T3P5`).

### 1. 순수 AR 디코드 (`M=1`, `--drafter none`, `T=0.0`, 100% 무손실)

| 구성 | 포맷 및 비트율 | FFN 3-Way 배치 (`VRAM / DMA / CPU`) | 처리량 (Best-of-3) | 베이스라인 대비 |
| :--- | :--- | :--- | ---: | ---: |
| 베이스라인 `v0.5.0` | `.gguf` (`3.73 bpw`) | 하이브리드 오프로드 (`v0.5.0`) | `5.89 tok/s` | `1.00×` |
| 최적화 `FITQ-128` | `.gguf` (`3.73 bpw`) | `73.9%` / `11.4%` / `14.8%` | `9.16 tok/s` | `1.56×` |
| **공식 `FITQ 1.0`** | **`.fitq` (`3.42 bpw`)** | `88.8%` / `6.4%` / `4.8%` | **`11.39 tok/s`** | **`1.93×`** (`.gguf` 대비 `+24.3%`) |
| **공식 `FITQ 1.0` (피크)** | **`.fitq` (`3.42 bpw`)** | `91.2%` / `5.1%` / `3.7%` | **`12.72 tok/s`** | **`2.16×`** |

### 2. DFlash-2 투기적 디코딩 — `sparkDash` EN (`T=0.0`, `--no-relax`, 100% 무손실)

- `DFlash-2` (`1.23 GiB`) 상주 상태에서 `.fitq` (`3.42 bpw`)는 FFN **`64.8%`**를 정적 VRAM에 유지합니다(`28.6%` DMA / `6.6%` CPU, CPU `0.43 GiB`).
- `.gguf` (`53.6–56.2%` VRAM, CPU `1.33–1.64 GiB`) 대비 전 항목 **`+10.1% ~ +19.1%`** 더 빠릅니다.

| 프롬프트 (`sparkDash` EN) | 유형 | 베이스라인 `v0.5.0` | 최적화 `.gguf` (`3.73 bpw`) | 공식 `.fitq` (`3.42 bpw`) | 무손실 | 베이스 / `.gguf` 대비 |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: |
| `structured_c1` (`1→200`) | 구조화 | `31.32 tok/s` | `67.75` (`E[τ]=15.88`) | **`80.68 tok/s`** (`15.94`) | 100% | **`2.58×`** / **`+19.1%`** |
| `code_c1` (`binary_search`) | 코드 | `28.36 tok/s` | `60.76` (`E[τ]=14.50`) | **`66.87 tok/s`** (`14.17`) | 100% | **`2.36×`** / **`+10.1%`** |
| `prose_c1` (`hash-map`) | 산문 | `9.99 tok/s` | `18.16` (`E[τ]=4.70`) | **`21.63 tok/s`** (`4.40`) | 100% | **`2.17×`** / **`+19.1%`** |
| `json_c1` | 자유 JSON | `17.29 tok/s` | `29.78` (`E[τ]=8.47`) | **`33.39 tok/s`** (`7.50`) | 100% | **`1.93×`** / **`+12.1%`** |
| `json_guided_c1` | JSON 스키마 | `18.20 tok/s` | `34.41` (`E[τ]=8.47`, 유효) | **`40.30 tok/s`** (`8.23`, 유효) | 100% | **`2.21×`** / **`+17.1%`** |

### 3. DFlash-2 투기적 디코딩 — `sparkDash-KO` (`T=0.0`, `--no-relax`, 100% 무손실)

| 프롬프트 (`sparkDash-KO`) | 유형 | 최적화 `.gguf` (`3.73 bpw`) | 공식 `.fitq` (`3.42 bpw`) | 무손실 | `.fitq` vs `.gguf` |
| :--- | :--- | ---: | ---: | :---: | ---: |
| `structured_c1` | 구조화 (KO) | `56.85` (`E[τ]=15.94`) | **`78.76 tok/s`** (`15.94`) | 100% | **`+38.5%`** |
| `code_c1` | 코드 (KO) | `51.49` (`E[τ]=14.50`) | **`59.43 tok/s`** (`12.75`) | 100% | **`+15.4%`** |
| `prose_c1` | 산문 (KO) | `9.28` (`E[τ]=2.68`) | **`14.66 tok/s`** (`2.97`) | 100% | **`+58.0%`** |
| `json_c1` | 자유 JSON (KO) | `23.74` (`E[τ]=8.79`) | **`33.73 tok/s`** (`7.73`) | 100% | **`+42.1%`** |
| `json_guided_c1` | JSON 스키마 (KO) | `32.30` (`E[τ]=8.50`, 유효) | **`51.90 tok/s`** (`10.62`, 유효) | 100% | **`+60.7%`** |

### 4. DFlash-2 샘플링 (`T=0.7`, 비편향 멀티-브랜치 SpecInfer, 100% 무손실)

| 세트 및 프롬프트 | 온도 | 처리량 (Best-of-3, `.fitq`) | 평균 수락 `E[τ]` | 분포 무손실 |
| :--- | :---: | ---: | ---: | :---: |
| `sparkDash` EN — `code_c1` | `T=0.7` | **`68.70 tok/s`** | `14.50` | 100% 비편향 |
| `sparkDash` EN — `prose_c1` | `T=0.7` | **`19.68 tok/s`** | `3.92` | 100% 비편향 |
| `sparkDash-KO` — `code_c1` | `T=0.7` | **`65.92 tok/s`** | `14.50` | 100% 비편향 |
| `sparkDash-KO` — `prose_c1` | `T=0.7` | **`14.27 tok/s`** | `2.77` | 100% 비편향 |

### 5. Layer-First Super-Chunk 순수 프리필 (`--drafter none`, `4K / 16K / 32K`)

- TTFT와 분리된 순수 프리필(`--prefill-only`, `sc_cap=4096`, `micro=256`, Best-of-3)로 12GB VRAM에서 32K 컨텍스트까지 **`467–599 tok/s`**를 유지합니다.
- 장문 프리필에서는 균일 128-원소 타일(`.gguf` `FITQ-SP8`)이 GLU↔Down 간 `rot_in=512` FWHT 없이 ~7–12% 앞섭니다.

| 입력 길이 | 베이스라인 `v0.5.0` | 최적화 `.gguf` (`3.73 bpw`, VRAM 70–73%) | 공식 `.fitq` (`3.42 bpw`, VRAM 83.0%) |
| :--- | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | `420.6 tok/s` | **`598.8 tok/s`** (`6.84 s`) | **`534.6 tok/s`** (`7.66 s`) *(`--ctx 4160`: `572.8`)* |
| **`16K`** (`16,384 tok`) | — | **`548.1 tok/s`** (`29.89 s`) | **`498.5 tok/s`** (`32.87 s`) |
| **`32K`** (`32,768 tok`) | — | **`500.7 tok/s`** (`65.44 s`) | **`467.0 tok/s`** (`70.17 s`) |

---

## 핵심 아키텍처 및 Ampere 최적화

### 1. 듀얼 네이티브 FITQ 엔진 & Ampere 텐서 코어

- **공식 `FITQ 1.0` (`.fitq`)**:
  - Hessian 캘리브레이션 컨테이너(`t2..t6`, `plain8` LM 헤드, `int8row` 임베딩, `exact` 비전) 직독.
  - `lcm(rot_out, rot_in)` 경계 기반 비트-일치 FFN 가로 분할.
- **`FITQ-128` (`.gguf`)**: 무캘리브레이션 Hadamard-128 트렐리스(`FITQ_T2..T5`), 코얼레싱 `FITQ-SP8` 슈퍼타일 및 GPU 내장 양자화기(`axd quantize`).
- **Ampere `sm_86` / `sm_80` GEMM 및 LM-헤드 커널**:
  - `128×128` / `128×64` / `128×16` `cp.async`(`wait_group 1` 중첩) + `ldmatrix.x4` + 융합 `inv_rot128` INT8 IMMA(`m16n8k32.u8.s8`) 및 `K>=4096` Wave-Tail Split-K.
  - **영속 `R=2..32` 및 `128×128` `R>=33` `plain8` IMMA 융합 LM-Argmax**: `d_logits` DRAM 왕복 `0`, Gemma 4 `K=5376` 기준 **이론 대역폭 92.6% 포화**.
  - **네이티브 `VTQ_T4` IMMA**: 4 KiB SMEM LUT 내장 `k_vtq_qp_imma_sm86`.
- **멀티모델 범용 Zero-SMEM 정규화/GLU/Combine 융합**:
  - 단일/혼합 코드 `Q/K/V` 전 층에 걸친 0-SMEM `postnorm_res_rmsnorm_rot{256,512}_a8`.
  - Muse-Glimmer 52L 및 Gemma 4 31B 60L(`K=5376`) / 12B(`K=3840`)에서 스텝당 103~120+ 런치 및 잔차 DRAM 재읽기 제거.
  - `K<=32768` **Zero-SMEM/Zero-Spill 2-Pass `GLU+FWHT-512+A8`** (Gemma 4 31B `21504` · Qwen3-32B `25600` · Llama-3.3-70B `28672` FP32 DRAM 스필 제거).
  - 범용 0-SMEM `SplitKV-Combine+FWHT-{256,512,4096}+A8` (`D=128/256/512`, `K<=8192`).
- **Ampere 풀레이트 텐서 코어 FlashAttention (`head_dim=128 / 256 / 512`, KV-INT8 / FP16 / FP4)**:
  - **프리필**: XOR-Swizzled `k_flash_prefill_m16n8k16_d{128,256,512}_sm86` (Gemma 4 `D=256/512` **4.5×~7.9×**).
  - **디코드 & 연속 배칭 (`C=1..32`)**: 통합 Split-KV 디코드/투기디코딩 `k_flash_tc_spec_batch_d{256,512}_sm86` (Gemma 4 `D=256/512` **3.1×~5.1×**).
  - **Gemma 4 & FP4-KV**: Zero-SMEM `k_qkv_prep_gemma4_d{256,512_keqv}_fast` 및 `D=128/256/512` 레지스터 고정 4-bit FP4-KV.

### 2. 극한 3-Way 하이브리드 오프로드 & Super-Chunk 프리필

- **3-Way 동시 중첩**: `Static VRAM || Depth-2 비동기 PCIe H2D DMA || 멀티-NUMA AVX2 CPU` 동시 실행 및 Zero-WDDM-Flush Mapped INT8 D2H + 스핀 도어벨 동기화.
- **사전 언팩 Zero-Decode `u8` AVX2 풀**: `.fitq` 전용 22P 워크스틸링 풀(`1.0×` 가중치 읽기)과 `.gguf` 전용 24P NUMA 스트라이프 풀.
- **물리 NVML WDDM 가드**: 실제 물리 `nvml_free` (`320 MiB` 마진) 직접 조회로 WDDM 페이징 방지.
- **Super-Chunk 프리필**: `4,096`토큰 슈퍼청크(`micro=256`)로 PCIe H2D 전송 상각.

### 3. `v0.7.0` 상용 서빙 엔진 · 멀티 GPU · LoRA · Gemma 4 PLE · 안정화

- **연속 배칭 & 동적 Paged Radix KV (`v0.7.0`)**:
  - **`ContinuousBatchScheduler`**: `C=1..32` 순수 AR 및 `C=1..16` **100% 무손실 Batched `DFlash-2`** (그리디 + GPU SpecInfer Theorem 3.1 `T>0`).
  - **스케줄링 & 즉시 취소**: Chunked Prefill 인터리빙(`--prefill-chunk`) 및 클라이언트 연결 끊김 즉시 취소(대기열 및 활성 슬롯).
  - **동적 Paged Radix KV**: `kKvBlockSize=16` 무복사 Radix 접두사 공유(`--paged-kv-tokens`, 자동 LRU 축출 & SWA 블록 회수).
  - **4-bit `FP4-KV` (`--kv-mode fp4`)**: `NVFP4-E2M1 + FWHT-32` KV 캐시(INT8 대비 VRAM `-45.5%`, `head_dim=128` 레지스터 고정 커널).
- **멀티 GPU & 런타임 LoRA**:
  - **멀티 GPU 파이프라인 병렬화 (`--devices 0,1,...`)**: GPU별 가용 VRAM 비례 레이어 샤딩 및 스테이지 간 활성 스트리밍(`max_logit_diff=0.00e+00`, `emb_cos=1.0000000` 검증).
  - **런타임 LoRA (`--lora <adapter.gguf>[:scale]`)**: Attention(`Q/K/V/O`) · FFN(`Gate/Up/Down`) GPU `launch_lora_add` 통합, Windows 드라이브 안전 파서, 분할 샤드 GGUF 지원.
- **Gemma 4 네이티브 멀티모달 · 공식 Chat/Thinking/Tool Calling · GGML 30종 전체 코덱**:
  - **Gemma 4 27L 네이티브 비전 인코더**: `--mmproj`, `--vision-tokens 70..1120`, `tools/fitq128/convert_hf_gemma4_mmproj.py`.
    - 2D Axial RoPE(`head_dim=72`), 3×3 공간 풀링, RMS 무스케일 프로젝션.
    - **이미지 내부 양방향 SWA FlashPrefill** (`d_vision_block_id`): `>1K` SWA 윈도우·멀티 GPU 스테이지·청크 경계 보존.
  - **공식 Google Gemma 4 채팅 템플릿 · Thinking · 네이티브 Tool Calling**:
    - `<|think|>`, `<|channel>thought\n...<channel|>`, `<|tool>declaration:...<tool|>`, 재귀 하강 `<|tool_call>call:...<tool_call|>` 파서 지원.
    - 동턴 에이전트 루프 KV 접두사 불변성, `0%`-누출 `Gemma4OutputStreamParser`, 기본 `max_tokens=4096`(`AXD_DEFAULT_MAX_TOKENS`).
  - **`M=32` 와이드 SpecTree & DFlash v1/v2**:
    - 최대 32노드 멀티-브랜치 투기 트리(`--spec-m 32`), 무손실 `T>0` 비편향 동적 트리 빌더, `--spec-m 1` 드래프터 로드 생략 지원.
    - `DFlash-2` (삼중선형 셀렉터 + `propose_chained_continuation`) 및 `DFlash v1` (`k_dflash1_build_proposal`) 통합.
  - **GGML 30종 전체 포맷 — 표준 28종 + `MXFP4` + `GGML_NVFP4` (호스트 & Ampere `sm_86`/`sm_80` GPU)**:
    - 포맷 (`axd kcheck` `30/30` 검증): `F32, F16, BF16, Q4_0..Q8_1, Q1_0, Q2_0, Q2_K..Q8_K, IQ1_S..IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4`.
    - 커널: L2-스트리밍 Warp-per-Row GEMV(`M=1..15`), cuBLAS 텐서 코어 FP16 스트립 프리필(`M>=16`), ODR-프리 사전 업로드 GPU IQ LUT.
    - 모델 & RoPE: Gemma 4 `E2B`/`E4B` PLE(`ple_dim`), `rope_freqs.weight`, Gemma 3/4 SWA RoPE 격리, LayerNorm + GELU + 바이어스 + YaRN/LongRoPE 완벽 지원.
- **상용 OpenAI HTTP/1.1 서버 (`axd serve`) & 터미널 REPL (`axd chat`)**:
  - **Keep-Alive & 스트리밍**: 영속 HTTP/1.1 Keep-Alive(Chunked Keep-Alive SSE 포함) 및 병렬 `n > 1` 선택지.
  - **Logprobs & Completions**: GPU `logprobs`/`top_logprobs`(`0..20`) 및 `/v1/completions` 다중 프롬프트·토큰 ID 배열.
  - **엔드포인트**: `POST /tokenize`, `POST /detokenize`, `GET /slots`, `GET /metrics`(Prometheus), `POST /v1/embeddings`(단일/배치, L2 정규화, float/base64).
  - **툴링 & 추론 분리**: 문법 제약 Tool Arguments(강제 Tool Call JSON Schema 제약), `tools` + `response_format` 공존, Muse-Glimmer 1.5 `<atem:function_calls>` 및 `0%`-누출 `reasoning_content` 분리.
  - **원격 비전 & 인터페이스**: 원격 HTTP/HTTPS URL(`--allow-remote-images`, WinHTTP / 셸 없는 `execvp("curl")`), 내장 Web UI, 대화형 `axd chat` REPL.
- **플랫폼 호환성 및 안정화**:
  - **CUDA & Windows**: CUDA 12.x/13.x(`cublasLt`/`cublas`, `cudaMemAdvise` v2 ABI), Windows UTF-8 경로/CLI(`utf8.manifest` + `CommandLineToArgvW`), WDDM 단일 차감 플래너(`--vram-margin-mb`).
  - **정합성 & 토크나이저**: `DFlash-2` selector `__syncthreads()` 레이스 수정, `O(N log N)` BPE + RFC 3629 `StreamDecoder`, 기본 100% 무손실(`--relax 0.0`).

### 4. `v0.8.0 / v0.8.1` 네이티브 듀얼 GPU 텐서 병렬화 (`TP=2`) 및 `DP=2` 투기적 디코딩
- **`Fitq1Tp2Backend` & `DualRankExecutor`**: 락-프리 듀얼 워커 랭크 실행기(`--devices 0,1 --parallel tp`)로 회전 경계 정렬(`lcm(rot_out, rot_in)`) 가로 FFN 샤딩, `sharded-2x` KV 헤드 분할, 링크 인식 `WoMode` (PCIe/Host-DMA에서 **`replicated+AG1`**으로 스텝당 통신 `156 → 104회` 절감, NVLink에서 **`row-sharded+AG2`**로 `Wo` 읽기 50% 및 `0.51 GiB/GPU` 절감), 어휘-샤딩 LM 헤드(정확한 분산 Argmax + 온라인-LSE `T>0` SpecInfer 샘플링)를 지원합니다.
- **2단계 라이브 P2P 안전 게이트 및 3단계 그래프 캡처 컬렉티브 (`--tp-link auto|p2p|host`)**:
  - **2단계 라이브 P2P 프로브 + 자동 롤백**: `cudaDeviceCanAccessPeer` 확인 후 Stage 1A(`1-CTA`), Stage 1B(`<=16-CTA` AllReduce & AllGather), Stage 2(`8 MiB` 양방향 UVA `cudaMemcpyAsync(D2D)` + 비트-일치 검증 + `>= 6 GB/s` 하한)를 실측합니다. 실패 시 `cudaDeviceDisablePeerAccess`를 완전 롤백하고 Host-DMA로 안전 폴백(`--tp-link auto`)하거나 명시적 오류로 중단(`--tp-link p2p`)합니다.
  - **3단계 Direct-Push P2P (`NVLink-P2P` & `PCIe-P2P`)**: 1단계 `1-CTA Direct-Push`(`<= 16K` 원소), 2단계 데드락 없는 `Bounded-CTA`(`<=16` PCIe / `<=32` NVLink, `<= min_sm_count` 보장), 3단계 **그래프 캡처 가능 UVA `cudaMemcpyAsync(D2D)`**(`> 128K` PCIe / `> 512K` NVLink, 4-슬롯 피어 RX + 1-스레드 VRAM 플래그, 호스트 동기화 0, `cudaStreamBeginCapture` 안전).
  - **Zero-Host-Sync `PCIe-Host-DMA`**: Non-P2P `PHB`/`NODE`/`SYS` 토폴로지용 1단계 `1-CTA LL128`(`<= 28,672` 원소), 2단계 `4-슬롯 하드웨어 Copy Engine Host-DMA`, 3단계 `전이중 2-스트림 파이프라인 DMA`(`Pipe2`/`Pipe4`). 옵트인 `AXD_TP2_WIRE_I8=1`(`blk128` INT8 와이어) 제공.
- **듀얼 GPU 데이터 병렬 `DFlash-2` (`DP=2`) & `PP` (`max_slots=1`) 수정**: `TP=2` 다중 슬롯 서빙 시 배치 투기 드래프트를 GPU `(0, 1)`에 50:50 분산해 GPU 간 드래프터 트래픽을 0으로 제거합니다. 또한 `PipelineEngineBackend`(`--parallel pp`) `max_slots=1` 배치 디스크립터 할당 및 커밋 경로를 `Fitq1EngineBackend`·`GgufEngineBackend` 양쪽에서 일괄 수정했습니다.

---

## 하드웨어 프로브 및 오프로드 플래너

```bash
# 로컬 Ampere GPU GDDR6/HBM2e, PCIe H2D/D2H, Per-NUMA AVX2 RAM 대역폭 실측
./build-cuda/axd probe

# sm_86 / sm_80 카드별 3-Way 하이브리드 오프로드 분할 및 루프라인 예측 확인
./build-cuda/axd plan --preset muse-glimmer-30b --card all-sm86 --ctx 8192
```

---

## 라이선스

MIT License — [LICENSE](LICENSE) 참고.
