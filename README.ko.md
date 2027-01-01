# AmpereXceed-Dense

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **통합 본진 `CUDAXceed v1.2.3` 출시:** 이 세대 특화 포크는 6개 네이티브 아키텍처(`sm_70..sm_121a` + `sm_61`) 통합 엔진 **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**에서 빌드됩니다. **[본진 Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · [인터랙티브 셋업 허브](https://wjsghk7664.github.io/CUDAXceed/) · [XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [후원하기](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.1.0-10B981.svg" alt="Version: v1.1.0" />
  <img src="https://img.shields.io/badge/Arch-Ampere%20(sm_86%20%2F%20sm_80)-76B900.svg" alt="Ampere sm_86 / sm_80" />
  <img src="https://img.shields.io/badge/Scope-Lean%20Dense%2FVLM-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.1.0-2563EB.svg" alt="Upstream CUDAXceed v1.1.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

업스트림 **[CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)**에서 결정론적으로 추출된 아키텍처 특화 파생 저장소입니다(`CX_ARCH_PACKS=ampere;portable`, `CX_MODEL_SCOPE=dense`).

> [!NOTE]
> **`v1.1.0` + `XQ v2.2` 정식 반영**: 네이티브 **`FITQ 2.0`**(`Container v2`, 15-code trellis, Plain8, Block-128 A8, 8-way AVX2 CPU 오프로드) 및 **`XQ v2.2`**(`VXQ v2.1`/`ATXQ v2`/`TXQ v1`), **40-GPU Silicon Atlas Wave 1–4**, **Hopper `sm_90a`** 12-포크 생태계, 커뮤니티 PR(`#16`, `#17`, `#18`, `#19`, `VoltaXceed#76`)이 `CUDAXceed` 및 12개 아키텍처 포크 전체에 반영되었습니다.

---

## 아키텍처 핵심 특징

- **경량 독립형 Ampere `sm_86/sm_80` Dense/VLM 전용 엔진**: MoE 컴파일 유닛이 없는 경량 트리(~173파일)로 `axd`와 캐노니컬 `vx` 별칭을 함께 출력.
- **네이티브 INT4 TC 프리필, 82-SM Split-K & 3-Way 하이브리드 오프로드**: RTX 3090 24GB(`Muse-30B` `C=1` `439.90 / 504.99 tok/s`, `C=16` `1,328.76 / 1,800.91 tok/s` 무손실 `DFlash2`) 및 RTX 3060 12GB Windows 11 WDDM(`Muse-30B` `75.69 / 125.91 tok/s`) 실증.
- **프로덕션 서빙 & WDDM 커밋 가드**: 연속 배칭, 4-bit FP4 KV, 3-Tier Host-DMA + `DP=2 DFlash-2`, 비전 VLM, OpenAI / Anthropic / Responses / Ollama API.

---

## 저장소 프로필

| 항목 | 사양 |
| :--- | :--- |
| **릴리즈 버전** | **`v1.1.0`** (`CUDAXceed` main `FITQ 2.0` · `XQ v2.2` · PR #18/#19 동기화) |
| **타깃 아키텍처** | **Ampere (`sm_86 / sm_80`)** — RTX 3090/3080/3060, A100 SXM4/PCIe, RTX A6000 |
| **모델 범위** | **경량 독립형 범용 Dense/VLM 전용** (MoE 컴파일 유닛 없음; `Muse-Glimmer`, `Gemma 2/3/4`, `Llama 3/3.3`, `Qwen 2.5/3`, `Phi-3/4`, `EXAONE`, Vision VLM) |
| **CMake 축** | `CX_ARCH_PACKS=ampere;portable` · `CX_MODEL_SCOPE=dense` |
| **출력 바이너리** | `axd` + `vx` alias |
| **CUDA 툴킷** | CUDA 12.8 / 12.9 / 13.x |
| **자매 포크 저장소** | **AmpereXceed** |
| **양자화 코덱 (`v1.1.0`)** | Official FITQ 1.0 (`IMMA`, INT4 TC), FITQ-128, VTQ 1.0, 30+ GGUF + **`FITQ 2.0`**, **`XQ v2.2`** |

---

## 빠른 시작

### 1. 빌드 및 테스트

```bash
# CUDA build (sm_86 / sm_80, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAXD_CUDA=ON -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DAXD_CUDA=OFF -DAXD_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### 2. 실행 및 서빙

```bash
# Synthetic GPU kernel self-check (0 failures expected)
./build-cuda/axd kcheck

# OpenAI / Anthropic / Responses / Ollama HTTP server (lossless DFlash-2 + Vision + FP4 KV)
./build-cuda/axd serve \
  --model ./models/model.fitq \
  --drafter ./models/drafter_dflash2.gguf \
  --max-slots 16 --paged-kv-tokens 16384 --kv-mode fp4 --no-relax \
  --host 127.0.0.1 --port 8080

# Canonical vx alias is also installed alongside axd:
./build-cuda/vx serve ./models/model.fitq --drafter ./models/drafter_dflash2.gguf --port 8080
```

---

## 실측 물리 벤치마크 (`v1.0.0`)

아래 모든 수치는 동결된 `CUDAXceed v1.0.0` 캠페인에서 정격 TDP 물리 **Ampere (`sm_86 / sm_80`)** 하드웨어로 직접 실측한 원문 그대로이며, TensorFold `sparkDash`(EN) + `sparkDash-KO`(KO), TTFT 분리 `vx-prefill`, 워밍업 제외 Best-of-3(`--reps 4`), 엄격 무손실 검증(`--no-relax`)을 준수합니다.

### Ampere (`sm_86`) — 1x RTX 3060 12GB (170W, Windows 11 WDDM + TR 2970WX)

| 모델 | 양자화 및 배치 | 순수 프리필 (`tok/s`) | 무손실 RAW 디코드 (`T=0.0`, `tok/s`) | 무손실 추측 디코드 (`T=0.0`, `tok/s` & `E[τ]`) | 멀티유저 서빙 (`tok/s`) | C1 → 최종 / 수렴 실증 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** | FITQ 1.0 (Hybrid GPU+Dual-NUMA CPU AVX2 offload) | 4K: `1,043.1` / 16K: `936.4` / 32K: `847.0` | mean `16.31` / max `16.48` (10p) | DFlash2 (Lossless): mean `75.69` / max `125.91`, E[τ] mean 9.97 / max 15.94 | — | RAW `10.47→16.31` (1.56×); Spec `55.12→75.69` (1.37×) |
| **`Gemma-4-31B-IT`** | FITQ GGUF (Hybrid 12GB VRAM + 59/60 i8 CPU AVX2) | 4K: `633.6` / 16K: `486.8` | mean `4.51` / max `4.58` (10p) | DFlash2 (Lossless): mean `18.38` / max `33.88`, E[τ] mean 7.64 / max 14.17 | — | 4K PF `470.0→633.6` (1.35×); C1 crash fixed |

### Ampere (`sm_86`) — 1x RTX 3090 24GB (350W, 843.6 GB/s GDDR6X)

| 모델 | 양자화 및 배치 | 순수 프리필 (`tok/s`) | 무손실 RAW 디코드 (`T=0.0`, `tok/s`) | 무손실 추측 디코드 (`T=0.0`, `tok/s` & `E[τ]`) | 멀티유저 서빙 (`tok/s`) | C1 → 최종 / 수렴 실증 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** | FITQ 4.5 bpw (100% Full-VRAM, int8 KV) | — | C1 Struct `43.02` (pure `43.40`) | DFlash2 (Lossless): C1 `439.90` (pure `504.99`, E[τ]=15.94) | C=16 agg `1,328.76` / pure `1,800.91` (E[τ]=15.94) | — |
| **`Gemma-4-31B-IT`** | AX FITQ (100% Full-VRAM, int8 KV) | — | C1 Struct `37.52` (pure `37.68`) | DFlash2 (Lossless): C1 `326.76` (pure `350.51`, E[τ]=13.42) | C=8 agg `796.89` / pure `857.25` (E[τ]=12.83) | — |

---

## 검증 및 릴리즈 게이트 요약

| 검증 게이트 | 검증 결과 |
| :--- | :--- |
| **업스트림 Linux 6-아키텍처 CUDA 12.9 (`-DVX_WERROR=ON`)** | **247/247 타깃**, 0 오류, 0 경고, **30/30 CTest**, `119,938` 커널 (`>64 KiB` 정적 SMEM `0`건) |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 타깃**, 0 오류, 0 경고, **30/30 CTest** |
| **3-Lane 실사용 E2E QA (`0 failed`)** | **178/178 통과**: Lane A Mock (`39/39`), Lane B 실장비 V100 (`48/48` + `44/44`), Lane C 실장비 Win11 RTX 3060 WDDM (`47/47`) |
| **Codex PR 리뷰 게이트 v2.1 (`gpt-6.3-astra`)** | 3라운드 상한 리뷰 + 최종 P1 5건 종결 및 자가감사 → **`P0=0 / P1=0`** |
| **라이선스 및 저작권 표기** | **MIT 라이선스** ([LICENSE](LICENSE)) + [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + 금지 라이선스 스캔 **0건** |

---

<!-- XCEED_HF_MODELS_START -->
## 사전 양자화 Hugging Face 모델 (`karwin7664`)

**AmpereXceed-Dense**는 경량 **범용 Dense & VLM 전용** 엔진으로 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664)의 호환 Dense/VLM 체크포인트 **40**종(전체 **40**종 라이브)을 지원합니다(MoE 모델 제외 — MoE + Dense 통합은 형제 저장소 [**AmpereXceed**](https://github.com/wjsghk7664/AmpereXceed) 참고).

| 모델 패밀리 | 체크포인트 | 주력 / 권장 및 호환 체크포인트 (`karwin7664`) |
| :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | **20** (`20` 라이브) | **표준**: ⭐ **[FITQ 3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** · ⭐ **[FITQ 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw)** · ⭐ **[FITQ 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-5.5bpw)** · ⭐ **[FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k)** · [VTQ 3.6bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) · [VTQ 4.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw)<br>**Uncensored**: ⭐ **[FITQ 3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw)** · ⭐ **[FITQ 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw)** · ⭐ **[FITQ 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k)** · ⭐ **[FITQ2 2.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-2.5bpw)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-5.5bpw)** · ⭐ **[FITQ2 12G-Full](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full)** · ⭐ **[FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k)** · [VX-VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ) |
| **Gemma-4-31B-it** | **4** (`4` 라이브) | **표준**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ)** · [VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ)<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ)** · [VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) |
| **G4-MeroMero-31B** | **3** (`3` 라이브) | **파인튜닝**: ⭐ **[v1 FITQ 3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-31B-FITQ-3.25bpw)** · ⭐ **[v2 FITQ 3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw)** · ⭐ **[v2 FITQ 4.5bpw-tp2](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2)** |
| **Gemma-4-12B-it** | **5** (`5` 라이브) | **표준**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ)** · ⭐ **[FITQ sm70-16G-32k](https://huggingface.co/karwin7664/gemma-4-12B-it-FITQ-sm70-16G-32k)** · [VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ)<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ)** · [VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) |
| **Llama-3.3-70B-Instruct** | **4** (`4` 라이브) | **표준**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ)** · [VX-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ)<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ)** · [VX-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) |
| **Qwen3-32B** | **4** (`4` 라이브) | **표준**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ)** · [VX-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ)<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ)** · [VX-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) |

- **전체 4개국어 모델 카탈로그 (`CUDAXceed`)**: **[docs/MODELS.ko.md](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ko.md)** · **[English](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.md)** · **[简体中文](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.zh-CN.md)** · **[日本語](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ja.md)**
- **동반 양자화 도구 및 통합 MoE 형제 저장소**: [**fitq (FITQ 2.0)**](https://github.com/Morrowmake/fitq) · [**VTQ**](https://github.com/wjsghk7664/VTQ) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · [**AmpereXceed**](https://github.com/wjsghk7664/AmpereXceed)
<!-- XCEED_HF_MODELS_END -->

---

## 라이선스

**MIT License** — [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요.
