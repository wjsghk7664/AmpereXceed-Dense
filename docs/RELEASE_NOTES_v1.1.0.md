# CUDAXceed v1.1.0 Release Notes — Native FITQ 2.0, Hopper `sm_90a` (12-Fork Ecosystem), Silicon Atlas Waves 1–4 & H100 Roofline Convergence

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.0.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.0.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.0.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.0** is a major minor-version milestone across `CUDAXceed` and all **12 specialized derivative repositories** (`VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, **`HopperXceed`**, `BlackwellXceed`, and all six lean `*-Dense` forks). It delivers native **`FITQ 2.0`** across Dense, MoE, and 8-way AVX2 CPU offload, launches the native **Hopper (`sm_90a`)** architecture pack with H100 80GB SXM5 Cycle 5 roofline convergence, implements **40-GPU Silicon Atlas Waves 1–4** (including Blackwell `sm_100a`/`sm_103a` `tcgen05`/TMEM and hardware 1D TMA Reduce-Add Split-K), adds **Phase 1 Roofline** accelerations plus **7 RTX 3090 regression fixes**, and integrates **3 community pull requests**.

---

## 1. Release Highlights

### 1.1 Dedicated `FITQ 2.0` Quantization Engine (Dense, MoE, TP2, Vision, DFlash-2 & AVX2)

- **Full `FITQ 2.0` Core Codec & Container v2 (`src/dense/quant/`, `src/gpu/gpu_fitq2_moe.cu`, `src/offload/cpu_fitq2_moe.cpp`)**: Implemented all 15 trellis codes (`fq0p5..fq6`) plus `plain8`, Block-128 A8 activation quantization, Container v2 reader, Dense/TP2/Vision/DFlash-2 and MoE (`qwen4exp`, `ds41`) runtimes, Muse `to=self` reasoning content splitting in `vx-serve`, and dedicated conformance fixtures (`vx-fitq2-conformance-fixture`, `vx-fitq2-moe-fixture`). Companion quantizer attribution added for [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) in `THIRD_PARTY_NOTICES.md`.
- **Volta `sm_70` & Ampere `sm_86` Physical Roofline Convergence (`0 B` Spills Across `296` Dense + `119` MoE Kernels)**:
  - **Decode (`M=1` & Small-Batch `R=2..8`)**: Coalesced `uint4`/`uint2` 2-deep pipelined GEMV with fused `inv_rot128`, zero-IMUL ring decode, fused `postnorm+res+rmsnorm+rot128+A8`, fused `flash_combine+rot128+A8`, fused packed LM-head argmax, CUDA Graph capture, and register-blocked multi-row GEMV (`1× V100` `Muse-Glimmer-1.5-30B`: `20.81 → 51.80 tok/s` [`2.49×`, `72.5%` of `71.4 tok/s` HBM2 roofline, GEMV `89.6%` HBM2]; `2× V100 TP2`: `31.11 → 74.39 tok/s` [`2.39×`]; `1× V100` serve `C=2` `55.90 / 75.60 tok/s` [`7.62× / 9.00×`], `C=4` `66.48` [`5.13×`], `C=8` `78.65` [`3.75×`]).
  - **Prefill (`FITQ2-DirectRegTC`) & 8-Way AVX2 CPU Offload**: `sm_70` `HMMA.884` DirectRegTC (`1× V100` 4K prefill `152.4 → 626.2 tok/s` [`4.11×`]; `2× V100 TP2` 4K `296.6 → 1,133.3 tok/s` [`3.82×`]), `sm_80+` `cp.async`+`ldmatrix` IMMA (`0 B` spills), and 8-way AVX2 SIMD ring decoder with `MPOL_BIND` NUMA stripes (`1× V100` + 64-core EPYC 7452, `65.1%` FFN offload: `0.42 → 9.60 tok/s` [`22.9×` E2E], CPU kernel `1,580.3 → 47.3 ms/tok` [`33.4×`], saturating PCIe H2D roofline).

### 1.2 Native Hopper (`sm_90a`) Architecture Pack, 12-Fork Ecosystem & H100 Cycle 5 Roofline

- **New `HopperXceed` & `HopperXceed-Dense` Forks (`src/arch/hopper/`, `fork/profiles/hopperxceed*.cmake`)**: Expanded deterministic SSOT export (`scripts/export_fork.py`, verified **`12/12 PASS`** in `tests/test_export_fork.py`) from 10 to **12 specialized derivative repositories** (`6 MoE + 6 lean Dense`), adding `HopperXceed` (`vx`) and `HopperXceed-Dense` (`hxd` + `vx`).
- **Monolithic `sm_90a` WGMMA, TMA 2D, 228 KiB FA3/MLA, `W4A8-FP8` & Grouped `MXFP4` MoE**:
  - 3-warpgroup `128×128` Ping-Pong monolithic WGMMA (`FP8`/`INT8`/`FP16`, `STL=0`, zero C7514), dynamic `dlopen` TMA 2D (zero `libcuda.so` link dependency), 228 KiB dynamic SMEM FlashAttention-3 / MLA, native `W4A8-FP8` (`NVFP4`/`MXFP4` -> E4M3 WGMMA), `FP8 E4M3` KV attention, Grouped `MXFP4` MoE QGMMA (`kBN=128`, fused smooth-tanh clamped `ReLU^2` Down, `amax > 1e-30f` subnormal guard), Programmatic Dependent Launch (`griddepcontrol`), 50 MiB L2 persistence (`VX_HOPPER_*`), and stream-bound strip scratch.
- **Physical 1× H100 80GB HBM3 SXM5 Cycle 5 Final Verification (`CUPTI dropped=0`, `STL=0`)**:
  - `Muse-Glimmer-1.5-30B-FITQ2-16G-32k`: 4K/16K/32K prefill **`9,883.1 / 8,960.1 / 8,095.9 tok/s`** (`5.80× / 5.35× / 4.94×` vs Cycle 0), `M=1` **`125.71 tok/s`**, pure-AR `C=16` **`677.23`** agg / **`764.40`** pure (`4.91×`).
  - `AX-Muse-Glimmer-1.5-30B-NVFP4` (`W4A8-FP8`): 4K/16K/32K **`10,067.4 / 8,938.4 / 8,074.0 tok/s`** (`5.41× / 4.91× / 4.55×`), `M=1` **`84.76 tok/s`** (`3.85×`), `C=16` **`789.15`** agg / **`870.93`** pure.
  - `VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw` + `DFlash2-B16`: 4K/16K/32K **`21,598.8 / 19,169.8 / 18,093.4 tok/s`** (`+20.0%`), lossless `DFlash2-B16` EN `T=0.0` Struct **`671.62`** (`E[τ]=9.07`), EN `T=0.7` Code **`640.66`** (`9.77`), KO `T=0.0` Struct **`630.33`** (`8.47`).
  - `BX-NemoChonk-Nano-95B-Uncensored-MXFP4` (100% HBM3 `47.92 GiB`): 4K/16K **`9,933.2 / 9,812.0 tok/s`** (`5.03× / 5.00×`, 4/4 deterministic), `T=0.0` Struct **`200.64 tok/s`** (min TTFT `61 ms`).

### 1.3 40-GPU Silicon Atlas Waves 1–4 & Blackwell Specialization

- **Unified Runtime Silicon Telemetry & Cross-Gen Fuse Probing (`vx-silicon-atlas-policy-fixture`)**: Added `l2_bytes`, `optin_smem_bytes` (`99/163/227 KiB`), exact HBM/GDDR bandwidth estimation, `<30 us` dynamic `acc_f32_halved` micro-probe (`sm_75/86/89/120/121`), dynamic FlashAttention `acc_f32_halved` dispatch, `B300 Ultra (sm_103a)` recognition, and cross-gen fixes (Ada DC/WS `128×128` tile, Turing native `sm_75` TC on DS41/VTQ, HY4 GeForce FP16 HMMA path).
- **Wave 4 (`src/arch/blackwell/bw_{tma_reduce,datacenter_policy,tcgen05_sm100}.*`, `vx-blackwell-wave4-policy-fixture`)**:
  - Hardware 1D TMA Reduce-Add Split-K epilogue (`sm_90a/100a/103a/120a`, zero `libcuda.so` dep) with fail-closed deterministic fallback (`plan_blackwell_splitk_tma_reduce`, `VX_BW_TMA_REDUCE_ADD`).
  - Consumer `sm_120a` unit-scale UE8M0 (`0x7F7F7F7F`) `MXFP8` `2.00×` throughput audit (`BXD_MXFP8_NATIVE`) + FP6 `0.50×` boundary gating.
  - Datacenter `sm_100a` (B200) & `sm_103a` (B300 Ultra) `tcgen05`/TMEM (`227 KiB` SMEM, 2-WG `LDTM`, PTX ISA 8.8 UTCCP scale-factor layout, CLC `VX_BW_CLC`, `2× MUFU.EX2`, PTX ISA 8.7/8.8 guarded Ultra `K=96` FP4 `VX_BW_ULTRA_K96`).

### 1.4 Phase 1 Roofline, 7 RTX 3090 Regression Fixes & Release Tooling

- **Phase 1 Roofline Pack (`vx-phase1-roofline-fixture`)**: Promoted `Gemma4Moe` to native specialized on `sm_70` (`HMMA.884`) and `sm_120a/121a` (`MXFP8`/`mxf4nvf4`/`IMMA`), added `SuperChunk-Auto` MoE prefill planner, CUDA 13 `cudaMemcpyBatchAsync` wrapper with CUDA 12 fallback, build-time `cuobjdump` kernel stack ratchet (`vx-kernel-stack-ratchet`), 100% lossless 2-bit draft head proxy (`head_proxy.cuh`), fused 32-slice `topk_sliced.cuh`, and offload/serve 5-pack (router-bias seeding, O(1) `EXCHANGE_ROTATION`, `DISJOINT_EXPERT_CACHE`, EPYC CCD interleaving, Radix LoRA isolation).
- **7 Surgical RTX 3090 `v1.0.1` Regression Fixes (`A1–A4`, `B1–B3`)**: Replaced blunt 256 MiB THP cap with `/proc/buddyinfo` policy (`src/tier/thp_policy.h`), restored inline memcpy+DMA for RAM-resident PLE, fixed Ampere FITQ HC3 skinny clamp & restored `tc2_16816` in Pass-1 default autotuning, defaulted Dense `AdaptiveDraftK` off (`AXD_ADAPTIVE_DRAFT_K=1` opt-in), trimmed redundant DFlash VRAM safety margin (`~112–128 MiB` recovered), and replaced zero-overlap Dense hybrid PLE wait with direct inline staging.
- **Version, CLI Docs & Packaging Parity**: Centralized `VX_VERSION_STR = "1.1.0"` across `CMakeLists.txt`, `src/core/version.h`, `src/core/env_registry.h`, `docs/CLI_AND_ENV.md`, all 12 `fork/profiles/*.cmake`, `scripts/{ci_cuda_shard.py,export_fork.py,install.sh,install.ps1,package_windows_release.ps1,sync_hf_catalog.py,vx_pull.py}`, `.github/workflows/ci.yml`, and `docs/index.html`.

---

## 2. Integrated Community Pull Requests

Thank you to the three community contributors whose pull requests are integrated into `CUDAXceed v1.1.0` and propagated across all 12 forks:

- **`@USSUERNAME`** (**`CUDAXceed#16`**, merged `b62f8b9`): Stabilized Volta `sm_70` `Q4_K` batched serving parity across batch sizes and cached prefixes, accelerated `Q4_K` prompt passes (`33–192` rows) and DFlash drafter with Tensor Cores (`AXD_VOLTA_Q4K_MMQ_INT8`, `AXD_VOLTA_Q4K_TC_INT8`, `AXD_VOLTA_Q4K_DRAFT_TC`), budgeted Volta DFlash rows by KV mode and active slots, respected community Muse RoPE layout, bounded DDTree depth by verification window, and partitioned top-p candidates before sorting.
- **`@whguswka`** (**`CUDAXceed#17`**, merged `1bd492e`): Optimized `Mistral 5` long-context MoE and DSA paths with vision scratch VRAM reservation, DSA split + score-row compaction, MXFP4 super-chunk and tensor-core MoE kernels, and corresponding synthetic/planner checks and runtime switches.
- **`@SINANJJ-tech`** (**`VoltaXceed#76`**, absorbed `b8ca903`): Accelerated `VTQ_T4` CPU experts for `Mistral 5`, improved loader safety, and improved long-context answer quality at 512K context on a single Tesla V100.

---

## 3. Verified Physical Hardware & Test Matrix

All results below are primary measurements recorded on physical hardware (zero estimates):

| Verification Target | Platform, Hardware & Conditions | Verified Result |
| :--- | :--- | :--- |
| **H100 `sm_90a` Full CUDA Build, CTest & Kchecks** | 1× NVIDIA H100 80GB HBM3 SXM5 (`sm_90a`), GCC 13.3 + CUDA 12.9 (`-DVX_WERROR=ON`) | **37/37 CTest PASS** (`47.02 s`), `vx dense kcheck` **`0 failure(s)`**, `vx gpu-kcheck --synthetic` **`0 failure(s)`**, `CUPTI dropped=0`, WGMMA `STL=0`, C7514 `0` |
| **FITQ 2.0 Volta & Ampere Build, Spills & Roofline** | Tesla V100 (`sm_70`, GCC 13 + CUDA 12.9) & RTX 3060 (`sm_86`, MSVC `/W4 /WX` + CUDA 12.9) | `0` warnings, `0 B` spills/stack across `296` Dense + `119` MoE FITQ 2.0 kernels (`sm_70` & `sm_86`), V100 & RTX 3060 kchecks **`0 failure(s)`** |
| **Host-Only Build & Full Unit / Policy CTest Suite** | Linux GCC `-DVX_CUDA=OFF -DVX_WERROR=ON` (incl. Wave 4 & Silicon Atlas fixtures) | **173/173 targets**, `0` errors/warnings, **38/38 CTest PASS**, `vx-plan-fixture` **PASS 27**, `vx-hopper-policy-fixture` **PASS**, `vx-silicon-atlas-policy-fixture` **PASS**, `vx-blackwell-wave4-policy-fixture` **PASS**, `vx-export-fork-selftest` **`12/12` PASS** |
| **13-Rig / 14-Profile Verified Benchmark Suite** | 6 native NVIDIA architectures (`sm_70`, `sm_75`, `sm_80/86`, `sm_89`, `sm_90a`, `sm_120a`), `sparkDash` + `sparkDash-KO` | Complete standalone physical tables in **[docs/BENCHMARKS.md](BENCHMARKS.md)** (`0` estimates, `0` third-party comparisons) |
| **Pre-Release PR Review Gate** | Codex PR Review Gate v2.1 (`gpt-6.3-astra`, `-s read-only`) across milestones & final release diff | Hopper/FITQ2/Mistral5 R1 P1s closed (`a50f3c8`), Blackwell Wave 4 R1 P1-1..3 closed (`bf6c5ab`), final release diff **`P0=0 / P1=0`** |

---

## 4. 12-Fork Ecosystem Version Map (`v1.0.1 → v1.1.0`)

All 12 specialized derivative repositories are deterministically synchronized from `CUDAXceed v1.1.0` via `scripts/export_fork.py --target all --dest-root ../fanout --sync-existing` (verified by `tests/test_export_fork.py` — `ALL 12 TARGETS PASS`):

| Repository | Scope | Target SM (`CX_ARCH_PACKS`) | Binary / Alias | Version |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70` (`volta;portable`) | `vx` (+ symlinks/suite) | `v1.0.1` → **`v1.1.0`** |
| **`VoltaXceed-Dense`** | Lean Dense/VLM | `sm_70` (`volta;portable`) | `vxd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`TuringXceed`** | MoE + Dense | `sm_75` (`turing;portable`) | `vx` (+ symlinks/suite) | `v1.0.1` → **`v1.1.0`** |
| **`TuringXceed-Dense`** | Lean Dense/VLM | `sm_75` (`turing;portable`) | `txd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86` (`ampere;portable`) | `vx` (+ symlinks/suite) | `v1.0.1` → **`v1.1.0`** |
| **`AmpereXceed-Dense`** | Lean Dense/VLM | `sm_86;sm_80` (`ampere;portable`) | `axd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`AdaXceed`** | MoE + Dense | `sm_89` (`ada;ampere;portable`) | `vx` (+ symlinks/suite) | `v1.0.1` → **`v1.1.0`** |
| **`AdaXceed-Dense`** | Lean Dense/VLM | `sm_89` (`ada;ampere;portable`) | `adx` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`HopperXceed`** *(New)* | MoE + Dense | `sm_90a` (`hopper;ampere;portable`) | `vx` (+ symlinks/suite) | **`v1.1.0`** *(Initial)* |
| **`HopperXceed-Dense`** *(New)* | Lean Dense/VLM | `sm_90a` (`hopper;ampere;portable`) | `hxd` + `vx` | **`v1.1.0`** *(Initial)* |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/103a/120a/121a` (`blackwell;ampere;portable`) | `vx` (+ symlinks/suite) | `v1.0.1` → **`v1.1.0`** |
| **`BlackwellXceed-Dense`** | Lean Dense/VLM | `sm_100a/103a/120a/121a` (`blackwell;ampere;portable`) | `bxd` + `vx` | `v1.0.1` → **`v1.1.0`** |
