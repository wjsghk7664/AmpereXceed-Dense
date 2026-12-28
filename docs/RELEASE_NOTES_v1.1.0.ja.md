# CUDAXceed v1.1.0 リリースノート — ネイティブ FITQ 2.0、Hopper `sm_90a`（12 フォーク構成）、Silicon Atlas Wave 1–4・H100 ルーフライン収束

<p align="center">
  <a href="RELEASE_NOTES_v1.1.0.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.0.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.0.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.1.0** は、`CUDAXceed` および全 **12 特化派生リポジトリ**（`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、**`HopperXceed`**、`BlackwellXceed` および軽量 `*-Dense` フォーク 6 種）を対象とした主要マイナーリリースです。Dense・MoE・8-way AVX2 CPU オフロード全域のネイティブ **`FITQ 2.0`**、H100 80GB SXM5 Cycle 5 ルーフライン収束を達成した **Hopper（`sm_90a`）** ネイティブアーキテクチャパック、**40-GPU Silicon Atlas Wave 1–4**（Blackwell `sm_100a`/`sm_103a` `tcgen05`/TMEM およびハードウェア 1D TMA Reduce-Add Split-K を含む）、**Phase 1 ルーフライン**高速化、**RTX 3090 リグレッション 7 件修正**、および **コミュニティ Pull Request 3 件**を収録しています。

---

## 1. リリースハイライト

### 1.1 専用 `FITQ 2.0` 量子化エンジン（Dense、MoE、TP2、Vision、DFlash-2、AVX2）

- **完全な `FITQ 2.0` コアコーデック & Container v2（`src/dense/quant/`、`src/gpu/gpu_fitq2_moe.cu`、`src/offload/cpu_fitq2_moe.cpp`）**：全 15 トレリスコード（`fq0p5..fq6`）と `plain8`、Block-128 A8 活性化量子化、Container v2 リーダー、Dense/TP2/Vision/DFlash-2・MoE（`qwen4exp`、`ds41`）ランタイム、`vx-serve` の Muse `to=self` 推論分離、専用適合性フィクスチャ（`vx-fitq2-conformance-fixture`、`vx-fitq2-moe-fixture`）を実装し、`THIRD_PARTY_NOTICES.md` にコンパニオン量子化器 [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) の帰属表記を追加しました。
- **Volta `sm_70`・Ampere `sm_86` 物理ルーフライン収束（`296` Dense + `119` MoE カーネルで `0 B` スピル）**：
  - **デコード（`M=1`・小バッチ `R=2..8`）**：コアレス `uint4`/`uint2` 2 段パイプライン GEMV（融合 `inv_rot128`、ゼロ IMUL リング復号、融合 `postnorm+res+rmsnorm+rot128+A8`、融合 `flash_combine+rot128+A8`、融合パック LM ヘッド argmax、CUDA Graph キャプチャ）およびレジスタブロック複数行 GEMV（`1× V100` `Muse-Glimmer-1.5-30B`：`20.81 → 51.80 tok/s` [`2.49×`、`71.4 tok/s` HBM2 ルーフラインの `72.5%`、GEMV `89.6%` HBM2]；`2× V100 TP2`：`31.11 → 74.39 tok/s` [`2.39×`]；`1× V100` サービング `C=2` `55.90 / 75.60 tok/s` [`7.62× / 9.00×`]、`C=4` `66.48` [`5.13×`]、`C=8` `78.65` [`3.75×`]）。
  - **プリフィル（`FITQ2-DirectRegTC`）・8-way AVX2 CPU オフロード**：`sm_70` `HMMA.884` DirectRegTC（`1× V100` 4K プリフィル `152.4 → 626.2 tok/s` [`4.11×`]；`2× V100 TP2` 4K `296.6 → 1,133.3 tok/s` [`3.82×`]）、`sm_80+` `cp.async`+`ldmatrix` IMMA（`0 B` スピル）、および `MPOL_BIND` NUMA ストライプ付き 8-way AVX2 SIMD リングデコーダ（`1× V100` + 64 コア EPYC 7452、`65.1%` FFN オフロード：`0.42 → 9.60 tok/s` [E2E `22.9×`]、CPU カーネル `1,580.3 → 47.3 ms/tok` [`33.4×`]、PCIe H2D ルーフライン飽和）。

### 1.2 ネイティブ Hopper（`sm_90a`）アーキテクチャパック・12 フォーク構成・H100 Cycle 5 ルーフライン

- **新規 `HopperXceed`・`HopperXceed-Dense` フォーク（`src/arch/hopper/`、`fork/profiles/hopperxceed*.cmake`）**：決定論的 SSOT エクスポート（`scripts/export_fork.py`、`tests/test_export_fork.py` **`12/12 PASS`** 検証済み）を 10 種から **12 特化派生リポジトリ**（`6 MoE + 6 軽量 Dense`）へ拡張し、`HopperXceed`（`vx`）と `HopperXceed-Dense`（`hxd` + `vx`）を追加しました。
- **単一 `sm_90a` WGMMA・TMA 2D・228 KiB FA3/MLA・`W4A8-FP8`・グループ化 `MXFP4` MoE**：
  - 3 ワープグループ `128×128` ピンポン単一 WGMMA（`FP8`/`INT8`/`FP16`、`STL=0`、C7514 ゼロ）、動的 `dlopen` TMA 2D（`libcuda.so` リンク依存ゼロ）、228 KiB 動的 SMEM FlashAttention-3 / MLA、ネイティブ `W4A8-FP8`（`NVFP4`/`MXFP4` -> E4M3 WGMMA）、`FP8 E4M3` KV アテンション、グループ化 `MXFP4` MoE QGMMA（`kBN=128`、融合スムーズ tanh クランプ `ReLU^2` Down、`amax > 1e-30f` 非正規化数ガード）、Programmatic Dependent Launch（`griddepcontrol`）、50 MiB L2 常駐（`VX_HOPPER_*`）、およびストリーム結合ストリップスクラッチを実装しました。
- **実機 1× H100 80GB HBM3 SXM5 Cycle 5 最終検証（`CUPTI dropped=0`、`STL=0`）**：
  - `Muse-Glimmer-1.5-30B-FITQ2-16G-32k`：4K/16K/32K プリフィル **`9,883.1 / 8,960.1 / 8,095.9 tok/s`**（Cycle 0 比 `5.80× / 5.35× / 4.94×`）、`M=1` **`125.71 tok/s`**、純粋 AR `C=16` 合計 **`677.23`** / 純粋 **`764.40`**（`4.91×`）。
  - `AX-Muse-Glimmer-1.5-30B-NVFP4`（`W4A8-FP8`）：4K/16K/32K **`10,067.4 / 8,938.4 / 8,074.0 tok/s`**（`5.41× / 4.91× / 4.55×`）、`M=1` **`84.76 tok/s`**（`3.85×`）、`C=16` 合計 **`789.15`** / 純粋 **`870.93`**。
  - `VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw` + `DFlash2-B16`：4K/16K/32K **`21,598.8 / 19,169.8 / 18,093.4 tok/s`**（`+20.0%`）、ロスレス `DFlash2-B16` EN `T=0.0` Struct **`671.62`**（`E[τ]=9.07`）、EN `T=0.7` Code **`640.66`**（`9.77`）、KO `T=0.0` Struct **`630.33`**（`8.47`）。
  - `BX-NemoChonk-Nano-95B-Uncensored-MXFP4`（100% HBM3 `47.92 GiB`）：4K/16K **`9,933.2 / 9,812.0 tok/s`**（`5.03× / 5.00×`、4/4 決定論）、`T=0.0` Struct **`200.64 tok/s`**（最小 TTFT `61 ms`）。

### 1.3 40-GPU Silicon Atlas Wave 1–4 と Blackwell 特化

- **統合ランタイムシリコンテレメトリ・世代横断フューズプローブ（`vx-silicon-atlas-policy-fixture`）**：`l2_bytes`、`optin_smem_bytes`（`99/163/227 KiB`）、正確な HBM/GDDR 帯域推定、`<30 us` 動的 `acc_f32_halved` マイクロプローブ（`sm_75/86/89/120/121`）、FlashAttention 動的 `acc_f32_halved` ディスパッチ、`B300 Ultra（sm_103a）` 認識、および世代間最適化（Ada DC/WS `128×128` タイル、Turing DS41/VTQ ネイティブ `sm_75` TC、HY4 GeForce FP16 HMMA 経路）を実装しました。
- **Wave 4（`src/arch/blackwell/bw_{tma_reduce,datacenter_policy,tcgen05_sm100}.*`、`vx-blackwell-wave4-policy-fixture`）**：
  - ハードウェア 1D TMA Reduce-Add Split-K エピローグ（`sm_90a/100a/103a/120a`、`libcuda.so` 依存ゼロ）および fail-closed 決定論フォールバック（`plan_blackwell_splitk_tma_reduce`、`VX_BW_TMA_REDUCE_ADD`）。
  - コンシューマ `sm_120a` 単位スケール UE8M0（`0x7F7F7F7F`）`MXFP8` `2.00×` スループット監査（`BXD_MXFP8_NATIVE`）と FP6 `0.50×` 境界ゲート。
  - データセンター `sm_100a`（B200）& `sm_103a`（B300 Ultra）`tcgen05`/TMEM（`227 KiB` SMEM、2-WG `LDTM`、PTX ISA 8.8 UTCCP スケールファクタ配置、CLC `VX_BW_CLC`、`2× MUFU.EX2`、PTX ISA 8.7/8.8 ガード付き Ultra `K=96` FP4 `VX_BW_ULTRA_K96`）。

### 1.4 Phase 1 ルーフライン・RTX 3090 リグレッション 7 件修正・リリースツール整合

- **Phase 1 ルーフラインパック（`vx-phase1-roofline-fixture`）**：`Gemma4Moe` を `sm_70`（`HMMA.884`）および `sm_120a/121a`（`MXFP8`/`mxf4nvf4`/`IMMA`）ネイティブ特化へ昇格し、`SuperChunk-Auto` MoE プリフィルプランナー、CUDA 12 フォールバック付き CUDA 13 `cudaMemcpyBatchAsync` ラッパー、ビルド時 `cuobjdump` カーネルスタックラチェット（`vx-kernel-stack-ratchet`）、100% ロスレス 2-bit ドラフトヘッドプロキシ（`head_proxy.cuh`）、融合 32 スライス `topk_sliced.cuh`、オフロード／サービング 5 パック（ルーターバイアスシード、O(1) `EXCHANGE_ROTATION`、`DISJOINT_EXPERT_CACHE`、EPYC CCD インターリーブ、Radix LoRA 分離）を追加しました。
- **RTX 3090 `v1.0.1` リグレッション 7 件の精密修正（`A1–A4`、`B1–B3`）**：一律 256 MiB THP 上限を `/proc/buddyinfo` ポリシー（`src/tier/thp_policy.h`）へ置換、RAM 常駐 PLE インラインコピー+DMA 復元、Ampere FITQ HC3 スキニークランプ修正と Pass-1 既定オートチューニングへの `tc2_16816` 復帰、Dense `AdaptiveDraftK` の既定無効化（`AXD_ADAPTIVE_DRAFT_K=1` で opt-in）、冗長な DFlash VRAM 安全マージン削減（`~112–128 MiB` 回収）、および Dense ハイブリッド PLE の直接インラインステージング化を実施しました。
- **バージョン・CLI ドキュメント・パッケージング統一**：`CMakeLists.txt`、`src/core/version.h`、`src/core/env_registry.h`、`docs/CLI_AND_ENV.md`、全 12 件の `fork/profiles/*.cmake`、`scripts/{ci_cuda_shard.py,export_fork.py,install.sh,install.ps1,package_windows_release.ps1,sync_hf_catalog.py,vx_pull.py}`、`.github/workflows/ci.yml`、`docs/index.html` を `VX_VERSION_STR = "1.1.0"` に統一しました。

---

## 2. 統合されたコミュニティ Pull Request

`CUDAXceed v1.1.0` に統合され全 12 フォークへ展開された 3 名のコミュニティコントリビュータに感謝いたします：

- **`@USSUERNAME`**（**`CUDAXceed#16`**、マージ `b62f8b9`）：バッチサイズ・キャッシュ済みプレフィックス間の Volta `sm_70` `Q4_K` バッチサービング整合性を安定化し、Tensor Core による `Q4_K` プロンプト処理（`33–192` 行）および DFlash ドラフター高速化（`AXD_VOLTA_Q4K_MMQ_INT8`、`AXD_VOLTA_Q4K_TC_INT8`、`AXD_VOLTA_Q4K_DRAFT_TC`）、KV モード・アクティブスロット別の Volta DFlash 行配分、コミュニティ Muse RoPE レイアウト準拠、検証ウィンドウに基づく DDTree 深度制限、ソート前 top-p パーティショニングを実装。
- **`@whguswka`**（**`CUDAXceed#17`**、マージ `1bd492e`）：ビジョンスクラッチ VRAM 予約、DSA 分割とスコア行圧縮、MXFP4 スーパーチャンク・Tensor Core MoE カーネルおよび関連する合成／プランナー検証・ランタイムスイッチにより `Mistral 5` 長文 MoE・DSA 経路を最適化。
- **`@SINANJJ-tech`**（**`VoltaXceed#76`**、取り込み `b8ca903`）：`Mistral 5` の `VTQ_T4` CPU エキスパート高速化、ロード安全性強化、単一 Tesla V100 での 512K コンテキスト回答品質改善を実現。

---

## 3. 実機ハードウェア・テスト検証マトリクス

以下の結果はすべて実機ハードウェアで直接記録された一次実測データです（推定値ゼロ）：

| 検証対象 | プラットフォーム・ハードウェア・条件 | 検証結果 |
| :--- | :--- | :--- |
| **H100 `sm_90a` フル CUDA ビルド・CTest・Kcheck** | 1× NVIDIA H100 80GB HBM3 SXM5（`sm_90a`）、GCC 13.3 + CUDA 12.9（`-DVX_WERROR=ON`） | **37/37 CTest PASS**（`47.02 s`）、`vx dense kcheck` **`0 failure(s)`**、`vx gpu-kcheck --synthetic` **`0 failure(s)`**、`CUPTI dropped=0`、WGMMA `STL=0`、C7514 `0` |
| **FITQ 2.0 Volta・Ampere ビルド・スピル・ルーフライン** | Tesla V100（`sm_70`、GCC 13 + CUDA 12.9）& RTX 3060（`sm_86`、MSVC `/W4 /WX` + CUDA 12.9） | 警告 `0`、`296` Dense + `119` MoE FITQ 2.0 カーネル全域 `0 B` スピル／スタック（`sm_70`・`sm_86`）、V100・RTX 3060 kcheck **`0 failure(s)`** |
| **ホスト単体ビルド・ユニット／ポリシー CTest スイート** | Linux GCC `-DVX_CUDA=OFF -DVX_WERROR=ON`（Wave 4・Silicon Atlas フィクスチャ含む） | **173/173 ターゲット**、エラー／警告 `0`、**38/38 CTest PASS**、`vx-plan-fixture` **PASS 27**、`vx-hopper-policy-fixture` **PASS**、`vx-silicon-atlas-policy-fixture` **PASS**、`vx-blackwell-wave4-policy-fixture` **PASS**、`vx-export-fork-selftest` **`12/12` PASS** |
| **13 リグ / 14 プロファイル実測ベンチマークスイート** | 6 世代ネイティブ NVIDIA アーキテクチャ（`sm_70`、`sm_75`、`sm_80/86`、`sm_89`、`sm_90a`、`sm_120a`）、`sparkDash` + `sparkDash-KO` | 単独実測表：**[docs/BENCHMARKS.ja.md](BENCHMARKS.ja.md)**（推定値 `0`、他プロジェクト比較 `0`） |
| **リリース前 PR レビューゲート** | Codex PR レビューゲート v2.1（`gpt-6.3-astra`、`-s read-only`）、各マイルストーンおよび最終リリース diff | Hopper/FITQ2/Mistral5 R1 P1 クローズ（`a50f3c8`）、Blackwell Wave 4 R1 P1-1..3 クローズ（`bf6c5ab`）、最終リリース diff **`P0=0 / P1=0`** |

---

## 4. 12 フォークエコシステム バージョンマップ（`v1.0.1 → v1.1.0`）

全 12 特化派生リポジトリは `scripts/export_fork.py --target all --dest-root ../fanout --sync-existing` により `CUDAXceed v1.1.0` から決定論的に同期されます（`tests/test_export_fork.py` — `ALL 12 TARGETS PASS` 検証済み）：

| リポジトリ | スコープ | 対象 SM（`CX_ARCH_PACKS`） | バイナリ / エイリアス | バージョン |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70`（`volta;portable`） | `vx`（+ シンボリックリンク／スイート） | `v1.0.1` → **`v1.1.0`** |
| **`VoltaXceed-Dense`** | 軽量 Dense/VLM | `sm_70`（`volta;portable`） | `vxd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`TuringXceed`** | MoE + Dense | `sm_75`（`turing;portable`） | `vx`（+ シンボリックリンク／スイート） | `v1.0.1` → **`v1.1.0`** |
| **`TuringXceed-Dense`** | 軽量 Dense/VLM | `sm_75`（`turing;portable`） | `txd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86`（`ampere;portable`） | `vx`（+ シンボリックリンク／スイート） | `v1.0.1` → **`v1.1.0`** |
| **`AmpereXceed-Dense`** | 軽量 Dense/VLM | `sm_86;sm_80`（`ampere;portable`） | `axd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`AdaXceed`** | MoE + Dense | `sm_89`（`ada;ampere;portable`） | `vx`（+ シンボリックリンク／スイート） | `v1.0.1` → **`v1.1.0`** |
| **`AdaXceed-Dense`** | 軽量 Dense/VLM | `sm_89`（`ada;ampere;portable`） | `adx` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`HopperXceed`** *（新規）* | MoE + Dense | `sm_90a`（`hopper;ampere;portable`） | `vx`（+ シンボリックリンク／スイート） | **`v1.1.0`** *（初回）* |
| **`HopperXceed-Dense`** *（新規）* | 軽量 Dense/VLM | `sm_90a`（`hopper;ampere;portable`） | `hxd` + `vx` | **`v1.1.0`** *（初回）* |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/103a/120a/121a`（`blackwell;ampere;portable`） | `vx`（+ シンボリックリンク／スイート） | `v1.0.1` → **`v1.1.0`** |
| **`BlackwellXceed-Dense`** | 軽量 Dense/VLM | `sm_100a/103a/120a/121a`（`blackwell;ampere;portable`） | `bxd` + `vx` | `v1.0.1` → **`v1.1.0`** |
