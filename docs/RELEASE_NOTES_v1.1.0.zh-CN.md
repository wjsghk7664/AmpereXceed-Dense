# CUDAXceed v1.1.0 发布说明 — 原生 FITQ 2.0、Hopper `sm_90a`（12 分支生态）、Silicon Atlas Wave 1–4 与 H100 屋顶线收敛

<p align="center">
  <a href="RELEASE_NOTES_v1.1.0.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.0.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.0.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.0** 是覆盖 `CUDAXceed` 与全部 **12 个特化派生仓库**（`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、**`HopperXceed`**、`BlackwellXceed` 及 6 个精简 `*-Dense` 分支）的重要次版本里程碑。本版本在 Dense、MoE 与 8 路 AVX2 CPU 卸载全路径正式交付原生 **`FITQ 2.0`**，发布经 H100 80GB SXM5 Cycle 5 屋顶线验证的 **Hopper（`sm_90a`）** 原生架构包，落地 **40-GPU Silicon Atlas Wave 1–4**（含 Blackwell `sm_100a`/`sm_103a` `tcgen05`/TMEM 与硬件 1D TMA Reduce-Add Split-K），新增 **Phase 1 屋顶线**加速与 **7 项 RTX 3090 回归修复**，并合入 **3 个社区 Pull Request**。

---

## 1. 发布核心亮点

### 1.1 专用 `FITQ 2.0` 量化引擎（Dense、MoE、TP2、视觉、DFlash-2 与 AVX2）

- **完整 `FITQ 2.0` 核心编解码器与 Container v2（`src/dense/quant/`、`src/gpu/gpu_fitq2_moe.cu`、`src/offload/cpu_fitq2_moe.cpp`）**：实现全部 15 种格状编码（`fq0p5..fq6`）与 `plain8`、Block-128 A8 激活量化、Container v2 读取器、Dense/TP2/视觉/DFlash-2 与 MoE（`qwen4exp`、`ds41`）运行时、`vx-serve` 中的 Muse `to=self` 推理内容拆分以及专用一致性测试夹具（`vx-fitq2-conformance-fixture`、`vx-fitq2-moe-fixture`），并在 `THIRD_PARTY_NOTICES.md` 中添加配套量化器 [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) 归属声明。
- **Volta `sm_70` 与 Ampere `sm_86` 物理屋顶线收敛（`296` Dense + `119` MoE 内核 `0 B` 溢出）**：
  - **解码（`M=1` 与小批 `R=2..8`）**：合并 `uint4`/`uint2` 两级流水线 GEMV（融合 `inv_rot128`、零 IMUL 环解码、融合 `postnorm+res+rmsnorm+rot128+A8`、融合 `flash_combine+rot128+A8`、融合打包 LM-head argmax、CUDA Graph 捕获）以及寄存器分块多行 GEMV（`1× V100` `Muse-Glimmer-1.5-30B`：`20.81 → 51.80 tok/s` [`2.49×`，达 `71.4 tok/s` HBM2 屋顶线 `72.5%`，GEMV 达 `89.6%` HBM2]；`2× V100 TP2`：`31.11 → 74.39 tok/s` [`2.39×`]；`1× V100` 服务 `C=2` `55.90 / 75.60 tok/s` [`7.62× / 9.00×`]、`C=4` `66.48` [`5.13×`]、`C=8` `78.65` [`3.75×`]）。
  - **预填充（`FITQ2-DirectRegTC`）与 8 路 AVX2 CPU 卸载**：`sm_70` `HMMA.884` DirectRegTC（`1× V100` 4K 预填充 `152.4 → 626.2 tok/s` [`4.11×`]；`2× V100 TP2` 4K `296.6 → 1,133.3 tok/s` [`3.82×`]）、`sm_80+` `cp.async`+`ldmatrix` IMMA（`0 B` 溢出），以及带 `MPOL_BIND` NUMA 条带化的 8 路 AVX2 SIMD 环解码器（`1× V100` + 64 核 EPYC 7452，`65.1%` FFN 卸载：`0.42 → 9.60 tok/s` [端到端 `22.9×`]，CPU 内核 `1,580.3 → 47.3 ms/tok` [`33.4×`]，跑满 PCIe H2D 屋顶线）。

### 1.2 原生 Hopper（`sm_90a`）架构包、12 分支生态与 H100 Cycle 5 屋顶线

- **新增 `HopperXceed` 与 `HopperXceed-Dense` 分支（`src/arch/hopper/`、`fork/profiles/hopperxceed*.cmake`）**：将确定性 SSOT 导出（`scripts/export_fork.py`，`tests/test_export_fork.py` **`12/12 PASS`** 验证）由 10 个扩展至 **12 个特化派生仓库**（`6 MoE + 6 精简 Dense`），新增 `HopperXceed`（`vx`）与 `HopperXceed-Dense`（`hxd` + `vx`）。
- **单体 `sm_90a` WGMMA、TMA 2D、228 KiB FA3/MLA、`W4A8-FP8` 与分组 `MXFP4` MoE**：
  - 3-warpgroup `128×128` 乒乓单体 WGMMA（`FP8`/`INT8`/`FP16`，`STL=0`，零 C7514）、动态 `dlopen` TMA 2D（零 `libcuda.so` 链接依赖）、228 KiB 动态 SMEM FlashAttention-3 / MLA、原生 `W4A8-FP8`（`NVFP4`/`MXFP4` -> E4M3 WGMMA）、`FP8 E4M3` KV 注意力、分组 `MXFP4` MoE QGMMA（`kBN=128`，融合平滑 tanh 截断 `ReLU^2` Down，`amax > 1e-30f` 次正规数保护）、程序化依赖启动 PDL（`griddepcontrol`）、50 MiB L2 驻留（`VX_HOPPER_*`）及流绑定条带暂存。
- **真机 1× H100 80GB HBM3 SXM5 Cycle 5 最终实测（`CUPTI dropped=0`，`STL=0`）**：
  - `Muse-Glimmer-1.5-30B-FITQ2-16G-32k`：4K/16K/32K 预填充 **`9,883.1 / 8,960.1 / 8,095.9 tok/s`**（较 Cycle 0 提升 `5.80× / 5.35× / 4.94×`），`M=1` **`125.71 tok/s`**，纯 AR `C=16` 总计 **`677.23`** / 纯解 **`764.40`**（`4.91×`）。
  - `AX-Muse-Glimmer-1.5-30B-NVFP4`（`W4A8-FP8`）：4K/16K/32K **`10,067.4 / 8,938.4 / 8,074.0 tok/s`**（`5.41× / 4.91× / 4.55×`），`M=1` **`84.76 tok/s`**（`3.85×`），`C=16` 总计 **`789.15`** / 纯解 **`870.93`**。
  - `VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw` + `DFlash2-B16`：4K/16K/32K **`21,598.8 / 19,169.8 / 18,093.4 tok/s`**（`+20.0%`），无损 `DFlash2-B16` EN `T=0.0` Struct **`671.62`**（`E[τ]=9.07`）、EN `T=0.7` Code **`640.66`**（`9.77`）、KO `T=0.0` Struct **`630.33`**（`8.47`）。
  - `BX-NemoChonk-Nano-95B-Uncensored-MXFP4`（100% HBM3 `47.92 GiB`）：4K/16K **`9,933.2 / 9,812.0 tok/s`**（`5.03× / 5.00×`，4/4 确定性），`T=0.0` Struct **`200.64 tok/s`**（最低 TTFT `61 ms`）。

### 1.3 40-GPU Silicon Atlas Wave 1–4 与 Blackwell 特化

- **统一运行时硅片遥测与跨代熔丝探测（`vx-silicon-atlas-policy-fixture`）**：新增 `l2_bytes`、`optin_smem_bytes`（`99/163/227 KiB`）、精确 HBM/GDDR 带宽估算、`<30 us` 动态 `acc_f32_halved` 微探针（`sm_75/86/89/120/121`）、FlashAttention 动态 `acc_f32_halved` 调度、`B300 Ultra（sm_103a）` 识别及跨代优化（Ada DC/WS `128×128` 分块、Turing DS41/VTQ 原生 `sm_75` TC、HY4 GeForce FP16 HMMA 路径）。
- **Wave 4（`src/arch/blackwell/bw_{tma_reduce,datacenter_policy,tcgen05_sm100}.*`、`vx-blackwell-wave4-policy-fixture`）**：
  - 硬件 1D TMA Reduce-Add Split-K 收尾（`sm_90a/100a/103a/120a`，零 `libcuda.so` 依赖）及 fail-closed 确定性回退（`plan_blackwell_splitk_tma_reduce`、`VX_BW_TMA_REDUCE_ADD`）。
  - 消费级 `sm_120a` 单位缩放 UE8M0（`0x7F7F7F7F`）`MXFP8` `2.00×` 吞吐审计（`BXD_MXFP8_NATIVE`）与 FP6 `0.50×` 边界门控。
  - 数据中心 `sm_100a`（B200）与 `sm_103a`（B300 Ultra）`tcgen05`/TMEM（`227 KiB` SMEM、2-WG `LDTM`、PTX ISA 8.8 UTCCP 缩放因子布局、CLC `VX_BW_CLC`、`2× MUFU.EX2`、受 PTX ISA 8.7/8.8 保护的 Ultra `K=96` FP4 `VX_BW_ULTRA_K96`）。

### 1.4 Phase 1 屋顶线、7 项 RTX 3090 回归修复与发布工具对齐

- **Phase 1 屋顶线工具包（`vx-phase1-roofline-fixture`）**：将 `Gemma4Moe` 晋升为 `sm_70`（`HMMA.884`）与 `sm_120a/121a`（`MXFP8`/`mxf4nvf4`/`IMMA`）原生特化，新增 `SuperChunk-Auto` MoE 预填充规划器、兼容 CUDA 12 回退的 CUDA 13 `cudaMemcpyBatchAsync` 封装、构建期 `cuobjdump` 内核栈棘轮（`vx-kernel-stack-ratchet`）、100% 无损 2-bit 草稿头代理（`head_proxy.cuh`）、融合 32 切片 `topk_sliced.cuh` 及卸载/服务五件套（路由偏置零校准预置、O(1) `EXCHANGE_ROTATION`、`DISJOINT_EXPERT_CACHE`、EPYC CCD 交错、Radix LoRA 隔离）。
- **7 项 RTX 3090 `v1.0.1` 回归精准修复（`A1–A4`、`B1–B3`）**：以 `/proc/buddyinfo` 策略（`src/tier/thp_policy.h`）替代生硬的 256 MiB THP 上限、恢复 RAM 常驻 PLE 内联拷贝+DMA、修复 Ampere FITQ HC3 窄矩阵夹紧并在 Pass-1 默认自动调优中恢复 `tc2_16816`、默认关闭 Dense `AdaptiveDraftK`（`AXD_ADAPTIVE_DRAFT_K=1` 可选启用）、缩减冗余 DFlash 显存安全余量（回收 `~112–128 MiB`），并将 Dense 混合 PLE 改为直接内联暂存。
- **版本、CLI 文档与打包一致性**：将 `VX_VERSION_STR = "1.1.0"` 统一同步至 `CMakeLists.txt`、`src/core/version.h`、`src/core/env_registry.h`、`docs/CLI_AND_ENV.md`、全部 12 份 `fork/profiles/*.cmake`、`scripts/{ci_cuda_shard.py,export_fork.py,install.sh,install.ps1,package_windows_release.ps1,sync_hf_catalog.py,vx_pull.py}`、`.github/workflows/ci.yml` 及 `docs/index.html`。

---

## 2. 已合入的社区 Pull Request

感谢以下三位社区贡献者，其 PR 已合入 `CUDAXceed v1.1.0` 并同步至全部 12 个分支：

- **`@USSUERNAME`**（**`CUDAXceed#16`**，合入 `b62f8b9`）：稳定 Volta `sm_70` `Q4_K` 批处理服务在不同批大小与缓存前缀间的一致性，使用 Tensor Core 加速 `Q4_K` 提示词处理（`33–192` 行）与 DFlash 草稿器（`AXD_VOLTA_Q4K_MMQ_INT8`、`AXD_VOLTA_Q4K_TC_INT8`、`AXD_VOLTA_Q4K_DRAFT_TC`），按 KV 模式与活跃槽位分配 Volta DFlash 行预算，遵循社区 Muse RoPE 布局，按验证窗口限制 DDTree 深度，并在排序前分区 top-p 候选。
- **`@whguswka`**（**`CUDAXceed#17`**，合入 `1bd492e`）：通过视觉暂存显存预留、DSA 拆分与分数行压缩、MXFP4 超级分块及 Tensor Core MoE 内核与对应合成/规划校验和运行时开关，优化 `Mistral 5` 长上下文 MoE 与 DSA 路径。
- **`@SINANJJ-tech`**（**`VoltaXceed#76`**，吸收 `b8ca903`）：加速 `Mistral 5` 的 `VTQ_T4` CPU 专家计算、增强加载安全性，并改善单卡 Tesla V100 在 512K 上下文下的回答质量。

---

## 3. 物理硬件与测试验证矩阵

以下结果均为实机硬件上采集的一手实测数据（零估算）：

| 验证目标 | 平台、硬件与条件 | 已验证结果 |
| :--- | :--- | :--- |
| **H100 `sm_90a` 完整 CUDA 构建、CTest 与 Kcheck** | 1× NVIDIA H100 80GB HBM3 SXM5（`sm_90a`），GCC 13.3 + CUDA 12.9（`-DVX_WERROR=ON`） | **37/37 CTest PASS**（`47.02 s`），`vx dense kcheck` **`0 failure(s)`**，`vx gpu-kcheck --synthetic` **`0 failure(s)`**，`CUPTI dropped=0`，WGMMA `STL=0`，C7514 `0` |
| **FITQ 2.0 Volta 与 Ampere 构建、溢出与屋顶线** | Tesla V100（`sm_70`，GCC 13 + CUDA 12.9）与 RTX 3060（`sm_86`，MSVC `/W4 /WX` + CUDA 12.9） | 警告 `0`，`296` Dense + `119` MoE FITQ 2.0 内核全量 `0 B` 溢出/栈（`sm_70` 与 `sm_86`），V100 与 RTX 3060 kcheck **`0 failure(s)`** |
| **仅主机端构建与完整单元/策略 CTest 套件** | Linux GCC `-DVX_CUDA=OFF -DVX_WERROR=ON`（含 Wave 4 与 Silicon Atlas 夹具） | **173/173 目标**，错误/警告 `0`，**38/38 CTest PASS**，`vx-plan-fixture` **PASS 27**，`vx-hopper-policy-fixture` **PASS**，`vx-silicon-atlas-policy-fixture` **PASS**，`vx-blackwell-wave4-policy-fixture` **PASS**，`vx-export-fork-selftest` **`12/12` PASS** |
| **13 平台 / 14 档案已验证实测基准** | 6 代原生 NVIDIA 架构（`sm_70`、`sm_75`、`sm_80/86`、`sm_89`、`sm_90a`、`sm_120a`），`sparkDash` + `sparkDash-KO` | 完整独立实测表见 **[docs/BENCHMARKS.zh-CN.md](BENCHMARKS.zh-CN.md)**（零估算、零第三方对比） |
| **发布前 PR 审查门禁** | Codex PR 审查门禁 v2.1（`gpt-6.3-astra`，`-s read-only`），覆盖各里程碑与最终发布 diff | Hopper/FITQ2/Mistral5 R1 P1 闭环（`a50f3c8`），Blackwell Wave 4 R1 P1-1..3 闭环（`bf6c5ab`），最终发布 diff **`P0=0 / P1=0`** |

---

## 4. 12 分支生态版本升级映射（`v1.0.1 → v1.1.0`）

全部 12 个特化派生仓库通过 `scripts/export_fork.py --target all --dest-root ../fanout --sync-existing` 从 `CUDAXceed v1.1.0` 确定性同步（`tests/test_export_fork.py` 验证 `ALL 12 TARGETS PASS`）：

| 仓库名 | 范围 | 目标 SM（`CX_ARCH_PACKS`） | 二进制 / 别名 | 版本 |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70`（`volta;portable`） | `vx`（+ 符号链接/套件） | `v1.0.1` → **`v1.1.0`** |
| **`VoltaXceed-Dense`** | 精简 Dense/VLM | `sm_70`（`volta;portable`） | `vxd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`TuringXceed`** | MoE + Dense | `sm_75`（`turing;portable`） | `vx`（+ 符号链接/套件） | `v1.0.1` → **`v1.1.0`** |
| **`TuringXceed-Dense`** | 精简 Dense/VLM | `sm_75`（`turing;portable`） | `txd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86`（`ampere;portable`） | `vx`（+ 符号链接/套件） | `v1.0.1` → **`v1.1.0`** |
| **`AmpereXceed-Dense`** | 精简 Dense/VLM | `sm_86;sm_80`（`ampere;portable`） | `axd` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`AdaXceed`** | MoE + Dense | `sm_89`（`ada;ampere;portable`） | `vx`（+ 符号链接/套件） | `v1.0.1` → **`v1.1.0`** |
| **`AdaXceed-Dense`** | 精简 Dense/VLM | `sm_89`（`ada;ampere;portable`） | `adx` + `vx` | `v1.0.1` → **`v1.1.0`** |
| **`HopperXceed`** *（新增）* | MoE + Dense | `sm_90a`（`hopper;ampere;portable`） | `vx`（+ 符号链接/套件） | **`v1.1.0`** *（首发）* |
| **`HopperXceed-Dense`** *（新增）* | 精简 Dense/VLM | `sm_90a`（`hopper;ampere;portable`） | `hxd` + `vx` | **`v1.1.0`** *（首发）* |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/103a/120a/121a`（`blackwell;ampere;portable`） | `vx`（+ 符号链接/套件） | `v1.0.1` → **`v1.1.0`** |
| **`BlackwellXceed-Dense`** | 精简 Dense/VLM | `sm_100a/103a/120a/121a`（`blackwell;ampere;portable`） | `bxd` + `vx` | `v1.0.1` → **`v1.1.0`** |
