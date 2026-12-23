#include "plan/dense_planner.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "core/error.h"

namespace axd::plan {

namespace {

// On Windows WDDM, `cudaMemGetInfo` reports per-process virtual WDDM quota even when other desktop
// processes hold 2+ GiB of physical GDDR6, risking silent WDDM paging over PCIe.
// Querying `nvml.dll` via PCI bus ID (`nvmlDeviceGetHandleByPciBusId_v2`) returns the TRUE physical
// free GDDR for the exact CUDA device (never mixing up CUDA vs NVML ordinals) and cleanly shuts down NVML.
uint64_t query_nvml_physical_free_vram(std::string_view pci_bus_id, int fallback_gpu_idx) {
#if defined(_WIN32)
  struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
  };
  HMODULE h = LoadLibraryW(L"nvml.dll");
  if (!h) {
    wchar_t pf[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableW(L"ProgramFiles", pf, MAX_PATH);
    if (n > 0 && n < MAX_PATH - 40) {
      std::wstring nvsmi = std::wstring(pf) + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
      h = LoadLibraryExW(nvsmi.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
  }
  if (!h) return 0;
  using FnInit = int (*)();
  using FnShutdown = int (*)();
  using FnGetByPci = int (*)(const char*, void**);
  using FnGetDev = int (*)(unsigned int, void**);
  using FnGetMem = int (*)(void*, NvmlMemory*);
  auto fn_init = reinterpret_cast<FnInit>(GetProcAddress(h, "nvmlInit_v2"));
  auto fn_shutdown = reinterpret_cast<FnShutdown>(GetProcAddress(h, "nvmlShutdown"));
  auto fn_by_pci = reinterpret_cast<FnGetByPci>(GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2"));
  auto fn_dev = reinterpret_cast<FnGetDev>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2"));
  auto fn_mem = reinterpret_cast<FnGetMem>(GetProcAddress(h, "nvmlDeviceGetMemoryInfo"));
  uint64_t phys_free = 0;
  if (fn_init && fn_mem && fn_init() == 0) {
    void* dev = nullptr;
    bool got_dev = false;
    if (!pci_bus_id.empty() && fn_by_pci) {
      std::string pci_s(pci_bus_id);
      got_dev = (fn_by_pci(pci_s.c_str(), &dev) == 0 && dev != nullptr);
    }
    if (!got_dev && fn_dev) {
      got_dev = (fn_dev(static_cast<unsigned int>(std::max(0, fallback_gpu_idx)), &dev) == 0 && dev != nullptr);
    }
    NvmlMemory mem{};
    if (got_dev && fn_mem(dev, &mem) == 0) {
      phys_free = static_cast<uint64_t>(mem.free);
    }
    if (fn_shutdown) fn_shutdown();
  }
  FreeLibrary(h);
  return phys_free;
#else
  (void)pci_bus_id;
  (void)fallback_gpu_idx;
  return 0;
#endif
}

}  // namespace

uint64_t query_physical_free_vram_bytes(int gpu_idx, std::string_view pci_bus_id) {
  return query_nvml_physical_free_vram(pci_bus_id, gpu_idx);
}

HardwareEnvelope envelope_from_probe(const vx::probe::Result& pr, int gpu_idx) {
  HardwareEnvelope env;
  env.host_ram_avail_bytes = pr.mem.available > 0 ? pr.mem.available : pr.mem.total;

  // Deterministic Memory-Controller NUMA Node Selector:
  // On multi-die systems (e.g. Threadripper 2970WX: Nodes {0, 2} own local quad-channel DDR4 while Nodes {1, 3} have 0 local DRAM!),
  // select ALL NUMA nodes that physically own local DRAM (`max(mem_total, mem_free) > 512 MiB`) and count exact physical cores
  // on those DRAM dies (12 physical cores = 6 + 6 on {0, 2}), leaving SMT siblings free so main thread never preempts workers!
  std::unordered_set<int> dram_node_set;
  for (const auto& n : pr.mem.nodes) {
    if (std::max(n.mem_total, n.mem_free) > (512ull * 1024 * 1024) && !n.cpus.empty()) {
      env.active_numa_nodes.push_back(n.id);
      dram_node_set.insert(n.id);
    }
  }

  double sum_selected_nodes_bw = 0.0;
  int selected_workers = 0;
  if (!dram_node_set.empty()) {
    std::unordered_set<int> seen_phys;
    for (const auto& lc : pr.cpu.cpus) {
      if (lc.kind == vx::platform::CoreKind::Efficiency) continue;
      if (dram_node_set.count(lc.numa_node) == 0) continue;
      const int core_key = (lc.core >= 0) ? (lc.package * 65536 + lc.core) : lc.id;
      if (seen_phys.insert(core_key).second) ++selected_workers;
    }
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0 && dram_node_set.count(mb.node) > 0) {
        sum_selected_nodes_bw += mb.read_gbs;
      }
    }
  } else {
    double max_node_bw = 0.0;
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0) max_node_bw = std::max(max_node_bw, mb.read_gbs);
    }
    if (max_node_bw > 1.0 && pr.membw.size() > 1) {
      for (const auto& mb : pr.membw) {
        if (mb.node >= 0 && mb.read_gbs >= max_node_bw * 0.72) {
          env.active_numa_nodes.push_back(mb.node);
          sum_selected_nodes_bw += mb.read_gbs;
          selected_workers += std::max(1, mb.threads);
        }
      }
    }
  }

  double all_bw = 0.0;
  for (const auto& mb : pr.worker_bw_curve) all_bw = std::max(all_bw, mb.read_gbs);
  for (const auto& mb : pr.membw) if (mb.node < 0) all_bw = std::max(all_bw, mb.read_gbs);

  const double raw_ram_bw = std::max(sum_selected_nodes_bw, all_bw);
  if (!env.active_numa_nodes.empty() && selected_workers > 0) {
    env.cpu_workers = selected_workers;
  } else {
    env.active_numa_nodes.clear();
    env.cpu_workers = std::max(1, pr.cpu.physical_cores > 0 ? pr.cpu.physical_cores : 8);
  }
  env.cpu_total_phys_cores = std::max(env.cpu_workers, pr.cpu.physical_cores > 0 ? pr.cpu.physical_cores : env.cpu_workers);
  // Under concurrent PCIe H2D DMA (~13 GB/s sharing DDR4 channels with CPU cores!), net concurrent Dual-NUMA
  // `vpmaddubsw` INT8 AVX2 read rate is ~66% of unloaded raw DRAM stream BW (~35 GB/s on 2970WX {0,2}).
  env.cpu_avx2_bw_gbs = std::max(18.0, (raw_ram_bw > 5.0 ? raw_ram_bw : 50.0) * 0.66);

  const vx::probe::GpuInfo* found_gpu = nullptr;
  for (const auto& g : pr.gpus) {
    if (g.index == gpu_idx) { found_gpu = &g; break; }
  }
  if (!found_gpu && gpu_idx >= 0 && static_cast<size_t>(gpu_idx) < pr.gpus.size()) {
    found_gpu = &pr.gpus[gpu_idx];
  }
  if (!found_gpu && !pr.gpus.empty()) {
    found_gpu = &pr.gpus[0];
  }
  int resolved_gpu_idx = gpu_idx;
  if (found_gpu) {
    const auto& g = *found_gpu;
    resolved_gpu_idx = g.index;
    env.gpu_name = std::format("{} (sm_{}{})", g.name, g.cc_major, g.cc_minor);
    env.cc_major = g.cc_major;
    env.cc_minor = g.cc_minor;
    env.is_wddm = (g.driver_model == "WDDM");
    env.vram_total_bytes = g.vram_total;
    env.vram_free_bytes = g.vram_free > 0 ? g.vram_free : static_cast<uint64_t>(g.vram_total * 0.94);
    const uint64_t nvml_free = query_nvml_physical_free_vram(g.pci_bus_id, g.index);
    if (nvml_free > 0 && nvml_free < env.vram_free_bytes) {
      env.vram_free_bytes = nvml_free;
    }
    // Note: Do NOT subtract a second WDDM margin here — `build_split_plan` applies the single physical
    // `opts.wddm_margin_bytes` guard above `env.vram_free_bytes` (fixes prior double-counted -1856 MiB loss!).
  }
  for (const auto& lk : pr.links) {
    if (lk.gpu == resolved_gpu_idx) {
      if (lk.hbm_gbs > 10.0) env.gddr_bw_gbs = lk.hbm_gbs;
      if (lk.h2d_gbs > 1.0) env.pcie_h2d_bw_gbs = lk.h2d_gbs;
      break;
    }
  }
  return env;
}

HardwareEnvelope make_preset_card(std::string_view slug) {
  HardwareEnvelope e;
  if (slug == "v100-16g" || slug == "v100") {
    e.gpu_name = "NVIDIA Tesla V100-SXM2-16GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15950ull * 1024 * 1024;
    e.gddr_bw_gbs = 830.0;  // Practical sustained HBM2 BW on V100 SXM2 (900 GB/s peak)
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 65.0;
    e.cpu_workers = 16;
  } else if (slug == "v100-pcie-16g") {
    e.gpu_name = "NVIDIA Tesla V100-PCIE-16GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15950ull * 1024 * 1024;
    e.gddr_bw_gbs = 810.0;
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 16;
  } else if (slug == "v100-32g") {
    e.gpu_name = "NVIDIA Tesla V100-SXM2-32GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 32ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 31800ull * 1024 * 1024;
    e.gddr_bw_gbs = 835.0;
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 70.0;
    e.cpu_workers = 16;
  } else if (slug == "t4-16g") {
    e.gpu_name = "NVIDIA Tesla T4 16GB (sm_75, GDDR6 320 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 5;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15700ull * 1024 * 1024;
    e.gddr_bw_gbs = 295.0;
    e.pcie_h2d_bw_gbs = 12.5;
    e.cpu_avx2_bw_gbs = 55.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3060-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 3060 12GB (sm_86, PCIe 3.0/4.0)";
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11500ull * 1024 * 1024;
    e.gddr_bw_gbs = 328.0;
    e.pcie_h2d_bw_gbs = 13.0;
    e.cpu_avx2_bw_gbs = 50.0;
    e.cpu_workers = 12;
    e.active_numa_nodes = {0, 2};
  } else if (slug == "rtx3070-8g" || slug == "rtx3060ti-8g") {
    e.gpu_name = "NVIDIA GeForce RTX 3070 8GB (sm_86, PCIe 4.0)";
    e.vram_total_bytes = 8ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 7550ull * 1024 * 1024;
    e.gddr_bw_gbs = 415.0;
    e.pcie_h2d_bw_gbs = 24.0;
    e.cpu_avx2_bw_gbs = 54.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3080-10g") {
    e.gpu_name = "NVIDIA GeForce RTX 3080 10GB (sm_86, GDDR6X)";
    e.vram_total_bytes = 10ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 9450ull * 1024 * 1024;
    e.gddr_bw_gbs = 690.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 58.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3090-24g") {
    e.gpu_name = "NVIDIA GeForce RTX 3090 24GB (sm_86, GDDR6X)";
    e.vram_total_bytes = 24ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 23000ull * 1024 * 1024;
    e.gddr_bw_gbs = 850.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 62.0;
    e.cpu_workers = 16;
  } else {
    vx::fail("make_preset_card: unknown card '{}' (expected v100-16g, v100-32g, t4-16g, rtx3060-12g, rtx3070-8g, rtx3080-10g, rtx3090-24g)", slug);
  }
  return e;
}

SplitPlan build_split_plan(const model::DenseModelSpec& m, const HardwareEnvelope& hw, const PlanOptions& opts) {
  SplitPlan p;
  p.hw = hw;
  p.opts = opts;
  p.layers.resize(m.n_layer);

  // 1. Strict physical GDDR6 WDDM safety margin (prevents Windows WDDM from silently paging weights to PCIe shared RAM!).
  const uint64_t margin = hw.is_wddm ? opts.wddm_margin_bytes : (256ull * 1024 * 1024);
  const uint64_t cap_total = (hw.vram_total_bytes > margin) ? (hw.vram_total_bytes - margin) : 0;
  const uint64_t free_safe = (hw.vram_free_bytes > margin) ? (hw.vram_free_bytes - margin) : (hw.vram_free_bytes / 2);
  p.usable_vram_budget = std::min(cap_total, free_safe);

  // Multi-GPU Mode Resolution (`opts.devices.size() > 1`):
  //   - `TP=2`: When `opts.tp_world == 2` (or `opts.devices.size() == 2 && opts.parallel_pref != ParallelPref::Pipeline`
  //     and symmetric per-GPU VRAM fits the 2-way sharded model cleanly), compute exact per-GPU VRAM ledger!
  //   - `PP`: Otherwise sum usable VRAM across all selected GPUs and assign contiguous layer ranges proportionally.
  p.tp_world = 1;
  p.tp_p2p = false;
  p.tp_nvlink = false;
  p.tp_link_label = "single-gpu";
  p.layer_device.assign(static_cast<size_t>(m.n_layer), opts.devices.empty() ? 0 : opts.devices[0]);

  validate_parallel_devices(opts.parallel_pref, opts.devices, "dense_planner");
  if (opts.tp_world == 2 && !opts.devices.empty() &&
      (opts.devices.size() != 2 || opts.devices[0] == opts.devices[1])) {
    vx::fail("dense_planner: TP=2 requires exactly 2 distinct GPUs, got {} device(s)", opts.devices.size());
  }
  // R4 P1-8: Enforce `--tensor-split` count matches selected device count even on single GPU!
  if (!opts.tensor_split.empty()) {
    const size_t eff_devs = opts.devices.empty() ? 1u : opts.devices.size();
    if (opts.tensor_split.size() != eff_devs) {
      vx::fail("dense_planner: --tensor-split count ({}) must match selected --devices count ({})",
               opts.tensor_split.size(), eff_devs);
    }
  }

  const bool explicit_tp2 = (opts.tp_world == 2) ||
                            (opts.parallel_pref == ParallelPref::TensorParallel);
  if (explicit_tp2 && !opts.tensor_split.empty()) {
    vx::fail("dense_planner: --tensor-split cannot be combined with explicit --parallel tp "
             "(TP=2 shards weights 50/50 symmetrically; use --parallel pp or --parallel auto for manual GPU ratios)");
  }
  const bool distinct_pair = (opts.devices.size() == 2 && opts.devices[0] != opts.devices[1]);
  const bool heads_tp2_ok = model_heads_tp2_compatible(m);
  if (explicit_tp2 && !heads_tp2_ok) {
    vx::fail("dense_planner: --parallel tp requires even n_head and even n_head_kv (or MQA n_head_kv=1) across all layers");
  }
  // Empirical 2x RTX 3090 Non-P2P showdown (Muse-Glimmer 30B 4.5bpw): TP=2 Host-DMA (replicated+AG1)
  // beats PP=2 across 100% of workloads (+44.8%..+46.5% 4K-32K prefill, +37.5%..+42.9% M=1 AR,
  // +58.1% E2E / 2.10x pure decode at C=32, -47.7% TTFT, plus exclusive DFlash-2 support).
  // Therefore Auto mode always prefers TP=2 on symmetric Full-VRAM 2-GPU FITQ 1.0 pairs (even Non-P2P)
  // and falls back to PP only when GPUs are asymmetric (<70% free ratio), overflow Full-VRAM, or >2 GPUs.
  const bool auto_try_tp2 = (!explicit_tp2 && distinct_pair && m.is_fitq1_container &&
                             heads_tp2_ok && opts.parallel_pref == ParallelPref::Auto &&
                             opts.tensor_split.empty());
  bool use_tp2 = explicit_tp2;

  if (auto_try_tp2) {
    // Check if the 2 GPUs have symmetric-enough free VRAM (>= 70% ratio) to fit the 2-way sharded model 100% in VRAM!
    uint64_t min_avail = p.usable_vram_budget;
    bool symmetric_ok = true;
    if (opts.device_vram_free_bytes.size() >= 2) {
      const uint64_t r0 = opts.device_vram_free_bytes[0];
      const uint64_t r1 = opts.device_vram_free_bytes[1];
      if (r0 > 0 && r1 > 0) {
        const uint64_t lo = std::min(r0, r1);
        const uint64_t hi = std::max(r0, r1);
        if (static_cast<double>(lo) / static_cast<double>(hi) < 0.70) symmetric_ok = false;
      }
      for (size_t g = 0; g < 2; ++g) {
        const uint64_t raw_g = opts.device_vram_free_bytes[g];
        if (raw_g > 0) {
          const uint64_t av = (raw_g > margin) ? (raw_g - margin) : (raw_g / 2);
          min_avail = std::min(min_avail, av);
        }
      }
    }
    const uint64_t est_half_weights =
        (m.bytes_attn_total + m.bytes_ffn_total) / 2ull +
        (opts.tp_keep_full_head_on_rank0 ? m.bytes_head : (m.bytes_head / 2ull)) +
        m.bytes_norms;
    const uint64_t est_ws = (m.is_fitq1_container ? (416ull << 20) : (272ull << 20)) +
                            ((opts.max_slots > 1) ? (128ull << 20) : 0ull) + opts.vision_vram_bytes;
    const double elem_b = opts.kv_fp4 ? 0.5625 : (opts.kv_fp8_or_q8 ? 1.03125 : 2.0);
    uint64_t est_kv_half = 0;
    const int ctx0 = std::max(64, opts.max_context);
    const int slots0 = std::clamp(opts.max_slots, 1, 32);
    const int spad0 = std::max(32, opts.spec_window_m) + 8;
    for (int l = 0; l < m.n_layer; ++l) {
      const auto& ls = m.layers[static_cast<size_t>(l)];
      const bool kv_sh = (ls.n_head_kv >= 2 && (ls.n_head_kv % 2) == 0);
      const uint64_t rows0 = (slots0 > 1 && opts.paged_kv_pool_tokens > 0)
                                 ? (static_cast<uint64_t>((std::max(ctx0, opts.paged_kv_pool_tokens) + 15) / 16) * 16ull +
                                    static_cast<uint64_t>(slots0 * spad0))
                                 : (static_cast<uint64_t>(ls.is_sliding ? (ls.sliding_window + 512 + spad0) : (ctx0 + spad0)) *
                                    static_cast<uint64_t>(slots0));
      const int kvd_eff = kv_sh ? (ls.kv_dim() / 2) : ls.kv_dim();
      est_kv_half += static_cast<uint64_t>(std::ceil(static_cast<double>(rows0) * 2.0 * kvd_eff * elem_b));
    }
    const uint64_t est_total_per_gpu = est_half_weights + est_ws + est_kv_half +
                                       ((opts.spec_window_m > 1) ? opts.drafter_vram_bytes : 0ull);
    if (symmetric_ok && est_total_per_gpu <= min_avail) {
      use_tp2 = true;
    }
  }

  std::vector<uint64_t> dev_avail;
  std::vector<int> layer_stage(static_cast<size_t>(m.n_layer), 0);
  if (use_tp2) {
    p.tp_world = 2;
    if (opts.tp_link_mode == TpLinkMode::Host) {
      p.tp_nvlink = false;
      p.tp_p2p = false;
      p.tp_link_label = "PCIe-Host-DMA";
    } else {
      p.tp_nvlink = opts.tp_nvlink;
      p.tp_p2p = opts.tp_p2p || opts.tp_nvlink;
      if (opts.tp_nvlink) p.tp_link_label = "NVLink-P2P";
      else if (opts.tp_p2p || opts.tp_link_mode == TpLinkMode::P2P) p.tp_link_label = "PCIe-P2P";
      else p.tp_link_label = "TP2-Auto";
    }
    dev_avail.assign(2, p.usable_vram_budget);
    if (opts.device_vram_free_bytes.size() >= 2) {
      uint64_t min_avail = UINT64_MAX;
      for (size_t g = 0; g < 2; ++g) {
        const uint64_t raw_g = opts.device_vram_free_bytes[g];
        if (raw_g > 0) {
          const uint64_t av = (raw_g > margin) ? (raw_g - margin) : (raw_g / 2);
          dev_avail[g] = av;
          min_avail = std::min(min_avail, av);
        }
      }
      if (min_avail != UINT64_MAX) p.usable_vram_budget = min_avail;
    }
  } else if (opts.devices.size() > 1) {
    p.tp_link_label = "Pipeline-PP";
    const size_t ng = opts.devices.size();
    dev_avail.assign(ng, p.usable_vram_budget);
    uint64_t total_multi_vram = 0;
    for (size_t g = 0; g < ng; ++g) {
      if (g < opts.device_vram_free_bytes.size() && opts.device_vram_free_bytes[g] > 0) {
        const uint64_t raw_g = opts.device_vram_free_bytes[g];
        dev_avail[g] = (raw_g > margin) ? (raw_g - margin) : (raw_g / 2);
      }
      total_multi_vram += dev_avail[g];
    }
    p.usable_vram_budget = total_multi_vram;
    // Account for manual `--tensor-split` weights if provided, else apportion proportionally to VRAM (reserving head on last GPU):
    std::vector<double> w_share(ng, 0.0);
    double w_sum = 0.0;
    if (!opts.tensor_split.empty()) {
      for (size_t g = 0; g < ng; ++g) {
        const float raw_w = (g < opts.tensor_split.size()) ? opts.tensor_split[g] : opts.tensor_split.back();
        w_share[g] = std::max(1e-3, static_cast<double>(raw_w));
        w_sum += w_share[g];
      }
    } else {
      for (size_t g = 0; g < ng; ++g) {
        uint64_t eff = dev_avail[g];
        if (g + 1 == ng) {
          const uint64_t head_res = m.bytes_head + m.bytes_norms;
          eff = (eff > head_res) ? (eff - head_res) : (eff / 4);
        }
        w_share[g] = static_cast<double>(std::max<uint64_t>(1ull, eff));
        w_sum += w_share[g];
      }
    }
    int assigned = 0;
    for (size_t g = 0; g < ng; ++g) {
      int end_l = m.n_layer;
      if (g + 1 < ng) {
        const int remain_devs = static_cast<int>(ng - 1 - g);
        const int max_end = std::max(assigned, m.n_layer - remain_devs);
        const int min_end = std::min(assigned + 1, max_end);
        const int want = assigned + std::max(1, static_cast<int>(std::llround(
                                                    static_cast<double>(m.n_layer) * (w_share[g] / w_sum))));
        end_l = std::clamp(want, min_end, max_end);
      }
      for (int l = assigned; l < end_l; ++l) {
        p.layer_device[static_cast<size_t>(l)] = opts.devices[g];
        layer_stage[static_cast<size_t>(l)] = static_cast<int>(g);
      }
      assigned = end_l;
    }
  } else {
    dev_avail = {p.usable_vram_budget};
  }

  // 2. Exact KV Cache sizing matching HybridDenseEngine / Fitq1EngineBackend allocations (`2 * kv_dim` per layer).
  //    FP4-KV (NVFP4-E2M1 + FWHT-32 + 1 fp16 scale / 32 dims) = 0.5625 B/elem (-45.5% vs INT8, -71.9% vs FP16!).
  const double elem_bytes = opts.kv_fp4 ? 0.5625 : (opts.kv_fp8_or_q8 ? 1.03125 : 2.0);
  uint64_t kv_opt = 0;
  uint64_t kv_naive = 0;
  std::vector<uint64_t> layer_kv_bytes(static_cast<size_t>(m.n_layer), 0);
  const int ctx = std::max(64, opts.max_context);
  const int slots = std::clamp(opts.max_slots, 1, 32);
  const int spec_pad = std::max(32, opts.spec_window_m) + 8;  // matches kMaxSpecWindow (32) + 8
  if (slots > 1 && opts.paged_kv_pool_tokens > 0) {
    const int pool_toks = std::max(ctx, opts.paged_kv_pool_tokens);
    p.paged_kv_global_blocks = (pool_toks + 15) / 16;
    p.paged_kv_swa_blocks = (pool_toks + 15) / 16;
  }
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[l];
    // Naive baseline is always FP16 full-context (2 B * K + V on all layers).
    kv_naive += static_cast<uint64_t>(ctx) * 2ull * ls.kv_dim() * 2ull * static_cast<uint64_t>(slots);

    // Engines allocate `sliding_window + 512 + spec_pad` for SWA layers and `ctx + spec_pad` for Global layers,
    // with separate K and V buffers per concurrent KV slot (or unified paged block pool when `paged_kv_pool_tokens > 0`).
    uint64_t layer_tok_rows = 0;
    if (slots > 1 && opts.paged_kv_pool_tokens > 0) {
      const int pool_blks = ls.is_sliding ? p.paged_kv_swa_blocks : p.paged_kv_global_blocks;
      layer_tok_rows = static_cast<uint64_t>(pool_blks) * 16ull + static_cast<uint64_t>(slots) * static_cast<uint64_t>(spec_pad);
    } else {
      const int eff_tokens = ls.is_sliding
                                 ? (ls.sliding_window + 512 + spec_pad)
                                 : (ctx + spec_pad);
      layer_tok_rows = static_cast<uint64_t>(eff_tokens) * static_cast<uint64_t>(slots);
    }
    const bool tp2_kv_sharded = (p.tp_world == 2) && (ls.n_head_kv >= 2) && ((ls.n_head_kv % 2) == 0);
    const int eff_kv_dim = tp2_kv_sharded ? (ls.kv_dim() / 2) : ls.kv_dim();
    const uint64_t lkv = static_cast<uint64_t>(std::ceil(static_cast<double>(layer_tok_rows) * 2.0 * eff_kv_dim * elem_bytes));
    layer_kv_bytes[static_cast<size_t>(l)] = lkv;
    kv_opt += lkv;
  }
  p.kv_cache_vram_bytes = kv_opt;
  p.naive_kv_cache_bytes = kv_naive;

  // 3. Exact Activation + Prefill/DMA Staging Workspace (accounts for 256-512 token prefill buffers + 2-slot prefill/DMA ping-pong!).
  const bool multi_gpu_pp = (p.tp_world == 1 && opts.devices.size() > 1);
  const size_t n_stages = multi_gpu_pp ? opts.devices.size() : 1u;

  uint64_t max_l_ffn = 0;
  std::vector<uint64_t> stage_max_l_ffn(n_stages, 0);
  std::vector<uint64_t> stage_kv(n_stages, 0);
  std::vector<uint64_t> stage_all_attn(n_stages, 0);
  std::vector<uint64_t> stage_all_ffn(n_stages, 0);
  for (int l = 0; l < m.n_layer; ++l) {
    const size_t st = multi_gpu_pp ? static_cast<size_t>(layer_stage[static_cast<size_t>(l)]) : 0u;
    max_l_ffn = std::max(max_l_ffn, m.layer_ffn_bytes[l]);
    stage_max_l_ffn[st] = std::max(stage_max_l_ffn[st], m.layer_ffn_bytes[l]);
    stage_kv[st] += layer_kv_bytes[static_cast<size_t>(l)];
    stage_all_attn[st] += (p.tp_world == 2) ? ((m.layer_attn_bytes[l] + 1ull) / 2ull) : m.layer_attn_bytes[l];
    stage_all_ffn[st] += (p.tp_world == 2) ? ((m.layer_ffn_bytes[l] + 1ull) / 2ull) : m.layer_ffn_bytes[l];
  }
  const uint64_t tp_ring_ws = (p.tp_world == 2) ? (48ull * 1024 * 1024) : 0ull;
  const uint64_t batch_ws_extra = (slots > 1) ? (128ull * 1024 * 1024) : 0ull;
  const uint64_t base_ws_no_vis =
      (m.is_fitq1_container ? (368ull * 1024 * 1024) : (224ull * 1024 * 1024)) +
      batch_ws_extra + tp_ring_ws;
  const uint64_t base_ws = base_ws_no_vis + opts.vision_vram_bytes;
  p.drafter_vram_bytes = (opts.spec_window_m > 1) ? opts.drafter_vram_bytes : 0;
  const uint64_t eff_head_bytes =
      (p.tp_world == 2 && !opts.tp_keep_full_head_on_rank0) ? ((m.bytes_head + 1ull) / 2ull) : m.bytes_head;
  const uint64_t eff_attn_bytes = (p.tp_world == 2) ? ((m.bytes_attn_total + 1ull) / 2ull) : m.bytes_attn_total;
  const uint64_t eff_ffn_bytes = (p.tp_world == 2) ? ((m.bytes_ffn_total + 1ull) / 2ull) : m.bytes_ffn_total;
  const uint64_t all_vram_needed = p.kv_cache_vram_bytes + base_ws + p.drafter_vram_bytes +
                                   eff_head_bytes + m.bytes_norms + eff_attn_bytes + eff_ffn_bytes;
  const bool fits_all_vram = (all_vram_needed <= p.usable_vram_budget);

  // TP=2 backend currently requires 100% Full-VRAM weight residency per GPU (no host DMA/CPU spill).
  if (p.tp_world == 2 && !fits_all_vram) {
    if (explicit_tp2) {
      const double need_g = static_cast<double>(all_vram_needed) / 1073741824.0;
      const double avail_g = static_cast<double>(p.usable_vram_budget) / 1073741824.0;
      vx::fail("dense_planner: --parallel tp requires Full-VRAM residency per GPU, but {:.2f} GiB/GPU needed exceeds {:.2f} GiB/GPU usable (shortfall {:.2f} GiB/GPU; use --parallel pp or lower --ctx / --kv-mode fp4)",
               need_g, avail_g, need_g - avail_g);
    }
    PlanOptions pp_opts = opts;
    pp_opts.parallel_pref = ParallelPref::Pipeline;
    pp_opts.tp_world = 1;
    return build_split_plan(m, hw, pp_opts);
  }

  // Per-stage VRAM budgets & tracking (`n_stages == 1` for single-GPU / TP=2, `n_stages == devices.size()` for PP).
  std::vector<uint64_t> stage_budget(n_stages, p.usable_vram_budget);
  std::vector<uint64_t> stage_base_ws(n_stages, 0);
  std::vector<uint64_t> stage_dma_pp(n_stages, 0);
  std::vector<uint64_t> stage_ws(n_stages, 0);
  std::vector<uint64_t> stage_rem(n_stages, 0);
  std::vector<uint64_t> stage_used_drafter(n_stages, 0);
  std::vector<uint64_t> stage_used_head(n_stages, 0);
  std::vector<uint64_t> stage_used_attn(n_stages, 0);
  std::vector<uint64_t> stage_used_ffn(n_stages, 0);
  std::vector<uint64_t> stage_used_gate(n_stages, 0);

  p.dma_pingpong_vram_bytes = 0;
  p.workspace_vram_bytes = 0;
  for (size_t g = 0; g < n_stages; ++g) {
    stage_budget[g] = multi_gpu_pp ? dev_avail[g] : p.usable_vram_budget;
    stage_base_ws[g] = base_ws_no_vis + ((g == 0) ? opts.vision_vram_bytes : 0ull);
    const uint64_t st_dr = (g == 0) ? p.drafter_vram_bytes : 0ull;
    const uint64_t st_hn = (g + 1 == n_stages) ? (eff_head_bytes + m.bytes_norms) : 0ull;
    const uint64_t st_full = stage_kv[g] + stage_base_ws[g] + st_dr + st_hn + stage_all_attn[g] + stage_all_ffn[g];
    const bool st_fits_all = (st_full <= stage_budget[g]);
    stage_dma_pp[g] = (!st_fits_all)
                          ? std::min<uint64_t>(360ull * 1024 * 1024, stage_max_l_ffn[g] * 3 + 16ull * 1024 * 1024)
                          : 0ull;
    stage_ws[g] = stage_base_ws[g] + stage_dma_pp[g];
    p.dma_pingpong_vram_bytes += stage_dma_pp[g];
    p.workspace_vram_bytes += stage_ws[g];
    stage_rem[g] = stage_budget[g];
  }
  p.host_embd_ple_bytes = m.bytes_embd + m.bytes_ple_ram;

  auto consume_stage_vram = [&](size_t g, uint64_t need) -> bool {
    if (stage_rem[g] >= need) {
      stage_rem[g] -= need;
      return true;
    }
    return false;
  };

  for (size_t g = 0; g < n_stages; ++g) {
    if (!consume_stage_vram(g, stage_kv[g] + stage_ws[g])) {
      if (multi_gpu_pp) {
        vx::fail("dense_planner: GPU {} (device {}) KV cache + workspace ({:.2f} GiB) exceeds per-GPU usable VRAM ({:.2f} GiB)",
                 g, opts.devices[g],
                 (stage_kv[g] + stage_ws[g]) / 1073741824.0,
                 stage_budget[g] / 1073741824.0);
      }
      vx::fail("dense_planner: KV cache + workspace ({:.2f} GiB) exceeds usable VRAM ({:.2f} GiB)",
               (stage_kv[g] + stage_ws[g]) / 1073741824.0,
               stage_budget[g] / 1073741824.0);
    }
  }
  if (p.drafter_vram_bytes > 0) {
    if (consume_stage_vram(0, p.drafter_vram_bytes)) {
      stage_used_drafter[0] = p.drafter_vram_bytes;
    } else {
      p.drafter_vram_bytes = 0;
    }
  }

  // Pin Head + Norms (on last stage in PP) + All Attention layers in VRAM (strictly per-stage!).
  const size_t head_stage = n_stages - 1;
  const uint64_t head_and_norms = eff_head_bytes + m.bytes_norms;
  if (consume_stage_vram(head_stage, head_and_norms)) {
    p.pinned_head_vram_bytes = head_and_norms;
    stage_used_head[head_stage] = head_and_norms;
  } else {
    const uint64_t norms_fit = std::min(stage_rem[head_stage], m.bytes_norms);
    consume_stage_vram(head_stage, norms_fit);
    p.pinned_head_vram_bytes = norms_fit;
    stage_used_head[head_stage] = norms_fit;
    p.host_avx2_ram_bytes += eff_head_bytes;
  }

  std::vector<int> attn_order;
  for (int l = 0; l < m.n_layer; ++l) if (!m.layers[l].is_sliding) attn_order.push_back(l);
  for (int l = 0; l < m.n_layer; ++l) if (m.layers[l].is_sliding) attn_order.push_back(l);
  for (int l : attn_order) {
    const size_t st = multi_gpu_pp ? static_cast<size_t>(layer_stage[static_cast<size_t>(l)]) : 0u;
    const uint64_t ab_l = (p.tp_world == 2) ? ((m.layer_attn_bytes[l] + 1ull) / 2ull) : m.layer_attn_bytes[l];
    if (consume_stage_vram(st, ab_l)) {
      p.layers[l].attn_in_vram = true;
      p.pinned_attn_vram_bytes += ab_l;
      stage_used_attn[st] += ab_l;
      ++p.attn_layers_in_vram;
    } else {
      p.layers[l].attn_in_vram = false;
      p.host_avx2_ram_bytes += ab_l;
    }
  }

  // 4. Hybrid FFN split across VRAM, Async PCIe DMA (GPU), and Dual-NUMA INT8-AVX2 (CPU, FITQ-128 & FITQ 1.0).
  // Non-FITQ types (e.g. VTQ, K-quants) lack pre-unpacked INT8 AVX2 CPU kernels and fall back to scalar dequant on CPU,
  // so route 100% of spilled non-FITQ blocks through fast GPU PCIe DMA slabs instead of scalar CPU offload!
  bool all_layers_gated = true;
  bool all_fitq1_packed = true;
  for (int l = 0; l < m.n_layer; ++l) {
    if (!m.layers[l].has_ffn_gate) all_layers_gated = false;
    const uint32_t ft = m.layers[l].eff_ffn_down_type();
    if (!(ft >= static_cast<uint32_t>(vx::GgmlType::FITQ_T2) &&
          ft <= static_cast<uint32_t>(vx::GgmlType::FITQ_T5))) {
      all_fitq1_packed = false;
    }
  }
  const bool ffn_is_fitq = all_layers_gated &&
                           ((m.is_fitq1_container && all_fitq1_packed) ||
                            (!m.is_fitq1_container &&
                             m.ffn_type >= static_cast<uint32_t>(vx::GgmlType::FITQ_T2) &&
                             m.ffn_type <= static_cast<uint32_t>(vx::GgmlType::FITQ_T5)));
  const bool allow_cpu_ffn = opts.enable_cpu_avx2_overlap && (ffn_is_fitq || !opts.enable_pcie_dma_overlap);
  const double skip_r = (!m.is_fitq1_container && ffn_is_fitq && m.act == model::ActKind::GeGLU)
                            ? std::clamp(opts.cpu_geglu_skip_ratio, 0.0, 0.85)
                            : 0.0;
  const bool use_vram_gate_router = allow_cpu_ffn && (skip_r > 0.01);

  std::vector<int> layer_eff_align(static_cast<size_t>(m.n_layer), 1);
  std::vector<bool> layer_atomic_unsplit(static_cast<size_t>(m.n_layer), false);
  int64_t total_blocks_all = 0;
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[l];
    p.layers[l].layer_idx = l;
    int eff_align = std::max(1, ls.ffn_slice_align_blocks128);
    if (!m.is_fitq1_container) {
      const auto dinfo = vx::ggml_type_info(ls.eff_ffn_down_type());
      if (dinfo && dinfo->block_elems == 256) {
        eff_align = std::lcm(eff_align, 2);
      }
    }
    const bool splittable = (ls.n_ff >= 128 * eff_align) && ((ls.n_ff % (128 * eff_align)) == 0) &&
                            (!m.is_fitq1_container || all_fitq1_packed);
    layer_eff_align[static_cast<size_t>(l)] = eff_align;
    layer_atomic_unsplit[static_cast<size_t>(l)] = !splittable;
    if (splittable) {
      p.layers[l].total_ffn_blocks128 = ls.n_ff / 128;
      total_blocks_all += p.layers[l].total_ffn_blocks128;
    } else {
      p.layers[l].total_ffn_blocks128 = std::max(1, (ls.n_ff + 127) / 128);
      total_blocks_all += p.layers[l].total_ffn_blocks128;
    }
  }

  // Effective CPU read throughput (accounting for pre-unpacked zero-decode INT8/uint8 weights in DDR4 vs compressed FITQ over PCIe!):
  double avg_fitq_blk_b = 50.0;
  if (total_blocks_all > 0 && m.n_embd > 0) {
    avg_fitq_blk_b = static_cast<double>(m.bytes_ffn_total) /
                     (3.0 * static_cast<double>(total_blocks_all) * static_cast<double>(m.n_embd));
  }
  const bool can_unpack_i8 = ffn_is_fitq && (hw.host_ram_avail_bytes > (12ull * 1024 * 1024 * 1024));
  const double unpack_ratio = can_unpack_i8
                                  ? ((m.is_fitq1_container ? 128.0 : 132.0) / std::max(34.0, avg_fitq_blk_b))
                                  : 1.0;

  // When a dedicated VRAM block drafter (e.g. DFlash `B = 16`, `drafter_vram_bytes > 512 MiB`) executes sustained `M = 16..32`
  // verification windows every round, `sm_86` IMMA Tensor Core compute over PCIe DMA remains M-invariant while AVX2 CPU
  // scales across ALL physical cores (`cpu_total_phys_cores`, e.g. 24 cores on 2970WX) with `MR=2` bias-free `u8` GEMM!
  const bool sustained_large_m = (p.drafter_vram_bytes >= (512ull * 1024 * 1024)) && (opts.spec_window_m >= 8);
  const double core_compute_boost =
      std::clamp(static_cast<double>(std::max(hw.cpu_total_phys_cores, hw.cpu_workers)) / std::max(1, hw.cpu_workers), 1.0, 2.0);
  // Calibrated on Threadripper 2970WX (22P convoy-free MR=2 u8 AVX2) + RTX 3060 (PCIe 3.0 x16 13.16 GB/s):
  // hits exact `DMA == Attention + CPU` overlap (~60% DMA on AR, ~83-84% DMA on FITQ 1.0 DFlash-2, ~65% on GGUF DFlash-2)!
  const double mr2_u8_boost = m.is_fitq1_container ? 0.45 : 1.00;
  const double batch_cpu_factor = sustained_large_m
                                      ? std::min(1.0, (core_compute_boost * mr2_u8_boost) /
                                                          (1.0 + 0.14 * static_cast<double>(std::min(opts.spec_window_m, 24) - 1)))
                                      : (m.is_fitq1_container ? 0.75 : ((opts.spec_window_m > 4) ? 0.92 : 1.0));
  const double m_cpu_eff = batch_cpu_factor * (use_vram_gate_router ? 0.68 : 1.0);
  const double active_frac = use_vram_gate_router ? (1.0 - skip_r) : 1.0;
  const double bw_dma = opts.enable_pcie_dma_overlap ? hw.pcie_h2d_bw_gbs : 0.0;
  const double cpu_bytes_factor = (use_vram_gate_router ? ((2.0 / 3.0) * active_frac) : 1.0) * unpack_ratio;
  const double eff_bw_cpu_logical = allow_cpu_ffn
                                        ? ((hw.cpu_avx2_bw_gbs * m_cpu_eff) / std::max(0.1, cpu_bytes_factor))
                                        : 0.0;
  const double auto_dma_share = (bw_dma + eff_bw_cpu_logical > 1e-6) ? (bw_dma / (bw_dma + eff_bw_cpu_logical)) : 0.0;
  const double dma_share = (opts.dma_share_override >= 0.0)
                               ? std::clamp(opts.dma_share_override, 0.0, 1.0)
                               : auto_dma_share;

  // Compute per-stage VRAM fraction for FFN blocks while reserving `1/3` gate bytes for any CPU-routed blocks!
  std::vector<double> stage_vram_frac(n_stages, 1.0);
  for (size_t g = 0; g < n_stages; ++g) {
    const uint64_t st_ffn = stage_all_ffn[g];
    if (st_ffn > stage_rem[g]) {
      if (use_vram_gate_router) {
        const double gate_tax = (1.0 - dma_share) * (1.0 / 3.0);
        const double rhs = static_cast<double>(stage_rem[g]) / static_cast<double>(st_ffn);
        stage_vram_frac[g] = std::clamp((rhs - gate_tax) / std::max(1e-6, 1.0 - gate_tax), 0.0, 1.0);
      } else {
        stage_vram_frac[g] = std::clamp(static_cast<double>(stage_rem[g]) / static_cast<double>(st_ffn), 0.0, 1.0);
      }
    }
  }

  int64_t vram_blks_sum = 0, dma_blks_sum = 0, cpu_blks_sum = 0;
  std::vector<uint64_t> stage_max_single_dma(n_stages, 0);
  std::vector<int64_t> stage_dma_blks(n_stages, 0);
  std::vector<int64_t> stage_cpu_blks(n_stages, 0);

  for (int l = 0; l < m.n_layer; ++l) {
    auto& lp = p.layers[l];
    const size_t st = multi_gpu_pp ? static_cast<size_t>(layer_stage[static_cast<size_t>(l)]) : 0u;
    const int tot = lp.total_ffn_blocks128;
    const int align = layer_eff_align[static_cast<size_t>(l)];
    const uint64_t fbytes_eff = (p.tp_world == 2) ? ((m.layer_ffn_bytes[l] + 1ull) / 2ull) : m.layer_ffn_bytes[l];
    if (layer_atomic_unsplit[static_cast<size_t>(l)]) {
      const uint64_t fbytes = fbytes_eff;
      const int nff = m.layers[l].n_ff;
      if (fbytes <= stage_rem[st]) {
        stage_rem[st] -= fbytes;
        lp.vram_ffn_blocks128 = tot;
        lp.vram_neurons_override = nff;
        lp.dma_neurons_override = 0;
        lp.cpu_neurons_override = 0;
        p.static_ffn_vram_bytes += fbytes;
        stage_used_ffn[st] += fbytes;
        vram_blks_sum += tot;
      } else if (opts.enable_pcie_dma_overlap && !m.is_fitq1_container) {
        lp.dma_ffn_blocks128 = tot;
        lp.vram_neurons_override = 0;
        lp.dma_neurons_override = nff;
        lp.cpu_neurons_override = 0;
        p.host_pinned_dma_bytes += fbytes;
        stage_max_single_dma[st] = std::max(stage_max_single_dma[st], fbytes);
        stage_dma_blks[st] += tot;
        dma_blks_sum += tot;
      } else {
        lp.cpu_ffn_blocks128 = tot;
        lp.vram_neurons_override = 0;
        lp.dma_neurons_override = 0;
        lp.cpu_neurons_override = nff;
        p.host_avx2_ram_bytes += fbytes;
        p.host_avx2_active_bytes += fbytes;
        stage_cpu_blks[st] += tot;
        cpu_blks_sum += tot;
      }
      continue;
    }
    const uint64_t b_per_blk = (tot > 0) ? (fbytes_eff / static_cast<uint64_t>(tot)) : 0;
    const uint64_t gate_b_per_blk = b_per_blk / 3;

    int v_blk = (static_cast<int>(std::floor(tot * stage_vram_frac[st] + 1e-9)) / align) * align;
    int over = tot - v_blk;
    int d_blk = 0, c_blk = 0;
    if (over > 0) {
      if (opts.enable_pcie_dma_overlap && allow_cpu_ffn) {
        const int max_d_aligned = (over / align) * align;
        d_blk = std::clamp(static_cast<int>(std::nearbyint((over * dma_share) / align)) * align, 0, max_d_aligned);
        c_blk = over - d_blk;
      } else if (opts.enable_pcie_dma_overlap) {
        d_blk = over;
      } else {
        c_blk = over;
      }
    }

    uint64_t vram_need_l = static_cast<uint64_t>(v_blk) * b_per_blk +
                           (use_vram_gate_router ? static_cast<uint64_t>(c_blk) * gate_b_per_blk : 0ull);
    while (v_blk > 0 && vram_need_l > stage_rem[st]) {
      const int step = std::min(v_blk, align);
      v_blk -= step;
      if (opts.enable_pcie_dma_overlap && !allow_cpu_ffn) d_blk += step;
      else c_blk += step;
      vram_need_l = static_cast<uint64_t>(v_blk) * b_per_blk +
                    (use_vram_gate_router ? static_cast<uint64_t>(c_blk) * gate_b_per_blk : 0ull);
    }
    const bool gate_fits = (vram_need_l <= stage_rem[st]);
    if (gate_fits) {
      stage_rem[st] -= vram_need_l;
      lp.cpu_gate_in_vram = (use_vram_gate_router && c_blk > 0);
    } else {
      const uint64_t plain_v = static_cast<uint64_t>(v_blk) * b_per_blk;
      stage_rem[st] -= std::min(stage_rem[st], plain_v);
      lp.cpu_gate_in_vram = false;
    }

    lp.vram_ffn_blocks128 = v_blk;
    lp.dma_ffn_blocks128 = d_blk;
    lp.cpu_ffn_blocks128 = c_blk;

    const uint64_t v_bytes = static_cast<uint64_t>(v_blk) * b_per_blk;
    p.static_ffn_vram_bytes += v_bytes;
    stage_used_ffn[st] += v_bytes;
    const uint64_t l_dma_bytes = static_cast<uint64_t>(d_blk) * b_per_blk;
    p.host_pinned_dma_bytes += l_dma_bytes;
    stage_max_single_dma[st] = std::max(stage_max_single_dma[st], l_dma_bytes);

    if (lp.cpu_gate_in_vram) {
      const uint64_t gb = static_cast<uint64_t>(c_blk) * gate_b_per_blk;
      const uint64_t udb = static_cast<uint64_t>(c_blk) * (b_per_blk - gate_b_per_blk);
      p.vram_cpu_gate_router_bytes += gb;
      stage_used_gate[st] += gb;
      p.host_avx2_ram_bytes += udb;
      p.host_avx2_active_bytes += static_cast<uint64_t>(std::ceil(udb * active_frac));
    } else {
      const uint64_t cb = static_cast<uint64_t>(c_blk) * b_per_blk;
      p.host_avx2_ram_bytes += cb;
      p.host_avx2_active_bytes += cb;
    }

    vram_blks_sum += v_blk;
    dma_blks_sum += d_blk;
    cpu_blks_sum += c_blk;
    stage_dma_blks[st] += d_blk;
    stage_cpu_blks[st] += c_blk;
  }

  // Exact-size the 2-slot DMA + 2-slot Prefill CPU ping-pong buffers per stage and pour reclaimed VRAM back into static FFN!
  std::vector<uint64_t> stage_max_single_cpu(n_stages, 0);
  for (int l = 0; l < m.n_layer; ++l) {
    const size_t st = multi_gpu_pp ? static_cast<size_t>(layer_stage[static_cast<size_t>(l)]) : 0u;
    const int tot = p.layers[l].total_ffn_blocks128;
    const uint64_t fbytes_eff = (p.tp_world == 2) ? ((m.layer_ffn_bytes[l] + 1ull) / 2ull) : m.layer_ffn_bytes[l];
    const uint64_t b_per_blk = (tot > 0) ? (fbytes_eff / static_cast<uint64_t>(tot)) : 0;
    stage_max_single_cpu[st] = std::max(stage_max_single_cpu[st],
                                        static_cast<uint64_t>(p.layers[l].cpu_ffn_blocks128) * b_per_blk);
  }
  p.dma_pingpong_vram_bytes = 0;
  p.workspace_vram_bytes = 0;
  for (size_t g = 0; g < n_stages; ++g) {
    const uint64_t exact_pp = ((stage_dma_blks[g] > 0) ? (2ull * stage_max_single_dma[g]) : 0ull) +
                              ((stage_cpu_blks[g] > 0) ? (2ull * stage_max_single_cpu[g]) : 0ull) +
                              ((stage_dma_blks[g] + stage_cpu_blks[g] > 0) ? (4ull * 1024 * 1024) : 0ull);
    if (exact_pp < stage_dma_pp[g]) {
      const uint64_t refund = stage_dma_pp[g] - exact_pp;
      stage_dma_pp[g] = exact_pp;
      stage_ws[g] = stage_base_ws[g] + exact_pp;
      stage_rem[g] += refund;
    }
    p.dma_pingpong_vram_bytes += stage_dma_pp[g];
    p.workspace_vram_bytes += stage_ws[g];
  }

  for (int l : attn_order) {
    const size_t st = multi_gpu_pp ? static_cast<size_t>(layer_stage[static_cast<size_t>(l)]) : 0u;
    if (stage_rem[st] == 0) continue;
    if (layer_atomic_unsplit[static_cast<size_t>(l)]) continue;
    auto& lp = p.layers[l];
    const int tot = lp.total_ffn_blocks128;
    const int align = layer_eff_align[static_cast<size_t>(l)];
    const uint64_t fbytes_eff = (p.tp_world == 2) ? ((m.layer_ffn_bytes[l] + 1ull) / 2ull) : m.layer_ffn_bytes[l];
    const uint64_t b_per_blk = (tot > 0) ? (fbytes_eff / static_cast<uint64_t>(tot)) : 0;
    const uint64_t gate_b = b_per_blk / 3;
    if (b_per_blk == 0) continue;

    while (lp.cpu_ffn_blocks128 >= align || lp.dma_ffn_blocks128 >= align) {
      const double cur_spill = static_cast<double>(lp.cpu_ffn_blocks128 + lp.dma_ffn_blocks128);
      const bool can_cpu = (lp.cpu_ffn_blocks128 >= align);
      const bool can_dma = (lp.dma_ffn_blocks128 >= align);
      const bool prefer_cpu = (!can_dma) ||
                              (can_cpu &&
                               (static_cast<double>(lp.cpu_ffn_blocks128) / cur_spill) >= (1.0 - dma_share));
      const bool take_cpu = prefer_cpu && can_cpu;
      const uint64_t step_b = static_cast<uint64_t>(align) * b_per_blk;
      const uint64_t step_gb = static_cast<uint64_t>(align) * gate_b;
      const uint64_t net_vram_cost = (take_cpu && lp.cpu_gate_in_vram) ? (step_b - step_gb) : step_b;
      if (stage_rem[st] < net_vram_cost) break;
      stage_rem[st] -= net_vram_cost;
      p.static_ffn_vram_bytes += step_b;
      stage_used_ffn[st] += step_b;
      lp.vram_ffn_blocks128 += align;
      vram_blks_sum += align;
      if (take_cpu) {
        lp.cpu_ffn_blocks128 -= align;
        cpu_blks_sum -= align;
        if (lp.cpu_gate_in_vram) {
          p.vram_cpu_gate_router_bytes -= step_gb;
          stage_used_gate[st] -= step_gb;
          const uint64_t udb = step_b - step_gb;
          p.host_avx2_ram_bytes -= udb;
          p.host_avx2_active_bytes = (p.host_avx2_active_bytes > static_cast<uint64_t>(udb * active_frac))
                                         ? (p.host_avx2_active_bytes - static_cast<uint64_t>(udb * active_frac))
                                         : 0;
          if (lp.cpu_ffn_blocks128 == 0) lp.cpu_gate_in_vram = false;
        } else {
          p.host_avx2_ram_bytes -= step_b;
          p.host_avx2_active_bytes -= step_b;
        }
      } else {
        lp.dma_ffn_blocks128 -= align;
        dma_blks_sum -= align;
        p.host_pinned_dma_bytes -= step_b;
      }
    }
  }

  p.total_vram_used_bytes = p.kv_cache_vram_bytes + p.workspace_vram_bytes + p.drafter_vram_bytes +
                            p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes +
                            p.static_ffn_vram_bytes + p.vram_cpu_gate_router_bytes;

  if (multi_gpu_pp) {
    p.per_gpu_vram_used_bytes.resize(n_stages);
    p.per_gpu_vram_budget_bytes.resize(n_stages);
    p.per_gpu_mandatory_vram_bytes.resize(n_stages);
    for (size_t g = 0; g < n_stages; ++g) {
      p.per_gpu_vram_budget_bytes[g] = stage_budget[g];
      p.per_gpu_mandatory_vram_bytes[g] =
          stage_kv[g] + stage_ws[g] + stage_used_drafter[g] + stage_used_head[g] + stage_used_attn[g];
      p.per_gpu_vram_used_bytes[g] =
          p.per_gpu_mandatory_vram_bytes[g] + stage_used_ffn[g] + stage_used_gate[g];
    }
  } else if (p.tp_world == 2) {
    const uint64_t mand = p.kv_cache_vram_bytes + p.workspace_vram_bytes + p.drafter_vram_bytes +
                          p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes;
    p.per_gpu_vram_used_bytes = {p.total_vram_used_bytes, p.total_vram_used_bytes};
    p.per_gpu_vram_budget_bytes = {dev_avail.size() >= 1 ? dev_avail[0] : p.usable_vram_budget,
                                   dev_avail.size() >= 2 ? dev_avail[1] : p.usable_vram_budget};
    p.per_gpu_mandatory_vram_bytes = {mand, mand};
  } else {
    const uint64_t mand = p.kv_cache_vram_bytes + p.workspace_vram_bytes + p.drafter_vram_bytes +
                          p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes;
    p.per_gpu_vram_used_bytes = {p.total_vram_used_bytes};
    p.per_gpu_vram_budget_bytes = {p.usable_vram_budget};
    p.per_gpu_mandatory_vram_bytes = {mand};
  }

  if (total_blocks_all > 0) {
    p.ffn_vram_ratio = static_cast<double>(vram_blks_sum) / total_blocks_all;
    p.ffn_dma_ratio = static_cast<double>(dma_blks_sum) / total_blocks_all;
    p.ffn_cpu_ratio = static_cast<double>(cpu_blks_sum) / total_blocks_all;
  }

  // 5. Roofline timing with Zero-Copy Spin-Doorbell (2.6 us RTT!) + Dual-NUMA `vpmaddubsw` + PCIe Full-Step Overlap:
  const uint64_t active_kv_bytes = std::min<uint64_t>(p.kv_cache_vram_bytes, 256ull * 1024 * 1024);
  const uint64_t gpu_bytes_read = p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes +
                                  p.static_ffn_vram_bytes + p.vram_cpu_gate_router_bytes +
                                  p.host_pinned_dma_bytes + active_kv_bytes;
  p.est_gpu_compute_ms = (static_cast<double>(gpu_bytes_read) / 1e9) / std::max(10.0, hw.gddr_bw_gbs) * 1000.0;
  p.est_pcie_dma_ms = (p.host_pinned_dma_bytes > 0 && bw_dma > 0.1)
                          ? ((static_cast<double>(p.host_pinned_dma_bytes) / 1e9) / bw_dma * 1000.0)
                          : 0.0;
  const double cpu_phys_bw = hw.cpu_avx2_bw_gbs * m_cpu_eff;
  p.est_cpu_avx2_ms = (p.host_avx2_active_bytes > 0 && cpu_phys_bw > 0.1)
                          ? ((static_cast<double>(p.host_avx2_active_bytes) * unpack_ratio / 1e9) / cpu_phys_bw * 1000.0)
                          : 0.0;

  const double attn_head_ms = (static_cast<double>(p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes + active_kv_bytes) / 1e9) /
                              std::max(10.0, hw.gddr_bw_gbs) * 1000.0;
  const double gpu_ffn_ms = std::max(0.0, p.est_gpu_compute_ms - attn_head_ms);
  // Zero-copy spin-doorbell (`2.6 us` measured on 2970WX + RTX 3060!) * 60 layers = only `0.16 ms` total sync overhead!
  const double tp_ar_comm_ms =
      (p.tp_world == 2)
          ? (p.tp_nvlink ? (m.n_layer * 0.008) : (p.tp_p2p ? (m.n_layer * 0.016) : (m.n_layer * 0.045)))
          : 0.0;
  const double sync_overhead_ms = ((p.host_avx2_active_bytes > 0) ? (m.n_layer * 0.004) : 0.15) + tp_ar_comm_ms;

  p.est_ar_step_ms = std::max(attn_head_ms + std::max(gpu_ffn_ms, p.est_cpu_avx2_ms), p.est_pcie_dma_ms) + sync_overhead_ms;
  p.est_ar_tok_s = 1000.0 / std::max(0.1, p.est_ar_step_ms);

  p.est_draft_ms = (p.drafter_vram_bytes > 0)
                       ? ((static_cast<double>(p.drafter_vram_bytes) / 1e9) / std::max(50.0, hw.gddr_bw_gbs) * 1000.0 * 3.0 + 0.8)
                       : 0.20;
  const double verify_compute_ms = attn_head_ms * 1.05 + std::max(gpu_ffn_ms * 1.04, p.est_cpu_avx2_ms);
  p.est_verify_step_ms = std::max(p.est_draft_ms + verify_compute_ms, p.est_pcie_dma_ms) + sync_overhead_ms;

  p.est_spec_prose_tok_s = 4.5 * 1000.0 / std::max(0.2, p.est_verify_step_ms);
  p.est_spec_code_tok_s = 8.5 * 1000.0 / std::max(0.2, p.est_verify_step_ms);

  const uint64_t prefill_h2d_bytes = p.host_pinned_dma_bytes + p.host_avx2_ram_bytes;
  const double pf_chunks_4k = 4096.0 / 512.0;
  const double prefill_h2d_s = (prefill_h2d_bytes > 0)
                                   ? (pf_chunks_4k * (static_cast<double>(prefill_h2d_bytes) / 1e9) /
                                      std::max(1.0, hw.pcie_h2d_bw_gbs))
                                   : 0.0;
  double eff_tc_tops = std::max(40.0, hw.gddr_bw_gbs * 0.125);
  if (hw.cc_major == 7 && hw.cc_minor == 0) {
    eff_tc_tops = 102.0;  // Volta GV100 (Tesla V100): 125 TFLOPS HMMA.884 FP16->FP32 peak (~102 TFLOPS sustained + strip unpack)
  } else if (hw.cc_major == 7) {
    eff_tc_tops = 52.0;   // Turing TU104 (Tesla T4): 65 TFLOPS FP16 Tensor Core peak
  }
  const double eff_total_tops = eff_tc_tops * ((p.tp_world == 2) ? 1.80 : 1.0);
  const double prefill_4k_ops = 2.0 * static_cast<double>(m.total_params()) * 4096.0;
  const double prefill_compute_s = prefill_4k_ops / (eff_total_tops * 1e12) + 0.12;
  p.est_prefill_tok_s = 4096.0 / (std::max(prefill_compute_s, prefill_h2d_s) + 0.02);

  return p;
}

TopologySelection select_optimal_gpu_topology(const model::DenseModelSpec& model,
                                              const std::vector<GpuCandidate>& gpus,
                                              const std::vector<GpuPairLink>& links,
                                              const PlanOptions& base_opts,
                                              uint64_t drafter_vram_tp1,
                                              uint64_t drafter_vram_tp2,
                                              bool allow_tp2,
                                              DrafterTopologyKind drafter_kind,
                                              bool tp_link_force_p2p) {
  TopologySelection sel;
  if (gpus.empty()) {
    sel.devices = {0};
    sel.reason = "no probed GPUs; defaulting to device 0";
    return sel;
  }

  auto make_hw = [&](const GpuCandidate& g) {
    HardwareEnvelope hw;
    hw.gpu_name = g.name;
    hw.cc_major = g.cc_major;
    hw.cc_minor = g.cc_minor;
    hw.is_wddm = g.is_wddm;
    hw.vram_total_bytes = g.vram_total_bytes;
    hw.vram_free_bytes = g.vram_free_bytes;
    hw.gddr_bw_gbs = (g.hbm_bw_gbs > 10.0) ? g.hbm_bw_gbs : 500.0;
    return hw;
  };

  // Pick strongest single-GPU baseline.
  size_t best_single = 0;
  for (size_t i = 1; i < gpus.size(); ++i) {
    if (gpus[i].vram_free_bytes > gpus[best_single].vram_free_bytes ||
        (gpus[i].vram_free_bytes == gpus[best_single].vram_free_bytes &&
         gpus[i].hbm_bw_gbs > gpus[best_single].hbm_bw_gbs)) {
      best_single = i;
    }
  }
  sel.devices = {gpus[best_single].device_id};
  sel.tp_world = 1;
  sel.link_label = "single-gpu";
  sel.reason = "single GPU selected";

  // P1 #2 + R4 P1-8 + R17 P1-9: Reject explicit `--parallel tp` combined with manual `--tensor-split`
  // before falling back to PP; otherwise manual `--tensor-split` selects PP across `tensor_split.size()` GPUs.
  if (!base_opts.tensor_split.empty()) {
    if (base_opts.tp_world == 2 || base_opts.parallel_pref == ParallelPref::TensorParallel) {
      vx::fail("dense_planner: --tensor-split cannot be combined with explicit --parallel tp "
               "(TP=2 shards weights 50/50 symmetrically; use --parallel pp or --parallel auto for manual GPU ratios)");
    }
    const size_t want_n = base_opts.tensor_split.size();
    if (gpus.size() < want_n) {
      vx::fail("dense_planner: --tensor-split specifies {} GPU ratio(s), but only {} GPU(s) were detected",
               want_n, gpus.size());
    }
    if (want_n >= 2) {
      std::vector<size_t> order(gpus.size());
      for (size_t i = 0; i < gpus.size(); ++i) order[i] = i;
      std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (gpus[a].vram_free_bytes != gpus[b].vram_free_bytes) {
          return gpus[a].vram_free_bytes > gpus[b].vram_free_bytes;
        }
        return gpus[a].hbm_bw_gbs > gpus[b].hbm_bw_gbs;
      });
      sel.devices.clear();
      for (size_t k = 0; k < want_n; ++k) sel.devices.push_back(gpus[order[k]].device_id);
      sel.tp_world = 1;
      sel.tp_p2p = false;
      sel.tp_nvlink = false;
      sel.link_label = "multi-gpu-pp";
      sel.reason = std::format("{}x Pipeline Parallelism (--tensor-split)", want_n);
    }
    return sel;
  }

  if (!allow_tp2 || base_opts.parallel_pref == ParallelPref::Pipeline ||
      gpus.size() < 2 || !model_heads_tp2_compatible(model)) {
    return sel;
  }

  auto find_link = [&](int a, int b) -> const GpuPairLink* {
    for (const auto& lk : links) {
      if ((lk.dev_a == a && lk.dev_b == b) || (lk.dev_a == b && lk.dev_b == a)) return &lk;
    }
    return nullptr;
  };

  double best_pair_score = -1.0;
  TopologySelection best_pair{};
  for (size_t i = 0; i < gpus.size(); ++i) {
    for (size_t j = i + 1; j < gpus.size(); ++j) {
      const auto& ga = gpus[i];
      const auto& gb = gpus[j];
      const uint64_t lo_vram = std::min(ga.vram_free_bytes, gb.vram_free_bytes);
      const uint64_t hi_vram = std::max(ga.vram_free_bytes, gb.vram_free_bytes);
      if (hi_vram == 0 || (static_cast<double>(lo_vram) / static_cast<double>(hi_vram)) < 0.70) continue;

      const GpuPairLink* lk = find_link(ga.device_id, gb.device_id);
      const bool p2p_ok = lk ? lk->p2p_supported : false;
      const bool nv_ok = lk ? (lk->nvlink_active || lk->p2p_bi_gbs >= 50.0) : false;
      if (tp_link_force_p2p && !p2p_ok) continue;

      const bool dflash_shards =
          (drafter_kind == DrafterTopologyKind::DFlashTp2) ||
          (drafter_kind == DrafterTopologyKind::AutoLegacy && drafter_vram_tp2 > 0 && drafter_vram_tp2 < drafter_vram_tp1);
      PlanOptions po = base_opts;
      po.devices = {ga.device_id, gb.device_id};
      po.device_vram_free_bytes = {ga.vram_free_bytes, gb.vram_free_bytes};
      po.tp_world = 2;
      po.tp_p2p = p2p_ok;
      po.tp_nvlink = nv_ok;
      po.tp_keep_full_head_on_rank0 =
          (drafter_kind == DrafterTopologyKind::DFlashTp1) ||
          (drafter_kind == DrafterTopologyKind::DFlashTp2 && !p2p_ok);
      po.drafter_vram_bytes = (dflash_shards && p2p_ok) ? drafter_vram_tp2 : drafter_vram_tp1;

      try {
        const auto sp = build_split_plan(model, make_hw(ga), po);
        if (sp.ffn_vram_ratio < 0.999) continue;
        const double bw_score = std::min(ga.hbm_bw_gbs, gb.hbm_bw_gbs) * (nv_ok ? 2.0 : (p2p_ok ? 1.85 : 1.75));
        if (bw_score > best_pair_score) {
          best_pair_score = bw_score;
          best_pair.devices = {ga.device_id, gb.device_id};
          best_pair.tp_world = 2;
          best_pair.tp_p2p = p2p_ok;
          best_pair.tp_nvlink = nv_ok;
          best_pair.link_label = nv_ok ? "NVLink-LL128" : (p2p_ok ? "PCIe-P2P-LL128" : "PCIe-Host-LL128");
          best_pair.reason = std::format("2x TP=2 Full-VRAM ({}, {:.1f} GiB free/GPU)",
                                         best_pair.link_label, lo_vram / 1073741824.0);
        }
      } catch (...) {
        continue;
      }
    }
  }
  if (best_pair_score > 0.0) return best_pair;
  return sel;
}

int recommend_auto_context_length(const model::DenseModelSpec& m,
                                  const HardwareEnvelope& hw,
                                  const PlanOptions& base_opts,
                                  const std::function<uint64_t(int)>& drafter_vram_for_ctx,
                                  int preferred_cap,
                                  const std::function<bool(int)>& extra_fit_check) {
  // P1 #3: Validate non-VRAM configuration invariants UPFRONT before swallowing VRAM-OOM exceptions so invalid
  // device/parallel/tensor-split combinations surface immediately as configuration errors instead of OOM!
  validate_parallel_devices(base_opts.parallel_pref, base_opts.devices, "dense_planner");
  if (base_opts.tp_world == 2 && !base_opts.devices.empty() &&
      (base_opts.devices.size() != 2 || base_opts.devices[0] == base_opts.devices[1])) {
    vx::fail("dense_planner: TP=2 requires exactly 2 distinct GPUs, got {}", base_opts.devices.size());
  }
  if (!base_opts.tensor_split.empty()) {
    if (base_opts.tp_world == 2 || base_opts.parallel_pref == ParallelPref::TensorParallel) {
      vx::fail("dense_planner: --tensor-split cannot be combined with explicit --parallel tp "
               "(TP=2 shards weights 50/50 symmetrically; use --parallel pp or --parallel auto for manual GPU ratios)");
    }
    const size_t eff_devs = base_opts.devices.empty() ? 1u : base_opts.devices.size();
    if (base_opts.tensor_split.size() != eff_devs) {
      vx::fail("dense_planner: --tensor-split count ({}) must match selected --devices count ({})",
               base_opts.tensor_split.size(), eff_devs);
    }
  }
  if (base_opts.max_slots < 1) {
    vx::fail("dense_planner: --max-slots must be >= 1, got {}", base_opts.max_slots);
  }

  const int model_max = (m.ctx_train > 0) ? m.ctx_train : 131072;
  uint64_t eff_vram_total = hw.vram_total_bytes;
  if (base_opts.devices.size() > 1) {
    if (base_opts.device_vram_free_bytes.size() >= base_opts.devices.size()) {
      uint64_t sum = 0;
      for (size_t i = 0; i < base_opts.devices.size(); ++i) sum += base_opts.device_vram_free_bytes[i];
      if (sum > eff_vram_total) eff_vram_total = sum;
    } else {
      eff_vram_total = hw.vram_total_bytes * static_cast<uint64_t>(base_opts.devices.size());
    }
  }
  const int hw_cap = (eff_vram_total >= (20ull << 30)) ? 65536 : 32768;
  const int upper = std::min({model_max, std::max(4096, preferred_cap), hw_cap});
  const uint64_t safety_headroom = hw.is_wddm ? (512ull << 20) : (384ull << 20);

  enum class FitTierMode {
    FullVramHeadroom,
    HybridClean,
    HybridTight,
  };

  auto fits_ctx = [&](int cand, FitTierMode mode) -> bool {
    PlanOptions po = base_opts;
    po.max_context = cand;
    if (drafter_vram_for_ctx) {
      po.drafter_vram_bytes = drafter_vram_for_ctx(cand);
    }
    try {
      const SplitPlan sp = build_split_plan(m, hw, po);
      if (sp.total_vram_used_bytes > sp.usable_vram_budget) return false;
      for (size_t g = 0; g < sp.per_gpu_vram_used_bytes.size(); ++g) {
        if (sp.per_gpu_vram_used_bytes[g] > sp.per_gpu_vram_budget_bytes[g]) return false;
      }
      // P1 #2: Enforce engine mandatory VRAM residency (full output head + norms + 100% attention layers)
      // in ALL auto-ctx tiers (including HybridTight!), matching `HybridDenseEngine` and `Fitq1EngineBackend`.
      const uint64_t req_head_bytes =
          ((sp.tp_world == 2 && !po.tp_keep_full_head_on_rank0) ? ((m.bytes_head + 1ull) / 2ull) : m.bytes_head) +
          m.bytes_norms;
      if (sp.attn_layers_in_vram < m.n_layer || sp.pinned_head_vram_bytes < req_head_bytes) {
        return false;
      }
      if (mode != FitTierMode::HybridTight &&
          po.spec_window_m > 1 && po.drafter_vram_bytes > 0 && sp.drafter_vram_bytes == 0) {
        return false;
      }
      if (mode == FitTierMode::FullVramHeadroom) {
        if (sp.host_pinned_dma_bytes > 0 || sp.host_avx2_ram_bytes > 0) return false;
        if ((sp.total_vram_used_bytes + safety_headroom) > sp.usable_vram_budget) return false;
        for (size_t g = 0; g < sp.per_gpu_vram_used_bytes.size(); ++g) {
          if ((sp.per_gpu_vram_used_bytes[g] + safety_headroom) > sp.per_gpu_vram_budget_bytes[g]) return false;
        }
      } else if (mode == FitTierMode::HybridClean) {
        for (size_t g = 0; g < sp.per_gpu_mandatory_vram_bytes.size(); ++g) {
          if ((sp.per_gpu_mandatory_vram_bytes[g] + safety_headroom) > sp.per_gpu_vram_budget_bytes[g]) return false;
        }
      }
      if (extra_fit_check && !extra_fit_check(cand)) return false;
      return true;
    } catch (...) {
      return false;
    }
  };

  static constexpr int kAllTiers[] = {262144, 131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024, 512, 256, 128};
  // Pass 1: largest 100% Full-VRAM context tier (including compact tiers 2048..128 for multi-slot/FP16 KV).
  for (int c : kAllTiers) {
    if (c > upper || c > model_max) continue;
    if (fits_ctx(c, FitTierMode::FullVramHeadroom)) return c;
  }
  // Pass 2: clean Hybrid offload (all attention + head in VRAM + per-GPU mandatory headroom, e.g. 30B/70B on 12 GB GPU).
  for (int c : {16384, 8192, 4096, 2048, 1024, 512, 256, 128}) {
    if (c > upper || c > model_max) continue;
    if (fits_ctx(c, FitTierMode::HybridClean)) return c;
  }
  // Pass 3: tight Hybrid fallback (down to ctx=128) unconditionally — STILL enforcing mandatory head+attn residency!
  for (int c : {4096, 2048, 1024, 512, 256, 128}) {
    if (c > model_max) continue;
    if (fits_ctx(c, FitTierMode::HybridTight)) return c;
  }
  vx::fail("dense_planner: --ctx auto could not find any fitting context length (>= 128) for '{}' on '{}' (try --kv-fp4, fewer --max-slots, or --parallel pp)",
           m.name, hw.gpu_name);
}

AutoTopologyContextResult resolve_auto_topology_and_context(
    const model::DenseModelSpec& model,
    const std::vector<GpuCandidate>& gpus,
    const std::vector<GpuPairLink>& links,
    const PlanOptions& base_opts,
    const std::function<uint64_t(int)>& drafter_vram_for_ctx,
    bool allow_tp2,
    DrafterTopologyKind drafter_kind,
    bool tp_link_force_p2p,
    int preferred_cap,
    const std::function<bool(int)>& extra_fit_check) {
  auto make_hw = [](const GpuCandidate& g) {
    HardwareEnvelope hw;
    hw.gpu_name = g.name;
    hw.cc_major = g.cc_major;
    hw.cc_minor = g.cc_minor;
    hw.is_wddm = g.is_wddm;
    hw.vram_total_bytes = g.vram_total_bytes;
    hw.vram_free_bytes = g.vram_free_bytes;
    hw.gddr_bw_gbs = (g.hbm_bw_gbs > 10.0) ? g.hbm_bw_gbs : 500.0;
    return hw;
  };
  auto find_gpu = [&](int dev_id) -> const GpuCandidate* {
    for (const auto& g : gpus) {
      if (g.device_id == dev_id) return &g;
    }
    return gpus.empty() ? nullptr : &gpus[0];
  };
  auto find_link = [&](int a, int b) -> const GpuPairLink* {
    for (const auto& lk : links) {
      if ((lk.dev_a == a && lk.dev_b == b) || (lk.dev_a == b && lk.dev_b == a)) return &lk;
    }
    return nullptr;
  };

  // Explicit `--parallel tp` + `--devices auto`: must reject manual `--tensor-split` and pick a valid 2-GPU pair FIRST!
  if (base_opts.parallel_pref == ParallelPref::TensorParallel) {
    if (!base_opts.tensor_split.empty()) {
      vx::fail("dense_planner: --tensor-split cannot be combined with explicit --parallel tp "
               "(TP=2 shards weights 50/50 symmetrically; use --parallel pp or --parallel auto for manual GPU ratios)");
    }
    if (gpus.size() < 2) {
      vx::fail("dense_planner: --devices auto --parallel tp requires at least 2 distinct GPUs, found {}", gpus.size());
    }
    if (!model_heads_tp2_compatible(model)) {
      vx::fail("dense_planner: model '{}' attention head geometry is not compatible with --parallel tp (TP=2)",
               model.name);
    }

    bool found_any = false;
    double best_score = -1.0;
    int best_ctx = 0;
    TopologySelection best_topo{};
    std::string last_err;

    for (size_t i = 0; i < gpus.size(); ++i) {
      for (size_t j = i + 1; j < gpus.size(); ++j) {
        const auto& ga = gpus[i];
        const auto& gb = gpus[j];
        const GpuPairLink* lk = find_link(ga.device_id, gb.device_id);
        const bool p2p_ok = lk ? lk->p2p_supported : false;
        const bool nv_ok = lk ? (lk->nvlink_active || lk->p2p_bi_gbs >= 50.0) : false;
        if (tp_link_force_p2p && !p2p_ok) continue;

        PlanOptions pair_po = base_opts;
        pair_po.devices = {ga.device_id, gb.device_id};
        pair_po.device_vram_free_bytes = {ga.vram_free_bytes, gb.vram_free_bytes};
        pair_po.tp_world = 2;
        pair_po.tp_p2p = p2p_ok;
        pair_po.tp_nvlink = nv_ok;
        pair_po.tp_keep_full_head_on_rank0 =
            (drafter_kind == DrafterTopologyKind::DFlashTp1) ||
            (drafter_kind == DrafterTopologyKind::DFlashTp2 && !p2p_ok);

        try {
          const int cand_ctx = recommend_auto_context_length(
              model, make_hw(ga), pair_po, drafter_vram_for_ctx, preferred_cap, extra_fit_check);
          const double bw_score = std::min(ga.hbm_bw_gbs, gb.hbm_bw_gbs) * (nv_ok ? 2.0 : (p2p_ok ? 1.85 : 1.75));
          if (!found_any || bw_score > best_score || (bw_score == best_score && cand_ctx > best_ctx)) {
            found_any = true;
            best_score = bw_score;
            best_ctx = cand_ctx;
            const uint64_t lo_vram = std::min(ga.vram_free_bytes, gb.vram_free_bytes);
            best_topo.devices = {ga.device_id, gb.device_id};
            best_topo.tp_world = 2;
            best_topo.tp_p2p = p2p_ok;
            best_topo.tp_nvlink = nv_ok;
            best_topo.link_label = nv_ok ? "NVLink-LL128" : (p2p_ok ? "PCIe-P2P-LL128" : "PCIe-Host-LL128");
            best_topo.reason = std::format("2x TP=2 Full-VRAM ({}, {:.1f} GiB free/GPU, auto-ctx={})",
                                           best_topo.link_label, lo_vram / 1073741824.0, cand_ctx);
          }
        } catch (const std::exception& e) {
          last_err = e.what();
        }
      }
    }
    if (!found_any) {
      vx::fail("dense_planner: --devices auto --parallel tp --ctx auto found no fitting 2-GPU TP=2 pair for '{}'{}{}",
               model.name, last_err.empty() ? "" : ": ", last_err);
    }
    return AutoTopologyContextResult{std::move(best_topo), best_ctx};
  }

  // `ParallelPref::Auto` or `ParallelPref::Pipeline` with `--devices auto`:
  // P1 #2 + R4 P1-8: Enforce `--tensor-split` GPU count upfront before single-GPU fallback!
  if (!base_opts.tensor_split.empty() && gpus.size() < base_opts.tensor_split.size()) {
    vx::fail("dense_planner: --tensor-split specifies {} GPU ratio(s), but only {} GPU(s) were detected",
             base_opts.tensor_split.size(), gpus.size());
  }
  const bool eff_allow_tp2 =
      allow_tp2 && base_opts.tensor_split.empty() && (base_opts.parallel_pref != ParallelPref::Pipeline);
  TopologySelection sel;
  bool got_tp2 = false;
  for (int probe_ctx : {std::min(preferred_cap, 8192), 4096, 1024, 128}) {
    if (probe_ctx <= 0) continue;
    PlanOptions probe_po = base_opts;
    probe_po.max_context = probe_ctx;
    const uint64_t dr_tp1 = drafter_vram_for_ctx ? drafter_vram_for_ctx(probe_ctx) : base_opts.drafter_vram_bytes;
    TopologySelection cand = select_optimal_gpu_topology(
        model, gpus, links, probe_po, dr_tp1, 0, eff_allow_tp2, drafter_kind, tp_link_force_p2p);
    if (cand.tp_world == 2) {
      sel = std::move(cand);
      got_tp2 = true;
      break;
    }
    if (sel.devices.empty()) sel = std::move(cand);
    if (!eff_allow_tp2) break;
  }
  if (sel.devices.empty()) {
    sel.devices = gpus.empty() ? std::vector<int>{0} : std::vector<int>{gpus[0].device_id};
    sel.tp_world = 1;
    sel.link_label = "single-gpu";
    sel.reason = "single GPU selected";
  }

  PlanOptions ctx_po = base_opts;
  ctx_po.devices = sel.devices;
  ctx_po.device_vram_free_bytes.clear();
  for (int d : sel.devices) {
    if (const GpuCandidate* gc = find_gpu(d)) ctx_po.device_vram_free_bytes.push_back(gc->vram_free_bytes);
  }
  ctx_po.tp_world = got_tp2 ? 2 : 1;
  if (!got_tp2 && sel.devices.size() > 1) {
    ctx_po.parallel_pref = ParallelPref::Pipeline;
  }
  ctx_po.tp_p2p = sel.tp_p2p;
  ctx_po.tp_nvlink = sel.tp_nvlink;
  ctx_po.tp_keep_full_head_on_rank0 =
      got_tp2 && ((drafter_kind == DrafterTopologyKind::DFlashTp1) ||
                  (drafter_kind == DrafterTopologyKind::DFlashTp2 && !sel.tp_p2p));
  const GpuCandidate* primary_gc = find_gpu(sel.devices[0]);
  const HardwareEnvelope primary_hw = primary_gc ? make_hw(*primary_gc) : HardwareEnvelope{};
  const int chosen_ctx = recommend_auto_context_length(
      model, primary_hw, ctx_po, drafter_vram_for_ctx, preferred_cap, extra_fit_check);
  return AutoTopologyContextResult{std::move(sel), chosen_ctx};
}

std::string format_split_plan(const model::DenseModelSpec& m, const SplitPlan& p) {
  auto gib = [](uint64_t b) { return static_cast<double>(b) / 1073741824.0; };
  auto mib = [](uint64_t b) { return static_cast<double>(b) / 1048576.0; };

  std::string numa_str = "all";
  if (!p.hw.active_numa_nodes.empty()) {
    numa_str = "";
    for (size_t i = 0; i < p.hw.active_numa_nodes.size(); ++i) {
      if (i > 0) numa_str += ",";
      numa_str += std::to_string(p.hw.active_numa_nodes[i]);
    }
  }

  std::string out;
  out += std::format("================================================================================\n");
  out += std::format(" AmpereXceed-Dense v0.8.1 (`axd`) sm_86 / sm_80 Full-VRAM & 3-Way Offload Plan\n");
  out += std::format("================================================================================\n");
  out += std::format(" Model          : {} ({}, {}, {:.2f}B params, {} layers)\n",
                     m.name, model::family_name(m.family), model::act_name(m.act),
                     m.total_params() / 1e9, m.n_layer);
  out += std::format(" Attention Topo : {} Local SWA + {} Global ({} K==V unified) | Tied Head: {}\n",
                     m.count_sliding_layers(), m.count_global_layers(), m.count_k_eq_v_layers(),
                     m.tied_lm_head ? "yes" : "no");
  if (m.is_fitq1_container && !m.fitq1_recipe_summary.empty()) {
    out += std::format(" Weight Recipe  : FITQ 1.0 ({}) | Eff={:.2f} bpw ({:.2f} GiB)\n",
                       m.fitq1_recipe_summary, m.effective_bpw(), gib(m.total_model_bytes()));
  } else {
    out += std::format(" Weight Recipe  : Attn={} | LocalFFN={} | GlobalFFN={} | Eff={:.2f} bpw ({:.2f} GiB)\n",
                       vx::ggml_type_name(m.attn_type), vx::ggml_type_name(m.ffn_type),
                       vx::ggml_type_name(m.global_ffn_type), m.effective_bpw(), gib(m.total_model_bytes()));
  }
  const int n_dev = std::max(1, static_cast<int>(p.opts.devices.size()));
  if (p.tp_world == 2) {
    out += std::format(" Target GPU     : 2x {} [TP=2 {}] | Usable {:.2f} GiB/GPU ({:.2f} GiB total, {})\n",
                       p.hw.gpu_name, p.tp_link_label, gib(p.usable_vram_budget),
                       gib(p.usable_vram_budget * 2ull),
                       p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
  } else if (n_dev > 1) {
    out += std::format(" Target GPU     : {}x {} [PP] | Usable {:.2f} / {:.2f} GiB ({})\n",
                       n_dev, p.hw.gpu_name, gib(p.usable_vram_budget),
                       gib(p.hw.vram_total_bytes * static_cast<uint64_t>(n_dev)),
                       p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
  } else {
    out += std::format(" Target GPU     : {} | Usable {:.2f} / {:.2f} GiB ({})\n",
                       p.hw.gpu_name, gib(p.usable_vram_budget), gib(p.hw.vram_total_bytes),
                       p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
  }
  out += std::format(" Bandwidths     : HBM/GDDR {:.1f} GB/s | PCIe H2D {:.2f} GB/s | NUMA[{}] INT8-AVX2 {:.1f} GB/s ({} cores)\n",
                     p.hw.gddr_bw_gbs, p.hw.pcie_h2d_bw_gbs, numa_str, p.hw.cpu_avx2_bw_gbs, p.hw.cpu_workers);
  out += std::format("--------------------------------------------------------------------------------\n");
  out += std::format(" VRAM Allocation Ledger{} ({:.2f} / {:.2f} GiB used):\n",
                     (p.tp_world == 2) ? " [per GPU]" : "",
                     gib(p.total_vram_used_bytes), gib(p.usable_vram_budget));
  if (p.tp_world == 1 && p.per_gpu_vram_used_bytes.size() > 1) {
    for (size_t g = 0; g < p.per_gpu_vram_used_bytes.size(); ++g) {
      const int dev_ord = (g < p.opts.devices.size()) ? p.opts.devices[g] : static_cast<int>(g);
      int glayers = 0;
      for (int ld : p.layer_device) {
        if (ld == dev_ord) ++glayers;
      }
      out += std::format("   - GPU {} (dev {}, {:2d} layers) : {:.2f} / {:.2f} GiB used\n",
                         g, dev_ord, glayers,
                         gib(p.per_gpu_vram_used_bytes[g]),
                         gib(p.per_gpu_vram_budget_bytes[g]));
    }
  }
  const char* kv_lbl = p.opts.kv_fp4 ? "FP4" : (p.opts.kv_fp8_or_q8 ? "INT8" : "FP16");
  const int disp_slots = std::clamp(p.opts.max_slots, 1, 32);
  if (p.paged_kv_global_blocks > 0) {
    out += std::format("   - {} Paged KV ({}x, pool={} tok) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, disp_slots, p.paged_kv_global_blocks * 16, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  } else if (disp_slots > 1) {
    out += std::format("   - {} KV Cache ({}x ctx={}) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, disp_slots, p.opts.max_context, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  } else {
    out += std::format("   - {} KV Cache (ctx={}) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, p.opts.max_context, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  }
  out += std::format("   - Workspace + PingPong   : {:6.1f} MiB  (Exact 2-layer DMA ring: {:.1f} MiB)\n",
                     mib(p.workspace_vram_bytes), mib(p.dma_pingpong_vram_bytes));
  out += std::format("   - VRAM Drafter (M={:2d})    : {:6.1f} MiB\n",
                     p.opts.spec_window_m, mib(p.drafter_vram_bytes));
  out += std::format("   - Pinned Head + Norms    : {:6.2f} GiB\n", gib(p.pinned_head_vram_bytes));
  out += std::format("   - Pinned Attention       : {:6.2f} GiB  ({}/{} layers 100% in VRAM)\n",
                     gib(p.pinned_attn_vram_bytes), p.attn_layers_in_vram, m.n_layer);
  out += std::format("   - Static VRAM FFN        : {:6.2f} GiB  ({:5.1f}% of FFN 128-blocks)\n",
                     gib(p.static_ffn_vram_bytes), p.ffn_vram_ratio * 100.0);
  if (p.vram_cpu_gate_router_bytes > 0) {
    out += std::format("   - VRAM GeGLU Gate Router : {:6.2f} GiB  (Routes CPU FFN -> skips {:.0f}% cold channels!)\n",
                       gib(p.vram_cpu_gate_router_bytes), p.opts.cpu_geglu_skip_ratio * 100.0);
  }
  out += std::format(" Host Memory-Controller NUMA RAM Ledger:\n");
  out += std::format("   - Async PCIe DMA FFN     : {:6.2f} GiB  ({:5.1f}% of FFN 128-blocks -> Stream 1 H2D)\n",
                     gib(p.host_pinned_dma_bytes), p.ffn_dma_ratio * 100.0);
  out += std::format("   - Dual-NUMA INT8-AVX2    : {:6.2f} GiB  ({:5.1f}% of FFN -> Active read {:.2f} GiB/step!)\n",
                     gib(p.host_avx2_ram_bytes), p.ffn_cpu_ratio * 100.0, gib(p.host_avx2_active_bytes));
  if (p.host_embd_ple_bytes > 0) {
    out += std::format("   - Host TokenEmbd / PLE   : {:6.2f} GiB  (O(1) row gather)\n", gib(p.host_embd_ple_bytes));
  }
  out += std::format("--------------------------------------------------------------------------------\n");
  out += std::format(" Roofline Timing & Throughput Projection:\n");
  out += std::format("   - Step Overlap           : GPU {:.1f} ms || PCIe DMA {:.1f} ms || CPU AVX2 {:.1f} ms (+Draft {:.1f} ms)\n",
                     p.est_gpu_compute_ms, p.est_pcie_dma_ms, p.est_cpu_avx2_ms, p.est_draft_ms);
  out += std::format("   - Pure AR Decode (M=1)   : {:6.1f} tok/s  ({:.1f} ms/tok)\n",
                     p.est_ar_tok_s, p.est_ar_step_ms);
  out += std::format("   - SpecDecode Prose       : {:6.1f} tok/s  (E[tau] = 4.5, M = {})\n",
                     p.est_spec_prose_tok_s, p.opts.spec_window_m);
  out += std::format("   - SpecDecode Code/JSON   : {:6.1f} tok/s  (E[tau] = 8.5, M = {})\n",
                     p.est_spec_code_tok_s, p.opts.spec_window_m);
  out += std::format("   - Pure Prefill (4K)      : {:6.0f} tok/s  ({})\n",
                     p.est_prefill_tok_s,
                     (p.hw.cc_major == 7) ? "Volta sm_70 FP16 WMMA Tensor Core" : "Double-Buffered H2D + Tensor Core");
  out += std::format("================================================================================\n");
  return out;
}

}  // namespace axd::plan
