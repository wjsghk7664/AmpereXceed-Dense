#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cli/bundle_hub.h"
#include "core/error.h"
#include "core/ggml_types.h"
#include "core/json.h"
#include "core/kv_mode.h"
#include "fitq/fitq_dense_model.h"
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "model/dense_model.h"
#include "model/lora.h"
#include "plan/dense_planner.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/vtq.h"
#include "ref/dense_ref.h"
#include "server/openai_server.h"
#include "tokenizer/tokenizer.h"

#if defined(_WIN32)
#include <io.h>
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

#if defined(AXD_HAVE_CUDA)
#include "cli/axd_kcheck.h"
#include "engine/hybrid_engine.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq_encoder_sm70.h"
#include "spec/batch_scheduler.h"
#include "spec/json_grammar.h"
#include "spec/speculative.h"
#include "vision/vision_encoder.h"
#endif

namespace {

uint32_t parse_type_name(std::string_view s) {
  if (s == "FITQ_T2" || s == "T2" || s == "2.2") return static_cast<uint32_t>(vx::GgmlType::FITQ_T2);
  if (s == "FITQ_T2P5" || s == "T2P5" || s == "2.6") return static_cast<uint32_t>(vx::GgmlType::FITQ_T2P5);
  if (s == "FITQ_T3" || s == "T3" || s == "3.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  if (s == "FITQ_T3P5" || s == "T3P5" || s == "3.6") return static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  if (s == "FITQ_T4" || s == "T4" || s == "4.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  if (s == "FITQ_T5" || s == "T5" || s == "5.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
  if (s == "VTQ_T2") return static_cast<uint32_t>(vx::GgmlType::VTQ_T2);
  if (s == "VTQ_T2P5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T2P5);
  if (s == "VTQ_T3") return static_cast<uint32_t>(vx::GgmlType::VTQ_T3);
  if (s == "VTQ_T3P5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5);
  if (s == "VTQ_T4") return static_cast<uint32_t>(vx::GgmlType::VTQ_T4);
  if (s == "VTQ_T5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T5);
  if (s == "Q8_0") return static_cast<uint32_t>(vx::GgmlType::Q8_0);
  if (s == "F16") return static_cast<uint32_t>(vx::GgmlType::F16);
  if (s == "BF16") return static_cast<uint32_t>(vx::GgmlType::BF16);
  vx::fail("Unknown quantization type '{}' (expected FITQ_T2..T5, VTQ_T2..T5, Q8_0, F16, BF16)", s);
}

std::vector<int> parse_int_csv(std::string_view csv, std::string_view flag_name = "--devices", int min_v = 0, int max_v = 1024) {
  return axd::cli::parse_int_csv_flag(csv, flag_name, min_v, max_v);
}

void parse_devices_arg(std::string_view arg, std::vector<int>& out_devs, bool& out_auto) {
  if (arg == "auto") {
    out_devs.clear();
    out_auto = true;
    return;
  }
  out_auto = false;
  out_devs = parse_int_csv(arg, "--devices", 0, 64);
}

void validate_tensor_split_for_devices(const std::vector<int>& devices,
                                       const std::vector<float>& tensor_split,
                                       bool devices_auto = false) {
  if (tensor_split.empty() || devices_auto) return;
  const size_t eff_devs = devices.empty() ? 1u : devices.size();
  if (tensor_split.size() != eff_devs) {
    vx::fail("--tensor-split count ({}) must match selected --devices count ({})",
             tensor_split.size(), eff_devs);
  }
}

void fail_unknown_flag(const char* cmd, std::string_view flag, const std::vector<std::string_view>& known) {
  const std::string sug = axd::cli::suggest_closest_flag(flag, known);
  if (!sug.empty()) {
    vx::fail("{}: unknown argument '{}' (did you mean '{}'?)", cmd, flag, sug);
  }
  vx::fail("{}: unknown argument '{}' (run `{} --help`)", cmd, flag, cmd);
}

void apply_kv_mode_str(std::string_view mode_str, bool& kv_q8, bool& kv_fp4) {
  const auto m = vx::parse_kv_mode(mode_str);
  if (!m.has_value() && !mode_str.empty() && mode_str != "auto") {
    vx::fail("Unknown --kv-mode '{}' (expected auto|fp16|int8|fp4)", mode_str);
  }
  if (m == vx::KvMode::Fp4) {
    kv_fp4 = true;
    kv_q8 = true;
  } else if (m == vx::KvMode::F16) {
    kv_fp4 = false;
    kv_q8 = false;
  } else {
    kv_fp4 = false;
    kv_q8 = true;
  }
}

void collect_probe_gpu_topology(const vx::probe::Result& pr,
                                std::vector<axd::plan::GpuCandidate>& cands,
                                std::vector<axd::plan::GpuPairLink>& links) {
  cands.clear();
  links.clear();
  std::vector<int> all_ids;
  std::vector<double> solo_h2d;
  for (const auto& g : pr.gpus) {
    if (!g.error.empty()) continue;
    all_ids.push_back(g.index);
    const auto env = axd::plan::envelope_from_probe(pr, g.index);
    solo_h2d.push_back(env.pcie_h2d_bw_gbs);
    axd::plan::GpuCandidate c;
    c.device_id = g.index;
    c.name = g.name;
    c.cc_major = g.cc_major;
    c.cc_minor = g.cc_minor;
    c.sm_count = g.sm_count;
    c.vram_total_bytes = g.vram_total;
    c.vram_free_bytes = env.vram_free_bytes;
    c.hbm_bw_gbs = env.gddr_bw_gbs;
    c.is_wddm = env.is_wddm;
    cands.push_back(std::move(c));
  }
#if defined(AXD_HAVE_CUDA)
  if (all_ids.size() >= 2) {
    const auto mp = vx::probe::probe_multi_topology(all_ids, pr.gpus, solo_h2d);
    for (const auto& pi : mp.pairs) {
      axd::plan::GpuPairLink lk;
      lk.dev_a = pi.dev_a;
      lk.dev_b = pi.dev_b;
      lk.p2p_supported = pi.p2p_supported;
      lk.p2p_atomic = pi.p2p_atomic_supported;
      lk.nvlink_active = pi.nvlink_active;
      lk.nvlink_lanes = pi.nvlink_lanes;
      lk.p2p_bi_gbs = pi.p2p_bi_gbs;
      lk.topo = pi.topo;
      links.push_back(lk);
    }
  }
#else
  (void)all_ids;
  (void)solo_h2d;
#endif
}

// Host+CUDA shared auto-topology selection (P1 #1 & P1 #2): works on both Host-probed driver GPUs and CUDA builds,
// excluding automatic TP=2 when manual `--tensor-split` is specified and returning exact resolved `tp_world`!
void resolve_auto_devices(const axd::model::DenseModelSpec& model_spec,
                          const vx::probe::Result& pr,
                          const axd::plan::PlanOptions& base_opts,
                          axd::plan::ParallelPref parallel_pref,
                          axd::plan::TpLinkMode tp_link_mode,
                          uint64_t drafter_vram_tp1,
                          bool use_dflash,
                          std::vector<int>& devices_list,
                          int& primary_device,
                          bool& out_tp_nvlink,
                          int* out_tp_world = nullptr,
                          bool* out_tp_p2p = nullptr) {
  out_tp_nvlink = false;
  if (out_tp_world) *out_tp_world = 1;
  if (out_tp_p2p) *out_tp_p2p = false;
  if (parallel_pref == axd::plan::ParallelPref::TensorParallel && !base_opts.tensor_split.empty()) {
    vx::fail("--tensor-split cannot be combined with explicit --parallel tp "
             "(TP=2 shards weights 50/50 symmetrically; use --parallel pp or --parallel auto for manual GPU ratios)");
  }
  std::vector<axd::plan::GpuCandidate> cands;
  std::vector<axd::plan::GpuPairLink> links;
  collect_probe_gpu_topology(pr, cands, links);
  // R4 P1-8: Fail loudly if manual `--tensor-split` requests more GPUs than auto-detected!
  if (!base_opts.tensor_split.empty() && cands.size() < base_opts.tensor_split.size()) {
    vx::fail("--tensor-split specifies {} GPU ratio(s), but only {} GPU(s) were detected",
             base_opts.tensor_split.size(), cands.size());
  }
  if (cands.size() >= 2) {
    axd::plan::PlanOptions opts = base_opts;
    opts.parallel_pref = parallel_pref;
    opts.tp_link_mode = tp_link_mode;
    const bool allow_tp2 =
        model_spec.is_fitq1_container &&
        (parallel_pref != axd::plan::ParallelPref::Pipeline) &&
        base_opts.tensor_split.empty();
    const auto sel = axd::plan::select_optimal_gpu_topology(
        model_spec, cands, links, opts,
        drafter_vram_tp1, 0, allow_tp2,
        use_dflash ? axd::plan::DrafterTopologyKind::DFlashTp1 : axd::plan::DrafterTopologyKind::None,
        tp_link_mode == axd::plan::TpLinkMode::P2P);
    if (!sel.devices.empty()) {
      devices_list = sel.devices;
      primary_device = devices_list[0];
      out_tp_nvlink = sel.tp_nvlink;
      if (out_tp_p2p) *out_tp_p2p = sel.tp_p2p;
      if (out_tp_world) *out_tp_world = sel.tp_world;
      validate_tensor_split_for_devices(devices_list, base_opts.tensor_split, /*devices_auto=*/false);
      std::printf("[TOPO] --devices auto -> GPUs [");
      for (size_t i = 0; i < devices_list.size(); ++i) std::printf("%s%d", i ? "," : "", devices_list[i]);
      std::printf("] (%s)\n", sel.reason.c_str());
      return;
    }
  }
  if (!cands.empty()) {
    primary_device = cands[0].device_id;
    devices_list = {primary_device};
  }
  validate_tensor_split_for_devices(devices_list, base_opts.tensor_split, /*devices_auto=*/false);
}

void resolve_auto_devices_and_context(const axd::model::DenseModelSpec& model_spec,
                                      const vx::probe::Result& pr,
                                      const axd::plan::PlanOptions& base_opts,
                                      axd::plan::ParallelPref parallel_pref,
                                      axd::plan::TpLinkMode tp_link_mode,
                                      const std::function<uint64_t(int)>& drafter_vram_for_ctx,
                                      bool use_dflash,
                                      int preferred_cap,
                                      std::vector<int>& devices_list,
                                      int& primary_device,
                                      bool& out_tp_nvlink,
                                      int& out_max_ctx,
                                      int* out_tp_world = nullptr,
                                      bool* out_tp_p2p = nullptr) {
  out_tp_nvlink = false;
  if (out_tp_world) *out_tp_world = 1;
  if (out_tp_p2p) *out_tp_p2p = false;
  if (parallel_pref == axd::plan::ParallelPref::TensorParallel && !base_opts.tensor_split.empty()) {
    vx::fail("--tensor-split cannot be combined with explicit --parallel tp "
             "(TP=2 shards weights 50/50 symmetrically; use --parallel pp or --parallel auto for manual GPU ratios)");
  }
  std::vector<axd::plan::GpuCandidate> cands;
  std::vector<axd::plan::GpuPairLink> links;
  collect_probe_gpu_topology(pr, cands, links);
  axd::plan::PlanOptions opts = base_opts;
  opts.parallel_pref = parallel_pref;
  opts.tp_link_mode = tp_link_mode;
  const bool allow_tp2 =
      model_spec.is_fitq1_container &&
      (parallel_pref != axd::plan::ParallelPref::Pipeline) &&
      base_opts.tensor_split.empty();
  const auto res = axd::plan::resolve_auto_topology_and_context(
      model_spec, cands, links, opts, drafter_vram_for_ctx, allow_tp2,
      use_dflash ? axd::plan::DrafterTopologyKind::DFlashTp1 : axd::plan::DrafterTopologyKind::None,
      tp_link_mode == axd::plan::TpLinkMode::P2P, preferred_cap);
  devices_list = res.topology.devices;
  primary_device = devices_list.empty() ? 0 : devices_list[0];
  out_tp_nvlink = res.topology.tp_nvlink;
  if (out_tp_p2p) *out_tp_p2p = res.topology.tp_p2p;
  out_max_ctx = res.max_context;
  if (out_tp_world) *out_tp_world = res.topology.tp_world;
  validate_tensor_split_for_devices(devices_list, base_opts.tensor_split, /*devices_auto=*/false);
  std::printf("[TOPO] --devices auto -> GPUs [");
  for (size_t i = 0; i < devices_list.size(); ++i) std::printf("%s%d", i ? "," : "", devices_list[i]);
  std::printf("] (%s)\n", res.topology.reason.c_str());
}

#if defined(AXD_HAVE_CUDA)
struct LoadedPrompt {
  std::string label;
  std::string text;
  std::string json_schema;
};

// Reads a prompt (and optional `"json_schema"`) from a sparkDash JSON file or plain UTF-8 text file.
LoadedPrompt load_prompt_case(const std::string& path) {
  std::ifstream in(vx::platform::utf8_path(path), std::ios::binary);
  if (!in) vx::fail("Cannot open prompt file '{}'", path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  LoadedPrompt lp;
  const std::filesystem::path fsp = vx::platform::utf8_path(path);
  const std::string parent = fsp.has_parent_path() ? vx::platform::path_to_utf8(fsp.parent_path().filename()) : "";
  const std::string fname = vx::platform::path_to_utf8(fsp.filename());
  lp.label = parent.empty() ? fname : (parent + "/" + fname);

  if (!path.ends_with(".json")) {
    lp.text = raw;
    return lp;
  }

  const auto root = axd::server::JsonValue::parse(raw);
  if (!root.is_object()) vx::fail("Prompt JSON '{}' root must be an object", path);
  const axd::server::JsonValue* item = &root;
  if (const auto* items = root.find("items"); items && items->is_array() && !items->arr.empty() && items->arr[0].is_object()) {
    item = &items->arr[0];
  }
  const auto* pval = item->find("p");
  if (!pval || !pval->is_string()) pval = item->find("prompt");
  if (!pval || !pval->is_string()) pval = root.find("p");
  if (!pval || !pval->is_string()) pval = root.find("prompt");
  if (!pval || !pval->is_string()) vx::fail("Prompt JSON '{}' has no string \"p\" field", path);
  lp.text = pval->str;

  const auto* js = item->find("json_schema");
  if (!js || !js->is_object()) js = root.find("json_schema");
  if (js && js->is_object()) {
    lp.json_schema = js->dump();
  }
  return lp;
}

std::vector<LoadedPrompt> load_prompt_items(const std::string& path) {
  std::ifstream in(vx::platform::utf8_path(path), std::ios::binary);
  if (!in) vx::fail("Cannot open prompt file '{}'", path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  const std::filesystem::path fsp = vx::platform::utf8_path(path);
  const std::string parent = fsp.has_parent_path() ? vx::platform::path_to_utf8(fsp.parent_path().filename()) : "";
  const std::string fname = vx::platform::path_to_utf8(fsp.filename());
  const std::string base_label = parent.empty() ? fname : (parent + "/" + fname);

  if (!path.ends_with(".json")) {
    return {LoadedPrompt{base_label, raw, ""}};
  }
  const auto root = axd::server::JsonValue::parse(raw);
  if (!root.is_object()) vx::fail("Prompt JSON '{}' root must be an object", path);
  std::string root_schema;
  if (const auto* rjs = root.find("json_schema"); rjs && rjs->is_object()) root_schema = rjs->dump();

  std::vector<LoadedPrompt> out;
  if (const auto* items = root.find("items"); items && items->is_array() && !items->arr.empty()) {
    for (size_t i = 0; i < items->arr.size(); ++i) {
      const auto& it = items->arr[i];
      if (!it.is_object()) continue;
      const auto* pval = it.find("p");
      if (!pval || !pval->is_string()) pval = it.find("prompt");
      if (!pval || !pval->is_string()) continue;
      LoadedPrompt lp;
      lp.label = base_label + "#" + std::to_string(i);
      lp.text = pval->str;
      if (const auto* js = it.find("json_schema"); js && js->is_object()) lp.json_schema = js->dump();
      else lp.json_schema = root_schema;
      out.push_back(std::move(lp));
    }
  }
  if (out.empty()) {
    out.push_back(load_prompt_case(path));
  }
  return out;
}

std::vector<axd::model::LoraAdapter> load_lora_specs(const std::vector<std::string>& specs,
                                                     const axd::model::DenseModelSpec& model_spec) {
  std::vector<axd::model::LoraAdapter> out;
  out.reserve(specs.size());
  for (const auto& s : specs) {
    const auto parsed = axd::model::parse_lora_cli_arg(s);
    auto ad = axd::model::load_lora_gguf(vx::platform::utf8_path(parsed.path), model_spec, parsed.scale);
    std::printf("[LORA] Loaded '%s' (%zu layer-target pairs, alpha=%.2f, scale=%.3f)\n",
                parsed.path.c_str(), ad.pairs.size(), ad.alpha, ad.user_scale);
    out.push_back(std::move(ad));
  }
  return out;
}

const char* getenv_axd_vxd(const char* axd_name, const char* vxd_name) {
  if (const char* v = std::getenv(axd_name); v && *v) return v;
  if (const char* v = std::getenv(vxd_name); v && *v) return v;
  return nullptr;
}

// Single source of truth for Vision encoder VRAM reservation used identically by `run`, `chat`, and `serve`
// BEFORE auto-ctx planning AND passed directly to `EngineConfig::reserved_vram_after_engine`.
uint64_t compute_vision_vram_reserve(const std::string& mmproj_path,
                                     axd::vision::VisionOffloadMode vision_mode,
                                     axd::model::Family family) {
  if (mmproj_path.empty()) return 0;
  std::error_code ec;
  const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
  const uint64_t base_stream = (family == axd::model::Family::MuseGlimmer)
                                   ? (384ull * 1024 * 1024)
                                   : (320ull * 1024 * 1024);
  if (vision_mode == axd::vision::VisionOffloadMode::Vram) {
    return (!ec && mm_sz > 0) ? (mm_sz + (256ull * 1024 * 1024)) : base_stream;
  }
  if (vision_mode == axd::vision::VisionOffloadMode::Stream) {
    return base_stream;
  }
  // Auto mode: reserve up to `min(mm_sz + 128 MiB, 512 MiB)` (at least `base_stream`) upfront so
  // auto-ctx, split planning, and `HybridDenseEngine` always see the exact same reserve.
  if (!ec && mm_sz > 0) {
    const uint64_t desired_vis = std::min<uint64_t>(mm_sz + (128ull << 20), 512ull << 20);
    return std::max(base_stream, desired_vis);
  }
  return base_stream;
}

axd::cli::DiscoveredBundle resolve_cli_model_input(std::string& model_arg,
                                                   std::string& drafter_arg,
                                                   bool explicit_drafter,
                                                   bool no_drafter,
                                                   std::string& mmproj_path,
                                                   bool explicit_mmproj,
                                                   bool no_vision,
                                                   uint64_t avail_vram_bytes) {
  axd::cli::DiscoveredBundle b;
  if (model_arg.empty()) return b;
  const std::filesystem::path lp = vx::platform::utf8_path(model_arg);
  std::error_code ec;
  const bool eff_auto_drafter = (!no_drafter && !explicit_drafter);
  const bool eff_auto_vision = (!no_vision && !explicit_mmproj);
  if (std::filesystem::exists(lp, ec)) {
    b = axd::cli::discover_model_bundle(lp, avail_vram_bytes, "", eff_auto_drafter, eff_auto_vision);
  } else {
    const auto spec = axd::cli::parse_hf_spec(model_arg, /*allow_bare=*/true);
    if (spec.valid) {
      axd::cli::PullOptions popts;
      popts.auto_drafter = eff_auto_drafter;
      popts.auto_vision = eff_auto_vision;
      b = axd::cli::pull_hf_model(spec, popts);
      if (no_drafter) {
        b.drafter_path.clear();
        b.drafter_shard_paths.clear();
      }
      if (no_vision) {
        b.mmproj_path.clear();
        b.mmproj_shard_paths.clear();
      }
    } else {
      vx::fail("Model path '{}' does not exist and is not a valid HuggingFace repo spec (use local path, directory, or hf:org/repo)",
               model_arg);
    }
  }

  model_arg = vx::platform::path_to_utf8(b.main_path);
  if (no_drafter) {
    drafter_arg = "none";
  } else if (!explicit_drafter && !b.drafter_path.empty()) {
    drafter_arg = vx::platform::path_to_utf8(b.drafter_path);
  }
  if (no_vision) {
    mmproj_path.clear();
  } else if (!explicit_mmproj && !b.mmproj_path.empty()) {
    mmproj_path = vx::platform::path_to_utf8(b.mmproj_path);
  }

  // R18 P1-1: Enforce unified managed-cache commit consistency on the EXACT active files being loaded
  // (covering local managed-cache paths, FITQ auxiliary configs, and same-dir explicit/auto companions;
  // plain unmanaged local directories with no `.axd_rev`/`.vx_rev` provenance pass untouched!).
  {
    axd::cli::DiscoveredBundle eff_b = b;
    const bool has_drafter_file =
        (!no_drafter && !drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none");
    if (!has_drafter_file) {
      eff_b.drafter_path.clear();
      eff_b.drafter_shard_paths.clear();
    } else if (explicit_drafter) {
      eff_b.drafter_path = vx::platform::utf8_path(drafter_arg);
      eff_b.drafter_shard_paths.clear();
    }
    if (no_vision || mmproj_path.empty()) {
      eff_b.mmproj_path.clear();
      eff_b.mmproj_shard_paths.clear();
    } else if (explicit_mmproj) {
      eff_b.mmproj_path = vx::platform::utf8_path(mmproj_path);
      eff_b.mmproj_shard_paths.clear();
    }
    axd::cli::validate_managed_cache_bundle_consistency(eff_b, /*require_fitq_tokenizer=*/true);
  }
  const std::string draft_label =
      (!no_drafter && !drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none")
          ? (" | drafter=" + vx::platform::path_to_utf8(vx::platform::utf8_path(drafter_arg).filename()))
          : std::string();
  const std::string vis_label =
      (!no_vision && !mmproj_path.empty())
          ? (" | vision=" + vx::platform::path_to_utf8(vx::platform::utf8_path(mmproj_path).filename()))
          : std::string();
  std::printf("[BUNDLE] id='%s' | main=%s (%.2f GiB)%s%s\n",
              b.id.c_str(),
              vx::platform::path_to_utf8(b.main_path.filename()).c_str(),
              static_cast<double>(b.main_bytes) / (1024.0 * 1024.0 * 1024.0),
              draft_label.c_str(),
              vis_label.c_str());
  return b;
}

axd::plan::SplitPlan build_companion_drafter_plan(const axd::model::DenseModelSpec& draft_spec,
                                                  const axd::plan::HardwareEnvelope& hw,
                                                  const axd::plan::SplitPlan& target_plan,
                                                  int max_ctx,
                                                  bool kv_q8,
                                                  uint64_t vram_margin_bytes) {
  // Target's `total_vram_used_bytes` already includes `drafter_vram_bytes` (reserved for the companion!)
  // and `vision_vram_bytes` (inside `workspace_vram_bytes`). Subtract ONLY target's own allocation so we
  // never double-deduct the companion's reserved VRAM!
  const uint64_t target_only_used =
      (target_plan.total_vram_used_bytes > target_plan.drafter_vram_bytes)
          ? (target_plan.total_vram_used_bytes - target_plan.drafter_vram_bytes)
          : 0ull;
  axd::plan::HardwareEnvelope dhw = hw;
  dhw.vram_free_bytes = (hw.vram_free_bytes > target_only_used)
                            ? (hw.vram_free_bytes - target_only_used)
                            : (512ull << 20);
  axd::plan::PlanOptions dpopts;
  dpopts.max_context = max_ctx;
  dpopts.spec_window_m = 1;
  dpopts.kv_fp8_or_q8 = kv_q8;
  dpopts.drafter_vram_bytes = 0;
  dpopts.wddm_margin_bytes = vram_margin_bytes;
  return axd::plan::build_split_plan(draft_spec, dhw, dpopts);
}

axd::engine::EngineConfig make_companion_drafter_config(const axd::engine::EngineConfig& target_cfg,
                                                        int device,
                                                        uint64_t reserved_vram_after_engine) {
  axd::engine::EngineConfig decfg = target_cfg;
  decfg.device = device;
  decfg.devices.clear();
  decfg.parallel_pref = axd::plan::ParallelPref::Auto;
  decfg.tp_link_mode = axd::plan::TpLinkMode::Auto;
  decfg.tp_keep_full_head_on_rank0 = false;
  decfg.lora_adapters.clear();
  decfg.reserved_vram_after_engine = reserved_vram_after_engine;
  return decfg;
}

std::unique_ptr<axd::spec::DFlashDrafter> maybe_create_dflash_drafter(
    const char* cmd_name,
    axd::plan::ParallelPref parallel_pref,
    std::unique_ptr<vx::gguf::ModelFiles>& draft_mf,
    axd::engine::HybridDenseEngine& target_eng,
    int device,
    int max_ctx,
    int max_slots,
    uint64_t drafter_vram_reserve,
    bool& use_dflash,
    int* spec_window_to_reset_ar = nullptr) {
  if (!use_dflash || !draft_mf) return nullptr;
  if (!target_eng.supports_dflash()) {
    if (parallel_pref == axd::plan::ParallelPref::Pipeline) {
      vx::fail(
          "{}: DFlash drafter is not supported with multi-GPU Pipeline Parallelism (--parallel pp); "
          "use single-GPU, 2-GPU --parallel tp (Full-VRAM .fitq), or --drafter none",
          cmd_name);
    }
    std::printf(
        "[DFLASH] WARNING (%s): active target backend does not support DFlash target-layer taps "
        "(e.g. multi-GPU Pipeline Parallelism); disabling DFlash and falling back to Pure AR\n",
        cmd_name);
    use_dflash = false;
    draft_mf.reset();
    if (spec_window_to_reset_ar) *spec_window_to_reset_ar = 1;
    return nullptr;
  }
  const auto td0 = std::chrono::steady_clock::now();
  auto dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, target_eng, device, max_ctx, max_slots);
  draft_mf.reset();
  const auto td1 = std::chrono::steady_clock::now();
  std::printf("[DFLASH] Ready '%s' (%dL, B=%d, slots=%d, mask=%d, reserve=%.1f MiB) in %.2f s\n",
              dflash_eng->spec().name.c_str(),
              dflash_eng->spec().n_layer,
              dflash_eng->block_size(),
              dflash_eng->max_slots(),
              dflash_eng->spec().mask_token_id,
              drafter_vram_reserve / 1048576.0,
              std::chrono::duration<double>(td1 - td0).count());
  return dflash_eng;
}
#endif

void print_usage() {
  std::printf(
      "AmpereXceed-Dense (`axd` v0.8.1) - Ampere sm_86/sm_80 Multi-GPU TP=2 + 3-Way Offload + Continuous Batching + Paged/Radix KV + FP4-KV + FITQ 1.0/FITQ-128 + DP=2 DFlash-2 + Vision + LoRA Engine\n"
      "\n"
      "Quick Start:\n"
      "  axd pull hf:<org>/<repo>                    Download & SHA-256 verify a HuggingFace GGUF/FITQ bundle\n"
      "  axd serve ./my_model_dir                    Auto-discovers GGUF/.fitq + DFlash + Vision + --ctx auto\n"
      "  axd serve --models-dir ./models             Router Mode: on-demand multi-model swap\n"
      "  axd chat  ./my_model_dir                    Interactive terminal REPL with CJK IME & Ctrl+C cancel\n"
      "\n"
      "Commands:\n"
      "  axd --version | -v | version                Show version and build architecture ID.\n"
      "  axd pull <hf:org/repo[:filter]> [--no-verify] [--quiet] [--cache-dir <dir>]\n"
      "      Download & SHA-256 verify a HuggingFace GGUF / FITQ 1.0 bundle into local cache.\n"
      "  axd list [--models-dir <dir>] [--cache-dir <dir>]\n"
      "      List all locally cached and discovered runnable model bundles.\n"
      "  axd rm <name|org/repo> [--cache-dir <dir>]  Remove a cached model bundle.\n"
      "  axd probe\n"
      "      Measure local GPU (sm_86/sm_80), GDDR6/HBM2e BW, PCIe H2D/D2H BW, and Per-NUMA AVX2 RAM BW.\n"
      "  axd plan [<file.fitq|file.gguf|dir> | --model <path> | --preset muse-glimmer-30b|gemma4-31b|gemma4-12b|qwen3-32b|llama3-70b]\n"
      "           [--card live|rtx3060-12g|rtx3070-8g|rtx3080-10g|rtx3090-24g|all-sm86|v100-16g|all-volta]\n"
      "           [--ctx auto|32768] [--spec-m 16] [--max-slots 1] [--paged-kv-tokens 0]\n"
      "           [--devices auto|0,1] [--parallel auto|tp|pp] [--tp-link auto|p2p|host] [--tensor-split auto|75,25]\n"
      "           [--drafter-mib 1380] [--vram-margin-mb 640] [--geglu-skip 0.0] [--kv-mode auto|fp16|int8|fp4]\n"
      "      Compute exact Full-VRAM, Multi-GPU TP=2 / Pipeline, or 3-Way Hybrid Offload + DFlash-2 split & roofline tok/s.\n"
      "  axd kcheck [--device 0]\n"
      "      Run Ampere sm_86/sm_80 IMMA/dp4a/FITQ-128/FITQ 1.0/Batched Paged FlashAttn/FP4-KV/LoRA/PLE/Pipeline checks.\n"
      "  axd vision-check --mmproj <vision.gguf> --image <img.png|https://...> [--allow-remote-images] [--device 0]\n"
      "                   [--vision-mode auto|vram|hybrid|stream] [--vision-tokens 280] [--dump-f32 <out.bin>]\n"
      "  axd speedbench [--preset muse-glimmer-30b] [--ffn-type FITQ_T3P5] [--steps 16] [--device 0]\n"
      "  axd quantize <input.gguf> <output_fitq.gguf> [--attn-type FITQ_T4] [--ffn-type FITQ_T3P5]\n"
      "               [--global-ffn-type FITQ_T3P5] [--head-type FITQ_T4] [--device 0]\n"
      "      Native GPU-accelerated mixed-tier FITQ-128/VTQ-128 GGUF converter.\n"
      "  axd run [<model|dir|hf:...>] [--drafter <dflash2.gguf|suffix|none>] [--no-drafter] [--mmproj <vision.gguf>] [--no-vision]\n"
      "          [--prompt \"...\" | --prompt-file <sparkdash.json>] [--ctx auto|4096] [--max-tokens 128]\n"
      "          [--temp 0.0] [--spec-m auto|16|32] [--kv-mode auto|fp16|int8|fp4] [--lora <adapter.gguf>[:scale]]\n"
      "          [--device 0 | --devices auto|0,1] [--parallel auto|tp|pp] [--tp-link auto|p2p|host] [--tensor-split auto|75,25]\n"
      "  axd bench-serve [<model|dir|hf:...>] --prompt-file <structured_c16.json|code_c16.json>\n"
      "                  [--drafter <dflash2.gguf|none>] [--no-drafter] [--concurrency 1,4,8,16] [--max-slots 16]\n"
      "                  [--ctx auto|4096] [--kv-mode auto|fp16|int8|fp4]\n"
      "                  [--devices auto|0,1] [--parallel auto|tp|pp] [--tp-link auto|p2p|host] [--tensor-split auto|75,25]\n"
      "  axd chat [<model|dir|hf:...>] [--drafter <dflash2.gguf|suffix|none>] [--no-drafter] [--mmproj <vision.gguf>] [--no-vision]\n"
      "           [--system \"...\"] [--temp 0.7] [--max-tokens 4096] [--ctx auto|32768] [--kv-mode auto|fp16|int8|fp4]\n"
      "           [--devices auto|0,1] [--parallel auto|tp|pp] [--tp-link auto|p2p|host] [--tensor-split auto|75,25]\n"
      "  axd serve [<model|dir|hf:...>] [--alias <name>] [--config <file.toml|.json>] [--models-dir <dir>]\n"
      "            [--host 127.0.0.1] [--port 8080] [--api-key <token>] [--cors-origin <origin>]\n"
      "            [--ctx auto|32768] [--max-slots 16] [--paged-kv-tokens 0] [--prefill-chunk 512]\n"
      "            [--no-drafter] [--no-vision] [--kv-mode auto|fp16|int8|fp4]\n"
      "            [--device 0 | --devices auto|0,1] [--parallel auto|tp|pp] [--tp-link auto|p2p|host] [--tensor-split auto|75,25]\n"
      "      Start multi-protocol local server: OpenAI (/v1/chat/completions, /v1/responses, /v1/completions,\n"
      "      /v1/embeddings), Anthropic (/v1/messages for Claude Code), Ollama (/api/chat, /api/generate, /api/tags),\n"
      "      Router Mode (/v1/models/load|unload), Ops (/health 503->200, /props, /slots, /metrics), and KO/EN WebUI.\n"
      "\n"
      "Run `axd <command> --help` for detailed per-command flags and environment variables.\n");
}

int cmd_pull(int argc, char** argv) {
  std::string target;
  axd::cli::PullOptions popts;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: axd pull <hf:org/repo[:filter]> [--no-verify] [--quiet] [--cache-dir <dir>]\n"
                  "Environment: HF_TOKEN (private repos), AXD_CACHE_DIR (override cache root)\n");
      return 0;
    }
    if (a == "--no-verify") popts.verify_sha256 = false;
    else if (a == "--quiet" || a == "-q") popts.quiet = true;
    else if (a == "--cache-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --cache-dir");
      popts.cache_dir = vx::platform::utf8_path(argv[++i]);
    } else if (!a.empty() && a[0] != '-' && target.empty()) {
      target = std::string(a);
    } else {
      static const std::vector<std::string_view> kPullFlags = {"--no-verify", "--quiet", "-q", "--cache-dir", "--help"};
      fail_unknown_flag("axd pull", a, kPullFlags);
    }
  }
  if (target.empty()) vx::fail("axd pull: specify a HuggingFace repo (e.g. `axd pull hf:org/repo`)");
  const auto spec = axd::cli::parse_hf_spec(target, /*allow_bare=*/true);
  if (!spec.valid) vx::fail("axd pull: invalid HuggingFace repo spec '{}'", target);
  const auto b = axd::cli::pull_hf_model(spec, popts);
  std::printf("[PULL] Ready: %s\n", vx::platform::path_to_utf8(b.main_path).c_str());
  if (!b.drafter_path.empty()) {
    std::printf("       DFlash : %s\n", vx::platform::path_to_utf8(b.drafter_path).c_str());
  }
  if (!b.mmproj_path.empty()) {
    std::printf("       Vision : %s\n", vx::platform::path_to_utf8(b.mmproj_path).c_str());
  }
  std::printf("       Run with: axd serve \"%s\"\n", vx::platform::path_to_utf8(b.main_path).c_str());
  return 0;
}

int cmd_list(int argc, char** argv) {
  std::vector<std::filesystem::path> dirs;
  std::filesystem::path cache_dir;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: axd list [--models-dir <dir>] [--cache-dir <dir>] [dir...]\n");
      return 0;
    }
    if (a == "--models-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --models-dir");
      dirs.push_back(vx::platform::utf8_path(argv[++i]));
    } else if (a == "--cache-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --cache-dir");
      cache_dir = vx::platform::utf8_path(argv[++i]);
    } else if (!a.empty() && a[0] != '-') {
      dirs.push_back(vx::platform::utf8_path(a));
    } else {
      static const std::vector<std::string_view> kListFlags = {"--models-dir", "--cache-dir", "--help"};
      fail_unknown_flag("axd list", a, kListFlags);
    }
  }
  if (dirs.empty()) {
    dirs.push_back(cache_dir.empty() ? axd::cli::default_axd_cache_dir() : cache_dir);
  }
  const auto bundles = axd::cli::discover_all_models_in_dirs(dirs, 0);
  if (bundles.empty()) {
    std::printf("No models found in %s\n", vx::platform::path_to_utf8(dirs[0]).c_str());
    std::printf("Pull a model with: axd pull hf:<org>/<repo>\n");
    return 0;
  }
  std::printf("%-36s  %-10s  %-8s  %-6s  %-6s  %s\n",
              "MODEL ID", "FAMILY", "SIZE", "DFLASH", "VISION", "PATH");
  for (const auto& b : bundles) {
    const double gib = static_cast<double>(b.main_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("%-36s  %-10s  %5.2f GB  %-6s  %-6s  %s\n",
                b.id.c_str(),
                b.family.empty() ? "-" : b.family.c_str(),
                gib,
                b.drafter_path.empty() ? "no" : "yes",
                b.mmproj_path.empty() ? "no" : "yes",
                vx::platform::path_to_utf8(b.main_path).c_str());
  }
  return 0;
}

int cmd_rm(int argc, char** argv) {
  std::string query;
  std::filesystem::path cache_dir;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: axd rm <model_id|org/repo> [--cache-dir <dir>]\n");
      return 0;
    }
    if (a == "--cache-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --cache-dir");
      cache_dir = vx::platform::utf8_path(argv[++i]);
    } else if (!a.empty() && a[0] != '-' && query.empty()) {
      query = std::string(a);
    } else {
      static const std::vector<std::string_view> kRmFlags = {"--cache-dir", "--help"};
      fail_unknown_flag("axd rm", a, kRmFlags);
    }
  }
  if (query.empty()) vx::fail("axd rm: specify a cached model name (see `axd list`)");
  if (!axd::cli::remove_cached_bundle(query, cache_dir)) {
    vx::fail("axd rm: no cached bundle matched '{}'", query);
  }
  std::printf("[RM] Removed cached bundle '%s'\n", query.c_str());
  return 0;
}

int cmd_probe() {
  vx::probe::Options opts;
  auto res = vx::probe::probe_host(opts);
#if defined(AXD_HAVE_CUDA)
  vx::probe::probe_gpus(res, opts);
#else
  vx::probe::probe_gpus_driver_fallback(res, opts);
#endif
  vx::probe::print(res);
  return 0;
}

int cmd_plan(int argc, char** argv) {
  std::string model_path;
  std::string preset = "muse-glimmer-30b";
  std::string card = "live";
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  uint32_t global_ffn_type = 0;
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  axd::plan::PlanOptions popts;
  popts.drafter_vram_bytes = 1380ull * 1024 * 1024;  // Official 5L DFlash-2 FITQ_T3P5 + Q8_0 Selector (~1.35 GiB)
  bool auto_ctx = false;
  bool tensor_split_auto = true;

  bool plan_devices_auto = false;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      std::printf("Usage: axd plan [<model.fitq|model.gguf|dir>] [--model <path>] [--preset <slug>]\n"
                  "                [--card live|rtx3060-12g|rtx3070-8g|rtx3080-10g|rtx3090-24g|all-sm86|v100-16g|all-volta]\n"
                  "                [--ctx auto|32768] [--spec-m 16] [--max-slots 1] [--paged-kv-tokens 0]\n"
                  "                [--devices 0,1] [--tensor-split auto|75,25] [--drafter-mib 1380]\n"
                  "                [--vram-margin-mb 640] [--geglu-skip 0.0] [--kv-q8|--kv-f16|--kv-fp4|--kv-mode <m>]\n");
      return 0;
    }
    if (a == "--model") model_path = std::string(next());
    else if (a == "--preset") preset = std::string(next());
    else if (a == "--card") card = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--ctx") popts.max_context = axd::cli::parse_ctx_flag(next(), "--ctx", auto_ctx);
    else if (a == "--spec-m") popts.spec_window_m = axd::cli::parse_int_flag(next(), "--spec-m", 1, 32);
    else if (a == "--drafter-mib") popts.drafter_vram_bytes = axd::cli::parse_u64_flag(next(), "--drafter-mib", 0, 1048576) * 1024ull * 1024ull;
    else if (a == "--geglu-skip") popts.cpu_geglu_skip_ratio = static_cast<double>(axd::cli::parse_float_flag(next(), "--geglu-skip", 0.0f, 0.99f));
    else if (a == "--kv-q8") { popts.kv_fp8_or_q8 = true; popts.kv_fp4 = false; }
    else if (a == "--kv-f16") { popts.kv_fp8_or_q8 = false; popts.kv_fp4 = false; }
    else if (a == "--kv-fp4") { popts.kv_fp8_or_q8 = true; popts.kv_fp4 = true; }
    else if (a == "--kv-mode") apply_kv_mode_str(next(), popts.kv_fp8_or_q8, popts.kv_fp4);
    else if (a == "--max-slots") popts.max_slots = axd::cli::parse_int_flag(next(), "--max-slots", 1, 32);
    else if (a == "--paged-kv-tokens") popts.paged_kv_pool_tokens = axd::cli::parse_int_flag(next(), "--paged-kv-tokens", 0, 16777216);
    else if (a == "--devices") parse_devices_arg(next(), popts.devices, plan_devices_auto);
    else if (a == "--parallel") popts.parallel_pref = axd::plan::parse_parallel_pref(next());
    else if (a == "--tp-link") popts.tp_link_mode = axd::plan::parse_tp_link_mode(next());
    else if (a == "--tensor-split" || a == "--gpu-share") popts.tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    else if (a == "--no-dma") popts.enable_pcie_dma_overlap = false;
    else if (a == "--no-cpu") popts.enable_cpu_avx2_overlap = false;
    else if (a == "--dma-ratio") popts.dma_share_override = static_cast<double>(axd::cli::parse_float_flag(next(), "--dma-ratio", -1.0f, 1.0f));
    else if (a == "--wddm-margin-mib" || a == "--vram-margin-mb") {
      popts.wddm_margin_bytes = axd::cli::parse_u64_flag(next(), a, 0, 1048576) * 1024ull * 1024ull;
    }
    else if (!a.empty() && a[0] != '-' && model_path.empty()) model_path = std::string(a);
    else {
      static const std::vector<std::string_view> kPlanFlags = {
          "--model", "--preset", "--card", "--attn-type", "--ffn-type", "--local-ffn-type",
          "--global-ffn-type", "--head-type", "--ctx", "--spec-m", "--drafter-mib", "--geglu-skip",
          "--kv-q8", "--kv-f16", "--kv-fp4", "--kv-mode", "--max-slots", "--parallel", "--tp-link",
          "--paged-kv-tokens", "--devices", "--tensor-split", "--gpu-share", "--no-dma", "--no-cpu",
          "--dma-ratio", "--wddm-margin-mib", "--vram-margin-mb", "--help"};
      fail_unknown_flag("axd plan", a, kPlanFlags);
    }
  }
  (void)tensor_split_auto;
  if (!auto_ctx && popts.max_context < 128) vx::fail("axd plan: --ctx must be >= 128");
  if (popts.spec_window_m < 1 || popts.spec_window_m > 32) vx::fail("axd plan: --spec-m must be in [1, 32]");
  validate_tensor_split_for_devices(popts.devices, popts.tensor_split, plan_devices_auto);

  axd::model::DenseModelSpec mspec;
  if (!model_path.empty()) {
    std::filesystem::path mfs = vx::platform::utf8_path(model_path);
    std::error_code ec;
    axd::cli::DiscoveredBundle plan_b;
    if (std::filesystem::is_directory(mfs, ec)) {
      plan_b = axd::cli::discover_model_bundle(mfs, 0, "", false, false);
      mfs = plan_b.main_path;
    } else {
      plan_b.main_path = mfs;
    }
    axd::cli::validate_managed_cache_bundle_consistency(plan_b, /*require_fitq_tokenizer=*/false);
    if (vx::fitq::FitqFile::is_fitq_path(mfs)) {
      mspec = axd::fitq::bind_dense_fitq(mfs).spec;
    } else {
      auto mf = vx::gguf::ModelFiles::open(mfs);
      mspec = axd::model::bind_dense_gguf(mf).spec;
    }
  } else {
    mspec = axd::model::make_preset_spec(preset, attn_type, ffn_type, head_type, global_ffn_type);
  }

  std::vector<axd::plan::HardwareEnvelope> cards;
  if (card == "live") {
    vx::probe::Options o;
    if (!plan_devices_auto && !popts.devices.empty()) o.devices = popts.devices;
    auto pr = vx::probe::probe_host(o);
#if defined(AXD_HAVE_CUDA)
    vx::probe::probe_gpus(pr, o);
#else
    vx::probe::probe_gpus_driver_fallback(pr, o);
#endif
    // P1 #1 & P1 #2: Apply shared auto-topology + auto-ctx resolution on BOTH Host-probed and CUDA builds,
    // propagating the exact resolved `tp_world`, `tp_nvlink`, and `tp_p2p` into `popts`!
    if (plan_devices_auto && auto_ctx) {
      int pdev = 0;
      bool nv = false;
      bool p2p = false;
      int resolved_ctx = popts.max_context;
      int resolved_tp_world = 1;
      resolve_auto_devices_and_context(
          mspec, pr, popts, popts.parallel_pref, popts.tp_link_mode,
          {}, popts.drafter_vram_bytes > 0, 65536,
          popts.devices, pdev, nv, resolved_ctx, &resolved_tp_world, &p2p);
      popts.tp_world = resolved_tp_world;
      popts.tp_nvlink = nv;
      popts.tp_p2p = p2p;
      popts.max_context = resolved_ctx;
      auto_ctx = false;
    } else if (plan_devices_auto) {
      int pdev = 0;
      bool nv = false;
      bool p2p = false;
      int resolved_tp_world = 1;
      resolve_auto_devices(mspec, pr, popts, popts.parallel_pref, popts.tp_link_mode,
                           popts.drafter_vram_bytes, popts.drafter_vram_bytes > 0,
                           popts.devices, pdev, nv, &resolved_tp_world, &p2p);
      popts.tp_world = resolved_tp_world;
      popts.tp_nvlink = nv;
      popts.tp_p2p = p2p;
    }
#if defined(AXD_HAVE_CUDA)
    else if (popts.devices.size() == 2 && popts.parallel_pref != axd::plan::ParallelPref::Pipeline && popts.tensor_split.empty()) {
      popts.tp_nvlink = vx::probe::all_pairs_nvlink(popts.devices);
      popts.tp_p2p = popts.tp_nvlink || vx::probe::all_pairs_p2p(popts.devices);
    }
#endif
    if (!pr.gpus.empty()) {
      popts.device_vram_free_bytes.clear();
      for (int d : popts.devices) {
        popts.device_vram_free_bytes.push_back(axd::plan::envelope_from_probe(pr, d).vram_free_bytes);
      }
      const int pdev0 = popts.devices.empty() ? 0 : popts.devices[0];
      cards.push_back(axd::plan::envelope_from_probe(pr, pdev0));
    } else {
      cards.push_back(axd::plan::make_preset_card("v100-16g"));
    }
  } else if (card == "all-volta") {
    for (std::string_view slug : {"t4-16g", "v100-16g", "v100-32g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else if (card == "all-sm86") {
    for (std::string_view slug : {"rtx3070-8g", "rtx3080-10g", "rtx3060-12g", "rtx3090-24g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else {
    cards.push_back(axd::plan::make_preset_card(card));
  }
  axd::plan::validate_parallel_devices(popts.parallel_pref, popts.devices, "axd plan");
  validate_tensor_split_for_devices(popts.devices, popts.tensor_split, /*devices_auto=*/false);

  const bool multi_card_sweep = (card == "all-sm86" || card == "all-volta");
  int succeeded = 0;
  for (const auto& hw : cards) {
    axd::plan::PlanOptions card_popts = popts;
    if (multi_card_sweep) {
      try {
        if (auto_ctx) {
          card_popts.max_context = axd::plan::recommend_auto_context_length(mspec, hw, card_popts);
        }
        const auto sp = axd::plan::build_split_plan(mspec, hw, card_popts);
        const std::string txt = axd::plan::format_split_plan(mspec, sp);
        std::fwrite(txt.data(), 1, txt.size(), stdout);
        ++succeeded;
      } catch (const std::exception& e) {
        std::printf("================================================================================\n"
                    " [SKIP] %s: %s\n"
                    "================================================================================\n",
                    hw.gpu_name.c_str(), e.what());
      }
    } else {
      if (auto_ctx) {
        card_popts.max_context = axd::plan::recommend_auto_context_length(mspec, hw, card_popts);
      }
      const auto sp = axd::plan::build_split_plan(mspec, hw, card_popts);
      const std::string txt = axd::plan::format_split_plan(mspec, sp);
      std::fwrite(txt.data(), 1, txt.size(), stdout);
      ++succeeded;
    }
  }
  if (multi_card_sweep && succeeded == 0) {
    vx::fail("axd plan: no card in '{}' satisfied the requested plan constraints", card);
  }
  return 0;
}

#if defined(AXD_HAVE_CUDA)

// Builds a fast-initialized RawDenseWeights matching `mspec` (sharing read-only seed FITQ buffers on `RawDenseWeights`
// while `HybridDenseEngine` uploads/copies 60 independent physical layers into VRAM, PCIe Pinned, and Dual-NUMA RAM!).
struct SeedArena {
  std::vector<std::vector<uint8_t>> pools;
};

axd::ref::RawDenseWeights build_fast_physical_footprint_weights(const axd::model::DenseModelSpec& mspec,
                                                                int device,
                                                                SeedArena& arena) {
  axd::ref::RawDenseWeights rw;
  rw.spec = mspec;

  // Encode 4096 realistic FITQ blocks per needed type on GPU in < 20 ms, then tile into seed matrices.
  auto make_seed_matrix = [&](uint32_t tp, int nrows, int ncols) -> axd::ref::RawTensor {
    const size_t rb = vx::quant::row_bytes(tp, ncols);
    const size_t total_b = static_cast<size_t>(nrows) * rb;
    arena.pools.emplace_back(total_b);
    uint8_t* dst = arena.pools.back().data();

    const int seed_blks = 1024;
    std::mt19937 rng(42 + static_cast<uint32_t>(nrows ^ ncols ^ tp));
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> seed_f32(static_cast<size_t>(seed_blks) * 128);
    for (float& x : seed_f32) x = nd(rng);

    const size_t blk_b = vx::quant::row_bytes(tp, 128);
    std::vector<uint8_t> seed_q(static_cast<size_t>(seed_blks) * blk_b);
    if (vx::quant::fitq::is_fitq(static_cast<int>(tp))) {
      double sqnr = 0.0;
      (void)fitq128_encode_f32(device, static_cast<int>(tp), seed_f32.data(), seed_blks, seed_q.data(), &sqnr);
    } else if (vx::quant::vtq::is_vtq(static_cast<int>(tp))) {
      double sqnr = 0.0;
      (void)vtq128_encode_f32(device, static_cast<int>(tp), seed_f32.data(), seed_blks, seed_q.data(), &sqnr);
    } else {
      std::memset(seed_q.data(), 0, seed_q.size());
    }

    size_t copied = 0;
    while (copied < total_b) {
      const size_t chunk = std::min(seed_q.size(), total_b - copied);
      std::memcpy(dst + copied, seed_q.data(), chunk);
      copied += chunk;
    }

    axd::ref::RawTensor rt;
    rt.type = tp;
    rt.nrows = nrows;
    rt.ncols = ncols;
    rt.data = dst;
    return rt;
  };

  rw.token_embd = make_seed_matrix(mspec.embd_type, mspec.n_vocab, mspec.n_embd);
  rw.output_head = mspec.tied_lm_head ? rw.token_embd : make_seed_matrix(mspec.head_type, mspec.n_vocab, mspec.n_embd);
  rw.output_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);

  // Reuse seed tensors across identical-shape layers during `HybridDenseEngine` construction (`HybridDenseEngine`
  // allocates 60 completely separate physical GPU VRAM, PCIe DMA, and Dual-NUMA DDR4 buffers!).
  axd::ref::RawTensor loc_wq, loc_wk, loc_wv, loc_wg, loc_wo, loc_fg, loc_fu, loc_fd;
  axd::ref::RawTensor glb_wq, glb_wk, glb_wv, glb_wg, glb_wo, glb_fg, glb_fu, glb_fd;
  bool has_loc = false, has_glb = false;

  rw.layers.resize(mspec.n_layer);
  for (int l = 0; l < mspec.n_layer; ++l) {
    const auto& ls = mspec.layers[l];
    auto& lw = rw.layers[l];
    lw.attn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    lw.ffn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_post_attn_norm) lw.post_attn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_post_ffn_norm) lw.post_ffn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_qk_norm) {
      lw.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
      lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 0.25f);
    }
    lw.has_layer_scalar = ls.has_layer_scalar;
    lw.layer_scalar = 0.95f;

    if (ls.is_sliding) {
      if (!has_loc) {
        loc_wq = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        loc_wk = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (!ls.k_eq_v) loc_wv = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (ls.has_attn_gate) loc_wg = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        loc_wo = make_seed_matrix(ls.layer_attn_type, mspec.n_embd, ls.q_dim());
        loc_fg = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        loc_fu = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        loc_fd = make_seed_matrix(ls.layer_ffn_type, mspec.n_embd, ls.n_ff);
        has_loc = true;
      }
      lw.wq = loc_wq; lw.wk = loc_wk; lw.wv = loc_wv; lw.wgate = loc_wg; lw.wo = loc_wo;
      lw.ffn_gate = loc_fg; lw.ffn_up = loc_fu; lw.ffn_down = loc_fd;
    } else {
      if (!has_glb) {
        glb_wq = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        glb_wk = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (!ls.k_eq_v) glb_wv = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (ls.has_attn_gate) glb_wg = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        glb_wo = make_seed_matrix(ls.layer_attn_type, mspec.n_embd, ls.q_dim());
        glb_fg = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        glb_fu = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        glb_fd = make_seed_matrix(ls.layer_ffn_type, mspec.n_embd, ls.n_ff);
        has_glb = true;
      }
      lw.wq = glb_wq; lw.wk = glb_wk; lw.wv = glb_wv; lw.wgate = glb_wg; lw.wo = glb_wo;
      lw.ffn_gate = glb_fg; lw.ffn_up = glb_fu; lw.ffn_down = glb_fd;
    }
  }
  return rw;
}

int cmd_speedbench(int argc, char** argv) {
  std::string preset = "gemma4-31b";
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  uint32_t global_ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  double geglu_skip = 0.60;
  int ctx = 4096;
  int steps = 12;
  int device = 0;
  int threads = 0;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--preset") preset = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--geglu-skip") geglu_skip = std::stod(std::string(next()));
    else if (a == "--ctx") ctx = std::stoi(std::string(next()));
    else if (a == "--steps") steps = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else vx::fail("axd speedbench: unknown argument '{}'", a);
  }

  vx::probe::Options po;
  po.devices = {device};
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);

  const auto mspec = axd::model::make_preset_spec(preset, attn_type, ffn_type, head_type, global_ffn_type);
  SeedArena arena;
  const auto rw = build_fast_physical_footprint_weights(mspec, device, arena);

  struct ModeResult {
    std::string label;
    double ar_ms = 0.0;
    double ar_tok_s = 0.0;
    double tree16_ms = 0.0;
    double spec_prose_tok_s = 0.0;
    double spec_code_tok_s = 0.0;
    double prefill_tok_s = 0.0;
  };
  std::vector<ModeResult> results;

  for (double skip_r : {0.0, geglu_skip}) {
    if (skip_r > 0.0 && results.size() == 1 && mspec.act != axd::model::ActKind::GeGLU) continue;

    axd::plan::PlanOptions popts;
    popts.max_context = ctx;
    popts.spec_window_m = 16;
    popts.kv_fp8_or_q8 = true;
    popts.drafter_vram_bytes = 0;
    popts.cpu_geglu_skip_ratio = skip_r;

    const auto sp = axd::plan::build_split_plan(mspec, hw, popts);
    const std::string plan_txt = axd::plan::format_split_plan(mspec, sp);
    std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

    axd::engine::EngineConfig ecfg;
    ecfg.device = device;
    ecfg.max_context = ctx;
    ecfg.cpu_threads = threads;
    ecfg.fast_bench_init = true;
    const auto ti0 = std::chrono::steady_clock::now();
    axd::engine::HybridDenseEngine eng(rw, sp, ecfg);
    const auto ti1 = std::chrono::steady_clock::now();
    std::printf(" [bench] Engine allocated & uploaded in %.1f ms (skip=%.2f, pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
                std::chrono::duration<double, std::milli>(ti1 - ti0).count(), skip_r,
                eng.stats().pf_pinned_layers, mspec.n_layer,
                eng.stats().unpacked_i8_layers, mspec.n_layer);

    // 1) Pure Prefill (512 tokens, 1 warmup + Best-of-3)
    std::vector<int32_t> pf_toks(512, 17);
    (void)eng.prefill(pf_toks, nullptr);
    double best_pf_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      eng.reset_kv();
      const auto t0 = std::chrono::steady_clock::now();
      (void)eng.prefill(pf_toks, nullptr);
      const auto t1 = std::chrono::steady_clock::now();
      best_pf_ms = std::min(best_pf_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::printf(" [bench] Prefill 512 best=%.1f ms (%.1f tok/s)\n", best_pf_ms, 512000.0 / best_pf_ms);

    // 2) Pure M=1 AR Decode (3 warmup steps + Best-of-3 x `steps` tokens!)
    eng.reset_kv();
    std::vector<int32_t> seed_pf(32, 7);
    int32_t tok = eng.prefill(seed_pf, nullptr);
    for (int w = 0; w < 3; ++w) tok = eng.decode_one((tok + w) % 1024 + 1, nullptr);

    double best_ar_step_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        tok = eng.decode_one((tok + s) % 1024 + 1, nullptr);
      }
      const auto t1 = std::chrono::steady_clock::now();
      best_ar_step_ms = std::min(best_ar_step_ms,
                                 std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }
    std::printf(" [bench] AR M=1 best=%.2f ms/tok (%.2f tok/s) [x_wait=%.1f ms, cpu_pool=%.1f ms]\n",
                best_ar_step_ms, 1000.0 / best_ar_step_ms,
                eng.stats().last_step_xwait_ms, eng.stats().last_step_cpu_ms);

    // 3) Speculative Tree Window Verification (`M = 16` nodes, 2 warmup + Best-of-3 x `steps` rounds!)
    axd::engine::TreeWindow tree16;
    tree16.tokens.resize(16);
    tree16.parent.resize(16);
    for (int m = 0; m < 16; ++m) {
      tree16.tokens[static_cast<size_t>(m)] = 10 + m;
      tree16.parent[static_cast<size_t>(m)] = (m == 0) ? -1 : (m - 1);
    }
    int32_t argmax16[16];
    const int32_t commit1[1] = {0};
    for (int w = 0; w < 2; ++w) {
      eng.evaluate_tree(tree16, argmax16, nullptr);
      eng.commit_tree_path(commit1);
    }
    double best_tree16_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        eng.evaluate_tree(tree16, argmax16, nullptr);
        eng.commit_tree_path(commit1);
      }
      const auto t1 = std::chrono::steady_clock::now();
      best_tree16_ms = std::min(best_tree16_ms,
                                std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }
    std::printf(" [bench] SpecTree M=16 best=%.2f ms/round [x_wait=%.1f ms, cpu_pool=%.1f ms]\n",
                best_tree16_ms, eng.stats().last_step_xwait_ms, eng.stats().last_step_cpu_ms);

    ModeResult mr;
    mr.label = (skip_r > 0.0) ? ("v0.2 GeGLU-MoE Sparse (skip=" + std::to_string(static_cast<int>(skip_r * 100)) + "%)")
                              : "v0.2 Dual-NUMA INT8-AVX2 Lossless (skip=0%)";
    mr.ar_ms = best_ar_step_ms;
    mr.ar_tok_s = 1000.0 / best_ar_step_ms;
    mr.tree16_ms = best_tree16_ms;
    mr.spec_prose_tok_s = 4.5 * 1000.0 / best_tree16_ms;
    mr.spec_code_tok_s = 8.5 * 1000.0 / best_tree16_ms;
    mr.prefill_tok_s = 512.0 * 1000.0 / best_pf_ms;
    results.push_back(mr);
    if (geglu_skip <= 0.0) break;
  }

  std::printf("\n================================================================================\n");
  std::printf(" LIVE HARDWARE SPEEDBENCH SUMMARY (%s, %.2fB params, %d layers)\n",
              mspec.name.c_str(), mspec.total_params() / 1e9, mspec.n_layer);
  std::printf(" GPU: %s | Active NUMA Cores: %d\n", hw.gpu_name.c_str(), hw.cpu_workers);
  std::printf("================================================================================\n");
  for (const auto& r : results) {
    std::printf(" [%s]\n", r.label.c_str());
    std::printf("   * Pure AR Decode (M=1)      : %6.2f tok/s  (%6.2f ms/tok)\n", r.ar_tok_s, r.ar_ms);
    std::printf("   * SpecTree Verify (M=16)    : %6.2f ms/round -> Prose(E[tau]=4.5): %6.1f tok/s | Code(E[tau]=8.5): %6.1f tok/s\n",
                r.tree16_ms, r.spec_prose_tok_s, r.spec_code_tok_s);
    std::printf("   * Chunked Prefill (chunk256): %6.1f tok/s\n", r.prefill_tok_s);
  }
  std::printf("================================================================================\n");
  return 0;
}

void write_u32(std::ofstream& out, uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& out, uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); }
void write_str(std::ofstream& out, std::string_view s) {
  write_u64(out, s.size());
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
}
void write_gguf_val(std::ofstream& out, const vx::gguf::Value& v) {
  using VT = vx::gguf::ValueType;
  write_u32(out, static_cast<uint32_t>(v.type));
  switch (v.type) {
    case VT::U8:  { uint8_t x = static_cast<uint8_t>(v.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::I8:  { int8_t x = static_cast<int8_t>(v.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::U16: { uint16_t x = static_cast<uint16_t>(v.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
    case VT::I16: { int16_t x = static_cast<int16_t>(v.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
    case VT::U32: { uint32_t x = static_cast<uint32_t>(v.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::I32: { int32_t x = static_cast<int32_t>(v.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::U64: { uint64_t x = static_cast<uint64_t>(v.i); out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::I64: { int64_t x = v.i; out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::BOOL:{ uint8_t x = v.i ? 1 : 0; out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::F32: { float x = static_cast<float>(v.f); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::F64: { double x = v.f; out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::STRING: write_str(out, v.s); break;
    case VT::ARRAY: {
      write_u32(out, static_cast<uint32_t>(v.elem));
      write_u64(out, v.count);
      for (uint64_t idx = 0; idx < v.count; ++idx) {
        vx::gguf::Value ev;
        ev.type = v.elem;
        if (v.elem == VT::STRING) ev.s = v.strings[idx];
        else if (v.elem == VT::F32 || v.elem == VT::F64) ev.f = v.floats[idx];
        else ev.i = v.ints[idx];
        switch (ev.type) {
          case VT::U8:  { uint8_t x = static_cast<uint8_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::I8:  { int8_t x = static_cast<int8_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::U16: { uint16_t x = static_cast<uint16_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
          case VT::I16: { int16_t x = static_cast<int16_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
          case VT::U32: { uint32_t x = static_cast<uint32_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::I32: { int32_t x = static_cast<int32_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::U64: { uint64_t x = static_cast<uint64_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::I64: { int64_t x = ev.i; out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::BOOL:{ uint8_t x = ev.i ? 1 : 0; out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::F32: { float x = static_cast<float>(ev.f); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::F64: { double x = ev.f; out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::STRING: write_str(out, ev.s); break;
          default: vx::fail("Unsupported nested GGUF array element");
        }
      }
      break;
    }
  }
}

int cmd_quantize(int argc, char** argv) {
  if (argc < 4) vx::fail("Usage: axd quantize <input.gguf> <output_fitq.gguf> [--attn-type FITQ_T4] [--ffn-type FITQ_T3] [--global-ffn-type FITQ_T4]");
  const std::string in_path = argv[2];
  const std::string out_path = argv[3];
  uint32_t attn_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  uint32_t global_ffn_t = 0;
  uint32_t head_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  int dev = 0;

  for (int i = 4; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--attn-type") attn_t = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_t = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_t = parse_type_name(next());
    else if (a == "--head-type") head_t = parse_type_name(next());
    else if (a == "--device") dev = std::stoi(std::string(next()));
    else vx::fail("axd quantize: unknown argument '{}'", a);
  }
  if (global_ffn_t == 0) global_ffn_t = attn_t;
  auto check_trellis = [](uint32_t t, const char* flag) {
    if (!vx::quant::fitq::is_fitq(static_cast<int>(t)) && !vx::quant::vtq::is_vtq(static_cast<int>(t))) {
      vx::fail("axd quantize: {}='{}' is not supported by native GPU trellis quantize (expected FITQ_T2..T5 or VTQ_T2..T5)",
               flag, vx::ggml_type_name(t));
    }
  };
  check_trellis(attn_t, "--attn-type");
  check_trellis(ffn_t, "--ffn-type");
  check_trellis(global_ffn_t, "--global-ffn-type");
  check_trellis(head_t, "--head-type");

  auto mf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(in_path));
  const auto all_tensors = mf.tensors();
  if (mf.shards().empty()) vx::fail("axd quantize: empty input GGUF");
  const uint64_t align = mf.shards()[0].alignment;

  std::string arch_str;
  if (const auto* av = mf.kv("general.architecture")) arch_str = av->as_string();
  const auto* swa_pat_kv = arch_str.empty() ? nullptr : mf.kv(arch_str + ".attention.sliding_window_pattern");
  auto is_global_layer = [&](int l) -> bool {
    if (l < 0) return false;
    if (swa_pat_kv && swa_pat_kv->type == vx::gguf::ValueType::ARRAY &&
        static_cast<size_t>(l) < swa_pat_kv->ints.size()) {
      return swa_pat_kv->ints[static_cast<size_t>(l)] == 0;
    }
    return mf.tensor("blk." + std::to_string(l) + ".attn_v.weight") == nullptr;
  };
  auto parse_blk_idx = [](const std::string& name) -> int {
    if (!name.starts_with("blk.")) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    return std::stoi(name.substr(4, dot - 4));
  };

  auto classify_target_type = [&](const vx::gguf::TensorInfo& t) -> uint32_t {
    if (t.shape.size() != 2 || (t.shape[0] % 128) != 0) return t.type;
    if (!vx::quant::can_dequant_type(t.type)) return t.type;
    if (t.name.find(".ffn_gate.weight") != std::string::npos ||
        t.name.find(".ffn_up.weight") != std::string::npos ||
        t.name.find(".ffn_down.weight") != std::string::npos) {
      const int l = parse_blk_idx(t.name);
      return is_global_layer(l) ? global_ffn_t : ffn_t;
    }
    if (t.name.find(".attn_q.weight") != std::string::npos ||
        t.name.find(".attn_k.weight") != std::string::npos ||
        t.name.find(".attn_v.weight") != std::string::npos ||
        t.name.find(".attn_gate.weight") != std::string::npos ||
        t.name.find(".attn_q_gate.weight") != std::string::npos ||
        t.name.find(".attn_output.weight") != std::string::npos) {
      return attn_t;
    }
    if (t.name == "token_embd.weight" || t.name == "output.weight") {
      return head_t;
    }
    return t.type;
  };

  struct OutTensorPlan {
    const vx::gguf::TensorInfo* src;
    uint32_t dst_type;
    uint64_t dst_bytes;
    uint64_t dst_offset;
  };
  std::vector<OutTensorPlan> plans;
  plans.reserve(all_tensors.size());
  uint64_t cur_off = 0;
  auto align_up = [&](uint64_t v) { return (v + align - 1) & ~(align - 1); };

  for (const auto* ti : all_tensors) {
    const uint32_t dt = classify_target_type(*ti);
    const uint64_t db = (dt == ti->type) ? ti->nbytes : vx::ggml_tensor_bytes(dt, ti->n_elems).value();
    cur_off = align_up(cur_off);
    plans.push_back(OutTensorPlan{ti, dt, db, cur_off});
    cur_off += db;
  }

  std::vector<std::pair<std::string, vx::gguf::Value>> kvs;
  for (const auto& sh : mf.shards()) {
    for (const auto& [k, v] : sh.kv) {
      if (k.starts_with("split.")) continue;
      bool exists = false;
      for (const auto& [ek, _] : kvs) if (ek == k) { exists = true; break; }
      if (!exists) kvs.emplace_back(k, v);
    }
  }

  std::ofstream out(vx::platform::utf8_path(out_path), std::ios::binary);
  if (!out) vx::fail("axd quantize: cannot open '{}' for writing", out_path);

  out.write("GGUF", 4);
  write_u32(out, 3);
  write_u64(out, plans.size());
  write_u64(out, kvs.size());
  for (const auto& [k, v] : kvs) {
    write_str(out, k);
    write_gguf_val(out, v);
  }
  for (const auto& p : plans) {
    write_str(out, p.src->name);
    write_u32(out, static_cast<uint32_t>(p.src->shape.size()));
    for (uint64_t d : p.src->shape) write_u64(out, d);
    write_u32(out, p.dst_type);
    write_u64(out, p.dst_offset);
  }

  const uint64_t hdr_end = static_cast<uint64_t>(out.tellp());
  const uint64_t data_start = align_up(hdr_end);
  if (data_start > hdr_end) {
    std::vector<char> zeros(static_cast<size_t>(data_start - hdr_end), 0);
    out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }

  uint64_t written_off = 0;
  for (size_t idx = 0; idx < plans.size(); ++idx) {
    const auto& p = plans[idx];
    if (p.dst_offset > written_off) {
      std::vector<char> pad(static_cast<size_t>(p.dst_offset - written_off), 0);
      out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      written_off = p.dst_offset;
    }

    const uint8_t* src_ptr = mf.tensor_data(*p.src);
    if (p.dst_type == p.src->type) {
      out.write(reinterpret_cast<const char*>(src_ptr), static_cast<std::streamsize>(p.dst_bytes));
    } else {
      const int ncols = static_cast<int>(p.src->shape[0]);
      const int nrows = static_cast<int>(p.src->shape[1]);
      const size_t src_rb = vx::quant::row_bytes(p.src->type, ncols);
      const size_t dst_rb = vx::quant::row_bytes(p.dst_type, ncols);
      const int row_chunk = std::max(1, std::min(nrows, 2048));
      std::vector<float> f32_buf;
      std::vector<uint8_t> out_buf;
      double last_sqnr = 0.0;
      for (int r0 = 0; r0 < nrows; r0 += row_chunk) {
        const int rn = std::min(row_chunk, nrows - r0);
        const int64_t n_blks = (static_cast<int64_t>(rn) * ncols) / 128;
        out_buf.resize(static_cast<size_t>(rn) * dst_rb);
        int rc = 0;
        const bool dst_is_vtq = vx::quant::vtq::is_vtq(static_cast<int>(p.dst_type));
        if (p.src->type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
          rc = dst_is_vtq
                   ? vtq128_encode_q8_0(dev, static_cast<int>(p.dst_type),
                                        src_ptr + static_cast<size_t>(r0) * src_rb,
                                        n_blks, out_buf.data(), &last_sqnr)
                   : fitq128_encode_q8_0(dev, static_cast<int>(p.dst_type),
                                         src_ptr + static_cast<size_t>(r0) * src_rb,
                                         n_blks, out_buf.data(), &last_sqnr);
        } else if (dst_is_vtq && p.src->type == static_cast<uint32_t>(vx::GgmlType::BF16)) {
          rc = vtq128_encode_bf16(dev, static_cast<int>(p.dst_type),
                                  reinterpret_cast<const uint16_t*>(src_ptr + static_cast<size_t>(r0) * src_rb),
                                  n_blks, out_buf.data(), &last_sqnr);
        } else if (dst_is_vtq && p.src->type == static_cast<uint32_t>(vx::GgmlType::F16)) {
          rc = vtq128_encode_f16(dev, static_cast<int>(p.dst_type),
                                 reinterpret_cast<const uint16_t*>(src_ptr + static_cast<size_t>(r0) * src_rb),
                                 n_blks, out_buf.data(), &last_sqnr);
        } else {
          f32_buf.resize(static_cast<size_t>(rn) * ncols);
          for (int r = 0; r < rn; ++r) {
            vx::quant::dequant_row(p.src->type, src_ptr + static_cast<size_t>(r0 + r) * src_rb,
                                   ncols, f32_buf.data() + static_cast<size_t>(r) * ncols);
          }
          rc = dst_is_vtq
                   ? vtq128_encode_f32(dev, static_cast<int>(p.dst_type),
                                       f32_buf.data(), n_blks, out_buf.data(), &last_sqnr)
                   : fitq128_encode_f32(dev, static_cast<int>(p.dst_type),
                                        f32_buf.data(), n_blks, out_buf.data(), &last_sqnr);
        }
        if (rc != 0) vx::fail("trellis128_encode failed on '{}' with rc={}", p.src->name, rc);
        out.write(reinterpret_cast<const char*>(out_buf.data()), static_cast<std::streamsize>(out_buf.size()));
      }
      std::printf(" [%4zu/%4zu] %-36s %s -> %-9s (%6.2f MiB, SQNR=%5.2f dB)\n",
                  idx + 1, plans.size(), p.src->name.c_str(),
                  std::string(vx::ggml_type_name(p.src->type)).c_str(),
                  std::string(vx::ggml_type_name(p.dst_type)).c_str(),
                  p.dst_bytes / 1048576.0, last_sqnr);
    }
    written_off += p.dst_bytes;
  }
  out.close();
  std::printf("Saved FITQ-128 GGUF to '%s' (%.2f GiB)\n", out_path.c_str(), (data_start + written_off) / 1073741824.0);
  return 0;
}

int query_gpu_temp_c(const std::string& pci_bus_id, int device) {
  std::string id;
  for (char ch : pci_bus_id) {
    if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F') || ch == ':' || ch == '.') {
      id.push_back(ch);
    }
  }
  if (id.empty()) id = std::to_string(std::max(0, device));
  std::string cmd = "nvidia-smi -i " + id + " --query-gpu=temperature.gpu --format=csv,noheader,nounits";
#if defined(_WIN32)
  FILE* fp = _popen(cmd.c_str(), "r");
#else
  FILE* fp = popen(cmd.c_str(), "r");
#endif
  if (!fp) return -1;
  char buf[64] = {};
  int temp = -1;
  if (std::fgets(buf, sizeof(buf), fp)) {
    char* endp = nullptr;
    long v = std::strtol(buf, &endp, 10);
    if (endp != buf && v > 0 && v < 150) temp = static_cast<int>(v);
  }
#if defined(_WIN32)
  _pclose(fp);
#else
  pclose(fp);
#endif
  return temp;
}

void cooldown_gpu(const std::string& pci_bus_id, int device, int target_temp_c, int min_sec, const char* tag) {
  if (target_temp_c <= 0 && min_sec <= 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  if (min_sec > 0) {
    std::this_thread::sleep_for(std::chrono::seconds(min_sec));
  }
  int temp = (target_temp_c > 0) ? query_gpu_temp_c(pci_bus_id, device) : -1;
  constexpr int kMaxWaitSec = 90;
  while (target_temp_c > 0 && temp > target_temp_c) {
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (elapsed >= kMaxWaitSec) break;
    std::this_thread::sleep_for(std::chrono::seconds(1));
    temp = query_gpu_temp_c(pci_bus_id, device);
  }
  const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[COOLDOWN] %s (dev=%d pci=%s): temp=%dC (target<=%dC, waited=%.1fs)\n",
              tag, device, pci_bus_id.empty() ? "idx" : pci_bus_id.c_str(), temp, target_temp_c, waited);
}

int cmd_vision_check(int argc, char** argv) {
  std::string mmproj_path;
  std::string image_path;
  std::string dump_path;
  int device = 0;
  bool allow_remote_images = false;
  axd::vision::VisionOffloadMode vmode = axd::vision::VisionOffloadMode::Auto;
  int explicit_vram_layers = -1;
  int vision_tokens = 0;
  int reps = 1;

  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--image") image_path = std::string(next());
    else if (a == "--dump-f32") dump_path = std::string(next());
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--reps") reps = std::max(1, std::stoi(std::string(next())));
    else if (a == "--allow-remote-images") allow_remote_images = true;
    else if (a == "--vision-mode") vmode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") explicit_vram_layers = std::stoi(std::string(next()));
    else if (a == "--vision-tokens") vision_tokens = std::stoi(std::string(next()));
    else vx::fail("axd vision-check: unknown argument '{}'", a);
  }
  if (mmproj_path.empty()) vx::fail("axd vision-check: --mmproj <vision.gguf> is required");
  if (image_path.empty()) vx::fail("axd vision-check: --image <path> is required");

  const auto tl0 = std::chrono::steady_clock::now();
  auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
  axd::vision::VisionEncoderConfig vcfg;
  vcfg.device = device;
  vcfg.offload_mode = vmode;
  vcfg.explicit_vram_layers = explicit_vram_layers;
  vcfg.max_soft_tokens = vision_tokens;
  axd::vision::VisionEncoder venc(vmf, vcfg);
  const auto tl1 = std::chrono::steady_clock::now();
  std::printf("%s (loaded in %.2f s)\n", venc.format_summary().c_str(),
              std::chrono::duration<double>(tl1 - tl0).count());

  const auto rgb = axd::vision::load_image_from_source(image_path, true, allow_remote_images);
  axd::vision::VisionEncodeResult res;
  for (int r = 0; r < reps; ++r) res = venc.encode_rgb(rgb);
  double sum = 0.0, sq = 0.0;
  float mn = 1e30f, mx = -1e30f;
  for (float v : res.embeds_f32) {
    sum += v;
    sq += static_cast<double>(v) * v;
    mn = std::min(mn, v);
    mx = std::max(mx, v);
  }
  const double n = static_cast<double>(std::max<size_t>(1, res.embeds_f32.size()));
  std::printf("[VISION-CHECK] src=%s (%dx%d) -> grid=(1,%d,%d) patches=%d merged=%d dim=%d | pre=%.2f ms, enc=%.2f ms | mean=%.6f rms=%.6f min=%.4f max=%.4f\n",
              image_path.c_str(), rgb.width, rgb.height, res.grid_h, res.grid_w,
              res.num_patches, res.num_merged_tokens, res.text_hidden_size,
              res.preprocess_ms, res.encode_ms, sum / n, std::sqrt(sq / n), mn, mx);
  std::printf("[VISION-CHECK] tok0[0..7]:");
  for (int i = 0; i < std::min(8, static_cast<int>(res.embeds_f32.size())); ++i) {
    std::printf(" %.5f", res.embeds_f32[static_cast<size_t>(i)]);
  }
  std::printf("\n");

  if (!dump_path.empty()) {
    std::ofstream out(vx::platform::utf8_path(dump_path), std::ios::binary);
    if (!out) vx::fail("axd vision-check: cannot open '{}' for writing", dump_path);
    int32_t hdr[4] = {res.grid_h, res.grid_w, res.num_merged_tokens, res.text_hidden_size};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(res.embeds_f32.data()),
              static_cast<std::streamsize>(res.embeds_f32.size() * sizeof(float)));
    std::printf("[VISION-CHECK] Dumped %zu floats to %s\n", res.embeds_f32.size(), dump_path.c_str());
  }
  return 0;
}

inline bool has_companion_drafter_path(std::string_view drafter_arg) {
  return !drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none";
}

inline bool should_load_companion_drafter(std::string_view drafter_arg, int spec_m) {
  return has_companion_drafter_path(drafter_arg) && spec_m != 1;
}

int cmd_run(int argc, char** argv) {
  std::string model_path;
  if (const char* em = getenv_axd_vxd("AXD_MODEL", "VXD_MODEL")) model_path = em;
  std::string drafter_arg = "suffix";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
  std::vector<std::string> image_paths;
  std::string prompt_text = "Write a fast binary search function in C++:";
  std::vector<std::string> prompt_files;
  std::vector<int> prefill_only_lens;
  std::vector<float> temps;
  int max_tokens = 128;
  int max_ctx = 4096;
  bool auto_ctx = false;
  if (const char* ec = getenv_axd_vxd("AXD_CTX", "VXD_CTX")) {
    max_ctx = axd::cli::parse_ctx_flag(ec, "AXD_CTX", auto_ctx);
  }
  int device = 0;
  std::vector<int> devices_list;
  bool devices_auto = false;
  axd::plan::ParallelPref parallel_pref = axd::plan::ParallelPref::Auto;
  axd::plan::TpLinkMode tp_link_mode = axd::plan::TpLinkMode::Auto;
  std::vector<float> tensor_split;
  bool tensor_split_auto = true;
  std::vector<std::string> lora_specs;
  bool allow_remote_images = false;
  int threads = 0;
  int spec_m = 0;  // 0 = auto (32 on 3-Way Offload for Wide SpecTree, 16 on Full-VRAM!)
  int reps = 1;
  int cooldown_temp = 0;
  int cooldown_sec = 0;
  double geglu_skip = 0.0;
  double dma_ratio = -1.0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  float relax_r = 0.0f;        // Default 100% strict lossless
  float relax_r_prose = 0.0f;  // Default 100% strict lossless
  bool no_relax = false;
  bool explicit_relax_prose = false;
  bool kv_q8 = true;
  bool kv_fp4 = false;
  int chat_mode = -1;  // -1 = auto (ON for MuseGlimmer & Gemma4 instruct), 0 = raw prompt, 1 = wrap chat template
  std::string reasoning_effort = "auto";  // MuseGlimmer default: `auto` (to=user for structured/code/JSON, to=self low for prose/Q&A)
  if (const char* env_re = getenv_axd_vxd("AXD_REASONING_EFFORT", "VXD_REASONING_EFFORT")) {
    reasoning_effort = env_re;
  } else if (const char* env_th = getenv_axd_vxd("AXD_CHAT_THINK", "VXD_CHAT_THINK")) {
    reasoning_effort = (std::atoi(env_th) != 0) ? "low" : "none";
  }
  bool cli_positional_model_seen = false;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: axd run [<model.fitq|model.gguf|dir|hf:org/repo>] [--model <path>] [--drafter <path|suffix|none>] [--no-drafter]\n"
          "               [--mmproj <vision.gguf>] [--no-vision] [--vision-mode auto|vram|hybrid|stream] [--vision-tokens 280]\n"
          "               [--image <img.png>] [--allow-remote-images] [--prompt \"...\" | --prompt-file <sparkdash.json>]\n"
          "               [--chat|--no-chat] [--reasoning-effort auto|low|medium|high|xhigh|none]\n"
          "               [--max-tokens 128] [--ctx auto|4096] [--temp 0.0] [--spec-m auto|16|32] [--reps 1]\n"
          "               [--kv-q8|--kv-f16|--kv-fp4|--kv-mode auto|fp16|int8|fp4] [--lora <adapter.gguf>[:scale]]\n"
          "               [--device 0 | --devices 0,1 [--tensor-split auto|75,25]] [--vram-margin-mb 640]\n");
      return 0;
    }
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); explicit_drafter = true; no_drafter = (drafter_arg == "none"); }
    else if (a == "--no-drafter") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    else if (a == "--mmproj") { mmproj_path = std::string(next()); explicit_mmproj = true; no_vision = mmproj_path.empty(); }
    else if (a == "--no-vision") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = axd::cli::parse_int_flag(next(), "--vision-vram-layers", -1, 256);
    else if (a == "--vision-tokens") vision_tokens = axd::cli::parse_int_flag(next(), "--vision-tokens", 0, 16384);
    else if (a == "--image") image_paths.push_back(std::string(next()));
    else if (a == "--prompt") prompt_text = std::string(next());
    else if (a == "--prompt-file") prompt_files.push_back(std::string(next()));
    else if (a == "--max-tokens") max_tokens = axd::cli::parse_int_flag(next(), "--max-tokens", 1, 1048576);
    else if (a == "--ctx") max_ctx = axd::cli::parse_ctx_flag(next(), "--ctx", auto_ctx);
    else if (a == "--device") { device = axd::cli::parse_int_flag(next(), "--device", 0, 64); devices_list.clear(); devices_auto = false; }
    else if (a == "--devices") parse_devices_arg(next(), devices_list, devices_auto);
    else if (a == "--parallel") parallel_pref = axd::plan::parse_parallel_pref(next());
    else if (a == "--tp-link") tp_link_mode = axd::plan::parse_tp_link_mode(next());
    else if (a == "--tensor-split" || a == "--gpu-share") tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--allow-remote-images") allow_remote_images = true;
    else if (a == "--threads") threads = axd::cli::parse_int_flag(next(), "--threads", 0, 1024);
    else if (a == "--prefill-only") prefill_only_lens.push_back(axd::cli::parse_int_flag(next(), "--prefill-only", 1, 4194304));
    else if (a == "--spec-m") {
      const std::string_view sv = next();
      spec_m = (sv == "auto") ? 0 : axd::cli::parse_int_flag(sv, "--spec-m", 0, 32);
    }
    else if (a == "--reps") reps = axd::cli::parse_int_flag(next(), "--reps", 1, 10000);
    else if (a == "--cooldown-temp") cooldown_temp = axd::cli::parse_int_flag(next(), "--cooldown-temp", 0, 120);
    else if (a == "--cooldown-sec") cooldown_sec = axd::cli::parse_int_flag(next(), "--cooldown-sec", 0, 3600);
    else if (a == "--temp") temps.push_back(axd::cli::parse_float_flag(next(), "--temp", 0.0f, 5.0f));
    else if (a == "--relax") { relax_r = axd::cli::parse_float_flag(next(), "--relax", 0.0f, 10.0f); no_relax = (relax_r <= 0.0f); }
    else if (a == "--relax-prose") { relax_r_prose = axd::cli::parse_float_flag(next(), "--relax-prose", 0.0f, 10.0f); explicit_relax_prose = true; }
    else if (a == "--no-relax") { no_relax = true; relax_r = 0.0f; relax_r_prose = 0.0f; }
    else if (a == "--geglu-skip") geglu_skip = static_cast<double>(axd::cli::parse_float_flag(next(), "--geglu-skip", 0.0f, 0.99f));
    else if (a == "--dma-ratio") dma_ratio = static_cast<double>(axd::cli::parse_float_flag(next(), "--dma-ratio", -1.0f, 1.0f));
    else if (a == "--wddm-margin-mib" || a == "--vram-margin-mb") {
      vram_margin_bytes = axd::cli::parse_u64_flag(next(), a, 0, 1048576) * 1024ull * 1024ull;
    }
    else if (a == "--kv-q8") { kv_q8 = true; kv_fp4 = false; }
    else if (a == "--kv-f16") { kv_q8 = false; kv_fp4 = false; }
    else if (a == "--kv-fp4") { kv_q8 = true; kv_fp4 = true; }
    else if (a == "--kv-mode") apply_kv_mode_str(next(), kv_q8, kv_fp4);
    else if (a == "--chat") chat_mode = 1;
    else if (a == "--no-chat") chat_mode = 0;
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) { model_path = std::string(a); cli_positional_model_seen = true; }
    else {
      static const std::vector<std::string_view> kRunFlags = {
          "--model", "--drafter", "--no-drafter", "--mmproj", "--no-vision", "--vision-mode",
          "--vision-vram-layers", "--vision-tokens", "--image", "--prompt", "--prompt-file",
          "--max-tokens", "--ctx", "--device", "--devices", "--parallel", "--tp-link", "--tensor-split", "--gpu-share",
          "--lora", "--allow-remote-images", "--threads", "--prefill-only", "--spec-m", "--reps",
          "--cooldown-temp", "--cooldown-sec", "--temp", "--relax", "--relax-prose", "--no-relax",
          "--geglu-skip", "--dma-ratio", "--wddm-margin-mib", "--vram-margin-mb", "--kv-q8",
          "--kv-f16", "--kv-fp4", "--kv-mode", "--chat", "--no-chat", "--reasoning-effort", "--help"};
      fail_unknown_flag("axd run", a, kRunFlags);
    }
  }
  (void)tensor_split_auto;
  if (const char* nr = getenv_axd_vxd("AXD_NO_RELAX", "VXD_NO_RELAX"); nr && std::atoi(nr) != 0) {
    no_relax = true;
    relax_r = 0.0f;
    relax_r_prose = 0.0f;
  }
  if (no_relax) {
    relax_r = 0.0f;
    relax_r_prose = 0.0f;
  } else if (!explicit_relax_prose && relax_r <= 0.0f) {
    relax_r_prose = 0.0f;
  }
  if (model_path.empty()) vx::fail("axd run: specify a model path, directory, or hf:org/repo (or --model <path>)");
  if (!auto_ctx && max_ctx < 128) vx::fail("axd run: --ctx must be >= 128");
  if (max_tokens < 1) vx::fail("axd run: --max-tokens must be >= 1");
  if (spec_m < 0 || spec_m > 32) vx::fail("axd run: --spec-m must be 0 (auto) or in [1, 32]");
  if (device < 0) vx::fail("axd run: --device must be >= 0");
  validate_tensor_split_for_devices(devices_list, tensor_split, devices_auto);
  if (temps.empty()) temps.push_back(0.0f);
  int max_pf_len = 0;
  for (int pf_len : prefill_only_lens) {
    if (pf_len > 0) max_pf_len = std::max(max_pf_len, pf_len);
  }

  std::vector<LoadedPrompt> cases;
  if (!prompt_files.empty()) {
    for (const auto& pf : prompt_files) cases.push_back(load_prompt_case(pf));
  } else {
    cases.push_back(LoadedPrompt{"inline", prompt_text, ""});
  }

  if (!devices_list.empty()) device = devices_list[0];
  vx::probe::Options po;
  if (!devices_auto) {
    po.devices = devices_list.empty() ? std::vector<int>{device} : devices_list;
  }
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  auto hw = axd::plan::envelope_from_probe(pr, device);
  std::vector<uint64_t> dev_vram_free;
  for (int d : devices_list) {
    dev_vram_free.push_back(axd::plan::envelope_from_probe(pr, d).vram_free_bytes);
  }
  uint64_t avail_vram_for_bundle = hw.vram_free_bytes;
  if (dev_vram_free.size() > 1) {
    avail_vram_for_bundle = 0;
    for (uint64_t v : dev_vram_free) avail_vram_for_bundle += v;
  }
  const bool disable_drafter = axd::cli::is_drafter_disabled_by_cli(no_drafter, spec_m);
  (void)resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, disable_drafter,
                                mmproj_path, explicit_mmproj, no_vision, avail_vram_for_bundle);
  std::string gpu_pci_id;
  for (const auto& g : pr.gpus) {
    if (g.index == device) {
      gpu_pci_id = g.pci_bus_id;
      break;
    }
  }

  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = vx::fitq::FitqFile::is_fitq_path(model_fs_path);

  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    if (fitq1_weights->tokenizer_json_path.empty()) {
      vx::fail("axd run: missing companion tokenizer.json for FITQ 1.0 model '{}'", model_path);
    }
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  axd::tok::Tokenizer tok(std::move(vocab_cfg));

  const bool use_chat = (chat_mode == 1) ||
                        (chat_mode == -1 && (model_spec.family == axd::model::Family::Gemma4 ||
                                             model_spec.family == axd::model::Family::Gemma3 ||
                                             model_spec.family == axd::model::Family::Gemma2 ||
                                             model_spec.family == axd::model::Family::MuseGlimmer ||
                                             model_spec.family == axd::model::Family::Qwen ||
                                             model_spec.family == axd::model::Family::Llama ||
                                             model_spec.family == axd::model::Family::Mistral ||
                                             model_spec.family == axd::model::Family::Phi ||
                                             model_spec.family == axd::model::Family::DeepSeek ||
                                             model_spec.chat_template_hint != axd::model::ChatTemplateKind::Auto));

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  bool use_dflash = false;

  uint64_t drafter_vram_reserve = 0;
  const bool has_drafter_path = has_companion_drafter_path(drafter_arg);
  const bool use_companion = should_load_companion_drafter(drafter_arg, spec_m);
  if (has_drafter_path && !use_companion) {
    std::printf("[DRAFTER] --spec-m 1 disables speculative decoding; skipping drafter '%s'\n", drafter_arg.c_str());
  }
  if (use_companion) {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(
        vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, 1);
    } else {
      const auto d_bound = axd::model::bind_dense_gguf(*draft_mf);
      if (d_bound.spec.n_vocab != model_spec.n_vocab) {
        vx::fail("companion drafter n_vocab ({}) != target n_vocab ({})",
                 d_bound.spec.n_vocab, model_spec.n_vocab);
      }
      drafter_vram_reserve = d_bound.spec.total_model_bytes() + 264ull * 1024 * 1024;
      draft_rw = std::make_unique<axd::ref::RawDenseWeights>(
          axd::ref::load_raw_weights_from_gguf(*draft_mf, d_bound));
    }
  }

  const uint64_t vision_vram_reserve =
      compute_vision_vram_reserve(mmproj_path, vision_mode, model_spec.family);

  if (max_pf_len > 0 && model_spec.ctx_train > 0 && max_pf_len > model_spec.ctx_train) {
    vx::fail("axd run: --prefill-only {} exceeds model ctx_train ({})",
             max_pf_len, model_spec.ctx_train);
  }
  // Pure `--prefill-only` resets KV before each measurement rep (zero decode tokens needed), so never
  // inflate `max_pf_len` past `ctx_train`; only add +64 decode headroom when prompts also run and ctx_train allows.
  int min_prefill_ctx = max_pf_len;
  if (max_pf_len > 0 && !prompt_files.empty()) {
    const int with_headroom = max_pf_len + 64;
    min_prefill_ctx = (model_spec.ctx_train > 0) ? std::min(with_headroom, model_spec.ctx_train) : with_headroom;
  }
  if (!auto_ctx && min_prefill_ctx > max_ctx) max_ctx = min_prefill_ctx;

  bool resolved_tp_nvlink = false;
  bool resolved_tp_p2p = false;
  int resolved_tp_world = 1;
  bool devices_already_resolved = false;
  if (auto_ctx) {
    axd::plan::PlanOptions auto_po;
    auto_po.spec_window_m = (drafter_arg == "none") ? 1 : ((spec_m > 0) ? spec_m : 16);
    auto_po.kv_fp8_or_q8 = kv_q8;
    auto_po.kv_fp4 = kv_fp4;
    auto_po.parallel_pref = parallel_pref;
    auto_po.tp_link_mode = tp_link_mode;
    auto_po.devices = devices_list;
    auto_po.device_vram_free_bytes = dev_vram_free;
    auto_po.tensor_split = tensor_split;
    auto_po.vision_vram_bytes = vision_vram_reserve;
    auto_po.wddm_margin_bytes = vram_margin_bytes;
    auto_po.cpu_geglu_skip_ratio = geglu_skip;
    auto_po.dma_share_override = dma_ratio;
    auto drafter_for_ctx = [&](int cand_ctx) -> uint64_t {
      if (use_dflash && draft_mf) return axd::spec::estimate_dflash_vram_bytes(*draft_mf, cand_ctx, 1);
      return drafter_vram_reserve;
    };
    if (devices_auto) {
      resolve_auto_devices_and_context(
          model_spec, pr, auto_po, parallel_pref, tp_link_mode, drafter_for_ctx, use_dflash,
          std::max(32768, min_prefill_ctx), devices_list, device, resolved_tp_nvlink, max_ctx, &resolved_tp_world, &resolved_tp_p2p);
      devices_already_resolved = true;
      hw = axd::plan::envelope_from_probe(pr, device);
      gpu_pci_id.clear();
      for (const auto& g : pr.gpus) {
        if (g.index == device) { gpu_pci_id = g.pci_bus_id; break; }
      }
      auto_po.devices = devices_list;
      auto_po.device_vram_free_bytes.clear();
      for (int d : devices_list) {
        auto_po.device_vram_free_bytes.push_back(axd::plan::envelope_from_probe(pr, d).vram_free_bytes);
      }
      auto_po.tp_world = resolved_tp_world;
      auto_po.tp_nvlink = resolved_tp_nvlink;
      auto_po.tp_p2p = resolved_tp_p2p;
      auto_po.tp_keep_full_head_on_rank0 =
          (resolved_tp_world == 2 && use_dflash);
    } else {
      if (devices_list.size() == 2 && parallel_pref != axd::plan::ParallelPref::Pipeline && tensor_split.empty()) {
        auto_po.tp_nvlink = vx::probe::all_pairs_nvlink(devices_list);
        auto_po.tp_p2p = auto_po.tp_nvlink || vx::probe::all_pairs_p2p(devices_list);
        auto_po.tp_keep_full_head_on_rank0 = use_dflash;
      }
      max_ctx = axd::plan::recommend_auto_context_length(
          model_spec, hw, auto_po, drafter_for_ctx, std::max(32768, min_prefill_ctx));
    }
    if (min_prefill_ctx > max_ctx) {
      axd::plan::PlanOptions pf_po = auto_po;
      pf_po.max_context = min_prefill_ctx;
      pf_po.drafter_vram_bytes = drafter_for_ctx(min_prefill_ctx);
      const auto pf_sp = axd::plan::build_split_plan(model_spec, hw, pf_po);
      bool per_gpu_over = false;
      for (size_t g = 0; g < pf_sp.per_gpu_vram_used_bytes.size(); ++g) {
        if (pf_sp.per_gpu_vram_used_bytes[g] > pf_sp.per_gpu_vram_budget_bytes[g]) per_gpu_over = true;
      }
      if (pf_sp.total_vram_used_bytes > pf_sp.usable_vram_budget || per_gpu_over) {
        vx::fail("axd run: --prefill-only requires context >= {} tokens, exceeding usable VRAM budget (auto-selected ctx={})",
                 min_prefill_ctx, max_ctx);
      }
      max_ctx = min_prefill_ctx;
    }
    if (use_dflash && draft_mf) {
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, 1);
    }
    std::printf("[CTX] Auto-selected --ctx %d for %s (kv=%s)\n",
                max_ctx, hw.gpu_name.c_str(), kv_fp4 ? "fp4" : (kv_q8 ? "int8" : "fp16"));
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = (drafter_arg == "none") ? 1 : ((spec_m > 0) ? spec_m : 16);
  popts.kv_fp8_or_q8 = kv_q8;
  popts.kv_fp4 = kv_fp4;
  popts.parallel_pref = parallel_pref;
  popts.tp_link_mode = tp_link_mode;
  popts.tensor_split = tensor_split;
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  popts.cpu_geglu_skip_ratio = geglu_skip;
  popts.dma_share_override = dma_ratio;
  if (devices_auto && !devices_already_resolved) {
    resolve_auto_devices(model_spec, pr, popts, parallel_pref, tp_link_mode,
                         drafter_vram_reserve, use_dflash, devices_list, device,
                         resolved_tp_nvlink, &resolved_tp_world, &resolved_tp_p2p);
    hw = axd::plan::envelope_from_probe(pr, device);
    gpu_pci_id.clear();
    for (const auto& g : pr.gpus) {
      if (g.index == device) { gpu_pci_id = g.pci_bus_id; break; }
    }
  }
  if (devices_auto) popts.tp_world = resolved_tp_world;
  axd::plan::validate_parallel_devices(parallel_pref, devices_list, "axd run");
  if (!devices_auto && devices_list.size() == 2 && parallel_pref != axd::plan::ParallelPref::Pipeline) {
    resolved_tp_nvlink = vx::probe::all_pairs_nvlink(devices_list);
    resolved_tp_p2p = resolved_tp_nvlink || vx::probe::all_pairs_p2p(devices_list);
  }
  popts.devices = devices_list;
  popts.device_vram_free_bytes.clear();
  for (int d : devices_list) {
    popts.device_vram_free_bytes.push_back(axd::plan::envelope_from_probe(pr, d).vram_free_bytes);
  }
  popts.tp_nvlink = resolved_tp_nvlink;
  popts.tp_p2p = resolved_tp_p2p;
  popts.tp_keep_full_head_on_rank0 = (devices_list.size() == 2 && parallel_pref != axd::plan::ParallelPref::Pipeline && use_dflash);
  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);
  const bool auto_wide_spec = (drafter_arg != "none") && (spec_m <= 0) &&
                              ((splan.host_pinned_dma_bytes + splan.host_avx2_ram_bytes) > 0);
  int eff_spec_m = (drafter_arg == "none") ? 1 : (auto_wide_spec ? 32 : ((spec_m > 0) ? spec_m : 16));
  if (auto_wide_spec) {
    popts.spec_window_m = eff_spec_m;
    splan = axd::plan::build_split_plan(model_spec, hw, popts);
  }
  const std::string plan_txt = axd::plan::format_split_plan(model_spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);
  if ((use_dflash || use_companion) && splan.drafter_vram_bytes == 0) {
    std::printf("[DRAFTER] Insufficient VRAM for '%s' at --ctx %d; falling back to suffix drafter\n",
                drafter_arg.c_str(), max_ctx);
    use_dflash = false;
    draft_mf.reset();
    draft_rw.reset();
    drafter_vram_reserve = 0;
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices_list;
  ecfg.parallel_pref = parallel_pref;
  ecfg.tp_link_mode = tp_link_mode;
  ecfg.tp_keep_full_head_on_rank0 = popts.tp_keep_full_head_on_rank0;
  ecfg.max_context = max_ctx;
  ecfg.kv_fp4 = kv_fp4;
  ecfg.cpu_threads = threads;
  ecfg.lora_adapters = load_lora_specs(lora_specs, model_spec);
  ecfg.reserved_vram_after_engine = drafter_vram_reserve + vision_vram_reserve;
  if (const char* ef = getenv_axd_vxd("AXD_EXACT_FP32", "VXD_EXACT_FP32"); ef && std::atoi(ef) != 0) {
    ecfg.exact_fp32_fitq = true;
  }
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng_ptr;
  if (is_fitq1_model) {
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  auto& target_eng = *target_eng_ptr;
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready in %.2f s (max_batch=%d, pf_pinned=%d/%d, i8_unpacked=%d/%d",
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              target_eng.stats().max_batch,
              target_eng.stats().pf_pinned_layers, model_spec.n_layer,
              target_eng.stats().unpacked_i8_layers, model_spec.n_layer);
  if (target_eng.tp_world() > 1) {
    std::printf(", tp=%d[%s]", target_eng.tp_world(), target_eng.tp_link_label().c_str());
  }
  std::printf(")\n");

  if (!prefill_only_lens.empty()) {
    const int warm_len = std::max(1, std::min(256, max_ctx));
    std::vector<int32_t> warm(static_cast<size_t>(warm_len), 101);
    (void)target_eng.prefill(warm, nullptr);
    for (int pf_len : prefill_only_lens) {
      if (pf_len <= 0) continue;
      if (pf_len > max_ctx) {
        vx::fail("axd run: --prefill-only {} exceeds active --ctx {}", pf_len, max_ctx);
      }
      std::vector<int32_t> pf_toks(static_cast<size_t>(pf_len));
      for (int i = 0; i < pf_len; ++i) pf_toks[static_cast<size_t>(i)] = 100 + (i % 2048);
      double best_ms = 1e30;
      for (int r = 0; r < reps; ++r) {
        cooldown_gpu(gpu_pci_id, device, cooldown_temp, cooldown_sec, "prefill");
        target_eng.reset_kv();
        const auto t0 = std::chrono::steady_clock::now();
        (void)target_eng.prefill(pf_toks, nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best_ms = std::min(best_ms, ms);
      }
      std::printf("[PREFILL] tokens=%d best_of_%d_ms=%.2f tok_s=%.1f\n",
                  pf_len, reps, best_ms, pf_len * 1000.0 / best_ms);
    }
    if (prompt_files.empty()) return 0;
  }

  if (use_dflash && draft_mf) {
    dflash_eng = maybe_create_dflash_drafter(
        "axd run", parallel_pref, draft_mf, target_eng, device, max_ctx, 1,
        drafter_vram_reserve, use_dflash, &eff_spec_m);
  } else if (use_companion && draft_rw) {
    const auto dplan = build_companion_drafter_plan(
        draft_rw->spec, hw, splan, max_ctx, kv_q8, vram_margin_bytes);
    const auto decfg = make_companion_drafter_config(ecfg, device, vision_vram_reserve);
    draft_eng = std::make_unique<axd::engine::HybridDenseEngine>(*draft_rw, dplan, decfg);
    draft_rw.reset();
    draft_mf.reset();
  }

  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
  if (!mmproj_path.empty()) {
    const auto tv0 = std::chrono::steady_clock::now();
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = device;
    vcfg.offload_mode = vision_mode;
    vcfg.explicit_vram_layers = vision_vram_layers;
    vcfg.vram_margin_bytes = vram_margin_bytes;
    vcfg.max_soft_tokens = vision_tokens;
    if (target_eng.spec().family == axd::model::Family::Gemma4) {
      vcfg.max_soft_tokens_cap = target_eng.stats().max_batch;
    }
    vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
    if (vision_eng->spec().text_hidden_size != target_eng.spec().n_embd) {
      vx::fail("vision mmproj text_hidden_size ({}) != target n_embd ({})",
               vision_eng->spec().text_hidden_size, target_eng.spec().n_embd);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    std::printf("%s (%.2f s)\n", vision_eng->format_summary().c_str(),
                std::chrono::duration<double>(tv1 - tv0).count());
  }
  if (!image_paths.empty() && !vision_eng) {
    vx::fail("axd run: --image requires --mmproj <vision.gguf>");
  }

  std::vector<axd::vision::VisionEncodeResult> cli_encoded_images;
  if (vision_eng && !image_paths.empty()) {
    cli_encoded_images.reserve(image_paths.size());
    for (const auto& ip : image_paths) {
      const auto rgb = axd::vision::load_image_from_source(ip, true, allow_remote_images);
      auto er = vision_eng->encode_rgb(rgb);
      std::printf("[VISION] Encoded '%s' (%dx%d -> grid %dx%d, %d tokens, pre=%.1f ms, enc=%.1f ms)\n",
                  ip.c_str(), rgb.width, rgb.height, er.grid_h, er.grid_w, er.num_merged_tokens,
                  er.preprocess_ms, er.encode_ms);
      cli_encoded_images.push_back(std::move(er));
    }
  }

  int32_t muse_start_id = -1, muse_eom_id = -1, muse_msg_id = -1;
  axd::server::Gemma4ControlTokens g4_ctrl;
  if (model_spec.family == axd::model::Family::MuseGlimmer) {
    muse_start_id = tok.find_token_id("<|start|>");
    muse_eom_id = tok.find_token_id("<|eom|>");
    muse_msg_id = tok.find_token_id("<|message|>");
  } else if (model_spec.family == axd::model::Family::Gemma4) {
    g4_ctrl.channel_open_id = tok.find_token_id("<|channel>");
    g4_ctrl.channel_close_id = tok.find_token_id("<channel|>");
    g4_ctrl.tool_call_open_id = tok.find_token_id("<|tool_call>");
    g4_ctrl.tool_call_close_id = tok.find_token_id("<tool_call|>");
    g4_ctrl.tool_resp_open_id = tok.find_token_id("<|tool_response>");
    g4_ctrl.tool_resp_close_id = tok.find_token_id("<tool_response|>");
    g4_ctrl.quote_escape_id = tok.find_token_id("<|\"|>");
  }
  std::vector<int32_t> extra_eos = axd::server::collect_model_extra_eos(model_spec, tok);
  std::vector<int32_t> all_end_toks = extra_eos;
  if (tok.eos_id() >= 0 && std::find(all_end_toks.begin(), all_end_toks.end(), tok.eos_id()) == all_end_toks.end()) {
    all_end_toks.push_back(tok.eos_id());
  }

  std::shared_ptr<const axd::spec::VocabByteTrie> vocab_trie;

  for (float temp : temps) {
    for (const auto& c : cases) {
      std::string formatted = c.text;
      std::string route_tag = "raw";
      axd::server::MuseInitialChannel muse_init_chan = axd::server::MuseInitialChannel::User;
      if (use_chat) {
        const bool already_wrapped =
            (formatted.find("<|start|>") != std::string::npos) ||
            (formatted.find("<|turn>") != std::string::npos) ||
            (formatted.find("<start_of_turn>") != std::string::npos) ||
            (formatted.find("<|im_start|>") != std::string::npos) ||
            (formatted.find("<|start_header_id|>") != std::string::npos) ||
            (formatted.find("[INST]") != std::string::npos) ||
            (formatted.find("<|user|>") != std::string::npos) ||
            (formatted.find("<\xef\xbd\x9c" "User\xef\xbd\x9c>") != std::string::npos) ||
            (formatted.find("[|user|]") != std::string::npos);
        if (!already_wrapped) {
          std::string user_body = formatted;
          if (!cli_encoded_images.empty()) {
            std::string prefix;
            for (size_t k = 0; k < cli_encoded_images.size(); ++k) {
              prefix += axd::server::kImagePlaceholderSentinel;
            }
            user_body = prefix + user_body;
          }
          axd::server::ChatMessage um;
          um.role = "user";
          um.content = user_body;
          um.images = image_paths;
          std::vector<axd::server::ChatMessage> msgs = {std::move(um)};

          const bool has_schema = !c.json_schema.empty();
          bool think_on = false;
          if (model_spec.family == axd::model::Family::MuseGlimmer) {
            if (has_schema || reasoning_effort == "none" || reasoning_effort == "off") {
              think_on = false;
            } else if (reasoning_effort == "auto") {
              think_on = axd::server::should_use_muse_thinking_auto(msgs, has_schema);
            } else {
              think_on = true;
            }
            route_tag = think_on ? "to=self" : "to=user";
          } else {
            think_on = (!has_schema && reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
            route_tag = axd::model::family_name(model_spec.family);
          }
          axd::server::ChatFormatOptions fopts;
          fopts.enable_thinking = think_on;
          fopts.reasoning_effort = reasoning_effort;
          fopts.response_schema_json = c.json_schema;
          fopts.template_hint = model_spec.chat_template_hint;
          formatted = axd::server::format_chat_messages(model_spec.family, msgs, fopts, &muse_init_chan);
        }
      } else if (!cli_encoded_images.empty()) {
        const std::string_view raw_ph = (model_spec.family == axd::model::Family::Gemma4) ? "<|image|>" : "<|patch|>";
        if (formatted.find(raw_ph) == std::string::npos) {
          std::string prefix;
          for (size_t k = 0; k < cli_encoded_images.size(); ++k) prefix.append(raw_ph);
          formatted = prefix + formatted;
        }
      }

      auto prompt_ids = tok.encode(formatted);
      std::vector<axd::engine::MultimodalEmbedSpan> mm_spans;
      if (vision_eng && !cli_encoded_images.empty()) {
        std::vector<int32_t> expanded_ids;
        axd::server::expand_vision_placeholders(prompt_ids, cli_encoded_images, vision_eng->spec(),
                                                expanded_ids, mm_spans);
        prompt_ids = std::move(expanded_ids);
      }
      const int avail_gen = max_ctx - static_cast<int>(prompt_ids.size()) - 16;
      if (avail_gen < 1) {
        vx::fail("axd run: prompt length ({} tokens) exceeds --ctx {}", prompt_ids.size(), max_ctx);
      }
      const int eff_max_tokens = std::min(max_tokens, avail_gen);

      std::unique_ptr<axd::spec::JsonSchemaGrammar> grammar;
      if (!c.json_schema.empty()) {
        if (!vocab_trie) vocab_trie = axd::spec::VocabByteTrie::build(tok);
        grammar = std::make_unique<axd::spec::JsonSchemaGrammar>(c.json_schema, vocab_trie, all_end_toks);
      }

      axd::spec::SpecConfig scfg;
      scfg.window_size = eff_spec_m;
      scfg.temperature = temp;
      const bool active_relax = (!no_relax) && (temp <= 0.0f) && (!grammar) && (eff_spec_m > 1) && (drafter_arg != "none") && (relax_r > 0.0f || relax_r_prose > 0.0f);
      scfg.relax_r = active_relax ? relax_r : 0.0f;
      scfg.relax_r_prose = active_relax ? relax_r_prose : 0.0f;
      scfg.adaptive_relax = true;
      scfg.extra_eos_ids = extra_eos;
      scfg.grammar = grammar.get();
      scfg.tokenizer = &tok;
      scfg.mm_spans = mm_spans;

      if (reps > 1) {
        scfg.seed = 999;
        (void)axd::spec::generate_speculative(
            target_eng, draft_eng.get(), prompt_ids, std::min(16, eff_max_tokens), tok.eos_id(), scfg, dflash_eng.get());
      }

      axd::spec::SpecResult best_res;
      double best_tps = -1.0;
      for (int r = 0; r < reps; ++r) {
        cooldown_gpu(gpu_pci_id, device, cooldown_temp, cooldown_sec, c.label.c_str());
        scfg.seed = 42 + static_cast<uint64_t>(r);
        auto res = axd::spec::generate_speculative(
            target_eng, draft_eng.get(), prompt_ids, eff_max_tokens, tok.eos_id(), scfg, dflash_eng.get());
        if (res.tok_per_sec() > best_tps) {
          best_tps = res.tok_per_sec();
          best_res = std::move(res);
        }
      }

      std::string decoded;
      std::string decoded_thinking;
      if (model_spec.family == axd::model::Family::MuseGlimmer && use_chat && !grammar) {
        axd::server::MuseOutputStreamParser mp(
            tok, muse_start_id, muse_eom_id, muse_msg_id, muse_init_chan);
        axd::server::MuseParsedChunk ch;
        for (int32_t tid : best_res.tokens) {
          if (std::find(all_end_toks.begin(), all_end_toks.end(), tid) != all_end_toks.end()) break;
          mp.push_token(tid, ch);
          decoded_thinking += ch.reasoning_delta;
          decoded += ch.content_delta;
        }
        mp.finish(ch);
        decoded_thinking += ch.reasoning_delta;
        decoded += ch.content_delta;
      } else if (model_spec.family == axd::model::Family::Gemma4 && use_chat && !grammar) {
        axd::server::Gemma4OutputStreamParser gp(&tok, g4_ctrl, /*parse_channels=*/true);
        axd::server::MuseParsedChunk ch;
        for (int32_t tid : best_res.tokens) {
          if (std::find(all_end_toks.begin(), all_end_toks.end(), tid) != all_end_toks.end()) break;
          gp.push_token(tid, ch);
          decoded_thinking += ch.reasoning_delta;
          decoded += ch.content_delta;
        }
        gp.finish(ch);
        decoded_thinking += ch.reasoning_delta;
        decoded += ch.content_delta;
      } else if (use_chat && !grammar) {
        const auto think_ids = axd::server::ThinkSpecialIds::resolve(tok);
        axd::server::ThinkTagStreamParser tp(false);
        axd::tok::StreamDecoder sdec(tok);
        std::string r_d, c_d;
        for (int32_t tid : best_res.tokens) {
          if (std::find(all_end_toks.begin(), all_end_toks.end(), tid) != all_end_toks.end()) break;
          tp.push_token(tid, think_ids, sdec, r_d, c_d);
          decoded_thinking += r_d;
          decoded += c_d;
        }
        const std::string rem = sdec.flush();
        if (!rem.empty()) {
          tp.push(rem, r_d, c_d);
          decoded_thinking += r_d;
          decoded += c_d;
        }
        tp.finish(r_d, c_d);
        decoded_thinking += r_d;
        decoded += c_d;
      } else {
        decoded = tok.decode(best_res.tokens, true);
      }
      bool schema_prefix_ok = false;
      bool schema_complete_ok = false;
      if (grammar) {
        auto st = grammar->start_state();
        schema_prefix_ok = grammar->step_bytes(st, decoded);
        schema_complete_ok = schema_prefix_ok && grammar->can_end(st);
      }

      std::string lossless_str = (geglu_skip > 0.0) ? "geglu-sparse-60%" : "yes";
      if (geglu_skip <= 0.0 && active_relax) {
        char rb[96];
        std::snprintf(rb, sizeof(rb), "relaxed(R=%.2f/%.2f,rel=%llu)",
                      scfg.relax_r, scfg.relax_r_prose,
                      static_cast<unsigned long long>(best_res.relaxed_accepts));
        lossless_str = rb;
      }
      if (!decoded_thinking.empty()) {
        std::printf("\n--- Thinking [%s] ---\n%s\n", c.label.c_str(), decoded_thinking.c_str());
      }
      std::printf("\n--- Output [%s | T=%.1f | guided=%s] ---\n%s\n--------------\n",
                  c.label.c_str(), temp, grammar ? "yes" : "no", decoded.c_str());
      std::printf("[RESULT] case=%s | route=%s | T=%.1f | guided=%s%s | prefill=%zu tok / %.2f ms (%.1f tok/s) | decode_best_of_%d=%zu tok / %.2f ms (%.2f tok/s) | E[tau]=%.2f (%llu rounds, draft=%.1f ms, sfx_byp=%llu, xw=%.1f ms, cpu=%.1f ms) | lossless=%s\n",
                  c.label.c_str(), route_tag.c_str(), temp,
                  grammar ? "yes" : "no",
                  grammar ? (schema_complete_ok ? "(valid-complete)" : (schema_prefix_ok ? "(valid-prefix)" : "(INVALID)")) : "",
                  prompt_ids.size(), best_res.prefill_ms,
                  best_res.prefill_ms > 0.0 ? (prompt_ids.size() * 1000.0 / best_res.prefill_ms) : 0.0,
                  reps, best_res.tokens.size(), best_res.gen_ms, best_res.tok_per_sec(),
                  best_res.mean_tau(), static_cast<unsigned long long>(best_res.rounds),
                  best_res.draft_ms,
                  static_cast<unsigned long long>(best_res.suffix_bypasses),
                  target_eng.stats().last_step_xwait_ms,
                  target_eng.stats().last_step_cpu_ms,
                  lossless_str.c_str());
    }
  }
  return 0;
}

std::atomic<axd::server::OpenAIServer*> g_active_server{nullptr};
void handle_shutdown_signal(int) {
  if (auto* s = g_active_server.load(std::memory_order_acquire)) s->request_stop();
}
#if defined(_WIN32)
BOOL WINAPI handle_win_ctrl(DWORD ctrl_type) {
  if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
    if (auto* s = g_active_server.load(std::memory_order_acquire)) s->request_stop();
    return TRUE;
  }
  return FALSE;
}
#endif

// Owns all loaded model/GPU objects for both Early-Bind Async Startup and Router Mode Dynamic Swap.
// Declaration order ensures reverse destruction frees vision -> dflash -> companion -> target -> tok cleanly!
struct OwnedServerModelBundle {
  std::unique_ptr<axd::tok::Tokenizer> tok;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
};

struct ServeLoadParams {
  int device = 0;
  std::vector<int> devices;
  std::vector<uint64_t> device_vram_free_bytes;
  std::vector<float> tensor_split;
  int threads = 0;
  int max_ctx = 32768;
  bool auto_ctx = true;
  int max_slots = 1;
  int paged_kv_tokens = 0;
  int spec_m = 0;  // 0 = auto (32 on 3-Way Offload for Wide SpecTree, 16 on Full-VRAM!)
  bool kv_q8 = true;
  bool kv_fp4 = false;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  double geglu_skip = 0.0;
  double dma_ratio = -1.0;
  std::vector<std::string> lora_specs;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
  bool devices_auto = false;
  axd::plan::ParallelPref parallel_pref = axd::plan::ParallelPref::Auto;
  axd::plan::TpLinkMode tp_link_mode = axd::plan::TpLinkMode::Auto;
  const vx::probe::Result* probe_res = nullptr;
};

axd::server::LoadedModelRuntime load_owned_server_bundle(
    const std::string& model_path,
    const std::string& drafter_arg,
    const std::string& mmproj_path,
    const std::string& model_id,
    const std::string& quant_hint,
    uint64_t file_size_bytes,
    const axd::plan::HardwareEnvelope& hw,
    const ServeLoadParams& lp) {
  auto bundle = std::make_shared<OwnedServerModelBundle>();
  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = vx::fitq::FitqFile::is_fitq_path(model_fs_path);

  const int default_spec_w = (drafter_arg == "none") ? 1 : ((lp.spec_m > 0) ? lp.spec_m : 16);
  const bool has_drafter_path = has_companion_drafter_path(drafter_arg);
  const bool use_companion = should_load_companion_drafter(drafter_arg, default_spec_w);

  // R18 P1-1: Validate managed-cache commit consistency for ALL server loads (default cache router,
  // `--models-dir` hot-swap, and direct local paths) across the exact active files being loaded!
  {
    axd::cli::DiscoveredBundle eff_b;
    eff_b.main_path = model_fs_path;
    if (use_companion) eff_b.drafter_path = vx::platform::utf8_path(drafter_arg);
    if (!mmproj_path.empty()) eff_b.mmproj_path = vx::platform::utf8_path(mmproj_path);
    axd::cli::validate_managed_cache_bundle_consistency(eff_b, /*require_fitq_tokenizer=*/true);
  }

  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    if (fitq1_weights->tokenizer_json_path.empty()) {
      vx::fail("axd serve: missing companion tokenizer.json for FITQ 1.0 model '{}'", model_path);
    }
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  bundle->tok = std::make_unique<axd::tok::Tokenizer>(std::move(vocab_cfg));

  int max_ctx = lp.max_ctx;

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;
  bool use_dflash = false;
  uint64_t drafter_vram_reserve = 0;
  if (has_drafter_path && !use_companion) {
    std::printf("[DRAFTER] --spec-m 1 disables speculative decoding; skipping drafter '%s'\n", drafter_arg.c_str());
  }
  if (use_companion) {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(
        vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, lp.max_slots);
    } else {
      const auto d_bound = axd::model::bind_dense_gguf(*draft_mf);
      if (d_bound.spec.n_vocab != model_spec.n_vocab) {
        vx::fail("companion drafter n_vocab ({}) != target n_vocab ({})",
                 d_bound.spec.n_vocab, model_spec.n_vocab);
      }
      drafter_vram_reserve = d_bound.spec.total_model_bytes() + 264ull * 1024 * 1024;
      draft_rw = std::make_unique<axd::ref::RawDenseWeights>(
          axd::ref::load_raw_weights_from_gguf(*draft_mf, d_bound));
    }
  }

  const uint64_t vision_vram_reserve =
      compute_vision_vram_reserve(mmproj_path, lp.vision_mode, model_spec.family);

  axd::plan::HardwareEnvelope eff_hw = hw;
  int eff_device = lp.device;
  std::vector<int> eff_devices = lp.devices;
  std::vector<uint64_t> eff_dev_vram = lp.device_vram_free_bytes;
  bool resolved_tp_nvlink = false;
  bool resolved_tp_p2p = false;
  int resolved_tp_world = 1;
  bool devices_already_resolved = false;

  if (lp.auto_ctx) {
    axd::plan::PlanOptions auto_po;
    auto_po.max_slots = lp.max_slots;
    auto_po.paged_kv_pool_tokens = lp.paged_kv_tokens;
    auto_po.spec_window_m = default_spec_w;
    auto_po.kv_fp8_or_q8 = lp.kv_q8;
    auto_po.kv_fp4 = lp.kv_fp4;
    auto_po.parallel_pref = lp.parallel_pref;
    auto_po.tp_link_mode = lp.tp_link_mode;
    auto_po.devices = eff_devices;
    auto_po.device_vram_free_bytes = eff_dev_vram;
    auto_po.tensor_split = lp.tensor_split;
    auto_po.vision_vram_bytes = vision_vram_reserve;
    auto_po.wddm_margin_bytes = lp.vram_margin_bytes;
    auto_po.cpu_geglu_skip_ratio = lp.geglu_skip;
    auto_po.dma_share_override = lp.dma_ratio;
    auto drafter_for_ctx = [&](int cand_ctx) -> uint64_t {
      if (use_dflash && draft_mf) {
        return axd::spec::estimate_dflash_vram_bytes(*draft_mf, cand_ctx, lp.max_slots);
      }
      return drafter_vram_reserve;
    };
    if (lp.devices_auto && lp.probe_res) {
      resolve_auto_devices_and_context(
          model_spec, *lp.probe_res, auto_po, lp.parallel_pref, lp.tp_link_mode,
          drafter_for_ctx, use_dflash, 32768,
          eff_devices, eff_device, resolved_tp_nvlink, max_ctx, &resolved_tp_world, &resolved_tp_p2p);
      devices_already_resolved = true;
      eff_hw = axd::plan::envelope_from_probe(*lp.probe_res, eff_device);
      eff_dev_vram.clear();
      for (int d : eff_devices) {
        eff_dev_vram.push_back(axd::plan::envelope_from_probe(*lp.probe_res, d).vram_free_bytes);
      }
    } else {
      if (eff_devices.size() == 2 && lp.parallel_pref != axd::plan::ParallelPref::Pipeline && lp.tensor_split.empty()) {
        auto_po.tp_nvlink = vx::probe::all_pairs_nvlink(eff_devices);
        auto_po.tp_p2p = auto_po.tp_nvlink || vx::probe::all_pairs_p2p(eff_devices);
        auto_po.tp_keep_full_head_on_rank0 = use_dflash;
      }
      max_ctx = axd::plan::recommend_auto_context_length(model_spec, eff_hw, auto_po, drafter_for_ctx, 32768);
    }
    if (use_dflash && draft_mf) {
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, lp.max_slots);
    }
    std::printf("[CTX] Auto-selected --ctx %d for '%s' on %s (kv=%s)\n",
                max_ctx, model_id.c_str(), eff_hw.gpu_name.c_str(),
                lp.kv_fp4 ? "fp4" : (lp.kv_q8 ? "int8" : "fp16"));
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.max_slots = lp.max_slots;
  popts.paged_kv_pool_tokens = lp.paged_kv_tokens;
  popts.spec_window_m = default_spec_w;
  popts.kv_fp8_or_q8 = lp.kv_q8;
  popts.kv_fp4 = lp.kv_fp4;
  popts.parallel_pref = lp.parallel_pref;
  popts.tp_link_mode = lp.tp_link_mode;
  popts.tensor_split = lp.tensor_split;
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = lp.vram_margin_bytes;
  popts.cpu_geglu_skip_ratio = lp.geglu_skip;
  popts.dma_share_override = lp.dma_ratio;
  if (lp.devices_auto && lp.probe_res && !devices_already_resolved) {
    resolve_auto_devices(model_spec, *lp.probe_res, popts, lp.parallel_pref, lp.tp_link_mode,
                         drafter_vram_reserve, use_dflash, eff_devices, eff_device,
                         resolved_tp_nvlink, &resolved_tp_world, &resolved_tp_p2p);
    eff_hw = axd::plan::envelope_from_probe(*lp.probe_res, eff_device);
    eff_dev_vram.clear();
    for (int d : eff_devices) {
      eff_dev_vram.push_back(axd::plan::envelope_from_probe(*lp.probe_res, d).vram_free_bytes);
    }
  } else if (!devices_already_resolved && eff_devices.size() == 2 && lp.parallel_pref != axd::plan::ParallelPref::Pipeline && lp.tensor_split.empty()) {
    resolved_tp_nvlink = vx::probe::all_pairs_nvlink(eff_devices);
    resolved_tp_p2p = resolved_tp_nvlink || vx::probe::all_pairs_p2p(eff_devices);
  }
  if (lp.devices_auto) popts.tp_world = resolved_tp_world;
  axd::plan::validate_parallel_devices(lp.parallel_pref, eff_devices, "axd serve");
  popts.devices = eff_devices;
  popts.device_vram_free_bytes = eff_dev_vram;
  popts.tp_nvlink = resolved_tp_nvlink;
  popts.tp_p2p = resolved_tp_p2p;
  popts.tp_keep_full_head_on_rank0 =
      (eff_devices.size() == 2 && lp.parallel_pref != axd::plan::ParallelPref::Pipeline && use_dflash);
  auto splan = axd::plan::build_split_plan(model_spec, eff_hw, popts);
  const bool auto_wide_spec = (drafter_arg != "none") && (lp.spec_m <= 0) &&
                              ((splan.host_pinned_dma_bytes + splan.host_avx2_ram_bytes) > 0);
  int eff_spec_m = auto_wide_spec ? 32 : default_spec_w;
  if (auto_wide_spec) {
    popts.spec_window_m = eff_spec_m;
    splan = axd::plan::build_split_plan(model_spec, eff_hw, popts);
  }
  const std::string plan_txt = axd::plan::format_split_plan(model_spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);
  if ((use_dflash || use_companion) && splan.drafter_vram_bytes == 0) {
    std::printf("[DRAFTER] Insufficient VRAM to keep drafter '%s' resident at --ctx %d; "
                "falling back to zero-VRAM suffix drafter (try --kv-fp4 or smaller --ctx)\n",
                drafter_arg.c_str(), max_ctx);
    use_dflash = false;
    draft_mf.reset();
    draft_rw.reset();
    drafter_vram_reserve = 0;
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = eff_device;
  ecfg.devices = eff_devices;
  ecfg.parallel_pref = lp.parallel_pref;
  ecfg.tp_link_mode = lp.tp_link_mode;
  ecfg.tp_keep_full_head_on_rank0 = popts.tp_keep_full_head_on_rank0;
  ecfg.max_context = max_ctx;
  ecfg.max_slots = lp.max_slots;
  ecfg.paged_kv_pool_tokens = lp.paged_kv_tokens;
  ecfg.kv_fp4 = lp.kv_fp4;
  ecfg.cpu_threads = lp.threads;
  ecfg.lora_adapters = load_lora_specs(lp.lora_specs, model_spec);
  ecfg.reserved_vram_after_engine = drafter_vram_reserve + vision_vram_reserve;
  if (const char* ef = getenv_axd_vxd("AXD_EXACT_FP32", "VXD_EXACT_FP32"); ef && std::atoi(ef) != 0) {
    ecfg.exact_fp32_fitq = true;
  }
  if (is_fitq1_model) {
    bundle->target_eng = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    bundle->target_eng = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  auto& target_eng = *bundle->target_eng;
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready '%s' in %.2f s (kv=%s, paged=%s, slots=%d, max_batch=%d, pf_pinned=%d/%d, i8_unpacked=%d/%d",
              model_id.c_str(),
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              lp.kv_fp4 ? "fp4" : (lp.kv_q8 ? "int8" : "fp16"),
              target_eng.uses_paged_kv() ? "yes" : "no",
              target_eng.max_slots(),
              target_eng.stats().max_batch,
              target_eng.stats().pf_pinned_layers, model_spec.n_layer,
              target_eng.stats().unpacked_i8_layers, model_spec.n_layer);
  if (target_eng.tp_world() > 1) {
    std::printf(", tp=%d[%s]", target_eng.tp_world(), target_eng.tp_link_label().c_str());
  }
  std::printf(")\n");

  if (use_dflash && draft_mf) {
    bundle->dflash_eng = maybe_create_dflash_drafter(
        "axd serve", lp.parallel_pref, draft_mf, target_eng, eff_device, max_ctx, lp.max_slots,
        drafter_vram_reserve, use_dflash, &eff_spec_m);
  } else if (use_companion && draft_rw) {
    const auto dplan = build_companion_drafter_plan(
        draft_rw->spec, eff_hw, splan, max_ctx, lp.kv_q8, lp.vram_margin_bytes);
    auto decfg = make_companion_drafter_config(ecfg, eff_device, vision_vram_reserve);
    decfg.max_slots = 1;
    decfg.paged_kv_pool_tokens = 0;
    bundle->draft_eng = std::make_unique<axd::engine::HybridDenseEngine>(*draft_rw, dplan, decfg);
    draft_rw.reset();
    draft_mf.reset();
  }

  if (!mmproj_path.empty()) {
    const auto tv0 = std::chrono::steady_clock::now();
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = eff_device;
    vcfg.offload_mode = lp.vision_mode;
    vcfg.explicit_vram_layers = lp.vision_vram_layers;
    vcfg.vram_margin_bytes = lp.vram_margin_bytes;
    vcfg.max_soft_tokens = lp.vision_tokens;
    if (target_eng.spec().family == axd::model::Family::Gemma4) {
      vcfg.max_soft_tokens_cap = target_eng.stats().max_batch;
    }
    bundle->vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
    if (bundle->vision_eng->spec().text_hidden_size != target_eng.spec().n_embd) {
      vx::fail("vision mmproj text_hidden_size ({}) != target n_embd ({})",
               bundle->vision_eng->spec().text_hidden_size, target_eng.spec().n_embd);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    std::printf("%s (%.2f s)\n", bundle->vision_eng->format_summary().c_str(),
                std::chrono::duration<double>(tv1 - tv0).count());
  }

  axd::server::LoadedModelRuntime rt;
  rt.model_id = model_id;
  rt.family_name = axd::model::family_name(model_spec.family);
  rt.quant_name = !quant_hint.empty()
                      ? quant_hint
                      : (is_fitq1_model ? std::string("FITQ")
                                        : std::string(vx::ggml_type_name(model_spec.ffn_type)));
  rt.max_context = max_ctx;
  rt.default_spec_window = eff_spec_m;
  rt.size_bytes = file_size_bytes > 0 ? file_size_bytes : model_spec.total_model_bytes();
  rt.vram_bytes = splan.total_vram_used_bytes;
  rt.loaded_unix = static_cast<int64_t>(std::time(nullptr));
  rt.target = bundle->target_eng.get();
  rt.companion_drafter = bundle->draft_eng.get();
  rt.dflash_drafter = bundle->dflash_eng.get();
  rt.vision_encoder = bundle->vision_eng.get();
  rt.tokenizer = bundle->tok.get();
  rt.owner_keepalive = std::move(bundle);
  return rt;
}

int cmd_serve(int argc, char** argv) {
  std::string config_path;
  if (const char* ec = getenv_axd_vxd("AXD_CONFIG", "VXD_CONFIG")) config_path = ec;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: axd serve [<model.fitq|model.gguf|dir|hf:org/repo>] [options]\n"
          "  Model & Router Mode:\n"
          "    --model <path|dir|hf:...>    Primary model (.fitq / .gguf), directory bundle, or HuggingFace repo\n"
          "    --alias / --model-id <name>  Public API model identifier\n"
          "    --drafter <path|suffix|none> Speculative drafter (auto-discovered in dir unless --no-drafter)\n"
          "    --no-drafter                 Disable DFlash/companion drafter\n"
          "    --mmproj <vision.gguf>       Vision projector (auto-discovered in dir unless --no-vision)\n"
          "    --no-vision                  Disable Vision encoder\n"
          "    --lora <adapter.gguf[:scale]> Runtime LoRA adapter(s)\n"
          "    --models-dir <dir>           Router Mode: discover & hot-swap models on demand (repeatable)\n"
          "    --models-max 1               Max resident models in Router Mode (single-resident VRAM drain/swap)\n"
          "    --config <file.toml|.json>   Load defaults from config file (CLI > env > config)\n"
          "  Server & Security:\n"
          "    --host <addr>                Listen address (default: 127.0.0.1, env: AXD_HOST)\n"
          "    --port <port>                Listen port (default: 8080, env: AXD_PORT)\n"
          "    --api-key <key>              Require Bearer or x-api-key auth (env: AXD_API_KEY)\n"
          "    --cors-origin <origin>       Access-Control-Allow-Origin header (default: *, env: AXD_CORS_ORIGIN)\n"
          "    --allow-local-images         Permit local filesystem image URLs in API requests\n"
          "    --allow-remote-images        Permit remote HTTP(S) image fetches in API requests\n"
          "  Engine & Multi-GPU:\n"
          "    --ctx <auto|N>               Context length (default: auto up to 32768, env: AXD_CTX)\n"
          "    --max-slots <N>              Concurrent continuous-batching slots (1..%d, env: AXD_MAX_SLOTS)\n"
          "    --parallel <auto|tp|pp>      Multi-GPU parallelism policy (default: auto)\n"
          "    --tp-link <auto|p2p|host>    Multi-GPU TP=2 AllReduce link transport (default: auto)\n"
          "    --paged-kv-tokens <N>        Explicit paged KV pool token capacity (0 = auto)\n"
          "    --prefill-chunk <N>          Chunked prefill size (32..%d)\n"
          "    --kv-q8|--kv-f16|--kv-fp4|--kv-mode <auto|fp16|int8|fp4> (env: AXD_KV_MODE)\n"
          "    --device 0 | --devices auto|0,1 [--tensor-split auto|75,25]\n"
          "  Protocols served simultaneously: OpenAI (/v1/chat/completions, /v1/responses, /v1/completions,\n"
          "    /v1/embeddings), Anthropic (/v1/messages), Ollama (/api/chat, /api/generate, /api/tags),\n"
          "    Ops (/health 503->200, /props, /slots, /metrics), and KO/EN WebUI (/).\n",
          axd::engine::kMaxBatchSlots, axd::engine::kPrefillChunkSize);
      return 0;
    }
    if (a == "--config" && i + 1 < argc) config_path = argv[++i];
  }

  std::string model_path;
  std::string drafter_arg = "suffix";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  std::vector<std::filesystem::path> models_dirs;
  axd::server::ServerConfig srv_cfg;
  srv_cfg.host = "127.0.0.1";
  srv_cfg.port = 8080;
  srv_cfg.model_id.clear();
  int port_int = 8080;
  int prefill_chunk = axd::engine::kPrefillChunkSize;
  ServeLoadParams lp;
  lp.max_ctx = 32768;
  lp.auto_ctx = true;  // Default `--ctx auto`!
  bool explicit_relax_prose = false;
  bool tensor_split_auto = true;
  bool cli_positional_model_seen = false;

  // 1. Load optional config file (.json / .toml) — lowest priority (overridden by env vars and CLI flags):
  if (!config_path.empty()) {
    const auto kv = axd::cli::load_axd_config_file(vx::platform::utf8_path(config_path));
    auto get_k = [&](const char* k) -> std::string {
      auto it = kv.find(k);
      return (it != kv.end()) ? it->second : std::string();
    };
    if (auto v = get_k("model"); !v.empty()) model_path = v;
    if (auto v = get_k("drafter"); !v.empty()) { drafter_arg = v; explicit_drafter = true; no_drafter = (v == "none"); }
    if (auto v = get_k("no_drafter"); v == "true" || v == "1") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    if (auto v = get_k("mmproj"); !v.empty()) { mmproj_path = v; explicit_mmproj = true; no_vision = false; }
    if (auto v = get_k("no_vision"); v == "true" || v == "1") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    if (auto v = get_k("host"); !v.empty()) srv_cfg.host = v;
    if (auto v = get_k("port"); !v.empty()) port_int = axd::cli::parse_int_flag(v, "config:port", 1, 65535);
    if (auto v = get_k("alias"); !v.empty()) srv_cfg.model_id = v;
    if (auto v = get_k("model_id"); !v.empty()) srv_cfg.model_id = v;
    if (auto v = get_k("api_key"); !v.empty()) srv_cfg.api_key = v;
    if (auto v = get_k("cors_origin"); !v.empty()) srv_cfg.cors_origin = v;
    if (auto v = get_k("allow_local_images"); v == "true" || v == "1") srv_cfg.allow_local_images = true;
    if (auto v = get_k("allow_remote_images"); v == "true" || v == "1") srv_cfg.allow_remote_images = true;
    if (auto v = get_k("ctx"); !v.empty()) lp.max_ctx = axd::cli::parse_ctx_flag(v, "config:ctx", lp.auto_ctx);
    if (auto v = get_k("max_slots"); !v.empty()) lp.max_slots = axd::cli::parse_int_flag(v, "config:max_slots", 1, axd::engine::kMaxBatchSlots);
    if (auto v = get_k("parallel"); !v.empty()) {
      if (v == "auto" || v == "tp" || v == "tp2" || v == "tensor" || v == "pp" || v == "pipeline") {
        lp.parallel_pref = axd::plan::parse_parallel_pref(v);
      } else {
        lp.max_slots = axd::cli::parse_int_flag(v, "config:parallel", 1, axd::engine::kMaxBatchSlots);
      }
    }
    if (auto v = get_k("tp_link"); !v.empty()) lp.tp_link_mode = axd::plan::parse_tp_link_mode(v);
    if (auto v = get_k("paged_kv_tokens"); !v.empty()) lp.paged_kv_tokens = axd::cli::parse_int_flag(v, "config:paged_kv_tokens", 0, 16777216);
    if (auto v = get_k("prefill_chunk"); !v.empty()) prefill_chunk = axd::cli::parse_int_flag(v, "config:prefill_chunk", 32, axd::engine::kPrefillChunkSize);
    if (auto v = get_k("kv_mode"); !v.empty()) apply_kv_mode_str(v, lp.kv_q8, lp.kv_fp4);
    if (auto v = get_k("device"); !v.empty()) {
      lp.device = axd::cli::parse_int_flag(v, "config:device", 0, 64);
      lp.devices.clear();
      lp.devices_auto = false;
    }
    if (auto v = get_k("devices"); !v.empty()) parse_devices_arg(v, lp.devices, lp.devices_auto);
    if (auto v = get_k("tensor_split"); !v.empty()) lp.tensor_split = axd::cli::parse_tensor_split_flag(v, tensor_split_auto);
    if (auto v = get_k("gpu_share"); !v.empty()) lp.tensor_split = axd::cli::parse_tensor_split_flag(v, tensor_split_auto);
    if (auto v = get_k("models_dir"); !v.empty()) models_dirs.push_back(vx::platform::utf8_path(v));
    if (auto v = get_k("models_max"); !v.empty()) {
      const int mm = axd::cli::parse_int_flag(v, "config:models_max", 1, 16);
      if (mm != 1) {
        vx::fail("axd serve: config models_max={} is unsupported (Router Mode currently supports 1 resident GPU model at a time with automatic VRAM drain/hot-swap)", mm);
      }
      srv_cfg.models_max = 1;
    }
    if (auto v = get_k("threads"); !v.empty()) lp.threads = axd::cli::parse_int_flag(v, "config:threads", 0, 1024);
    if (auto v = get_k("vram_margin_mb"); !v.empty()) lp.vram_margin_bytes = axd::cli::parse_u64_flag(v, "config:vram_margin_mb", 0, 1048576) * 1024ull * 1024ull;
    if (auto v = get_k("geglu_skip"); !v.empty()) lp.geglu_skip = static_cast<double>(axd::cli::parse_float_flag(v, "config:geglu_skip", 0.0f, 0.99f));
  }

  // 2. Apply standard environment variables (strictly override config file; CLI flags override env):
  if (const char* v = getenv_axd_vxd("AXD_MODEL", "VXD_MODEL")) model_path = v;
  if (const char* v = getenv_axd_vxd("AXD_HOST", "VXD_HOST")) srv_cfg.host = v;
  if (const char* v = getenv_axd_vxd("AXD_PORT", "VXD_PORT")) port_int = axd::cli::parse_int_flag(v, "AXD_PORT", 1, 65535);
  if (const char* v = getenv_axd_vxd("AXD_API_KEY", "VXD_API_KEY")) srv_cfg.api_key = v;
  if (const char* v = getenv_axd_vxd("AXD_CORS_ORIGIN", "VXD_CORS_ORIGIN")) srv_cfg.cors_origin = v;
  if (const char* v = getenv_axd_vxd("AXD_CTX", "VXD_CTX")) lp.max_ctx = axd::cli::parse_ctx_flag(v, "AXD_CTX", lp.auto_ctx);
  if (const char* v = getenv_axd_vxd("AXD_MODELS_DIR", "VXD_MODELS_DIR")) models_dirs.push_back(vx::platform::utf8_path(v));
  if (const char* v = getenv_axd_vxd("AXD_MAX_SLOTS", "VXD_MAX_SLOTS")) {
    lp.max_slots = axd::cli::parse_int_flag(v, "AXD_MAX_SLOTS", 1, axd::engine::kMaxBatchSlots);
  }
  if (const char* v = getenv_axd_vxd("AXD_KV_MODE", "VXD_KV_MODE")) apply_kv_mode_str(v, lp.kv_q8, lp.kv_fp4);

  // 3. Parse CLI arguments (highest priority):
  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--config") { (void)next(); }
    else if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); explicit_drafter = true; no_drafter = (drafter_arg == "none"); }
    else if (a == "--no-drafter") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    else if (a == "--mmproj") { mmproj_path = std::string(next()); explicit_mmproj = true; no_vision = mmproj_path.empty(); }
    else if (a == "--no-vision") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    else if (a == "--lora") lp.lora_specs.push_back(std::string(next()));
    else if (a == "--models-dir") models_dirs.push_back(vx::platform::utf8_path(next()));
    else if (a == "--models-max") {
      const int mm = axd::cli::parse_int_flag(next(), "--models-max", 1, 16);
      if (mm != 1) {
        vx::fail("axd serve: --models-max {} is unsupported (Router Mode currently supports 1 resident GPU model at a time with automatic VRAM drain/hot-swap)", mm);
      }
      srv_cfg.models_max = 1;
    }
    else if (a == "--vision-mode") lp.vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") lp.vision_vram_layers = axd::cli::parse_int_flag(next(), "--vision-vram-layers", -1, 256);
    else if (a == "--vision-tokens") lp.vision_tokens = axd::cli::parse_int_flag(next(), "--vision-tokens", 0, 16384);
    else if (a == "--allow-local-images") srv_cfg.allow_local_images = true;
    else if (a == "--allow-remote-images") srv_cfg.allow_remote_images = true;
    else if (a == "--host") srv_cfg.host = std::string(next());
    else if (a == "--port") port_int = axd::cli::parse_int_flag(next(), "--port", 1, 65535);
    else if (a == "--model-id" || a == "--alias") srv_cfg.model_id = std::string(next());
    else if (a == "--api-key") srv_cfg.api_key = std::string(next());
    else if (a == "--cors-origin") srv_cfg.cors_origin = std::string(next());
    else if (a == "--ctx") lp.max_ctx = axd::cli::parse_ctx_flag(next(), "--ctx", lp.auto_ctx);
    else if (a == "--max-slots") {
      lp.max_slots = axd::cli::parse_int_flag(next(), "--max-slots", 1, axd::engine::kMaxBatchSlots);
    }
    else if (a == "--parallel") lp.parallel_pref = axd::plan::parse_parallel_pref(next());
    else if (a == "--tp-link") lp.tp_link_mode = axd::plan::parse_tp_link_mode(next());
    else if (a == "--paged-kv-tokens") lp.paged_kv_tokens = axd::cli::parse_int_flag(next(), "--paged-kv-tokens", 0, 16777216);
    else if (a == "--prefill-chunk") prefill_chunk = axd::cli::parse_int_flag(next(), "--prefill-chunk", 32, axd::engine::kPrefillChunkSize);
    else if (a == "--device") { lp.device = axd::cli::parse_int_flag(next(), "--device", 0, 64); lp.devices.clear(); lp.devices_auto = false; }
    else if (a == "--devices") parse_devices_arg(next(), lp.devices, lp.devices_auto);
    else if (a == "--tensor-split" || a == "--gpu-share") lp.tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    else if (a == "--threads") lp.threads = axd::cli::parse_int_flag(next(), "--threads", 0, 1024);
    else if (a == "--spec-m") {
      const std::string_view sv = next();
      lp.spec_m = (sv == "auto") ? 0 : axd::cli::parse_int_flag(sv, "--spec-m", 0, 32);
    }
    else if (a == "--relax") {
      srv_cfg.default_relax_r = axd::cli::parse_float_flag(next(), "--relax", 0.0f, 10.0f);
      if (!explicit_relax_prose && srv_cfg.default_relax_r <= 0.0f) srv_cfg.default_relax_r_prose = 0.0f;
    } else if (a == "--relax-prose") {
      srv_cfg.default_relax_r_prose = axd::cli::parse_float_flag(next(), "--relax-prose", 0.0f, 10.0f);
      explicit_relax_prose = true;
    } else if (a == "--no-relax") {
      srv_cfg.default_relax_r = 0.0f;
      srv_cfg.default_relax_r_prose = 0.0f;
    }
    else if (a == "--geglu-skip") lp.geglu_skip = static_cast<double>(axd::cli::parse_float_flag(next(), "--geglu-skip", 0.0f, 0.99f));
    else if (a == "--dma-ratio") lp.dma_ratio = static_cast<double>(axd::cli::parse_float_flag(next(), "--dma-ratio", -1.0f, 1.0f));
    else if (a == "--wddm-margin-mib" || a == "--vram-margin-mb") {
      lp.vram_margin_bytes = axd::cli::parse_u64_flag(next(), a, 0, 1048576) * 1024ull * 1024ull;
    }
    else if (a == "--kv-q8") { lp.kv_q8 = true; lp.kv_fp4 = false; }
    else if (a == "--kv-f16") { lp.kv_q8 = false; lp.kv_fp4 = false; }
    else if (a == "--kv-fp4") { lp.kv_q8 = true; lp.kv_fp4 = true; }
    else if (a == "--kv-mode") apply_kv_mode_str(next(), lp.kv_q8, lp.kv_fp4);
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) { model_path = std::string(a); cli_positional_model_seen = true; }
    else {
      static const std::vector<std::string_view> kServeFlags = {
          "--model", "--alias", "--model-id", "--drafter", "--no-drafter", "--mmproj", "--no-vision",
          "--lora", "--models-dir", "--models-max", "--config", "--vision-mode", "--vision-vram-layers",
          "--vision-tokens", "--allow-local-images", "--allow-remote-images", "--host", "--port",
          "--api-key", "--cors-origin", "--ctx", "--max-slots", "--parallel", "--tp-link", "--paged-kv-tokens",
          "--prefill-chunk", "--device", "--devices", "--tensor-split", "--gpu-share", "--threads",
          "--spec-m", "--relax", "--relax-prose", "--no-relax", "--geglu-skip", "--dma-ratio",
          "--wddm-margin-mib", "--vram-margin-mb", "--kv-q8", "--kv-f16", "--kv-fp4", "--kv-mode", "--help"};
      fail_unknown_flag("axd serve", a, kServeFlags);
    }
  }
  (void)tensor_split_auto;
  srv_cfg.prefill_chunk_size = prefill_chunk;
  if (port_int < 1 || port_int > 65535) vx::fail("axd serve: --port {} out of range [1, 65535]", port_int);
  if (!lp.auto_ctx && lp.max_ctx < 128) vx::fail("axd serve: --ctx must be >= 128");
  if (lp.spec_m < 0 || lp.spec_m > 32) vx::fail("axd serve: --spec-m must be 0 (auto) or in [1, 32]");
  if (lp.device < 0) vx::fail("axd serve: --device must be >= 0");
  validate_tensor_split_for_devices(lp.devices, lp.tensor_split, lp.devices_auto);
  if (!lp.devices.empty()) lp.device = lp.devices[0];
  srv_cfg.port = static_cast<uint16_t>(port_int);
  srv_cfg.max_context = lp.max_ctx;
  srv_cfg.default_spec_window = (drafter_arg == "none") ? 1 : ((lp.spec_m > 0) ? lp.spec_m : 16);

  // Auto-enter Router Mode if zero model args given and local cache has downloaded models:
  if (model_path.empty() && models_dirs.empty()) {
    const auto cached = axd::cli::list_cached_bundles();
    if (!cached.empty()) {
      models_dirs.push_back(axd::cli::default_axd_cache_dir());
    }
  }
  if (model_path.empty() && models_dirs.empty()) {
    vx::fail("axd serve: specify a model path, directory, hf:org/repo, or --models-dir <dir> (or run `axd pull hf:org/repo`)");
  }

  vx::probe::Options po;
  if (!lp.devices_auto) {
    po.devices = lp.devices.empty() ? std::vector<int>{lp.device} : lp.devices;
  }
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  lp.probe_res = &pr;
  const auto hw = axd::plan::envelope_from_probe(pr, lp.device);
  lp.device_vram_free_bytes.clear();
  for (int d : lp.devices) {
    lp.device_vram_free_bytes.push_back(axd::plan::envelope_from_probe(pr, d).vram_free_bytes);
  }
  uint64_t avail_vram_for_bundle = hw.vram_free_bytes;
  if (lp.device_vram_free_bytes.size() > 1) {
    avail_vram_for_bundle = 0;
    for (uint64_t v : lp.device_vram_free_bytes) avail_vram_for_bundle += v;
  }

  // Discover Router Mode catalog (if `--models-dir` active):
  std::vector<axd::cli::DiscoveredBundle> router_bundles;
  if (!models_dirs.empty()) {
    router_bundles = axd::cli::discover_all_models_in_dirs(models_dirs, avail_vram_for_bundle);
    if (router_bundles.empty() && model_path.empty()) {
      vx::fail("axd serve: no runnable GGUF / FITQ 1.0 bundles found in --models-dir");
    }
    srv_cfg.router_mode = true;
  }

  // Resolve primary model bundle (if provided) without overwriting an unrelated catalog model's ID (P1-8):
  const std::string explicit_alias = srv_cfg.model_id;
  axd::cli::DiscoveredBundle primary_bundle;
  bool primary_matched_catalog = false;
  const bool disable_drafter = axd::cli::is_drafter_disabled_by_cli(no_drafter, lp.spec_m);
  if (!model_path.empty()) {
    primary_bundle = resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, disable_drafter,
                                             mmproj_path, explicit_mmproj, no_vision, avail_vram_for_bundle);
    primary_bundle.main_path = vx::platform::utf8_path(model_path);
    if (srv_cfg.router_mode) {
      const std::string resolved_id = axd::cli::resolve_router_primary_model_id(
          router_bundles, primary_bundle, explicit_alias, &primary_matched_catalog);
      if (primary_matched_catalog && !explicit_alias.empty()) {
        // Rename the matched catalog entry in-place to the user's explicit `--alias` so the same file isn't duplicated.
        std::error_code eq_ec;
        for (auto& rb : router_bundles) {
          if (std::filesystem::equivalent(rb.main_path, primary_bundle.main_path, eq_ec) && !eq_ec) {
            rb.id = resolved_id;
            break;
          }
        }
      }
      srv_cfg.model_id = resolved_id;
    } else if (srv_cfg.model_id.empty()) {
      srv_cfg.model_id = primary_bundle.id;
    }
    primary_bundle.id = srv_cfg.model_id;
  } else if (!router_bundles.empty() && srv_cfg.model_id.empty()) {
    srv_cfg.model_id = router_bundles[0].id;
  }

  axd::server::OpenAIServer server(srv_cfg);

  // Populate catalog & reload/hot-swap loader for BOTH Router Mode AND single-model mode (P1-9:
  // `POST /v1/models/unload` followed by `POST /v1/models/load` cleanly reloads single-model servers too!).
  struct RouterEntry {
    axd::cli::DiscoveredBundle b;
    std::string drafter_arg;
    std::string mmproj_path;
  };
  std::unordered_map<std::string, RouterEntry> bundle_map;
  {
    std::vector<axd::server::ModelCatalogInfo> cat;
    if (srv_cfg.router_mode) {
      for (const auto& rb : router_bundles) {
        RouterEntry re;
        re.b = rb;
        re.drafter_arg = disable_drafter ? std::string("none")
                                         : (rb.drafter_path.empty() ? std::string("suffix")
                                                                    : vx::platform::path_to_utf8(rb.drafter_path));
        re.mmproj_path = no_vision ? std::string() : vx::platform::path_to_utf8(rb.mmproj_path);
        bundle_map[rb.id] = re;
        axd::server::ModelCatalogInfo mi;
        mi.id = rb.id;
        mi.family = rb.family;
        mi.quant = rb.quant_hint;
        mi.size_bytes = rb.main_bytes;
        mi.context_length = lp.max_ctx;
        mi.loaded = false;
        mi.has_vision = !re.mmproj_path.empty();
        mi.has_drafter = has_companion_drafter_path(re.drafter_arg);
        cat.push_back(std::move(mi));
      }
    }
    if (!model_path.empty()) {
      RouterEntry pre;
      pre.b = primary_bundle;
      pre.b.main_path = vx::platform::utf8_path(model_path);
      pre.drafter_arg = drafter_arg;
      pre.mmproj_path = mmproj_path;
      const bool existed = primary_matched_catalog && (bundle_map.find(primary_bundle.id) != bundle_map.end());
      bundle_map[primary_bundle.id] = pre;
      axd::server::ModelCatalogInfo mi;
      mi.id = primary_bundle.id;
      mi.family = primary_bundle.family;
      mi.quant = primary_bundle.quant_hint;
      mi.size_bytes = primary_bundle.main_bytes;
      mi.context_length = lp.max_ctx;
      mi.has_vision = !mmproj_path.empty();
      mi.has_drafter = has_companion_drafter_path(drafter_arg);
      if (existed) {
        for (auto& existing_mi : cat) {
          if (existing_mi.id == primary_bundle.id) { existing_mi = mi; break; }
        }
      } else {
        cat.insert(cat.begin(), std::move(mi));
      }
    }
    if (!cat.empty()) {
      server.set_model_catalog(std::move(cat));
      server.set_model_loader([&bundle_map, &hw, &lp](const std::string& req_id) {
        auto it = bundle_map.find(req_id);
        if (it == bundle_map.end()) vx::fail("Model loader: unknown model '{}'", req_id);
        const auto& re = it->second;
        const std::string m_path = vx::platform::path_to_utf8(re.b.main_path);
        std::printf("[ROUTER] Loading model '%s' on demand...\n", req_id.c_str());
        return load_owned_server_bundle(m_path, re.drafter_arg, re.mmproj_path, re.b.id,
                                        re.b.quant_hint, re.b.main_bytes, hw, lp);
      });
    }
  }

  // Bind HTTP socket EARLY so `/health` immediately answers `503 {"status":"loading"}` while weights load!
  if (!model_path.empty()) {
    server.set_loading_state(true, srv_cfg.model_id);
  }
  server.bind_listening_socket();

  g_active_server.store(&server, std::memory_order_release);
  std::signal(SIGINT, handle_shutdown_signal);
#if defined(SIGTERM)
  std::signal(SIGTERM, handle_shutdown_signal);
#endif
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, TRUE);
#endif

  std::string async_load_error;
  std::thread loader_thread;
  if (!model_path.empty()) {
    loader_thread = std::thread([&]() {
      const bool ok = server.load_initial_runtime(
          srv_cfg.model_id,
          [&]() {
            return load_owned_server_bundle(
                model_path, drafter_arg, mmproj_path, srv_cfg.model_id,
                primary_bundle.quant_hint, primary_bundle.main_bytes, hw, lp);
          },
          async_load_error);
      if (!ok) {
        if (!srv_cfg.router_mode) {
          server.request_stop();
        } else {
          std::fprintf(stderr, "[ROUTER] Initial load of '%s' failed: %s (server stays ready for other catalog models)\n",
                       srv_cfg.model_id.c_str(), async_load_error.c_str());
          async_load_error.clear();
        }
      }
    });
  }

  server.serve_forever();
  if (loader_thread.joinable()) loader_thread.join();

#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, FALSE);
#endif
  g_active_server.store(nullptr, std::memory_order_release);
  if (!async_load_error.empty()) {
    vx::fail("{}", async_load_error);
  }
  return 0;
}

std::atomic<bool> g_chat_generating{false};
std::atomic<bool> g_chat_cancel_turn{false};
std::atomic<bool> g_chat_exit_requested{false};

void handle_chat_sigint(int) {
  if (g_chat_generating.load()) {
    g_chat_cancel_turn.store(true);
  } else {
    g_chat_exit_requested.store(true);
  }
}

#if defined(_WIN32)
BOOL WINAPI handle_chat_win_ctrl(DWORD ctrl_type) {
  if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) {
    if (g_chat_generating.load()) {
      g_chat_cancel_turn.store(true);
      return TRUE;
    }
    g_chat_exit_requested.store(true);
    return TRUE;
  }
  return FALSE;
}
#endif

bool enable_terminal_ansi_colors() {
  if (std::getenv("NO_COLOR") != nullptr) return false;
#if defined(_WIN32)
  HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
  if (h == INVALID_HANDLE_VALUE || h == nullptr) return false;
  DWORD mode = 0;
  if (!GetConsoleMode(h, &mode)) return false;
  (void)SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
  return true;
#else
  return ::isatty(STDOUT_FILENO) != 0;
#endif
}

bool read_terminal_line_utf8(std::string& out) {
  out.clear();
#if defined(_WIN32)
  HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
  DWORD mode = 0;
  if (hin != INVALID_HANDLE_VALUE && hin != nullptr && GetConsoleMode(hin, &mode)) {
    std::wstring wline;
    wchar_t wbuf[1024];
    while (true) {
      DWORD nread = 0;
      if (!ReadConsoleW(hin, wbuf, 1024, &nread, nullptr)) {
        return false;
      }
      if (nread == 0) {
        if (g_chat_exit_requested.load()) return false;
        return !wline.empty();
      }
      wline.append(wbuf, nread);
      if (!wline.empty() && wline.back() == L'\n') break;
    }
    while (!wline.empty() && (wline.back() == L'\n' || wline.back() == L'\r')) wline.pop_back();
    if (wline.empty()) return true;
    const int need = WideCharToMultiByte(CP_UTF8, 0, wline.data(), static_cast<int>(wline.size()), nullptr, 0, nullptr, nullptr);
    if (need > 0) {
      out.resize(static_cast<size_t>(need));
      (void)WideCharToMultiByte(CP_UTF8, 0, wline.data(), static_cast<int>(wline.size()), out.data(), need, nullptr, nullptr);
    }
    return true;
  }
#endif
  if (!std::getline(std::cin, out)) return false;
  if (!out.empty() && out.back() == '\r') out.pop_back();
  return true;
}

std::string strip_wrapping_quotes(std::string_view sv) {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
  if (sv.size() >= 2 &&
      ((sv.front() == '"' && sv.back() == '"') || (sv.front() == '\'' && sv.back() == '\''))) {
    sv = sv.substr(1, sv.size() - 2);
  }
  return std::string(sv);
}

int cmd_chat(int argc, char** argv) {
  std::string model_path;
  if (const char* em = getenv_axd_vxd("AXD_MODEL", "VXD_MODEL")) model_path = em;
  std::string drafter_arg = "suffix";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
  std::string system_prompt;
  std::string reasoning_effort = "auto";
  int max_ctx = 32768;
  bool auto_ctx = true;  // Default `--ctx auto` up to 32768!
  if (const char* ec = getenv_axd_vxd("AXD_CTX", "VXD_CTX")) {
    max_ctx = axd::cli::parse_ctx_flag(ec, "AXD_CTX", auto_ctx);
  }
  int max_tokens = axd::server::resolve_default_max_tokens();
  float temperature = 0.7f;
  float top_p = 1.0f;
  int top_k = 0;
  float min_p = 0.0f;
  float repeat_penalty = 1.0f;
  float relax_r = 0.0f;
  float relax_r_prose = 0.0f;
  int device = 0;
  std::vector<int> devices_list;
  bool devices_auto = false;
  axd::plan::ParallelPref parallel_pref = axd::plan::ParallelPref::Auto;
  axd::plan::TpLinkMode tp_link_mode = axd::plan::TpLinkMode::Auto;
  std::vector<float> tensor_split;
  bool tensor_split_auto = true;
  std::vector<std::string> lora_specs;
  int threads = 0;
  int spec_m = 0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  bool kv_q8 = true;
  bool kv_fp4 = false;
  bool cli_positional_model_seen = false;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: axd chat [<model.fitq|model.gguf|dir|hf:org/repo>] [--model <path>] [--drafter <path|suffix|none>] [--no-drafter]\n"
          "                [--mmproj <vision.gguf>] [--no-vision] [--lora <adapter.gguf[:scale]>] [--system \"...\"]\n"
          "                [--ctx auto|32768] [--temp 0.7] [--max-tokens 4096] [--spec-m auto|16|32]\n"
          "                [--kv-q8|--kv-f16|--kv-fp4|--kv-mode auto|fp16|int8|fp4]\n"
          "                [--device 0 | --devices 0,1 [--tensor-split auto|75,25]] [--reasoning-effort auto]\n");
      return 0;
    }
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); explicit_drafter = true; no_drafter = (drafter_arg == "none"); }
    else if (a == "--no-drafter") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    else if (a == "--mmproj") { mmproj_path = std::string(next()); explicit_mmproj = true; no_vision = mmproj_path.empty(); }
    else if (a == "--no-vision") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = axd::cli::parse_int_flag(next(), "--vision-vram-layers", -1, 256);
    else if (a == "--vision-tokens") vision_tokens = axd::cli::parse_int_flag(next(), "--vision-tokens", 0, 16384);
    else if (a == "--system") system_prompt = std::string(next());
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (a == "--temp") temperature = axd::cli::parse_float_flag(next(), "--temp", 0.0f, 5.0f);
    else if (a == "--max-tokens") max_tokens = axd::cli::parse_int_flag(next(), "--max-tokens", 1, 1048576);
    else if (a == "--ctx") max_ctx = axd::cli::parse_ctx_flag(next(), "--ctx", auto_ctx);
    else if (a == "--device") { device = axd::cli::parse_int_flag(next(), "--device", 0, 64); devices_list.clear(); devices_auto = false; }
    else if (a == "--devices") parse_devices_arg(next(), devices_list, devices_auto);
    else if (a == "--parallel") parallel_pref = axd::plan::parse_parallel_pref(next());
    else if (a == "--tp-link") tp_link_mode = axd::plan::parse_tp_link_mode(next());
    else if (a == "--tensor-split" || a == "--gpu-share") tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--threads") threads = axd::cli::parse_int_flag(next(), "--threads", 0, 1024);
    else if (a == "--spec-m") {
      const std::string_view sv = next();
      spec_m = (sv == "auto") ? 0 : axd::cli::parse_int_flag(sv, "--spec-m", 0, 32);
    }
    else if (a == "--relax") relax_r = axd::cli::parse_float_flag(next(), "--relax", 0.0f, 10.0f);
    else if (a == "--relax-prose") relax_r_prose = axd::cli::parse_float_flag(next(), "--relax-prose", 0.0f, 10.0f);
    else if (a == "--no-relax") { relax_r = 0.0f; relax_r_prose = 0.0f; }
    else if (a == "--vram-margin-mb" || a == "--wddm-margin-mib") {
      vram_margin_bytes = axd::cli::parse_u64_flag(next(), a, 0, 1048576) * 1024ull * 1024ull;
    }
    else if (a == "--kv-q8") { kv_q8 = true; kv_fp4 = false; }
    else if (a == "--kv-f16") { kv_q8 = false; kv_fp4 = false; }
    else if (a == "--kv-fp4") { kv_q8 = true; kv_fp4 = true; }
    else if (a == "--kv-mode") apply_kv_mode_str(next(), kv_q8, kv_fp4);
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) { model_path = std::string(a); cli_positional_model_seen = true; }
    else {
      static const std::vector<std::string_view> kChatFlags = {
          "--model", "--drafter", "--no-drafter", "--mmproj", "--no-vision", "--vision-mode",
          "--vision-vram-layers", "--vision-tokens", "--system", "--reasoning-effort", "--temp",
          "--max-tokens", "--ctx", "--device", "--devices", "--parallel", "--tp-link", "--tensor-split", "--gpu-share",
          "--lora", "--threads", "--spec-m", "--relax", "--relax-prose", "--no-relax",
          "--vram-margin-mb", "--wddm-margin-mib", "--kv-q8", "--kv-f16", "--kv-fp4", "--kv-mode", "--help"};
      fail_unknown_flag("axd chat", a, kChatFlags);
    }
  }
  (void)tensor_split_auto;
  if (model_path.empty()) vx::fail("axd chat: specify a model path, directory, or hf:org/repo (or --model <path>)");
  if (!auto_ctx && max_ctx < 128) vx::fail("axd chat: --ctx must be >= 128");
  validate_tensor_split_for_devices(devices_list, tensor_split, devices_auto);
  if (!devices_list.empty()) device = devices_list[0];

  vx::probe::Options po;
  if (!devices_auto) {
    po.devices = devices_list.empty() ? std::vector<int>{device} : devices_list;
  }
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  auto hw = axd::plan::envelope_from_probe(pr, device);
  std::vector<uint64_t> dev_vram_free;
  for (int d : devices_list) {
    dev_vram_free.push_back(axd::plan::envelope_from_probe(pr, d).vram_free_bytes);
  }
  uint64_t avail_vram_for_bundle = hw.vram_free_bytes;
  if (dev_vram_free.size() > 1) {
    avail_vram_for_bundle = 0;
    for (uint64_t v : dev_vram_free) avail_vram_for_bundle += v;
  }
  const bool disable_drafter = axd::cli::is_drafter_disabled_by_cli(no_drafter, spec_m);
  (void)resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, disable_drafter,
                                mmproj_path, explicit_mmproj, no_vision, avail_vram_for_bundle);

  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = vx::fitq::FitqFile::is_fitq_path(model_fs_path);
  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    if (fitq1_weights->tokenizer_json_path.empty()) {
      vx::fail("axd chat: missing companion tokenizer.json for FITQ 1.0 model '{}'", model_path);
    }
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  axd::tok::Tokenizer tok(std::move(vocab_cfg));

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  uint64_t drafter_vram_reserve = 0;
  bool use_dflash = false;
  const bool has_drafter_path = has_companion_drafter_path(drafter_arg);
  const bool use_companion = should_load_companion_drafter(drafter_arg, spec_m);
  if (has_drafter_path && !use_companion) {
    std::printf("[DRAFTER] --spec-m 1 disables speculative decoding; skipping drafter '%s'\n", drafter_arg.c_str());
  }
  if (use_companion) {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, 1);
    } else {
      const auto d_bound = axd::model::bind_dense_gguf(*draft_mf);
      drafter_vram_reserve = d_bound.spec.total_model_bytes() + 264ull * 1024 * 1024;
      draft_rw = std::make_unique<axd::ref::RawDenseWeights>(
          axd::ref::load_raw_weights_from_gguf(*draft_mf, d_bound));
    }
  }

  const uint64_t vision_vram_reserve =
      compute_vision_vram_reserve(mmproj_path, vision_mode, model_spec.family);

  int eff_spec_m = (drafter_arg == "none") ? 1 : ((spec_m > 0) ? spec_m : 16);
  bool resolved_tp_nvlink = false;
  bool resolved_tp_p2p = false;
  int resolved_tp_world = 1;
  bool devices_already_resolved = false;
  if (auto_ctx) {
    axd::plan::PlanOptions auto_po;
    auto_po.spec_window_m = eff_spec_m;
    auto_po.kv_fp8_or_q8 = kv_q8;
    auto_po.kv_fp4 = kv_fp4;
    auto_po.parallel_pref = parallel_pref;
    auto_po.tp_link_mode = tp_link_mode;
    auto_po.devices = devices_list;
    auto_po.device_vram_free_bytes = dev_vram_free;
    auto_po.tensor_split = tensor_split;
    auto_po.vision_vram_bytes = vision_vram_reserve;
    auto_po.wddm_margin_bytes = vram_margin_bytes;
    auto drafter_for_ctx = [&](int cand_ctx) -> uint64_t {
      if (use_dflash && draft_mf) return axd::spec::estimate_dflash_vram_bytes(*draft_mf, cand_ctx, 1);
      return drafter_vram_reserve;
    };
    if (devices_auto) {
      resolve_auto_devices_and_context(
          model_spec, pr, auto_po, parallel_pref, tp_link_mode,
          drafter_for_ctx, use_dflash, 32768,
          devices_list, device, resolved_tp_nvlink, max_ctx, &resolved_tp_world, &resolved_tp_p2p);
      devices_already_resolved = true;
      hw = axd::plan::envelope_from_probe(pr, device);
    } else {
      if (devices_list.size() == 2 && parallel_pref != axd::plan::ParallelPref::Pipeline && tensor_split.empty()) {
        auto_po.tp_nvlink = vx::probe::all_pairs_nvlink(devices_list);
        auto_po.tp_p2p = auto_po.tp_nvlink || vx::probe::all_pairs_p2p(devices_list);
        auto_po.tp_keep_full_head_on_rank0 = use_dflash;
      }
      max_ctx = axd::plan::recommend_auto_context_length(model_spec, hw, auto_po, drafter_for_ctx, 32768);
    }
    if (use_dflash && draft_mf) {
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, 1);
    }
    std::printf("[CTX] Auto-selected --ctx %d for %s (kv=%s)\n",
                max_ctx, hw.gpu_name.c_str(), kv_fp4 ? "fp4" : (kv_q8 ? "int8" : "fp16"));
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = eff_spec_m;
  popts.kv_fp8_or_q8 = kv_q8;
  popts.kv_fp4 = kv_fp4;
  popts.parallel_pref = parallel_pref;
  popts.tp_link_mode = tp_link_mode;
  popts.tensor_split = tensor_split;
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  if (devices_auto && !devices_already_resolved) {
    resolve_auto_devices(model_spec, pr, popts, parallel_pref, tp_link_mode,
                         drafter_vram_reserve, use_dflash, devices_list, device,
                         resolved_tp_nvlink, &resolved_tp_world, &resolved_tp_p2p);
    hw = axd::plan::envelope_from_probe(pr, device);
  }
  if (devices_auto) popts.tp_world = resolved_tp_world;
  axd::plan::validate_parallel_devices(parallel_pref, devices_list, "axd chat");
  if (!devices_auto && devices_list.size() == 2 && parallel_pref != axd::plan::ParallelPref::Pipeline) {
    resolved_tp_nvlink = vx::probe::all_pairs_nvlink(devices_list);
    resolved_tp_p2p = resolved_tp_nvlink || vx::probe::all_pairs_p2p(devices_list);
  }
  popts.devices = devices_list;
  popts.device_vram_free_bytes.clear();
  for (int d : devices_list) {
    popts.device_vram_free_bytes.push_back(axd::plan::envelope_from_probe(pr, d).vram_free_bytes);
  }
  popts.tp_nvlink = resolved_tp_nvlink;
  popts.tp_p2p = resolved_tp_p2p;
  popts.tp_keep_full_head_on_rank0 = (devices_list.size() == 2 && parallel_pref != axd::plan::ParallelPref::Pipeline && use_dflash);
  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);
  if ((use_dflash || use_companion) && splan.drafter_vram_bytes == 0) {
    std::printf("[DRAFTER] Insufficient VRAM for '%s' at --ctx %d; falling back to suffix drafter\n",
                drafter_arg.c_str(), max_ctx);
    use_dflash = false;
    draft_mf.reset();
    draft_rw.reset();
    drafter_vram_reserve = 0;
  }

  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices_list;
  ecfg.parallel_pref = parallel_pref;
  ecfg.tp_link_mode = tp_link_mode;
  ecfg.tp_keep_full_head_on_rank0 = popts.tp_keep_full_head_on_rank0;
  ecfg.max_context = max_ctx;
  ecfg.kv_fp4 = kv_fp4;
  ecfg.cpu_threads = threads;
  ecfg.lora_adapters = load_lora_specs(lora_specs, model_spec);
  ecfg.reserved_vram_after_engine = drafter_vram_reserve + vision_vram_reserve;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng;
  if (is_fitq1_model) {
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  if (use_dflash && draft_mf) {
    dflash_eng = maybe_create_dflash_drafter(
        "axd chat", parallel_pref, draft_mf, *target_eng, device, max_ctx, 1,
        drafter_vram_reserve, use_dflash, &eff_spec_m);
  } else if (use_companion && draft_rw) {
    const auto dplan = build_companion_drafter_plan(
        draft_rw->spec, hw, splan, max_ctx, kv_q8, vram_margin_bytes);
    const auto decfg = make_companion_drafter_config(ecfg, device, vision_vram_reserve);
    draft_eng = std::make_unique<axd::engine::HybridDenseEngine>(*draft_rw, dplan, decfg);
    draft_rw.reset();
    draft_mf.reset();
  }

  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
  if (!mmproj_path.empty()) {
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = device;
    vcfg.offload_mode = vision_mode;
    vcfg.explicit_vram_layers = vision_vram_layers;
    vcfg.vram_margin_bytes = vram_margin_bytes;
    vcfg.max_soft_tokens = vision_tokens;
    if (target_eng->spec().family == axd::model::Family::Gemma4) {
      vcfg.max_soft_tokens_cap = target_eng->stats().max_batch;
    }
    vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
  }

  axd::spec::ContinuousBatchScheduler sched(*target_eng, draft_eng.get(), dflash_eng.get());
  const auto extra_eos = axd::server::collect_model_extra_eos(model_spec, tok);
  const bool is_muse = (model_spec.family == axd::model::Family::MuseGlimmer);
  const bool is_gemma4 = (model_spec.family == axd::model::Family::Gemma4);
  const int32_t m_start = is_muse ? tok.find_token_id("<|start|>") : -1;
  const int32_t m_eom = is_muse ? tok.find_token_id("<|eom|>") : -1;
  const int32_t m_msg = is_muse ? tok.find_token_id("<|message|>") : -1;
  axd::server::Gemma4ControlTokens g4_ctrl;
  if (is_gemma4) {
    g4_ctrl.channel_open_id = tok.find_token_id("<|channel>");
    g4_ctrl.channel_close_id = tok.find_token_id("<channel|>");
    g4_ctrl.tool_call_open_id = tok.find_token_id("<|tool_call>");
    g4_ctrl.tool_call_close_id = tok.find_token_id("<tool_call|>");
    g4_ctrl.tool_resp_open_id = tok.find_token_id("<|tool_response>");
    g4_ctrl.tool_resp_close_id = tok.find_token_id("<tool_response|>");
    g4_ctrl.quote_escape_id = tok.find_token_id("<|\"|>");
  }
  const auto think_ids = axd::server::ThinkSpecialIds::resolve(tok);

  const bool ansi = enable_terminal_ansi_colors();
  const char* c_reset = ansi ? "\x1b[0m" : "";
  const char* c_user = ansi ? "\x1b[1;36m" : "";
  const char* c_asst = ansi ? "\x1b[1;32m" : "";
  const char* c_dim = ansi ? "\x1b[2;37m" : "";
  const char* c_warn = ansi ? "\x1b[33m" : "";

  std::vector<axd::server::ChatMessage> history;
  if (!system_prompt.empty()) {
    history.push_back(axd::server::ChatMessage{"system", system_prompt, "", "", "", {}, {}});
  }
  std::vector<std::shared_ptr<const axd::vision::VisionEncodeResult>> conv_images;
  std::vector<std::shared_ptr<const axd::vision::VisionEncodeResult>> pending_turn_images;
  std::vector<std::string> pending_turn_image_srcs;
  uint64_t total_gen = 0, total_cached = 0, total_turns = 0;
  double total_gen_ms = 0.0;
  axd::spec::SpecResult last_res;
  int last_prompt_len = 0;
  bool force_fresh_kv = false;

  g_chat_generating.store(false);
  g_chat_cancel_turn.store(false);
  g_chat_exit_requested.store(false);
  std::signal(SIGINT, handle_chat_sigint);
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_chat_win_ctrl, TRUE);
#endif

  std::printf("\n%s[AXD CHAT v0.8.1]%s Model='%s' | kv=%s | ctx=%d | spec_m=%d | Ctrl+C cancels generation\n",
              c_asst, c_reset, model_spec.name.c_str(),
              kv_fp4 ? "fp4" : (kv_q8 ? "int8" : "fp16"), max_ctx, eff_spec_m);
  std::printf("%sType /help for slash commands, end line with \\ or wrap with \"\"\" for multiline input.%s\n",
              c_dim, c_reset);

  auto run_generation_turn = [&](bool revert_last_user_on_overflow = false) {
    axd::server::ChatFormatOptions fopts;
    fopts.reasoning_effort = reasoning_effort;
    fopts.template_hint = model_spec.chat_template_hint;
    if (is_muse) {
      fopts.enable_thinking = (reasoning_effort == "auto")
                                  ? axd::server::should_use_muse_thinking_auto(history, false)
                                  : (reasoning_effort != "none" && reasoning_effort != "off");
    } else {
      fopts.enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
    }

    axd::server::MuseInitialChannel init_ch = axd::server::MuseInitialChannel::User;
    std::vector<int32_t> prompt_ids;
    std::vector<axd::engine::MultimodalEmbedSpan> mm_spans;

    // Non-destructive rolling context trim: probe on temporary copies first so an oversized new input
    // NEVER wipes prior conversation history or attached images!
    auto cand_hist = history;
    auto cand_imgs = conv_images;
    int trimmed_turns = 0;
    while (true) {
      const std::string prompt_str = axd::server::format_chat_messages(model_spec.family, cand_hist, fopts, &init_ch);
      prompt_ids = tok.encode(prompt_str);
      mm_spans.clear();
      if (vision_eng && !cand_imgs.empty()) {
        std::vector<int32_t> exp_ids;
        axd::server::expand_vision_placeholders(prompt_ids, cand_imgs, vision_eng->spec(), exp_ids, mm_spans);
        prompt_ids = std::move(exp_ids);
      }
      if (static_cast<int>(prompt_ids.size()) + 64 <= max_ctx) break;
      const size_t first_non_sys = (!cand_hist.empty() && cand_hist[0].role == "system") ? 1 : 0;
      if (cand_hist.size() <= first_non_sys + 1) {
        std::printf("%s[CHAT] Input (%zu tokens) exceeds --ctx %d; existing conversation preserved.%s\n",
                    c_warn, prompt_ids.size(), max_ctx, c_reset);
        if (revert_last_user_on_overflow && !history.empty() && history.back().role == "user") {
          const size_t n_rev_imgs = history.back().images.size();
          history.pop_back();
          if (n_rev_imgs > 0 && n_rev_imgs <= conv_images.size()) {
            conv_images.resize(conv_images.size() - n_rev_imgs);
          }
        }
        return;
      }
      size_t drop_imgs = cand_hist[first_non_sys].images.size();
      cand_hist.erase(cand_hist.begin() + static_cast<ptrdiff_t>(first_non_sys));
      if (first_non_sys < cand_hist.size() && cand_hist[first_non_sys].role == "assistant") {
        drop_imgs += cand_hist[first_non_sys].images.size();
        cand_hist.erase(cand_hist.begin() + static_cast<ptrdiff_t>(first_non_sys));
      }
      if (drop_imgs > 0 && drop_imgs <= cand_imgs.size()) {
        cand_imgs.erase(cand_imgs.begin(), cand_imgs.begin() + static_cast<ptrdiff_t>(drop_imgs));
      }
      ++trimmed_turns;
    }
    if (trimmed_turns > 0) {
      history = std::move(cand_hist);
      conv_images = std::move(cand_imgs);
      force_fresh_kv = true;
      std::printf("%s[CHAT] Context window trimmed %d oldest turn(s) to stay within --ctx %d.%s\n",
                  c_warn, trimmed_turns, max_ctx, c_reset);
    }

    const int avail = max_ctx - static_cast<int>(prompt_ids.size()) - 16;
    if (avail < 1) {
      std::printf("%s[CHAT] Context limit reached (%zu/%d); run /clear.%s\n",
                  c_warn, prompt_ids.size(), max_ctx, c_reset);
      return;
    }

    std::string acc_content, acc_reasoning;
    bool printed_think_hdr = false, printed_ans_hdr = false;
    axd::server::ThinkTagStreamParser think_parser(false);
    axd::tok::StreamDecoder sdec(tok);
    std::unique_ptr<axd::server::MuseOutputStreamParser> mparser;
    std::unique_ptr<axd::server::Gemma4OutputStreamParser> g4parser;
    if (is_muse) {
      mparser = std::make_unique<axd::server::MuseOutputStreamParser>(tok, m_start, m_eom, m_msg, init_ch);
    } else if (is_gemma4) {
      g4parser = std::make_unique<axd::server::Gemma4OutputStreamParser>(&tok, g4_ctrl, /*parse_channels=*/true);
    }

    auto emit_r = [&](std::string_view r) {
      if (r.empty()) return;
      if (!printed_think_hdr) {
        std::printf("\n%s[Thinking] ", c_dim);
        printed_think_hdr = true;
      }
      acc_reasoning += r;
      std::fwrite(r.data(), 1, r.size(), stdout);
      std::fflush(stdout);
    };
    auto emit_c = [&](std::string_view c) {
      if (c.empty()) return;
      if (!printed_ans_hdr) {
        if (printed_think_hdr) std::printf("%s\n\n", c_reset);
        else std::printf("\n");
        std::printf("%sAssistant>%s ", c_asst, c_reset);
        printed_ans_hdr = true;
      }
      acc_content += c;
      std::fwrite(c.data(), 1, c.size(), stdout);
      std::fflush(stdout);
    };

    axd::spec::BatchRequest breq{};
    breq.prompt_tokens = prompt_ids;
    breq.max_new_tokens = std::min(max_tokens, avail);
    breq.eos_id = tok.eos_id();
    breq.allow_prefix_cache = !force_fresh_kv;
    force_fresh_kv = false;
    breq.cfg.window_size = eff_spec_m;
    breq.cfg.temperature = temperature;
    breq.cfg.top_p = top_p;
    breq.cfg.top_k = top_k;
    breq.cfg.min_p = min_p;
    breq.cfg.repetition_penalty = repeat_penalty;
    breq.cfg.relax_r = (temperature <= 0.0f) ? relax_r : 0.0f;
    breq.cfg.relax_r_prose = (temperature <= 0.0f) ? relax_r_prose : 0.0f;
    breq.cfg.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    breq.cfg.extra_eos_ids = extra_eos;
    breq.cfg.tokenizer = &tok;
    breq.cfg.mm_spans = std::move(mm_spans);
    breq.is_cancelled = [&]() -> bool { return g_chat_cancel_turn.load(); };
    breq.on_token = [&](int32_t tid, const axd::spec::TokenLogprobInfo*) -> bool {
      if (g_chat_cancel_turn.load()) return false;
      if (mparser) {
        axd::server::MuseParsedChunk ch;
        mparser->push_token(tid, ch);
        emit_r(ch.reasoning_delta);
        emit_c(ch.content_delta);
        return !g_chat_cancel_turn.load();
      }
      if (g4parser) {
        axd::server::MuseParsedChunk ch;
        g4parser->push_token(tid, ch);
        emit_r(ch.reasoning_delta);
        emit_c(ch.content_delta);
        return !g_chat_cancel_turn.load();
      }
      std::string r_d, c_d;
      think_parser.push_token(tid, think_ids, sdec, r_d, c_d);
      emit_r(r_d);
      emit_c(c_d);
      return !g_chat_cancel_turn.load();
    };

    g_chat_cancel_turn.store(false);
    g_chat_generating.store(true);
    last_prompt_len = static_cast<int>(prompt_ids.size());
    const auto job_res = sched.run(std::move(breq));
    g_chat_generating.store(false);
    const bool was_cancelled = g_chat_cancel_turn.exchange(false) || job_res.cancelled;

    if (!job_res.error.empty()) {
      if (printed_think_hdr && !printed_ans_hdr) std::printf("%s", c_reset);
      std::printf("\n%s[ERROR] %s%s\n", c_warn, job_res.error.c_str(), c_reset);
      if (revert_last_user_on_overflow && !history.empty() && history.back().role == "user") {
        const size_t n_err_imgs = history.back().images.size();
        history.pop_back();
        if (n_err_imgs > 0 && n_err_imgs <= conv_images.size()) {
          conv_images.resize(conv_images.size() - n_err_imgs);
        }
      }
      return;
    }
    if (mparser) {
      axd::server::MuseParsedChunk tail;
      mparser->finish(tail);
      emit_r(tail.reasoning_delta);
      emit_c(tail.content_delta);
    } else if (g4parser) {
      axd::server::MuseParsedChunk tail;
      g4parser->finish(tail);
      emit_r(tail.reasoning_delta);
      emit_c(tail.content_delta);
    } else {
      const std::string rem = sdec.flush();
      std::string r1, c1, r2, c2;
      if (!rem.empty()) think_parser.push(rem, r1, c1);
      think_parser.finish(r2, c2);
      emit_r(r1 + r2);
      emit_c(c1 + c2);
    }
    if (printed_think_hdr && !printed_ans_hdr) std::printf("%s", c_reset);
    if (was_cancelled) {
      std::printf("\n%s[Cancelled]%s", c_warn, c_reset);
    }

    last_res = job_res.spec;
    if (!acc_content.empty() || !acc_reasoning.empty()) {
      history.push_back(axd::server::ChatMessage{"assistant", acc_content, acc_reasoning, "", "", {}, {}});
    }
    total_turns += 1;
    total_gen += job_res.spec.tokens.size();
    total_cached += static_cast<uint64_t>(std::max(0, job_res.spec.reused_prefix_tokens));
    total_gen_ms += job_res.spec.gen_ms;
    std::printf("\n%s  [%.1f tok/s | E[tau]=%.2f | TTFT=%.1f ms | KV reused=%d/%d]%s\n",
                c_dim, job_res.spec.tok_per_sec(), job_res.spec.mean_tau(), job_res.spec.prefill_ms,
                job_res.spec.reused_prefix_tokens, last_prompt_len, c_reset);
  };

  std::string line;
  bool idle_ctrl_c_warned = false;
  while (true) {
    if (g_chat_exit_requested.exchange(false)) {
      if (idle_ctrl_c_warned) {
        std::printf("\n");
        break;
      }
      idle_ctrl_c_warned = true;
      std::printf("\n%s(Press Ctrl+C again or type /exit to quit)%s\n", c_warn, c_reset);
    }
    std::printf("\n%sYou>%s ", c_user, c_reset);
    std::fflush(stdout);
    if (!read_terminal_line_utf8(line)) {
      if (g_chat_exit_requested.load()) continue;
      std::printf("\n");
      break;
    }
    idle_ctrl_c_warned = false;
    if (line.empty()) continue;

    // Multiline input (`"""` block or trailing `\`):
    if (line == "\"\"\"") {
      std::string block;
      std::string sub;
      while (true) {
        std::printf("%s...>%s ", c_dim, c_reset);
        std::fflush(stdout);
        if (!read_terminal_line_utf8(sub) || sub == "\"\"\"") break;
        if (!block.empty()) block.push_back('\n');
        block += sub;
      }
      line = std::move(block);
      if (line.empty()) continue;
    } else {
      while (!line.empty() && line.back() == '\\') {
        line.pop_back();
        std::printf("%s...>%s ", c_dim, c_reset);
        std::fflush(stdout);
        std::string cont;
        if (!read_terminal_line_utf8(cont)) break;
        line.push_back('\n');
        line += cont;
      }
    }

    if (line == "/exit" || line == "/quit") break;
    if (line == "/help") {
      std::printf(
          "  /image <path_or_url>         : attach an image to your next message (drag-drop quotes auto-stripped)\n"
          "  /system <prompt>             : set system prompt and reset chat history\n"
          "  /clear | /reset              : reset chat history & KV cache\n"
          "  /retry | /regen              : regenerate the last assistant response\n"
          "  /undo                        : remove the last user + assistant turn\n"
          "  /temp <0..2>                 : set temperature (current: %.2f)\n"
          "  /top-p <0..1>                : set top_p (current: %.2f)\n"
          "  /top-k <0..1000>             : set top_k (current: %d)\n"
          "  /min-p <0..0.99>             : set min_p (current: %.2f)\n"
          "  /repeat-penalty <0.5..3>     : set repetition penalty (current: %.2f)\n"
          "  /max-tokens <N>              : set max generation tokens (current: %d)\n"
          "  /thinking|/reasoning <mode>  : set reasoning effort (current: %s)\n"
          "  /save <file.json>            : save conversation history to JSON\n"
          "  /load <file.json>            : load conversation history from JSON\n"
          "  /context                     : show context usage, turn count, and active settings\n"
          "  /stats                       : show latency, tok/s, E[tau], and cumulative KV reuse\n"
          "  /exit | /quit                : quit interactive REPL\n",
          temperature, top_p, top_k, min_p, repeat_penalty, max_tokens, reasoning_effort.c_str());
      continue;
    }
    if (line == "/clear" || line == "/reset") {
      history.clear();
      if (!system_prompt.empty()) history.push_back(axd::server::ChatMessage{"system", system_prompt, "", "", "", {}, {}});
      conv_images.clear();
      pending_turn_images.clear();
      pending_turn_image_srcs.clear();
      force_fresh_kv = true;
      std::printf("[CHAT] History and KV cache cleared.\n");
      continue;
    }
    if (line.starts_with("/system ")) {
      system_prompt = line.substr(8);
      history.clear();
      history.push_back(axd::server::ChatMessage{"system", system_prompt, "", "", "", {}, {}});
      conv_images.clear();
      pending_turn_images.clear();
      pending_turn_image_srcs.clear();
      force_fresh_kv = true;
      std::printf("[CHAT] System prompt updated; conversation reset.\n");
      continue;
    }
    if (line.starts_with("/temp ")) {
      try { temperature = axd::cli::parse_float_flag(line.substr(6), "/temp", 0.0f, 5.0f); std::printf("[CHAT] temperature = %.2f\n", temperature); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/top-p ")) {
      try { top_p = axd::cli::parse_float_flag(line.substr(7), "/top-p", 0.001f, 1.0f); std::printf("[CHAT] top_p = %.2f\n", top_p); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/top-k ")) {
      try { top_k = axd::cli::parse_int_flag(line.substr(7), "/top-k", 0, 100000); std::printf("[CHAT] top_k = %d\n", top_k); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/min-p ")) {
      try { min_p = axd::cli::parse_float_flag(line.substr(7), "/min-p", 0.0f, 0.999f); std::printf("[CHAT] min_p = %.3f\n", min_p); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/repeat-penalty ")) {
      try { repeat_penalty = axd::cli::parse_float_flag(line.substr(16), "/repeat-penalty", 0.1f, 10.0f); std::printf("[CHAT] repeat_penalty = %.2f\n", repeat_penalty); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/max-tokens ")) {
      try { max_tokens = axd::cli::parse_int_flag(line.substr(12), "/max-tokens", 1, max_ctx); std::printf("[CHAT] max_tokens = %d\n", max_tokens); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/reasoning ") || line.starts_with("/thinking ")) {
      const size_t sp = line.find(' ');
      reasoning_effort = strip_wrapping_quotes(line.substr(sp + 1));
      std::printf("[CHAT] reasoning_effort = %s\n", reasoning_effort.c_str());
      continue;
    }
    if (line == "/undo") {
      const size_t min_sz = (!history.empty() && history[0].role == "system") ? 1 : 0;
      if (history.size() <= min_sz) {
        std::printf("[CHAT] Nothing to undo.\n");
        continue;
      }
      size_t popped_imgs = 0;
      if (history.back().role == "assistant") {
        popped_imgs += history.back().images.size();
        history.pop_back();
      }
      if (history.size() > min_sz && history.back().role == "user") {
        popped_imgs += history.back().images.size();
        history.pop_back();
      }
      if (popped_imgs > 0) {
        if (popped_imgs <= conv_images.size()) {
          conv_images.resize(conv_images.size() - popped_imgs);
        } else {
          conv_images.clear();
        }
      }
      force_fresh_kv = true;
      std::printf("[CHAT] Removed last turn (%zu messages remaining).\n", history.size());
      continue;
    }
    if (line == "/retry" || line == "/regen") {
      if (!history.empty() && history.back().role == "assistant") {
        const size_t n_asst_imgs = history.back().images.size();
        history.pop_back();
        if (n_asst_imgs > 0 && n_asst_imgs <= conv_images.size()) {
          conv_images.resize(conv_images.size() - n_asst_imgs);
        }
      }
      if (history.empty() || history.back().role != "user") {
        std::printf("[CHAT] No previous user message to retry.\n");
        continue;
      }
      force_fresh_kv = true;
      run_generation_turn(/*revert_last_user_on_overflow=*/false);
      continue;
    }
    if (line == "/context") {
      std::printf("[CONTEXT] messages=%zu | last_prompt=%d / %d tok (%.1f%%) | kv=%s | temp=%.2f top_p=%.2f top_k=%d min_p=%.2f rep=%.2f thinking=%s\n",
                  history.size(), last_prompt_len, max_ctx,
                  max_ctx > 0 ? (100.0 * last_prompt_len / max_ctx) : 0.0,
                  kv_fp4 ? "fp4" : (kv_q8 ? "int8" : "fp16"),
                  temperature, top_p, top_k, min_p, repeat_penalty, reasoning_effort.c_str());
      continue;
    }
    if (line == "/stats") {
      const double avg_tps = total_gen_ms > 0.0 ? (total_gen * 1000.0 / total_gen_ms) : 0.0;
      std::printf("[STATS] turns=%llu | generated=%llu tok | avg_decode=%.1f tok/s | cached_prefix=%llu tok | last=%.2f tok/s (E[tau]=%.2f)\n",
                  static_cast<unsigned long long>(total_turns),
                  static_cast<unsigned long long>(total_gen),
                  avg_tps,
                  static_cast<unsigned long long>(total_cached),
                  last_res.tok_per_sec(), last_res.mean_tau());
      continue;
    }
    if (line.starts_with("/save ")) {
      const std::string out_p = strip_wrapping_quotes(line.substr(6));
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("model").value(model_spec.name);
      jw.key("messages").begin_array();
      for (const auto& m : history) {
        jw.begin_object();
        jw.key("role").value(m.role);
        jw.key("content").value(m.content);
        if (!m.reasoning_content.empty()) jw.key("reasoning_content").value(m.reasoning_content);
        if (!m.images.empty()) {
          jw.key("images").begin_array();
          for (const auto& src : m.images) jw.value(src);
          jw.end_array();
        }
        jw.end_object();
      }
      jw.end_array();
      jw.end_object();
      std::ofstream ofs(vx::platform::utf8_path(out_p), std::ios::binary | std::ios::trunc);
      if (!ofs) std::printf("[CHAT] Failed to open '%s' for writing.\n", out_p.c_str());
      else {
        const std::string s = jw.str();
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
        std::printf("[CHAT] Saved %zu messages to '%s'.\n", history.size(), out_p.c_str());
      }
      continue;
    }
    if (line.starts_with("/load ")) {
      const std::string p = strip_wrapping_quotes(line.substr(6));
      std::ifstream in(vx::platform::utf8_path(p), std::ios::binary);
      if (!in) {
        std::printf("[CHAT] Cannot open '%s'.\n", p.c_str());
        continue;
      }
      std::ostringstream ss;
      ss << in.rdbuf();
      try {
        const auto root = axd::server::JsonValue::parse(ss.str());
        const axd::server::JsonValue* msgs = nullptr;
        if (root.is_array()) msgs = &root;
        else if (root.is_object()) msgs = root.find("messages");
        if (!msgs || !msgs->is_array()) vx::fail("Missing 'messages' array");
        std::vector<axd::server::ChatMessage> new_history;
        std::vector<std::shared_ptr<const axd::vision::VisionEncodeResult>> new_conv_images;
        for (const auto& item : msgs->arr) {
          if (!item.is_object()) continue;
          axd::server::ChatMessage m;
          m.role = item.find("role") ? item.find("role")->as_string("user") : "user";
          m.content = item.find("content") ? item.find("content")->as_string("") : "";
          if (const auto* rc = item.find("reasoning_content"); rc && rc->is_string()) m.reasoning_content = rc->str;
          if (const auto* imgs = item.find("images"); imgs && imgs->is_array()) {
            for (const auto& im : imgs->arr) {
              if (im.is_string() && !im.str.empty()) m.images.push_back(im.str);
            }
          }
          size_t sentinels = 0;
          for (size_t pos = 0; (pos = m.content.find(axd::server::kImagePlaceholderSentinel, pos)) != std::string::npos;
               pos += axd::server::kImagePlaceholderSentinel.size()) {
            ++sentinels;
          }
          if (sentinels != m.images.size()) {
            vx::fail("Saved message has {} image placeholder(s) but {} image source(s); cannot safely restore",
                     sentinels, m.images.size());
          }
          if (!m.images.empty()) {
            if (!vision_eng) {
              vx::fail("Conversation contains images; restart `axd chat` with `--mmproj <vision.gguf>` to load");
            }
            for (const auto& src : m.images) {
              new_conv_images.push_back(std::make_shared<axd::vision::VisionEncodeResult>(
                  vision_eng->encode_source(src, /*allow_local_files=*/true, /*allow_remote_urls=*/true)));
            }
          }
          new_history.push_back(std::move(m));
        }
        history = std::move(new_history);
        conv_images = std::move(new_conv_images);
        pending_turn_images.clear();
        pending_turn_image_srcs.clear();
        force_fresh_kv = true;
        std::printf("[CHAT] Loaded %zu messages (%zu image(s)) from '%s'.\n",
                    history.size(), conv_images.size(), p.c_str());
      } catch (const std::exception& e) {
        std::printf("[CHAT] Failed to load '%s': %s (existing conversation preserved)\n", p.c_str(), e.what());
      }
      continue;
    }
    if (line.starts_with("/image ")) {
      if (!vision_eng) {
        std::printf("[CHAT] Vision is not active (start `axd chat` with `--mmproj <vision.gguf>` or a vision bundle dir).\n");
        continue;
      }
      const std::string img_src = strip_wrapping_quotes(line.substr(7));
      try {
        auto enc = std::make_shared<axd::vision::VisionEncodeResult>(
            vision_eng->encode_source(img_src, /*allow_local_files=*/true, /*allow_remote_urls=*/true));
        std::printf("[VISION] Attached '%s' (%dx%d grid, %d tokens, %.1f ms)\n",
                    img_src.c_str(), enc->grid_h, enc->grid_w, enc->num_merged_tokens, enc->encode_ms);
        pending_turn_images.push_back(std::move(enc));
        pending_turn_image_srcs.push_back(img_src);
      } catch (const std::exception& e) {
        std::printf("[VISION] Failed to load/encode '%s': %s\n", img_src.c_str(), e.what());
      }
      continue;
    }

    axd::server::ChatMessage um;
    um.role = "user";
    std::string prefix;
    for (size_t k = 0; k < pending_turn_images.size(); ++k) {
      prefix += axd::server::kImagePlaceholderSentinel;
    }
    um.content = prefix + line;
    um.images = pending_turn_image_srcs;
    history.push_back(std::move(um));

    for (auto& im : pending_turn_images) conv_images.push_back(std::move(im));
    pending_turn_images.clear();
    pending_turn_image_srcs.clear();

    run_generation_turn(/*revert_last_user_on_overflow=*/true);
  }
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_chat_win_ctrl, FALSE);
#endif
  return 0;
}

int cmd_bench_serve(int argc, char** argv) {
  std::string model_path;
  std::string drafter_arg = "none";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string prompt_file;
  std::vector<int> concurrencies = {1, 4, 8, 16};
  int max_slots = 0;
  int paged_kv_tokens = 0;
  int prefill_chunk = axd::engine::kPrefillChunkSize;
  int max_tokens = 256;
  int max_ctx = 4096;
  bool auto_ctx = false;
  int reps = 3;
  int spec_m = 16;
  float temperature = 0.0f;
  int device = 0;
  std::vector<int> devices_list;
  bool devices_auto = false;
  axd::plan::ParallelPref parallel_pref = axd::plan::ParallelPref::Auto;
  axd::plan::TpLinkMode tp_link_mode = axd::plan::TpLinkMode::Auto;
  std::vector<float> tensor_split;
  bool tensor_split_auto = true;
  std::vector<std::string> lora_specs;
  int threads = 0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  bool kv_q8 = true;
  bool kv_fp4 = false;
  bool verify_parity = false;
  bool use_chat = true;
  int shared_prefix_repeats = 0;
  std::string reasoning_effort = "none";
  bool cli_positional_model_seen = false;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: axd bench-serve [<model.fitq|model.gguf|dir|hf:org/repo>] --prompt-file <structured_c16.json>\n"
          "                       [--drafter <dflash2.gguf|none>] [--no-drafter] [--concurrency 1,4,8,16]\n"
          "                       [--max-slots 16] [--paged-kv-tokens 0] [--prefill-chunk 512]\n"
          "                       [--max-tokens 256] [--ctx auto|4096] [--temp 0.0] [--reps 3] [--verify-parity]\n"
          "                       [--kv-q8|--kv-f16|--kv-fp4|--kv-mode auto|fp16|int8|fp4]\n"
          "                       [--device 0 | --devices 0,1 [--tensor-split auto|75,25]]\n");
      return 0;
    }
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); explicit_drafter = true; no_drafter = (drafter_arg == "none"); }
    else if (a == "--no-drafter") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    else if (a == "--prompt-file") prompt_file = std::string(next());
    else if (a == "--concurrency") concurrencies = parse_int_csv(next(), "--concurrency", 1, axd::cli::kMaxBenchServeConcurrency);
    else if (a == "--max-slots") max_slots = axd::cli::parse_int_flag(next(), "--max-slots", 1, axd::engine::kMaxBatchSlots);
    else if (a == "--paged-kv-tokens") paged_kv_tokens = axd::cli::parse_int_flag(next(), "--paged-kv-tokens", 0, 16777216);
    else if (a == "--prefill-chunk") prefill_chunk = axd::cli::parse_int_flag(next(), "--prefill-chunk", 32, axd::engine::kPrefillChunkSize);
    else if (a == "--max-tokens") max_tokens = axd::cli::parse_int_flag(next(), "--max-tokens", 1, 1048576);
    else if (a == "--ctx") max_ctx = axd::cli::parse_ctx_flag(next(), "--ctx", auto_ctx);
    else if (a == "--reps") reps = axd::cli::parse_int_flag(next(), "--reps", 1, 10000);
    else if (a == "--spec-m") spec_m = axd::cli::parse_int_flag(next(), "--spec-m", 1, 32);
    else if (a == "--temp") temperature = axd::cli::parse_float_flag(next(), "--temp", 0.0f, 5.0f);
    else if (a == "--no-relax") {}  // ContinuousBatchScheduler is always 100% strict lossless
    else if (a == "--verify-parity") verify_parity = true;
    else if (a == "--chat") use_chat = true;
    else if (a == "--no-chat") use_chat = false;
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (a == "--shared-prefix-repeats") shared_prefix_repeats = axd::cli::parse_int_flag(next(), "--shared-prefix-repeats", 0, 1000);
    else if (a == "--device") { device = axd::cli::parse_int_flag(next(), "--device", 0, 64); devices_list.clear(); devices_auto = false; }
    else if (a == "--devices") parse_devices_arg(next(), devices_list, devices_auto);
    else if (a == "--parallel") parallel_pref = axd::plan::parse_parallel_pref(next());
    else if (a == "--tp-link") tp_link_mode = axd::plan::parse_tp_link_mode(next());
    else if (a == "--tensor-split" || a == "--gpu-share") tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--threads") threads = axd::cli::parse_int_flag(next(), "--threads", 0, 1024);
    else if (a == "--vram-margin-mb" || a == "--wddm-margin-mib") {
      vram_margin_bytes = axd::cli::parse_u64_flag(next(), a, 0, 1048576) * 1024ull * 1024ull;
    }
    else if (a == "--kv-q8") { kv_q8 = true; kv_fp4 = false; }
    else if (a == "--kv-f16") { kv_q8 = false; kv_fp4 = false; }
    else if (a == "--kv-fp4") { kv_q8 = true; kv_fp4 = true; }
    else if (a == "--kv-mode") apply_kv_mode_str(next(), kv_q8, kv_fp4);
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) { model_path = std::string(a); cli_positional_model_seen = true; }
    else {
      static const std::vector<std::string_view> kBenchServeFlags = {
          "--model", "--drafter", "--no-drafter", "--prompt-file", "--concurrency", "--max-slots",
          "--parallel", "--paged-kv-tokens", "--prefill-chunk", "--max-tokens", "--ctx", "--reps",
          "--spec-m", "--temp", "--no-relax", "--verify-parity", "--chat", "--no-chat",
          "--reasoning-effort", "--shared-prefix-repeats", "--device", "--devices", "--tp-link", "--tensor-split",
          "--gpu-share", "--lora", "--threads", "--vram-margin-mb", "--wddm-margin-mib", "--kv-q8",
          "--kv-f16", "--kv-fp4", "--kv-mode", "--help"};
      fail_unknown_flag("axd bench-serve", a, kBenchServeFlags);
    }
  }
  (void)tensor_split_auto;
  if (model_path.empty()) vx::fail("axd bench-serve: --model (or positional model/dir) is required");
  if (prompt_file.empty()) vx::fail("axd bench-serve: --prompt-file is required");
  validate_tensor_split_for_devices(devices_list, tensor_split, devices_auto);
  if (concurrencies.empty()) concurrencies = {1, 4, 8, 16};
  int max_c = 1;
  for (int c : concurrencies) max_c = std::max(max_c, c);
  if (max_slots <= 0) max_slots = std::min(axd::engine::kMaxBatchSlots, max_c);
  if (!devices_list.empty()) device = devices_list[0];

  const auto items = load_prompt_items(prompt_file);
  if (items.empty()) vx::fail("axd bench-serve: no prompts loaded from '{}'", prompt_file);

  vx::probe::Options po;
  if (!devices_auto) {
    po.devices = devices_list.empty() ? std::vector<int>{device} : devices_list;
  }
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  auto hw = axd::plan::envelope_from_probe(pr, device);
  std::vector<uint64_t> dev_vram_free;
  for (int d : devices_list) dev_vram_free.push_back(axd::plan::envelope_from_probe(pr, d).vram_free_bytes);
  std::string dummy_mm;
  const bool disable_drafter = axd::cli::is_drafter_disabled_by_cli(no_drafter, spec_m);
  if (has_companion_drafter_path(drafter_arg) && disable_drafter) {
    std::printf("[DRAFTER] %s disables speculative decoding; skipping drafter '%s'\n",
                no_drafter ? "--no-drafter" : "--spec-m 1", drafter_arg.c_str());
  }
  (void)resolve_cli_model_input(model_path, drafter_arg, /*explicit_drafter=*/true, disable_drafter,
                                dummy_mm, /*explicit_mmproj=*/true, /*no_vision=*/true, hw.vram_free_bytes);

  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = vx::fitq::FitqFile::is_fitq_path(model_fs_path);
  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  axd::tok::Tokenizer tok(std::move(vocab_cfg));

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  uint64_t drafter_vram_reserve = 0;
  bool use_dflash = false;
  const bool has_drafter_path = has_companion_drafter_path(drafter_arg);
  const bool use_companion = should_load_companion_drafter(drafter_arg, spec_m);
  if (has_drafter_path && !use_companion) {
    std::printf("[DRAFTER] --spec-m 1 disables speculative decoding; skipping drafter '%s'\n", drafter_arg.c_str());
  }
  if (use_companion) {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, max_slots);
    }
  }

  bool resolved_tp_nvlink = false;
  bool resolved_tp_p2p = false;
  int resolved_tp_world = 1;
  bool devices_already_resolved = false;
  if (auto_ctx) {
    axd::plan::PlanOptions auto_po;
    auto_po.max_slots = max_slots;
    auto_po.paged_kv_pool_tokens = paged_kv_tokens;
    auto_po.spec_window_m = use_dflash ? spec_m : 1;
    auto_po.kv_fp8_or_q8 = kv_q8;
    auto_po.kv_fp4 = kv_fp4;
    auto_po.parallel_pref = parallel_pref;
    auto_po.tp_link_mode = tp_link_mode;
    auto_po.devices = devices_list;
    auto_po.device_vram_free_bytes = dev_vram_free;
    auto_po.tensor_split = tensor_split;
    auto_po.wddm_margin_bytes = vram_margin_bytes;
    auto drafter_for_ctx = [&](int cand_ctx) -> uint64_t {
      if (use_dflash && draft_mf) return axd::spec::estimate_dflash_vram_bytes(*draft_mf, cand_ctx, max_slots);
      return drafter_vram_reserve;
    };
    if (devices_auto) {
      resolve_auto_devices_and_context(
          model_spec, pr, auto_po, parallel_pref, tp_link_mode,
          drafter_for_ctx, use_dflash, 32768,
          devices_list, device, resolved_tp_nvlink, max_ctx, &resolved_tp_world, &resolved_tp_p2p);
      devices_already_resolved = true;
      hw = axd::plan::envelope_from_probe(pr, device);
    } else {
      if (devices_list.size() == 2 && parallel_pref != axd::plan::ParallelPref::Pipeline && tensor_split.empty()) {
        auto_po.tp_nvlink = vx::probe::all_pairs_nvlink(devices_list);
        auto_po.tp_p2p = auto_po.tp_nvlink || vx::probe::all_pairs_p2p(devices_list);
        auto_po.tp_keep_full_head_on_rank0 = use_dflash;
      }
      max_ctx = axd::plan::recommend_auto_context_length(model_spec, hw, auto_po, drafter_for_ctx, 32768);
    }
    if (use_dflash && draft_mf) {
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, max_slots);
    }
    std::printf("[CTX] Auto-selected --ctx %d for %s (kv=%s)\n",
                max_ctx, hw.gpu_name.c_str(), kv_fp4 ? "fp4" : (kv_q8 ? "int8" : "fp16"));
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.max_slots = max_slots;
  popts.paged_kv_pool_tokens = paged_kv_tokens;
  popts.spec_window_m = use_dflash ? spec_m : 1;
  popts.kv_fp8_or_q8 = kv_q8;
  popts.kv_fp4 = kv_fp4;
  popts.parallel_pref = parallel_pref;
  popts.tp_link_mode = tp_link_mode;
  popts.tensor_split = tensor_split;
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  if (devices_auto && !devices_already_resolved) {
    resolve_auto_devices(model_spec, pr, popts, parallel_pref, tp_link_mode,
                         drafter_vram_reserve, use_dflash, devices_list, device,
                         resolved_tp_nvlink, &resolved_tp_world, &resolved_tp_p2p);
    hw = axd::plan::envelope_from_probe(pr, device);
  }
  if (devices_auto) popts.tp_world = resolved_tp_world;
  axd::plan::validate_parallel_devices(parallel_pref, devices_list, "axd bench-serve");
  if (!devices_auto && devices_list.size() == 2 && parallel_pref != axd::plan::ParallelPref::Pipeline) {
    resolved_tp_nvlink = vx::probe::all_pairs_nvlink(devices_list);
    resolved_tp_p2p = resolved_tp_nvlink || vx::probe::all_pairs_p2p(devices_list);
  }
  popts.devices = devices_list;
  popts.device_vram_free_bytes.clear();
  for (int d : devices_list) popts.device_vram_free_bytes.push_back(axd::plan::envelope_from_probe(pr, d).vram_free_bytes);
  popts.tp_nvlink = resolved_tp_nvlink;
  popts.tp_p2p = resolved_tp_p2p;
  popts.tp_keep_full_head_on_rank0 = (devices_list.size() == 2 && parallel_pref != axd::plan::ParallelPref::Pipeline && use_dflash);
  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);
  const std::string plan_txt = axd::plan::format_split_plan(model_spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices_list;
  ecfg.parallel_pref = parallel_pref;
  ecfg.tp_link_mode = tp_link_mode;
  ecfg.tp_keep_full_head_on_rank0 = popts.tp_keep_full_head_on_rank0;
  ecfg.max_context = max_ctx;
  ecfg.max_slots = max_slots;
  ecfg.paged_kv_pool_tokens = paged_kv_tokens;
  ecfg.kv_fp4 = kv_fp4;
  ecfg.cpu_threads = threads;
  ecfg.lora_adapters = load_lora_specs(lora_specs, model_spec);
  ecfg.reserved_vram_after_engine = drafter_vram_reserve;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng;
  if (is_fitq1_model) {
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  if (use_dflash && draft_mf) {
    dflash_eng = maybe_create_dflash_drafter(
        "axd bench-serve", parallel_pref, draft_mf, *target_eng, device, max_ctx, max_slots,
        drafter_vram_reserve, use_dflash, nullptr);
  }

  // Encode all prompt items (optionally prepending a shared system prefix to exercise Radix Prefix Sharing)
  std::string shared_sys;
  for (int k = 0; k < shared_prefix_repeats; ++k) {
    shared_sys += "You are a precise systems engineering assistant specialized in GPU kernels, compilers, and high-throughput serving. ";
  }
  const auto extra_eos = axd::server::collect_model_extra_eos(model_spec, tok);
  std::vector<std::vector<int32_t>> encoded_prompts;
  encoded_prompts.reserve(items.size());
  for (const auto& it : items) {
    std::string full_text = it.text;
    if (use_chat) {
      std::vector<axd::server::ChatMessage> msgs;
      if (!shared_sys.empty()) msgs.push_back(axd::server::ChatMessage{"system", shared_sys, "", "", "", {}, {}});
      msgs.push_back(axd::server::ChatMessage{"user", it.text, "", "", "", {}, {}});
      axd::server::ChatFormatOptions fopts;
      fopts.enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
      fopts.reasoning_effort = reasoning_effort;
      fopts.template_hint = model_spec.chat_template_hint;
      full_text = axd::server::format_chat_messages(model_spec.family, msgs, fopts);
    } else if (!shared_sys.empty()) {
      full_text = shared_sys + "\n" + full_text;
    }
    encoded_prompts.push_back(tok.encode(full_text));
  }

  axd::spec::ContinuousBatchScheduler sched(*target_eng, nullptr, dflash_eng.get(), prefill_chunk);

  // Warmup pass (excluded from measurement)
  {
    axd::spec::BatchRequest wreq{};
    wreq.prompt_tokens = encoded_prompts[0];
    wreq.max_new_tokens = std::min(16, max_tokens);
    wreq.eos_id = tok.eos_id();
    wreq.cfg.window_size = use_dflash ? spec_m : 1;
    wreq.cfg.temperature = temperature;
    wreq.cfg.extra_eos_ids = extra_eos;
    wreq.allow_prefix_cache = (shared_prefix_repeats > 0);
    (void)sched.run(std::move(wreq));
  }

  // Optional C=1 reference tokens per prompt for bit-exact parity verification
  std::vector<std::vector<int32_t>> ref_c1_tokens;
  if (verify_parity && temperature <= 0.0f) {
    const size_t n_ref = std::min<size_t>(encoded_prompts.size(), static_cast<size_t>(max_c));
    ref_c1_tokens.resize(n_ref);
    for (size_t i = 0; i < n_ref; ++i) {
      axd::spec::BatchRequest rreq{};
      rreq.prompt_tokens = encoded_prompts[i];
      rreq.max_new_tokens = max_tokens;
      rreq.eos_id = tok.eos_id();
      rreq.cfg.window_size = use_dflash ? spec_m : 1;
      rreq.cfg.temperature = 0.0f;
      rreq.cfg.seed = 42 + i;
      rreq.cfg.extra_eos_ids = extra_eos;
      rreq.allow_prefix_cache = (shared_prefix_repeats > 0);
      auto rr = sched.run(std::move(rreq));
      if (!rr.error.empty()) vx::fail("bench-serve C=1 parity ref failed: {}", rr.error);
      ref_c1_tokens[i] = std::move(rr.spec.tokens);
    }
  }

  std::printf("\n[BENCH-SERVE] file=%s (%zu items) | mode=%s | T=%.1f | kv=%s%s | max_slots=%d | max_tok=%d | reps=%d\n",
              prompt_file.c_str(), encoded_prompts.size(),
              use_dflash ? "DFlash-2(Lossless)" : "Pure-AR",
              temperature,
              kv_fp4 ? "fp4" : (kv_q8 ? "int8" : "fp16"),
              target_eng->uses_paged_kv() ? "+PagedRadix" : "+Contig",
              max_slots, max_tokens, reps);

  for (int C : concurrencies) {
    double best_agg_tps = 0.0;
    double best_pure_dec_tps = 0.0;
    double best_per_user_tps = 0.0;
    double best_wall_ms = 0.0;
    double best_ttft_ms = 0.0;
    double best_tau = 1.0;
    int best_gen_toks = 0;
    int best_reused_toks = 0;
    int parity_ok = 0;
    int parity_tot = 0;

    for (int r = 0; r < reps; ++r) {
      std::vector<axd::spec::BatchRequest> breqs;
      breqs.reserve(static_cast<size_t>(C));
      for (int i = 0; i < C; ++i) {
        const size_t pidx = static_cast<size_t>(i) % encoded_prompts.size();
        axd::spec::BatchRequest breq{};
        breq.prompt_tokens = encoded_prompts[pidx];
        breq.max_new_tokens = max_tokens;
        breq.eos_id = tok.eos_id();
        breq.cfg.window_size = use_dflash ? spec_m : 1;
        breq.cfg.temperature = temperature;
        breq.cfg.seed = 42 + static_cast<uint64_t>(i);
        breq.cfg.extra_eos_ids = extra_eos;
        breq.allow_prefix_cache = (shared_prefix_repeats > 0);
        breqs.push_back(std::move(breq));
      }
      const auto t0 = std::chrono::steady_clock::now();
      auto handles = sched.submit_batch(std::move(breqs));

      int tot_gen = 0;
      int tot_dec_after_first = 0;
      int tot_reused = 0;
      double sum_ttft = 0.0;
      double max_gen_ms = 0.0;
      uint64_t sum_rounds = 0, sum_acc = 0;
      int cur_par_ok = 0, cur_par_tot = 0;
      for (int i = 0; i < C; ++i) {
        auto res = handles[static_cast<size_t>(i)]->wait();
        if (!res.error.empty()) vx::fail("bench-serve C={} slot {} failed: {}", C, i, res.error);
        const int gn = static_cast<int>(res.spec.tokens.size());
        tot_gen += gn;
        tot_dec_after_first += std::max(0, gn - 1);
        tot_reused += res.spec.reused_prefix_tokens;
        sum_ttft += res.spec.prefill_ms;
        max_gen_ms = std::max(max_gen_ms, res.spec.gen_ms);
        sum_rounds += res.spec.rounds;
        sum_acc += res.spec.total_accepted;
        if (verify_parity && temperature <= 0.0f && static_cast<size_t>(i) < ref_c1_tokens.size()) {
          ++cur_par_tot;
          if (res.spec.tokens == ref_c1_tokens[static_cast<size_t>(i)]) ++cur_par_ok;
        }
      }
      const auto t1 = std::chrono::steady_clock::now();
      const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double agg_tps = (wall_ms > 0.0) ? (static_cast<double>(tot_gen) * 1000.0 / wall_ms) : 0.0;
      const double pure_dec_tps = (max_gen_ms > 0.0) ? (static_cast<double>(tot_dec_after_first) * 1000.0 / max_gen_ms) : agg_tps;
      if (agg_tps >= best_agg_tps) {
        best_agg_tps = agg_tps;
        best_pure_dec_tps = pure_dec_tps;
        best_per_user_tps = agg_tps / static_cast<double>(C);
        best_wall_ms = wall_ms;
        best_ttft_ms = sum_ttft / static_cast<double>(C);
        best_tau = (sum_rounds > 0) ? (static_cast<double>(sum_acc) / static_cast<double>(sum_rounds)) : 1.0;
        best_gen_toks = tot_gen;
        best_reused_toks = tot_reused;
        parity_ok = cur_par_ok;
        parity_tot = cur_par_tot;
      }
    }

    const auto m = sched.snapshot_metrics();
    std::printf("[SERVE-RESULT] C=%-2d | mode=%-18s | T=%.1f | agg_best_of_%d=%7.2f tok/s | pure_dec=%7.2f tok/s | per_user=%6.2f tok/s | wall=%7.1f ms | mean_ttft=%6.1f ms | E[tau]=%.2f | gen=%d tok | reused_prefix=%d | lossless=yes",
                C, use_dflash ? "DFlash-2(Lossless)" : "Pure-AR", temperature, reps,
                best_agg_tps, best_pure_dec_tps, best_per_user_tps, best_wall_ms, best_ttft_ms, best_tau, best_gen_toks, best_reused_toks);
    if (parity_tot > 0) std::printf(" | parity=%d/%d", parity_ok, parity_tot);
    if (m.uses_paged_kv) {
      std::printf(" | paged_hit=%.1f%%(%d/%d blks)", m.paged_kv.hit_rate() * 100.0,
                  m.paged_kv.blocks_cached, m.paged_kv.blocks_total);
    }
    std::printf("\n");
  }
  return 0;
}

#endif  // AXD_HAVE_CUDA

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(_WIN32)
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  std::vector<std::string> u8_args;
  std::vector<char*> u8_argv;
  int wargc = 0;
  if (LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc)) {
    u8_args.reserve(static_cast<size_t>(wargc));
    u8_argv.reserve(static_cast<size_t>(wargc) + 1);
    for (int i = 0; i < wargc; ++i) {
      const int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
      std::string s;
      if (n > 1) {
        s.resize(static_cast<size_t>(n));
        if (WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr) > 0) {
          s.pop_back();  // strip terminating NUL cleanly without ERROR_INSUFFICIENT_BUFFER (122)
        } else {
          s.clear();
        }
      }
      u8_args.push_back(std::move(s));
    }
    LocalFree(wargv);
    for (auto& s : u8_args) u8_argv.push_back(s.data());
    u8_argv.push_back(nullptr);
    argc = wargc;
    argv = u8_argv.data();
  }
#endif
  try {
    if (argc < 2) {
      print_usage();
      return 0;
    }
    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      print_usage();
      return 0;
    }
    if (cmd == "--version" || cmd == "-v" || cmd == "-V" || cmd == "version") {
      std::printf("AmpereXceed-Dense (axd) v0.8.1 (%s)\n", vx::platform::build_id());
      return 0;
    }
    if (cmd == "pull") return cmd_pull(argc, argv);
    if (cmd == "list" || cmd == "ls") return cmd_list(argc, argv);
    if (cmd == "rm" || cmd == "remove") return cmd_rm(argc, argv);
    if (cmd == "probe") return cmd_probe();
    if (cmd == "plan") return cmd_plan(argc, argv);
#if defined(AXD_HAVE_CUDA)
    if (cmd == "kcheck") {
      int dev = 0;
      if (argc >= 4 && std::string_view(argv[2]) == "--device") dev = std::stoi(argv[3]);
      return axd::cli::run_gpu_kcheck(dev);
    }
    if (cmd == "vision-check") return cmd_vision_check(argc, argv);
    if (cmd == "speedbench") return cmd_speedbench(argc, argv);
    if (cmd == "quantize") return cmd_quantize(argc, argv);
    if (cmd == "run" || cmd == "bench" || cmd == "vx-prefill" || cmd == "prefill") return cmd_run(argc, argv);
    if (cmd == "bench-serve" || cmd == "serve-bench") return cmd_bench_serve(argc, argv);
    if (cmd == "chat" || cmd == "repl") return cmd_chat(argc, argv);
    if (cmd == "serve" || cmd == "server") return cmd_serve(argc, argv);
#endif
    vx::fail("Unknown command '{}' (run `axd --help`)", cmd);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}
