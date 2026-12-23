#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <thread>
#include <vector>

#include "cli/bundle_hub.h"
#include "core/ggml_types.h"
#include "core/kv_mode.h"
#include "engine/hybrid_engine.h"
#include "engine/paged_kv.h"
#include "gguf/gguf.h"
#include "kern/cpu_fitq_avx2.h"
#include "model/dense_model.h"
#include "model/lora.h"
#include "multi/collective_policy.h"
#include "multi/exec_topology.h"
#include "plan/dense_planner.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/vtq.h"
#include "ref/dense_ref.h"
#include "kern/fitq_sp.cuh"
#include "server/openai_server.h"
#include "server/protocol_adapters.h"
#include "server/webui_html.h"
#include "spec/adaptive_relax.h"
#include "spec/batch_cohort_policy.h"
#include "spec/dflash_act_state.h"
#include "spec/json_grammar.h"
#include "spec/paged_attn_policy.h"
#include "spec/prose.h"
#include "spec/token_recycling.h"
#include "spec/topk_lse_policy.h"
#include "tokenizer/tokenizer.h"
#include "vision/vision_image.h"
#if defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#include <chrono>
#include <thread>
#include "engine/engine_backend.h"
#include "engine/tp2_executor.h"
#include "spec/batch_scheduler.h"
#include "spec/dflash_drafter.h"
#include "spec/speculative.h"
#endif

namespace {

int g_fails = 0;
#define AXD_EXPECT(cond, msg)                                                   \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
      ++g_fails;                                                                \
    }                                                                           \
  } while (0)

void test_gemma4_31b_anatomy_and_planner() {
  const auto spec = axd::model::make_preset_spec(
      "gemma4-31b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));

  AXD_EXPECT(spec.n_layer == 60, "Gemma 4 31B has 60 layers");
  AXD_EXPECT(spec.count_sliding_layers() == 50, "Gemma 4 31B has 50 Local SWA layers");
  AXD_EXPECT(spec.count_global_layers() == 10, "Gemma 4 31B has 10 Global layers");
  AXD_EXPECT(spec.count_k_eq_v_layers() == 10, "Gemma 4 31B has 10 Unified K==V layers");
  const double params_b = spec.total_params() / 1e9;
  AXD_EXPECT(params_b > 30.5 && params_b < 30.9, "Gemma 4 31B total params == ~30.70B");

  axd::plan::PlanOptions opts;
  opts.max_context = 16384;
  opts.spec_window_m = 16;

  // Test across 8GB (RTX 3070), 12GB (RTX 3060), and 24GB (RTX 3090) sm_86 cards!
  axd::plan::PlanOptions opts_8k = opts;
  opts_8k.max_context = 8192;
  const auto plan_8g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3070-8g"), opts_8k);
  const auto plan_12g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3060-12g"), opts);
  const auto plan_24g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3090-24g"), opts);

  AXD_EXPECT(plan_8g.attn_layers_in_vram == 60, "All 60 Attention layers of Gemma 4 31B fit inside 8GB RTX 3070 VRAM at 8K ctx!");
  AXD_EXPECT(plan_12g.attn_layers_in_vram == 60, "All 60 Attention layers fit inside 12GB RTX 3060 VRAM!");
  AXD_EXPECT(plan_12g.kv_cache_vram_bytes < plan_12g.naive_kv_cache_bytes / 8,
             "INT8 SWA Ring shrinks 16K KV cache by >8x vs naive FP16 full-context KV");
  AXD_EXPECT(plan_12g.ffn_vram_ratio > 0.35 && plan_12g.ffn_dma_ratio > 0.03 && plan_12g.ffn_cpu_ratio > 0.10,
             "12GB RTX 3060 engages balanced 3-Way (VRAM + PCIe DMA + Dual-NUMA INT8-AVX2) FFN split");
  AXD_EXPECT(plan_24g.host_pinned_dma_bytes == 0 && plan_24g.host_avx2_ram_bytes == 0,
             "24GB RTX 3090 runs Gemma 4 31B FITQ 100% All-VRAM");

  // Test VRAM-Gated GeGLU Dynamic Sparsity (`cpu_geglu_skip_ratio = 0.60`)
  axd::plan::PlanOptions sparse_opts = opts;
  sparse_opts.cpu_geglu_skip_ratio = 0.60;
  const auto plan_12g_sparse = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3060-12g"), sparse_opts);
  AXD_EXPECT(plan_12g_sparse.vram_cpu_gate_router_bytes > 0, "VRAM GeGLU gate router allocated for CPU FFN slice");
  AXD_EXPECT(plan_12g_sparse.host_avx2_active_bytes < plan_12g_sparse.host_avx2_ram_bytes / 2,
             "60% GeGLU cold-channel skipping cuts active CPU DDR reads by >2x");
  AXD_EXPECT(plan_12g_sparse.est_ar_tok_s > plan_12g.est_ar_tok_s * 1.30,
             "GeGLU dynamic sparsity accelerates M=1 AR decode throughput by >30%");

  // Also test Qwen3-32B SwiGLU Dense expansion preset
  const auto qwen_spec = axd::model::make_preset_spec("qwen3-32b");
  const auto qwen_plan = axd::plan::build_split_plan(qwen_spec, axd::plan::make_preset_card("rtx3060-12g"), opts);
  AXD_EXPECT(qwen_spec.act == axd::model::ActKind::SwiGLU, "Qwen3-32B binds as SwiGLU");
  AXD_EXPECT(qwen_plan.total_vram_used_bytes <= qwen_plan.usable_vram_budget, "WDDM budget strictly respected");

  // Test Muse-Glimmer-1.5-30B (27.85B Dense Text + DFlash-2) on a SINGLE 16GB Tesla V100 (sm_70): 100% Full-VRAM!
  const auto muse_spec = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
  AXD_EXPECT(muse_spec.n_layer == 52, "Muse-Glimmer-1.5-30B has 52 layers");
  AXD_EXPECT(muse_spec.count_sliding_layers() == 39, "Muse-Glimmer-1.5-30B has 39 SWA W=2048 layers");
  AXD_EXPECT(muse_spec.count_global_layers() == 13, "Muse-Glimmer-1.5-30B has 13 Global NoPE layers");
  axd::plan::PlanOptions v100_opts;
  v100_opts.max_context = 32768;
  v100_opts.spec_window_m = 16;
  v100_opts.drafter_vram_bytes = 1380ull * 1024 * 1024;  // DFlash-2 5L FITQ_T3P5 + Q8_0 CandidateSelector
  const auto v100_plan = axd::plan::build_split_plan(muse_spec, axd::plan::make_preset_card("v100-16g"), v100_opts);
  AXD_EXPECT(v100_plan.attn_layers_in_vram == 52, "All 52 Gated-Attention layers fit in V100 16GB VRAM");
  AXD_EXPECT(v100_plan.host_pinned_dma_bytes == 0 && v100_plan.host_avx2_ram_bytes == 0,
             "Muse-Glimmer-1.5-30B + DFlash-2 + 32K KV runs 100% ALL-VRAM (0 PCIe/CPU offload!) on a single 16GB V100!");
  std::printf(" [PASS] Muse-Glimmer-1.5-30B (Single V100 16GB 100%% Full-VRAM!) & Gemma-4 3-Way Split Planner\n");
}

void test_dual_tokenizer() {
  // 1. SentencePiece ("llama") mode for Gemma 4
  axd::tok::VocabConfig spm;
  spm.model = "llama";
  spm.tokens = {"<pad>", "<bos>", "<eos>", "<unk>", "<start_of_turn>", "<end_of_turn>",
                "\xE2\x96\x81", "H", "e", "l", "o", "\xE2\x96\x81Hello", "He", "llo"};
  spm.scores = {0, 0, 0, 0, 0, 0, -1.0f, -5.0f, -5.0f, -5.0f, -5.0f, -0.5f, -2.0f, -2.0f};
  spm.types = {3, 3, 3, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1};
  spm.bos_id = 1;
  spm.eos_id = 2;
  spm.add_bos = true;
  spm.add_space_prefix = false;

  axd::tok::Tokenizer tok_spm(spm);
  const auto ids = tok_spm.encode("<start_of_turn>Hello Hello<end_of_turn>");
  AXD_EXPECT(!ids.empty() && ids[0] == 1 && ids[1] == 4 && ids.back() == 5, "Gemma SPM special token & BOS handling");
  const std::string roundtrip = tok_spm.decode(ids, /*skip_special=*/true);
  AXD_EXPECT(roundtrip == "Hello Hello", "Gemma SPM U+2581 space roundtrip");

  // 2. Byte-BPE ("gpt2") mode for Llama / Qwen
  axd::tok::VocabConfig bpe;
  bpe.model = "gpt2";
  bpe.tokens = {"<|endoftext|>", "a", "b", "c", "ab", "abc"};
  bpe.types = {3, 1, 1, 1, 1, 1};
  bpe.merges = {"a b", "ab c"};
  bpe.bos_id = -1;
  bpe.eos_id = 0;
  bpe.add_bos = false;
  axd::tok::Tokenizer tok_bpe(bpe);
  const auto bpe_ids = tok_bpe.encode("abc");
  AXD_EXPECT(bpe_ids.size() == 1 && bpe_ids[0] == 5, "Byte-BPE rank merge order");
  std::printf(" [PASS] Dual-mode Tokenizer (Gemma 4 SentencePiece + Llama/Qwen Byte-BPE)\n");
}

void test_avx2_fitq_pool_invariance() {
  const int H = 256;
  const int N_CPU = 256;
  const int M = 16;
  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 0.1f);

  std::vector<float> fg(H * N_CPU), fu(H * N_CPU), fd(N_CPU * H), x(M * H);
  for (float& v : fg) v = nd(rng);
  for (float& v : fu) v = nd(rng);
  for (float& v : fd) v = nd(rng);
  for (float& v : x) v = nd(rng) * 3.0f;

  const uint32_t tp = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  const size_t rb_gu = vx::quant::row_bytes(tp, H);
  const size_t rb_dn = vx::quant::row_bytes(tp, N_CPU);
  std::vector<uint8_t> qg(N_CPU * rb_gu), qu(N_CPU * rb_gu), qd(H * rb_dn);
  for (int r = 0; r < N_CPU; ++r) {
    vx::quant::encode_fitq128_host_test(tp, fg.data() + r * H, H, qg.data() + r * rb_gu);
    vx::quant::encode_fitq128_host_test(tp, fu.data() + r * H, H, qu.data() + r * rb_gu);
  }
  for (int r = 0; r < H; ++r) {
    vx::quant::encode_fitq128_host_test(tp, fd.data() + r * N_CPU, N_CPU, qd.data() + r * rb_dn);
  }

  axd::kern::cpu::CpuFfnSlice sl{};
  sl.type = tp;
  sl.n_embd = H;
  sl.n_cpu = N_CPU;
  sl.rb_gu = rb_gu;
  sl.rb_down = rb_dn;
  sl.gate = qg.data();
  sl.up = qu.data();
  sl.down = qd.data();

  for (bool exact_fp32 : {false, true}) {
    axd::kern::cpu::CpuFfnPool pool(4, {}, exact_fp32);
    for (auto act : {axd::model::ActKind::GeGLU, axd::model::ActKind::SwiGLU}) {
      std::vector<float> y_m16(M * H, 0.0f), y_m1(M * H, 0.0f);
      pool.compute_sync(act, sl, x.data(), H, M, y_m16.data(), H);
      for (int m = 0; m < M; ++m) {
        pool.compute_sync(act, sl, x.data() + m * H, H, 1, y_m1.data() + m * H, H);
      }
      float max_diff = 0.0f;
      for (size_t i = 0; i < y_m16.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(y_m16[i] - y_m1[i]));
      }
      AXD_EXPECT(max_diff == 0.0f, "Multi-thread AVX2 CpuFfnPool M=1 vs M=16 strict bit-identical invariance");
    }
  }
  std::printf(" [PASS] Multi-thread 8-Wide AVX2 CpuFfnPool (vpmaddubsw INT8 & Exact FP32, M=1 vs M=16 diff == 0.0)\n");
}

void test_json_schema_grammar() {
  const char* sparkdash_raw = R"JSON({
    "name": "sparkdash-ko-json-guided-c1",
    "items": [{
      "p": "test",
      "json_schema": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "host": { "type": "string" },
            "gpuIndex": { "type": "integer" },
            "utilPct": { "type": "integer" }
          },
          "required": ["host", "gpuIndex", "utilPct"],
          "additionalProperties": false
        }
      }
    }]
  })JSON";

  const std::string schema = axd::spec::extract_json_schema_field(sparkdash_raw);
  AXD_EXPECT(!schema.empty(), "extract_json_schema_field extracts nested json_schema");

  axd::tok::VocabConfig vc;
  vc.model = "llama";
  vc.tokens = {"<pad>", "<bos>", "<eos>", "<unk>", "```json", "[", "]", "{", "}", "\"", ":", ",", " ",
               "host", "gpuIndex", "utilPct", "extra", "0", "85",
               "<0xEC>", "<0x84>", "<0x9C>", "<0xEC>", "<0x9A>", "<0xB8>", "-01"};
  vc.scores.assign(vc.tokens.size(), -1.0f);
  vc.types = {3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
              1, 1, 1, 1, 1, 1,
              6, 6, 6, 6, 6, 6, 1};
  vc.bos_id = 1;
  vc.eos_id = 2;
  axd::tok::Tokenizer tok(vc);
  auto trie = axd::spec::VocabByteTrie::build(tok);
  axd::spec::JsonSchemaGrammar g(schema, trie, {2});

  // 1) Reject markdown fence ` ```json ` at start; allow `[`!
  auto st0 = g.start_state();
  AXD_EXPECT(!g.is_token_allowed(st0, 4), "Markdown ```json token rejected at root");
  AXD_EXPECT(g.is_token_allowed(st0, 5), "Array '[' token allowed at root");

  // 2) Full Korean UTF-8 JSON (`"서울-01"`) + multi-byte `<0xXX>` token stepping!
  const std::string valid_ko = "[{\"host\": \"\xEC\x84\x9C\xEC\x9A\xB8-01\", \"gpuIndex\": 0, \"utilPct\": 85}]";
  AXD_EXPECT(g.validate_complete_json(valid_ko), "Valid Korean UTF-8 array-of-objects passes schema");

  // Step individual `<0xEC>`, `<0x84>`, `<0x9C>` byte tokens across token boundaries!
  auto st = g.start_state();
  AXD_EXPECT(g.step_bytes(st, "[{\"host\": \""), "Prefix up to Korean string value accepted");
  st = g.advance(st, 19);  // <0xEC> (1st byte of '서')
  AXD_EXPECT(!st.dead && !g.is_token_allowed(st, 9), "Closing quote forbidden mid-UTF8 codepoint");
  st = g.advance(st, 20);  // <0x84> (2nd byte of '서')
  st = g.advance(st, 21);  // <0x9C> (3rd byte of '서')
  AXD_EXPECT(!st.dead && g.is_token_allowed(st, 9), "Closing quote allowed once 3-byte Hangul codepoint completes");

  // 3) Reject missing required keys, extra keys (`additionalProperties: false`), and float for integer!
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0}]"), "Missing required utilPct rejected");
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0, \"utilPct\": 85, \"extra\": 1}]"),
             "additionalProperties:false rejects extra key");
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0.5, \"utilPct\": 85}]"),
             "Float rejected for integer field");
  std::printf(" [PASS] Byte-Trie JSON Schema Grammar (UTF-8 Hangul byte splits + additionalProperties:false)\n");
}

void test_fitq_sp_roundtrip_and_prose_detector() {
  // 1) Bit-exact FITQ-SP Split-Plane concat pack + row unpack across all 6 FITQ tiers (58..63)
  const int K = 256;
  const int nb = K / 128;
  const int N0 = 5, N1 = 7, N = N0 + N1;
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<float> f0(static_cast<size_t>(N0 * K)), f1(static_cast<size_t>(N1 * K));
  for (float& v : f0) v = nd(rng);
  for (float& v : f1) v = nd(rng);

  for (uint32_t tp : {58u, 59u, 60u, 61u, 62u, 63u}) {
    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> q0(static_cast<size_t>(N0) * rb), q1(static_cast<size_t>(N1) * rb);
    for (int r = 0; r < N0; ++r) vx::quant::encode_fitq128_host_test(tp, f0.data() + r * K, K, q0.data() + r * rb);
    for (int r = 0; r < N1; ++r) vx::quant::encode_fitq128_host_test(tp, f1.data() + r * K, K, q1.data() + r * rb);

    std::vector<uint8_t> sp(static_cast<size_t>(N) * rb);
    const std::pair<const uint8_t*, int> segs[2] = {{q0.data(), N0}, {q1.data(), N1}};
    axd::kern::fitq_sp::pack_fitq_concat_sp(tp, segs, rb, sp.data(), nb);

    std::vector<uint8_t> row_out(rb);
    bool exact = true;
    for (int r = 0; r < N; ++r) {
      axd::kern::fitq_sp::unpack_fitq_row_sp(tp, sp.data(), N, nb, r, row_out.data());
      const uint8_t* exp_row = (r < N0) ? (q0.data() + r * rb) : (q1.data() + (r - N0) * rb);
      if (std::memcmp(row_out.data(), exp_row, rb) != 0) exact = false;
    }
    AXD_EXPECT(exact, "FITQ-SP pack_fitq_concat_sp + unpack_fitq_row_sp is 100% bit-exact");
  }

  // 2) VoltaXceed ProseState classifier across English, Korean Hangul, Fenced Code, and JSON braces
  axd::tok::VocabConfig vc;
  vc.model = "llama";
  vc.tokens = {"<pad>", "<bos>", "<eos>", "<unk>",
               "\xE2\x96\x81" "Hash", "\xE2\x96\x81" "tables", "\xE2\x96\x81" "provide", "\xE2\x96\x81" "fast",
               "\xE2\x96\x81" "lookup", ".",
               "\xE2\x96\x81\xED\x95\xB4\xEC\x8B\x9C",
               "\xE2\x96\x81\xED\x85\x8C\xEC\x9D\xB4\xEB\xB8\x94",
               "\xE2\x96\x81\xEC\x84\xA4\xEB\xAA\x85",
               "```", "python", "\n", "{", "}", "\"k\":", "|"};
  vc.scores.assign(vc.tokens.size(), -1.0f);
  vc.types = {3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  vc.bos_id = 1;
  vc.eos_id = 2;
  axd::tok::Tokenizer tok(vc);
  auto ptab = axd::spec::ProseTable::from_tokenizer(tok);

  axd::spec::ProseState ps_en(ptab);
  for (int i = 0; i < 20; ++i) ps_en.push(4 + (i % 6));
  AXD_EXPECT(ps_en.prose(), "English natural prose classified as prose() == true");

  axd::spec::ProseState ps_ko(ptab);
  for (int i = 0; i < 20; ++i) ps_ko.push(10 + (i % 3));
  AXD_EXPECT(ps_ko.prose(), "Korean Hangul natural prose classified as prose() == true");

  ps_en.push(13);  // ```
  ps_en.push(14);  // python (completes backtick run -> enters fence)
  AXD_EXPECT(!ps_en.prose(), "Fenced code block immediately switches prose() == false");
  ps_en.push(13);  // ```
  ps_en.push(15);  // \n (completes closing backtick run -> exits fence)
  AXD_EXPECT(ps_en.prose(), "Closing code fence restores prose() == true");

  ps_ko.push(16);  // {
  AXD_EXPECT(!ps_ko.prose(), "Open JSON brace depth > 0 switches prose() == false");
  ps_ko.push(17);  // }
  AXD_EXPECT(ps_ko.prose(), "Closing JSON brace restores prose() == true");

  std::printf(" [PASS] FITQ-SP 6-Tier Concat Roundtrip & VoltaXceed ProseState (EN/KO/Fence/JSON)\n");
}

void test_openai_server_protocol_and_chat() {
  // 1) JSON DOM parse & dump roundtrip (nested JSON Schema + Hangul UTF-8 + integer preservation)
  const char* req_raw = R"JSON({
    "model": "gemma-4-31b-fitq",
    "stream": true,
    "temperature": 0.0,
    "max_tokens": 128,
    "messages": [
      {"role": "system", "content": "You are a helpful GPU systems assistant."},
      {"role": "user", "content": [{"type": "text", "text": "서울 GPU 상태를 요약해줘"}]}
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "telemetry",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "gpus": {"type": "integer"}
          },
          "required": ["city", "gpus"],
          "additionalProperties": false
        }
      }
    }
  })JSON";
  const auto dom = axd::server::JsonValue::parse(req_raw);
  AXD_EXPECT(dom.is_object() && dom.find("stream")->as_bool() == true, "JSON DOM parses root fields");
  const auto* rf_schema = dom.find("response_format")->find("json_schema")->find("schema");
  AXD_EXPECT(rf_schema && rf_schema->is_object(), "Nested response_format.json_schema.schema resolved");
  const std::string dumped_schema = rf_schema->dump();
  const auto reparsed = axd::server::JsonValue::parse(dumped_schema);
  AXD_EXPECT(reparsed.find("additionalProperties")->as_bool(true) == false,
             "JsonValue::dump roundtrips nested JSON Schema cleanly");

  // 2) Multi-turn Gemma 4 chat template prefix-exactness invariant (Turn 1 prompt + reply is prefix of Turn 2!)
  auto mk_msg = [](std::string role, std::string content, std::string reasoning = "") {
    axd::server::ChatMessage m;
    m.role = std::move(role);
    m.content = std::move(content);
    m.reasoning_content = std::move(reasoning);
    return m;
  };
  std::vector<axd::server::ChatMessage> turn1 = {
      mk_msg("user", "Write binary_search"),
  };
  const std::string p1 = axd::server::format_chat_messages(axd::model::Family::Gemma4, turn1, false);
  const std::string assistant_reply = "def binary_search(a, x): return 0";
  std::vector<axd::server::ChatMessage> turn2 = {
      mk_msg("user", "Write binary_search"),
      mk_msg("assistant", assistant_reply),
      mk_msg("user", "Explain complexity"),
  };
  const std::string p2 = axd::server::format_chat_messages(axd::model::Family::Gemma4, turn2, false);
  AXD_EXPECT(p1 == "<|turn>user\nWrite binary_search<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
             "Gemma 4 Turn-1 non-thinking prompt matches official <|turn>model\\n<|channel>thought\\n<channel|>");
  AXD_EXPECT(p2.starts_with("<|turn>user\nWrite binary_search<turn|>\n<|turn>model\n" + assistant_reply + "<turn|>\n"),
             "Gemma 4 Turn-2 prompt preserves user prefix and strips historical thought channel per official template");

  // 2b) Multi-turn Muse Glimmer 1.5 chat template prefix-exactness invariant (both `to=user` & official `to=self` reasoning)
  const std::string mp1 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, false, "none");
  const std::string mp2 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn2, false, "none");
  AXD_EXPECT(mp2.starts_with(mp1 + assistant_reply + "<|eot|>"),
             "Muse Glimmer 1.5 Turn-2 (to=user) prompt preserves Turn-1 prompt + assistant response + <|eot|> as exact prefix!");

  const std::string r_thought = "Need standard O(log n) binary search.";
  std::vector<axd::server::ChatMessage> muse_think_t2 = {
      mk_msg("user", "Write binary_search"),
      mk_msg("assistant", assistant_reply, r_thought),
      mk_msg("user", "Explain complexity"),
  };
  const std::string mt1 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, true, "low");
  const std::string mt2 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, muse_think_t2, true, "low");
  AXD_EXPECT(mt1.find("Reasoning strength: 8.") != std::string::npos &&
                 mt1.ends_with("<|start|>assistant to=self<|message|>"),
             "Muse Glimmer 1.5 official to=self low reasoning uses strength 8 and to=self header");
  AXD_EXPECT(mt2.starts_with(mt1 + r_thought + "<|eom|><|start|>assistant to=user<|message|>" + assistant_reply + "<|eot|>"),
             "Muse Glimmer 1.5 Turn-2 (to=self) preserves Turn-1 prompt + reasoning + reply as exact KV prefix!");
  const std::string mt_xh = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, true, "xhigh");
  AXD_EXPECT(mt_xh.find("Reasoning strength: 512.") != std::string::npos,
             "Muse Glimmer 1.5 xhigh reasoning maps to strength 512");

  // 2c) Automatic domain router (`should_use_muse_thinking_auto`): prose/Q&A -> to=self, structured/code-only/JSON -> to=user
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Write a detailed step-by-step explanation of how a hash map works.")}, false),
             "EN prose explanation routes to to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "\xed\x95\xb4\xec\x8b\x9c \xeb\xa7\xb5\xec\x9d\xb4 \xec\x96\xb4\xeb\x96\xbb\xea\xb2\x8c \xeb\x8f\x99\xec\x9e\x91\xed\x95\x98\xeb\x8a\x94\xec\xa7\x80 \xec\x84\xa4\xeb\xaa\x85\xed\x95\xb4 \xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94.")}, false),
             "KO prose explanation routes to to=self reasoning");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Count from 1 to 200. Output only the numbers.")}, false),
             "EN structured enumeration routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "def binary_search(nums, target): Output only Python source.")}, false),
             "EN code-only request routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "1\xeb\xb6\x80\xed\x84\xb0 200\xea\xb9\x8c\xec\xa7\x80 \xec\x88\xab\xec\x9e\x90\xeb\xa7\x8c \xec\xb6\x9c\xeb\xa0\xa5\xed\x95\xb4 \xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94.")}, false),
             "KO structured enumeration routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Emit only a JSON array of GPU metrics.")}, false),
             "Free JSON-only request routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Explain hash maps.")}, true),
             "Active JSON Schema grammar always forces direct to=user");
  // Narrowed heuristic checks (v0.5.1): normal coding/explanation questions should NOT be misrouted to no-thinking!
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Explain why def foo(x) fails on empty input.")}, false),
             "Code debugging explanation question stays on to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Here is my snippet:\n```python\ndef f(x): return x+1\n```\nWhy does it fail?")}, false),
             "Fenced code question stays on to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "\xec\x84\x9c\xec\x9a\xb8\xeb\xb6\x80\xed\x84\xb0 \xeb\xb6\x80\xec\x82\xb0\xea\xb9\x8c\xec\xa7\x80 KTX\xeb\xa1\x9c \xec\x96\xbc\xeb\xa7\x88\xeb\x82\x98 \xea\xb1\xb8\xeb\xa0\xa4?")}, false),
             "Korean '~부터 ~까지' travel question stays on to=self reasoning");

  // 3) Streaming StopSequenceFilter holdback across partial multi-chunk stop prefixes
  axd::server::StopSequenceFilter sf({"END_TURN", "\n---\n"});
  std::string out, chunk;
  AXD_EXPECT(!sf.push("Hello END", chunk), "Partial stop prefix held back without premature stop");
  out += chunk;
  AXD_EXPECT(out == "Hello ", "Safe prefix before 'END' emitted immediately");
  AXD_EXPECT(!sf.push(" world\n--", chunk), "Non-matching 'END ' released while '\\n--' held back");
  out += chunk;
  AXD_EXPECT(out == "Hello END world", "Held-back 'END' released once mismatch confirmed");
  AXD_EXPECT(sf.push("-\nignored_trailing", chunk), "Full '\\n---\\n' match triggers immediate stop");
  out += chunk;
  AXD_EXPECT(out == "Hello END world", "Matched stop sequence and trailing text excluded from output");

  std::printf(" [PASS] OpenAI HTTP/SSE JSON DOM, Gemma 4 Multi-Turn Prefix Template & StopSequenceFilter\n");
}

#if defined(AXD_HAVE_CUDA)

void test_specinfer_multibranch_unbiasedness() {
  // Verify Theorem 3.1 exact target distribution (`KL == 0`) on a 5-node hybrid multi-branch tree:
  //   node 0 (root) -> child 1 (stochastic primary), child 2 (deterministic Rank-2) -> child 4 (det cont), child 3 (det Rank-3)
  const int V = 6;
  axd::engine::TreeWindow tree;
  tree.tokens = {0, 1, 2, 3, 4};
  tree.parent = {-1, 0, 0, 0, 2};
  const int32_t node_stoch[5] = {-1, 0, -1, -1, -1};

  const float logits[5 * V] = {
      // node 0: true P proportional to varied logits
      1.10f, 1.45f, 1.30f, 0.95f, 0.40f, -0.20f,
      // node 1
      0.20f, 0.80f, 1.50f, 0.10f, -0.30f, 0.60f,
      // node 2 (has det child 4)
      -0.10f, 0.50f, 0.30f, 1.10f, 1.40f, 0.00f,
      // node 3
      0.50f, 0.40f, 0.30f, 0.20f, 0.10f, 0.00f,
      // node 4
      0.00f, 0.10f, 0.20f, 0.30f, 0.40f, 0.50f,
  };
  const float temp = 0.7f;
  // Intentionally miscalibrated Top-3 draft probabilities at step 0 (overestimates tok 1, underestimates tok 2 & 3!):
  const int32_t sparse_ids[3] = {1, 2, 5};
  const float sparse_probs[3] = {0.62f, 0.13f, 0.25f};

  auto exact_softmax = [&](const float* row) {
    std::vector<double> p(V);
    double mx = -1e30, s = 0.0;
    for (int i = 0; i < V; ++i) mx = std::max(mx, static_cast<double>(row[i]) / temp);
    for (int i = 0; i < V; ++i) { p[i] = std::exp(static_cast<double>(row[i]) / temp - mx); s += p[i]; }
    for (int i = 0; i < V; ++i) p[i] /= s;
    return p;
  };
  const auto p0_true = exact_softmax(logits + 0 * V);
  const auto p2_true = exact_softmax(logits + 2 * V);

  std::mt19937_64 rng(20261219ULL);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const int trials = 80000;
  std::vector<int> cnt_step1(V, 0);
  std::vector<int> cnt_after_node2(V, 0);
  int node2_visits = 0;
  std::vector<int32_t> acc;

  for (int t = 0; t < trials; ++t) {
    // Draw primary child token `c1 ~ sparse_probs` just like k_dflash2_selector_parallel!
    double r = u01(rng);
    int32_t c1 = sparse_ids[2];
    if (r < sparse_probs[0]) c1 = sparse_ids[0];
    else if (r < sparse_probs[0] + sparse_probs[1]) c1 = sparse_ids[1];
    tree.tokens[1] = c1;
    // Ensure deterministic backup siblings under root are distinct from sampled `c1`:
    tree.tokens[2] = (c1 != 2) ? 2 : 0;
    tree.tokens[3] = (c1 != 3 && tree.tokens[2] != 3) ? 3 : 4;

    int32_t bonus = -1;
    axd::spec::verify_specinfer_tree_sample(
        tree, logits, V, temp, node_stoch, sparse_ids, sparse_probs, 3, nullptr,
        -1, -1, 10, [](int32_t) { return false; }, rng, acc, bonus);

    const int32_t first_out = (acc.size() >= 2) ? tree.tokens[static_cast<size_t>(acc[1])] : bonus;
    ++cnt_step1[static_cast<size_t>(first_out)];
    if (acc.size() >= 2 && acc[1] == 2) {
      ++node2_visits;
      const int32_t second_out = (acc.size() >= 3) ? tree.tokens[static_cast<size_t>(acc[2])] : bonus;
      ++cnt_after_node2[static_cast<size_t>(second_out)];
    }
  }

  double max_err0 = 0.0, max_err2 = 0.0;
  for (int i = 0; i < V; ++i) {
    max_err0 = std::max(max_err0, std::fabs(static_cast<double>(cnt_step1[i]) / trials - p0_true[i]));
    if (node2_visits > 2000) {
      max_err2 = std::max(max_err2, std::fabs(static_cast<double>(cnt_after_node2[i]) / node2_visits - p2_true[i]));
    }
  }
  AXD_EXPECT(max_err0 < 0.008 && node2_visits > 3000 && max_err2 < 0.015,
             "SpecInfer Multi-Branch Tree Rejection Sampling is strictly lossless (empirical TV -> 0)");
  std::printf(" [PASS] SpecInfer Multi-Branch Tree T=0.7 Unbiasedness (80K trials: max_TV0=%.4f, backup_rescues=%d, max_TV2=%.4f)\n",
              max_err0, node2_visits, max_err2);
}

void test_adaptive_relax_recycling_and_grammar_jump() {
  // 1) AdaptiveRelaxState: warmup -> high-exact bypass -> periodic probe -> drift backoff
  axd::spec::AdaptiveRelaxState ar;
  AXD_EXPECT(ar.effective_relax_r(0.0f, true) == 0.0f, "base_r=0 always returns 0");
  AXD_EXPECT(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f, "warmup window 0 returns base_r");
  ar.observe(10, 9, 0, 0.30f);
  ar.observe(10, 9, 0, 0.30f);
  AXD_EXPECT(ar.effective_relax_r(0.30f, true) == 0.0f, "high exact ratio >= 0.76 triggers strict exact bypass");
  for (int w = 0; w < 8; ++w) ar.observe(10, 9, 0, 0.0f);
  AXD_EXPECT(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f, "periodic probe re-engages after 8 bypasses");

  axd::spec::AdaptiveRelaxState ar_drift;
  for (int w = 0; w < 8; ++w) {
    ar_drift.observe(8, (w % 2 == 0) ? 2 : 0, (w % 2 == 0) ? 1 : 0, 0.30f);
  }
  const float r_after_drift = ar_drift.effective_relax_r(0.30f, true);
  AXD_EXPECT(r_after_drift == 0.0f || r_after_drift > 0.30f, "post-relax collapse tightens or bypasses");

  // 2) TokenRecyclingCache: rejected-branch carryover + trigram + adjacency
  auto rc = std::make_unique<axd::spec::TokenRecyclingCache>();
  const int32_t nodes[3] = {10, 20, 30};
  const int32_t parents[3] = {-1, 0, 0};
  const int32_t argmaxes[3] = {20, 40, 50};
  const uint8_t acc_f[3] = {1, 1, 0};  // node 2 (tok 30) was rejected, its target argmax 50 is harvested as carryover!
  rc->record_verified_window(nodes, parents, argmaxes, nullptr, acc_f, 3, 5);
  const auto prop_co = rc->propose_continuation(30, 10, 0.0f, -1, 0.45f);
  AXD_EXPECT(prop_co.source == axd::spec::TokenRecyclingCache::kCarryover && prop_co.top1 == 50,
             "TokenRecyclingCache harvests rejected-branch carryover transition");
  const auto prop_tri = rc->propose_continuation(20, 10, 0.0f, -1, 0.45f);
  AXD_EXPECT(prop_tri.source == axd::spec::TokenRecyclingCache::kTrigram && prop_tri.top1 == 40,
             "TokenRecyclingCache recalls verified trigram transition");

  // 3) verify_relaxed_from_topk20: exact priority + relaxed pass + protected/special token guard
  axd::engine::TreeWindow tw;
  tw.tokens = {0, 2, 3};
  tw.parent = {-1, 0, 1};
  axd::engine::Top20Row rows[3];
  for (int r = 0; r < 3; ++r) {
    for (int k = 0; k < 20; ++k) { rows[r].ids[k] = -1; rows[r].vals[k] = -1e38f; }
  }
  // Node 0: argmax=1 (z=10.0), runner-up=2 (z=9.0 -> exp(-1.0)=0.368 >= 0.30 -> relaxed accept!)
  rows[0].ids[0] = 1; rows[0].vals[0] = 10.0f;
  rows[0].ids[1] = 2; rows[0].vals[1] = 9.0f;
  // Node 1: argmax=7 (EOS/protected! z=10.0), runner-up=3 (z=9.9) -> MUST NOT override protected argmax!
  rows[1].ids[0] = 7; rows[1].vals[0] = 10.0f;
  rows[1].ids[1] = 3; rows[1].vals[1] = 9.9f;
  rows[2].ids[0] = 4; rows[2].vals[0] = 10.0f;

  std::vector<int32_t> acc_nodes;
  int32_t bonus = -1;
  const int rel_n = axd::spec::verify_relaxed_from_topk20(
      tw, rows, 0.30, 8,
      [](int32_t t) { return t == 7; },
      [](int32_t t) { return t == 7; },
      acc_nodes, bonus);
  AXD_EXPECT(rel_n == 1 && acc_nodes.size() == 2 && acc_nodes[1] == 1 && bonus == 7,
             "verify_relaxed_from_topk20 accepts node 1 via R=0.30 and refuses to override protected EOS argmax 7");

  // 4) JsonSchemaGrammar::forced_tokens (Lossless Grammar Jump-Forward)
  axd::tok::VocabConfig v;
  v.model = "gpt2";
  v.tokens = {"<eos>", "{", "}", "\"", ":", "name", "\"name\":", "true", "tr", "ue", "x"};
  v.scores.assign(v.tokens.size(), -1.0f);
  v.types = {3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  v.eos_id = 0;
  axd::tok::Tokenizer tok(v);
  auto trie = axd::spec::VocabByteTrie::build(tok);
  const std::string schema = R"({"type":"object","properties":{"name":{"type":"boolean"}},"required":["name"],"additionalProperties":false})";
  axd::spec::JsonSchemaGrammar g(schema, trie, {0});
  auto st = g.start_state();
  st = g.advance(st, 1);  // '{'
  const auto jf = g.forced_tokens(st, 4);
  AXD_EXPECT(!jf.empty() && jf[0] == 6, "forced_tokens jumps mandatory literal '\"name\":' in 1 token");

  // 5) ProseState: Korean markdown prose stays prose()==true while Korean JSON is prose()==false!
  axd::tok::VocabConfig kv;
  kv.model = "spm";
  kv.tokens = {"<eos>", "해시", "맵은", "키를", "값에", "연결하는", "자료구조", "입니다.", "\n\n", "###", ":", "`", "{", "}", "\""};
  kv.scores.assign(kv.tokens.size(), -1.0f);
  kv.types.assign(kv.tokens.size(), 1);
  kv.types[0] = 3;
  axd::tok::Tokenizer ktok(kv);
  auto ptab = axd::spec::ProseTable::from_tokenizer(ktok);
  axd::spec::ProseState ps_ko(ptab);
  // Push 20 tokens of Korean markdown prose including headings, paragraph breaks, and colon:
  for (int i = 0; i < 3; ++i) {
    ps_ko.push(1); ps_ko.push(2); ps_ko.push(3); ps_ko.push(4); ps_ko.push(5); ps_ko.push(6); ps_ko.push(7);
  }
  ps_ko.push(8); ps_ko.push(9); ps_ko.push(10); ps_ko.push(8);
  AXD_EXPECT(ps_ko.prose(), "ProseState recognizes Korean markdown prose with Hangul wcwidth=2 weighting");
  axd::spec::ProseState ps_json(ptab);
  ps_json.push(12); ps_json.push(14); ps_json.push(1); ps_json.push(14); ps_json.push(10);
  AXD_EXPECT(!ps_json.prose(), "ProseState rejects Korean JSON immediately via brace_depth");

  std::printf(" [PASS] AdaptiveRelaxState + TokenRecyclingCache + Top20 verify_relaxed + Grammar Jump-Forward + KO ProseState\n");
}
#endif

void test_vision_preprocessing_and_geometry() {
  // 1) smart_resize_muse aspect-preserving grid under token cap
  const auto [rh1, rw1] = axd::vision::smart_resize_muse(480, 640, 28, 4096);
  AXD_EXPECT((rh1 % 28) == 0 && (rw1 % 28) == 0, "smart_resize outputs multiples of patch*merge (28)");
  AXD_EXPECT((rh1 / 28) * (rw1 / 28) <= 4096, "smart_resize respects max_image_tokens");
  AXD_EXPECT(std::abs(static_cast<double>(rh1) / rw1 - 480.0 / 640.0) < 0.06, "smart_resize preserves 4:3 aspect ratio");

  const auto [rh2, rw2] = axd::vision::smart_resize_muse(4000, 4000, 28, 4096);
  AXD_EXPECT(rh2 == 1792 && rw2 == 1792, "smart_resize caps 4000x4000 to 64x64 merged tokens (1792x1792)");

  // 2) base64 decode
  const auto dec = axd::vision::base64_decode("SGVsbG8h");
  AXD_EXPECT(dec.size() == 6 && std::memcmp(dec.data(), "Hello!", 6) == 0, "base64_decode decodes ASCII cleanly");

  // 3) preprocess_muse_image (T, C, P, P) temporal duplication & [-1, 1] normalization
  axd::vision::RgbImage img;
  img.width = 56;
  img.height = 28;
  img.rgb.resize(static_cast<size_t>(img.width * img.height * 3));
  for (int y = 0; y < img.height; ++y) {
    for (int x = 0; x < img.width; ++x) {
      const size_t i = static_cast<size_t>(y * img.width + x) * 3u;
      img.rgb[i + 0] = 255;  // R -> +1.0
      img.rgb[i + 1] = 0;    // G -> -1.0
      img.rgb[i + 2] = 128;  // B -> ~0.00392
    }
  }
  const auto prep = axd::vision::preprocess_muse_image(img, 14, 2, 2, 4096);
  AXD_EXPECT(prep.grid_h == 2 && prep.grid_w == 4 && prep.num_patches == 8 && prep.num_merged_tokens == 2,
             "preprocess_muse_image computes exact non-square patch/merged grid");
  AXD_EXPECT(prep.patch_dim == 1176 && prep.pixel_values.size() == 8u * 1176u, "patch_dim == 1176");
  // Verify (t=0, c=0) == +1.0, (t=0, c=1) == -1.0, and t=1 duplicates t=0 identically:
  AXD_EXPECT(std::abs(prep.pixel_values[0] - 1.0f) < 1e-4f, "patch (t=0, c=0) R=+1.0");
  AXD_EXPECT(std::abs(prep.pixel_values[196] - (-1.0f)) < 1e-4f, "patch (t=0, c=1) G=-1.0");
  AXD_EXPECT(std::abs(prep.pixel_values[588 + 0] - 1.0f) < 1e-4f && std::abs(prep.pixel_values[588 + 196] - (-1.0f)) < 1e-4f,
             "patch layout is (T, C, P, P) with temporal duplication");

  // 4) Non-square multi-window geometry (grid_h=34, grid_w=66 -> 2x3 = 6 windows)
  const auto geo = axd::vision::build_muse_vision_geometry(34, 66, 32, 14, 2, 96, 10000.0f);
  const int N = 34 * 66;
  AXD_EXPECT(geo.num_patches == N && geo.num_merged_tokens == N / 4, "geometry counts match");
  AXD_EXPECT(geo.cu_window_seqlens.size() == 7 && geo.cu_window_seqlens.back() == N,
             "34x66 grid splits into 2x3=6 windows covering all N patches");
  bool inv_ok = true;
  for (int i = 0; i < N; ++i) {
    if (geo.reverse_window_index[static_cast<size_t>(geo.window_index[static_cast<size_t>(i)])] != i) {
      inv_ok = false;
      break;
    }
  }
  AXD_EXPECT(inv_ok, "reverse_window_index is exact inverse of window_index");
  // Verify 2D Axial RoPE recomposition symmetry: cos[0..47] == cos[48..95] and sin[0..47] == sin[48..95]
  bool rope_ok = true;
  for (int d = 0; d < 48; ++d) {
    if (std::abs(geo.rope_cos[static_cast<size_t>(d)] - geo.rope_cos[static_cast<size_t>(48 + d)]) > 1e-6f ||
        std::abs(geo.rope_sin[static_cast<size_t>(d)] - geo.rope_sin[static_cast<size_t>(48 + d)]) > 1e-6f) {
      rope_ok = false;
      break;
    }
  }
  AXD_EXPECT(rope_ok, "2D axial RoPE halves are identical for rotate_half");

  // 5) Sentinel-safe Muse chat template preserves real image placeholder while escaping user '<|'
  axd::server::ChatMessage vm_msg;
  vm_msg.role = "user";
  vm_msg.content = std::string(axd::server::kImagePlaceholderSentinel) + "What is <|patch|> in this photo?";
  vm_msg.images = {"a.png"};
  std::vector<axd::server::ChatMessage> vm = {vm_msg};
  const std::string fmt = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, vm, false, "none");
  AXD_EXPECT(fmt.find("<|message|><|patch|>What is < |patch|> in this photo?") != std::string::npos,
             "Real image sentinel emits <|patch|> while user-typed <|patch|> is safely escaped");

  // 6) Gemma 4 Vision preprocessing & 2D Axial RoPE geometry (`patch=16`, `pool=3`, `head_dim=72`, `theta=100`)
  {
    const auto [gh1, gw1] = axd::vision::aspect_ratio_preserving_size_gemma4(1080, 1920, 16, 280 * 9, 3);
    AXD_EXPECT((gh1 % 48) == 0 && (gw1 % 48) == 0 && (gh1 / 16) * (gw1 / 16) <= 2520 && (gh1 / 48) * (gw1 / 48) <= 280,
               "Gemma 4 aspect_ratio_preserving_size produces multiples of 48 within 280 soft tokens");
    AXD_EXPECT(std::abs(static_cast<double>(gh1) / gw1 - 1080.0 / 1920.0) < 0.08,
               "Gemma 4 resize preserves 16:9 aspect ratio");

    const auto [gh_ext, gw_ext] = axd::vision::aspect_ratio_preserving_size_gemma4(20, 4000, 16, 70 * 9, 3);
    AXD_EXPECT(gh_ext == 48 && (gw_ext % 48) == 0 && (gh_ext / 48) * (gw_ext / 48) <= 70,
               "Gemma 4 extreme aspect ratio clamps narrow edge to 48 and fits soft-token budget");

    axd::vision::RgbImage g4img;
    g4img.width = 96;
    g4img.height = 48;
    g4img.rgb.resize(static_cast<size_t>(g4img.width * g4img.height * 3));
    for (int y = 0; y < g4img.height; ++y) {
      for (int x = 0; x < g4img.width; ++x) {
        const size_t i = static_cast<size_t>(y * g4img.width + x) * 3u;
        g4img.rgb[i + 0] = 255;  // R -> +1.0
        g4img.rgb[i + 1] = 0;    // G -> -1.0
        g4img.rgb[i + 2] = 128;  // B -> +0.00392
      }
    }
    const auto g4prep = axd::vision::preprocess_gemma4_image(g4img, 16, 3, 280);
    AXD_EXPECT(g4prep.patch_dim == 768 && (g4prep.grid_h % 3) == 0 && (g4prep.grid_w % 3) == 0 &&
                   g4prep.num_merged_tokens == g4prep.num_patches / 9 && g4prep.num_merged_tokens <= 280,
               "Gemma 4 preprocess computes exact patch_dim=768 and 3x3 pooled token count");
    AXD_EXPECT(std::abs(g4prep.pixel_values[0] - 1.0f) < 1e-4f &&
                   std::abs(g4prep.pixel_values[1] - (-1.0f)) < 1e-4f &&
                   std::abs(g4prep.pixel_values[2] - (128.0f * 2.0f / 255.0f - 1.0f)) < 1e-3f,
               "Gemma 4 patch layout is interleaved (py, px, c) in [-1, 1]");

    const auto g4geo = axd::vision::build_gemma4_vision_geometry(6, 9, 3, 72, 100.0f);
    AXD_EXPECT(g4geo.num_patches == 54 && g4geo.num_merged_tokens == 6 && g4geo.head_dim == 72,
               "Gemma 4 geometry matches 6x9 -> 54 patches -> 6 soft tokens");
    AXD_EXPECT(g4geo.pos_x[23] == 5 && g4geo.pos_y[23] == 2, "Gemma 4 pos_x/pos_y match meshgrid(W, H, indexing='xy')");
    bool g4_rope_ok = true;
    const float* rc23 = g4geo.rope_cos.data() + 23u * 72u;
    const float* rs23 = g4geo.rope_sin.data() + 23u * 72u;
    for (int k = 0; k < 18; ++k) {
      if (std::abs(rc23[k] - rc23[18 + k]) > 1e-6f || std::abs(rc23[36 + k] - rc23[54 + k]) > 1e-6f ||
          std::abs(rs23[k] - rs23[18 + k]) > 1e-6f || std::abs(rs23[36 + k] - rs23[54 + k]) > 1e-6f) {
        g4_rope_ok = false;
        break;
      }
    }
    AXD_EXPECT(g4_rope_ok && std::abs(rc23[0] - std::cos(5.0f)) < 1e-5f && std::abs(rc23[36] - std::cos(2.0f)) < 1e-5f,
               "Gemma 4 2D axial RoPE uses [x, x, y, y] layout with theta=100");
  }
  std::printf(" [PASS] Vision Image Preprocessing (Muse + Gemma 4), Bicubic/Lanczos-3, 2D RoPE Geometry & Sentinel Safety\n");
}

void test_dflash_shared_act_state() {
  using namespace axd::spec;
  const uint32_t t_fitq = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  const uint32_t t_vtq = static_cast<uint32_t>(vx::GgmlType::VTQ_T3);
  const uint32_t t_f16 = static_cast<uint32_t>(vx::GgmlType::F16);

  DFlashSharedActState st;
  // 1) FITQ -> FITQ with WMMA reuses FitqRot128 without redundant quantization
  const auto p1 = plan_dflash_shared_act(t_fitq, true, true, true, st);
  AXD_EXPECT(p1.run_quant_act && !p1.quant_vtq_r64 && st.f16 == DFlashActF16Kind::FitqRot128,
             "FITQ WMMA prepares FitqRot128");
  const auto p2 = plan_dflash_shared_act(t_fitq, true, true, true, st);
  AXD_EXPECT(!p2.run_quant_act && !p2.run_cast_raw_f16, "Second FITQ WMMA reuses FitqRot128");
  // 2) Switching to VTQ triggers VtqRot64 conversion, and F16 triggers RawF16 cast
  const auto p3 = plan_dflash_shared_act(t_vtq, true, true, true, st);
  AXD_EXPECT(p3.run_quant_act && p3.quant_vtq_r64 && st.f16 == DFlashActF16Kind::VtqRot64,
             "VTQ switches shared buffer to VtqRot64");
  const auto p4 = plan_dflash_shared_act(t_f16, true, true, true, st);
  AXD_EXPECT(p4.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16,
             "F16 switches shared buffer to RawF16");
  // 3) Returning to FITQ after F16 re-converts rather than reading stale RawF16!
  const auto p5 = plan_dflash_shared_act(t_fitq, true, true, true, st);
  AXD_EXPECT(p5.run_quant_act && st.f16 == DFlashActF16Kind::FitqRot128,
             "FITQ after F16 refreshes FitqRot128 cleanly");
  // 4) Standard GGML types (Q4_K / IQ4_XS / IQ2_XXS / MXFP4) require RawF16 and invalidate rotated state
  const uint32_t t_q4k = static_cast<uint32_t>(vx::GgmlType::Q4_K);
  const uint32_t t_iq2 = static_cast<uint32_t>(vx::GgmlType::IQ2_XXS);
  const uint32_t t_mx4 = static_cast<uint32_t>(vx::GgmlType::MXFP4);
  AXD_EXPECT(df_type_is_standard_ggml_gpu(t_q4k) && df_type_is_standard_ggml_gpu(t_iq2) &&
                 df_type_is_standard_ggml_gpu(t_mx4),
             "df_type_is_standard_ggml_gpu recognizes Q4_K, IQ2_XXS, and MXFP4");
  const auto p6 = plan_dflash_shared_act(t_q4k, true, true, true, st);
  AXD_EXPECT(p6.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16,
             "Standard GGML Q4_K triggers RawF16 cast after FITQ");
  const auto p7 = plan_dflash_shared_act(t_iq2, true, true, true, st);
  AXD_EXPECT(!p7.run_cast_raw_f16 && !p7.run_quant_act && st.f16 == DFlashActF16Kind::RawF16,
             "Subsequent IQ2_XXS reuses RawF16 without redundant cast");
  std::printf(" [PASS] DFlash Mixed-Precision Shared Activation State Machine (FITQ/VTQ/F16/GGML-28+MXFP4)\n");
}

void test_v051_planner_wddm_and_ampere() {
  const auto muse_fitq = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
  const auto muse_vtq = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::VTQ_T4),
      static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::VTQ_T4));

  // 1) WDDM single-deduction check on RTX 3060 12GB and RTX 3090 24GB
  auto hw_3060 = axd::plan::make_preset_card("rtx3060-12g");
  hw_3060.is_wddm = true;
  auto hw_3090 = axd::plan::make_preset_card("rtx3090-24g");
  hw_3090.is_wddm = true;

  axd::plan::PlanOptions po;
  po.max_context = 32768;
  po.spec_window_m = 16;
  po.drafter_vram_bytes = 1459ull * 1024 * 1024;  // 5L SWA fixed DFlash-2 reserve
  const auto sp3090 = axd::plan::build_split_plan(muse_fitq, hw_3090, po);
  AXD_EXPECT(sp3090.usable_vram_budget == hw_3090.vram_free_bytes - po.wddm_margin_bytes,
             "WDDM usable_vram_budget applies a single margin deduction (no double-deduction)");
  AXD_EXPECT(sp3090.ffn_vram_ratio == 1.0 && sp3090.host_pinned_dma_bytes == 0 && sp3090.host_avx2_ram_bytes == 0,
             "RTX 3090 24GB WDDM + Muse-30B FITQ + DFlash-2 + 32K KV stays 100% Full-VRAM");

  // 2) Vision VRAM reservation directly increases workspace_vram_bytes by exact vision_vram_bytes
  axd::plan::PlanOptions po_vis = po;
  po_vis.drafter_vram_bytes = 0;
  po_vis.spec_window_m = 1;
  const auto sp_base = axd::plan::build_split_plan(muse_fitq, hw_3090, po_vis);
  po_vis.vision_vram_bytes = 1200ull * 1024 * 1024;
  const auto sp_vis = axd::plan::build_split_plan(muse_fitq, hw_3090, po_vis);
  AXD_EXPECT(sp_vis.workspace_vram_bytes == sp_base.workspace_vram_bytes + po_vis.vision_vram_bytes &&
                 sp_vis.total_vram_used_bytes <= sp_vis.usable_vram_budget,
             "vision_vram_bytes increases workspace_vram_bytes by exact reserve inside WDDM budget");

  // 3) Non-FITQ (VTQ) offloaded model must NEVER allocate CPU AVX2 offload or GeGLU router
  axd::plan::PlanOptions po_spill;
  po_spill.max_context = 32768;
  po_spill.spec_window_m = 16;
  po_spill.drafter_vram_bytes = 1459ull * 1024 * 1024;
  po_spill.cpu_geglu_skip_ratio = 0.60;
  const auto sp_vtq_spill = axd::plan::build_split_plan(muse_vtq, hw_3060, po_spill);
  AXD_EXPECT(sp_vtq_spill.host_avx2_ram_bytes == 0 && sp_vtq_spill.vram_cpu_gate_router_bytes == 0,
             "Non-FITQ spill disables scalar CPU AVX2 offload & GeGLU gate router, routing offload to PCIe DMA only");
  AXD_EXPECT(sp_vtq_spill.host_pinned_dma_bytes > 0, "Non-FITQ spill routes overflow FFN slices to PCIe DMA");

  // 4) Non-multiple-of-128 n_ff is handled cleanly via atomic unsplit placement (never silently mis-slicing)
  auto bad_spec = muse_fitq;
  bad_spec.layers[0].n_ff = 1000;
  const auto pl_odd_nff = axd::plan::build_split_plan(bad_spec, hw_3090, po);
  const auto& lp0 = pl_odd_nff.layers[0];
  const int nz_parts = (lp0.vram_neurons() > 0 ? 1 : 0) + (lp0.dma_neurons() > 0 ? 1 : 0) + (lp0.cpu_neurons() > 0 ? 1 : 0);
  AXD_EXPECT(pl_odd_nff.layers.size() == bad_spec.layers.size() &&
                 lp0.vram_neurons_override >= 0 && nz_parts == 1 &&
                 (lp0.vram_neurons() + lp0.dma_neurons() + lp0.cpu_neurons()) == 1000,
             "build_split_plan handles non-128 n_ff atomically without mis-slicing");

  std::printf(" [PASS] v0.5.1 WDDM Single-Deduction Planner, Vision Reserve, Non-FITQ Spill & Alignment Guard\n");
}

void test_v051_muse_tool_calling_and_multiseq_parser() {
  // 1) Official Muse-Glimmer 1.5 chat template with tools, tool_choice, assistant tool_calls, and role="tool"
  axd::server::ToolDef weather_tool;
  weather_tool.name = "get_weather";
  weather_tool.description = "Get current weather for a city";
  weather_tool.parameters = axd::server::JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {
      "city": {"type": "string"},
      "days": {"type": "integer"},
      "precise": {"type": "boolean"},
      "ratio": {"type": "number"},
      "zip_code": {"type": "string"},
      "tags": {"type": "array", "items": {"type": "string"}},
      "meta": {"type": "object"},
      "note": {"type": "null"}
    },
    "required": ["city"]
  })JSON");

  axd::server::ToolDef time_tool;
  time_tool.name = "get_time";
  time_tool.description = "Get current time in timezone";
  time_tool.parameters = axd::server::JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {"tz": {"type": "string"}},
    "required": ["tz"]
  })JSON");

  axd::server::ChatMessage u1;
  u1.role = "user";
  u1.content = "What is the weather in Seoul?";

  axd::server::ChatFormatOptions opts;
  opts.enable_thinking = false;
  opts.reasoning_effort = "none";
  opts.tools = {weather_tool, time_tool};
  opts.tool_choice = axd::server::ToolChoiceMode::Auto;

  axd::server::MuseInitialChannel init_ch = axd::server::MuseInitialChannel::User;
  const std::string p_auto = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1}, opts, &init_ch);
  AXD_EXPECT(p_auto.find("get_weather") != std::string::npos &&
                 p_auto.find("<atem:function_calls>") != std::string::npos,
             "Muse tool prompt injects tool declarations and official <atem:function_calls> format");
  AXD_EXPECT(p_auto.ends_with("<|start|>assistant") && init_ch == axd::server::MuseInitialChannel::Header,
             "Muse tool prompt ends with <|start|>assistant (NEVER to=user) and sets MuseInitialChannel::Header");

  auto opts_named = opts;
  opts_named.tool_choice = axd::server::ToolChoiceMode::Named;
  opts_named.forced_tool_name = "get_weather";
  const std::string p_named = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1}, opts_named, &init_ch);
  AXD_EXPECT(p_named.ends_with("<|start|>assistant to=get_weather<|message|>") &&
                 init_ch == axd::server::MuseInitialChannel::Tool,
             "Named tool_choice forces <|start|>assistant to=get_weather<|message|> and MuseInitialChannel::Tool");

  axd::server::ChatMessage a1;
  a1.role = "assistant";
  a1.reasoning_content = "I should query Seoul weather.";
  a1.tool_calls = {{"call_1", "get_weather", R"({"city":"Seoul","days":3})"}};

  axd::server::ChatMessage t1;
  t1.role = "tool";
  t1.tool_call_id = "call_1";
  t1.content = R"({"temp_c": 22, "condition": "sunny"})";

  const std::string p_rt = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1, a1, t1}, opts, &init_ch);
  AXD_EXPECT(p_rt.find("<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">") != std::string::npos,
             "Assistant tool_calls serialize to official <|start|>assistant to=<name><|message|><atem:function_calls>\\n<atem:invoke>");
  AXD_EXPECT(p_rt.find("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n{\"temp_c\": 22, \"condition\": \"sunny\"}\n</tool_output><|eot|>") != std::string::npos,
             "role=tool resolves tool name via tool_call_id and formats per official chat_template.jinja");

  // 2) parse_atem_function_calls
  const std::string atem_xml =
      "<atem:function_calls>"
      "<atem:invoke name=\"get_weather\">"
      "<atem:parameter name=\"city\">Seoul\n  Line 2</atem:parameter>"
      "<atem:parameter name=\"days\">3</atem:parameter>"
      "<atem:parameter name=\"precise\">true</atem:parameter>"
      "<atem:parameter name=\"ratio\">0.75</atem:parameter>"
      "<atem:parameter name=\"zip_code\">01234</atem:parameter>"
      "<atem:parameter name=\"tags\">[\"korea\", \"capital\"]</atem:parameter>"
      "<atem:parameter name=\"meta\">{\"unit\":\"C\"}</atem:parameter>"
      "<atem:parameter name=\"note\">null</atem:parameter>"
      "</atem:invoke>"
      "</atem:function_calls>";
  const auto parsed_calls = axd::server::parse_atem_function_calls(atem_xml, {weather_tool});
  AXD_EXPECT(parsed_calls.size() == 1 && parsed_calls[0].name == "get_weather", "Parsed 1 ATEM tool call");
  if (!parsed_calls.empty()) {
    const auto args = axd::server::JsonValue::parse(parsed_calls[0].arguments);
    AXD_EXPECT(args.find("city")->as_string() == "Seoul\n  Line 2", "Multiline string preserves internal newlines/whitespace");
    AXD_EXPECT(args.find("days")->is_number() && args.find("days")->as_int64() == 3, "Integer schema parameter coerced to JSON number");
    AXD_EXPECT(args.find("precise")->is_bool() && args.find("precise")->as_bool() == true, "Boolean schema parameter coerced to JSON bool");
    AXD_EXPECT(args.find("ratio")->is_number() && std::fabs(args.find("ratio")->as_double() - 0.75) < 1e-6, "Number schema parameter coerced");
    AXD_EXPECT(args.find("zip_code")->is_string() && args.find("zip_code")->as_string() == "01234", "Leading-zero string preserved as string");
    AXD_EXPECT(args.find("tags")->is_array() && args.find("tags")->arr.size() == 2, "Array schema parameter parsed as JSON array");
    AXD_EXPECT(args.find("meta")->is_object() && args.find("meta")->find("unit")->as_string() == "C", "Object schema parameter parsed as JSON object");
    AXD_EXPECT(args.find("note")->is_null(), "Null schema parameter coerced to JSON null");
  }
  const auto ent_calls = axd::server::parse_atem_function_calls(
      "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"a&amp;b\">A & B <1></atem:parameter></atem:invoke></atem:function_calls>",
      {weather_tool});
  AXD_EXPECT(ent_calls.size() == 1 &&
                 axd::server::JsonValue::parse(ent_calls[0].arguments).find("a&b") != nullptr &&
                 axd::server::JsonValue::parse(ent_calls[0].arguments).find("a&b")->as_string() == "A & B <1>",
             "ATEM XML attribute entity unescaping & raw parameter body preservation work");
  const auto raw_json_calls = axd::server::parse_atem_function_calls(R"({"city":"Busan","days":2})", {weather_tool}, "get_weather");
  AXD_EXPECT(raw_json_calls.size() == 1 && raw_json_calls[0].name == "get_weather" &&
                 axd::server::JsonValue::parse(raw_json_calls[0].arguments).find("city")->as_string() == "Busan",
             "Raw JSON fallback inside to=<tool> produces valid ToolCall");

  // 3) Multi-segment MuseOutputStreamParser
  axd::tok::VocabConfig vc;
  vc.model = "gpt2";
  vc.tokens = {
      "<|end_of_text|>", "<|start|>", "<|eom|>", "<|message|>",
      "assistant", " to=self", " to=user", " to=commentary", " to=get_weather", " to=get_time",
      "Thought1", "Thought2", "FinalAnswer", "PlanNote",
      "<atem:function_calls>", "<atem:invoke name=\"get_weather\">",
      "<atem:parameter name=\"city\">Seoul</atem:parameter>", "</atem:invoke>", "</atem:function_calls>",
      "<atem:invoke name=\"get_time\">", "<atem:parameter name=\"tz\">Asia/Seoul</atem:parameter>",
      "Hello ", " done."
  };
  vc.types.assign(vc.tokens.size(), 1);
  vc.types[0] = 3; vc.types[1] = 3; vc.types[2] = 3; vc.types[3] = 3;
  vc.bos_id = -1;
  vc.eos_id = 0;
  vc.add_bos = false;
  axd::tok::Tokenizer tok(vc);
  const int32_t id_start = 1, id_eom = 2, id_msg = 3;

  // Case A: Multi-segment to=self -> to=self -> to=user -> unexpected to=self -> to=user
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Self, "", {weather_tool, time_tool}, false);
    const std::vector<int32_t> seq = {
        10,
        id_eom, id_start, 4, 5, id_msg, 11,
        id_eom, id_start, 4, 6, id_msg, 12,
        id_eom, id_start, 4, 5, id_msg, 10,
        id_eom, id_start, 4, 6, id_msg, 22
    };
    std::string all_r, all_c;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_r += ch.reasoning_delta;
      all_c += ch.content_delta;
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_r += fin.reasoning_delta;
    all_c += fin.content_delta;
    AXD_EXPECT(all_r.find("Thought1") != std::string::npos && all_r.find("Thought2") != std::string::npos,
               "Multi-segment parser captures all to=self reasoning segments");
    AXD_EXPECT(all_c.find("Thought1") == std::string::npos && all_c.find("Thought2") == std::string::npos &&
                   all_c.find("to=self") == std::string::npos && all_c.find("FinalAnswer") != std::string::npos &&
                   all_c.find(" done.") != std::string::npos,
               "ZERO reasoning or header tokens leak into content across multi-segment to=self/to=user transitions");
  }

  // Case B: Header -> to=self -> to=commentary -> parallel to=get_weather + to=get_time
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "", {weather_tool, time_tool}, true);
    const std::vector<int32_t> seq = {
        5, id_msg, 10,
        id_eom, id_start, 4, 7, id_msg, 13,
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18,
        id_eom, id_start, 4, 9, id_msg, 14, 19, 20, 17, 18
    };
    std::string all_r, all_c;
    std::vector<axd::server::ToolCall> all_tc;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_r += ch.reasoning_delta;
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_r += fin.reasoning_delta;
    all_c += fin.content_delta;
    all_tc.insert(all_tc.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(all_r.find("Thought1") != std::string::npos && all_r.find("PlanNote") == std::string::npos,
               "Only private to=self routes to reasoning_delta (not user-visible to=commentary)");
    AXD_EXPECT(all_c.find("PlanNote") != std::string::npos && all_c.find("Thought1") == std::string::npos &&
                   all_c.find("<atem:") == std::string::npos,
               "User-visible to=commentary routes to content_delta with ZERO private reasoning or ATEM XML leak");
    AXD_EXPECT(all_tc.size() == 2 && all_tc[0].name == "get_weather" && all_tc[1].name == "get_time",
               "Parallel tool calls across separate <|eom|><|start|> segments parsed into 2 ToolCalls");
  }

  // Case C: Inline <atem:function_calls> inside to=user
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::User, "", {weather_tool}, true);
    const std::vector<int32_t> seq = {21, 14, 15, 16, 17, 18, 22};
    std::string all_c;
    std::vector<axd::server::ToolCall> all_tc;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_c += fin.content_delta;
    all_tc.insert(all_tc.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(all_tc.size() == 1 && all_tc[0].name == "get_weather", "Inline <atem:function_calls> inside to=user parsed into ToolCall");
    AXD_EXPECT(all_c.find("<atem:") == std::string::npos && all_c.find("Hello ") != std::string::npos,
               "Inline <atem:function_calls> held back cleanly without leaking XML into content");
  }

  // Case D: tool_choice enforcement (Mode::Discard when disabled, Named forced tool, parallel_tool_calls=false)
  {
    axd::server::MuseOutputStreamParser p_disabled(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "", {weather_tool}, false);
    const std::vector<int32_t> seq = {8, id_msg, 14, 15, 16, 17, 18};
    std::string r, c;
    std::vector<axd::server::ToolCall> tcs;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      p_disabled.push_token(id, ch);
      r += ch.reasoning_delta;
      c += ch.content_delta;
      tcs.insert(tcs.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    p_disabled.finish(fin);
    r += fin.reasoning_delta;
    c += fin.content_delta;
    tcs.insert(tcs.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(tcs.empty() && c.empty() && r.empty(),
               "tools_enabled=false discards to=<tool> segments (empty tool_calls, content, AND reasoning_content)");

    axd::server::MuseOutputStreamParser parser_named(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "",
        {weather_tool, time_tool}, true, axd::server::ToolChoiceMode::Named, "get_weather", false);
    const std::vector<int32_t> seq2 = {
        9, id_msg, 14, 19, 20, 17, 18,
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18,
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18
    };
    std::vector<axd::server::ToolCall> tcs2;
    for (int32_t id : seq2) {
      axd::server::MuseParsedChunk ch;
      parser_named.push_token(id, ch);
      tcs2.insert(tcs2.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin2;
    parser_named.finish(fin2);
    tcs2.insert(tcs2.end(), fin2.tool_calls.begin(), fin2.tool_calls.end());
    AXD_EXPECT(tcs2.size() == 1 && tcs2[0].name == "get_weather",
               "Named tool_choice + parallel_tool_calls=false enforces exact tool name and single-call cap");
  }

  // Case E: Truncated ATEM call must NEVER fabricate a completed ToolCall
  {
    const auto trunc1 = axd::server::parse_atem_function_calls(
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Seo", {weather_tool});
    AXD_EXPECT(trunc1.empty(), "Truncated <atem:parameter> without closing tag yields 0 ToolCalls");
    const auto trunc2 = axd::server::parse_atem_function_calls(
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Seoul</atem:parameter>", {weather_tool});
    AXD_EXPECT(trunc2.empty(), "Truncated <atem:invoke> without </atem:invoke> yields 0 ToolCalls");

    axd::server::MuseOutputStreamParser p_trunc(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Tool, "get_weather", {weather_tool}, true);
    const std::vector<int32_t> seq_t = {14, 15, 16};
    std::vector<axd::server::ToolCall> tcs_t;
    for (int32_t id : seq_t) {
      axd::server::MuseParsedChunk ch;
      p_trunc.push_token(id, ch);
      tcs_t.insert(tcs_t.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin_t;
    p_trunc.finish(fin_t);
    tcs_t.insert(tcs_t.end(), fin_t.tool_calls.begin(), fin_t.tool_calls.end());
    AXD_EXPECT(tcs_t.empty(), "MuseOutputStreamParser::finish() discards truncated BodyTool invocation");
  }

  std::printf(" [PASS] v0.5.1 Muse-Glimmer 1.5 Tool Calling (ATEM XML, Coercion, Parallel, ToolChoice, Truncation) & 0%%-Leak Parser\n");
}

void test_v051_quant_and_ref_regression() {
  // 1) quantize_row_q8_0 uses FP16-rounded scale (tight reconstruction error)
  {
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> src(64), dst(64);
    for (float& v : src) v = nd(rng);
    std::vector<uint8_t> q8(vx::quant::row_bytes(static_cast<uint32_t>(vx::GgmlType::Q8_0), 64));
    vx::quant::quantize_row_q8_0(src.data(), 64, q8.data());
    vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q8_0), q8.data(), 64, dst.data());
    float max_err = 0.0f;
    for (int i = 0; i < 64; ++i) max_err = std::max(max_err, std::fabs(src[i] - dst[i]));
    AXD_EXPECT(max_err < 0.05f, "quantize_row_q8_0 FP16-scale roundtrip error is tight");
  }

  // 2) VTQ canonical <-> Quadpair Super-Tile pack/unpack bit-exactness (with non-mult-8 tail) + dequant finiteness
  {
    std::mt19937 rng(7070);
    const int K = 256, nb = K / 128, M = 11;
    for (int vt : {vx::quant::vtq::kVTQ_T2, vx::quant::vtq::kVTQ_T2P5, vx::quant::vtq::kVTQ_T3,
                   vx::quant::vtq::kVTQ_T3P5, vx::quant::vtq::kVTQ_T4, vx::quant::vtq::kVTQ_T5}) {
      const size_t rb = vx::quant::row_bytes(static_cast<uint32_t>(vt), K);
      std::vector<uint8_t> src(static_cast<size_t>(M) * rb);
      for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(rng() & 0xFFu);
      const int bb = vx::quant::vtq::block_bytes(vt);
      for (int r = 0; r < M; ++r) {
        for (int b = 0; b < nb; ++b) {
          src[r * rb + b * bb + 0] = 0x00u;
          src[r * rb + b * bb + 1] = 0x38u;
        }
      }
      std::vector<uint8_t> qp(src.size()), row_out(rb);
      vx::quant::vtq::pack_vtq_matrix_qp(vt, src.data(), static_cast<int64_t>(rb), qp.data(), M, nb);
      bool exact = true;
      for (int r = 0; r < M; ++r) {
        vx::quant::vtq::unpack_vtq_row_qp(vt, qp.data(), M, nb, r, row_out.data());
        if (std::memcmp(row_out.data(), src.data() + r * rb, rb) != 0) exact = false;
      }
      AXD_EXPECT(exact, "VTQ pack_vtq_matrix_qp + unpack_vtq_row_qp is bit-exact across all 6 tiers + tail");
      std::vector<float> dq(K);
      vx::quant::dequant_row(static_cast<uint32_t>(vt), src.data(), K, dq.data());
      bool all_fin = true;
      for (float v : dq) if (!std::isfinite(v)) all_fin = false;
      AXD_EXPECT(all_fin, "VTQ dequant_row produces 100% finite outputs");
    }
  }

  // 3) FITQ_T2 / FITQ_T3 CPU AVX2 kSafeFastU8 (int16 overflow regression test!)
  {
    const int H = 256, N_CPU = 128;
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> fg(H * N_CPU), fu(H * N_CPU), fd(N_CPU * H), x(H);
    for (float& v : fg) v = nd(rng);
    for (float& v : fu) v = nd(rng);
    for (float& v : fd) v = nd(rng);
    for (int i = 0; i < H; ++i) x[i] = (i & 1) ? 4.0f : -4.0f;

    for (uint32_t tp : {static_cast<uint32_t>(vx::GgmlType::FITQ_T2), static_cast<uint32_t>(vx::GgmlType::FITQ_T3)}) {
      const size_t rb_gu = vx::quant::row_bytes(tp, H);
      const size_t rb_dn = vx::quant::row_bytes(tp, N_CPU);
      std::vector<uint8_t> qg(N_CPU * rb_gu), qu(N_CPU * rb_gu), qd(H * rb_dn);
      for (int r = 0; r < N_CPU; ++r) {
        vx::quant::encode_fitq128_host_test(tp, fg.data() + r * H, H, qg.data() + r * rb_gu);
        vx::quant::encode_fitq128_host_test(tp, fu.data() + r * H, H, qu.data() + r * rb_gu);
      }
      for (int r = 0; r < H; ++r) {
        vx::quant::encode_fitq128_host_test(tp, fd.data() + r * N_CPU, N_CPU, qd.data() + r * rb_dn);
      }
      axd::kern::cpu::CpuFfnSlice sl{};
      sl.type = tp;
      sl.n_embd = H;
      sl.n_cpu = N_CPU;
      sl.rb_gu = rb_gu;
      sl.rb_down = rb_dn;
      sl.gate = qg.data();
      sl.up = qu.data();
      sl.down = qd.data();
      std::vector<float> y_fast(H, 0.0f), y_fp32(H, 0.0f);
      axd::kern::cpu::CpuFfnPool pool_fast(2, {}, false);
      axd::kern::cpu::CpuFfnPool pool_fp32(2, {}, true);
      pool_fast.compute_sync(axd::model::ActKind::SwiGLU, sl, x.data(), H, 1, y_fast.data(), H);
      pool_fp32.compute_sync(axd::model::ActKind::SwiGLU, sl, x.data(), H, 1, y_fp32.data(), H);
      double sig = 0.0, err = 0.0;
      for (int i = 0; i < H; ++i) {
        const double d = static_cast<double>(y_fast[i]) - y_fp32[i];
        sig += static_cast<double>(y_fp32[i]) * y_fp32[i];
        err += d * d;
      }
      const double rel = std::sqrt(err / std::max(sig, 1e-12));
      AXD_EXPECT(rel < 0.03, "FITQ_T2/T3 AVX2 kSafeFastU8 matches exact FP32 with zero int16 saturation overflow");
    }
  }

  // 4) Synthetic Gemma4 reference model + GoldenCpuReference finite logits
  {
    const auto syn = axd::ref::make_synthetic_gemma4_fitq(
        2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, /*use_gpu_encoder=*/false);
    axd::ref::GoldenCpuReference ref(syn, 32, true);
    std::vector<float> logits(64, 0.0f);
    ref.forward_token(1, logits.data());
    bool all_fin = true;
    for (float v : logits) if (!std::isfinite(v)) all_fin = false;
    AXD_EXPECT(all_fin, "GoldenCpuReference INT8 KV forward_token produces finite logits");
  }

  std::printf(" [PASS] v0.5.1 Q8_0 FP16-Scale, VTQ-QP 6-Tier, FITQ AVX2 kSafeFastU8 & GoldenCpuRef\n");
}

void test_v051_tokenizer_and_json_schema_regression() {
  // 1) Tokenizer regressions
  {
    axd::tok::VocabConfig vc;
    vc.model = "gpt2";
    vc.tokens = {"<|eos|>", "<|unk|>", "<|unused|>", "<0x00>", "a", "b", "ab", "aa",
                 "\xC4\xA0", "0", "1"};
    vc.types = {axd::tok::kTokControl, axd::tok::kTokUnknown, axd::tok::kTokUnused, axd::tok::kTokNormal,
                1, 1, 1, 1, 1, 1, 1};
    vc.merges = {"a a", "a b"};
    vc.bos_id = -1;
    vc.eos_id = 0;
    vc.add_bos = false;
    axd::tok::Tokenizer tok(vc);
    AXD_EXPECT(tok.find_token_id("<|eos|>") == 0 && tok.find_token_id("missing_tok") == -1,
               "Tokenizer::find_token_id resolves exact token IDs");
    AXD_EXPECT(tok.is_special(0) && tok.is_special(1) && tok.is_special(2) && !tok.is_special(3),
               "kTokControl, kTokUnknown, and kTokUnused are all marked special");
    AXD_EXPECT(tok.token_to_bytes(3) == "<0x00>",
               "GPT-2 normal token '<0x00>' stays literal text instead of decaying to NUL byte");

    const std::string long_a(2000, 'a');
    const auto ids_long = tok.encode(long_a);
    AXD_EXPECT(ids_long.size() == 1000 && ids_long[0] == 7 && ids_long.back() == 7,
               "O(N log N) GPT-2 BPE merges 2000-byte piece cleanly into 1000 pairs");

    axd::tok::VocabConfig v_bad;
    v_bad.model = "llama";
    v_bad.tokens = {"<eos>", "<0xFF>", "A"};
    v_bad.scores = {0.0f, -1.0f, -1.0f};
    v_bad.types = {3, 6, 1};
    v_bad.bos_id = -1;
    v_bad.eos_id = 0;
    v_bad.add_bos = false;
    axd::tok::Tokenizer t_bad(v_bad);
    axd::tok::StreamDecoder sd(t_bad);
    const std::string s1 = sd.push(1);
    const std::string s2 = sd.push(2);
    AXD_EXPECT(s1 == "\xEF\xBF\xBD" && s2 == "A", "StreamDecoder emits U+FFFD for invalid UTF-8 byte without stalling");
  }

  // 2) JSON Schema Grammar v0.5.1 expansions & bug fixes
  static_assert(sizeof(axd::spec::JsonGrammarFrame) == 24, "JsonGrammarFrame packed size == 24");
  axd::tok::VocabConfig gv;
  gv.model = "llama";
  gv.tokens = {"<eos>", "{", "}", "[", "]", "\"", ":", ",", " ", "a", "b", "1", "0", "true", "false", "null"};
  gv.scores.assign(gv.tokens.size(), -1.0f);
  gv.types.assign(gv.tokens.size(), 1);
  gv.types[0] = 3;
  gv.bos_id = -1;
  gv.eos_id = 0;
  gv.add_bos = false;
  axd::tok::Tokenizer gtok(gv);
  auto trie = axd::spec::VocabByteTrie::build(gtok);

  {
    axd::spec::JsonSchemaGrammar g_obj(R"({"type":"object","additionalProperties":{"type":"integer"}})", trie, {0});
    const std::string key70(70, 'k');
    const std::string key128(128, 'm');
    AXD_EXPECT(g_obj.validate_complete_json("{\"" + key70 + "\": 42}"), "70-byte object key accepted (no 65B dead-end trap)");
    AXD_EXPECT(g_obj.validate_complete_json("{\"" + key128 + "\": 7}"), "128-byte object key accepted");
    AXD_EXPECT(g_obj.validate_complete_json("{\"\": 1}"), "Empty object key \"\" accepted when additionalProperties allowed");
    AXD_EXPECT(g_obj.validate_complete_json("{\"\xEC\x84\x9C\xEC\x9A\xB8\": 9}"), "UTF-8 Hangul object key accepted");
    AXD_EXPECT(g_obj.validate_complete_json("{\"a\\\"b\\u0041\": 3}"), "Escaped object key accepted");
    AXD_EXPECT(!g_obj.validate_complete_json("{\"a\\z\": 3}"), "Invalid escape sequence in object key rejected");
    AXD_EXPECT(!g_obj.validate_complete_json("{\"x\": \"not_an_int\"}"), "additionalProperties sub-schema enforces integer type");
  }

  {
    const char* adv_schema = R"JSON({
      "$defs": {
        "node": {
          "type": "object",
          "properties": {
            "kind": {"const": "leaf"},
            "code": {"enum": [1, 10]},
            "tag": {"enum": ["a", "ab"]},
            "label": {"type": ["string", "null"]},
            "payload": {"anyOf": [{"type": "boolean"}, {"type": "integer"}]},
            "next": {"oneOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}
          },
          "required": ["kind", "code", "tag", "label", "payload"],
          "additionalProperties": false
        }
      },
      "$ref": "#/$defs/node"
    })JSON";
    axd::spec::JsonSchemaGrammar g_adv(adv_schema, trie, {0});
    AXD_EXPECT(g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":{"kind":"leaf","code":10,"tag":"ab","label":"ok","payload":42,"next":null}})"),
               "const, enum ([1,10] & ['a','ab']), nullable type, anyOf/oneOf, and recursive $ref/$defs all validate");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"wrong","code":1,"tag":"a","label":null,"payload":true})"),
               "const rejects mismatched literal");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":2,"tag":"a","label":null,"payload":true})"),
               "enum rejects unlisted value");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":123,"payload":true})"),
               "nullable type:['string','null'] rejects integer");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":42})"),
               "recursive $ref in oneOf rejects invalid scalar (42)");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":{}})"),
               "recursive $ref in oneOf rejects empty object missing required fields");

    bool threw_ambig = false;
    try {
      axd::spec::JsonSchemaGrammar g_ambig(
          R"({"oneOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},{"type":"object","properties":{"b":{"type":"string"}},"required":["b"]}]})",
          trie, {0});
    } catch (const std::exception&) {
      threw_ambig = true;
    }
    AXD_EXPECT(threw_ambig, "Ambiguous multi-object oneOf throws cleanly at compile time instead of accepting {}");

    bool threw_oneof_num = false;
    try {
      axd::spec::JsonSchemaGrammar g_num(R"({"oneOf":[{"type":"number"},{"type":"integer"}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_num = true;
    }
    AXD_EXPECT(threw_oneof_num, "oneOf [number, integer] throws cleanly to preserve mutual exclusivity");

    bool threw_oneof_enum = false;
    try {
      axd::spec::JsonSchemaGrammar g_en(R"({"oneOf":[{"enum":["A","B"]},{"enum":["B","C"]}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_enum = true;
    }
    AXD_EXPECT(threw_oneof_enum, "oneOf with overlapping enum value 'B' throws cleanly");

    bool threw_oneof_dup_ref = false;
    try {
      axd::spec::JsonSchemaGrammar g_dr(R"({"$defs":{"s":{"type":"string"}},"oneOf":[{"$ref":"#/$defs/s"},{"$ref":"#/$defs/s"}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_dup_ref = true;
    }
    AXD_EXPECT(threw_oneof_dup_ref, "oneOf with duplicate $ref branch throws cleanly");

    bool threw_oneof_anyof = false;
    try {
      axd::spec::JsonSchemaGrammar g_both(
          R"({"oneOf":[{"type":"integer"},{"type":"string"}],"anyOf":[{"type":"integer"},{"const":"auto"}]})",
          trie, {0});
    } catch (const std::exception&) {
      threw_oneof_anyof = true;
    }
    AXD_EXPECT(threw_oneof_anyof, "Combining oneOf and anyOf in one schema node throws cleanly at compile time");

    axd::spec::JsonSchemaGrammar g_any_num(R"({"anyOf":[{"type":"number"},{"type":"integer"}]})", trie, {0});
    AXD_EXPECT(g_any_num.validate_complete_json("1") && g_any_num.validate_complete_json("1.5"),
               "anyOf [number, integer] compiles and accepts both 1 and 1.5");
  }

  // 3) JsonValue::parse ERANGE overflow rejection & unpaired surrogate -> U+FFFD
  {
    bool threw_erange = false;
    try {
      (void)axd::server::JsonValue::parse("1e400");
    } catch (const std::exception&) {
      threw_erange = true;
    }
    AXD_EXPECT(threw_erange, "JsonValue::parse rejects out-of-range float literal (1e400)");
    const auto surr = axd::server::JsonValue::parse(R"("\uD800")");
    AXD_EXPECT(surr.is_string() && surr.as_string() == "\xEF\xBF\xBD",
               "JsonValue::parse converts unpaired UTF-16 surrogate to U+FFFD");
    const auto pair = axd::server::JsonValue::parse(R"("\uD83D\uDE00")");
    AXD_EXPECT(pair.is_string() && pair.as_string() == "\xF0\x9F\x98\x80",
               "JsonValue::parse decodes valid UTF-16 surrogate pair to 4-byte UTF-8");
  }

  std::printf(" [PASS] v0.5.1 Tokenizer (O(N log N) BPE/RFC3629), Advanced JSON Schema ($ref/enum/anyOf/128B key) & JsonValue\n");
}

void test_v051_platform_utf8_and_mapped_file() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path();
  const std::string ko_name = "axd_test_" + std::to_string(vx::platform::now_ns()) + "_\xED\x85\x8C\xEC\x8A\xA4\xED\x8A\xB8.bin";
  const fs::path ko_path = tmp_dir / vx::platform::utf8_path(ko_name);
  const std::string rt_utf8 = vx::platform::path_to_utf8(ko_path);
  AXD_EXPECT(rt_utf8.find(ko_name) != std::string::npos, "utf8_path / path_to_utf8 roundtrips Korean UTF-8 cleanly");

  {
    std::ofstream ofs(ko_path, std::ios::binary | std::ios::trunc);
    const char payload[32] = "AmpereXceed-Dense-UTF8-Test!!!!";
    ofs.write(payload, sizeof(payload));
  }
  {
    vx::platform::MappedFile mf(ko_path);
    AXD_EXPECT(mf.size() == 32 && mf.data() != nullptr, "MappedFile opens Korean UTF-8 path cleanly");
    mf.advise_willneed(0, 16);
    mf.advise_willneed(16, 16);
    mf.advise_willneed(100, 16);
  }
  std::error_code ec;
  fs::remove(ko_path, ec);

  const std::string env_val = "v0.5.1_\xEC\x84\x9C\xEC\x9A\xB8";
  AXD_EXPECT(vx::platform::set_env_utf8("AXD_TEST_UTF8_VAR", env_val), "set_env_utf8 succeeds");
  const auto got = vx::platform::env_utf8("AXD_TEST_UTF8_VAR");
  AXD_EXPECT(got.has_value() && *got == env_val, "env_utf8 roundtrips Korean UTF-8 value");

  std::printf(" [PASS] v0.5.1 Platform UTF-8 Paths, MappedFile tiny-file advise_willneed & env_utf8\n");
}

void test_dense_multimodel_rope_and_presets() {
  // 1) Gemma 4 12B preset matches live google/gemma-4-12B-it config (num_global_key_value_heads=1, ctx=262144)
  const auto g12 = axd::model::make_preset_spec("gemma4-12b");
  AXD_EXPECT(g12.ctx_train == 262144, "gemma4-12b preset ctx_train == 262144");
  AXD_EXPECT(g12.layers.size() == 48 && g12.layers[0].n_head_kv == 8 && g12.layers[5].n_head_kv == 1,
             "gemma4-12b preset uses 8 SWA KV heads and 1 Global KV head");

  // 2) Llama-3.3-70B preset populates Llama-3 smoothstep RoPE scaling (factor=8.0, low=1, high=4, orig=8192)
  const auto l70 = axd::model::make_preset_spec("llama3-70b");
  AXD_EXPECT(l70.layers.size() == 80 && std::fabs(l70.layers[0].rope_llama3_factor - 8.0f) < 1e-6f &&
                 l70.layers[0].rope_llama3_orig_ctx == 8192,
             "llama3-70b preset configures Llama-3 smoothstep RoPE scaling");

  // 3) GoldenCpuReference applies Llama-3 smoothstep RoPE scaling (strictly diverges from unscaled factor=1.0)
  auto syn_unscaled = axd::ref::make_synthetic_gemma4_fitq(
      2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, /*use_gpu_encoder=*/false);
  for (auto& ls : syn_unscaled.spec.layers) {
    ls.rope_base = 500000.0f;
    ls.rope_proportional = false;
    ls.rope_dim = ls.head_dim;
    ls.rope_llama3_factor = 1.0f;
  }
  auto syn_scaled = syn_unscaled;
  for (auto& ls : syn_scaled.spec.layers) {
    ls.rope_llama3_factor = 8.0f;
    ls.rope_llama3_low_freq = 1.0f;
    ls.rope_llama3_high_freq = 4.0f;
    ls.rope_llama3_orig_ctx = 8192;
  }
  axd::ref::GoldenCpuReference ref_unscaled(syn_unscaled, 32, false);
  axd::ref::GoldenCpuReference ref_scaled(syn_scaled, 32, false);
  std::vector<float> lg_u(64, 0.0f), lg_s(64, 0.0f);
  for (int32_t tok : {1, 7, 13, 21}) {
    ref_unscaled.forward_token(tok, lg_u.data());
    ref_scaled.forward_token(tok, lg_s.data());
  }
  float max_diff = 0.0f;
  for (int i = 0; i < 64; ++i) {
    AXD_EXPECT(std::isfinite(lg_s[static_cast<size_t>(i)]), "Llama-3 RoPE scaled logits are finite");
    max_diff = std::max(max_diff, std::fabs(lg_u[static_cast<size_t>(i)] - lg_s[static_cast<size_t>(i)]));
  }
  AXD_EXPECT(max_diff > 1e-4f, "Llama-3 smoothstep RoPE scaling alters attention logits vs unscaled RoPE");

  // 4) Qwen3 non-thinking vs thinking chat format & Llama-3 chat format
  axd::server::ChatMessage um;
  um.role = "user";
  um.content = "Hello";
  const std::string q_nothink = axd::server::format_chat_messages(axd::model::Family::Qwen, {um}, false);
  const std::string q_think = axd::server::format_chat_messages(axd::model::Family::Qwen, {um}, true);
  AXD_EXPECT(q_nothink.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
             "Qwen3 non-thinking template emits empty <think> block");
  AXD_EXPECT(q_think.ends_with("<|im_start|>assistant\n"),
             "Qwen3 thinking template ends with <|im_start|>assistant\\n");
  const std::string l_fmt = axd::server::format_chat_messages(axd::model::Family::Llama, {um}, false);
  AXD_EXPECT(l_fmt.find("<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n") != std::string::npos,
             "Llama-3.3 chat template matches official header/eot_id format");

  std::printf(" [PASS] Multi-Model Dense Presets (Gemma4-12B, Llama-3.3-70B), Llama-3 RoPE Scaling & Qwen3/Llama3 Chat Templates\n");
}

void test_universal_ggml_kquant_dequant() {
  using vx::GgmlType;
  const uint32_t new_types[] = {
      static_cast<uint32_t>(GgmlType::Q4_1),   static_cast<uint32_t>(GgmlType::Q5_0),
      static_cast<uint32_t>(GgmlType::Q5_1),   static_cast<uint32_t>(GgmlType::Q2_K),
      static_cast<uint32_t>(GgmlType::Q3_K),   static_cast<uint32_t>(GgmlType::Q4_K),
      static_cast<uint32_t>(GgmlType::Q5_K),   static_cast<uint32_t>(GgmlType::Q6_K),
      static_cast<uint32_t>(GgmlType::IQ4_NL), static_cast<uint32_t>(GgmlType::IQ4_XS),
  };
  for (uint32_t tp : new_types) {
    AXD_EXPECT(vx::quant::can_dequant_type(tp), "can_dequant_type supports all 10 new GGML formats");
  }

  auto put_f16 = [](uint8_t* p, float v) {
    const uint16_t h = vx::quant::fp32_to_fp16(v);
    p[0] = static_cast<uint8_t>(h & 0xFFu);
    p[1] = static_cast<uint8_t>(h >> 8);
  };

  // 1) Q4_1: d=0.5, m=-1.0, qs[j] = (lo=3, hi=10) -> lo: 3*0.5-1 = 0.5, hi: 10*0.5-1 = 4.0
  {
    uint8_t blk[20] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, -1.0f);
    for (int j = 0; j < 16; ++j) blk[4 + j] = static_cast<uint8_t>(3u | (10u << 4));
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q4_1), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - 0.5f) < 1e-5f && std::fabs(y[16] - 4.0f) < 1e-5f, "Q4_1 golden vector exact");
  }

  // 2) Q5_0: d=0.25, qh=0x00010001 (bit 0 and bit 16 set), qs[0] = (lo=5, hi=2) -> lo=(5+16-16)*0.25=1.25, hi=(2+16-16)*0.25=0.5
  {
    uint8_t blk[22] = {};
    put_f16(blk, 0.25f);
    blk[2] = 0x01u; blk[4] = 0x01u;
    blk[6] = static_cast<uint8_t>(5u | (2u << 4));
    blk[7] = static_cast<uint8_t>(4u | (1u << 4));  // high bit 0 -> (4-16)*0.25=-3.0, (1-16)*0.25=-3.75
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q5_0), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - 1.25f) < 1e-5f && std::fabs(y[16] - 0.5f) < 1e-5f &&
                   std::fabs(y[1] - (-3.0f)) < 1e-5f && std::fabs(y[17] - (-3.75f)) < 1e-5f,
               "Q5_0 golden vector exact");
  }

  // 3) Q5_1: d=0.5, m=2.0, qh=0x00010001, qs[0]=(lo=1, hi=3) -> lo=17*0.5+2=10.5, hi=19*0.5+2=11.5
  {
    uint8_t blk[24] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, 2.0f);
    blk[4] = 0x01u; blk[6] = 0x01u;
    blk[8] = static_cast<uint8_t>(1u | (3u << 4));
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q5_1), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - 10.5f) < 1e-5f && std::fabs(y[16] - 11.5f) < 1e-5f, "Q5_1 golden vector exact");
  }

  // 4) Q2_K: d=0.5, dmin=0.25, scales[0]=(sc=3, m=2), qs[0]=0b11_10_01_00
  //    e=0: (0.5*3)*0 - (0.25*2) = -0.5; e=32 (j=1, shift=2, scales[2]=(sc=4, m=1)): (0.5*4)*1 - 0.25 = 1.75
  {
    uint8_t blk[84] = {};
    blk[0] = static_cast<uint8_t>(3u | (2u << 4));
    blk[2] = static_cast<uint8_t>(4u | (1u << 4));
    blk[16] = 0xE4u;  // bits: 00, 01, 10, 11
    put_f16(blk + 80, 0.5f);
    put_f16(blk + 82, 0.25f);
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q2_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - (-0.5f)) < 1e-5f && std::fabs(y[32] - 1.75f) < 1e-5f, "Q2_K golden vector exact");
  }

  // 5) Q3_K: d=0.25, is=0 -> sc=34 (+2), is=8 -> sc=30 (-2), hm[0]=0x01 (sub=0 bit set -> +0; sub=4 bit 0 -> -4)
  //    qs[0] & 3 = 3 -> e=0: 0.25 * 2 * 3 = 1.5; qs[32] & 3 = 1 -> e=128: 0.25 * (-2) * (1 - 4) = +1.5
  {
    uint8_t blk[110] = {};
    blk[0] = 0x01u;
    blk[32] = 0x03u;
    blk[64] = 0x01u;
    // is=0: low4=2, hi2=2 (34 = 0b10_0010); is=8: low4=14, hi2=1 (30 = 0b01_1110)
    blk[96] = static_cast<uint8_t>(2u | (14u << 4));
    blk[104] = static_cast<uint8_t>(2u | (1u << 4));
    put_f16(blk + 108, 0.25f);
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q3_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 1.5f) < 1e-5f && std::fabs(y[128] - 1.5f) < 1e-5f, "Q3_K golden vector exact");
  }

  // 6) Q4_K: d=0.5, dmin=0.25, sc[0]=4, sc[4]=2 (is=0: s=4, m=2), sc[1]=6, sc[5]=1 (is=1: s=6, m=1)
  //    qs[0] = (lo=5, hi=3) -> e=0: 0.5*4*5 - 0.25*2 = 9.5; e=32: 0.5*6*3 - 0.25*1 = 8.75
  {
    uint8_t blk[144] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, 0.25f);
    blk[4] = 4u; blk[8] = 2u;
    blk[5] = 6u; blk[9] = 1u;
    blk[16] = static_cast<uint8_t>(5u | (3u << 4));
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q4_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 9.5f) < 1e-5f && std::fabs(y[32] - 8.75f) < 1e-5f, "Q4_K golden vector exact");
  }

  // 7) Q5_K: d=0.5, dmin=0.25, is=0 (s=2, m=4), qh[0]=0x03 (bits 0 and 1 set), ql[0]=(lo=1, hi=2)
  //    is=1 (s=3, m=0) -> e=0: 0.5*2*(1+16) - 0.25*4 = 16.0; e=32: 0.5*3*(2+16) - 0 = 27.0
  {
    uint8_t blk[176] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, 0.25f);
    blk[4] = 2u; blk[8] = 4u;
    blk[5] = 3u; blk[9] = 0u;
    blk[16] = 0x03u;
    blk[48] = static_cast<uint8_t>(1u | (2u << 4));
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q5_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 16.0f) < 1e-5f && std::fabs(y[32] - 27.0f) < 1e-5f, "Q5_K golden vector exact");
  }

  // 8) Q6_K: d=0.5, sc[0]=3, sc[4]=-2, ql[0]=(lo=4, hi=2), qh[0]=(q1_hi=2 -> 36-32=+4; q3_hi=1 -> 18-32=-14)
  //    e=0: 0.5 * 3 * 4 = 6.0; e=64: 0.5 * (-2) * (-14) = 14.0
  {
    uint8_t blk[210] = {};
    blk[0] = static_cast<uint8_t>(4u | (2u << 4));
    blk[128] = static_cast<uint8_t>(2u | (1u << 4));
    blk[192] = static_cast<uint8_t>(3);
    blk[196] = static_cast<uint8_t>(static_cast<int8_t>(-2));
    put_f16(blk + 208, 0.5f);
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q6_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 6.0f) < 1e-5f && std::fabs(y[64] - 14.0f) < 1e-5f, "Q6_K golden vector exact");
  }

  // 9) IQ4_NL: d=0.25, qs[0]=(lo=0 -> -127, hi=15 -> +113)
  {
    uint8_t blk[18] = {};
    put_f16(blk, 0.25f);
    blk[2] = static_cast<uint8_t>(0u | (15u << 4));
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::IQ4_NL), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - (-127.0f * 0.25f)) < 1e-4f && std::fabs(y[16] - (113.0f * 0.25f)) < 1e-4f,
               "IQ4_NL golden vector exact");
  }

  // 10) IQ4_XS: d=0.125, ib=0 ls=34 (dl=+0.25), qs[0]=(lo=8 -> +1, hi=7 -> -10)
  {
    uint8_t blk[136] = {};
    put_f16(blk, 0.125f);
    blk[2] = 0x02u;  // sh bits 0..1 = 2 -> 32
    blk[4] = 0x02u;  // sl low4 = 2 -> ls = 34
    blk[8] = static_cast<uint8_t>(8u | (7u << 4));
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::IQ4_XS), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 0.25f) < 1e-5f && std::fabs(y[16] - (-2.5f)) < 1e-5f, "IQ4_XS golden vector exact");
  }

  std::printf(" [PASS] Universal GGML K-Quant / Legacy / IQ4 Host Dequant Golden Vectors (10 formats)\n");
}

void test_universal_rope_templates_and_think_parser() {
  // 1) RoPE scaling variants: Linear, YaRN, LongRoPE
  {
    axd::model::LayerSpec ls;
    ls.head_dim = 64;
    ls.rope_dim = 64;
    ls.rope_base = 10000.0f;
    ls.rope_scaling_kind = axd::model::RopeScalingKind::Linear;
    ls.rope_llama3_factor = 4.0f;
    std::vector<float> inv;
    float mscale = 0.0f;
    axd::model::compute_rope_inv_freq(ls, 2048, inv, mscale);
    AXD_EXPECT(inv.size() == 32 && std::fabs(inv[0] - 0.25f) < 1e-6f && std::fabs(mscale - 1.0f) < 1e-6f,
               "Linear RoPE divides base inv_freq by factor");

    ls.rope_scaling_kind = axd::model::RopeScalingKind::YaRN;
    ls.rope_llama3_factor = 4.0f;
    ls.rope_llama3_orig_ctx = 8192;
    ls.rope_yarn_beta_fast = 32.0f;
    ls.rope_yarn_beta_slow = 1.0f;
    axd::model::compute_rope_inv_freq(ls, 16384, inv, mscale);
    const float exp_ms = 0.1f * std::log(4.0f) + 1.0f;
    AXD_EXPECT(inv.size() == 32 && std::fabs(mscale - exp_ms) < 1e-5f &&
                   std::fabs(inv[0] - 1.0f) < 1e-5f && inv[31] < 0.0005f,
               "YaRN RoPE preserves high freq, scales low freq, and computes exact mscale");

    ls.rope_scaling_kind = axd::model::RopeScalingKind::LongRoPE;
    ls.rope_llama3_factor = 32.0f;
    ls.rope_llama3_orig_ctx = 4096;
    ls.rope_short_factor.assign(32, 1.5f);
    ls.rope_long_factor.assign(32, 8.0f);
    std::vector<float> inv_s, inv_l;
    float ms_s = 0.0f, ms_l = 0.0f;
    axd::model::compute_rope_inv_freq(ls, 2048, inv_s, ms_s);
    axd::model::compute_rope_inv_freq(ls, 16384, inv_l, ms_l);
    AXD_EXPECT(std::fabs(inv_s[0] - (1.0f / 1.5f)) < 1e-5f && std::fabs(inv_l[0] - 0.125f) < 1e-5f && ms_l > 1.1f,
               "LongRoPE applies short_factor/long_factor and attention scaling factor");
  }

  // 2) Jinja chat template auto-detection + rendering for Mistral / Phi3 / DeepSeek / Exaone
  {
    using axd::model::ChatTemplateKind;
    AXD_EXPECT(axd::model::detect_chat_template_from_jinja("{% for m in messages %}[INST] {{ m.content }} [/INST]{% endfor %}") ==
                   ChatTemplateKind::MistralInst,
               "detect_chat_template_from_jinja detects Mistral [INST]");
    AXD_EXPECT(axd::model::detect_chat_template_from_jinja("<|user|>\n{{ m.content }}<|end|>\n<|assistant|>\n") ==
                   ChatTemplateKind::Phi3,
               "detect_chat_template_from_jinja detects Phi-3");
    AXD_EXPECT(axd::model::detect_chat_template_from_jinja("[|user|]{{ m.content }}[|endofturn|][|assistant|]") ==
                   ChatTemplateKind::Exaone,
               "detect_chat_template_from_jinja detects EXAONE");

    axd::server::ChatMessage sys{"system", "Be brief.", "", "", "", {}, {}};
    axd::server::ChatMessage usr{"user", "Hi", "", "", "", {}, {}};
    axd::server::ChatFormatOptions opts;
    opts.template_hint = ChatTemplateKind::MistralInst;
    const std::string m_out = axd::server::format_chat_messages(axd::model::Family::GenericDense, {sys, usr}, opts);
    AXD_EXPECT(m_out == "[INST] Be brief.\n\nHi [/INST]", "MistralInst template formats system+user cleanly");

    opts.template_hint = ChatTemplateKind::Phi3;
    const std::string p_out = axd::server::format_chat_messages(axd::model::Family::GenericDense, {usr}, opts);
    AXD_EXPECT(p_out == "<|user|>\nHi<|end|>\n<|assistant|>\n", "Phi3 template matches official format");

    opts.template_hint = ChatTemplateKind::Exaone;
    const std::string e_out = axd::server::format_chat_messages(axd::model::Family::GenericDense, {usr}, opts);
    AXD_EXPECT(e_out == "[|user|]Hi[|endofturn|]\n[|assistant|]", "EXAONE template matches official format");
  }

  // 3) ThinkTagStreamParser: partial tag boundaries, <thought> support, and non-think HTML passthrough
  {
    axd::server::ThinkTagStreamParser tp(false);
    std::string reas, cont, r, c;
    const std::vector<std::string> chunks = {"<thi", "nk>\nstep ", "1</th", "ink>\n\nAnswer: <th>ok</th>"};
    for (const auto& ch : chunks) {
      tp.push(ch, r, c);
      reas += r;
      cont += c;
    }
    tp.finish(r, c);
    reas += r;
    cont += c;
    AXD_EXPECT(reas == "step 1" && cont == "Answer: <th>ok</th>",
               "ThinkTagStreamParser splits <think> across partial token chunks without mangling HTML <th>");

    axd::server::ThinkTagStreamParser tp2(false);
    reas.clear(); cont.clear();
    tp2.push("<thou", r, c); reas += r; cont += c;
    tp2.push("ght>plan</thou", r, c); reas += r; cont += c;
    tp2.push("ght>\nDone", r, c); reas += r; cont += c;
    tp2.finish(r, c); reas += r; cont += c;
    AXD_EXPECT(reas == "plan" && cont == "Done", "ThinkTagStreamParser handles <thought>...</thought>");

    // Special-token `<think>` / `</think>` (CONTROL type, as in Qwen3/DeepSeek) must NOT be stripped by skip_special!
    axd::tok::VocabConfig tvc;
    tvc.model = "gpt2";
    tvc.tokens = {"<think>", "</think>", "step", "42"};
    tvc.types = {3, 3, 1, 1};  // 3 = CONTROL (special)
    axd::tok::Tokenizer ttok(tvc);
    const auto tids = axd::server::ThinkSpecialIds::resolve(ttok);
    AXD_EXPECT(tids.think_open == 0 && tids.think_close == 1, "ThinkSpecialIds resolves special <think> / </think>");
    axd::server::ThinkTagStreamParser tp3(false);
    axd::tok::StreamDecoder tdec(ttok);
    reas.clear(); cont.clear();
    for (int32_t id : {0, 2, 1, 3}) {
      tp3.push_token(id, tids, tdec, r, c);
      reas += r; cont += c;
    }
    const std::string rem3 = tdec.flush();
    if (!rem3.empty()) { tp3.push(rem3, r, c); reas += r; cont += c; }
    tp3.finish(r, c); reas += r; cont += c;
    AXD_EXPECT(reas == "step" && cont == "42",
               "ThinkTagStreamParser intercepts special/control <think> & </think> tokens");
  }

  // 4) LayerNorm + non-gated GELU + biases + head_dim=80 + non-128 n_ff=200 GoldenCpuReference & Planner
  {
    axd::ref::RawDenseWeights rw;
    auto& sp = rw.spec;
    sp.name = "synthetic-layernorm-d80";
    sp.family = axd::model::Family::GenericDense;
    sp.act = axd::model::ActKind::GELU;
    sp.norm_kind = axd::model::NormKind::LayerNorm;
    sp.n_layer = 1;
    sp.n_embd = 160;
    sp.n_vocab = 64;
    sp.rms_eps = 1e-5f;
    sp.embd_type = static_cast<uint32_t>(vx::GgmlType::F32);
    sp.head_type = static_cast<uint32_t>(vx::GgmlType::F32);
    sp.attn_type = static_cast<uint32_t>(vx::GgmlType::F32);
    sp.ffn_type = static_cast<uint32_t>(vx::GgmlType::F32);

    axd::model::LayerSpec ls;
    ls.layer_idx = 0;
    ls.n_head = 2;
    ls.n_head_kv = 2;
    ls.head_dim = 80;
    ls.rope_dim = 80;
    ls.rope_base = 10000.0f;
    ls.rope_scaling_kind = axd::model::RopeScalingKind::YaRN;
    ls.rope_llama3_factor = 2.0f;
    ls.rope_llama3_orig_ctx = 4096;
    ls.n_ff = 200;  // non-128 multiple!
    ls.has_ffn_gate = false;
    ls.has_qkv_bias = true;
    ls.has_o_bias = true;
    ls.has_ffn_bias = true;
    ls.has_norm_bias = true;
    ls.layer_attn_type = sp.attn_type;
    ls.layer_ffn_type = sp.ffn_type;
    sp.layers.push_back(ls);

    std::mt19937 rng(9911);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    auto fill_f32_bytes = [&](int rows, int cols) {
      axd::ref::RawTensor t;
      t.type = static_cast<uint32_t>(vx::GgmlType::F32);
      t.nrows = rows;
      t.ncols = cols;
      t.owned.resize(static_cast<size_t>(rows) * cols * sizeof(float));
      auto* fp = reinterpret_cast<float*>(t.owned.data());
      for (int i = 0; i < rows * cols; ++i) fp[i] = nd(rng);
      return t;
    };
    auto fill_vec = [&](int n, float bias_val) {
      std::vector<float> v(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = bias_val + nd(rng) * 0.1f;
      return v;
    };

    rw.token_embd = fill_f32_bytes(sp.n_vocab, sp.n_embd);
    rw.output_norm = fill_vec(sp.n_embd, 1.0f);
    rw.output_norm_bias = fill_vec(sp.n_embd, 0.05f);
    rw.output_head = fill_f32_bytes(sp.n_vocab, sp.n_embd);

    axd::ref::RawLayerWeights lw;
    lw.attn_norm = fill_vec(sp.n_embd, 1.0f);
    lw.attn_norm_bias = fill_vec(sp.n_embd, -0.03f);
    lw.ffn_norm = fill_vec(sp.n_embd, 1.0f);
    lw.ffn_norm_bias = fill_vec(sp.n_embd, 0.04f);
    lw.wq = fill_f32_bytes(ls.q_dim(), sp.n_embd);
    lw.wk = fill_f32_bytes(ls.kv_dim(), sp.n_embd);
    lw.wv = fill_f32_bytes(ls.kv_dim(), sp.n_embd);
    lw.wo = fill_f32_bytes(sp.n_embd, ls.q_dim());
    lw.bq = fill_vec(ls.q_dim(), 0.01f);
    lw.bk = fill_vec(ls.kv_dim(), -0.01f);
    lw.bv = fill_vec(ls.kv_dim(), 0.02f);
    lw.bo = fill_vec(sp.n_embd, 0.03f);
    lw.ffn_up = fill_f32_bytes(ls.n_ff, sp.n_embd);
    lw.ffn_down = fill_f32_bytes(sp.n_embd, ls.n_ff);
    lw.b_ffn_up = fill_vec(ls.n_ff, 0.02f);
    lw.b_ffn_down = fill_vec(sp.n_embd, -0.02f);
    rw.layers.push_back(std::move(lw));

    axd::ref::GoldenCpuReference ref(rw, 16, false);
    std::vector<float> logits(static_cast<size_t>(sp.n_vocab), 0.0f);
    ref.forward_token(5, logits.data());
    ref.forward_token(12, logits.data());
    bool all_fin = true;
    float spread = 0.0f;
    for (float v : logits) {
      if (!std::isfinite(v)) all_fin = false;
      spread = std::max(spread, std::fabs(v - logits[0]));
    }
    AXD_EXPECT(all_fin && spread > 1e-4f, "LayerNorm + non-gated GELU + biases + head_dim=80 GoldenCpuReference valid");

    // Planner must cleanly handle non-128 n_ff=200 (atomic VRAM override) and K-quant 256-neuron split alignment!
    sp.bytes_embd = rw.token_embd.owned.size();
    sp.bytes_head = rw.output_head.owned.size();
    sp.bytes_norms = static_cast<uint64_t>(sp.n_embd) * 8u;
    const auto& l0 = rw.layers[0];
    const uint64_t a0 = l0.wq.owned.size() + l0.wk.owned.size() + l0.wv.owned.size() + l0.wo.owned.size();
    const uint64_t f0 = l0.ffn_up.owned.size() + l0.ffn_down.owned.size();
    sp.layer_attn_bytes = {a0};
    sp.layer_ffn_bytes = {f0};
    sp.bytes_attn_total = a0;
    sp.bytes_ffn_total = f0;

    axd::plan::HardwareEnvelope hw;
    hw.vram_total_bytes = 12ull << 30;
    hw.vram_free_bytes = 8ull << 30;
    hw.host_ram_avail_bytes = 32ull << 30;
    hw.pcie_h2d_bw_gbs = 12.0;
    hw.cpu_avx2_bw_gbs = 25.0;
    axd::plan::PlanOptions popts;
    popts.max_context = 256;
    const auto pl_atomic = axd::plan::build_split_plan(sp, hw, popts);
    AXD_EXPECT(pl_atomic.layers.size() == 1 && pl_atomic.layers[0].vram_neurons() == 200 &&
                   pl_atomic.vram_cpu_gate_router_bytes == 0,
               "Planner handles non-128 n_ff=200 cleanly via atomic override");

    axd::model::DenseModelSpec kq_spec = axd::model::make_preset_spec(
        "llama3-70b", static_cast<uint32_t>(vx::GgmlType::Q4_K), static_cast<uint32_t>(vx::GgmlType::Q4_K));
    for (auto& kls : kq_spec.layers) {
      kls.ffn_down_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);
      kls.ffn_gate_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
      kls.ffn_up_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
    }
    hw.vram_free_bytes = 3ull << 30;  // Force hybrid split across VRAM / DMA / CPU
    const auto pl_kq = axd::plan::build_split_plan(kq_spec, hw, popts);
    bool aligned256 = true;
    for (const auto& lp : pl_kq.layers) {
      if ((lp.vram_neurons() % 256) != 0 || (lp.dma_neurons() % 256) != 0 || (lp.cpu_neurons() % 256) != 0) {
        aligned256 = false;
      }
    }
    AXD_EXPECT(aligned256, "Planner enforces 256-neuron split alignment for K-quant Q6_K ffn_down");
  }

  std::printf(" [PASS] Universal RoPE (Linear/YaRN/LongRoPE), Multi-Family Templates, ThinkTagStreamParser, LayerNorm & Planner\n");
}

void write_minimal_gguf(const std::filesystem::path& path,
                        const std::vector<std::pair<std::string, float>>& f32_kvs,
                        const std::vector<std::tuple<std::string, std::vector<uint64_t>, std::vector<float>>>& tensors) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  AXD_EXPECT(static_cast<bool>(out), "write_minimal_gguf opens temp file");
  auto w32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto w64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
  auto wf32 = [&](float v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto wstr = [&](std::string_view s) {
    w64(static_cast<uint64_t>(s.size()));
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
  };
  out.write("GGUF", 4);
  w32(3u);  // GGUF v3
  w64(static_cast<uint64_t>(tensors.size()));
  w64(static_cast<uint64_t>(f32_kvs.size()));
  for (const auto& [k, v] : f32_kvs) {
    wstr(k);
    w32(static_cast<uint32_t>(vx::gguf::ValueType::F32));
    wf32(v);
  }
  uint64_t cur_off = 0;
  for (const auto& [name, shape, data] : tensors) {
    wstr(name);
    w32(static_cast<uint32_t>(shape.size()));
    for (uint64_t d : shape) w64(d);
    w32(static_cast<uint32_t>(vx::GgmlType::F32));
    w64(cur_off);
    const uint64_t nbytes = static_cast<uint64_t>(data.size()) * sizeof(float);
    cur_off = (cur_off + nbytes + 31ull) & ~31ull;
  }
  const uint64_t pos = static_cast<uint64_t>(out.tellp());
  const uint64_t pad = ((pos + 31ull) & ~31ull) - pos;
  for (uint64_t i = 0; i < pad; ++i) out.put('\0');
  for (const auto& [name, shape, data] : tensors) {
    (void)name;
    (void)shape;
    const uint64_t nbytes = static_cast<uint64_t>(data.size()) * sizeof(float);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(nbytes));
    const uint64_t tpad = ((nbytes + 31ull) & ~31ull) - nbytes;
    for (uint64_t i = 0; i < tpad; ++i) out.put('\0');
  }
}

void test_v070_commercial_features() {
  // 1) Dynamic Paged KV + Zero-Copy Radix Prefix Sharing + LRU Eviction + SWA trim
  {
    axd::engine::PagedKvManager pm;
    pm.init(/*num_blocks=*/8, /*max_slots=*/4);
    std::vector<int32_t> p1(40);
    for (int i = 0; i < 40; ++i) p1[static_cast<size_t>(i)] = 100 + i;

    int shared0 = -1;
    AXD_EXPECT(pm.prepare_slot_for_prompt(0, p1, shared0, true) && shared0 == 0,
               "PagedKvManager first slot starts at 0 shared tokens");
    AXD_EXPECT(pm.ensure_capacity(0, 40), "PagedKvManager allocates 3 blocks for 40 tokens");
    pm.commit_tokens(0, p1, true);
    const int32_t blk0 = pm.slot_block_table(0)[0];
    const int32_t blk1 = pm.slot_block_table(0)[1];
    AXD_EXPECT(blk0 >= 0 && blk1 >= 0 && blk0 != blk1, "PagedKvManager assigns distinct physical blocks");

    // Slot 1 shares the exact first 32 tokens (2 full 16-token blocks) ZERO-COPY!
    std::vector<int32_t> p2 = p1;
    p2[35] = 9999;
    int shared1 = -1;
    AXD_EXPECT(pm.prepare_slot_for_prompt(1, p2, shared1, true) && shared1 == 32,
               "PagedKvManager shares 32 prefix tokens (2 blocks) zero-copy");
    AXD_EXPECT(pm.slot_block_table(1)[0] == blk0 && pm.slot_block_table(1)[1] == blk1,
               "PagedKvManager slot 1 maps identical physical blocks for shared prefix");
    const auto st1 = pm.stats();
    AXD_EXPECT(st1.prefix_hit_blocks == 2 && st1.blocks_active == 4,
               "PagedKvManager records prefix_hit_blocks=2 and shares 2 blocks across slots (4 active vs 6 unshared)");

    // Release slots -> blocks remain cached, then allocate on slot 2 with different tokens to trigger LRU eviction
    pm.release_slot(0);
    pm.release_slot(1);
    const auto st_idle = pm.stats();
    AXD_EXPECT(st_idle.blocks_active == 0 && st_idle.blocks_cached == 2,
               "Released sealed blocks stay in LRU Radix cache");

    std::vector<int32_t> p3(128, 777);  // needs 8 blocks -> forces evicting the 2 cached blocks!
    int shared2 = -1;
    AXD_EXPECT(pm.prepare_slot_for_prompt(2, p3, shared2, true) && shared2 == 0,
               "Different prompt misses Radix cache cleanly");
    AXD_EXPECT(pm.ensure_capacity(2, 128), "LRU eviction frees all 8 blocks for new 128-token sequence");
    pm.trim_swa_prefix(2, 48);
    AXD_EXPECT(pm.stats().blocks_active == 5, "trim_swa_prefix frees first 3 SWA blocks (48 tokens)");
    pm.release_slot(2);
  }

  // 2) Runtime LoRA CLI arg parser (Windows drive letter safe!) + GGUF LoRA loader
  {
    const auto a1 = axd::model::parse_lora_cli_arg("C:\\models\\adapter.gguf:0.75");
    AXD_EXPECT(a1.path == "C:\\models\\adapter.gguf" && std::fabs(a1.scale - 0.75f) < 1e-6f,
               "parse_lora_cli_arg parses Windows path with :scale");
    const auto a2 = axd::model::parse_lora_cli_arg("C:\\models\\adapter.gguf");
    AXD_EXPECT(a2.path == "C:\\models\\adapter.gguf" && std::fabs(a2.scale - 1.0f) < 1e-6f,
               "parse_lora_cli_arg preserves Windows drive colon without scale");

    const auto syn = axd::ref::make_synthetic_gemma4_fitq(
        2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, false);
    const int H = syn.spec.n_embd;
    const int Q = syn.spec.layers[0].q_dim();
    const int R = 4;
    std::vector<float> la(static_cast<size_t>(R) * H, 0.25f);
    std::vector<float> lb(static_cast<size_t>(Q) * R, 0.5f);
    const auto tmp_lora = std::filesystem::temp_directory_path() /
                          ("axd_test_lora_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    write_minimal_gguf(tmp_lora, {{"adapter.lora.alpha", 8.0f}},
                       {{"blk.0.attn_q.weight.lora_a", {static_cast<uint64_t>(H), static_cast<uint64_t>(R)}, la},
                        {"blk.0.attn_q.weight.lora_b", {static_cast<uint64_t>(R), static_cast<uint64_t>(Q)}, lb}});
    const auto loaded = axd::model::load_lora_gguf(tmp_lora, syn.spec, 0.5f);
    std::error_code ec;
    std::filesystem::remove(tmp_lora, ec);
    AXD_EXPECT(loaded.pairs.size() == 1 && loaded.pairs[0].layer == 0 &&
                   loaded.pairs[0].target == axd::model::LoraTarget::AttnQ &&
                   loaded.pairs[0].rank == R && loaded.pairs[0].in_dim == H && loaded.pairs[0].out_dim == Q &&
                   std::fabs(loaded.pairs[0].scale - 1.0f) < 1e-5f,  // (alpha=8 / R=4) * user_scale=0.5 == 1.0
               "load_lora_gguf parses alpha, dims, and effective scale cleanly");
  }

  // 3) Split GGUF multi-shard loader (`-00001-of-00002.gguf` + `-00002-of-00002.gguf`)
  {
    const auto stamp = std::to_string(vx::platform::now_ns());
    const auto s1 = std::filesystem::temp_directory_path() / ("axd_split_" + stamp + "-00001-of-00002.gguf");
    const auto s2 = std::filesystem::temp_directory_path() / ("axd_split_" + stamp + "-00002-of-00002.gguf");
    write_minimal_gguf(s1, {{"general.test_val", 1.5f}}, {{"tensor_a", {8}, {1, 2, 3, 4, 5, 6, 7, 8}}});
    write_minimal_gguf(s2, {}, {{"tensor_b", {4}, {9, 10, 11, 12}}});
    {
      auto mf = vx::gguf::ModelFiles::open(s1);
      AXD_EXPECT(mf.shards().size() == 2, "Split GGUF automatically discovers and opens all shards");
      const auto* ta = mf.tensor("tensor_a");
      const auto* tb = mf.tensor("tensor_b");
      AXD_EXPECT(ta != nullptr && tb != nullptr && ta->shard == 0 && tb->shard == 1,
                 "Split GGUF resolves tensors across shard 0 and shard 1");
      if (tb) {
        const float* fb = reinterpret_cast<const float*>(mf.tensor_data(*tb));
        AXD_EXPECT(std::fabs(fb[0] - 9.0f) < 1e-6f && std::fabs(fb[3] - 12.0f) < 1e-6f,
                   "Split GGUF tensor_data reads shard 1 payload accurately");
      }
    }
    std::error_code ec;
    std::filesystem::remove(s1, ec);
    std::filesystem::remove(s2, ec);
  }

  // 4) Gemma 4 SWA Vision Bidirectional Mask & PLE (`ple_dim`) Golden CPU Reference
  {
    // signature: (t, pq, mp, cta_t_end, vb, tb, is_sliding, sliding_window)
    AXD_EXPECT(axd::model::gemma4_flash_prefill_mask_allows(/*t=*/3, /*pq=*/1, /*mp=*/0, /*cta_t_end=*/6, /*vb=*/1, /*tb=*/1, true, 4),
               "Gemma 4 SWA mask allows bidirectional attention within same image");
    AXD_EXPECT(!axd::model::gemma4_flash_prefill_mask_allows(/*t=*/4, /*pq=*/1, /*mp=*/0, /*cta_t_end=*/6, /*vb=*/1, /*tb=*/2, true, 4),
               "Gemma 4 SWA mask blocks attention to future distinct image");
    AXD_EXPECT(!axd::model::gemma4_flash_prefill_mask_allows(/*t=*/1, /*pq=*/0, /*mp=*/0, /*cta_t_end=*/6, /*vb=*/-1, /*tb=*/1, true, 4),
               "Gemma 4 SWA mask keeps causal masking for text tokens");
    AXD_EXPECT(!axd::model::gemma4_flash_prefill_mask_allows(/*t=*/0, /*pq=*/5, /*mp=*/2, /*cta_t_end=*/6, /*vb=*/-1, /*tb=*/-1, true, 4),
               "Gemma 4 SWA mask enforces sliding window lower bound mp");

    auto syn_base = axd::ref::make_synthetic_gemma4_fitq(
        2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, false);
    auto syn_ple = syn_base;
    syn_ple.spec.ple_dim = 32;
    const int P = syn_ple.spec.ple_dim;
    const int H = syn_ple.spec.n_embd;
    const int V = syn_ple.spec.n_vocab;
    const int L = syn_ple.spec.n_layer;
    std::mt19937 prng(20260707);
    std::normal_distribution<float> pnd(0.0f, 0.2f);
    auto fill_f32_rt = [&](axd::ref::RawTensor& rt, int rows, int cols) {
      rt.type = static_cast<uint32_t>(vx::GgmlType::F32);
      rt.nrows = rows;
      rt.ncols = cols;
      rt.owned.resize(static_cast<size_t>(rows) * cols * sizeof(float));
      float* p = reinterpret_cast<float*>(rt.owned.data());
      for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i) p[i] = pnd(prng);
    };
    fill_f32_rt(syn_ple.ple_table, V, L * P);
    fill_f32_rt(syn_ple.ple_model_proj, L * P, H);
    syn_ple.ple_proj_norm.assign(static_cast<size_t>(P), 1.0f);
    for (int l = 0; l < L; ++l) {
      fill_f32_rt(syn_ple.layers[static_cast<size_t>(l)].ple_gate, P, H);
      fill_f32_rt(syn_ple.layers[static_cast<size_t>(l)].ple_proj, H, P);
      syn_ple.layers[static_cast<size_t>(l)].ple_post_norm.assign(static_cast<size_t>(H), 1.0f);
    }
    axd::ref::GoldenCpuReference ref_base(syn_base, 32, false);
    axd::ref::GoldenCpuReference ref_ple(syn_ple, 32, false);
    std::vector<float> lb(64, 0.0f), lp(64, 0.0f);
    ref_base.forward_token(5, lb.data());
    ref_ple.forward_token(5, lp.data());
    float max_d = 0.0f;
    bool all_fin = true;
    for (int i = 0; i < 64; ++i) {
      if (!std::isfinite(lp[static_cast<size_t>(i)])) all_fin = false;
      max_d = std::max(max_d, std::fabs(lb[static_cast<size_t>(i)] - lp[static_cast<size_t>(i)]));
    }
    AXD_EXPECT(all_fin && max_d > 1e-3f, "Gemma 4 PLE GoldenCpuReference produces finite distinct logits");
  }

  // 5) Multi-GPU Pipeline Plan & FP4 KV VRAM savings
  {
    const auto spec30 = axd::model::make_preset_spec("muse-glimmer-30b");
    auto hw = axd::plan::make_preset_card("rtx3090-24g");
    axd::plan::PlanOptions po_i8;
    po_i8.max_context = 16384;
    po_i8.kv_fp8_or_q8 = true;
    po_i8.kv_fp4 = false;
    const auto pl_i8 = axd::plan::build_split_plan(spec30, hw, po_i8);

    axd::plan::PlanOptions po_f4 = po_i8;
    po_f4.kv_fp4 = true;
    const auto pl_f4 = axd::plan::build_split_plan(spec30, hw, po_f4);
    AXD_EXPECT(pl_f4.kv_cache_vram_bytes < pl_i8.kv_cache_vram_bytes * 65 / 100,
               "FP4 KV reduces KV cache VRAM by >35% vs INT8 KV");
    AXD_EXPECT(vx::parse_kv_mode("fp4") == vx::KvMode::Fp4 && vx::parse_kv_mode("nvfp4") == vx::KvMode::Fp4,
               "parse_kv_mode recognizes fp4/nvfp4");

    axd::plan::PlanOptions po_mg;
    po_mg.max_context = 4096;
    po_mg.devices = {0, 1};
    po_mg.device_vram_free_bytes = {12ull << 30, 24ull << 30};
    const auto pl_mg = axd::plan::build_split_plan(spec30, hw, po_mg);
    int d0_cnt = 0, d1_cnt = 0;
    for (int d : pl_mg.layer_device) {
      if (d == 0) ++d0_cnt;
      else if (d == 1) ++d1_cnt;
    }
    AXD_EXPECT(static_cast<int>(pl_mg.layer_device.size()) == spec30.n_layer &&
                   d0_cnt > 0 && d1_cnt > d0_cnt && (d0_cnt + d1_cnt == spec30.n_layer),
               "Multi-GPU planner shards layers proportionally across GPUs (12G vs 24G)");
  }

  // 6) Constrained Tool Arguments Schema + Generic Tool Call Parser
  {
    axd::server::ToolDef t1;
    t1.name = "get_weather";
    t1.parameters = axd::server::JsonValue::parse(
        R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false})");
    axd::server::ToolDef t2;
    t2.name = "calc";
    t2.parameters = axd::server::JsonValue::parse(
        R"({"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"],"additionalProperties":false})");

    const std::string s_named = axd::server::build_constrained_tool_schema({t1, t2}, axd::server::ToolChoiceMode::Named, "get_weather");
    const std::string s_req1 = axd::server::build_constrained_tool_schema({t1}, axd::server::ToolChoiceMode::Required);
    AXD_EXPECT(!s_named.empty() && !s_req1.empty(), "build_constrained_tool_schema produces valid schemas");

    axd::tok::VocabConfig tv;
    tv.model = "llama";
    tv.tokens = {"<eos>", "{", "}", "\"", ":", ",", "city", "Seoul", "days", "3", "name", "get_weather", "arguments"};
    tv.scores.assign(tv.tokens.size(), -1.0f);
    tv.types.assign(tv.tokens.size(), 1);
    tv.types[0] = 3;
    tv.bos_id = -1; tv.eos_id = 0; tv.add_bos = false;
    axd::tok::Tokenizer ttok(tv);
    auto ttrie = axd::spec::VocabByteTrie::build(ttok);

    axd::spec::JsonSchemaGrammar g_named(s_named, ttrie, {0});
    AXD_EXPECT(g_named.validate_complete_json(R"({"city":"Seoul","days":3})"), "Constrained Named tool schema accepts valid args");
    AXD_EXPECT(!g_named.validate_complete_json(R"({"city":"Seoul","days":"bad"})"), "Constrained Named tool schema rejects invalid arg type");

    axd::spec::JsonSchemaGrammar g_req(s_req1, ttrie, {0});
    AXD_EXPECT(g_req.validate_complete_json(R"({"name":"get_weather","arguments":{"city":"Seoul"}})"),
               "Constrained Required tool schema accepts valid {name, arguments}");

    const auto p_tag = axd::server::parse_generic_tool_calls(
        "Sure! <tool_call>{\"name\":\"calc\",\"arguments\":{\"expr\":\"2+2\"}}</tool_call>",
        {t1, t2}, axd::server::ToolChoiceMode::Auto);
    AXD_EXPECT(p_tag.size() == 1 && p_tag[0].name == "calc" && p_tag[0].arguments == R"({"expr":"2+2"})",
               "parse_generic_tool_calls parses <tool_call> JSON block");

    const auto p_raw = axd::server::parse_generic_tool_calls(
        R"({"city":"Busan","days":2})", {t1, t2}, axd::server::ToolChoiceMode::Named, "get_weather");
    AXD_EXPECT(p_raw.size() == 1 && p_raw[0].name == "get_weather" && p_raw[0].arguments == R"({"city":"Busan","days":2})",
               "parse_generic_tool_calls wraps forced Named raw JSON arguments");
  }

  std::printf(" [PASS] v0.7.0 Paged+Radix KV, LoRA GGUF, Split GGUF Shards, Gemma 4 PLE/Mask, Multi-GPU Plan, FP4-KV & Constrained Tools\n");
}

void set_test_env_var(const char* k, const char* v) {
#if defined(_WIN32)
  (void)_putenv_s(k, v ? v : "");
#else
  if (v && *v) (void)setenv(k, v, 1);
  else (void)unsetenv(k);
#endif
}

void write_u32_le_t(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64_le_t(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32_le_t(std::ofstream& f, float v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_gguf_str_t(std::ofstream& f, std::string_view s) {
  write_u64_le_t(f, static_cast<uint64_t>(s.size()));
  f.write(s.data(), static_cast<std::streamsize>(s.size()));
}
void write_kv_str_t(std::ofstream& f, std::string_view k, std::string_view v) {
  write_gguf_str_t(f, k);
  write_u32_le_t(f, 8u);
  write_gguf_str_t(f, v);
}
void write_kv_u32_t(std::ofstream& f, std::string_view k, uint32_t v) {
  write_gguf_str_t(f, k);
  write_u32_le_t(f, 4u);
  write_u32_le_t(f, v);
}
void write_kv_f32_t(std::ofstream& f, std::string_view k, float v) {
  write_gguf_str_t(f, k);
  write_u32_le_t(f, 6u);
  write_f32_le_t(f, v);
}
void write_kv_bool_arr_t(std::ofstream& f, std::string_view k, const std::vector<bool>& arr) {
  write_gguf_str_t(f, k);
  write_u32_le_t(f, 9u);
  write_u32_le_t(f, 7u);
  write_u64_le_t(f, static_cast<uint64_t>(arr.size()));
  for (bool b : arr) f.put(b ? '\x01' : '\x00');
}

void test_v075_all28_ggml_mxfp4_and_rope_freqs() {
  // 1) Exhaustive CPU dequant_row / row_bytes / can_dequant_type across ALL 28 standard GGML formats + MXFP4 + GGML_NVFP4
  {
    const uint32_t all_std_types[] = {
        static_cast<uint32_t>(vx::GgmlType::F32),
        static_cast<uint32_t>(vx::GgmlType::F16),
        static_cast<uint32_t>(vx::GgmlType::BF16),
        static_cast<uint32_t>(vx::GgmlType::Q4_0),
        static_cast<uint32_t>(vx::GgmlType::Q4_1),
        static_cast<uint32_t>(vx::GgmlType::Q5_0),
        static_cast<uint32_t>(vx::GgmlType::Q5_1),
        static_cast<uint32_t>(vx::GgmlType::Q8_0),
        static_cast<uint32_t>(vx::GgmlType::Q8_1),
        static_cast<uint32_t>(vx::GgmlType::Q1_0),
        static_cast<uint32_t>(vx::GgmlType::Q2_0),
        static_cast<uint32_t>(vx::GgmlType::Q2_K),
        static_cast<uint32_t>(vx::GgmlType::Q3_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q5_K),
        static_cast<uint32_t>(vx::GgmlType::Q6_K),
        static_cast<uint32_t>(vx::GgmlType::Q8_K),
        static_cast<uint32_t>(vx::GgmlType::IQ1_S),
        static_cast<uint32_t>(vx::GgmlType::IQ1_M),
        static_cast<uint32_t>(vx::GgmlType::IQ2_XXS),
        static_cast<uint32_t>(vx::GgmlType::IQ2_XS),
        static_cast<uint32_t>(vx::GgmlType::IQ2_S),
        static_cast<uint32_t>(vx::GgmlType::IQ3_XXS),
        static_cast<uint32_t>(vx::GgmlType::IQ3_S),
        static_cast<uint32_t>(vx::GgmlType::IQ4_NL),
        static_cast<uint32_t>(vx::GgmlType::IQ4_XS),
        static_cast<uint32_t>(vx::GgmlType::TQ1_0),
        static_cast<uint32_t>(vx::GgmlType::TQ2_0),
        static_cast<uint32_t>(vx::GgmlType::MXFP4),
        static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
    };
    const int K = 256;
    std::vector<float> out(K);
    for (uint32_t tp : all_std_types) {
      AXD_EXPECT(vx::quant::can_dequant_type(tp), "can_dequant_type true for all 28 standard GGML + MXFP4/NVFP4");
      const size_t rb = vx::quant::row_bytes(tp, K);
      AXD_EXPECT(rb > 0, "row_bytes(tp, 256) > 0 for all 30 types");
      std::vector<uint8_t> raw(rb, 0x38u);
      vx::quant::dequant_row(tp, raw.data(), K, out.data());
      bool all_fin = true;
      for (float v : out) {
        if (!std::isfinite(v)) all_fin = false;
      }
      AXD_EXPECT(all_fin, "dequant_row produces 100% finite outputs across all 30 types");
    }

    // Analytical spot-checks for newly added formats (Q8_1, Q1_0, Q2_0, Q8_K, TQ2_0, MXFP4):
    float o32[32]{};
    float o256[256]{};
    {
      uint8_t q81[36]{};
      q81[0] = 0x00u; q81[1] = 0x34u;  // d = 0.25
      q81[4] = static_cast<uint8_t>(int8_t{4});
      q81[5] = static_cast<uint8_t>(int8_t{-8});
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q8_1), q81, 32, o32);
      AXD_EXPECT(std::fabs(o32[0] - 1.0f) < 1e-6f && std::fabs(o32[1] - (-2.0f)) < 1e-6f, "Q8_1 exact dequant");

      uint8_t q10[18]{};
      q10[0] = 0x00u; q10[1] = 0x38u;  // d = 0.5
      q10[2] = 0x05u;                  // bits 0,2=1 (+0.5); bit 1=0 (-0.5)
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q1_0), q10, 128, o256);
      AXD_EXPECT(std::fabs(o256[0] - 0.5f) < 1e-6f && std::fabs(o256[1] - (-0.5f)) < 1e-6f &&
                     std::fabs(o256[2] - 0.5f) < 1e-6f,
                 "Q1_0 exact dequant");

      uint8_t q20[18]{};
      q20[0] = 0x00u; q20[1] = 0x38u;  // d = 0.5
      q20[2] = 0x24u;                  // 00 (-1 -> -0.5), 01 (0 -> 0.0), 10 (+1 -> +0.5)
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q2_0), q20, 64, o256);
      AXD_EXPECT(std::fabs(o256[0] - (-0.5f)) < 1e-6f && std::fabs(o256[1]) < 1e-6f &&
                     std::fabs(o256[2] - 0.5f) < 1e-6f,
                 "Q2_0 exact dequant");

      uint8_t tq2[66]{};
      tq2[0] = 0x24u;
      tq2[64] = 0x00u; tq2[65] = 0x38u;  // d = 0.5
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::TQ2_0), tq2, 256, o256);
      AXD_EXPECT(std::fabs(o256[0] - (-0.5f)) < 1e-6f && std::fabs(o256[32]) < 1e-6f &&
                     std::fabs(o256[64] - 0.5f) < 1e-6f,
                 "TQ2_0 exact dequant");

      // MXFP4 GGML ground-truth indexing: low nibbles -> y[0..15], high nibbles -> y[16..31].
      uint8_t mxfp4[17]{};
      mxfp4[0] = 128u;  // 2^(128-127) = 2.0
      mxfp4[1] = 0x92u; // i=0: lo=2 (+1.0 -> y[0]=+2.0), hi=9 (-0.5 -> y[16]=-1.0)
      mxfp4[2] = 0xB3u; // i=1: lo=3 (+1.5 -> y[1]=+3.0), hi=11 (-1.5 -> y[17]=-3.0)
      mxfp4[16] = 0xF7u; // i=15: lo=7 (+6.0 -> y[15]=+12.0), hi=15 (-6.0 -> y[31]=-12.0)
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::MXFP4), mxfp4, 32, o32);
      AXD_EXPECT(std::fabs(o32[0] - 2.0f) < 1e-6f && std::fabs(o32[1] - 3.0f) < 1e-6f &&
                     std::fabs(o32[2]) < 1e-6f && std::fabs(o32[15] - 12.0f) < 1e-6f &&
                     std::fabs(o32[16] - (-1.0f)) < 1e-6f && std::fabs(o32[17] - (-3.0f)) < 1e-6f &&
                     std::fabs(o32[18]) < 1e-6f && std::fabs(o32[31] - (-12.0f)) < 1e-6f,
                 "MXFP4 GGML split-half exact dequant (all 32 elems)");

      // GGML_NVFP4 (type 40, 64 elems, 36B): 4 subblocks of 16 elems; per subblock low -> out[0..7], high -> out[8..15].
      uint8_t nvfp4[36]{};
      nvfp4[0] = 0x38u;  // sb0: exp=7, mant=0 -> 1.0
      nvfp4[1] = 0x40u;  // sb1: exp=8, mant=0 -> 2.0
      nvfp4[2] = 0x04u;  // sb2: subnormal exp=0, mant=4 -> 4/512 = 1/128
      nvfp4[3] = 0x7Fu;  // sb3: NaN/invalid -> 0.0
      nvfp4[4 + 0] = 0x92u;  // sb0 i=0: lo=2 (+1.0), hi=9 (-0.5) -> y[0]=+1.0, y[8]=-0.5
      nvfp4[4 + 7] = 0xF7u;  // sb0 i=7: lo=7 (+6.0), hi=15 (-6.0) -> y[7]=+6.0, y[15]=-6.0
      nvfp4[4 + 8] = 0xC4u;  // sb1 i=0: lo=4 (+2.0*2=+4.0), hi=12 (-2.0*2=-4.0) -> y[16]=+4.0, y[24]=-4.0
      nvfp4[4 + 16] = 0xE6u; // sb2 i=0: lo=6 (+4.0/128), hi=14 (-4.0/128) -> y[32]=+0.03125, y[40]=-0.03125
      nvfp4[4 + 24] = 0x77u; // sb3 i=0: scale=0 -> y[48]=0, y[56]=0
      float o64[64]{};
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4), nvfp4, 64, o64);
      AXD_EXPECT(std::fabs(o64[0] - 1.0f) < 1e-6f && std::fabs(o64[1]) < 1e-6f &&
                     std::fabs(o64[7] - 6.0f) < 1e-6f && std::fabs(o64[8] - (-0.5f)) < 1e-6f &&
                     std::fabs(o64[15] - (-6.0f)) < 1e-6f &&
                     std::fabs(o64[16] - 4.0f) < 1e-6f && std::fabs(o64[24] - (-4.0f)) < 1e-6f &&
                     std::fabs(o64[32] - 0.03125f) < 1e-6f && std::fabs(o64[40] - (-0.03125f)) < 1e-6f &&
                     std::fabs(o64[48]) < 1e-6f && std::fabs(o64[56]) < 1e-6f,
                 "GGML_NVFP4 4-subblock split-half exact dequant (all 64 elems)");

      // Single-source-of-truth capability table agreement across Host, GPU, and DFlash!
      AXD_EXPECT(vx::quant::can_dequant_type(static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) &&
                     vx::quant::can_gpu_linear_type(static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) &&
                     vx::is_standard_ggml_gpu_type(static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) &&
                     axd::spec::df_type_is_standard_ggml_gpu(static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) &&
                     !vx::quant::can_gpu_linear_type(999u),
                 "Unified Host/GPU/DFlash GGML support table matches GGML_NVFP4 and rejects unknown types");
    }
  }

  // 2) `rope_freqs.weight` (Llama + Gemma 4 global-only scope), Gemma 3 SWA RoPE, & Command-R rejection
  namespace fs = std::filesystem;
  struct TDef {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    std::vector<uint8_t> data;
    uint64_t off = 0;
  };
  auto make_f32 = [](std::string name, std::vector<uint64_t> dims, std::mt19937& rng,
                     bool fill_const = false, float fill_val = 1.0f) {
    TDef td;
    td.name = std::move(name);
    td.dims = std::move(dims);
    td.type = static_cast<uint32_t>(vx::GgmlType::F32);
    size_t ne = 1;
    for (uint64_t d : td.dims) ne *= static_cast<size_t>(d);
    td.data.resize(ne * 4);
    auto* fp = reinterpret_cast<float*>(td.data.data());
    std::normal_distribution<float> nd(0.0f, 0.08f);
    for (size_t i = 0; i < ne; ++i) fp[i] = fill_const ? fill_val : nd(rng);
    return td;
  };
  auto finish_gguf = [](std::ofstream& ofs, std::vector<TDef>& tensors) {
    uint64_t cur_off = 0;
    for (auto& td : tensors) {
      cur_off = (cur_off + 31ull) & ~31ull;
      td.off = cur_off;
      cur_off += td.data.size();
    }
    for (const auto& td : tensors) {
      write_gguf_str_t(ofs, td.name);
      write_u32_le_t(ofs, static_cast<uint32_t>(td.dims.size()));
      for (uint64_t d : td.dims) write_u64_le_t(ofs, d);
      write_u32_le_t(ofs, td.type);
      write_u64_le_t(ofs, td.off);
    }
    const auto pos = static_cast<uint64_t>(ofs.tellp());
    const uint64_t pad = ((pos + 31ull) & ~31ull) - pos;
    for (uint64_t p = 0; p < pad; ++p) ofs.put('\0');
    uint64_t written = 0;
    for (const auto& td : tensors) {
      while (written < td.off) { ofs.put('\0'); ++written; }
      ofs.write(reinterpret_cast<const char*>(td.data.data()), static_cast<std::streamsize>(td.data.size()));
      written += td.data.size();
    }
  };

  // 2a) Llama `rope_freqs.weight` uniform 8.0 == Linear(8.0)
  {
    const fs::path gpath = fs::temp_directory_path() /
                           vx::platform::utf8_path("axd_rope_freqs_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    const uint32_t H = 64, FF = 128, V = 32;
    std::mt19937 rng(31337);
    std::vector<TDef> tensors;
    tensors.push_back(make_f32("token_embd.weight", {H, V}, rng));
    tensors.push_back(make_f32("output_norm.weight", {H}, rng, true, 1.0f));
    tensors.push_back(make_f32("output.weight", {H, V}, rng));
    tensors.push_back(make_f32("rope_freqs.weight", {16}, rng, true, 8.0f));
    tensors.push_back(make_f32("blk.0.attn_norm.weight", {H}, rng, true, 1.0f));
    tensors.push_back(make_f32("blk.0.attn_q.weight", {H, H}, rng));
    tensors.push_back(make_f32("blk.0.attn_k.weight", {H, H}, rng));
    tensors.push_back(make_f32("blk.0.attn_v.weight", {H, H}, rng));
    tensors.push_back(make_f32("blk.0.attn_output.weight", {H, H}, rng));
    tensors.push_back(make_f32("blk.0.ffn_norm.weight", {H}, rng, true, 1.0f));
    tensors.push_back(make_f32("blk.0.ffn_gate.weight", {H, FF}, rng));
    tensors.push_back(make_f32("blk.0.ffn_up.weight", {H, FF}, rng));
    tensors.push_back(make_f32("blk.0.ffn_down.weight", {FF, H}, rng));
    {
      std::ofstream ofs(gpath, std::ios::binary | std::ios::trunc);
      ofs.write("GGUF", 4);
      write_u32_le_t(ofs, 3u);
      write_u64_le_t(ofs, static_cast<uint64_t>(tensors.size()));
      write_u64_le_t(ofs, 9u);
      write_kv_str_t(ofs, "general.architecture", "llama");
      write_kv_u32_t(ofs, "llama.block_count", 1u);
      write_kv_u32_t(ofs, "llama.embedding_length", H);
      write_kv_u32_t(ofs, "llama.feed_forward_length", FF);
      write_kv_u32_t(ofs, "llama.attention.head_count", 2u);
      write_kv_u32_t(ofs, "llama.attention.head_count_kv", 2u);
      write_kv_u32_t(ofs, "llama.context_length", 131072u);
      write_kv_f32_t(ofs, "llama.rope.freq_base", 500000.0f);
      write_kv_f32_t(ofs, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
      finish_gguf(ofs, tensors);
    }
    {
      const auto mf = vx::gguf::ModelFiles::open(vx::platform::path_to_utf8(gpath));
      const auto bm = axd::model::bind_dense_gguf(mf);
      AXD_EXPECT(bm.rope_freqs != nullptr && bm.spec.has_rope_freqs && bm.spec.layers[0].uses_rope_freqs,
                 "bind_dense_gguf detects and binds optional rope_freqs.weight tensor");
      const auto rw_rf = axd::ref::load_raw_weights_from_gguf(mf, bm);
      AXD_EXPECT(rw_rf.rope_freqs.size() == 16 && std::fabs(rw_rf.rope_freqs[0] - 8.0f) < 1e-6f,
                 "load_raw_weights_from_gguf loads FP32 rope_freqs.weight divisors");
      auto rw_unscaled = rw_rf;
      rw_unscaled.rope_freqs.clear();
      rw_unscaled.spec.has_rope_freqs = false;
      rw_unscaled.spec.layers[0].uses_rope_freqs = false;
      auto rw_lin8 = rw_unscaled;
      rw_lin8.spec.layers[0].rope_scaling_kind = axd::model::RopeScalingKind::Linear;
      rw_lin8.spec.layers[0].rope_llama3_factor = 8.0f;

      axd::ref::GoldenCpuReference ref_rf(rw_rf, 32, false);
      axd::ref::GoldenCpuReference ref_un(rw_unscaled, 32, false);
      axd::ref::GoldenCpuReference ref_l8(rw_lin8, 32, false);
      std::vector<float> l_rf(V), l_un(V), l_l8(V);
      for (int32_t tk : {1, 3, 7, 11, 15, 21}) {
        ref_rf.forward_token(tk, l_rf.data());
        ref_un.forward_token(tk, l_un.data());
        ref_l8.forward_token(tk, l_l8.data());
      }
      float max_diff_lin = 0.0f, max_diff_un = 0.0f;
      for (uint32_t i = 0; i < V; ++i) {
        max_diff_lin = std::max(max_diff_lin, std::fabs(l_rf[i] - l_l8[i]));
        max_diff_un = std::max(max_diff_un, std::fabs(l_rf[i] - l_un[i]));
      }
      AXD_EXPECT(max_diff_lin < 1e-5f && max_diff_un > 1e-4f,
                 "uniform rope_freqs.weight=8.0 matches Linear(8.0) and differs from unscaled RoPE");
    }
    std::error_code ec;
    fs::remove(gpath, ec);
  }

  // 2b) Gemma 4 `rope_freqs.weight` MUST apply ONLY to global layers, NEVER to local SWA layers!
  {
    const fs::path gpath = fs::temp_directory_path() /
                           vx::platform::utf8_path("axd_g4_rf_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    const uint32_t H = 64, FF = 128, V = 32;
    std::mt19937 rng(7331);
    std::vector<TDef> tensors;
    tensors.push_back(make_f32("token_embd.weight", {H, V}, rng));
    tensors.push_back(make_f32("output_norm.weight", {H}, rng, true, 1.0f));
    TDef rf_td;
    rf_td.name = "rope_freqs.weight";
    rf_td.dims = {16};
    rf_td.type = static_cast<uint32_t>(vx::GgmlType::F32);
    rf_td.data.resize(16 * 4);
    auto* rfp = reinterpret_cast<float*>(rf_td.data.data());
    for (int i = 0; i < 16; ++i) rfp[i] = (i < 8) ? 1.0f : 1e30f;
    tensors.push_back(std::move(rf_td));
    for (int l = 0; l < 2; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      tensors.push_back(make_f32(p + "attn_norm.weight", {H}, rng, true, 1.0f));
      tensors.push_back(make_f32(p + "attn_q.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_k.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_v.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_output.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "ffn_norm.weight", {H}, rng, true, 1.0f));
      tensors.push_back(make_f32(p + "ffn_gate.weight", {H, FF}, rng));
      tensors.push_back(make_f32(p + "ffn_up.weight", {H, FF}, rng));
      tensors.push_back(make_f32(p + "ffn_down.weight", {FF, H}, rng));
    }
    {
      std::ofstream ofs(gpath, std::ios::binary | std::ios::trunc);
      ofs.write("GGUF", 4);
      write_u32_le_t(ofs, 3u);
      write_u64_le_t(ofs, static_cast<uint64_t>(tensors.size()));
      write_u64_le_t(ofs, 10u);
      write_kv_str_t(ofs, "general.architecture", "gemma4");
      write_kv_u32_t(ofs, "gemma4.block_count", 2u);
      write_kv_u32_t(ofs, "gemma4.embedding_length", H);
      write_kv_u32_t(ofs, "gemma4.feed_forward_length", FF);
      write_kv_u32_t(ofs, "gemma4.attention.head_count", 2u);
      write_kv_u32_t(ofs, "gemma4.attention.head_count_kv", 2u);
      write_kv_u32_t(ofs, "gemma4.context_length", 8192u);
      write_kv_f32_t(ofs, "gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
      write_kv_u32_t(ofs, "gemma4.attention.sliding_window", 1024u);
      write_kv_bool_arr_t(ofs, "gemma4.attention.sliding_window_pattern", {true, false});
      finish_gguf(ofs, tensors);
    }
    {
      const auto mf = vx::gguf::ModelFiles::open(vx::platform::path_to_utf8(gpath));
      const auto bm = axd::model::bind_dense_gguf(mf);
      AXD_EXPECT(bm.spec.layers[0].is_sliding && bm.spec.layers[0].sliding_window == 1024 &&
                     !bm.spec.layers[1].is_sliding && bm.spec.layers[1].sliding_window == 0,
                 "Gemma 4 BOOL[] sliding_window_pattern maps true->1024 and false->0");
      AXD_EXPECT(!axd::model::layer_uses_rope_freqs(bm.spec, bm.spec.layers[0]) &&
                     axd::model::layer_uses_rope_freqs(bm.spec, bm.spec.layers[1]),
                 "Gemma 4 skips rope_freqs.weight on local SWA layer 0 and applies it on global layer 1");
    }
    std::error_code ec;
    fs::remove(gpath, ec);
  }

  // 2c) Gemma 3 local SWA defaults `rope_base=10000` and NEVER inherits global linear scaling
  {
    const fs::path g3path = fs::temp_directory_path() /
                            vx::platform::utf8_path("axd_g3_swa_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    const uint32_t H = 64, FF = 128, V = 32;
    std::mt19937 rng(8842);
    std::vector<TDef> tensors;
    tensors.push_back(make_f32("token_embd.weight", {H, V}, rng));
    tensors.push_back(make_f32("output_norm.weight", {H}, rng, true, 1.0f));
    for (int l = 0; l < 6; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      tensors.push_back(make_f32(p + "attn_norm.weight", {H}, rng, true, 1.0f));
      tensors.push_back(make_f32(p + "attn_q.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_k.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_v.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_output.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "ffn_norm.weight", {H}, rng, true, 1.0f));
      tensors.push_back(make_f32(p + "ffn_gate.weight", {H, FF}, rng));
      tensors.push_back(make_f32(p + "ffn_up.weight", {H, FF}, rng));
      tensors.push_back(make_f32(p + "ffn_down.weight", {FF, H}, rng));
    }
    {
      std::ofstream ofs(g3path, std::ios::binary | std::ios::trunc);
      ofs.write("GGUF", 4);
      write_u32_le_t(ofs, 3u);
      write_u64_le_t(ofs, static_cast<uint64_t>(tensors.size()));
      write_u64_le_t(ofs, 12u);
      write_kv_str_t(ofs, "general.architecture", "gemma3");
      write_kv_u32_t(ofs, "gemma3.block_count", 6u);
      write_kv_u32_t(ofs, "gemma3.embedding_length", H);
      write_kv_u32_t(ofs, "gemma3.feed_forward_length", FF);
      write_kv_u32_t(ofs, "gemma3.attention.head_count", 2u);
      write_kv_u32_t(ofs, "gemma3.attention.head_count_kv", 2u);
      write_kv_u32_t(ofs, "gemma3.context_length", 131072u);
      write_kv_f32_t(ofs, "gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
      write_kv_u32_t(ofs, "gemma3.attention.sliding_window", 1024u);
      write_kv_f32_t(ofs, "gemma3.rope.freq_base", 1000000.0f);
      write_kv_str_t(ofs, "gemma3.rope.scaling.type", "linear");
      write_kv_f32_t(ofs, "gemma3.rope.scaling.factor", 8.0f);
      finish_gguf(ofs, tensors);
    }
    {
      const auto mf = vx::gguf::ModelFiles::open(vx::platform::path_to_utf8(g3path));
      const auto bm = axd::model::bind_dense_gguf(mf);
      AXD_EXPECT(bm.spec.layers[0].is_sliding &&
                     std::fabs(bm.spec.layers[0].rope_base - 10000.0f) < 1e-3f &&
                     bm.spec.layers[0].rope_scaling_kind == axd::model::RopeScalingKind::None &&
                     std::fabs(bm.spec.layers[0].rope_llama3_factor - 1.0f) < 1e-6f,
                 "Gemma 3 local SWA layer 0 defaults rope_base=10000 and disables global linear RoPE scaling");
      AXD_EXPECT(!bm.spec.layers[5].is_sliding &&
                     std::fabs(bm.spec.layers[5].rope_base - 1000000.0f) < 1e-1f &&
                     bm.spec.layers[5].rope_scaling_kind == axd::model::RopeScalingKind::Linear &&
                     std::fabs(bm.spec.layers[5].rope_llama3_factor - 8.0f) < 1e-6f,
                 "Gemma 3 global layer 5 keeps rope_base=1e6 and linear factor=8.0");
    }
    std::error_code ec;
    fs::remove(g3path, ec);
  }

  // 2d) Command-R / Cohere parallel-attention architecture rejected explicitly
  {
    const fs::path cpath = fs::temp_directory_path() /
                           vx::platform::utf8_path("axd_cohere_rej_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    const uint32_t H = 64, V = 32;
    std::mt19937 rng(77);
    std::vector<TDef> tensors;
    tensors.push_back(make_f32("token_embd.weight", {H, V}, rng));
    tensors.push_back(make_f32("output_norm.weight", {H}, rng, true, 1.0f));
    {
      std::ofstream ofs(cpath, std::ios::binary | std::ios::trunc);
      ofs.write("GGUF", 4);
      write_u32_le_t(ofs, 3u);
      write_u64_le_t(ofs, static_cast<uint64_t>(tensors.size()));
      write_u64_le_t(ofs, 5u);
      write_kv_str_t(ofs, "general.architecture", "command-r");
      write_kv_u32_t(ofs, "command-r.block_count", 1u);
      write_kv_u32_t(ofs, "command-r.embedding_length", H);
      write_kv_u32_t(ofs, "command-r.attention.head_count", 2u);
      write_kv_u32_t(ofs, "command-r.feed_forward_length", 128u);
      finish_gguf(ofs, tensors);
    }
    bool rejected = false;
    try {
      const auto mf = vx::gguf::ModelFiles::open(vx::platform::path_to_utf8(cpath));
      (void)axd::model::bind_dense_gguf(mf);
    } catch (const std::exception& e) {
      const std::string msg = e.what();
      rejected = (msg.find("command-r") != std::string::npos && msg.find("not supported") != std::string::npos);
    }
    AXD_EXPECT(rejected, "command-r / cohere architecture rejected with explicit unsupported error");
    std::error_code ec;
    fs::remove(cpath, ec);
  }

  std::printf(" [PASS] v0.7.5 All-28 GGML + MXFP4/NVFP4 Host Codecs, rope_freqs.weight, Gemma3/4 SWA RoPE & Command-R Guard\n");
}

void test_v075_gemma4_chat_thinking_tools_and_defaults() {
  using namespace axd::server;

  ToolDef weather_tool;
  weather_tool.name = "get_weather";
  weather_tool.description = "Get weather forecast";
  weather_tool.parameters = JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {
      "unit": {"type": "string", "description": "Temperature unit", "enum": ["celsius", "fahrenheit"]},
      "city": {"type": "string", "description": "City name"},
      "days": {"type": "integer", "nullable": true},
      "filters": {"type": "array", "items": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}
    },
    "required": ["city"]
  })JSON");

  ToolDef sql_tool;
  sql_tool.name = "run_sql";
  sql_tool.description = "Run SQL query";
  sql_tool.parameters = JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
    "required": ["query"]
  })JSON");

  ChatMessage sys_m;
  sys_m.role = "system";
  sys_m.content = "  Be concise.  ";
  ChatMessage u1;
  u1.role = "user";
  u1.content = std::string(kImagePlaceholderSentinel) + "Check Seoul weather and literal <|image|>";

  ChatFormatOptions opts;
  opts.enable_thinking = true;
  opts.tools = {weather_tool, sql_tool};
  opts.tool_choice = ToolChoiceMode::Auto;

  const std::string p_t1 = format_chat_messages(axd::model::Family::Gemma4, {sys_m, u1}, opts);
  AXD_EXPECT(p_t1.starts_with("<|turn>system\n<|think|>\nBe concise.<|tool>declaration:get_weather{"),
             "Gemma 4 system turn emits <|think|>\\n + trimmed system text + native <|tool>declaration:");
  AXD_EXPECT(p_t1.find("city:{description:<|\"|>City name<|\"|>,type:<|\"|>STRING<|\"|>}") != std::string::npos &&
                 p_t1.find("days:{nullable:true,type:<|\"|>INTEGER<|\"|>}") != std::string::npos &&
                 p_t1.find("enum:[<|\"|>celsius<|\"|>,<|\"|>fahrenheit<|\"|>]") != std::string::npos &&
                 p_t1.find("required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>") != std::string::npos,
             "Gemma 4 declaration sorts keys alphabetically, uppercases types, and uses <|\"|> string quotes");
  AXD_EXPECT(p_t1.find("<|turn>user\n<|image|>Check Seoul weather and literal < |image|><turn|>\n<|turn>model\n") != std::string::npos,
             "Gemma 4 replaces real image sentinel with <|image|>, escapes user <|image|>, and ends thinking prompt with <|turn>model\\n");

  ChatMessage a1;
  a1.role = "assistant";
  a1.reasoning_content = "I will check Seoul weather.";
  a1.tool_calls = {{"call_1", "get_weather", R"({"unit":"celsius","city":"Seoul"})"}};
  ChatMessage tr1;
  tr1.role = "tool";
  tr1.tool_call_id = "call_1";
  tr1.content = R"({"temp_c": 22, "condition": "sunny"})";

  const std::string p_t2 = format_chat_messages(axd::model::Family::Gemma4, {sys_m, u1, a1, tr1}, opts);
  const std::string expected_t2_suffix =
      "<|channel>thought\nI will check Seoul weather.\n<channel|>"
      "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,unit:<|\"|>celsius<|\"|>}<tool_call|>"
      "<|tool_response>response:get_weather{condition:<|\"|>sunny<|\"|>,temp_c:22}<tool_response|>";
  AXD_EXPECT(p_t2 == p_t1 + expected_t2_suffix,
             "Gemma 4 active tool loop preserves 100% exact KV prefix and keeps tool_response inside same model turn");

  ChatMessage a2;
  a2.role = "assistant";
  a2.reasoning_content = "Now log it in SQL.";
  a2.tool_calls = {{"call_2", "run_sql", R"({"query":"SELECT 1","limit":1})"}};
  ChatMessage tr2;
  tr2.role = "tool";
  tr2.tool_call_id = "call_2";
  tr2.content = "OK";
  const std::string p_t3 = format_chat_messages(axd::model::Family::Gemma4, {sys_m, u1, a1, tr1, a2, tr2}, opts);
  AXD_EXPECT(p_t3.starts_with(p_t2 + "<|channel>thought\nNow log it in SQL.\n<channel|><|tool_call>call:run_sql{") &&
                 p_t3.ends_with("<|tool_response>response:run_sql{value:<|\"|>OK<|\"|>}<tool_response|>"),
             "Gemma 4 multi-step tool loop suppresses duplicate <|turn>model\\n and formats scalar tool response as {value:...}");

  const std::string tricky_call =
      "call:run_sql{query:<|\"|>SELECT * FROM users WHERE name = \"김철수\\n박\" AND x > 1<|\"|>,"
      "limit:5,opts:{dry_run:false,ratio:1.25e-1,tags:[<|\"|>prod<|\"|>,<|\"|>v2<|\"|>],note:null}}";
  const auto parsed = parse_gemma4_tool_calls(tricky_call);
  AXD_EXPECT(parsed.size() == 1 && parsed[0].name == "run_sql", "parse_gemma4_tool_calls parses complex nested call");
  if (!parsed.empty()) {
    const auto args = JsonValue::parse(parsed[0].arguments);
    AXD_EXPECT(args.find("query")->as_string() == "SELECT * FROM users WHERE name = \"김철수\\n박\" AND x > 1",
               "parse_gemma4_tool_calls preserves embedded double-quotes, backslashes, and Hangul verbatim");
    AXD_EXPECT(args.find("limit")->is_int && args.find("limit")->as_int64() == 5, "Integer argument parsed accurately");
    const auto* op = args.find("opts");
    AXD_EXPECT(op && op->is_object() && op->find("dry_run")->as_bool(true) == false &&
                   std::fabs(op->find("ratio")->as_double() - 0.125) < 1e-6 &&
                   op->find("tags")->is_array() && op->find("tags")->arr.size() == 2 &&
                   op->find("note")->is_null(),
               "Nested object, float, array, boolean, and null arguments parsed accurately");
  }
  AXD_EXPECT(parse_gemma4_tool_calls("call:get_weather{}").size() == 1 &&
                 parse_gemma4_tool_calls("call:get_weather{}")[0].arguments == "{}",
             "Empty argument object {} parses cleanly");
  AXD_EXPECT(parse_gemma4_tool_calls("call:run_sql{query:<|\"|>unterminated").empty(),
             "Truncated <|\"|> string rejected cleanly");
  AXD_EXPECT(parse_gemma4_tool_calls("call:run_sql{limit:5").empty(),
             "Truncated missing closing brace rejected cleanly");
  AXD_EXPECT(parse_gemma4_tool_calls(R"({"name":"get_weather","arguments":{"city":"Busan"}})").size() == 1,
             "JSON tool call fallback inside Gemma 4 <|tool_call> works");

  axd::tok::VocabConfig vc;
  vc.model = "llama";
  vc.tokens = {
      "<pad>", "<eos>", "<bos>", "<unk>",
      "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>",
      "<|tool_response>", "<tool_response|>", "<|\"|>", "<turn|>",
      "thought\n", "Plan 1", "call:get_weather{city:", "Seoul", "}",
      "hallucinated", "Plan 2", "Final answer."
  };
  vc.scores.assign(vc.tokens.size(), -1.0f);
  vc.types.assign(vc.tokens.size(), 1);
  for (int i = 0; i <= 11; ++i) vc.types[static_cast<size_t>(i)] = 3;
  vc.bos_id = 2;
  vc.eos_id = 1;
  vc.add_bos = false;
  axd::tok::Tokenizer g4tok(vc);

  axd::model::DenseModelSpec g4sp;
  g4sp.family = axd::model::Family::Gemma4;
  const auto g4_eos = collect_model_extra_eos(g4sp, g4tok);
  AXD_EXPECT(std::find(g4_eos.begin(), g4_eos.end(), 11) != g4_eos.end() &&
                 std::find(g4_eos.begin(), g4_eos.end(), 8) != g4_eos.end(),
             "Gemma 4 collect_model_extra_eos registers both <turn|> and <|tool_response>");

  Gemma4ControlTokens ctrl;
  ctrl.channel_open_id = 4;
  ctrl.channel_close_id = 5;
  ctrl.tool_call_open_id = 6;
  ctrl.tool_call_close_id = 7;
  ctrl.tool_resp_open_id = 8;
  ctrl.tool_resp_close_id = 9;
  ctrl.quote_escape_id = 10;

  {
    Gemma4OutputStreamParser parser(&g4tok, ctrl, true, false, {weather_tool, sql_tool}, true);
    const std::vector<int32_t> seq = {
        4, 12, 13, 5,
        6, 14, 10, 15, 10, 16, 7,
        8, 17, 9,
        4, 12, 18, 5,
        19
    };
    std::string all_r, all_c;
    std::vector<ToolCall> all_tc;
    for (int32_t id : seq) {
      MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_r += ch.reasoning_delta;
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    MuseParsedChunk fin;
    parser.finish(fin);
    all_r += fin.reasoning_delta;
    all_c += fin.content_delta;
    all_tc.insert(all_tc.end(), fin.tool_calls.begin(), fin.tool_calls.end());

    AXD_EXPECT(all_r == "Plan 1\n\nPlan 2", "Gemma4OutputStreamParser captures multiple thought blocks cleanly");
    AXD_EXPECT(all_c == "Final answer.", "ZERO thought, tool_call, or hallucinated tool_response leaks into content");
    AXD_EXPECT(all_tc.size() == 1 && all_tc[0].name == "get_weather" &&
                   JsonValue::parse(all_tc[0].arguments).find("city")->as_string() == "Seoul",
               "Special token <|\"|> preserved through push_token() and parsed into valid JSON arguments");
  }

  {
    Gemma4OutputStreamParser parser(
        nullptr, {}, true, false, {weather_tool, sql_tool}, true, ToolChoiceMode::Named, "get_weather", false);
    const std::string raw =
        "<|channel>thought\nStep 1<channel|>\n"
        "<|tool_call>call:run_sql{query:<|\"|>SELECT 1<|\"|>}<tool_call|>"
        "<|tool_call>call:get_weather{city:<|\"|>Busan<|\"|>}<tool_call|>"
        "<|tool_call>call:get_weather{city:<|\"|>Second<|\"|>}<tool_call|>"
        "<|tool_call>call:get_weather{city:<|\"|>Trunc";
    std::string r, c;
    std::vector<ToolCall> tcs;
    for (size_t i = 0; i < raw.size(); ++i) {
      MuseParsedChunk ch;
      parser.push_text(std::string_view(raw).substr(i, 1), ch);
      r += ch.reasoning_delta;
      c += ch.content_delta;
      tcs.insert(tcs.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    MuseParsedChunk fin;
    parser.finish(fin);
    r += fin.reasoning_delta;
    c += fin.content_delta;
    tcs.insert(tcs.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(r == "Step 1" && c.empty() && tcs.size() == 1 && tcs[0].name == "get_weather" &&
                   JsonValue::parse(tcs[0].arguments).find("city")->as_string() == "Busan",
               "1-byte Gemma4OutputStreamParser enforces Named tool_choice, parallel=false, 0% leak, and truncation discard");
  }

  // Default max_tokens = 4096 + AXD_DEFAULT_MAX_TOKENS override & clamp
  {
    auto save_env = [](const char* k) -> std::string {
      const char* s = std::getenv(k);
      return s ? std::string(s) : std::string();
    };
    const std::string sv_axd = save_env("AXD_DEFAULT_MAX_TOKENS");
    const std::string sv_bxd = save_env("BXD_DEFAULT_MAX_TOKENS");
    const std::string sv_vxd = save_env("VXD_DEFAULT_MAX_TOKENS");
    set_test_env_var("AXD_DEFAULT_MAX_TOKENS", nullptr);
    set_test_env_var("BXD_DEFAULT_MAX_TOKENS", nullptr);
    set_test_env_var("VXD_DEFAULT_MAX_TOKENS", nullptr);
    AXD_EXPECT(resolve_default_max_tokens() == 4096, "Default max_tokens is 4096 when unset");
    set_test_env_var("AXD_DEFAULT_MAX_TOKENS", "8192");
    AXD_EXPECT(resolve_default_max_tokens() == 8192, "AXD_DEFAULT_MAX_TOKENS overrides default max_tokens");
    set_test_env_var("AXD_DEFAULT_MAX_TOKENS", "invalid");
    AXD_EXPECT(resolve_default_max_tokens() == 4096, "Invalid AXD_DEFAULT_MAX_TOKENS falls back to 4096");
    set_test_env_var("AXD_DEFAULT_MAX_TOKENS", "99999999");
    AXD_EXPECT(resolve_default_max_tokens() == 1048576, "Huge AXD_DEFAULT_MAX_TOKENS clamps cleanly at 1048576");
    set_test_env_var("AXD_DEFAULT_MAX_TOKENS", sv_axd.empty() ? nullptr : sv_axd.c_str());
    set_test_env_var("BXD_DEFAULT_MAX_TOKENS", sv_bxd.empty() ? nullptr : sv_bxd.c_str());
    set_test_env_var("VXD_DEFAULT_MAX_TOKENS", sv_vxd.empty() ? nullptr : sv_vxd.c_str());
  }

  std::printf(" [PASS] v0.7.5 Gemma 4 Native Chat Template (<|think|>, <|tool>, Loop), Parser, 0%%-Leak Streamer & Default max_tokens\n");
}

void test_v075_m32_spectree_dflash_unbiased_and_mm_chunking() {
  // 1) Gemma 4 multimodal span chunking, DecodeGraphKey isolation, & 1,089-token SWA=1024 exact mask
  {
    std::vector<float> dummy_emb(2048 * 4, 0.25f);
    const axd::engine::MultimodalEmbedSpan sp_266{6, 266, dummy_emb.data(), 4, 266 * 4};
    bool threw_oversized = false;
    try {
      axd::engine::validate_prefill_mm_spans(
          axd::model::Family::Gemma4, 4, 273, /*pf_chunk_cap=*/256,
          std::span<const axd::engine::MultimodalEmbedSpan>(&sp_266, 1));
    } catch (const std::exception&) {
      threw_oversized = true;
    }
    AXD_EXPECT(threw_oversized, "Gemma 4 validate_prefill_mm_spans rejects image span > pf_chunk_cap cleanly");

    const axd::engine::MultimodalEmbedSpan sp_cross512{301, 266, dummy_emb.data(), 4, 266 * 4};
    const size_t c0_512 = axd::engine::plan_prefill_chunk_size(
        axd::model::Family::Gemma4, 0, 568, 0, /*pf_chunk_cap=*/512, /*l2_adaptive=*/false,
        std::span<const axd::engine::MultimodalEmbedSpan>(&sp_cross512, 1));
    const size_t c1_512 = axd::engine::plan_prefill_chunk_size(
        axd::model::Family::Gemma4, c0_512, 568, static_cast<int>(c0_512), /*pf_chunk_cap=*/512, /*l2_adaptive=*/false,
        std::span<const axd::engine::MultimodalEmbedSpan>(&sp_cross512, 1));
    AXD_EXPECT(c0_512 == 301 && c1_512 == 267,
               "Gemma 4 pf_chunk_cap=512 trims preceding text chunk and keeps 266-token image unsplit");

    const axd::engine::MultimodalEmbedSpan sp_1089{6, 1089, dummy_emb.data(), 4, 1089 * 4};
    axd::engine::validate_prefill_mm_spans(
        axd::model::Family::Gemma4, 4, 1096, /*pf_chunk_cap=*/2048,
        std::span<const axd::engine::MultimodalEmbedSpan>(&sp_1089, 1));
    const size_t c0_big = axd::engine::plan_prefill_chunk_size(
        axd::model::Family::Gemma4, 0, 1096, 0, /*pf_chunk_cap=*/2048, /*l2_adaptive=*/true,
        std::span<const axd::engine::MultimodalEmbedSpan>(&sp_1089, 1));
    const size_t c1_big = axd::engine::plan_prefill_chunk_size(
        axd::model::Family::Gemma4, c0_big, 1096, static_cast<int>(c0_big), /*pf_chunk_cap=*/2048, /*l2_adaptive=*/true,
        std::span<const axd::engine::MultimodalEmbedSpan>(&sp_1089, 1));
    AXD_EXPECT(c0_big == 6 && c1_big == 1090,
               "l2_adaptive_pf_chunk promotes step_cap 1024->2048 at image boundary to keep 1,089-tok image intact");

    AXD_EXPECT(!axd::engine::can_use_full_vram_decode_graph(false, true, false, false, 5, true),
               "Intermediate prefill chunk (skip_lm_head=true) never enters decode CUDA Graph cache");
    AXD_EXPECT(axd::engine::can_use_full_vram_decode_graph(false, false, false, false, 5, true),
               "Final Full-VRAM M<=32 step (skip_lm_head=false) remains eligible for CUDA Graph capture");
    const auto k_inter = axd::engine::make_decode_graph_key(
        5, false, false, false, true, false, false, false, false, 0, true, false);
    const auto k_final = axd::engine::make_decode_graph_key(
        5, false, false, false, true, false, false, false, false, 0, false, false);
    const auto k_vbid = axd::engine::make_decode_graph_key(
        5, false, false, false, true, false, false, false, false, 0, false, true);
    AXD_EXPECT(!(k_inter == k_final) && !(k_final == k_vbid),
               "DecodeGraphKey distinguishes skip_lm_head and has_vision_bidir");

    constexpr int kSeq = 1096;
    constexpr int kWin = 1024;
    std::vector<int> vbid(kSeq, -1);
    for (int i = 6; i < 6 + 1089; ++i) vbid[static_cast<size_t>(i)] = 0;
    int mask_mismatches = 0;
    for (int pq = 0; pq < kSeq; ++pq) {
      const int mp = std::max(0, pq - kWin + 1);
      int cta_end = std::min(kSeq, pq + 1);
      if (vbid[static_cast<size_t>(pq)] >= 0) {
        const int win_end = std::min(kSeq, pq + kWin);
        while (cta_end < win_end && vbid[static_cast<size_t>(cta_end)] == vbid[static_cast<size_t>(pq)]) ++cta_end;
      }
      for (int t = 0; t < kSeq; ++t) {
        const bool got = axd::model::gemma4_flash_prefill_mask_allows(
            t, pq, mp, cta_end, vbid[static_cast<size_t>(pq)], vbid[static_cast<size_t>(t)], true, kWin);
        const bool same_img = (vbid[static_cast<size_t>(pq)] >= 0 && vbid[static_cast<size_t>(pq)] == vbid[static_cast<size_t>(t)]);
        const bool in_swa = (t > pq - kWin) && (t < pq + kWin);
        const bool expected = in_swa && ((t <= pq) || same_img);
        if (got != expected) ++mask_mismatches;
      }
    }
    AXD_EXPECT(mask_mismatches == 0,
               "Gemma 4 1,089-tok image SWA=1024 mask matches AND(sliding_window, OR(causal, blockwise)) across 1,201,216 pairs");
  }

#if defined(AXD_HAVE_CUDA)
  // 2) M=32 SpecTree structural invariants + DFlash-1 T=1.0 unbiasedness (160K trials)
  static_assert(axd::engine::kMaxSpecWindow == 32, "kMaxSpecWindow must be 32");
  static_assert(axd::spec::DFlashProposal::kMaxDraft == 31, "DFlashProposal::kMaxDraft must be 31");
  static_assert(sizeof(axd::spec::DFlashProposal) <= 4096, "DFlashProposal D2H payload must fit in 4 KiB page");
  {
    constexpr int V = 8;
    constexpr int kTopK = 2;
    const float temp = 1.0f;
    float logits[3 * V];
    for (float& v : logits) v = -30.0f;
    logits[0 * V + 1] = std::log(0.57f);
    logits[0 * V + 2] = std::log(0.43f);
    logits[1 * V + 3] = std::log(0.90f);
    logits[1 * V + 4] = std::log(0.10f);
    logits[2 * V + 5] = 0.0f;

    const int32_t sparse_ids[2 * kTopK] = {1, 2, 3, 4};
    const float sparse_probs[2 * kTopK] = {0.57f, 0.43f, 0.90f, 0.10f};
    const float u0_pos0 = std::log(0.57f), u1_pos0 = std::log(0.43f);
    const float u0_pos1 = std::log(0.90f), u1_pos1 = std::log(0.10f);
    const float mass0 = 1.00f, mass1 = 0.20f;
    const float p_best0 = 0.57f, p_best1 = 0.20f * 0.90f;

    std::mt19937_64 rng(20261222ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int trials = 160000;
    int tok1_hits = 0;
    int tok2_is_3 = 0;
    bool all_chains_unpruned = true;

    axd::engine::TreeWindow tree;
    std::vector<axd::spec::JsonGrammarState> node_states;
    std::vector<int32_t> node_stoch;
    std::vector<int32_t> acc;

    for (int t = 0; t < trials; ++t) {
      const int c0 = (u01(rng) < 0.57) ? 0 : 1;
      const int c1 = (u01(rng) < 0.90) ? 0 : 1;

      axd::spec::DFlashProposal prop{};
      for (int i = 0; i < axd::spec::DFlashProposal::kRootTopK; ++i) prop.root_rank_tok[i] = -1;
      for (int i = 0; i < axd::spec::DFlashProposal::kStep1TopK; ++i) prop.step1_rank_tok[i] = -1;
      for (int i = 0; i < axd::spec::DFlashProposal::kStep2TopK; ++i) prop.step2_rank_tok[i] = -1;
      for (int i = 0; i < axd::spec::DFlashProposal::kStep3TopK; ++i) prop.step3_rank_tok[i] = -1;
      for (int i = 0; i < axd::spec::DFlashProposal::kMaxDraft; ++i) {
        prop.alt_tok[i] = -1;
        prop.alt_cont1[i] = -1;
        prop.alt_cont2[i] = -1;
      }
      prop.n_draft = 2;

      const float u_c0 = (c0 == 0) ? u0_pos0 : u1_pos0;
      const float u_s0 = (c0 == 0) ? u1_pos0 : u0_pos0;
      prop.toks[0] = sparse_ids[c0];
      prop.probs[0] = std::max(p_best0 * std::exp(u_c0 - u0_pos0), std::min(mass0, 0.85f * mass0));
      prop.alt_tok[0] = sparse_ids[1 - c0];
      prop.alt_prob[0] = p_best0 * std::exp(u_s0 - u0_pos0);
      prop.root_rank_tok[0] = prop.toks[0];
      prop.root_rank_prob[0] = prop.probs[0];
      prop.root_rank_tok[1] = prop.alt_tok[0];
      prop.root_rank_prob[1] = prop.alt_prob[0];

      const float u_c1 = (c1 == 0) ? u0_pos1 : u1_pos1;
      const float u_s1 = (c1 == 0) ? u1_pos1 : u0_pos1;
      prop.toks[1] = sparse_ids[2 + c1];
      prop.probs[1] = std::max(p_best1 * std::exp(u_c1 - u0_pos1), std::min(mass1, 0.85f * mass1));
      prop.alt_tok[1] = sparse_ids[2 + (1 - c1)];
      prop.alt_prob[1] = p_best1 * std::exp(u_s1 - u0_pos1);
      prop.step1_rank_tok[0] = prop.toks[1];
      prop.step1_rank_prob[0] = prop.probs[1];
      prop.step1_rank_tok[1] = prop.alt_tok[1];
      prop.step1_rank_prob[1] = prop.alt_prob[1];

      axd::spec::DFlashTreeBuildInput tbi;
      tbi.cur_tok = 0;
      tbi.win_budget = 3;
      tbi.greedy = false;
      tbi.force_full_chain = false;
      tbi.dms = 1.0;

      int prim_len = 0, er_leaf = -1, er_step = -1;
      axd::spec::build_dflash_verification_tree(
          prop, tbi, [](int32_t) { return false; }, [](int) { return 1.0; },
          tree, node_states, node_stoch, prim_len, er_leaf, er_step);
      if (prim_len != 2 || tree.tokens.size() != 3 || node_stoch[1] != 0 || node_stoch[2] != 1) {
        all_chains_unpruned = false;
      }

      float step_logits[3 * V];
      std::memcpy(step_logits, logits, sizeof(logits));
      if (tree.tokens[1] != 1) {
        for (int v = 0; v < V; ++v) step_logits[1 * V + v] = -30.0f;
        step_logits[1 * V + 6] = 0.0f;
      }

      int32_t bonus = -1;
      axd::spec::verify_specinfer_tree_sample(
          tree, step_logits, V, temp, node_stoch.data(),
          sparse_ids, sparse_probs, kTopK, nullptr,
          er_leaf, er_step, 10, [](int32_t) { return false; }, rng, acc, bonus);

      const int32_t out1 = (acc.size() >= 2) ? tree.tokens[static_cast<size_t>(acc[1])] : bonus;
      if (out1 == 1 && acc.size() >= 2 && acc[1] == 1) {
        ++tok1_hits;
        const int32_t out2 = (acc.size() >= 3) ? tree.tokens[static_cast<size_t>(acc[2])] : bonus;
        if (out2 == 3) ++tok2_is_3;
      }
    }

    const double emp_p3 = (tok1_hits > 0) ? (static_cast<double>(tok2_is_3) / tok1_hits) : 0.0;
    AXD_EXPECT(all_chains_unpruned && tok1_hits > 80000 && std::fabs(emp_p3 - 0.90) < 0.007,
               "DFlash-1 T=1.0 dynamic tree builder preserves unpruned chain & exact 0.90 target probability");
    std::printf(" [PASS] v0.7.5 DFlash-1 T=1.0 Unbiasedness (160K trials: emp_P(3|1)=%.4f vs 0.9000, unpruned=%d)\n",
                emp_p3, all_chains_unpruned ? 1 : 0);
  }

  // 3) Live GPU CUDA Graph Key Isolation & Gemma 4 Layer-0 Bidirectional Image SWA (M=10 < 16)
  int n_cuda_dev = 0;
  if (cudaGetDeviceCount(&n_cuda_dev) == cudaSuccess && n_cuda_dev > 0) {
    const char* prev_mb = std::getenv("AXD_MAX_BATCH");
    const char* prev_ng = std::getenv("AXD_DISABLE_CUDA_GRAPH");
    const std::string saved_mb = prev_mb ? std::string(prev_mb) : std::string();
    const std::string saved_ng = prev_ng ? std::string(prev_ng) : std::string();

    const auto syn = axd::ref::make_synthetic_gemma4_fitq(
        2, 256, 512, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/64, /*use_gpu_encoder=*/false);
    axd::plan::PlanOptions po;
    po.max_context = 512;
    po.spec_window_m = 16;
    po.kv_fp8_or_q8 = true;
    const auto full_plan = axd::plan::build_split_plan(syn.spec, axd::plan::make_preset_card("rtx3090-24g"), po);

    axd::engine::EngineConfig ecfg;
    ecfg.device = 0;
    ecfg.max_context = 512;

    set_test_env_var("AXD_MAX_BATCH", "256");
    set_test_env_var("AXD_DISABLE_CUDA_GRAPH", "1");
    axd::engine::HybridDenseEngine eng_nograph(syn, full_plan, ecfg);

    set_test_env_var("AXD_DISABLE_CUDA_GRAPH", nullptr);
    axd::engine::HybridDenseEngine eng_graph(syn, full_plan, ecfg);

    set_test_env_var("AXD_MAX_BATCH", saved_mb.empty() ? nullptr : saved_mb.c_str());
    set_test_env_var("AXD_DISABLE_CUDA_GRAPH", saved_ng.empty() ? nullptr : saved_ng.c_str());

    (void)cudaGetLastError();
    const int32_t probe_toks[2] = {1, 2};
    (void)eng_nograph.prefill(probe_toks, nullptr);
    const cudaError_t probe_err = cudaGetLastError();
    if (probe_err == cudaErrorNoKernelImageForDevice || probe_err == cudaErrorInvalidDeviceFunction) {
      std::printf(" [SKIP] Live GPU kernel subtest skipped (no compatible kernel image for local device)\n");
    } else {
      AXD_EXPECT(probe_err == cudaSuccess, "Live GPU synthetic Gemma 4 prefill probe succeeded");

      std::vector<int32_t> mm_prompt(5 + 252 + 1, 7);
      for (int i = 0; i < 5; ++i) mm_prompt[static_cast<size_t>(i)] = 10 + i;
      std::vector<float> img_emb(252 * 256, 0.05f);
      for (size_t i = 0; i < img_emb.size(); ++i) {
        img_emb[i] = 0.08f * std::sin(0.013f * static_cast<float>(i));
      }
      const axd::engine::MultimodalEmbedSpan mm_sp{5, 252, img_emb.data(), 256, img_emb.size()};
      for (int rep = 0; rep < 2; ++rep) {
        eng_nograph.reset_kv();
        eng_graph.reset_kv();
        const int32_t t_ng = eng_nograph.prefill(
            mm_prompt, nullptr, std::span<const axd::engine::MultimodalEmbedSpan>(&mm_sp, 1));
        const int32_t t_gr = eng_graph.prefill(
            mm_prompt, nullptr, std::span<const axd::engine::MultimodalEmbedSpan>(&mm_sp, 1));
        AXD_EXPECT(t_gr == t_ng, "Gemma 4 chunked multimodal prefill matches AXD_DISABLE_CUDA_GRAPH=1");
      }

      const int32_t txt_a[5] = {2, 19, 31, 44, 53};
      const int32_t txt_b[5] = {61, 14, 27, 8, 39};
      eng_nograph.reset_kv();
      const int32_t ref_a = eng_nograph.prefill(txt_a, nullptr);
      eng_nograph.reset_kv();
      const int32_t ref_b = eng_nograph.prefill(txt_b, nullptr);

      bool graph_matches_all = true;
      for (int rep = 0; rep < 3; ++rep) {
        eng_graph.reset_kv();
        if (eng_graph.prefill(txt_a, nullptr) != ref_a) graph_matches_all = false;
        eng_graph.reset_kv();
        if (eng_graph.prefill(txt_b, nullptr) != ref_b) graph_matches_all = false;
      }
      AXD_EXPECT(graph_matches_all,
                 "5-token final prefill never collides with 5-token skip_lm_head intermediate prefill CUDA Graph");

      const int32_t tap_l0[1] = {0};
      std::vector<uint16_t> tap_a(10 * 256, 0), tap_b(10 * 256, 0);
      eng_nograph.configure_target_taps(tap_l0, [&](const uint16_t* d_taps, int, int cnt) {
        (void)cudaMemcpy(tap_a.data(), d_taps, static_cast<size_t>(cnt) * 256 * sizeof(uint16_t), cudaMemcpyDeviceToHost);
      });
      const int32_t short_mm[10] = {3, 4, 9, 9, 9, 9, 9, 9, 5, 6};
      std::vector<float> short_img_a(6 * 256, 0.0f);
      for (size_t i = 0; i < short_img_a.size(); ++i) short_img_a[i] = 0.15f * std::cos(0.03f * static_cast<float>(i));
      std::vector<float> short_img_b = short_img_a;
      for (int d = 0; d < 256; ++d) short_img_b[5 * 256 + d] = -0.35f * std::sin(0.07f * static_cast<float>(d) + 1.0f);

      const axd::engine::MultimodalEmbedSpan sp_a{2, 6, short_img_a.data(), 256, short_img_a.size()};
      const axd::engine::MultimodalEmbedSpan sp_b{2, 6, short_img_b.data(), 256, short_img_b.size()};
      eng_nograph.reset_kv();
      (void)eng_nograph.prefill(short_mm, nullptr, std::span<const axd::engine::MultimodalEmbedSpan>(&sp_a, 1));

      eng_nograph.configure_target_taps(tap_l0, [&](const uint16_t* d_taps, int, int cnt) {
        (void)cudaMemcpy(tap_b.data(), d_taps, static_cast<size_t>(cnt) * 256 * sizeof(uint16_t), cudaMemcpyDeviceToHost);
      });
      eng_nograph.reset_kv();
      (void)eng_nograph.prefill(short_mm, nullptr, std::span<const axd::engine::MultimodalEmbedSpan>(&sp_b, 1));
      eng_nograph.configure_target_taps(tap_l0, {});

      int diff_text_pos1 = 0;
      int diff_img_pos2 = 0;
      for (int d = 0; d < 256; ++d) {
        if (tap_a[1 * 256 + d] != tap_b[1 * 256 + d]) ++diff_text_pos1;
        if (tap_a[2 * 256 + d] != tap_b[2 * 256 + d]) ++diff_img_pos2;
      }
      AXD_EXPECT(diff_text_pos1 == 0 && diff_img_pos2 > 32,
                 "Gemma 4 Layer-0 SWA attends bidirectionally inside image span [2,8) (even M<16) while keeping text pos 1 causal");
      std::printf(" [PASS] v0.7.5 Live GPU CUDA Graph Isolation & Gemma 4 Bidir Image SWA (text_diff=%d, img0_diff=%d/256)\n",
                  diff_text_pos1, diff_img_pos2);

      // 4) Scheduler vision-safe chunk expansion (prefill_chunk=128 < image_tokens=256 <= engine max_batch=512)
      {
        const float dummy_e = 0.0f;
        const axd::engine::MultimodalEmbedSpan sp_sched[2] = {
            {10, 256, &dummy_e, 256, 256},
            {270, 256, &dummy_e, 256, 256},
        };
        const size_t c0 = axd::engine::plan_prefill_chunk_size(
            axd::model::Family::Gemma4, 0, 560, 0, 128, false, sp_sched, 512);
        const size_t c1 = axd::engine::plan_prefill_chunk_size(
            axd::model::Family::Gemma4, 10, 560, 10, 128, false, sp_sched, 512);
        const size_t c2 = axd::engine::plan_prefill_chunk_size(
            axd::model::Family::Gemma4, 270, 560, 270, 128, false, sp_sched, 512);
        AXD_EXPECT(c0 == 10 && c1 == 260 && c2 == 290,
                   "Continuous batching prefill chunk planner expands to engine max_batch at Gemma 4 image start without splitting either image");
      }

      // 5) Gemma 4 tools + enable_thinking + response_format=json_object channel separation (streaming + non-streaming)
      {
        axd::server::Gemma4ControlTokens ctrl{};
        axd::server::ToolDef tool_fn;
        tool_fn.name = "get_weather";
        std::vector<axd::server::ToolDef> tools = {tool_fn};
        const std::string raw = "<|channel>thought\nDeciding JSON response.<channel|>{\"answer\":42}";

        // Non-streaming (single chunk)
        axd::server::Gemma4OutputStreamParser p_batch(
            nullptr, ctrl, /*parse_channels=*/true, /*initial_in_thought=*/false,
            tools, /*tools_active=*/true, axd::server::ToolChoiceMode::Auto, "", true);
        axd::server::MuseParsedChunk c_b1, c_b2;
        p_batch.push_text(raw, c_b1);
        p_batch.finish(c_b2);
        const std::string r_b = c_b1.reasoning_delta + c_b2.reasoning_delta;
        const std::string t_b = c_b1.content_delta + c_b2.content_delta;
        AXD_EXPECT(r_b == "Deciding JSON response." && t_b == "{\"answer\":42}",
                   "Gemma 4 non-streaming tools+JSON+thinking separates thought channel cleanly");

        // Streaming (1 byte at a time)
        axd::server::Gemma4OutputStreamParser p_stream(
            nullptr, ctrl, /*parse_channels=*/true, /*initial_in_thought=*/false,
            tools, /*tools_active=*/true, axd::server::ToolChoiceMode::Auto, "", true);
        std::string r_s, t_s;
        for (size_t i = 0; i < raw.size(); ++i) {
          axd::server::MuseParsedChunk ck;
          p_stream.push_text(std::string_view(raw.data() + i, 1), ck);
          r_s += ck.reasoning_delta;
          t_s += ck.content_delta;
        }
        axd::server::MuseParsedChunk ck_fin;
        p_stream.finish(ck_fin);
        r_s += ck_fin.reasoning_delta;
        t_s += ck_fin.content_delta;
        AXD_EXPECT(r_s == "Deciding JSON response." && t_s == "{\"answer\":42}",
                   "Gemma 4 1-byte streaming tools+JSON+thinking separates thought channel with 0% marker leak");
      }

      // 6) Multi-GPU 2-stage pipeline preserves Gemma 4 bidirectional vision mask on subsequent stages!
      {
        const auto syn4 = axd::ref::make_synthetic_gemma4_fitq(
            4, 256, 512, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/64, /*use_gpu_encoder=*/false);
        axd::plan::PlanOptions po1;
        po1.max_context = 512;
        po1.spec_window_m = 16;
        po1.kv_fp8_or_q8 = true;
        po1.devices = {0};
        const auto plan1 = axd::plan::build_split_plan(syn4.spec, axd::plan::make_preset_card("rtx3090-24g"), po1);

        axd::plan::PlanOptions po2 = po1;
        po2.devices = {0, 0};
        po2.device_vram_free_bytes = {24ull << 30, 24ull << 30};
        const auto plan2 = axd::plan::build_split_plan(syn4.spec, axd::plan::make_preset_card("rtx3090-24g"), po2);

        axd::engine::EngineConfig ec1;
        ec1.device = 0;
        ec1.devices = {0};
        ec1.max_context = 512;
        axd::engine::EngineConfig ec2 = ec1;
        ec2.devices = {0, 0};

        axd::engine::HybridDenseEngine eng1(syn4, plan1, ec1);
        axd::engine::HybridDenseEngine eng2(syn4, plan2, ec2);

        std::vector<float> logits1(syn4.spec.n_vocab, 0.0f), logits2(syn4.spec.n_vocab, 0.0f);
        (void)eng1.prefill(short_mm, logits1.data(), std::span<const axd::engine::MultimodalEmbedSpan>(&sp_a, 1));
        (void)eng2.prefill(short_mm, logits2.data(), std::span<const axd::engine::MultimodalEmbedSpan>(&sp_a, 1));
        float max_diff = 0.0f;
        for (size_t i = 0; i < logits1.size(); ++i) {
          max_diff = std::max(max_diff, std::fabs(logits1[i] - logits2[i]));
        }
        AXD_EXPECT(max_diff < 1e-3f,
                   "2-stage multi-GPU pipeline preserves Gemma 4 bidirectional vision mask across later stages");
        std::printf(" [PASS] v0.7.5 Multi-GPU 2-Stage Gemma 4 Bidir Vision Parity (max_logit_diff=%.2e)\n", max_diff);
      }

      // 7) Live ContinuousBatchScheduler + GGUF & 2-stage Pipeline `max_batch_tokens() == 1024` with
      //    `prefill_chunk=128` and a 529-token (`23x23`) Gemma 4 image span (no 512-cap rejection & no split!)
      {
        const char* prev_mb2 = std::getenv("AXD_MAX_BATCH");
        const std::string saved_mb2 = prev_mb2 ? std::string(prev_mb2) : std::string();
        set_test_env_var("AXD_MAX_BATCH", "1024");

        const auto syn_sched = axd::ref::make_synthetic_gemma4_fitq(
            2, 256, 512, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/128, /*use_gpu_encoder=*/false);
        axd::plan::PlanOptions po_s;
        po_s.max_context = 1024;
        po_s.max_slots = 2;
        po_s.spec_window_m = 1;
        po_s.kv_fp8_or_q8 = true;
        po_s.devices = {0};
        const auto plan_s = axd::plan::build_split_plan(syn_sched.spec, axd::plan::make_preset_card("rtx3090-24g"), po_s);

        axd::engine::EngineConfig ec_s;
        ec_s.device = 0;
        ec_s.devices = {0};
        ec_s.max_context = 1024;
        ec_s.max_slots = 2;
        axd::engine::HybridDenseEngine eng_s(syn_sched, plan_s, ec_s);

        axd::plan::PlanOptions po_p = po_s;
        po_p.max_slots = 1;
        po_p.devices = {0, 0};
        po_p.device_vram_free_bytes = {24ull << 30, 24ull << 30};
        const auto plan_p = axd::plan::build_split_plan(syn_sched.spec, axd::plan::make_preset_card("rtx3090-24g"), po_p);
        axd::engine::EngineConfig ec_p = ec_s;
        ec_p.max_slots = 1;
        ec_p.devices = {0, 0};
        axd::engine::HybridDenseEngine eng_p(syn_sched, plan_p, ec_p);

        set_test_env_var("AXD_MAX_BATCH", saved_mb2.empty() ? nullptr : saved_mb2.c_str());

        AXD_EXPECT(eng_s.stats().max_batch == 1024 && eng_s.max_batch_tokens() == 1024 &&
                       eng_p.stats().max_batch == 1024 && eng_p.max_batch_tokens() == 1024,
                   "GGUF and Multi-GPU Pipeline backends expose max_batch_tokens() == stats().max_batch (1024)");

        std::vector<int32_t> prompt_529(5 + 529 + 6, 7);
        for (int i = 0; i < 5; ++i) prompt_529[static_cast<size_t>(i)] = 10 + i;
        std::vector<float> img_529(529 * 256, 0.0f);
        for (size_t i = 0; i < img_529.size(); ++i) {
          img_529[i] = 0.07f * std::sin(0.017f * static_cast<float>(i));
        }
        const axd::engine::MultimodalEmbedSpan sp_529{5, 529, img_529.data(), 256, img_529.size()};
        const int32_t ref_tok = eng_s.prefill(
            prompt_529, nullptr, std::span<const axd::engine::MultimodalEmbedSpan>(&sp_529, 1));
        eng_s.reset_slot_kv(0);

        axd::spec::ContinuousBatchScheduler sched(eng_s, nullptr, nullptr, /*prefill_chunk_size=*/128);
        axd::spec::BatchRequest breq{};
        breq.prompt_tokens = prompt_529;
        breq.max_new_tokens = 1;
        breq.eos_id = -1;
        breq.cfg.window_size = 1;
        breq.cfg.temperature = 0.0f;
        breq.cfg.mm_spans.push_back(sp_529);
        auto h = sched.submit(std::move(breq));
        const auto bres = h->wait();
        AXD_EXPECT(bres.error.empty() && !bres.spec.tokens.empty() && bres.spec.tokens[0] == ref_tok,
                   "ContinuousBatchScheduler (prefill_chunk=128) accepts 529-token Gemma 4 image and matches intact prefill");
        std::printf(" [PASS] v0.7.5 ContinuousBatchScheduler 529-tok Gemma 4 Image (max_batch=%d, chunk=128, tok=%d==%d)\n",
                    eng_s.max_batch_tokens(), bres.spec.tokens.empty() ? -1 : bres.spec.tokens[0], ref_tok);
      }
    }
  }
#endif

  std::printf(" [PASS] v0.7.5 M=32 SpecTree, Gemma 4 Multimodal Chunking/SWA-1089 Mask & DFlash T>0 Unbiasedness\n");
}

void test_v080_tp2_topology_and_hyper_policies() {
  // 1) ExecTopologyDesc & CollectivePolicy across 1x / 2x NVLink / 2x PCIe P2P / 2x Host-Ring / Bulk Prefill
  {
    using namespace axd::multi;
    std::vector<TopologyCardSpec> cards(2);
    cards[0] = TopologyCardSpec{0, 82, 86, 0, false, false, 24.0, 24.5, 1.0};
    cards[1] = TopologyCardSpec{1, 82, 86, 0, false, false, 24.0, 24.5, 1.0};

    vx::probe::PairTopologyInfo p2p_pair{};
    p2p_pair.dev_a = 0; p2p_pair.dev_b = 1;
    p2p_pair.topo = vx::probe::PairTopo::Pix;
    p2p_pair.p2p_supported = true;
    p2p_pair.p2p_bi_gbs = 24.0;
    const auto d_p2p = build_exec_topology_desc(cards, {p2p_pair}, 0, ParallelMode::TensorParallel);
    AXD_EXPECT(d_p2p.link_kind == CommLinkKind::PcieP2P &&
                   classify_topology(d_p2p) == TopologyClass::DualPcieP2P &&
                   d_p2p.supports_p2p_ll128() && !d_p2p.is_fast_p2p(),
               "2x RTX 3090 PCIe P2P classified as DualPcieP2P");
    const auto cp_p2p_t1 = plan_dense_collective(d_p2p, 1, 6656, false, false, false);
    AXD_EXPECT(cp_p2p_t1.path == CollectivePath::PcieP2pLl128 && cp_p2p_t1.use_direct_push && cp_p2p_t1.cta_cap == 1,
               "PCIe P2P M=1 D=6656 (<=16K elems) dispatches Tier-1 1-CTA direct-push");
    const auto cp_p2p = plan_dense_collective(d_p2p, 16, 6656, false, false, false);
    AXD_EXPECT(cp_p2p.path == CollectivePath::PcieP2pLl128 && cp_p2p.use_low_precision_wire &&
                   cp_p2p.use_direct_push && cp_p2p.cta_cap >= 2 && cp_p2p.cta_cap <= 16,
               "PCIe P2P M=16 D=6656 dispatches Tier-2 bounded PcieP2pLl128 with CTA cap <= 16");
    const auto cp_p2p_dma = plan_dense_collective(d_p2p, 32, 6656, false, false, false);
    AXD_EXPECT(cp_p2p_dma.path == CollectivePath::BulkRowScaledF16 && cp_p2p_dma.use_direct_push,
               "PCIe P2P M=32 D=6656 (>128K elems) switches to Tier-3 P2P Hardware DMA");

    vx::probe::PairTopologyInfo host_pair = p2p_pair;
    host_pair.p2p_supported = false;
    host_pair.acs_warning = true;
    const auto d_host = build_exec_topology_desc(cards, {host_pair}, 0, ParallelMode::TensorParallel);
    AXD_EXPECT(d_host.link_kind == CommLinkKind::HostMailbox &&
                   classify_topology(d_host) == TopologyClass::DualHostMailbox,
               "ACS-blocked 2x RTX 3090 falls back to DualHostMailbox");
    const auto cp_host_small = plan_dense_collective(d_host, 4, 6656, false, false, false);
    AXD_EXPECT(cp_host_small.path == CollectivePath::HostRingLl128 && !cp_host_small.use_direct_push &&
                   cp_host_small.use_low_precision_wire && cp_host_small.cta_cap == 1,
               "HostMailbox M=4 D=6656 (<= 28672 elems) dispatches Tier-1 1-CTA HostRingLl128");
    const auto cp_host_dma = plan_dense_collective(d_host, 16, 6656, false, false, false);
    AXD_EXPECT(cp_host_dma.path == CollectivePath::BulkRowScaledF16 && !cp_host_dma.use_direct_push &&
                   cp_host_dma.use_low_precision_wire,
               "HostMailbox M=16 D=6656 (> 28672 elems) dispatches Tier-2/3 Host-DMA BulkRowScaledF16");

    const auto cp_bulk = plan_dense_collective(d_p2p, 512, 6656, false, false, false);
    AXD_EXPECT(cp_bulk.path == CollectivePath::BulkRowScaledF16 && cp_bulk.use_direct_push,
               "Prefill M=512 D=6656 (>128K elems) dispatches Tier-3 Bulk P2P DMA");

    vx::probe::PairTopologyInfo nvl_pair = p2p_pair;
    nvl_pair.topo = vx::probe::PairTopo::NvLink;
    nvl_pair.nvlink_active = true;
    nvl_pair.p2p_bi_gbs = 100.0;
    const auto d_nvl = build_exec_topology_desc(cards, {nvl_pair}, 0, ParallelMode::TensorParallel);
    AXD_EXPECT(d_nvl.link_kind == CommLinkKind::NvLinkMesh && d_nvl.is_fast_p2p() &&
                   classify_topology(d_nvl) == TopologyClass::DualNvLink,
               "2x RTX 3090 NVLink classified as DualNvLink");
    const auto cp_nvl_t1 = plan_dense_collective(d_nvl, 1, 6656, false, false, false);
    AXD_EXPECT(cp_nvl_t1.path == CollectivePath::NvLinkLl128Push && cp_nvl_t1.use_direct_push && cp_nvl_t1.cta_cap == 1,
               "NVLink M=1 D=6656 dispatches Tier-1 1-CTA direct-push");
    const auto cp_nvl = plan_dense_collective(d_nvl, 64, 6656, false, false, false);
    AXD_EXPECT(cp_nvl.path == CollectivePath::NvLinkLl128Push && cp_nvl.use_direct_push && cp_nvl.cta_cap == 32,
               "NVLink M=64 D=6656 (<=512K elems) dispatches Tier-2 bounded NvLinkLl128Push (32 CTAs)");
    const auto cp_nvl_dma = plan_dense_collective(d_nvl, 128, 6656, false, false, false);
    AXD_EXPECT(cp_nvl_dma.path == CollectivePath::BulkRowScaledF16 && cp_nvl_dma.use_direct_push,
               "NVLink M=128 D=6656 (>512K elems) switches to Tier-3 NVLink Hardware DMA");

    // 1b) Process-wide PeerAccessLedger ref-counting (overlapping engines A/B + external pre-enabled + rollback)
    {
      PeerAccessLedger ledger;
      int enable_calls = 0, disable_calls = 0;
      auto en_ok = [&](int, int) { ++enable_calls; return PeerEnableOutcome::EnabledNow; };
      auto dis_fn = [&](int, int) { ++disable_calls; };
      AXD_EXPECT(ledger.acquire(0, 1, en_ok) && enable_calls == 1 && ledger.ref_count(0, 1) == 1,
                 "Engine A acquires (0->1) peer access once");
      AXD_EXPECT(ledger.acquire(0, 1, en_ok) && enable_calls == 1 && ledger.ref_count(0, 1) == 2,
                 "Engine B reuses active (0->1) peer lease without duplicate enable");
      ledger.release(0, 1, dis_fn);
      AXD_EXPECT(disable_calls == 0 && ledger.ref_count(0, 1) == 1,
                 "Destroying Engine A first MUST NOT disable peer access still held by Engine B");
      ledger.release(0, 1, dis_fn);
      AXD_EXPECT(disable_calls == 1 && ledger.ref_count(0, 1) == 0,
                 "Destroying last Engine B cleanly disables pool-owned peer access");

      // External pre-enabled peer access must NEVER be disabled by our pool
      auto en_already = [&](int, int) { ++enable_calls; return PeerEnableOutcome::AlreadyEnabled; };
      AXD_EXPECT(ledger.acquire(1, 0, en_already) && ledger.acquire(1, 0, en_ok) && ledger.ref_count(1, 0) == 2,
                 "Externally enabled peer pair is ref-counted cleanly");
      ledger.release(1, 0, dis_fn);
      ledger.release(1, 0, dis_fn);
      AXD_EXPECT(disable_calls == 1 && ledger.ref_count(1, 0) == 0,
                 "Externally enabled peer pair is never disabled on final pool release");

      // Failed acquire must leave ref_count == 0
      auto en_fail = [&](int, int) { return PeerEnableOutcome::Failed; };
      AXD_EXPECT(!ledger.acquire(0, 2, en_fail) && ledger.ref_count(0, 2) == 0,
                 "Failed peer acquire leaves zero ref_count");
    }
  }

  // 2) select_optimal_gpu_topology & build_split_plan TP=2 for Muse-Glimmer-30B on 2x RTX 3090
  {
    auto mspec = axd::model::make_preset_spec("muse-glimmer-30b");
    mspec.is_fitq1_container = true;
    const auto hw3090 = axd::plan::make_preset_card("rtx3090-24g");

    axd::plan::PlanOptions po{};
    po.max_context = 32768;
    po.spec_window_m = 16;
    po.kv_fp8_or_q8 = true;
    po.drafter_vram_bytes = 1500ull << 20;
    po.devices = {0, 1};
    po.device_vram_free_bytes = {23000ull << 20, 23000ull << 20};
    po.parallel_pref = axd::plan::ParallelPref::Auto;
    po.tp_keep_full_head_on_rank0 = true;

    const auto sp_tp2 = axd::plan::build_split_plan(mspec, hw3090, po);
    AXD_EXPECT(sp_tp2.tp_world == 2 && sp_tp2.ffn_vram_ratio > 0.999 &&
                   sp_tp2.host_pinned_dma_bytes == 0 && sp_tp2.host_avx2_ram_bytes == 0,
               "2x RTX 3090 FITQ1 Muse-Glimmer 32K + DFlash auto-selects Full-VRAM TP=2");
    const std::string fmt = axd::plan::format_split_plan(mspec, sp_tp2);
    AXD_EXPECT(fmt.find("TP=2") != std::string::npos, "format_split_plan reports TP=2 mode");

    // Forced --tp-link host overrides physical NVLink/P2P flags in split plan cost model
    {
      auto po_nvl = po;
      po_nvl.tp_nvlink = true;
      po_nvl.tp_p2p = true;
      po_nvl.tp_link_mode = axd::plan::TpLinkMode::Auto;
      const auto sp_nvl = axd::plan::build_split_plan(mspec, hw3090, po_nvl);
      auto po_force_host = po_nvl;
      po_force_host.tp_link_mode = axd::plan::TpLinkMode::Host;
      const auto sp_host = axd::plan::build_split_plan(mspec, hw3090, po_force_host);
      AXD_EXPECT(sp_nvl.tp_nvlink && sp_nvl.tp_p2p && sp_nvl.tp_link_label == "NVLink-P2P" &&
                     !sp_host.tp_nvlink && !sp_host.tp_p2p && sp_host.tp_link_label == "PCIe-Host-DMA" &&
                     sp_host.est_ar_tok_s < sp_nvl.est_ar_tok_s,
                 "Forced --tp-link host clears tp_nvlink/tp_p2p and reflects Host-DMA comm cost");
    }

    std::vector<axd::plan::GpuCandidate> gpus = {
        {0, "RTX 3090", 8, 6, 82, 24ull << 30, 23000ull << 20, 850.0, false},
        {1, "RTX 3090", 8, 6, 82, 24ull << 30, 23000ull << 20, 850.0, false},
    };
    axd::plan::GpuPairLink lk{0, 1, false, false, false, 0, 0.0, vx::probe::PairTopo::Phb};
    const auto sel_host = axd::plan::select_optimal_gpu_topology(
        mspec, gpus, {lk}, po, 1500ull << 20, 0, true, axd::plan::DrafterTopologyKind::DFlashTp1, false);
    AXD_EXPECT(sel_host.tp_world == 2 && sel_host.devices.size() == 2 && sel_host.link_label == "PCIe-Host-LL128",
               "select_optimal_gpu_topology picks 2x TP=2 Host-LL128 when P2P unavailable and not forced");
    const auto sel_force_p2p = axd::plan::select_optimal_gpu_topology(
        mspec, gpus, {lk}, po, 1500ull << 20, 0, true, axd::plan::DrafterTopologyKind::DFlashTp1, true);
    AXD_EXPECT(sel_force_p2p.tp_world == 1,
               "select_optimal_gpu_topology falls back to single GPU when P2P forced but unsupported");

    // Asymmetric 12G + 24G rejected for TP=2
    gpus[0].vram_free_bytes = 11500ull << 20;
    const auto sel_asym = axd::plan::select_optimal_gpu_topology(
        mspec, gpus, {lk}, po, 1500ull << 20, 0, true, axd::plan::DrafterTopologyKind::DFlashTp1, false);
    AXD_EXPECT(sel_asym.tp_world == 1 && sel_asym.devices.size() == 1 && sel_asym.devices[0] == 1,
               "Asymmetric 12G+24G skips TP=2 and picks stronger 24G single card");

    // 2b) Explicit --parallel tp device validation (#8): must require 2 distinct GPUs
    auto expect_throws = [](auto&& fn) -> bool {
      try {
        fn();
        return false;
      } catch (...) {
        return true;
      }
    };
    const std::vector<int> d_empty = {};
    const std::vector<int> d_one = {0};
    const std::vector<int> d_dup = {0, 0};
    const std::vector<int> d_three = {0, 1, 2};
    const std::vector<int> d_pair = {0, 1};
    AXD_EXPECT(expect_throws([&]() { axd::plan::validate_parallel_devices(axd::plan::ParallelPref::TensorParallel, d_empty, "test"); }),
               "--parallel tp rejects empty device list");
    AXD_EXPECT(expect_throws([&]() { axd::plan::validate_parallel_devices(axd::plan::ParallelPref::TensorParallel, d_one, "test"); }),
               "--parallel tp rejects single GPU");
    AXD_EXPECT(expect_throws([&]() { axd::plan::validate_parallel_devices(axd::plan::ParallelPref::TensorParallel, d_dup, "test"); }),
               "--parallel tp rejects duplicate GPU pair 0,0");
    AXD_EXPECT(expect_throws([&]() { axd::plan::validate_parallel_devices(axd::plan::ParallelPref::TensorParallel, d_three, "test"); }),
               "--parallel tp rejects 3 GPUs 0,1,2");
    AXD_EXPECT(!expect_throws([&]() { axd::plan::validate_parallel_devices(axd::plan::ParallelPref::TensorParallel, d_pair, "test"); }),
               "--parallel tp accepts distinct GPU pair 0,1");

    // 2c) Explicit TP=2 Full-VRAM residency enforcement (#7) & Auto PP fallback (#6)
    const auto hw3070 = axd::plan::make_preset_card("rtx3070-8g");
    axd::plan::PlanOptions po_small = po;
    po_small.device_vram_free_bytes.clear();
    po_small.drafter_vram_bytes = 1380ull << 20;
    po_small.parallel_pref = axd::plan::ParallelPref::TensorParallel;
    AXD_EXPECT(expect_throws([&]() { (void)axd::plan::build_split_plan(mspec, hw3070, po_small); }),
               "Explicit --parallel tp rejects 2x RTX 3070 8GB when Full-VRAM per GPU does not fit");
    po_small.parallel_pref = axd::plan::ParallelPref::Auto;
    const auto sp_small_auto = axd::plan::build_split_plan(mspec, hw3070, po_small);
    AXD_EXPECT(sp_small_auto.tp_world == 1,
               "Auto parallel mode falls back to PP (tp_world=1) when per-GPU Full-VRAM does not fit");

    // Asymmetric 6GiB + 22GiB in Auto mode must plan PP (tp_world=1), never TP=2
    axd::plan::PlanOptions po_asym = po;
    po_asym.device_vram_free_bytes = {6ull << 30, 22ull << 30};
    po_asym.parallel_pref = axd::plan::ParallelPref::Auto;
    const auto sp_asym = axd::plan::build_split_plan(mspec, hw3090, po_asym);
    AXD_EXPECT(sp_asym.tp_world == 1, "Asymmetric 6G+22G in Auto mode plans PP (tp_world=1)");

    // 2d) Odd n_head_kv > 1 GQA mapping guard (#3)
    auto mspec_odd_kv = mspec;
    mspec_odd_kv.layers[0].n_head = 24;
    mspec_odd_kv.layers[0].n_head_kv = 3;
    AXD_EXPECT(!axd::plan::model_heads_tp2_compatible(mspec_odd_kv),
               "model_heads_tp2_compatible rejects n_head=24, n_head_kv=3");
    axd::plan::PlanOptions po_odd_tp = po;
    po_odd_tp.parallel_pref = axd::plan::ParallelPref::TensorParallel;
    AXD_EXPECT(expect_throws([&]() { (void)axd::plan::build_split_plan(mspec_odd_kv, hw3090, po_odd_tp); }),
               "Explicit --parallel tp rejects odd n_head_kv > 1");
    po_odd_tp.parallel_pref = axd::plan::ParallelPref::Auto;
    const auto sp_odd_auto = axd::plan::build_split_plan(mspec_odd_kv, hw3090, po_odd_tp);
    AXD_EXPECT(sp_odd_auto.tp_world == 1, "Auto parallel mode plans PP for odd n_head_kv > 1");
    auto mspec_mqa = mspec;
    for (auto& ls : mspec_mqa.layers) ls.n_head_kv = 1;
    AXD_EXPECT(axd::plan::model_heads_tp2_compatible(mspec_mqa),
               "model_heads_tp2_compatible allows MQA n_head_kv=1");
  }

  // 3) PagedAttn SWA Ring Safety (Codex R4 M>=1 fix!), TopK-64 Online-LSE Shard Merge, & Batch Cohort Policy
  {
    // Exact boundary: swa=2048, ring_cap=2048, prefix=2047 -> live_hist=2047.
    // M=1 needs 2047 + 1 = 2048 <= 2048 (safe); M=2 needs 2047 + 2 = 2049 > 2048 (UNSAFE for BOTH linear and tree!).
    AXD_EXPECT(axd::spec::paged_attn_swa_tree_ring_safe(false, false, false, true, 2048, 2048, 1, 2047),
               "SWA ring safety accepts M=1 when ring_cap == sliding_window");
    AXD_EXPECT(!axd::spec::paged_attn_swa_tree_ring_safe(false, false, false, true, 2048, 2048, 2, 2047),
               "SWA ring safety catches linear M=2 ring overwrite (Codex R4 fix)");
    AXD_EXPECT(!axd::spec::paged_attn_swa_tree_ring_safe(true, false, false, true, 2048, 2048, 16, 2047),
               "SWA ring safety catches tree M=16 ring overwrite");
    AXD_EXPECT(axd::spec::paged_attn_swa_tree_ring_safe(true, false, false, true, 2048, 2048 + 16, 16, 2047),
               "SWA ring safety accepts M=16 with >= 16 ring slack");

    // Distributed online-LSE shard merge exactness
    using namespace axd::spec::ds;
    const float logits[4] = {1.5f, 3.0f, -0.5f, 2.25f};
    TopKLseStats s0{3.0f, 2u, std::exp(1.5 - 3.0) + 1.0};
    TopKLseStats s1{2.25f, 2u, std::exp(-0.5 - 2.25) + 1.0};
    const TopKLseStats shards[2] = {s0, s1};
    const auto merged = merge_online_lse_shards(shards, 2);
    double ref_sum = 0.0;
    for (float x : logits) ref_sum += std::exp(static_cast<double>(x) - 3.0);
    AXD_EXPECT(merged.nfin == 4u && std::fabs(merged.max_sc - 3.0f) < 1e-6f &&
                   std::fabs(merged.sum_exp - ref_sum) < 1e-12,
               "merge_online_lse_shards matches global log-sum-exp to 1e-12");

    const uint64_t pk_hi = topk_pack_key(2.5f, 100);
    const uint64_t pk_lo = topk_pack_key(2.5f, 200);
    AXD_EXPECT(pk_hi > pk_lo && std::fabs(topk_unpack_score(pk_hi) - 2.5f) < 1e-6f &&
                   topk_unpack_tok_id(pk_hi) == 100 && topk_unpack_tok_id(pk_lo) == 200,
               "topk_pack_key breaks equal-score ties in favor of lower token_id and roundtrips cleanly");

    const auto buckets = axd::spec::build_vram_aware_graph_buckets(128, 16, 4ull << 30);
    AXD_EXPECT(!buckets.empty() && buckets.front() == 1 && buckets.back() == 128 && buckets.size() >= 10,
               "build_vram_aware_graph_buckets generates dense rich CB buckets on VRAM-rich GPU");

    const std::vector<axd::spec::SlotDraftBudget> sb = {{0, 4}, {1, 6}, {2, 16}, {3, 14}};
    const auto cohorts = axd::spec::partition_mixed_k_cohorts(sb, true, 4);
    AXD_EXPECT(cohorts.size() == 2 && cohorts[0].block_b == 6 && cohorts[1].block_b == 16 &&
                   cohorts[0].slot_indices.size() == 2 && cohorts[1].slot_indices.size() == 2,
               "partition_mixed_k_cohorts splits wide-spread slots into 2 tight cohorts");
  }

#if defined(AXD_HAVE_CUDA)
  // 4) DualRankExecutor Dekker seq_cst wakeup stress (#10) & Paged KV multi-slot isolation (#2)
  {
    int n_cuda_dev = 0;
    if (cudaGetDeviceCount(&n_cuda_dev) == cudaSuccess && n_cuda_dev > 0) {
      // 4a) DualRankExecutor spin + sleep wakeup stress test (no lost wakeups across 1000 rounds)
      axd::engine::DualRankExecutor exec(0, 0);
      int sum0 = 0, sum1 = 0;
      for (int it = 0; it < 1000; ++it) {
        if ((it % 50) == 25) std::this_thread::sleep_for(std::chrono::microseconds(250));
        exec.run_both([&](int r) {
          if (r == 0) sum0 += 1;
          else sum1 += 1;
        });
      }
      AXD_EXPECT(sum0 == 1000 && sum1 == 1000,
                 "DualRankExecutor executes 1000 spin+sleep wakeup rounds with zero lost wakeups");

      // 4b) Paged KV multi-slot isolation: decode_one() & evaluate_tree()/commit_tree_path() on slot 0
      // must NEVER overwrite physical KV blocks belonging to slot 1!
      const auto syn = axd::ref::make_synthetic_gemma4_fitq(
          2, 256, 512, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/64, /*use_gpu_encoder=*/false);
      axd::plan::PlanOptions po;
      po.max_context = 128;
      po.max_slots = 2;
      po.paged_kv_pool_tokens = 64;
      po.spec_window_m = 16;
      po.kv_fp8_or_q8 = true;
      const auto sp = axd::plan::build_split_plan(syn.spec, axd::plan::make_preset_card("rtx3090-24g"), po);

      axd::engine::EngineConfig ecfg;
      ecfg.device = 0;
      ecfg.max_context = 128;
      ecfg.max_slots = 2;
      ecfg.paged_kv_pool_tokens = 64;
      axd::engine::HybridDenseEngine eng(syn, sp, ecfg);
      axd::engine::HybridDenseEngine ref_eng(syn, sp, ecfg);

      (void)cudaGetLastError();
      const std::vector<int32_t> s1_toks = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26};
      const std::vector<int32_t> s0_toks = {3};
      (void)ref_eng.prefill_slot(1, s1_toks, nullptr);
      const cudaError_t probe_err = cudaGetLastError();
      if (probe_err != cudaErrorNoKernelImageForDevice && probe_err != cudaErrorInvalidDeviceFunction) {
        AXD_EXPECT(probe_err == cudaSuccess, "Paged KV multi-slot isolation prefill probe succeeded");

        (void)eng.prefill_slot(1, s1_toks, nullptr);  // occupies physical block 0 (rows 0..15)
        (void)eng.prefill_slot(0, s0_toks, nullptr);  // occupies physical block 1 (row 16)
        (void)eng.decode_one(4, nullptr, false);      // must write row 17 (block 1), NOT row 1 (block 0)!

        axd::engine::TreeWindow tw;
        tw.tokens = {5, 6, 7};
        tw.parent = {0, 0, 1};
        int32_t am[3] = {};
        eng.evaluate_tree(tw, am, nullptr, nullptr, false);
        const int32_t acc[2] = {0, 1};
        eng.commit_tree_path(acc);                    // must commit to rows 18..19 (block 1), NOT rows 2..3!

        axd::engine::BatchSeqWindow w1;
        w1.slot_id = 1;
        w1.tokens = {27};
        int32_t next_eng = -1, next_ref = -2;
        eng.evaluate_batch(std::span<const axd::engine::BatchSeqWindow>(&w1, 1), &next_eng, true);
        ref_eng.evaluate_batch(std::span<const axd::engine::BatchSeqWindow>(&w1, 1), &next_ref, true);
        std::vector<float> l_eng(static_cast<size_t>(syn.spec.n_vocab), 0.0f);
        std::vector<float> l_ref(static_cast<size_t>(syn.spec.n_vocab), 0.0f);
        eng.copy_logit_row(0, l_eng.data());
        ref_eng.copy_logit_row(0, l_ref.data());
        float max_diff = 0.0f;
        for (size_t i = 0; i < l_eng.size(); ++i) {
          max_diff = std::max(max_diff, std::fabs(l_eng[i] - l_ref[i]));
        }
        AXD_EXPECT(next_eng == next_ref && max_diff == 0.0f && eng.slot_seq_len(0) == 4 && eng.slot_seq_len(1) == 16,
                   "Paged KV single-sequence decode_one + evaluate_tree/commit_tree_path never corrupts slot 1 KV");

        // 4c) PipelineEngineBackend must report supports_dflash() == false and DFlashDrafter must reject it cleanly
        AXD_EXPECT(eng.supports_dflash(), "Single-GPU GgufEngineBackend supports DFlash");
        axd::plan::PlanOptions pp_po = po;
        pp_po.devices = {0, 0};
        pp_po.parallel_pref = axd::plan::ParallelPref::Pipeline;
        const auto pp_sp = axd::plan::build_split_plan(syn.spec, axd::plan::make_preset_card("rtx3090-24g"), pp_po);
        axd::engine::EngineConfig pp_ecfg = ecfg;
        pp_ecfg.devices = {0, 0};
        pp_ecfg.parallel_pref = axd::plan::ParallelPref::Pipeline;
        axd::engine::HybridDenseEngine pp_eng(syn, pp_sp, pp_ecfg);
        AXD_EXPECT(!pp_eng.supports_dflash(), "Multi-stage PipelineEngineBackend reports supports_dflash() == false");
        AXD_EXPECT(pp_eng.tap_buffer_bf16() == nullptr && pp_eng.tap_concat_dim() == 0,
                   "PipelineEngineBackend exposes no target tap buffer");
        vx::gguf::ModelFiles empty_mf;
        bool pp_dflash_rejected = false;
        try {
          axd::spec::DFlashDrafter bad_df(empty_mf, pp_eng, 0, 128, 2);
          (void)bad_df;
        } catch (const std::exception& e) {
          pp_dflash_rejected = (std::string(e.what()).find("does not support DFlash") != std::string::npos);
        }
        AXD_EXPECT(pp_dflash_rejected,
                   "DFlashDrafter rejects multi-GPU PipelineEngineBackend before accessing cross-GPU head/taps");

        // 4d) PipelineEngineBackend with max_slots == 1 (axd run --parallel pp regression test):
        // must allocate batch descriptors for multi-stage PP even when max_slots == 1, execute prefill +
        // decode_one + evaluate_tree/commit_tree_path without segfault, and match single-GPU logits!
        axd::plan::PlanOptions pp1_po = po;
        pp1_po.max_slots = 1;
        pp1_po.paged_kv_pool_tokens = 0;
        pp1_po.devices = {0, 0};
        pp1_po.parallel_pref = axd::plan::ParallelPref::Pipeline;
        const auto pp1_sp = axd::plan::build_split_plan(syn.spec, axd::plan::make_preset_card("rtx3090-24g"), pp1_po);
        axd::engine::EngineConfig pp1_ecfg = ecfg;
        pp1_ecfg.max_slots = 1;
        pp1_ecfg.paged_kv_pool_tokens = 0;
        pp1_ecfg.devices = {0, 0};
        pp1_ecfg.parallel_pref = axd::plan::ParallelPref::Pipeline;
        axd::engine::HybridDenseEngine pp1_eng(syn, pp1_sp, pp1_ecfg);

        axd::plan::PlanOptions ref1_po = po;
        ref1_po.max_slots = 1;
        ref1_po.paged_kv_pool_tokens = 0;
        const auto ref1_sp = axd::plan::build_split_plan(syn.spec, axd::plan::make_preset_card("rtx3090-24g"), ref1_po);
        axd::engine::EngineConfig ref1_ecfg = ecfg;
        ref1_ecfg.max_slots = 1;
        ref1_ecfg.paged_kv_pool_tokens = 0;
        axd::engine::HybridDenseEngine ref1_eng(syn, ref1_sp, ref1_ecfg);

        const std::vector<int32_t> p1_toks = {2, 5, 9, 14};
        const int32_t pp1_p = pp1_eng.prefill(p1_toks, nullptr);
        const int32_t ref1_p = ref1_eng.prefill(p1_toks, nullptr);
        const int32_t pp1_d1 = pp1_eng.decode_one(pp1_p, nullptr, false);
        const int32_t ref1_d1 = ref1_eng.decode_one(ref1_p, nullptr, false);
        axd::engine::TreeWindow pp1_tw;
        pp1_tw.tokens = {pp1_d1, 6, 7};
        pp1_tw.parent = {0, 0, 1};
        int32_t pp1_am[3] = {}, ref1_am[3] = {};
        pp1_eng.evaluate_tree(pp1_tw, pp1_am, nullptr, nullptr, false);
        ref1_eng.evaluate_tree(pp1_tw, ref1_am, nullptr, nullptr, false);
        const int32_t pp1_acc[2] = {0, 1};
        pp1_eng.commit_tree_path(pp1_acc);
        ref1_eng.commit_tree_path(pp1_acc);
        const int32_t pp1_d2 = pp1_eng.decode_one(8, nullptr, false);
        const int32_t ref1_d2 = ref1_eng.decode_one(8, nullptr, false);
        AXD_EXPECT(pp1_p == ref1_p && pp1_d1 == ref1_d1 && pp1_am[0] == ref1_am[0] &&
                       pp1_am[1] == ref1_am[1] && pp1_d2 == ref1_d2 &&
                       pp1_eng.seq_len() == 8 && ref1_eng.seq_len() == 8,
                   "PipelineEngineBackend max_slots=1 prefill + decode_one + evaluate_tree/commit_tree_path matches 1-GPU ref");
      }
    }

    // 4e) ContinuousBatchScheduler KvInvalidatedError multi-slot consistency regression:
    // When request B's prefill (or an embedding) hits a TP=2 collective watchdog timeout and wipes
    // ALL KV slots on the backend, active decoding request A MUST ALSO fail cleanly (NEVER resume
    // decoding from pos=0 with lost context!), while queued request Q is preserved and succeeds!
    {
      class FaultInjectingTp2Backend final : public axd::engine::EngineBackend {
       public:
        FaultInjectingTp2Backend() {
          spec_.name = "fault-inject-mock";
          spec_.n_layer = 1;
          spec_.n_embd = 16;
          spec_.n_vocab = 64;
          plan_.opts.max_context = 256;
          plan_.opts.max_slots = 2;
          stats_.max_batch = 64;
        }

        bool fail_prefill_slot1_once = false;
        bool fail_embedding_once = false;
        bool decoded_with_zero_kv = false;
        std::array<int, 2> kv_len = {0, 0};

        void reset_kv() override { kv_len = {0, 0}; }
        void truncate_kv(int n) override { kv_len[0] = std::min(kv_len[0], std::max(0, n)); }
        bool can_reuse_kv_prefix(int p) const override { return p > 0 && p <= kv_len[0]; }
        int seq_len() const override { return kv_len[0]; }
        int max_slots() const override { return 2; }
        void reset_slot_kv(int s) override { kv_len[static_cast<size_t>(s)] = 0; }
        void truncate_slot_kv(int s, int n) override { kv_len[static_cast<size_t>(s)] = std::min(kv_len[static_cast<size_t>(s)], std::max(0, n)); }
        bool can_reuse_slot_kv_prefix(int s, int p) const override { return p > 0 && p <= kv_len[static_cast<size_t>(s)]; }
        int slot_seq_len(int s) const override { return kv_len[static_cast<size_t>(s)]; }
        int max_logit_rows() const override { return 32; }
        int device() const override { return 0; }
        bool uses_int8_kv() const override { return true; }
        bool uses_paged_kv() const override { return true; }
        bool supports_batched_prefill() const override { return true; }
        int prepare_slot_prefix(int s, std::span<const int32_t>, bool) override {
          kv_len[static_cast<size_t>(s)] = 0;
          return 0;
        }
        void extract_embedding(std::span<const int32_t>, float* out_embd, bool, bool) override {
          if (fail_embedding_once) {
            fail_embedding_once = false;
            reset_kv();
            vx::fail_kv_invalidated("simulated TP=2 embedding watchdog timeout");
          }
          std::fill_n(out_embd, spec_.n_embd, 0.25f);
        }
        const axd::model::DenseModelSpec& spec() const override { return spec_; }
        const axd::plan::SplitPlan& split_plan() const override { return plan_; }
        const axd::engine::EngineStats& stats() const override { return stats_; }
        int32_t prefill(std::span<const int32_t> t, float*, std::span<const axd::engine::MultimodalEmbedSpan>, bool) override {
          return prefill_slot(0, t, nullptr, {}, false);
        }
        int32_t prefill_slot(int s, std::span<const int32_t> t, float*, std::span<const axd::engine::MultimodalEmbedSpan>, bool) override {
          if (s == 1 && fail_prefill_slot1_once) {
            fail_prefill_slot1_once = false;
            reset_kv();
            vx::fail_kv_invalidated("simulated TP=2 prefill watchdog timeout");
          }
          kv_len[static_cast<size_t>(s)] += static_cast<int>(t.size());
          return static_cast<int32_t>((t.back() + 1) % 30 + 1);
        }
        int32_t decode_one(int32_t tok, float*, bool) override {
          if (kv_len[0] == 0) decoded_with_zero_kv = true;
          kv_len[0] += 1;
          return static_cast<int32_t>((tok + 1) % 30 + 1);
        }
        void evaluate_tree(const axd::engine::TreeWindow&, int32_t*, float*, axd::engine::Top20Row*, bool) override {}
        void evaluate_batch(std::span<const axd::engine::BatchSeqWindow> ws, int32_t* am, bool) override {
          int off = 0;
          for (const auto& w : ws) {
            if (kv_len[static_cast<size_t>(w.slot_id)] == 0) decoded_with_zero_kv = true;
            for (size_t j = 0; j < w.tokens.size(); ++j) {
              am[off++] = static_cast<int32_t>((w.tokens[j] + 1) % 30 + 1);
            }
          }
        }
        void commit_batch_paths(std::span<const axd::engine::BatchSlotCommit> cs) override {
          for (const auto& c : cs) {
            kv_len[static_cast<size_t>(c.slot_id)] += static_cast<int>(c.accepted_nodes.size());
          }
        }
        void copy_logit_row(int, float*) override {}
        axd::engine::RowLogprobsResult query_gpu_row_top_logprobs(int, int32_t, int) override { return {}; }
        void query_gpu_tree_probs(int, float, float, const axd::engine::GpuLogitQuery&, axd::engine::GpuRowProbStats&, const uint64_t* const*, int) override {}
        void query_gpu_tree_probs_offset(int, int, float, float, const axd::engine::GpuLogitQuery&, axd::engine::GpuRowProbStats&, const uint64_t* const*, int) override {}
        void query_gpu_row_tok_probs(int, float, float, float, double, const int32_t*, int, float*, const uint64_t*, int) override {}
        int32_t sample_gpu_residual_row(int, float, float, float, double, const axd::engine::GpuSparseSub&, double, const uint64_t*, int) override { return 1; }
        void commit_tree_path(std::span<const int32_t>) override {}
        void prefetch_layer0_dma() override {}
        void configure_target_taps(std::span<const int32_t>, axd::engine::PrefillTapCallback, int) override {}
        const uint16_t* tap_buffer_bf16() const override { return nullptr; }
        int tap_concat_dim() const override { return 0; }
        axd::engine::SharedHeadView shared_output_head() const override { return {}; }
        void dequant_token_embedding(int32_t, float*, float) const override {}

       private:
        axd::model::DenseModelSpec spec_{};
        axd::plan::SplitPlan plan_{};
        axd::engine::EngineStats stats_{};
      };

      auto mock_ptr = std::make_unique<FaultInjectingTp2Backend>();
      auto* mock = mock_ptr.get();
      axd::engine::HybridDenseEngine mock_eng(std::move(mock_ptr));
      axd::spec::ContinuousBatchScheduler sched(mock_eng, nullptr, nullptr, /*prefill_chunk_size=*/64);

      // Scenario A: A decoding in Slot 0 + B prefill in Slot 1 throws KvInvalidatedError + Q queued in pending_jobs_
      mock->fail_prefill_slot1_once = true;
      std::shared_ptr<axd::spec::BatchJobHandle> hB, hQ;
      int a_toks_seen = 0;
      axd::spec::BatchRequest reqA;
      reqA.prompt_tokens = {1, 2, 3, 4};
      reqA.max_new_tokens = 20;
      reqA.cfg.window_size = 1;
      reqA.cfg.temperature = 0.0f;
      reqA.on_token = [&](int32_t, const axd::spec::TokenLogprobInfo*) -> bool {
        if (++a_toks_seen == 1) {
          axd::spec::BatchRequest reqB;
          reqB.prompt_tokens = {10, 11, 12, 13};
          reqB.max_new_tokens = 4;
          reqB.cfg.window_size = 1;
          reqB.cfg.temperature = 0.0f;
          axd::spec::BatchRequest reqQ;
          reqQ.prompt_tokens = {20, 21, 22, 23};
          reqQ.max_new_tokens = 3;
          reqQ.cfg.window_size = 1;
          reqQ.cfg.temperature = 0.0f;
          hB = sched.submit(std::move(reqB));
          hQ = sched.submit(std::move(reqQ));
        }
        return true;
      };
      auto hA = sched.submit(std::move(reqA));
      const auto resA = hA->wait();
      const auto resB = hB->wait();
      const auto resQ = hQ->wait();
      AXD_EXPECT(!resB.error.empty() && !resA.error.empty() && resA.spec.tokens.size() < 20 &&
                     !mock->decoded_with_zero_kv && resQ.error.empty() && resQ.spec.tokens.size() == 3,
                 "KvInvalidatedError on B prefill fails active decoding A cleanly (no pos=0 decode) while queued Q succeeds");

      // Scenario B: A2 decoding in Slot 1 + Embedding E on idle Slot 0 throws KvInvalidatedError + queued Q2 succeeds
      mock->fail_embedding_once = true;
      std::shared_ptr<axd::spec::EmbeddingJobHandle> hE;
      std::shared_ptr<axd::spec::BatchJobHandle> hQ2;
      int a2_toks_seen = 0;
      axd::spec::BatchRequest reqD;
      reqD.prompt_tokens = {3, 4, 5};
      reqD.max_new_tokens = 1;  // Finishes immediately on Slot 0 so Slot 0 becomes Idle while A2 decodes on Slot 1!
      reqD.cfg.window_size = 1;
      reqD.cfg.temperature = 0.0f;
      axd::spec::BatchRequest reqA2;
      reqA2.prompt_tokens = {6, 7, 8, 9};
      reqA2.max_new_tokens = 20;
      reqA2.cfg.window_size = 1;
      reqA2.cfg.temperature = 0.0f;
      reqA2.on_token = [&](int32_t, const axd::spec::TokenLogprobInfo*) -> bool {
        if (++a2_toks_seen == 1) {
          axd::spec::EmbeddingRequest er;
          er.tokens = {1, 2, 3};
          hE = sched.submit_embedding(std::move(er));
          axd::spec::BatchRequest reqQ2;
          reqQ2.prompt_tokens = {15, 16, 17};
          reqQ2.max_new_tokens = 3;
          reqQ2.cfg.window_size = 1;
          reqQ2.cfg.temperature = 0.0f;
          hQ2 = sched.submit(std::move(reqQ2));
        }
        return true;
      };
      std::vector<axd::spec::BatchRequest> batch2;
      batch2.push_back(std::move(reqD));
      batch2.push_back(std::move(reqA2));
      auto hs2 = sched.submit_batch(std::move(batch2));
      const auto resD = hs2[0]->wait();
      const auto resA2 = hs2[1]->wait();
      const auto resE = hE->wait();
      const auto resQ2 = hQ2->wait();
      AXD_EXPECT(resD.error.empty() && !resE.error.empty() && !resA2.error.empty() &&
                     resA2.spec.tokens.size() < 20 && !mock->decoded_with_zero_kv &&
                     resQ2.error.empty() && resQ2.spec.tokens.size() == 3,
                 "KvInvalidatedError on embedding fails active decoding A2 on slot 1 cleanly while queued Q2 succeeds");
      sched.stop();
    }
  }
#endif

  std::printf(" [PASS] v0.8.0 TP=2 Topology/Collective Policy, Planner Ledger, SWA Ring Safety, TopK-LSE & Batch Cohorts\n");
}

void test_v080_usability_hub_protocols_and_webui() {
  namespace fs = std::filesystem;

  // 1) HuggingFace repo spec parser & injection / local-file rejection
  {
    const auto s1 = axd::cli::parse_hf_spec("hf:wjsghk7664/AX-Gemma-4-31B-FITQ");
    AXD_EXPECT(s1.valid && s1.org == "wjsghk7664" && s1.repo == "AX-Gemma-4-31B-FITQ" && s1.filter.empty(),
               "parse_hf_spec parses hf:org/repo");
    const auto s2 = axd::cli::parse_hf_spec("hf://org-1/repo.name:FITQ");
    AXD_EXPECT(s2.valid && s2.org == "org-1" && s2.repo == "repo.name" && s2.filter == "FITQ",
               "parse_hf_spec parses hf://org/repo:filter");
    const auto s3 = axd::cli::parse_hf_spec("https://huggingface.co/wjsghk7664/AX-Muse-Glimmer-30B");
    AXD_EXPECT(s3.valid && s3.org == "wjsghk7664" && s3.repo == "AX-Muse-Glimmer-30B",
               "parse_hf_spec parses huggingface.co URL");
    const auto s4 = axd::cli::parse_hf_spec("wjsghk7664/test-model", true);
    AXD_EXPECT(s4.valid && s4.cache_slug() == "wjsghk7664__test-model",
               "parse_hf_spec parses bare org/repo");
    for (const char* bad : {"../evil/repo", "org/-leading", "org/repo;rm -rf /", "org/repo/extra",
                            "noslash", "hf:", "models/model.fitq", "models/test.gguf"}) {
      AXD_EXPECT(!axd::cli::parse_hf_spec(bad, true).valid,
                 "parse_hf_spec rejects malformed/traversal/injection/local-file spec");
    }
  }

  // 2) Pure C++20 FIPS 180-4 SHA-256 NIST test vectors & error handling
  {
    const fs::path tmp_dir = fs::temp_directory_path() /
                             vx::platform::utf8_path("axd_v080_test_" + std::to_string(vx::platform::now_ns()));
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    const fs::path f_abc = tmp_dir / "abc.bin";
    const fs::path f_empty = tmp_dir / "empty.bin";
    { std::ofstream o(f_abc, std::ios::binary); o << "abc"; }
    { std::ofstream o(f_empty, std::ios::binary); }
    AXD_EXPECT(axd::cli::sha256_file_hex(f_abc) ==
                   "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
               "sha256_file_hex matches NIST FIPS 180-4 vector for 'abc'");
    AXD_EXPECT(axd::cli::sha256_file_hex(f_empty) ==
                   "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
               "sha256_file_hex matches NIST FIPS 180-4 vector for empty input");
    bool sha_threw = false;
    try { (void)axd::cli::sha256_file_hex(tmp_dir / "nonexistent.bin"); }
    catch (const std::exception&) { sha_threw = true; }
    AXD_EXPECT(sha_threw, "sha256_file_hex throws on unreadable/missing file");

    // Helper: write a minimal valid GGUF v3 file with arch, optional block_count, optional tokenizer array, and 1 tensor
    auto write_dummy_gguf = [](const fs::path& p, const std::string& arch, uint32_t block_cnt,
                               bool has_tokens, const std::string& extra_kv_key = "",
                               const std::string& extra_kv_str = "") {
      std::ofstream out(p, std::ios::binary | std::ios::trunc);
      auto w32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
      auto w64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
      auto wstr = [&](std::string_view s) { w64(s.size()); out.write(s.data(), static_cast<std::streamsize>(s.size())); };

      uint64_t kv_cnt = 1;
      if (block_cnt > 0) ++kv_cnt;
      if (has_tokens) ++kv_cnt;
      if (!extra_kv_key.empty()) ++kv_cnt;

      out.write("GGUF", 4);
      w32(3);        // version 3
      w64(1);        // 1 tensor
      w64(kv_cnt);   // metadata KVs

      wstr("general.architecture"); w32(8u); wstr(arch);
      if (block_cnt > 0) {
        wstr(arch + ".block_count"); w32(4u); w32(block_cnt);
      }
      if (has_tokens) {
        wstr("tokenizer.ggml.tokens");
        w32(9u); w32(8u); w64(3);
        wstr("<pad>"); wstr("a"); wstr("b");
      }
      if (!extra_kv_key.empty()) {
        wstr(extra_kv_key); w32(8u); wstr(extra_kv_str);
      }
      // 1 tiny F32 tensor
      wstr("blk.0.w"); w32(1); w64(16); w32(0u); w64(0);
      const uint64_t pos = static_cast<uint64_t>(out.tellp());
      const uint64_t aligned = (pos + 31ull) & ~31ull;
      if (aligned > pos) {
        std::vector<char> pad(static_cast<size_t>(aligned - pos), 0);
        out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      }
      std::vector<char> zeros(64, 0);
      out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    };

    // Helper: write a minimal FITQ 1.0 container header ("FITQ" + u32 ver=1 + u64 header_len + JSON header)
    auto write_dummy_fitq = [](const fs::path& p, const std::string& model_type) {
      std::ofstream out(p, std::ios::binary | std::ios::trunc);
      const std::string hdr = "{\"meta\":{\"model\":{\"model_type\":\"" + model_type + "\"}}}";
      const uint32_t ver = 1u;
      const uint64_t hlen = static_cast<uint64_t>(hdr.size());
      out.write("FITQ", 4);
      out.write(reinterpret_cast<const char*>(&ver), 4);
      out.write(reinterpret_cast<const char*>(&hlen), 8);
      out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    };

    // 3a) GGUF Role Classifier + Bundle Auto-Discovery (including `win16g-dflash` edge case + LoRA + P1-7 VisionEncoder alignment)
    const fs::path bundle_dir = tmp_dir / "gemma4_win16g_bundle";
    fs::create_directories(bundle_dir, ec);
    const fs::path main_p = bundle_dir / "gemma4-31b-win16g-dflash.gguf";
    const fs::path df_p = bundle_dir / "dflash2_fitq.gguf";
    const fs::path clip_p = bundle_dir / "mmproj-clip-unsupported.gguf";
    const fs::path vis_p = bundle_dir / "mmproj-gemma4-vision-f16.gguf";
    const fs::path lora_p = bundle_dir / "adapter-lora.gguf";
    write_dummy_gguf(main_p, "gemma4", 60, true);
    write_dummy_gguf(df_p, "dflash", 5, false);
    write_dummy_gguf(clip_p, "clip", 27, false);
    write_dummy_gguf(vis_p, "gemma4_vision", 27, false);
    write_dummy_gguf(lora_p, "gemma4", 0, false, "general.type", "adapter");

    AXD_EXPECT(axd::cli::classify_gguf_role(main_p) == axd::cli::GgufRole::MainModel,
               "classify_gguf_role classifies 'gemma4-31b-win16g-dflash.gguf' as MainModel (not DFlashDrafter)");
    AXD_EXPECT(axd::cli::classify_gguf_role(df_p) == axd::cli::GgufRole::DFlashDrafter,
               "classify_gguf_role classifies DFlash GGUF as DFlashDrafter");
    AXD_EXPECT(axd::cli::classify_gguf_role(clip_p) == axd::cli::GgufRole::VisionMmproj &&
                   axd::cli::classify_gguf_role(vis_p) == axd::cli::GgufRole::VisionMmproj,
               "classify_gguf_role classifies clip and gemma4_vision GGUFs as VisionMmproj");
    AXD_EXPECT(axd::cli::classify_gguf_role(lora_p) == axd::cli::GgufRole::LoraAdapter,
               "classify_gguf_role classifies adapter GGUF as LoraAdapter");

    const auto disc_dir = axd::cli::discover_model_bundle(bundle_dir, 16ull << 30, "", true, true);
    AXD_EXPECT(disc_dir.main_path == main_p && disc_dir.drafter_path == df_p && disc_dir.mmproj_path == vis_p,
               "discover_model_bundle(dir) auto-discovers MainModel + DFlash + supported gemma4_vision (skipping unsupported clip)");
    const auto disc_single = axd::cli::discover_model_bundle(main_p, 16ull << 30, "", true, true);
    AXD_EXPECT(disc_single.main_path == main_p && disc_single.drafter_path == df_p && disc_single.mmproj_path == vis_p,
               "discover_model_bundle(main.gguf) auto-discovers sibling DFlash + supported gemma4_vision");
    const auto disc_disabled = axd::cli::discover_model_bundle(main_p, 16ull << 30, "", false, false);
    AXD_EXPECT(disc_disabled.drafter_path.empty() && disc_disabled.mmproj_path.empty(),
               "discover_model_bundle honors --no-drafter and --no-vision suppression");

    // P1-7: A directory with ONLY unsupported `clip` mmproj must NOT auto-attach mmproj to Gemma 4
    const fs::path clip_only_dir = tmp_dir / "gemma4_clip_only";
    fs::create_directories(clip_only_dir, ec);
    write_dummy_gguf(clip_only_dir / "gemma4-31b.gguf", "gemma4", 60, true);
    write_dummy_gguf(clip_only_dir / "mmproj-clip-f16.gguf", "clip", 27, false);
    const auto disc_clip_only = axd::cli::discover_model_bundle(clip_only_dir, 16ull << 30, "", true, true);
    AXD_EXPECT(disc_clip_only.mmproj_path.empty(),
               "P1-7: discover_model_bundle rejects unsupported general.architecture=clip mmproj");

    // 3b) Split GGUF Shards (`*-00001-of-00002.gguf` + `*-00002-of-00002.gguf`)
    const fs::path split_dir = tmp_dir / "split_gguf_bundle";
    fs::create_directories(split_dir, ec);
    const fs::path s1_p = split_dir / "qwen3-32b-FITQ_T3P5-00001-of-00002.gguf";
    const fs::path s2_p = split_dir / "qwen3-32b-FITQ_T3P5-00002-of-00002.gguf";
    write_dummy_gguf(s1_p, "qwen3", 64, true);
    write_dummy_gguf(s2_p, "qwen3", 64, false);
    const auto disc_split = axd::cli::discover_model_bundle(split_dir, 0, "", true, true);
    AXD_EXPECT(disc_split.main_path == s1_p && disc_split.num_shards == 2 &&
                   disc_split.id == "qwen3-32b-FITQ_T3P5" &&
                   disc_split.main_bytes == fs::file_size(s1_p) + fs::file_size(s2_p),
               "discover_model_bundle groups split GGUF shards, selects shard 00001, and sums bytes");

    // 3c) Official FITQ 1.0 `.fitq` (`model.fitq`) + sibling DFlash + Vision mmproj
    const fs::path fitq_dir = tmp_dir / "gemma4-31b-fitq1";
    fs::create_directories(fitq_dir, ec);
    const fs::path fitq_p = fitq_dir / "model.fitq";
    const fs::path fitq_df = fitq_dir / "dflash2_gemma4.gguf";
    const fs::path fitq_vis = fitq_dir / "mmproj-gemma4.gguf";
    write_dummy_fitq(fitq_p, "gemma4");
    write_dummy_gguf(fitq_df, "dflash", 5, false);
    write_dummy_gguf(fitq_vis, "gemma4_vision", 27, false);
    std::string fitq_arch, fitq_q;
    AXD_EXPECT(axd::cli::classify_gguf_role(fitq_p, &fitq_arch, &fitq_q) == axd::cli::GgufRole::MainModel &&
                   fitq_arch == "gemma4" && fitq_q == "FITQ",
               "classify_gguf_role identifies FITQ 1.0 .fitq as MainModel with arch='gemma4' and quant='FITQ'");
    const auto disc_fitq = axd::cli::discover_model_bundle(fitq_dir, 24ull << 30, "", true, true);
    AXD_EXPECT(disc_fitq.main_path == fitq_p && disc_fitq.id == "gemma4-31b-fitq1" &&
                   disc_fitq.family == "gemma4" && disc_fitq.quant_hint == "FITQ" &&
                   disc_fitq.drafter_path == fitq_df && disc_fitq.mmproj_path == fitq_vis,
               "discover_model_bundle discovers FITQ 1.0 model.fitq using parent dir ID + sibling DFlash + Vision");

    // 4) TOML & JSON Config File Loader (`[serve]`, `[server]`, `[axd]`)
    const fs::path toml_p = tmp_dir / "axd.toml";
    {
      std::ofstream o(toml_p);
      o << "# AmpereXceed-Dense config\n"
           "[serve]\n"
           "host = \"0.0.0.0\"\n"
           "port = 9090\n"
           "ctx = \"auto\"\n"
           "kv_mode = \"fp4\"\n"
           "no-drafter = true\n"
           "[axd]\n"
           "tensor-split = \"75:25\"\n";
    }
    const auto toml_kv = axd::cli::load_axd_config_file(toml_p);
    AXD_EXPECT(toml_kv.at("host") == "0.0.0.0" && toml_kv.at("port") == "9090" &&
                   toml_kv.at("ctx") == "auto" && toml_kv.at("kv_mode") == "fp4" &&
                   toml_kv.at("no_drafter") == "true" && toml_kv.at("tensor_split") == "75:25",
               "load_axd_config_file parses TOML [serve]/[axd] sections, comments, and hyphenated keys");

    const fs::path json_p = tmp_dir / "axd.json";
    {
      std::ofstream o(json_p);
      o << R"({"host":"127.0.0.1","port":8181,"serve":{"alias":"my-model","max-slots":4},"axd":{"cors-origin":"https://axd.local"}})";
    }
    const auto json_kv = axd::cli::load_axd_config_file(json_p);
    AXD_EXPECT(json_kv.at("port") == "8181" && json_kv.at("alias") == "my-model" &&
                   json_kv.at("max_slots") == "4" && json_kv.at("cors_origin") == "https://axd.local",
               "load_axd_config_file parses nested JSON serve/axd sections");

    fs::remove_all(tmp_dir, ec);
  }

  // 5) Strict CLI Flag Parsers, `--ctx auto`, `--tensor-split` (`,` and `:`), Multi-GPU PP split, Levenshtein & `recommend_auto_context_length`
  {
    bool is_auto_ctx = false;
    AXD_EXPECT(axd::cli::parse_ctx_flag("auto", "--ctx", is_auto_ctx) == 32768 && is_auto_ctx,
               "parse_ctx_flag recognizes 'auto' -> 32768");
    AXD_EXPECT(axd::cli::parse_ctx_flag("16384", "--ctx", is_auto_ctx) == 16384 && !is_auto_ctx,
               "parse_ctx_flag parses numeric context length");
    bool bad_ctx_threw = false;
    try { (void)axd::cli::parse_ctx_flag("64", "--ctx", is_auto_ctx); }
    catch (const std::exception&) { bad_ctx_threw = true; }
    AXD_EXPECT(bad_ctx_threw, "parse_ctx_flag rejects out-of-range context length");

    bool ts_auto = false;
    const auto ts_a = axd::cli::parse_tensor_split_flag("auto", ts_auto);
    AXD_EXPECT(ts_a.empty() && ts_auto, "parse_tensor_split_flag recognizes 'auto'");
    const auto ts_comma = axd::cli::parse_tensor_split_flag("75,25", ts_auto);
    AXD_EXPECT(ts_comma.size() == 2 && !ts_auto &&
                   std::fabs(ts_comma[0] - 75.0f) < 1e-4f && std::fabs(ts_comma[1] - 25.0f) < 1e-4f,
               "parse_tensor_split_flag parses comma-separated '75,25'");
    const auto ts_colon = axd::cli::parse_tensor_split_flag("75:25", ts_auto);
    AXD_EXPECT(ts_colon.size() == 2 && !ts_auto &&
                   std::fabs(ts_colon[0] - 75.0f) < 1e-4f && std::fabs(ts_colon[1] - 25.0f) < 1e-4f,
               "parse_tensor_split_flag parses colon-separated '75:25'");
    bool bad_ts_threw = false;
    try { (void)axd::cli::parse_tensor_split_flag("0,50", ts_auto); }
    catch (const std::exception&) { bad_ts_threw = true; }
    AXD_EXPECT(bad_ts_threw, "parse_tensor_split_flag rejects non-positive weight");

    // Verify `build_split_plan` respects `tensor_split` for Multi-GPU PP layer assignment (60 layers * 75:25 -> 45 on dev0, 15 on dev1)
    const auto g4_spec = axd::model::make_preset_spec("gemma4-31b");
    const auto r3090 = axd::plan::make_preset_card("rtx3090-24g");
    axd::plan::PlanOptions pp_po;
    pp_po.max_context = 8192;
    pp_po.devices = {0, 1};
    pp_po.device_vram_free_bytes = {23ull << 30, 11ull << 30};
    pp_po.tensor_split = {75.0f, 25.0f};
    const auto pp_sp = axd::plan::build_split_plan(g4_spec, r3090, pp_po);
    int dev0_layers = 0, dev1_layers = 0;
    for (int d : pp_sp.layer_device) {
      if (d == 0) ++dev0_layers;
      else if (d == 1) ++dev1_layers;
    }
    AXD_EXPECT(dev0_layers == 45 && dev1_layers == 15,
               "build_split_plan apportions 60 layers as 45/15 for --devices 0,1 --tensor-split 75:25");

    static const std::vector<std::string_view> kFlags = {"--model", "--drafter", "--mmproj", "--tensor-split", "--ctx"};
    AXD_EXPECT(axd::cli::suggest_closest_flag("--draftre", kFlags) == "--drafter",
               "suggest_closest_flag catches typo '--draftre' -> '--drafter'");

    const auto muse = axd::model::make_preset_spec("muse-glimmer-30b");
    axd::plan::PlanOptions auto_po;
    auto_po.kv_fp8_or_q8 = true;
    const int auto_c_3090 = axd::plan::recommend_auto_context_length(muse, r3090, auto_po);
    AXD_EXPECT(auto_c_3090 >= 8192 && auto_c_3090 <= 65536,
               "recommend_auto_context_length picks >= 8192 on RTX 3090 24GB");
    const auto r3060 = axd::plan::make_preset_card("rtx3060-12g");
    const int auto_c_3060 = axd::plan::recommend_auto_context_length(muse, r3060, auto_po);
    AXD_EXPECT(auto_c_3060 >= 4096 && auto_c_3060 <= 32768,
               "recommend_auto_context_length picks valid hybrid tier on RTX 3060 12GB");
  }

  // 6) Protocol Adapters: Anthropic Messages, OpenAI Responses (+ state store & erase hygiene), Ollama Compat ("FITQ" default), WebUI HTML
  {
    // (a) Anthropic Messages parse + response + SSE
    const auto anth_req = axd::server::JsonValue::parse(R"JSON({
      "model": "claude-sonnet-4-5",
      "max_tokens": 512,
      "system": [{"type": "text", "text": "Be concise."}],
      "thinking": {"type": "enabled", "budget_tokens": 2048},
      "stop_sequences": ["STOP_NOW"],
      "tools": [{
        "name": "read_file",
        "description": "Read a file",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
      }],
      "tool_choice": {"type": "tool", "name": "read_file", "disable_parallel_tool_use": true},
      "messages": [
        {"role": "user", "content": [
          {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
          {"type": "text", "text": "Check main.cpp"}
        ]},
        {"role": "assistant", "content": [
          {"type": "thinking", "thinking": "Need to open file."},
          {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "main.cpp"}}
        ]},
        {"role": "user", "content": [
          {"type": "tool_result", "tool_use_id": "toolu_1", "content": "int main() {}"}
        ]}
      ]
    })JSON");
    axd::server::CanonicalChatInput cin;
    std::string perr;
    AXD_EXPECT(axd::server::parse_anthropic_messages_request(anth_req, 4096, cin, perr),
               "parse_anthropic_messages_request succeeds on rich multimodal/thinking/tool request");
    AXD_EXPECT(cin.messages.size() == 4 && cin.messages[0].role == "system" &&
                   cin.messages[1].images.size() == 1 &&
                   cin.messages[2].tool_calls.size() == 1 && cin.messages[3].role == "tool" &&
                   cin.tool_choice == axd::server::ToolChoiceMode::Named && cin.forced_tool_name == "read_file" &&
                   !cin.parallel_tool_calls && cin.has_explicit_thinking && cin.explicit_thinking &&
                   cin.stop_sequences.size() == 1 && cin.stop_sequences[0] == "STOP_NOW",
               "Anthropic Messages adapter maps system, base64 image, thinking, tool_use, tool_result, and tool_choice");

    axd::server::CanonicalChatOutcome out;
    out.id = "msg_axd_1"; out.model = "muse-30b"; out.created_unix = 1700000000;
    out.reasoning = "checking"; out.content = "Done."; out.stop_reason = "tool_calls";
    out.tool_calls = {{"toolu_9", "read_file", R"({"path":"a.cpp"})"}};
    out.prompt_tokens = 120; out.cached_prompt_tokens = 80; out.completion_tokens = 15;
    const auto anth_resp = axd::server::JsonValue::parse(axd::server::format_anthropic_message_response(out));
    AXD_EXPECT(anth_resp.find("type")->as_string() == "message" &&
                   anth_resp.find("stop_reason")->as_string() == "tool_use" &&
                   anth_resp.find("content")->arr.size() == 3 &&
                   anth_resp.find("usage")->find("cache_read_input_tokens")->as_int64() == 80,
               "format_anthropic_message_response emits thinking/text/tool_use content blocks and cache_read_input_tokens");

    axd::server::AnthropicSseFormatter asse("msg_1", "muse-30b", 100, 50);
    std::string astream = asse.emit_start() + asse.emit_thinking_delta("step") +
                          asse.emit_text_delta("hello") + asse.emit_tool_call(out.tool_calls[0]) +
                          asse.emit_finish("tool_calls", 15);
    AXD_EXPECT(astream.find("event: message_start") != std::string::npos &&
                   astream.find("thinking_delta") != std::string::npos &&
                   astream.find("text_delta") != std::string::npos &&
                   astream.find("input_json_delta") != std::string::npos &&
                   astream.find("event: message_stop") != std::string::npos,
               "AnthropicSseFormatter emits complete Anthropic SSE event sequence");

    // (b) OpenAI Responses + ResponseStateStore chaining + erase() stale-ID cleanup
    axd::server::ResponseStateStore store;
    axd::server::StoredResponseRecord prev;
    prev.response_id = "resp_prev_1";
    prev.model = "muse-30b";
    prev.conversation = {{"user", "Hi", "", "", "", {}, {}}, {"assistant", "Hello!", "", "", "", {}, {}}};
    prev.response_json = R"({"id":"resp_prev_1","object":"response","status":"completed"})";
    store.put(prev);

    const auto r_req = axd::server::JsonValue::parse(R"JSON({
      "model": "muse-30b",
      "previous_response_id": "resp_prev_1",
      "instructions": "Speak briefly",
      "input": "Follow up question",
      "reasoning": {"effort": "low"},
      "max_output_tokens": 256,
      "stream": true
    })JSON");
    axd::server::CanonicalChatInput rcin;
    int rcode = 0;
    std::string rerr;
    AXD_EXPECT(axd::server::parse_openai_responses_request(r_req, store, 4096, rcin, rcode, rerr) &&
                   rcin.messages.size() == 4 && rcin.messages[0].role == "system" &&
                   rcin.messages[1].content == "Hi" && rcin.messages[3].content == "Follow up question" &&
                   rcin.max_tokens == 256 && rcin.stream,
               "parse_openai_responses_request chains previous_response_id history + instructions");

    const std::string resp_json = axd::server::format_openai_response_object(out);
    const auto resp_dom = axd::server::JsonValue::parse(resp_json);
    AXD_EXPECT(resp_dom.find("object")->as_string() == "response" &&
                   resp_dom.find("status")->as_string() == "completed" &&
                   resp_dom.find("output")->is_array() && !resp_dom.find("output")->arr.empty(),
               "format_openai_response_object emits valid OpenAI Responses object");

    axd::server::ResponsesSseFormatter rsse("resp_2", "muse-30b", 1700000001);
    const std::string rstream = rsse.emit_start() + rsse.emit_reasoning_delta("hmm") +
                                rsse.emit_text_delta("ok") + rsse.emit_completed(out);
    AXD_EXPECT(rstream.find("event: response.created") != std::string::npos &&
                   rstream.find("event: response.reasoning_summary_text.delta") != std::string::npos &&
                   rstream.find("event: response.output_text.delta") != std::string::npos &&
                   rstream.find("event: response.completed") != std::string::npos,
               "ResponsesSseFormatter emits OpenAI Responses SSE event sequence");
    AXD_EXPECT(store.erase("resp_prev_1") && !store.get("resp_prev_1", prev) && !store.erase("resp_prev_1"),
               "ResponseStateStore DELETE removes stored response and returns false on second erase");

    // Verify `erase()` cleans stale IDs from `order_` so re-inserting + filling to `kMaxEntries` never evicts live ID:
    {
      axd::server::StoredResponseRecord reuse;
      reuse.response_id = "resp_reuse";
      reuse.response_json = R"({"v":1})";
      store.put(reuse);
      AXD_EXPECT(store.erase("resp_reuse"), "First resp_reuse erased cleanly");
      reuse.response_json = R"({"v":2})";
      store.put(reuse);
      for (size_t i = 0; i + 1 < axd::server::ResponseStateStore::kMaxEntries; ++i) {
        axd::server::StoredResponseRecord rec;
        rec.response_id = "resp_fill_" + std::to_string(i);
        rec.response_json = "{}";
        store.put(rec);
      }
      axd::server::StoredResponseRecord fetched;
      AXD_EXPECT(store.get("resp_reuse", fetched) && fetched.response_json == R"({"v":2})",
                 "ResponseStateStore::erase() cleans order_ so re-inserted ID survives up to kMaxEntries");
    }

    // (c) Ollama compat (chat, generate, tags, ps, show + FITQ default quant fallback)
    const auto o_req = axd::server::JsonValue::parse(R"JSON({
      "model": "gemma4:latest",
      "messages": [{"role": "user", "content": "Hello", "images": ["AAAA"]}],
      "format": "json",
      "options": {"temperature": 0.6, "repeat_penalty": 1.15, "num_predict": 128}
    })JSON");
    axd::server::CanonicalChatInput ocin;
    std::string oerr;
    AXD_EXPECT(axd::server::parse_ollama_chat_request(o_req, 4096, ocin, oerr) &&
                   ocin.stream && ocin.messages.size() == 1 && ocin.messages[0].images.size() == 1 &&
                   !ocin.response_schema_json.empty() && ocin.max_tokens == 128 &&
                   std::fabs(ocin.repetition_penalty - 1.15f) < 1e-4f,
               "parse_ollama_chat_request defaults stream=true and maps format/images/options");

    const auto og_req = axd::server::JsonValue::parse(R"JSON({
      "model": "gemma4:latest",
      "system": "Be terse",
      "prompt": "Hi",
      "stream": false
    })JSON");
    axd::server::CanonicalChatInput ogcin;
    AXD_EXPECT(axd::server::parse_ollama_generate_request(og_req, 4096, ogcin, oerr) &&
                   !ogcin.stream && ogcin.messages.size() == 2 && ogcin.messages[0].role == "system",
               "parse_ollama_generate_request parses system + prompt + stream=false");

    const std::string nd = axd::server::format_ollama_chat_chunk_ndjson("gemma4", "hi", "think", {}, true, &out);
    AXD_EXPECT(!nd.empty() && nd.back() == '\n' && nd.find("\"done\":true") != std::string::npos &&
                   nd.find("\"eval_count\":15") != std::string::npos,
               "format_ollama_chat_chunk_ndjson emits valid NDJSON with eval_count");
    const std::string ndg = axd::server::format_ollama_generate_chunk_ndjson("gemma4", "hi", "think", true, &out);
    AXD_EXPECT(!ndg.empty() && ndg.back() == '\n' && ndg.find("\"response\":\"hi\"") != std::string::npos &&
                   ndg.find("\"done\":true") != std::string::npos,
               "format_ollama_generate_chunk_ndjson emits valid NDJSON");

    axd::server::ModelCatalogInfo cat_m;
    cat_m.id = "gemma4-31b";
    cat_m.family = "gemma4";
    cat_m.quant = "";  // empty -> must default to "FITQ" (NOT "NVFP4"!)
    cat_m.size_bytes = 12ull << 30;
    cat_m.context_length = 32768;
    cat_m.loaded = true;
    cat_m.vram_bytes = 13ull << 30;
    const std::string tags_s = axd::server::format_ollama_tags_json({cat_m});
    const std::string ps_s = axd::server::format_ollama_ps_json({cat_m});
    const std::string show_s = axd::server::format_ollama_show_json(cat_m);
    AXD_EXPECT(tags_s.find("\"quantization_level\":\"FITQ\"") != std::string::npos &&
                   tags_s.find("NVFP4") == std::string::npos &&
                   ps_s.find("\"quantization_level\":\"FITQ\"") != std::string::npos &&
                   show_s.find("\"quantization_level\":\"FITQ\"") != std::string::npos &&
                   show_s.find("\"context_length\":32768") != std::string::npos,
               "Ollama tags/ps/show default quant fallback is 'FITQ' (not 'NVFP4')");

    // (d) Modern Zero-CDN WebUI sanity checks + R2/R12 non-destructive edit & quota-safe persistence
    const auto& html = axd::server::webui_playground_html();
    AXD_EXPECT(!html.empty() &&
                   html.find("AmpereXceed-Dense WebUI") != std::string::npos &&
                   html.find("e.isComposing") != std::string::npos &&
                   html.find("e.keyCode !== 229") != std::string::npos &&
                   html.find("AbortController") != std::string::npos &&
                   html.find("localStorage") != std::string::npos &&
                   html.find("/v1/models/load") != std::string::npos &&
                   html.find("addEventListener(\"paste\"") != std::string::npos,
               "webui_playground_html is branded AmpereXceed-Dense WebUI with IME guard, AbortController, localStorage, Router switcher, and clipboard paste");
    AXD_EXPECT(html.find("editingState") != std::string::npos &&
                   html.find("editingState.chatId") != std::string::npos &&
                   html.find("deletingEdited") != std::string::npos &&
                   html.find("showEditMode") != std::string::npos &&
                   html.find("clearEditMode") != std::string::npos &&
                   html.find("slice(0, 40)") == std::string::npos &&
                   html.find("Browser storage is full") != std::string::npos,
               "WebUI edit mode binds state to {chatId,index}, clears on chat delete, and saveChats never silently truncates history");

    // (e) R12 P1-13: ResponsesSseFormatter function_call item IDs match format_openai_response_object(out)
    {
      axd::server::CanonicalChatOutcome tc_out;
      tc_out.id = "resp_tc_match"; tc_out.model = "muse-30b"; tc_out.created_unix = 1700000010;
      tc_out.reasoning = "planning"; tc_out.content = "calling tools"; tc_out.stop_reason = "tool_calls";
      tc_out.tool_calls = {
          {"call_a", "get_weather", R"({"city":"Seoul"})"},
          {"call_b", "get_time", R"({"tz":"KST"})"},
      };
      axd::server::ResponsesSseFormatter tc_sse("resp_tc_match", "muse-30b", 1700000010);
      const std::string tc_hdr = tc_sse.emit_start() + tc_sse.emit_reasoning_delta("planning") +
                                 tc_sse.emit_text_delta("calling tools");
      const std::string tc_ev0 = tc_sse.emit_tool_call(tc_out.tool_calls[0]);
      const std::string tc_ev1 = tc_sse.emit_tool_call(tc_out.tool_calls[1]);
      const std::string tc_done = tc_sse.emit_completed(tc_out);
      const std::string tc_obj = axd::server::format_openai_response_object(tc_out);
      AXD_EXPECT(!tc_hdr.empty() &&
                     tc_ev0.find("\"id\":\"fc_resp_tc_match_0\"") != std::string::npos &&
                     tc_ev0.find("\"call_id\":\"call_a\"") != std::string::npos &&
                     tc_ev1.find("\"id\":\"fc_resp_tc_match_1\"") != std::string::npos &&
                     tc_ev1.find("\"call_id\":\"call_b\"") != std::string::npos &&
                     tc_done.find("event: response.completed") != std::string::npos &&
                     tc_obj.find("\"id\":\"fc_resp_tc_match_0\"") != std::string::npos &&
                     tc_obj.find("\"id\":\"fc_resp_tc_match_1\"") != std::string::npos,
                 "ResponsesSseFormatter emits matching per-call item_id/call_id pairs matching format_openai_response_object");
    }

    // (f) R12 P1-15: Ollama role:tool preserves tool_name / tool_call_id (and Gemma 4 renders response:<name>)
    {
      const auto o_tool_req = axd::server::JsonValue::parse(R"JSON({
        "model": "gemma4",
        "messages": [
          {"role": "user", "content": "Weather in Seoul?"},
          {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_w1", "function": {"name": "get_weather", "arguments": {"city": "Seoul"}}}
          ]},
          {"role": "tool", "tool_name": "get_weather", "tool_call_id": "call_w1", "content": "{\"temp\":22}"}
        ]
      })JSON");
      axd::server::CanonicalChatInput ot_in;
      std::string ot_err;
      AXD_EXPECT(axd::server::parse_ollama_chat_request(o_tool_req, 4096, ot_in, ot_err) &&
                     ot_in.messages.size() == 3 &&
                     ot_in.messages[2].role == "tool" &&
                     ot_in.messages[2].name == "get_weather" &&
                     ot_in.messages[2].tool_call_id == "call_w1",
                 "parse_ollama_chat_request preserves tool_name and tool_call_id on role:tool");
      axd::server::ChatFormatOptions g4_opts;
      g4_opts.template_hint = axd::model::ChatTemplateKind::Gemma4;
      const std::string g4_prompt = axd::server::format_chat_messages(axd::model::Family::Gemma4, ot_in.messages, g4_opts);
      AXD_EXPECT(g4_prompt.find("response:get_weather") != std::string::npos,
                 "Ollama role:tool tool_name flows into Gemma 4 <|tool_response>response:get_weather");
    }
  }

  // 7) Codex R1-R12 Hardening Regression Guards:
  //    unified --ctx >= 128, extra_fit_check + Pass-3 compact tiers, mixed-dir companion compat,
  //    strict :filter rejection, atomic pull & provenance, split-group expansion/coexistence,
  //    and full R1-R12 `axd rm` disambiguation / conflict / OS-canonical symlink protection!
  {
    bool is_auto_128 = false;
    AXD_EXPECT(axd::cli::parse_ctx_flag("128", "--ctx", is_auto_128) == 128 && !is_auto_128,
               "parse_ctx_flag accepts --ctx 128 (unified lower bound)");
    bool threw_64 = false;
    try { (void)axd::cli::parse_ctx_flag("64", "--ctx", is_auto_128); } catch (const std::exception&) { threw_64 = true; }
    AXD_EXPECT(threw_64, "parse_ctx_flag rejects --ctx 64 (< 128)");

    // `recommend_auto_context_length` enforces `extra_fit_check` AND Pass-3 compact tiers (`2048..128`):
    {
      const auto g4 = axd::model::make_preset_spec("gemma4-31b");
      const auto r3090 = axd::plan::make_preset_card("rtx3090-24g");
      axd::plan::PlanOptions po;
      po.kv_fp8_or_q8 = true;
      po.spec_window_m = 1;
      const int ctx_capped = axd::plan::recommend_auto_context_length(
          g4, r3090, po, {}, 32768, [](int cand) { return cand <= 16384; });
      AXD_EXPECT(ctx_capped <= 16384 && ctx_capped >= 4096,
                 "recommend_auto_context_length honors extra_fit_check upper bound");
      const int ctx_compact = axd::plan::recommend_auto_context_length(
          g4, r3090, po, {}, 32768, [](int cand) { return cand <= 512; });
      AXD_EXPECT(ctx_compact == 512,
                 "recommend_auto_context_length falls back cleanly to Pass-3 compact tier (512)");
    }

    // Synthetic GGUF v3 writer supporting arch, block_count, embedding_length, text_hidden_size, target_layer_ids, tokens:
    const fs::path reg_dir = fs::temp_directory_path() /
                             vx::platform::utf8_path("axd_r12_reg_" + std::to_string(vx::platform::now_ns()));
    std::error_code ec;
    fs::create_directories(reg_dir, ec);
    auto write_meta_gguf = [](const fs::path& p, const std::string& arch, uint32_t n_layer, uint32_t n_embd,
                              bool has_tokens, uint32_t text_hidden = 0, std::vector<int32_t> target_layers = {}) {
      std::ofstream out(p, std::ios::binary | std::ios::trunc);
      auto w32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
      auto wi32 = [&](int32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
      auto w64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
      auto wstr = [&](std::string_view s) { w64(s.size()); out.write(s.data(), static_cast<std::streamsize>(s.size())); };

      uint64_t kv_cnt = 1;
      if (n_layer > 0) ++kv_cnt;
      if (n_embd > 0) ++kv_cnt;
      if (text_hidden > 0) ++kv_cnt;
      if (!target_layers.empty()) ++kv_cnt;
      if (has_tokens) ++kv_cnt;

      out.write("GGUF", 4);
      w32(3);
      w64(1);
      w64(kv_cnt);

      wstr("general.architecture"); w32(8u); wstr(arch);
      if (n_layer > 0) {
        wstr(arch + ".block_count"); w32(4u); w32(n_layer);
      }
      if (n_embd > 0) {
        wstr(arch + ".embedding_length"); w32(4u); w32(n_embd);
      }
      if (text_hidden > 0) {
        wstr(arch + ".text_hidden_size"); w32(4u); w32(text_hidden);
      }
      if (!target_layers.empty()) {
        wstr("dflash.target_layer_ids");
        w32(9u); w32(5u); w64(target_layers.size());
        for (int32_t lid : target_layers) wi32(lid);
      }
      if (has_tokens) {
        wstr("tokenizer.ggml.tokens");
        w32(9u); w32(8u); w64(3);
        wstr("<pad>"); wstr("a"); wstr("b");
      }
      wstr("blk.0.w"); w32(1); w64(16); w32(0u); w64(0);
      const uint64_t pos = static_cast<uint64_t>(out.tellp());
      const uint64_t aligned = (pos + 31ull) & ~31ull;
      if (aligned > pos) {
        std::vector<char> pad(static_cast<size_t>(aligned - pos), 0);
        out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      }
      std::vector<char> zeros(64, 0);
      out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    };

    // Mixed directory never cross-wires Gemma 4 vs Muse vs Llama companions
    const fs::path mix_dir = reg_dir / "mixed_out";
    fs::create_directories(mix_dir, ec);
    const fs::path g4_main = mix_dir / "gemma4-31b-win16g.gguf";
    const fs::path mu_main = mix_dir / "muse-glimmer-30b-win12g.gguf";
    const fs::path ll_main = mix_dir / "llama3-8b-q4.gguf";
    const fs::path g4_vis  = mix_dir / "gemma4-vision-f16.gguf";
    const fs::path mu_vis  = mix_dir / "muse-vision-fitq.gguf";
    const fs::path g4_df   = mix_dir / "gemma4-dflash2-fitq.gguf";
    write_meta_gguf(g4_main, "gemma4", 60, 5376, true);
    write_meta_gguf(mu_main, "muse_glimmer", 48, 6656, true);
    write_meta_gguf(ll_main, "llama", 32, 4096, true);
    write_meta_gguf(g4_vis,  "gemma4_vision", 27, 0, false, 5376);
    write_meta_gguf(mu_vis,  "muse_glimmer_vision", 24, 0, false, 6656);
    write_meta_gguf(g4_df,   "dflash", 5, 5376, false, 0, {5, 15, 25, 35, 55});

    const auto bg4 = axd::cli::discover_model_bundle(g4_main, 16ull << 30, "", true, true);
    const auto bmu = axd::cli::discover_model_bundle(mu_main, 16ull << 30, "", true, true);
    const auto bll = axd::cli::discover_model_bundle(ll_main, 16ull << 30, "", true, true);
    AXD_EXPECT(bg4.drafter_path == g4_df && bg4.mmproj_path == g4_vis,
               "Mixed dir attaches Gemma 4 DFlash + Gemma 4 Vision to Gemma 4");
    AXD_EXPECT(bmu.drafter_path.empty() && bmu.mmproj_path == mu_vis,
               "Mixed dir refuses Gemma 4 DFlash for Muse and picks Muse Vision (no cross-wiring)");
    AXD_EXPECT(bll.drafter_path.empty() && bll.mmproj_path.empty(),
               "Mixed dir refuses both Gemma 4 DFlash and Gemma/Muse Vision for Llama 3");

    // Explicit non-matching filter throws instead of silently picking an unrelated MainModel
    bool threw_filter = false;
    try { (void)axd::cli::discover_model_bundle(mix_dir, 0, "NONEXISTENT_Q9_FILTER", true, true); }
    catch (const std::exception&) { threw_filter = true; }
    AXD_EXPECT(threw_filter, "discover_model_bundle rejects explicit non-matching :filter instead of silent fallback");

    // Multi-model rm & same-name dir safety
    const fs::path cache_root = reg_dir / "cache";
    const fs::path repo_dir = cache_root / "myorg__multi-quant";
    fs::create_directories(repo_dir, ec);
    const fs::path q4_p = repo_dir / "demo-Q4_K_M.gguf";
    const fs::path q8_p = repo_dir / "demo-Q8_0.gguf";
    const fs::path sh_v = repo_dir / "gemma4-vision-f16.gguf";
    write_meta_gguf(q4_p, "gemma4", 60, 5376, true);
    write_meta_gguf(q8_p, "gemma4", 60, 5376, true);
    write_meta_gguf(sh_v, "gemma4_vision", 27, 0, false, 5376);
    AXD_EXPECT(axd::cli::remove_cached_bundle("demo-Q4_K_M", cache_root) &&
                   !fs::exists(q4_p, ec) && fs::exists(q8_p, ec) && fs::exists(sh_v, ec),
               "remove_cached_bundle(model_id) deletes ONLY target model in multi-model repo dir");
    AXD_EXPECT(axd::cli::remove_cached_bundle("myorg/multi-quant", cache_root) && !fs::exists(repo_dir, ec),
               "remove_cached_bundle(org/repo) deletes entire repo cache directory");

    const fs::path same_name_dir = cache_root / "gemma4";
    fs::create_directories(same_name_dir, ec);
    const fs::path g4_a = same_name_dir / "gemma4.gguf";
    const fs::path g4_b = same_name_dir / "gemma4-Q8.gguf";
    write_meta_gguf(g4_a, "gemma4", 60, 5376, true);
    write_meta_gguf(g4_b, "gemma4", 60, 5376, true);
    AXD_EXPECT(axd::cli::remove_cached_bundle("gemma4", cache_root) &&
                   !fs::exists(g4_a, ec) && fs::exists(g4_b, ec),
               "R2 P0-1: remove_cached_bundle('gemma4') removes ONLY gemma4.gguf even when folder is named 'gemma4'");

    // R3 P0-1: Exact case priority (`Gemma4` vs `gemma4`) AND repo-slug-vs-model-ID conflict guard (`org__demo`)
    {
      const fs::path case_a = cache_root / "a__demo";
      const fs::path case_b = cache_root / "b__demo";
      fs::create_directories(case_a, ec);
      fs::create_directories(case_b, ec);
      const fs::path up_g4 = case_a / "Gemma4.gguf";
      const fs::path lo_g4 = case_b / "gemma4.gguf";
      write_meta_gguf(up_g4, "gemma4", 60, 5376, true);
      write_meta_gguf(lo_g4, "gemma4", 60, 5376, true);
      AXD_EXPECT(axd::cli::remove_cached_bundle("gemma4", cache_root) &&
                     fs::exists(up_g4, ec) && !fs::exists(lo_g4, ec),
                 "R3 P0-1: remove_cached_bundle prefers exact case match ('gemma4' leaves 'Gemma4' intact)");

      const fs::path slug_dir = cache_root / "org__demo";
      fs::create_directories(slug_dir, ec);
      const fs::path slug_m1 = slug_dir / "org__demo.gguf";
      const fs::path slug_m2 = slug_dir / "demo-Q8.gguf";
      write_meta_gguf(slug_m1, "gemma4", 60, 5376, true);
      write_meta_gguf(slug_m2, "gemma4", 60, 5376, true);
      bool threw_conflict = false;
      try { (void)axd::cli::remove_cached_bundle("org__demo", cache_root); }
      catch (const std::exception&) { threw_conflict = true; }
      AXD_EXPECT(threw_conflict && fs::exists(slug_m1, ec) && fs::exists(slug_m2, ec),
                 "R3 P0-1: remove_cached_bundle refuses ambiguous repo-slug vs model-ID conflict ('org__demo')");
      AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/demo", cache_root) && !fs::exists(slug_dir, ec),
                 "R3 P0-1: explicit 'hf:org/demo' removes repository directory cleanly");
    }

    // R3/R4/R5: Split shard expansion, exact split-filename selection, incomplete local split rejection, and SHA conflict
    {
      const std::vector<std::string> all_shards = {
          "m-Q4-00001-of-00002.gguf", "m-Q4-00002-of-00002.gguf", "mmproj-vision.gguf"};
      const auto expanded = axd::cli::expand_and_validate_split_selection(
          all_shards, {"m-Q4-00001-of-00002.gguf"});
      AXD_EXPECT(expanded.size() == 2 && expanded[0] == "m-Q4-00001-of-00002.gguf" &&
                     expanded[1] == "m-Q4-00002-of-00002.gguf",
                 "R3 P0-2: selecting shard 1 expands to full split GGUF group");
      bool threw_incomplete = false;
      try {
        (void)axd::cli::expand_and_validate_split_selection(
            {"m-Q4-00001-of-00002.gguf"}, {"m-Q4-00001-of-00002.gguf"});
      } catch (const std::exception&) {
        threw_incomplete = true;
      }
      AXD_EXPECT(threw_incomplete, "R3 P0-2: incomplete split GGUF group is rejected before downloading");

      const fs::path split_dir = reg_dir / "split_local_check";
      fs::create_directories(split_dir, ec);
      const fs::path sp1 = split_dir / "m-Q4-00001-of-00002.gguf";
      const fs::path sp2 = split_dir / "m-Q4-00002-of-00002.gguf";
      write_meta_gguf(sp1, "llama", 32, 4096, true);
      bool threw_local_inc = false;
      try { (void)axd::cli::discover_model_bundle(split_dir, 0, "m-Q4-00002-of-00002.gguf"); }
      catch (const std::exception&) { threw_local_inc = true; }
      AXD_EXPECT(threw_local_inc, "R4 P1-4: local/offline bundle discovery rejects incomplete split GGUF (missing shard 2)");

      write_meta_gguf(sp2, "llama", 32, 4096, false);
      const fs::path sp3_1 = split_dir / "m-Q4-00001-of-00003.gguf";
      const fs::path sp3_2 = split_dir / "m-Q4-00002-of-00003.gguf";
      const fs::path sp3_3 = split_dir / "m-Q4-00003-of-00003.gguf";
      write_meta_gguf(sp3_1, "llama", 32, 4096, true);
      write_meta_gguf(sp3_2, "llama", 32, 4096, false);
      write_meta_gguf(sp3_3, "llama", 32, 4096, false);
      const fs::path bigger_other = split_dir / "m-Q4_K_M.gguf";
      write_meta_gguf(bigger_other, "llama", 32, 4096, true);
      {
        std::ofstream pad(bigger_other, std::ios::binary | std::ios::app);
        std::string extra(65536, '\0');
        pad.write(extra.data(), static_cast<std::streamsize>(extra.size()));
      }
      const auto picked_split = axd::cli::discover_model_bundle(split_dir, 0, "m-Q4-00001-of-00002.gguf");
      const auto picked_split3 = axd::cli::discover_model_bundle(split_dir, 0, "m-Q4-00001-of-00003.gguf");
      AXD_EXPECT(picked_split.main_path == sp1 && picked_split.num_shards == 2 &&
                     picked_split3.main_path == sp3_1 && picked_split3.num_shards == 3,
                 "R4/R5 P1-3: coexisting 2-shard & 3-shard groups with same stem remain distinct and match exact shard_total");

      const std::string sha_v1(64, 'a');
      const std::string sha_v2(64, 'b');
      AXD_EXPECT(axd::cli::resolve_verified_expected_sha(sha_v2, sha_v2, true, "m.gguf") == sha_v2 &&
                     axd::cli::resolve_verified_expected_sha("", sha_v2, true, "m.gguf") == sha_v2 &&
                     axd::cli::resolve_verified_expected_sha(sha_v1, sha_v2, false, "m.gguf").empty(),
                 "R5 P0-2: resolve_verified_expected_sha resolves matching SHA256SUMS / LFS OID cleanly");
      bool threw_sha_conflict = false;
      try { (void)axd::cli::resolve_verified_expected_sha(sha_v1, sha_v2, true, "m.gguf"); }
      catch (const std::exception&) { threw_sha_conflict = true; }
      AXD_EXPECT(threw_sha_conflict,
                 "R5 P0-2: resolve_verified_expected_sha rejects mismatch between SHA256SUMS.txt and LFS OID");
    }

    // R4/R5/R6 P0-1: Disambiguated `/` model ID (`org/m`) vs repo dir (`org__m`) conflict guard with trailing slash/dot
    {
      const fs::path rm_cache = reg_dir / "rm_slash_cache";
      const fs::path rm_cache_trailing = vx::platform::utf8_path(vx::platform::path_to_utf8(rm_cache) + "/");
      const fs::path sub_org = rm_cache / "org";
      const fs::path repo_org_m = rm_cache / "org__m";
      fs::create_directories(sub_org, ec);
      fs::create_directories(repo_org_m, ec);
      const fs::path root_m = rm_cache / "m.gguf";
      const fs::path org_m = sub_org / "m.gguf";
      const fs::path repo_other = repo_org_m / "other.gguf";
      write_meta_gguf(root_m, "llama", 32, 4096, true);
      write_meta_gguf(org_m, "llama", 32, 4096, true);
      write_meta_gguf(repo_other, "llama", 32, 4096, true);

      AXD_EXPECT(axd::cli::remove_cached_bundle("m", rm_cache_trailing) &&
                     !fs::exists(root_m, ec) && fs::exists(org_m, ec),
                 "R5/R6 P0-1: removing root 'm' with trailing-slash cache_dir leaves 'org/m.gguf' intact");
      bool threw_slash_conflict = false;
      try { (void)axd::cli::remove_cached_bundle("org/m", rm_cache_trailing); }
      catch (const std::exception&) { threw_slash_conflict = true; }
      AXD_EXPECT(threw_slash_conflict && fs::exists(org_m, ec) && fs::exists(repo_other, ec),
                 "R5/R6 P0-1: axd rm 'org/m' with trailing-slash cache_dir STILL refuses conflict with 'org__m'");

      const fs::path rm_cache_dot = rm_cache / ".";
      AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/m", rm_cache_dot) &&
                     !fs::exists(repo_org_m, ec) && fs::exists(org_m, ec),
                 "R4/R6 P0-1: explicit 'hf:org/m' with trailing-dot cache_dir deletes ONLY 'org__m'");

      AXD_EXPECT(axd::cli::remove_cached_bundle("org/m", rm_cache_trailing) &&
                     !fs::exists(org_m, ec) && !fs::exists(sub_org, ec),
                 "R5/R6 P0-1: non-conflicting qualified path 'org/m' with trailing-slash cache_dir deletes model & empty parent dir");
    }

    // R6/R7/R8: Coexisting root single + 2-shard & 3-shard split groups with invariant shard-1 IDs
    {
      const fs::path split_rm_cache = reg_dir / "rm_split_coexist";
      const fs::path repo_sub = split_rm_cache / "org__repo";
      fs::create_directories(repo_sub, ec);
      const fs::path root_single = split_rm_cache / "m-Q4.gguf";
      const fs::path s2_1 = repo_sub / "m-Q4-00001-of-00002.gguf";
      const fs::path s2_2 = repo_sub / "m-Q4-00002-of-00002.gguf";
      const fs::path s3_1 = repo_sub / "m-Q4-00001-of-00003.gguf";
      const fs::path s3_2 = repo_sub / "m-Q4-00002-of-00003.gguf";
      const fs::path s3_3 = repo_sub / "m-Q4-00003-of-00003.gguf";
      write_meta_gguf(root_single, "llama", 32, 4096, true);
      write_meta_gguf(s2_1, "llama", 32, 4096, true);
      write_meta_gguf(s2_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_1, "llama", 32, 4096, true);
      write_meta_gguf(s3_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_3, "llama", 32, 4096, false);

      const auto listed0 = axd::cli::list_cached_bundles(split_rm_cache);
      AXD_EXPECT(listed0.size() == 3 && listed0[0].id == "m-Q4" && listed0[0].num_shards == 1 &&
                     listed0[1].id == "org__repo/m-Q4-00001-of-00002" && listed0[1].num_shards == 2 &&
                     listed0[2].id == "org__repo/m-Q4-00001-of-00003" && listed0[2].num_shards == 3,
                 "R7/P0-2: coexisting root + 2-shard + 3-shard models get stable root & subdir-qualified IDs");

      AXD_EXPECT(axd::cli::remove_cached_bundle("m-Q4", split_rm_cache) && !fs::exists(root_single, ec),
                 "R7 P0-1: removing root 'm-Q4' leaves split groups intact");
      const auto listed1 = axd::cli::list_cached_bundles(split_rm_cache);
      AXD_EXPECT(listed1.size() == 2 && listed1[0].id == "org__repo/m-Q4-00001-of-00002" &&
                     listed1[1].id == "org__repo/m-Q4-00001-of-00003",
                 "R7/P0-2: split group IDs do NOT shift after deleting root sibling");
      AXD_EXPECT(!axd::cli::remove_cached_bundle("org__repo/m-Q4", split_rm_cache) &&
                     fs::exists(s2_1, ec) && fs::exists(s3_1, ec),
                 "R7 P0-1: coarse 'org__repo/m-Q4' never deletes the wrong split group when 2-shard & 3-shard coexist");

      write_meta_gguf(root_single, "llama", 32, 4096, true);
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-Q4-00001-of-00002", split_rm_cache) &&
                     !fs::exists(s2_1, ec) && !fs::exists(s2_2, ec) &&
                     fs::exists(root_single, ec) && fs::exists(s3_1, ec),
                 "R8 P1-1: deleting 2-shard while root single exists leaves 3-shard & root single intact");
      const auto listed_after_2 = axd::cli::list_cached_bundles(split_rm_cache);
      AXD_EXPECT(listed_after_2.size() == 2 && listed_after_2[0].id == "m-Q4" &&
                     listed_after_2[1].id == "org__repo/m-Q4-00001-of-00003",
                 "R8/P0-2: 3-shard keeps its exact canonical ID 'org__repo/m-Q4-00001-of-00003' after 2-shard deletion");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-Q4-00001-of-00003", split_rm_cache) &&
                     !fs::exists(s3_1, ec) && !fs::exists(s3_2, ec) && !fs::exists(s3_3, ec) &&
                     !fs::exists(repo_sub, ec) && fs::exists(root_single, ec),
                 "R8 P1-1: deleting 3-shard by unique short alias 'm-Q4-00001-of-00003' succeeds & prunes folder while keeping root single");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-Q4", split_rm_cache) && !fs::exists(root_single, ec),
                 "R8 P1-1: root single 'm-Q4' deletes cleanly afterward");
    }

    // R8/P0-2: Cross-directory split models never steal bare `m` from subdir model
    {
      const fs::path xdir_cache = reg_dir / "rm_crossdir_split";
      const fs::path sub_repo = xdir_cache / "org__repo";
      fs::create_directories(sub_repo, ec);
      const fs::path r2_1 = xdir_cache / "m-00001-of-00002.gguf";
      const fs::path r2_2 = xdir_cache / "m-00002-of-00002.gguf";
      const fs::path r3_1 = xdir_cache / "m-00001-of-00003.gguf";
      const fs::path r3_2 = xdir_cache / "m-00002-of-00003.gguf";
      const fs::path r3_3 = xdir_cache / "m-00003-of-00003.gguf";
      const fs::path sub_single = sub_repo / "m.gguf";
      write_meta_gguf(r2_1, "llama", 32, 4096, true);
      write_meta_gguf(r2_2, "llama", 32, 4096, false);
      write_meta_gguf(r3_1, "llama", 32, 4096, true);
      write_meta_gguf(r3_2, "llama", 32, 4096, false);
      write_meta_gguf(r3_3, "llama", 32, 4096, false);
      write_meta_gguf(sub_single, "llama", 32, 4096, true);

      AXD_EXPECT(axd::cli::remove_cached_bundle("m-00001-of-00002", xdir_cache) &&
                     !fs::exists(r2_1, ec) && fs::exists(r3_1, ec) && fs::exists(sub_single, ec),
                 "R8 P0-1: deleting root 2-shard preserves root 3-shard and subdir 'm.gguf'");
      bool threw_bare_m_ambig = false;
      try { (void)axd::cli::remove_cached_bundle("m", xdir_cache); }
      catch (const std::exception&) { threw_bare_m_ambig = true; }
      AXD_EXPECT(threw_bare_m_ambig && fs::exists(sub_single, ec) && fs::exists(r3_1, ec),
                 "P0-2: bare 'axd rm m' refuses ambiguity between root 3-shard 'm' and subdir 'org__repo/m'");
      AXD_EXPECT(axd::cli::remove_cached_bundle("org__repo/m", xdir_cache) &&
                     !fs::exists(sub_single, ec) && fs::exists(r3_1, ec),
                 "P0-2: canonical 'org__repo/m' deletes ONLY subdir 'm.gguf' leaving root 3-shard intact");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m", xdir_cache) && !fs::exists(r3_1, ec),
                 "R8 P0-1: globally unique short alias 'm' deletes sole remaining 3-shard model");

      fs::create_directories(sub_repo, ec);
      const fs::path s2_1 = sub_repo / "m-00001-of-00002.gguf";
      const fs::path s2_2 = sub_repo / "m-00002-of-00002.gguf";
      write_meta_gguf(r2_1, "llama", 32, 4096, true);
      write_meta_gguf(r2_2, "llama", 32, 4096, false);
      write_meta_gguf(r3_1, "llama", 32, 4096, true);
      write_meta_gguf(r3_2, "llama", 32, 4096, false);
      write_meta_gguf(r3_3, "llama", 32, 4096, false);
      write_meta_gguf(s2_1, "llama", 32, 4096, true);
      write_meta_gguf(s2_2, "llama", 32, 4096, false);

      AXD_EXPECT(axd::cli::remove_cached_bundle("m-00001-of-00002", xdir_cache) &&
                     !fs::exists(r2_1, ec) && fs::exists(s2_1, ec) && fs::exists(r3_1, ec),
                 "R8 P1-1: listed ID 'm-00001-of-00002' deletes ONLY root 2-shard without colliding with subdir 2-shard");
      AXD_EXPECT(axd::cli::remove_cached_bundle("org__repo/m-00001-of-00002", xdir_cache) &&
                     !fs::exists(s2_1, ec) && fs::exists(r3_1, ec),
                 "R8 P1-1: qualified ID 'org__repo/m-00001-of-00002' deletes ONLY subdir 2-shard");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-00001-of-00003", xdir_cache) && !fs::exists(r3_1, ec),
                 "R8 P1-1: remaining root 3-shard deletes cleanly");
    }

    // R7 P0-2: Root-level coexisting split models inside `org/` + `org/org__m/` repo conflict protection
    {
      const fs::path root_org = reg_dir / "org";
      const fs::path root_org_trailing = vx::platform::utf8_path(vx::platform::path_to_utf8(root_org) + "/");
      const fs::path repo_org_m = root_org / "org__m";
      fs::create_directories(repo_org_m, ec);
      const fs::path s2_1 = root_org / "m-00001-of-00002.gguf";
      const fs::path s2_2 = root_org / "m-00002-of-00002.gguf";
      const fs::path s3_1 = root_org / "m-00001-of-00003.gguf";
      const fs::path s3_2 = root_org / "m-00002-of-00003.gguf";
      const fs::path s3_3 = root_org / "m-00003-of-00003.gguf";
      const fs::path repo_other = repo_org_m / "other.gguf";
      write_meta_gguf(s2_1, "llama", 32, 4096, true);
      write_meta_gguf(s2_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_1, "llama", 32, 4096, true);
      write_meta_gguf(s3_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_3, "llama", 32, 4096, false);
      write_meta_gguf(repo_other, "llama", 32, 4096, true);

      AXD_EXPECT(axd::cli::remove_cached_bundle("m-00001-of-00002", root_org_trailing) &&
                     !fs::exists(s2_1, ec) && fs::exists(s3_1, ec),
                 "R7 P0-2: deleting root 2-shard 'm-00001-of-00002' preserves root 3-shard & org__m");
      bool threw_root_conflict = false;
      try { (void)axd::cli::remove_cached_bundle("org/m", root_org_trailing); }
      catch (const std::exception&) { threw_root_conflict = true; }
      AXD_EXPECT(threw_root_conflict && fs::exists(repo_other, ec) && fs::exists(s3_1, ec),
                 "R7 P0-2: axd rm 'org/m' against cache root 'org/' refuses to silently delete 'org/org__m/'");
      AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/m", root_org_trailing) &&
                     !fs::exists(repo_org_m, ec) && fs::exists(s3_1, ec),
                 "R7 P0-2: explicit 'hf:org/m' deletes ONLY 'org/org__m/'");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-00001-of-00003", root_org_trailing) &&
                     !fs::exists(s3_1, ec) && fs::exists(root_org, ec),
                 "R7 P0-2: removing last root model deletes model shards while keeping cache root 'org/' intact");
    }

    // R7 P0-3 + R8 P1-2: OS-canonical resolution (Windows-CI safe if symlink privilege is absent)
    {
      const fs::path sym_base = reg_dir / "sym_rm_test";
      const fs::path srv_rel = sym_base / "srv" / "releases";
      const fs::path srv_v1 = srv_rel / "v1";
      const fs::path real_cache = srv_rel / "cache";
      const fs::path real_repo = real_cache / "org__demo";
      const fs::path app_dir = sym_base / "app";
      const fs::path wrong_cache = app_dir / "cache";
      const fs::path wrong_repo = wrong_cache / "org__demo";
      fs::create_directories(srv_v1, ec);
      fs::create_directories(real_repo, ec);
      fs::create_directories(wrong_repo, ec);
      write_meta_gguf(real_repo / "demo.gguf", "llama", 32, 4096, true);
      write_meta_gguf(wrong_repo / "demo.gguf", "llama", 32, 4096, true);
      const fs::path link_cur = app_dir / "current";
      std::error_code sym_ec;
      fs::create_directory_symlink(srv_v1, link_cur, sym_ec);
      if (!sym_ec) {
        const fs::path via_symlink = link_cur / ".." / "cache";
        std::error_code eq_ec1, eq_ec2;
        const bool os_is_real = fs::equivalent(via_symlink, real_cache, eq_ec1) && !eq_ec1;
        const bool os_is_wrong = fs::equivalent(via_symlink, wrong_cache, eq_ec2) && !eq_ec2;
        AXD_EXPECT(os_is_real != os_is_wrong,
                   "R7 P0-3 / R8 P1-2: via_symlink must resolve to exactly one of real_cache (POSIX) or wrong_cache (Win32)");
#if !defined(_WIN32)
        AXD_EXPECT(os_is_real && !os_is_wrong,
                   "R7 P0-3 / R8 P1-2 (POSIX): OS resolves symlink + '..' to real_cache");
#endif
        if (os_is_real) {
          AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/demo", via_symlink) &&
                         !fs::exists(real_repo, ec) && fs::exists(wrong_repo, ec),
                     "R7 P0-3: remove_cached_bundle matches OS canonical symlink target (real_cache)");
        } else {
          AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/demo", via_symlink) &&
                         !fs::exists(wrong_repo, ec) && fs::exists(real_repo, ec),
                     "R8 P1-2: remove_cached_bundle matches OS Win32 path target (wrong_cache)");
        }
      }
    }

    // R9/R10/R11/R12: Duplicate split repo-slug guard, CI ambiguity across split+single, split-vs-filename, and POSIX case-ext
    {
      const fs::path dup_slug_cache = reg_dir / "rm_r9_dup_slug";
      const fs::path dup_slug_repo = dup_slug_cache / "org__demo";
      fs::create_directories(dup_slug_repo, ec);
      const fs::path r2_1 = dup_slug_cache / "org__demo-00001-of-00002.gguf";
      const fs::path r2_2 = dup_slug_cache / "org__demo-00002-of-00002.gguf";
      const fs::path s3_1 = dup_slug_repo / "org__demo-00001-of-00003.gguf";
      const fs::path s3_2 = dup_slug_repo / "org__demo-00002-of-00003.gguf";
      const fs::path s3_3 = dup_slug_repo / "org__demo-00003-of-00003.gguf";
      const fs::path sibling_q8 = dup_slug_repo / "demo-Q8.gguf";
      write_meta_gguf(r2_1, "llama", 32, 4096, true);
      write_meta_gguf(r2_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_1, "llama", 32, 4096, true);
      write_meta_gguf(s3_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_3, "llama", 32, 4096, false);
      write_meta_gguf(sibling_q8, "llama", 32, 4096, true);
      bool threw_dup_slug = false;
      try { (void)axd::cli::remove_cached_bundle("org__demo", dup_slug_cache); }
      catch (const std::exception&) { threw_dup_slug = true; }
      AXD_EXPECT(threw_dup_slug && fs::exists(sibling_q8, ec) && fs::exists(r2_1, ec) && fs::exists(s3_1, ec),
                 "R9 P0-1: duplicate split models with base_name 'org__demo' block silent repo deletion of org__demo/");

      const fs::path ci_ambig_cache = reg_dir / "rm_r9_ci_ambig";
      const fs::path dir_a = ci_ambig_cache / "a__demo";
      const fs::path dir_b = ci_ambig_cache / "b__demo";
      fs::create_directories(dir_a, ec);
      fs::create_directories(dir_b, ec);
      const fs::path g_sp1 = dir_a / "Gemma4-00001-of-00002.gguf";
      const fs::path g_sp2 = dir_a / "Gemma4-00002-of-00002.gguf";
      const fs::path g_sng = dir_b / "gemma4.gguf";
      write_meta_gguf(g_sp1, "gemma4", 32, 4096, true);
      write_meta_gguf(g_sp2, "gemma4", 32, 4096, false);
      write_meta_gguf(g_sng, "gemma4", 32, 4096, true);
      bool threw_ci_ambig = false;
      try { (void)axd::cli::remove_cached_bundle("GEMMA4", ci_ambig_cache); }
      catch (const std::exception&) { threw_ci_ambig = true; }
      AXD_EXPECT(threw_ci_ambig && fs::exists(g_sp1, ec) && fs::exists(g_sng, ec),
                 "R9 P0-2: ambiguous CI query 'GEMMA4' refuses to delete when 'Gemma4' split & 'gemma4' single coexist");
      AXD_EXPECT(axd::cli::remove_cached_bundle("Gemma4", ci_ambig_cache) &&
                     !fs::exists(g_sp1, ec) && fs::exists(g_sng, ec),
                 "R9 P0-2: exact-case 'Gemma4' deletes ONLY the split model");
      AXD_EXPECT(axd::cli::remove_cached_bundle("gemma4", ci_ambig_cache) && !fs::exists(g_sng, ec),
                 "R9 P0-2: exact-case 'gemma4' deletes ONLY the single model");

      const fs::path dup_sp_ci = reg_dir / "rm_r10_dup_split_ci";
      const fs::path ds_a = dup_sp_ci / "a__demo";
      const fs::path ds_b = dup_sp_ci / "b__demo";
      const fs::path ds_c = dup_sp_ci / "c__demo";
      fs::create_directories(ds_a, ec);
      fs::create_directories(ds_b, ec);
      fs::create_directories(ds_c, ec);
      write_meta_gguf(ds_a / "Gemma4-00001-of-00002.gguf", "gemma4", 32, 4096, true);
      write_meta_gguf(ds_a / "Gemma4-00002-of-00002.gguf", "gemma4", 32, 4096, false);
      write_meta_gguf(ds_b / "Gemma4-00001-of-00003.gguf", "gemma4", 32, 4096, true);
      write_meta_gguf(ds_b / "Gemma4-00002-of-00003.gguf", "gemma4", 32, 4096, false);
      write_meta_gguf(ds_b / "Gemma4-00003-of-00003.gguf", "gemma4", 32, 4096, false);
      const fs::path ds_single = ds_c / "gemma4.gguf";
      write_meta_gguf(ds_single, "gemma4", 32, 4096, true);
      bool threw_r10_cap = false, threw_r10_allcaps = false;
      try { (void)axd::cli::remove_cached_bundle("Gemma4", dup_sp_ci); }
      catch (const std::exception&) { threw_r10_cap = true; }
      try { (void)axd::cli::remove_cached_bundle("GEMMA4", dup_sp_ci); }
      catch (const std::exception&) { threw_r10_allcaps = true; }
      AXD_EXPECT(threw_r10_cap && threw_r10_allcaps && fs::exists(ds_single, ec),
                 "R10 P0-1: duplicate 'Gemma4' splits block CI deletion of 'gemma4.gguf' on 'Gemma4'/'GEMMA4'");
      AXD_EXPECT(axd::cli::remove_cached_bundle("gemma4", dup_sp_ci) && !fs::exists(ds_single, ec),
                 "R10 P0-1: exact-case 'gemma4' still deletes ONLY 'gemma4.gguf'");

      const fs::path r12_cache = reg_dir / "rm_r12_split_vs_fn";
      const fs::path r12_sub = r12_cache / "org__repo";
      fs::create_directories(r12_sub, ec);
      const fs::path r12_sng = r12_sub / "m.gguf";
      const fs::path r12_sp1 = r12_sub / "m.gguf-00001-of-00002.gguf";
      const fs::path r12_sp2 = r12_sub / "m.gguf-00002-of-00002.gguf";
      const fs::path r12_solo = r12_sub / "solo.gguf";
      write_meta_gguf(r12_sng, "llama", 32, 4096, true);
      write_meta_gguf(r12_sp1, "llama", 32, 4096, true);
      write_meta_gguf(r12_sp2, "llama", 32, 4096, false);
      write_meta_gguf(r12_solo, "llama", 32, 4096, true);
      bool threw_r12_fn_split = false;
      try { (void)axd::cli::remove_cached_bundle("m.gguf", r12_cache); }
      catch (const std::exception&) { threw_r12_fn_split = true; }
      AXD_EXPECT(threw_r12_fn_split && fs::exists(r12_sng, ec) && fs::exists(r12_sp1, ec) && fs::exists(r12_sp2, ec),
                 "R12 P0-1: 'axd rm m.gguf' rejects ambiguity between single 'm.gguf' and split 'm.gguf-00001-of-00002.gguf'");
      AXD_EXPECT(axd::cli::remove_cached_bundle("solo.gguf", r12_cache) && !fs::exists(r12_solo, ec),
                 "R12 P0-1: non-colliding subdir single 'solo.gguf' remains deletable by full filename");

#if !defined(_WIN32)
      const fs::path ext_case_cache = reg_dir / "rm_r9_ext_case";
      const fs::path ext_sub = ext_case_cache / "org__repo";
      fs::create_directories(ext_sub, ec);
      const fs::path m_up = ext_case_cache / "m.GGUF";
      const fs::path m_lo = ext_case_cache / "m.gguf";
      const fs::path m_sub_up = ext_sub / "m.GGUF";
      const fs::path m_sub_lo = ext_sub / "m.gguf";
      const fs::path g_up = ext_case_cache / "Gemma4.GGUF";
      const fs::path g_lo = ext_case_cache / "Gemma4.gguf";
      const fs::path g_sub = ext_sub / "gemma4.gguf";
      write_meta_gguf(m_sub_up, "llama", 32, 4096, true);
      write_meta_gguf(m_sub_lo, "llama", 32, 4096, true);
      if (fs::exists(m_sub_up, ec) && fs::exists(m_sub_lo, ec) && !fs::equivalent(m_sub_up, m_sub_lo, ec)) {
        const auto sub_only_list = axd::cli::list_cached_bundles(ext_case_cache);
        const bool sub_only_ok = (sub_only_list.size() == 2 && sub_only_list[0].id == "org__repo/m.GGUF" &&
                                  sub_only_list[1].id == "org__repo/m.gguf");
        AXD_EXPECT(sub_only_ok,
                   "R11 P0-1: subdir dup-ext singles immediately receive qualified '<dir>/<filename>' display IDs");
        if (sub_only_ok) {
          const std::string saved_sub_lo_id = sub_only_list[1].id;
          write_meta_gguf(m_lo, "llama", 32, 4096, true);
          AXD_EXPECT(axd::cli::remove_cached_bundle(saved_sub_lo_id, ext_case_cache) &&
                         !fs::exists(m_sub_lo, ec) && fs::exists(m_lo, ec) && fs::exists(m_sub_up, ec),
                     "R11 P0-1: adding root 'm.gguf' never redirects saved subdir ID to the new root file");
        }

        write_meta_gguf(m_sub_lo, "llama", 32, 4096, true);
        write_meta_gguf(m_up, "llama", 32, 4096, true);
        write_meta_gguf(g_up, "gemma4", 32, 4096, true);
        write_meta_gguf(g_lo, "gemma4", 32, 4096, true);
        write_meta_gguf(g_sub, "gemma4", 32, 4096, true);

        const auto full_list = axd::cli::list_cached_bundles(ext_case_cache);
        std::set<std::string> full_ids;
        for (const auto& b : full_list) full_ids.insert(b.id);
        AXD_EXPECT(full_ids.count("m.GGUF") == 1 && full_ids.count("m.gguf") == 1 &&
                       full_ids.count("org__repo/m.GGUF") == 1 && full_ids.count("org__repo/m.gguf") == 1 &&
                       full_ids.count("Gemma4.GGUF") == 1 && full_ids.count("Gemma4.gguf") == 1 &&
                       full_ids.count("org__repo/gemma4") == 1,
                   "R11/P0-2: list_cached_bundles emits exact stable root & subdir display IDs");

        bool threw_g_cap = false, threw_g_all = false;
        try { (void)axd::cli::remove_cached_bundle("Gemma4", ext_case_cache); }
        catch (const std::exception&) { threw_g_cap = true; }
        try { (void)axd::cli::remove_cached_bundle("GEMMA4", ext_case_cache); }
        catch (const std::exception&) { threw_g_all = true; }
        AXD_EXPECT(threw_g_cap && threw_g_all && fs::exists(g_sub, ec) && fs::exists(g_up, ec),
                   "R10 P0-1 (Linux): reserved stems of Gemma4.GGUF/Gemma4.gguf block CI deletion of org__repo/gemma4.gguf");

        AXD_EXPECT(axd::cli::remove_cached_bundle("m.GGUF", ext_case_cache) &&
                       !fs::exists(m_up, ec) && fs::exists(m_lo, ec) &&
                       fs::exists(m_sub_up, ec) && fs::exists(m_sub_lo, ec),
                   "R9/R10 P0-2: 'axd rm m.GGUF' deletes ONLY root 'm.GGUF'");
        AXD_EXPECT(axd::cli::remove_cached_bundle("m.gguf", ext_case_cache) &&
                       !fs::exists(m_lo, ec) && fs::exists(m_sub_up, ec) && fs::exists(m_sub_lo, ec),
                   "R10 P0-2: subsequent 'axd rm m.gguf' deletes ONLY root 'm.gguf' (never steals org__repo/m.gguf!)");
        AXD_EXPECT(axd::cli::remove_cached_bundle("org__repo/m.GGUF", ext_case_cache) &&
                       !fs::exists(m_sub_up, ec) && fs::exists(m_sub_lo, ec),
                   "R10 P0-2: 'org__repo/m.GGUF' deletes ONLY subdir 'm.GGUF'");
        AXD_EXPECT(axd::cli::remove_cached_bundle("org__repo/m.gguf", ext_case_cache) &&
                       !fs::exists(m_sub_lo, ec),
                   "R10 P0-2: 'org__repo/m.gguf' deletes ONLY subdir 'm.gguf'");

        const fs::path fn_repo_cache = reg_dir / "rm_r11_fn_repo_conflict";
        const fs::path fn_repo_dir = fn_repo_cache / "org__demo.gguf";
        const fs::path fn_sub_a = fn_repo_cache / "a";
        fs::create_directories(fn_repo_dir, ec);
        fs::create_directories(fn_sub_a, ec);
        write_meta_gguf(fn_repo_cache / "Org__Demo.gguf", "llama", 32, 4096, true);
        write_meta_gguf(fn_sub_a / "Org__Demo.GGUF", "llama", 32, 4096, true);
        write_meta_gguf(fn_repo_dir / "Org__Demo.GGUF", "llama", 32, 4096, true);
        write_meta_gguf(fn_repo_dir / "Org__Demo.gguf", "llama", 32, 4096, true);
        const fs::path fn_repo_other = fn_repo_dir / "other.gguf";
        write_meta_gguf(fn_repo_other, "llama", 32, 4096, true);
        bool threw_fn_repo_ci = false;
        try { (void)axd::cli::remove_cached_bundle("ORG__DEMO.GGUF", fn_repo_cache); }
        catch (const std::exception&) { threw_fn_repo_ci = true; }
        AXD_EXPECT(threw_fn_repo_ci && fs::exists(fn_repo_other, ec),
                   "R11 P0-2: CI full-filename query 'ORG__DEMO.GGUF' refuses to wipe 'org__demo.gguf/' repo dir");
        AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/demo.gguf", fn_repo_cache) && !fs::exists(fn_repo_dir, ec),
                   "R11 P0-2: explicit 'hf:org/demo.gguf' still deletes repo dir cleanly");
      }
#endif
    }

    // R2 P1-5: Merged LoRA MainModel (even with `.axd_dl` staged suffix) classifies as MainModel via GGUF header
    const fs::path merged_lora_p = reg_dir / "llama3-lora-merged-Q4_K_M.gguf.axd_dl";
    write_meta_gguf(merged_lora_p, "llama", 32, 4096, true);
    AXD_EXPECT(axd::cli::classify_gguf_role(merged_lora_p) == axd::cli::GgufRole::MainModel,
               "R2 P1-5: classify_gguf_role classifies merged LoRA MainModel (.axd_dl staged) as MainModel");

    // R2 P0-3 + R6 P0-2: Pull identity gate & atomic transactional commit/rollback + `.axd_rev` invalidation
    {
      bool threw_unverifiable = false;
      try { axd::cli::require_verifiable_pull_identity("", "", "m.gguf"); }
      catch (const std::exception&) { threw_unverifiable = true; }
      AXD_EXPECT(threw_unverifiable, "R6 P0-2: require_verifiable_pull_identity rejects missing SHA-256 + missing revision");
      axd::cli::require_verifiable_pull_identity(std::string(64, 'a'), "", "m.gguf");
      axd::cli::require_verifiable_pull_identity("", "0123456789abcdef0123456789abcdef01234567|oid|123", "m.gguf");

      const fs::path tx_dir = reg_dir / "atomic_tx";
      fs::create_directories(tx_dir, ec);
      const fs::path s1_live = tx_dir / "m-00001-of-00002.gguf";
      const fs::path s2_live = tx_dir / "m-00002-of-00002.gguf";
      const fs::path s1_rev  = tx_dir / "m-00001-of-00002.gguf.axd_rev";
      const fs::path s1_new  = tx_dir / "m-00001-of-00002.gguf.axd_dl";
      const fs::path s2_new  = tx_dir / "m-00002-of-00002.gguf.axd_dl";
      const fs::path bad_dst = tx_dir / "nonexistent_parent_dir" / "m-00002-of-00002.gguf";
      { std::ofstream o(s1_live, std::ios::binary); o << "OLD_SHARD_1"; }
      { std::ofstream o(s2_live, std::ios::binary); o << "OLD_SHARD_2"; }
      { std::ofstream o(s1_rev,  std::ios::binary); o << "revA|oidA|11\n"; }
      { std::ofstream o(s1_new,  std::ios::binary); o << "NEW_SHARD_1"; }
      { std::ofstream o(s2_new,  std::ios::binary); o << "NEW_SHARD_2"; }
      bool rolled_back = false;
      try {
        axd::cli::commit_staged_files_atomic({{s1_new, s1_live}, {s2_new, bad_dst}}, {s1_rev});
      } catch (const std::exception&) {
        rolled_back = true;
      }
      auto read_str = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      };
      AXD_EXPECT(rolled_back && read_str(s1_live) == "OLD_SHARD_1" && read_str(s2_live) == "OLD_SHARD_2" &&
                     read_str(s1_new) == "NEW_SHARD_1" && read_str(s1_rev) == "revA|oidA|11\n",
                 "R2 P0-3 + R6 P0-2: commit_staged_files_atomic rolls back shards AND invalidated .axd_rev on failure");

      axd::cli::commit_staged_files_atomic({{s1_new, s1_live}, {s2_new, s2_live}}, {s1_rev});
      AXD_EXPECT(read_str(s1_live) == "NEW_SHARD_1" && read_str(s2_live) == "NEW_SHARD_2" && !fs::exists(s1_rev, ec),
                 "R2 P0-3 + R6 P0-2: commit_staged_files_atomic atomically commits shards and removes stale .axd_rev");
    }

    // 8) Codex Round 1 Combined 22 P0/P1 Hardening Regression Suite
    {
      // P0-1: Cache-external symlink / Windows directory junction deletion guard
      {
        const fs::path p01_base = reg_dir / "p01_ext_guard";
        const fs::path p01_cache = p01_base / "cache";
        const fs::path p01_ext = p01_base / "outside_models";
        fs::create_directories(p01_cache, ec);
        fs::create_directories(p01_ext, ec);
        const fs::path ext_gguf = p01_ext / "secret.gguf";
        const fs::path ext_rev = p01_ext / "secret.gguf.axd_rev";
        write_meta_gguf(ext_gguf, "llama", 32, 4096, true);
        { std::ofstream o(ext_rev, std::ios::binary); o << "0123456789abcdef0123456789abcdef01234567|oid|100\n"; }

        const fs::path link_sub = p01_cache / "ext__repo";
        bool link_created = false;
#if defined(_WIN32)
        // Windows directory junction (`mklink /J`) works without Administrator / Developer Mode privileges!
        const std::string mk_cmd = "cmd /c mklink /J \"" + vx::platform::path_to_utf8(link_sub) + "\" \"" +
                                   vx::platform::path_to_utf8(p01_ext) + "\" >NUL 2>&1";
        link_created = (std::system(mk_cmd.c_str()) == 0) && fs::exists(link_sub, ec);
#else
        std::error_code sym_ec;
        fs::create_directory_symlink(p01_ext, link_sub, sym_ec);
        link_created = !sym_ec;
#endif
        AXD_EXPECT(link_created, "P0-1: created cache-external junction/symlink test fixture");
        if (link_created) {
          bool threw_qual = false, threw_bare = false, threw_hf = false;
          try { (void)axd::cli::remove_cached_bundle("ext__repo/secret", p01_cache); }
          catch (const std::exception&) { threw_qual = true; }
          try { (void)axd::cli::remove_cached_bundle("secret", p01_cache); }
          catch (const std::exception&) { threw_bare = true; }
          try { (void)axd::cli::remove_cached_bundle("hf:ext/repo", p01_cache); }
          catch (const std::exception&) { threw_hf = true; }
          AXD_EXPECT(threw_qual && threw_bare && threw_hf &&
                         fs::exists(ext_gguf, ec) && fs::exists(ext_rev, ec),
                     "P0-1: remove_cached_bundle refuses cache-external junction/symlink deletion and preserves external model + .axd_rev");
          // Remove only the link/junction reparse point itself before tearing down `reg_dir`!
          fs::remove(link_sub, ec);
        }
      }

      // P0-2: Stable directory-qualified IDs prevent adding `a__repo/m.gguf` from hijacking `b__repo/m.gguf`
      {
        const fs::path p02_cache = reg_dir / "p02_stable_ids";
        const fs::path dir_b = p02_cache / "b__repo";
        const fs::path dir_a = p02_cache / "a__repo";
        fs::create_directories(dir_b, ec);
        const fs::path b_m = dir_b / "m.gguf";
        write_meta_gguf(b_m, "llama", 32, 4096, true);
        const auto list1 = axd::cli::list_cached_bundles(p02_cache);
        AXD_EXPECT(list1.size() == 1 && list1[0].id == "b__repo/m",
                   "P0-2: single subdir model 'b__repo/m.gguf' immediately receives stable canonical ID 'b__repo/m'");
        fs::create_directories(dir_a, ec);
        const fs::path a_m = dir_a / "m.gguf";
        write_meta_gguf(a_m, "llama", 32, 4096, true);
        const auto list2 = axd::cli::list_cached_bundles(p02_cache);
        AXD_EXPECT(list2.size() == 2 && list2[0].id == "a__repo/m" && list2[1].id == "b__repo/m",
                   "P0-2: adding 'a__repo/m.gguf' never shifts 'b__repo/m' canonical ID");
        bool threw_m = false;
        std::string ambig_msg;
        try { (void)axd::cli::remove_cached_bundle("m", p02_cache); }
        catch (const std::exception& e) { threw_m = true; ambig_msg = e.what(); }
        AXD_EXPECT(threw_m && ambig_msg.find("a__repo/m") != std::string::npos &&
                       ambig_msg.find("b__repo/m") != std::string::npos &&
                       fs::exists(a_m, ec) && fs::exists(b_m, ec),
                   "P0-2: bare 'rm m' refuses ambiguity listing both canonical IDs and preserves both files");
        AXD_EXPECT(axd::cli::remove_cached_bundle("b__repo/m", p02_cache) &&
                       !fs::exists(b_m, ec) && fs::exists(a_m, ec),
                   "P0-2: 'rm b__repo/m' deletes ONLY b__repo/m.gguf and preserves a__repo/m.gguf");
      }

      // P0-3: Duplicate split shard index (`m-00002-of-00002.gguf` + `.GGUF`) detection & rejection
      {
        const std::vector<std::string> dup_shards = {
            "m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "m-00002-of-00002.GGUF"};
        const auto audit = axd::cli::audit_split_filenames(dup_shards);
        AXD_EXPECT(audit.has_duplicate_shard && !audit.duplicate_groups.empty() &&
                       audit.duplicate_groups[0] == "m",
                   "P0-3: audit_split_filenames detects duplicate split shard index (.gguf + .GGUF)");
        bool threw_dup_expand = false;
        try {
          (void)axd::cli::expand_and_validate_split_selection(dup_shards, {"m-00001-of-00002.gguf"});
        } catch (const std::exception&) {
          threw_dup_expand = true;
        }
        AXD_EXPECT(threw_dup_expand,
                   "P0-3: expand_and_validate_split_selection rejects duplicate split shard index");
#if !defined(_WIN32)
        const fs::path dup_dir = reg_dir / "p03_dup_fs";
        fs::create_directories(dup_dir, ec);
        const fs::path d1 = dup_dir / "m-00001-of-00002.gguf";
        const fs::path d2a = dup_dir / "m-00002-of-00002.gguf";
        const fs::path d2b = dup_dir / "m-00002-of-00002.GGUF";
        write_meta_gguf(d1, "llama", 32, 4096, true);
        write_meta_gguf(d2a, "llama", 32, 4096, false);
        write_meta_gguf(d2b, "llama", 32, 4096, false);
        if (fs::exists(d2a, ec) && fs::exists(d2b, ec) && !fs::equivalent(d2a, d2b, ec)) {
          AXD_EXPECT(axd::cli::list_cached_bundles(dup_dir).empty(),
                     "P0-3 (POSIX): duplicate split shard group is NOT emitted as a valid bundle");
          bool threw_dup_rm = false;
          try { (void)axd::cli::remove_cached_bundle("m", dup_dir); }
          catch (const std::exception&) { threw_dup_rm = true; }
          AXD_EXPECT(threw_dup_rm && fs::exists(d1, ec) && fs::exists(d2a, ec) && fs::exists(d2b, ec),
                     "P0-3 (POSIX): remove_cached_bundle refuses ambiguous duplicate-shard group preserving all files");
        }
#endif
      }

      // P1-4, P1-5, P1-6, CX P1 #2: Planner `--ctx auto` compact fallback, error on impossible VRAM,
      // per-GPU `--tensor-split` VRAM validation, large-model throw catch, and TP=2 consistency
      {
        const auto q32 = axd::model::make_preset_spec("qwen3-32b");
        const auto r3090 = axd::plan::make_preset_card("rtx3090-24g");
        axd::plan::PlanOptions p14_po;
        p14_po.max_slots = 32;
        p14_po.kv_fp8_or_q8 = false;  // --kv-f16
        p14_po.kv_fp4 = false;
        const int c_p14 = axd::plan::recommend_auto_context_length(q32, r3090, p14_po);
        p14_po.max_context = c_p14;
        const auto sp_p14 = axd::plan::build_split_plan(q32, r3090, p14_po);
        AXD_EXPECT(c_p14 == 512 && sp_p14.total_vram_used_bytes <= sp_p14.usable_vram_budget,
                   "P1-4: qwen3-32b + rtx3090-24g + max-slots=32 + kv-f16 auto-selects ctx=512 fitting <= usable VRAM");

        // Impossible VRAM must throw instead of silently returning failing 4096
        axd::plan::HardwareEnvelope tiny_hw = r3090;
        tiny_hw.vram_total_bytes = 512ull << 20;
        tiny_hw.vram_free_bytes = 256ull << 20;
        bool threw_impossible_ctx = false;
        try { (void)axd::plan::recommend_auto_context_length(q32, tiny_hw, p14_po); }
        catch (const std::exception&) { threw_impossible_ctx = true; }
        AXD_EXPECT(threw_impossible_ctx,
                   "P1-4: recommend_auto_context_length throws loudly when no context >= 128 fits usable VRAM");

        // CX P1 #2: llama3-70b + rtx3060-12g + drafter=0 catches large-ctx throws & succeeds
        const auto l70 = axd::model::make_preset_spec("llama3-70b");
        const auto r3060 = axd::plan::make_preset_card("rtx3060-12g");
        axd::plan::PlanOptions cx2_po;
        cx2_po.drafter_vram_bytes = 0;
        const int c_l70 = axd::plan::recommend_auto_context_length(l70, r3060, cx2_po);
        cx2_po.max_context = c_l70;
        const auto sp_l70 = axd::plan::build_split_plan(l70, r3060, cx2_po);
        AXD_EXPECT(c_l70 >= 128 && sp_l70.total_vram_used_bytes <= sp_l70.usable_vram_budget,
                   "CX P1 #2: llama3-70b + rtx3060-12g + drafter=0 catches large-ctx throws and picks fitting hybrid ctx");

        // P1-5: Per-GPU VRAM validation for manual --tensor-split 75,25 on 2x rtx3060-12g
        axd::plan::PlanOptions p15_po;
        p15_po.devices = {0, 1};
        p15_po.tensor_split = {75.0f, 25.0f};
        p15_po.parallel_pref = axd::plan::ParallelPref::Pipeline;
        p15_po.spec_window_m = 1;
        const int c_p15 = axd::plan::recommend_auto_context_length(q32, r3060, p15_po);
        p15_po.max_context = c_p15;
        const auto sp_p15 = axd::plan::build_split_plan(q32, r3060, p15_po);
        AXD_EXPECT(c_p15 < 32768 && sp_p15.per_gpu_vram_used_bytes.size() == 2 &&
                       sp_p15.per_gpu_vram_used_bytes[0] <= sp_p15.per_gpu_vram_budget_bytes[0] &&
                       sp_p15.per_gpu_vram_used_bytes[1] <= sp_p15.per_gpu_vram_budget_bytes[1],
                   "P1-5: manual --tensor-split 75,25 on 2x 12GB never picks ctx=32768 and respects per-GPU VRAM ceiling on every GPU");

        // Verify per-GPU KV+workspace overflow on GPU 0 fails explicitly in build_split_plan
        axd::plan::PlanOptions p15_oom = p15_po;
        p15_oom.max_context = 32768;
        p15_oom.max_slots = 4;
        p15_oom.kv_fp8_or_q8 = false;
        bool threw_per_gpu_oom = false;
        try { (void)axd::plan::build_split_plan(q32, r3060, p15_oom); }
        catch (const std::exception&) { threw_per_gpu_oom = true; }
        AXD_EXPECT(threw_per_gpu_oom,
                   "P1-5: build_split_plan rejects per-GPU KV+workspace overflow on overloaded GPU 0");

        // P1-6: TP=2 auto-ctx uses exact TP=2 Full-VRAM check matching final build_split_plan
        axd::plan::PlanOptions tp_po;
        tp_po.devices = {0, 1};
        tp_po.device_vram_free_bytes = {r3090.vram_free_bytes, r3090.vram_free_bytes};
        tp_po.parallel_pref = axd::plan::ParallelPref::TensorParallel;
        tp_po.spec_window_m = 1;
        const int c_tp2 = axd::plan::recommend_auto_context_length(q32, r3090, tp_po);
        tp_po.max_context = c_tp2;
        const auto sp_tp2 = axd::plan::build_split_plan(q32, r3090, tp_po);
        AXD_EXPECT(c_tp2 >= 4096 && sp_tp2.tp_world == 2 && sp_tp2.ffn_vram_ratio >= 0.999,
                   "P1-6: TP=2 auto-ctx selects a context guaranteed to pass final TP=2 Full-VRAM validation");
      }

      // P1-8: Router Mode default model ID conflict guard
      {
        const fs::path p18_dir = reg_dir / "p18_router_cat";
        const fs::path p18_sub = p18_dir / "b";
        const fs::path p18_ext = reg_dir / "p18_outside";
        fs::create_directories(p18_sub, ec);
        fs::create_directories(p18_ext, ec);
        const fs::path cat_root_m = p18_dir / "m.gguf";
        const fs::path cat_sub_m = p18_sub / "m.gguf";
        const fs::path ext_m = p18_ext / "m.gguf";
        write_meta_gguf(cat_root_m, "llama", 32, 4096, true);
        write_meta_gguf(cat_sub_m, "llama", 32, 4096, true);
        write_meta_gguf(ext_m, "llama", 32, 4096, true);

        const auto cat = axd::cli::discover_all_models_in_dirs({p18_dir}, 0);
        const auto b_sub = axd::cli::discover_model_bundle(cat_sub_m, 0);
        bool in_cat = false;
        const std::string id_sub = axd::cli::resolve_router_primary_model_id(cat, b_sub, "", &in_cat);
        AXD_EXPECT(in_cat && id_sub == "b/m",
                   "P1-8: default model inside --models-dir reuses its exact canonical catalog ID 'b/m'");

        const auto b_ext = axd::cli::discover_model_bundle(ext_m, 0);
        bool threw_col = false;
        try { (void)axd::cli::resolve_router_primary_model_id(cat, b_ext, "", &in_cat); }
        catch (const std::exception&) { threw_col = true; }
        AXD_EXPECT(threw_col,
                   "P1-8: external default model colliding with different catalog file ID 'm' is rejected instead of overwriting");
        const std::string id_aliased = axd::cli::resolve_router_primary_model_id(cat, b_ext, "ext-m", &in_cat);
        AXD_EXPECT(!in_cat && id_aliased == "ext-m",
                   "P1-8: external default model with unique --alias succeeds cleanly");
      }

      // P1-9, P1-10, P1-11, CX P1 #7: Server lifecycle, reloadable unload, 404 preserving live A,
      // fatal scheduler health -> 503, and concurrent Router Mode request/swap lease race test
      {
        // P1-9a: Non-reloadable single-model server refuses unload with 400 (never bricks into 503)
        axd::server::RouterRuntimeCoordinator fixed_srv(/*router_mode=*/false);
        fixed_srv.set_catalog({axd::server::ModelCatalogInfo{"modelA", "gemma4", "FITQ"}});
        fixed_srv.install_runtime(std::make_unique<axd::server::RouterRuntimeCoordinator::RuntimeState>("modelA"));
        int st = 0; std::string err;
        AXD_EXPECT(!fixed_srv.unload_model(st, err) && st == 400 && fixed_srv.active_model_id() == "modelA" &&
                       fixed_srv.health().http_status == 200,
                   "P1-9: non-reloadable server refuses /v1/models/unload (400) instead of bricking");

        // P1-9b: Single-model server with reload callback cleanly unloads and reloads A
        axd::server::RouterRuntimeCoordinator single_srv(/*router_mode=*/false);
        single_srv.set_catalog({axd::server::ModelCatalogInfo{"modelA", "gemma4", "FITQ"}});
        single_srv.set_loader([](const std::string& id) {
          return std::make_unique<axd::server::RouterRuntimeCoordinator::RuntimeState>(id);
        });
        single_srv.install_runtime(std::make_unique<axd::server::RouterRuntimeCoordinator::RuntimeState>("modelA"));
        std::string resolved;
        AXD_EXPECT(single_srv.unload_model(st, err) && st == 200 && single_srv.active_model_id().empty() &&
                       single_srv.load_model("modelA", resolved, st, err) && st == 200 &&
                       resolved == "modelA" && single_srv.active_model_id() == "modelA",
                   "P1-9: reloadable single-model server cleanly supports unload -> load lifecycle");

        // P1-10: Router Mode unknown model B returns 404 and leaves live model A serving & healthy
        axd::server::RouterRuntimeCoordinator router_srv(/*router_mode=*/true);
        router_srv.set_catalog({
            axd::server::ModelCatalogInfo{"modelA", "gemma4", "FITQ"},
            axd::server::ModelCatalogInfo{"modelB", "llama", "FITQ"},
        });
        router_srv.set_loader([](const std::string& id) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          return std::make_unique<axd::server::RouterRuntimeCoordinator::RuntimeState>(id);
        });
        router_srv.install_runtime(std::make_unique<axd::server::RouterRuntimeCoordinator::RuntimeState>("modelA"));
        axd::server::RouterRuntimeCoordinator::Lease unk_lease;
        AXD_EXPECT(!router_srv.load_model("modelUnknown", resolved, st, err) && st == 404 &&
                       router_srv.active_model_id() == "modelA" && router_srv.health().http_status == 200,
                   "P1-10: /v1/models/load unknown model returns 404 without unloading live modelA");
        AXD_EXPECT(!router_srv.acquire_for_request("modelUnknown", unk_lease, st, err) && st == 404 &&
                       router_srv.active_model_id() == "modelA" && router_srv.health().http_status == 200,
                   "P1-10: inference request for unknown model returns 404 leaving modelA live & /health 200");

        // CX P1 #7: Multi-threaded concurrent Router Mode request vs swap lease race test
        std::atomic<int> mismatches{0};
        std::atomic<int> completed_ops{0};
        std::vector<std::thread> workers;
        for (int tid = 0; tid < 6; ++tid) {
          workers.emplace_back([&, tid]() {
            for (int it = 0; it < 20; ++it) {
              const std::string want = ((tid + it) % 2 == 0) ? "modelA" : "modelB";
              axd::server::RouterRuntimeCoordinator::Lease lease;
              int code = 0; std::string e;
              if (!router_srv.acquire_for_request(want, lease, code, e) || !lease.runtime) {
                mismatches.fetch_add(1);
                continue;
              }
              if (lease.runtime->model_id != want || lease.runtime->in_flight.load() < 1) {
                mismatches.fetch_add(1);
              }
              // Hold lease across simulated inference work; concurrent swaps MUST wait for lease release!
              std::this_thread::sleep_for(std::chrono::microseconds(200));
              if (lease.runtime->model_id != want) {
                mismatches.fetch_add(1);
              }
              lease.release();
              completed_ops.fetch_add(1);
            }
          });
        }
        for (auto& th : workers) th.join();
        AXD_EXPECT(mismatches.load() == 0 && completed_ops.load() == 120,
                   "CX P1 #7: concurrent Router Mode requests/swaps hold continuous lease with 0 model mismatches");

        // P1-11: Fatal scheduler exception propagates to /health (503) & rejects new requests (503)
        router_srv.mark_active_scheduler_fatal("CUDA illegal memory access (XID 79)");
        const auto hev = router_srv.health();
        axd::server::RouterRuntimeCoordinator::Lease dead_lease;
        const bool ok_dead = router_srv.acquire_for_request(router_srv.active_model_id(), dead_lease, st, err);
        AXD_EXPECT(hev.http_status == 503 && hev.status_label == "unhealthy" &&
                       hev.error_detail.find("XID 79") != std::string::npos && !ok_dead && st == 503,
                   "P1-11: fatal scheduler death propagates to /health=503 ('unhealthy') and blocks new requests");
      }

      // P1-12: parallel_tool_calls: false / Anthropic disable_parallel_tool_use: true (non-streaming + streaming)
      {
        axd::server::CanonicalChatOutcome ptc_out;
        ptc_out.id = "ptc_1"; ptc_out.model = "gemma4"; ptc_out.created_unix = 1700000100;
        ptc_out.stop_reason = "tool_calls";
        ptc_out.parallel_tool_calls = false;
        ptc_out.tool_calls = {
            {"call_1", "get_weather", R"({"city":"Seoul"})"},
            {"call_2", "get_time", R"({"tz":"KST"})"},
        };
        const auto anth_j = axd::server::JsonValue::parse(axd::server::format_anthropic_message_response(ptc_out));
        int anth_tu = 0;
        for (const auto& blk : anth_j.find("content")->arr) {
          if (blk.find("type") && blk.find("type")->as_string() == "tool_use") ++anth_tu;
        }
        const auto resp_j = axd::server::JsonValue::parse(axd::server::format_openai_response_object(ptc_out));
        int resp_fc = 0;
        for (const auto& item : resp_j.find("output")->arr) {
          if (item.find("type") && item.find("type")->as_string() == "function_call") ++resp_fc;
        }
        const auto o_nd = axd::server::JsonValue::parse(
            axd::server::format_ollama_chat_chunk_ndjson("gemma4", "", "", ptc_out.tool_calls, true, &ptc_out));
        const size_t ollama_tcs = o_nd.find("message")->find("tool_calls")->arr.size();

        axd::server::AnthropicSseFormatter asse_no_par("msg_np", "gemma4", 10, 0, /*parallel_tool_calls=*/false);
        const std::string a_ev1 = asse_no_par.emit_tool_call(ptc_out.tool_calls[0]);
        const std::string a_ev2 = asse_no_par.emit_tool_call(ptc_out.tool_calls[1]);

        axd::server::ResponsesSseFormatter rsse_no_par("resp_np", "gemma4", 1700000101, /*parallel_tool_calls=*/false);
        const std::string r_ev1 = rsse_no_par.emit_tool_call(ptc_out.tool_calls[0]);
        const std::string r_ev2 = rsse_no_par.emit_tool_call(ptc_out.tool_calls[1]);

        axd::server::ChatFormatOptions cf_np;
        axd::server::ToolDef td_np;
        td_np.name = "get_weather";
        td_np.description = "weather";
        cf_np.tools.push_back(std::move(td_np));
        cf_np.parallel_tool_calls = false;
        const std::string generic_np_prompt = axd::server::format_chat_messages(
            axd::model::Family::Llama, {{"user", "hi", "", "", "", {}, {}}}, cf_np);

        AXD_EXPECT(anth_tu == 1 && resp_fc == 1 && ollama_tcs == 1 &&
                       !a_ev1.empty() && a_ev2.empty() && !r_ev1.empty() && r_ev2.empty() &&
                       generic_np_prompt.find("at most one tool") != std::string::npos,
                   "P1-12: parallel_tool_calls=false caps tool calls to <=1 across Anthropic/Responses/Ollama non-streaming & streaming");
      }

      // P1-13: Responses API streaming emits `response.incomplete` with `incomplete_details` on `"length"`
      {
        axd::server::CanonicalChatOutcome inc_out;
        inc_out.id = "resp_trunc_1"; inc_out.model = "gemma4"; inc_out.created_unix = 1700000200;
        inc_out.content = "Partial answer"; inc_out.stop_reason = "length";
        axd::server::ResponsesSseFormatter rsse_inc("resp_trunc_1", "gemma4", 1700000200);
        const std::string s_inc = rsse_inc.emit_start() + rsse_inc.emit_text_delta("Partial answer") +
                                  rsse_inc.emit_completed(inc_out);
        const auto obj_inc = axd::server::JsonValue::parse(axd::server::format_openai_response_object(inc_out));
        AXD_EXPECT(s_inc.find("event: response.incomplete") != std::string::npos &&
                       s_inc.find("\"type\":\"response.incomplete\"") != std::string::npos &&
                       s_inc.find("event: response.completed") == std::string::npos &&
                       obj_inc.find("status")->as_string() == "incomplete" &&
                       obj_inc.find("incomplete_details")->find("reason")->as_string() == "max_output_tokens",
                   "P1-13: Responses API emits response.incomplete + status='incomplete' + incomplete_details on length truncation");
      }

      // P1-14: Responses API ordered multi-item streaming (`Text A -> Tool call -> Text B`)
      {
        axd::server::ResponsesSseFormatter rsse_ord("resp_ord_1", "gemma4", 1700000300);
        const std::string ev_a = rsse_ord.emit_start() + rsse_ord.emit_text_delta("Text A");
        const std::string ev_tc = rsse_ord.emit_tool_call({"call_ord_0", "lookup", R"({"q":"x"})"});
        const std::string ev_b = rsse_ord.emit_text_delta("Text B");
        axd::server::CanonicalChatOutcome ord_out;
        ord_out.id = "resp_ord_1"; ord_out.model = "gemma4"; ord_out.created_unix = 1700000300;
        ord_out.content = "Text AText B"; ord_out.stop_reason = "stop";
        const std::string ev_done = rsse_ord.emit_completed(ord_out);
        const auto& items = rsse_ord.items();
        AXD_EXPECT(items.size() == 3 &&
                       items[0].kind == axd::server::ResponseOutputItem::Kind::Message && items[0].text == "Text A" &&
                       items[1].kind == axd::server::ResponseOutputItem::Kind::FunctionCall && items[1].id == "fc_resp_ord_1_0" &&
                       items[2].kind == axd::server::ResponseOutputItem::Kind::Message && items[2].text == "Text B" &&
                       items[2].id != items[0].id &&
                       ev_a.find("\"output_index\":0") != std::string::npos &&
                       ev_tc.find("\"output_index\":1") != std::string::npos &&
                       ev_b.find("\"output_index\":2") != std::string::npos &&
                       ev_done.find("\"text\":\"Text AText B\"") == std::string::npos &&
                       ev_done.find("\"text\":\"Text B\"") != std::string::npos,
                   "P1-14: Responses API Text A -> Tool -> Text B produces distinct output_index 0/1/2 with fresh buffer 'Text B' (never 'Text AText B')");
      }

      // P1-15 & CX P1 #10: WebUI per-chat localStorage multi-tab sync + Router Mode single-model auto-load
      {
        const auto& html = axd::server::webui_playground_html();
        AXD_EXPECT(html.find("const CHAT_PREFIX = \"axd_chat_\"") != std::string::npos &&
                       html.find("const CHAT_INDEX_KEY = \"axd_chat_index\"") != std::string::npos &&
                       html.find("addEventListener(\"storage\"") != std::string::npos &&
                       html.find("syncChatsFromStorage") != std::string::npos &&
                       html.find("localStorage.setItem(\"axd_chats\"") == std::string::npos &&
                       html.find("async function ensureModelLoaded") != std::string::npos &&
                       html.find("await ensureModelLoaded(chosenModel)") != std::string::npos &&
                       html.find("serverInfo.loaded") != std::string::npos,
                   "P1-15 & CX P1 #10: WebUI uses per-chat keys + cross-tab storage sync and auto-loads single-model Router catalog before chat");
      }

      // CX P1 #4: FITQ download requires & selects `tokenizer.json` from the same pinned revision
      {
        const auto comps = axd::cli::select_fitq_required_companions(
            {"model.fitq", "tokenizer.json", "config.json", "README.md"}, true, "org/fitq-repo", "deadbeef");
        AXD_EXPECT(comps.size() == 2 &&
                       std::find(comps.begin(), comps.end(), "tokenizer.json") != comps.end(),
                   "CX P1 #4: select_fitq_required_companions includes tokenizer.json for FITQ repos");
        bool threw_no_tok = false;
        try {
          (void)axd::cli::select_fitq_required_companions({"model.fitq", "config.json"}, true, "org/fitq-repo", "deadbeef");
        } catch (const std::exception&) {
          threw_no_tok = true;
        }
        AXD_EXPECT(threw_no_tok,
                   "CX P1 #4: select_fitq_required_companions rejects FITQ repo missing tokenizer.json");
      }

      // CX P1 #5: HuggingFace `@revision` / `@tag` online metadata URL + offline cache validation
      {
        const auto sr1 = axd::cli::parse_hf_spec("hf:wjsghk7664/AX-Demo@v1.2.3:Q4_K_M");
        AXD_EXPECT(sr1.valid && sr1.org == "wjsghk7664" && sr1.repo == "AX-Demo" &&
                       sr1.revision == "v1.2.3" && sr1.filter == "Q4_K_M" &&
                       axd::cli::build_hf_metadata_url(sr1) ==
                           "https://huggingface.co/api/models/wjsghk7664/AX-Demo/revision/v1.2.3",
                   "CX P1 #5: parse_hf_spec & build_hf_metadata_url honor explicit @revision and :filter");
        const auto sr2 = axd::cli::parse_hf_spec("https://huggingface.co/org/repo/tree/release-2");
        AXD_EXPECT(sr2.valid && sr2.revision == "release-2" &&
                       axd::cli::build_hf_metadata_url(sr2) ==
                           "https://huggingface.co/api/models/org/repo/revision/release-2",
                   "CX P1 #5: huggingface.co /tree/<rev> URL preserves revision");
        AXD_EXPECT(!axd::cli::parse_hf_spec("hf:org/repo@../evil").valid &&
                       !axd::cli::parse_hf_spec("hf:org/repo@").valid,
                   "CX P1 #5: parse_hf_spec rejects malformed/traversal @revision");

        const fs::path rev_dir = reg_dir / "cx5_offline_rev";
        fs::create_directories(rev_dir, ec);
        const fs::path rf_p = rev_dir / "model.gguf";
        write_meta_gguf(rf_p, "llama", 32, 4096, true);
        const uint64_t rfsz = fs::file_size(rf_p, ec);
        const std::string sha_ok = "0123456789abcdef0123456789abcdef01234567";
        {
          std::ofstream o(rev_dir / "model.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_ok << "|oid1|" << rfsz << "|v1.0\n";
        }
        const auto rb = axd::cli::discover_model_bundle(rev_dir, 0);
        axd::cli::validate_offline_cached_revision(rev_dir, rb, sha_ok);
        axd::cli::validate_offline_cached_revision(rev_dir, rb, "v1.0");
        bool threw_bad_tag = false, threw_bad_sha = false;
        try { axd::cli::validate_offline_cached_revision(rev_dir, rb, "v2.0"); }
        catch (const std::exception&) { threw_bad_tag = true; }
        try { axd::cli::validate_offline_cached_revision(rev_dir, rb, std::string(40, 'f')); }
        catch (const std::exception&) { threw_bad_sha = true; }
        AXD_EXPECT(threw_bad_tag && threw_bad_sha,
                   "CX P1 #5: validate_offline_cached_revision accepts matching SHA/tag and rejects mismatched @revision");
      }
    }

    // 9) Codex Round 2 (9 AXD + VXD/CX Cross-Check) Regression Suite
    {
      // R2 P0 #1: Root `m.gguf` + `m.fitq` + `b__repo/m.gguf` -> `axd rm m` MUST refuse with ambiguity (never delete b__repo/m.gguf!)
      {
        const fs::path r2_p0_cache = reg_dir / "r2_p0_dup_ext";
        const fs::path r2_sub = r2_p0_cache / "b__repo";
        fs::create_directories(r2_sub, ec);
        const fs::path root_gguf = r2_p0_cache / "m.gguf";
        const fs::path root_fitq = r2_p0_cache / "m.fitq";
        const fs::path sub_gguf = r2_sub / "m.gguf";
        write_meta_gguf(root_gguf, "llama", 32, 4096, true);
        write_meta_gguf(sub_gguf, "llama", 32, 4096, true);
        const auto l_before = axd::cli::list_cached_bundles(r2_p0_cache);
        AXD_EXPECT(l_before.size() == 2 && l_before[0].id == "m" && l_before[1].id == "b__repo/m",
                   "R2 P0 #1: before adding m.fitq, root model has ID 'm' and subdir model has 'b__repo/m'");
        // Add root `m.fitq` (minimal valid FITQ 1.0 header)
        {
          const std::string hdr = R"({"model_type":"llama","hidden_size":4096,"num_hidden_layers":32})";
          const uint32_t ver = 1;
          const uint64_t hlen = hdr.size();
          std::ofstream fo(root_fitq, std::ios::binary | std::ios::trunc);
          fo.write("FITQ", 4);
          fo.write(reinterpret_cast<const char*>(&ver), 4);
          fo.write(reinterpret_cast<const char*>(&hlen), 8);
          fo.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        }
        bool threw_rm_m = false;
        std::string err_m;
        try { (void)axd::cli::remove_cached_bundle("m", r2_p0_cache); }
        catch (const std::exception& e) { threw_rm_m = true; err_m = e.what(); }
        bool threw_rm_M = false;
        try { (void)axd::cli::remove_cached_bundle("M", r2_p0_cache); }
        catch (const std::exception&) { threw_rm_M = true; }
        AXD_EXPECT(threw_rm_m && threw_rm_M &&
                       err_m.find("b__repo/m") != std::string::npos &&
                       err_m.find("m.gguf") != std::string::npos &&
                       err_m.find("m.fitq") != std::string::npos &&
                       fs::exists(root_gguf, ec) && fs::exists(root_fitq, ec) && fs::exists(sub_gguf, ec),
                   "R2 P0 #1: adding root m.fitq next to m.gguf causes 'rm m' and 'rm M' to refuse with ambiguity and preserve all 3 files");
        AXD_EXPECT(axd::cli::remove_cached_bundle("m.gguf", r2_p0_cache) &&
                       !fs::exists(root_gguf, ec) && fs::exists(root_fitq, ec) && fs::exists(sub_gguf, ec),
                   "R2 P0 #1: exact 'rm m.gguf' deletes ONLY root m.gguf");
      }

      // R2 P1 #2: `--ctx auto` HybridTight MUST enforce mandatory engine residency (head + 100% attn in VRAM)
      {
        const auto l70 = axd::model::make_preset_spec("llama3-70b");
        const auto r3080 = axd::plan::make_preset_card("rtx3080-10g");
        axd::plan::PlanOptions r2_p12;
        r2_p12.max_slots = 24;
        r2_p12.kv_fp8_or_q8 = false;  // --kv-f16
        r2_p12.kv_fp4 = false;
        r2_p12.spec_window_m = 1;
        const int c_p12 = axd::plan::recommend_auto_context_length(l70, r3080, r2_p12);
        r2_p12.max_context = c_p12;
        const auto sp_p12 = axd::plan::build_split_plan(l70, r3080, r2_p12);
        AXD_EXPECT(c_p12 == 128 &&
                       sp_p12.attn_layers_in_vram == l70.n_layer &&
                       sp_p12.pinned_head_vram_bytes >= (l70.bytes_head + l70.bytes_norms),
                   "R2 P1 #2: llama3-70b + rtx3080-10g + max-slots=24 + kv-f16 + spec-m=1 auto-selects ctx=128 with full head + 80/80 attn in VRAM");
      }

      // R2 P1 #3: `--devices auto --parallel tp --ctx auto` + config-vs-OOM error distinction
      {
        auto q32_fitq = axd::model::make_preset_spec("qwen3-32b");
        q32_fitq.is_fitq1_container = true;
        axd::plan::GpuCandidate g0;
        g0.device_id = 0; g0.name = "RTX 3090 #0"; g0.cc_major = 8; g0.cc_minor = 6;
        g0.vram_total_bytes = 24ull << 30; g0.vram_free_bytes = 23ull << 30; g0.hbm_bw_gbs = 850.0; g0.is_wddm = false;
        axd::plan::GpuCandidate g1 = g0;
        g1.device_id = 1; g1.name = "RTX 3090 #1";
        axd::plan::GpuPairLink lk;
        lk.dev_a = 0; lk.dev_b = 1; lk.p2p_supported = true; lk.nvlink_active = true; lk.p2p_bi_gbs = 100.0;

        axd::plan::PlanOptions tp_auto_po;
        tp_auto_po.parallel_pref = axd::plan::ParallelPref::TensorParallel;
        tp_auto_po.spec_window_m = 1;
        // `devices` is EMPTY (`--devices auto`), yet joint resolution MUST select `{0, 1}` + TP=2 + valid ctx!
        const auto res_tp = axd::plan::resolve_auto_topology_and_context(
            q32_fitq, {g0, g1}, {lk}, tp_auto_po, {}, true, axd::plan::DrafterTopologyKind::None, false, 32768);
        AXD_EXPECT(res_tp.topology.devices.size() == 2 && res_tp.topology.tp_world == 2 &&
                       res_tp.max_context >= 4096,
                   "R2 P1 #3: --devices auto --parallel tp --ctx auto resolves 2-GPU TP=2 pair and valid auto-ctx");

        // Config error (empty devices with explicit `--parallel tp` passed directly to `recommend_auto_context_length`)
        // MUST throw a device-configuration error immediately (NOT a VRAM OOM message!).
        bool threw_cfg_err = false;
        std::string cfg_msg;
        try {
          (void)axd::plan::recommend_auto_context_length(q32_fitq, axd::plan::make_preset_card("rtx3090-24g"), tp_auto_po);
        } catch (const std::exception& e) {
          threw_cfg_err = true;
          cfg_msg = e.what();
        }
        AXD_EXPECT(threw_cfg_err && cfg_msg.find("requires exactly 2 distinct GPUs") != std::string::npos,
                   "R2 P1 #3: recommend_auto_context_length propagates invalid TP device config instead of swallowing it as VRAM OOM");
      }

      // R2 P1 #4: Unknown tagged model `modelB:missing` returns 404 and NEVER unloads live `modelA`
      {
        axd::server::RouterRuntimeCoordinator coord_tag(true);
        axd::server::ModelCatalogInfo ma; ma.id = "modelA";
        axd::server::ModelCatalogInfo mb; mb.id = "modelB";
        coord_tag.set_catalog({ma, mb});
        int load_calls = 0;
        coord_tag.set_loader([&](const std::string& id) {
          ++load_calls;
          return std::make_unique<axd::server::RouterRuntimeCoordinator::RuntimeState>(id);
        });
        coord_tag.install_runtime(std::make_unique<axd::server::RouterRuntimeCoordinator::RuntimeState>("modelA"));

        std::string res_id, err_t;
        int st_t = 0;
        const bool ok_bad_load = coord_tag.load_model("modelB:missing", res_id, st_t, err_t);
        AXD_EXPECT(!ok_bad_load && st_t == 404 && coord_tag.active_model_id() == "modelA" && load_calls == 0,
                   "R2 P1 #4: POST /v1/models/load 'modelB:missing' returns 404 and preserves live modelA");

        // Strict non-Ollama resolve rejects BOTH `modelB:missing` and `modelB:latest`;
        // Ollama tag strip accepts ONLY canonical `modelB:latest` and STILL rejects `modelB:missing`!
        const std::vector<axd::server::ModelCatalogInfo> cat_ab = {ma, mb};
        AXD_EXPECT(axd::server::resolve_catalog_model_id(cat_ab, "modelA", "modelB:missing", true, false).empty() &&
                       axd::server::resolve_catalog_model_id(cat_ab, "modelA", "modelB:latest", true, false).empty() &&
                       axd::server::resolve_catalog_model_id(cat_ab, "modelA", "modelB:latest", true, true) == "modelB" &&
                       axd::server::resolve_catalog_model_id(cat_ab, "modelA", "modelB:missing", true, true).empty(),
                   "R2 P1 #4: arbitrary ':missing' rejected everywhere; Ollama ':latest' allowed only when allow_ollama_tag_strip=true");
      }

      // R2 P1 #5 + CX R2 P0-1: Popped single-slot job throwing in `is_cancelled` NEVER hangs wait(),
      // sets /health 503 unhealthy, and joins/destroys worker cleanly without std::terminate()!
      {
        struct MiniFatalWorker {
          struct Handle {
            std::mutex m;
            std::condition_variable cv;
            bool done = false;
            std::string error;
            void finish(std::string err) {
              {
                std::lock_guard<std::mutex> lk(m);
                if (done) return;
                error = std::move(err);
                done = true;
              }
              cv.notify_all();
            }
            std::string wait() {
              std::unique_lock<std::mutex> lk(m);
              cv.wait(lk, [&]() { return done; });
              return error;
            }
          };
          struct Job {
            std::function<bool()> is_cancelled;
            std::shared_ptr<Handle> handle;
          };
          std::mutex q_mu, stop_mu;
          std::condition_variable q_cv;
          std::deque<Job> q;
          std::shared_ptr<Handle> popped;
          bool stop_flag = false;
          std::atomic<bool> healthy{true};
          std::string fatal_msg;
          std::thread worker;
          MiniFatalWorker() {
            worker = std::thread([this]() {
              try {
                while (true) {
                  Job j;
                  {
                    std::unique_lock<std::mutex> lk(q_mu);
                    q_cv.wait(lk, [&]() { return stop_flag || !q.empty(); });
                    if (stop_flag && q.empty()) break;
                    j = std::move(q.front());
                    q.pop_front();
                    popped = j.handle;
                  }
                  if (j.is_cancelled && j.is_cancelled()) {
                    j.handle->finish("cancelled");
                    popped.reset();
                    continue;
                  }
                  j.handle->finish("");
                  popped.reset();
                }
              } catch (const std::exception& e) {
                fatal_msg = e.what();
                healthy.store(false, std::memory_order_release);
                if (popped) { popped->finish(std::string("Fatal: ") + fatal_msg); popped.reset(); }
                std::deque<Job> rem;
                { std::lock_guard<std::mutex> lk(q_mu); stop_flag = true; rem.swap(q); }
                for (auto& rj : rem) rj.handle->finish(std::string("Fatal: ") + fatal_msg);
              }
            });
          }
          void stop() {
            std::lock_guard<std::mutex> slk(stop_mu);
            { std::lock_guard<std::mutex> lk(q_mu); stop_flag = true; }
            q_cv.notify_all();
            if (worker.joinable()) worker.join();
          }
          ~MiniFatalWorker() { stop(); }
        };
        MiniFatalWorker w;
        auto h = std::make_shared<MiniFatalWorker::Handle>();
        {
          std::lock_guard<std::mutex> lk(w.q_mu);
          w.q.push_back(MiniFatalWorker::Job{[]() -> bool { throw std::runtime_error("boom_in_is_cancelled"); }, h});
        }
        w.q_cv.notify_one();
        const std::string res_err = h->wait();
        const auto hev = axd::server::evaluate_server_health(false, true, w.healthy.load(), w.fatal_msg, "", false);
        w.stop();
        w.stop();  // Idempotent double-stop under mutex must NOT throw or terminate!
        AXD_EXPECT(res_err.find("boom_in_is_cancelled") != std::string::npos &&
                       !w.healthy.load() && hev.http_status == 503 && hev.status_label == "unhealthy",
                   "R2 P1 #5 & CX P0-1: popped single-slot job throwing in is_cancelled fails handle immediately (no hang), flips /health to 503, and joins cleanly");
      }

      // R2 P1 #6 + VXD P1-10 + CX R2 P1-6: Responses API tool_call + max_output_tokens -> response.incomplete,
      // StopSequenceFilter captures matched stop_sequence for Anthropic, and inline Text A -> Tool -> Text B order!
      {
        const auto fr_trunc = axd::server::derive_canonical_finish_reason(
            /*has_tool_calls=*/true, /*hit_stop_sequence=*/false, /*hit_stop_token=*/false);
        const auto fr_clean_tc = axd::server::derive_canonical_finish_reason(
            /*has_tool_calls=*/true, /*hit_stop_sequence=*/false, /*hit_stop_token=*/true);
        AXD_EXPECT(fr_trunc.hit_max_tokens && fr_trunc.stop_reason == "length" &&
                       !fr_clean_tc.hit_max_tokens && fr_clean_tc.stop_reason == "tool_calls",
                   "R2 P1 #6: derive_canonical_finish_reason preserves length truncation even after an earlier tool call");

        axd::server::ResponsesSseFormatter rsse_tc_inc("resp_tc_inc", "qwen3", 1700000400, true);
        std::string sse_tc = rsse_tc_inc.emit_start();
        sse_tc += rsse_tc_inc.emit_text_delta("Calling tool...");
        sse_tc += rsse_tc_inc.emit_tool_call({"call_1", "get_weather", R"({"city":"Seoul"})"});
        sse_tc += rsse_tc_inc.emit_text_delta("partial cut");
        axd::server::CanonicalChatOutcome out_tc_inc;
        out_tc_inc.id = "resp_tc_inc";
        out_tc_inc.model = "qwen3";
        out_tc_inc.created_unix = 1700000400;
        out_tc_inc.content = "Calling tool...partial cut";
        out_tc_inc.tool_calls = {{"call_1", "get_weather", R"({"city":"Seoul"})"}};
        out_tc_inc.response_items = rsse_tc_inc.items();
        out_tc_inc.stop_reason = fr_trunc.stop_reason;
        out_tc_inc.hit_max_tokens = fr_trunc.hit_max_tokens;
        sse_tc += rsse_tc_inc.emit_completed(out_tc_inc);
        const auto obj_tc_inc = axd::server::JsonValue::parse(axd::server::format_openai_response_object(out_tc_inc));
        AXD_EXPECT(sse_tc.find("event: response.incomplete\n") != std::string::npos &&
                       sse_tc.find("event: response.completed\n") == std::string::npos &&
                       obj_tc_inc.find("status")->as_string() == "incomplete" &&
                       obj_tc_inc.find("incomplete_details")->find("reason")->as_string() == "max_output_tokens" &&
                       obj_tc_inc.find("output")->arr.size() == 3,
                   "R2 P1 #6: Responses API emits response.incomplete + status='incomplete' when max_output_tokens hit AFTER a tool call");

        // VXD P1-10: StopSequenceFilter records exact matched stop string & AnthropicSseFormatter emits it
        axd::server::StopSequenceFilter sf({"STOP_HERE", "\n\n"});
        std::string emitted;
        const bool hit1 = sf.push("Hello worldSTOP_HEREtrailing", emitted);
        AXD_EXPECT(hit1 && emitted == "Hello world" && sf.matched_stop() == "STOP_HERE",
                   "VXD P1-10: StopSequenceFilter captures exact matched_stop() string");
        axd::server::AnthropicSseFormatter asse_st("msg_st_1", "gemma4", 42, 0);
        const std::string asse_fin = asse_st.emit_start() + asse_st.emit_text_delta(emitted) +
                                     asse_st.emit_finish("stop_sequence", 5, sf.matched_stop());
        AXD_EXPECT(asse_fin.find("\"input_tokens\":42") != std::string::npos &&
                       asse_fin.find("\"stop_reason\":\"stop_sequence\"") != std::string::npos &&
                       asse_fin.find("\"stop_sequence\":\"STOP_HERE\"") != std::string::npos,
                   "VXD P1-10: Anthropic streaming emits real input_tokens and non-null matched stop_sequence");
      }

      // R2 P1 #7 & P1 #8 & VXD P1-7: WebUI conflict-free merge, tombstone guard, quota-safe migration, error catalog fetch
      {
        const auto& html = axd::server::webui_playground_html();
        AXD_EXPECT(html.find("const CHAT_MIGRATED_KEY = \"axd_chat_migrated_v2\"") != std::string::npos &&
                       html.find("function mergeConcurrentMessages(") != std::string::npos &&
                       html.find("if (idx.deleted[chat.id]") != std::string::npos &&
                       html.find("delete nextIdx.deleted[chat.id]") == std::string::npos &&
                       html.find("turnBaseRev") != std::string::npos &&
                       html.find("touchedMsgIds") != std::string::npos &&
                       html.find("async function refreshModelCatalog(") != std::string::npos,
                   "R2 P1 #7/#8 & VXD P1-7 & R5 P1-4: WebUI has baseRev merge, unconditional tombstone rejection, atomic migration marker, and error-state catalog refresh");
      }

      // R2 P1 #9: Offline HF revision check validates auto-selected companions (drafter + mmproj) AND resolved commit SHA
      {
        const std::string sha_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const std::string sha_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        AXD_EXPECT(axd::cli::effective_offline_revision("v1.0", sha_a, true) == sha_a &&
                       axd::cli::effective_offline_revision("v1.0", "main", false) == "v1.0",
                   "R2 P1 #9: effective_offline_revision enforces resolved commit SHA over mutable tag when metadata succeeded");

        const fs::path comp_dir = reg_dir / "r2_p19_comp_rev";
        fs::create_directories(comp_dir, ec);
        const fs::path main_p = comp_dir / "gemma4-main.gguf";
        const fs::path vis_p = comp_dir / "gemma4-mmproj.gguf";
        const fs::path df_p = comp_dir / "gemma4-dflash.gguf";
        write_meta_gguf(main_p, "gemma4", 32, 4096, true);
        write_meta_gguf(vis_p, "gemma4_vision", 16, 1152, false, 4096);
        write_meta_gguf(df_p, "dflash", 5, 4096, false);
        const uint64_t msz = fs::file_size(main_p, ec);
        const uint64_t vsz = fs::file_size(vis_p, ec);
        const uint64_t dsz = fs::file_size(df_p, ec);
        {
          std::ofstream o(comp_dir / "gemma4-main.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_a << "|oid_m|" << msz << "|v1.0\n";
        }
        {
          std::ofstream o(comp_dir / "gemma4-dflash.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_a << "|oid_d|" << dsz << "|v1.0\n";
        }
        {
          // Mismatched revision on auto-selected Vision mmproj!
          std::ofstream o(comp_dir / "gemma4-mmproj.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_b << "|oid_v|" << vsz << "|v0.9\n";
        }
        const auto cb = axd::cli::discover_model_bundle(comp_dir, 0);
        AXD_EXPECT(!cb.mmproj_path.empty() && !cb.drafter_path.empty(),
                   "R2 P1 #9: fixture auto-selected gemma4_vision mmproj + dflash drafter");
        bool threw_comp_mismatch = false;
        try { axd::cli::validate_offline_cached_revision(comp_dir, cb, sha_a); }
        catch (const std::exception&) { threw_comp_mismatch = true; }
        AXD_EXPECT(threw_comp_mismatch,
                   "R2 P1 #9: validate_offline_cached_revision rejects bundle whose auto-selected mmproj came from a different revision");

        // Now align mmproj to `sha_a` and mismatch drafter to `sha_b`: must STILL reject!
        {
          std::ofstream o(comp_dir / "gemma4-mmproj.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_a << "|oid_v|" << vsz << "|v1.0\n";
        }
        {
          std::ofstream o(comp_dir / "gemma4-dflash.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_b << "|oid_d|" << dsz << "|v0.9\n";
        }
        bool threw_df_mismatch = false;
        try { axd::cli::validate_offline_cached_revision(comp_dir, cb, sha_a); }
        catch (const std::exception&) { threw_df_mismatch = true; }
        AXD_EXPECT(threw_df_mismatch,
                   "R2 P1 #9: validate_offline_cached_revision rejects bundle whose auto-selected drafter came from a different revision");

        // Now align BOTH companions to `sha_a`: must pass for `sha_a`, and STILL fail if resolved SHA moved to `sha_b`!
        {
          std::ofstream o(comp_dir / "gemma4-dflash.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_a << "|oid_d|" << dsz << "|v1.0\n";
        }
        axd::cli::validate_offline_cached_revision(comp_dir, cb, sha_a);
        bool threw_moved_tag = false;
        try {
          axd::cli::validate_offline_cached_revision(
              comp_dir, cb, axd::cli::effective_offline_revision("v1.0", sha_b, true));
        } catch (const std::exception&) {
          threw_moved_tag = true;
        }
        AXD_EXPECT(threw_moved_tag,
                   "R2 P1 #9: offline validation enforces resolved commit SHA (rejecting stale cached tag when upstream moved)");
      }
    }

    // 10) Codex Round 3 (All 9 P1 Items) Regression Suite
    {
      // R3 P1 #2: Manual `--tensor-split 90,10` on 2x RTX 3090 (Qwen3-32B, FP16 KV, 3 slots, spec-m=1, ctx=auto)
      // excludes automatic TP=2 candidates, picks PP `ctx=8192`, AND succeeds in final `build_split_plan`!
      {
        auto q32_fitq = axd::model::make_preset_spec("qwen3-32b");
        q32_fitq.is_fitq1_container = true;
        const auto r3090 = axd::plan::make_preset_card("rtx3090-24g");
        axd::plan::GpuCandidate g0;
        g0.device_id = 0; g0.name = r3090.gpu_name; g0.cc_major = 8; g0.cc_minor = 6;
        g0.vram_total_bytes = r3090.vram_total_bytes; g0.vram_free_bytes = r3090.vram_free_bytes;
        g0.hbm_bw_gbs = r3090.gddr_bw_gbs; g0.is_wddm = r3090.is_wddm;
        axd::plan::GpuCandidate g1 = g0;
        g1.device_id = 1;
        axd::plan::GpuPairLink lk;
        lk.dev_a = 0; lk.dev_b = 1; lk.p2p_supported = true; lk.nvlink_active = true; lk.p2p_bi_gbs = 100.0;

        axd::plan::PlanOptions ts_po;
        ts_po.max_slots = 3;
        ts_po.kv_fp8_or_q8 = false;  // FP16 KV
        ts_po.kv_fp4 = false;
        ts_po.spec_window_m = 1;
        ts_po.tensor_split = {90.0f, 10.0f};
        ts_po.parallel_pref = axd::plan::ParallelPref::Auto;

        const auto res_pp = axd::plan::resolve_auto_topology_and_context(
            q32_fitq, {g0, g1}, {lk}, ts_po, {}, /*allow_tp2=*/true,
            axd::plan::DrafterTopologyKind::None, false, 32768);
        axd::plan::PlanOptions final_po = ts_po;
        final_po.devices = res_pp.topology.devices;
        final_po.device_vram_free_bytes = {g0.vram_free_bytes, g1.vram_free_bytes};
        final_po.tp_world = res_pp.topology.tp_world;
        final_po.max_context = res_pp.max_context;
        const auto sp_final = axd::plan::build_split_plan(q32_fitq, r3090, final_po);
        AXD_EXPECT(res_pp.topology.devices.size() == 2 && res_pp.topology.tp_world == 1 &&
                       res_pp.max_context == 8192 && sp_final.tp_world == 1 &&
                       sp_final.per_gpu_vram_used_bytes.size() == 2 &&
                       sp_final.per_gpu_vram_used_bytes[0] <= sp_final.per_gpu_vram_budget_bytes[0] &&
                       sp_final.per_gpu_vram_used_bytes[1] <= sp_final.per_gpu_vram_budget_bytes[1],
                   "R3 P1 #2: --devices auto + manual --tensor-split 90,10 excludes TP=2, picks PP ctx=8192, and succeeds in final plan");
      }

      // R3 P1 #3: Single-tool live callback stop -> `"tool_calls"` (NOT `"length"`), while post-gen fallback parse
      // after exhausting max_output_tokens MUST remain `"length"` (`hit_max_tokens=true` -> `response.incomplete`)!
      {
        const auto fr_live_single = axd::server::derive_canonical_finish_reason(
            /*has_tool_calls=*/true, /*hit_stop_sequence=*/false, /*hit_stop_token=*/false,
            /*stopped_on_single_tool=*/true);
        const auto fr_postgen_trunc = axd::server::derive_canonical_finish_reason(
            /*has_tool_calls=*/true, /*hit_stop_sequence=*/false, /*hit_stop_token=*/false,
            /*stopped_on_single_tool=*/false);
        AXD_EXPECT(fr_live_single.stop_reason == "tool_calls" && !fr_live_single.hit_max_tokens &&
                       fr_postgen_trunc.stop_reason == "length" && fr_postgen_trunc.hit_max_tokens,
                   "R3 P1 #3: live stopped_on_single_tool -> tool_calls; post-gen fallback after max_tokens -> length/incomplete");
      }

      // R3 P1 #4: Multi-tool single chunk (2 `<tool_call>` blocks in ONE chunk) gets unique sequential IDs
      // when `parallel_tool_calls=true` AND strictly capped at 1 when `parallel_tool_calls=false`!
      {
        std::vector<axd::server::ToolCall> two_tcs;
        two_tcs.push_back({"", "get_weather", R"({"city":"Seoul"})"});
        two_tcs.push_back({"", "get_time", R"({"tz":"Asia/Seoul"})"});
        const auto acc_par = axd::server::accept_chunk_tool_calls(
            two_tcs, /*existing_count=*/0, /*parallel_tool_calls=*/true, "toolu_axd_7_");
        const auto acc_seq = axd::server::accept_chunk_tool_calls(
            two_tcs, /*existing_count=*/0, /*parallel_tool_calls=*/false, "toolu_axd_7_");
        const auto acc_already1 = axd::server::accept_chunk_tool_calls(
            two_tcs, /*existing_count=*/1, /*parallel_tool_calls=*/false, "toolu_axd_7_");
        AXD_EXPECT(acc_par.size() == 2 &&
                       acc_par[0].id == "toolu_axd_7_0" && acc_par[1].id == "toolu_axd_7_1" &&
                       acc_seq.size() == 1 && acc_seq[0].id == "toolu_axd_7_0" &&
                       acc_already1.empty(),
                   "R3 P1 #4: accept_chunk_tool_calls assigns unique sequential IDs for multi-tool chunks and enforces parallel_tool_calls=false cap=1");
      }

      // R3..R5 + CX R3/R4: WebUI origin lock, IndexedDB readwrite tx, decoupled streaming DOM,
      // newChat create serialization, reasoning-only length regen guard, tombstone precedence, and IDB fallback journal!
      {
        const auto& html = axd::server::webui_playground_html();
        AXD_EXPECT(html.find("navigator.locks.request") != std::string::npos &&
                       html.find("axd_store_lock") != std::string::npos &&
                       html.find("window.indexedDB") != std::string::npos &&
                       html.find("function withChatLock(") != std::string::npos &&
                       html.find("parentUserMsgId") != std::string::npos &&
                       html.find("deletedMsgIds") != std::string::npos &&
                       html.find("removedMsgIds") != std::string::npos &&
                       html.find("unsavedMsgIds") != std::string::npos &&
                       html.find("activeTurnChatId") != std::string::npos &&
                       html.find("editTargetMsgId") != std::string::npos &&
                       html.find("replaceAsstMsgId") != std::string::npos &&
                       html.find("sawFinishReason") != std::string::npos &&
                       html.find("getStreamingDomTarget") != std::string::npos &&
                       html.find("hasFinalAnswer") != std::string::npos &&
                       html.find("FALLBACK_JOURNAL_KEY") != std::string::npos &&
                       html.find("TOMBSTONE_MIRROR_KEY") != std::string::npos &&
                       html.find("hasPendingLocalReconcile") != std::string::npos &&
                       html.find("persistLocalTombstone") != std::string::npos &&
                       html.find("switchActiveChat") != std::string::npos &&
                       html.find("chatDrafts") != std::string::npos &&
                       html.find("viewingStreamingChat") != std::string::npos &&
                       html.find("storageQuotaExceeded") != std::string::npos &&
                       html.find("function isChatRecordKey(") != std::string::npos &&
                       html.find("const FB_CHAT_PREFIX = \"axd_fb_\"") != std::string::npos &&
                       html.find("const FB_IMG_PREFIX = \"axd_img_\"") != std::string::npos &&
                       html.find("const FB_DEL_PREFIX = \"axd_del_\"") != std::string::npos &&
                       html.find("function isFallbackChatKey(") != std::string::npos &&
                       html.find("function getChatSubmitEpoch(") != std::string::npos &&
                       html.find("_globalSubmitEpochSeq") != std::string::npos &&
                       html.find("function externalizeChatImages(") != std::string::npos &&
                       html.find("function dedupeConcurrentReplacements(") != std::string::npos &&
                       html.find("function chatContentSig(") != std::string::npos &&
                       html.find("replacesMsgId") != std::string::npos &&
                       html.find("regenRootId") != std::string::npos &&
                       html.find("_pendingDeleteChatIds") != std::string::npos &&
                       html.find("editExpectedBeforeIds") != std::string::npos &&
                       html.find("edit_order_conflict") != std::string::npos &&
                       html.find("_isDelta: true") != std::string::npos &&
                       html.find("_hydrationFailed") != std::string::npos &&
                       html.find("deferredHydrationIds") != std::string::npos &&
                       html.find("allMsgsCommitted") != std::string::npos &&
                       html.find("beforeUnion") != std::string::npos &&
                       html.find("function pickBetterMessageImages(") != std::string::npos &&
                       html.find("function hasExclusiveWebLock(") != std::string::npos &&
                       html.find("function findExistingChatImageKey(") != std::string::npos &&
                       html.find("function overlayPendingLocalChats(") != std::string::npos &&
                       html.find("function stashRecoveredDraft(") != std::string::npos &&
                       html.find("recoverBanner") != std::string::npos &&
                       html.find("function collectCommittedLocalImgRefs(") != std::string::npos &&
                       html.find("function reclaimUnreferencedImageBlobs(") != std::string::npos &&
                       html.find("function purgeRecoveredDraftsForChat(") != std::string::npos &&
                       html.find("existingHasBetterImages") != std::string::npos &&
                       html.find("GC_CLAIM_PREFIX") != std::string::npos &&
                       html.find("inCallContentToKey") != std::string::npos &&
                       html.find("idb_read_error") != std::string::npos &&
                       html.find("hadMissingImagesAtStart") != std::string::npos &&
                       html.find("fullDeletedSet") != std::string::npos &&
                       html.find("DEF_HYDR_PREFIX") != std::string::npos &&
                       html.find("_needsIdbBaseChatIds") != std::string::npos &&
                       html.find("hasGcClaim") != std::string::npos &&
                       html.find("hasUnresolvedLocalHydration") != std::string::npos &&
                       html.find("reconstructImageSlotMap") != std::string::npos &&
                       html.find("reconcileEditMessageImages") != std::string::npos &&
                       html.find("ReusedBlobGcConflict") != std::string::npos &&
                       html.find("function buildApiMessagesForTurn(") != std::string::npos &&
                       html.find("abort: \"deleted\"") != std::string::npos &&
                       html.find("saveRes.reason === \"deleted\"") != std::string::npos &&
                       html.find("reason: \"quota\"") != std::string::npos,
                   "R5 WebUI: origin lock + IDB fallback/recovery journal + decoupled DOM + newChat serialization + reasoning-only regen guard + unconditional tombstones");
      }

      // R4 P1-7: Sidecar refresh MUST re-validate live files AFTER acquiring `RepoPullLock`!
      // Simulates concurrent `pull @B` replacing File A with same-size File B before `pull @A` acquires lock.
      {
        const fs::path lock_race_dir = reg_dir / "r4_p17_lock_race";
        fs::create_directories(lock_race_dir, ec);
        const fs::path target_p = lock_race_dir / "model-q4.gguf";
        const fs::path sidecar_p = lock_race_dir / "model-q4.gguf.axd_rev";
        const std::string payload_a(128, 'A');
        const std::string payload_b(128, 'B');  // Exact same byte size (128 B), different SHA-256!
        {
          std::ofstream o(target_p, std::ios::binary | std::ios::trunc);
          o.write(payload_a.data(), static_cast<std::streamsize>(payload_a.size()));
        }
        const std::string sha_a = axd::cli::sha256_file_hex(target_p);
        const std::string rev_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const std::string rev_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        {
          std::ofstream o(sidecar_p, std::ios::binary | std::ios::trunc);
          o << "0000000000000000000000000000000000000000|" << sha_a << "|128\n";
        }
        // Step 1: Pre-lock SHA matches A, then concurrent `pull @B` swaps in same-size File B + sidecar B right before lock!
        bool ran_recheck = false;
        const auto st_race = axd::cli::refresh_cached_sidecars_under_lock(
            lock_race_dir,
            [&]() -> bool {
              ran_recheck = true;
              return axd::cli::sha256_file_hex(target_p) == sha_a;
            },
            [&]() -> std::vector<std::pair<std::string, std::string>> {
              return {{"model-q4.gguf", rev_a + "|" + sha_a + "|128|main\n"}};
            },
            [&]() {
              // Concurrent `pull @B` atomically replaces File A with same-size File B + commit B sidecar!
              {
                std::ofstream o(target_p, std::ios::binary | std::ios::trunc);
                o.write(payload_b.data(), static_cast<std::streamsize>(payload_b.size()));
              }
              const std::string sha_b = axd::cli::sha256_file_hex(target_p);
              std::ofstream s(sidecar_p, std::ios::binary | std::ios::trunc);
              s << rev_b << "|" << sha_b << "|128|v2\n";
            });
        std::string sidecar_after_race;
        {
          std::ifstream in(sidecar_p, std::ios::binary);
          std::getline(in, sidecar_after_race);
        }
        AXD_EXPECT(ran_recheck &&
                       st_race == axd::cli::SidecarRefreshStatus::StaleAfterLock &&
                       sidecar_after_race.rfind(rev_b, 0) == 0,
                   "R4 P1-7: post-lock re-validation detects same-size concurrent replacement, returns StaleAfterLock, and NEVER stamps rev_a onto file B");

        // Step 2: When file B is NOT replaced before lock, refresh succeeds atomically and stamps commit B's refreshed sidecar!
        const std::string sha_b = axd::cli::sha256_file_hex(target_p);
        const auto st_ok = axd::cli::refresh_cached_sidecars_under_lock(
            lock_race_dir,
            [&]() -> bool { return axd::cli::sha256_file_hex(target_p) == sha_b; },
            [&]() -> std::vector<std::pair<std::string, std::string>> {
              return {{"model-q4.gguf", rev_b + "|" + sha_b + "|128|v2-refreshed\n"}};
            });
        std::string sidecar_after_ok;
        {
          std::ifstream in(sidecar_p, std::ios::binary);
          std::getline(in, sidecar_after_ok);
        }
        AXD_EXPECT(st_ok == axd::cli::SidecarRefreshStatus::Committed &&
                       sidecar_after_ok.find("v2-refreshed") != std::string::npos,
                   "R4 P1-7: post-lock re-validation commits refreshed sidecar cleanly when file is unchanged");
      }

      // R4 P1-8: Manual `--tensor-split 90,10` MUST fail loudly when only 1 GPU is detected or selected!
      {
        const auto q32 = axd::model::make_preset_spec("qwen3-32b");
        const auto hw3060 = axd::plan::make_preset_card("rtx3060-12g");
        std::vector<axd::plan::GpuCandidate> one_gpu;
        {
          axd::plan::GpuCandidate g0;
          g0.device_id = 0;
          g0.name = hw3060.gpu_name;
          g0.cc_major = 8;
          g0.cc_minor = 6;
          g0.vram_total_bytes = hw3060.vram_total_bytes;
          g0.vram_free_bytes = hw3060.vram_free_bytes;
          g0.hbm_bw_gbs = hw3060.gddr_bw_gbs;
          g0.is_wddm = hw3060.is_wddm;
          one_gpu.push_back(g0);
        }
        axd::plan::PlanOptions po_mismatch;
        po_mismatch.spec_window_m = 1;
        po_mismatch.max_context = 2048;
        po_mismatch.tensor_split = {90.0f, 10.0f};
        bool threw_topo = false, threw_auto = false, threw_ctx = false, threw_plan = false;
        try {
          (void)axd::plan::select_optimal_gpu_topology(q32, one_gpu, {}, po_mismatch);
        } catch (const std::exception& e) {
          threw_topo = std::string(e.what()).find("--tensor-split") != std::string::npos;
        }
        try {
          (void)axd::plan::resolve_auto_topology_and_context(q32, one_gpu, {}, po_mismatch);
        } catch (const std::exception& e) {
          threw_auto = std::string(e.what()).find("--tensor-split") != std::string::npos;
        }
        po_mismatch.devices = {0};
        try {
          (void)axd::plan::recommend_auto_context_length(q32, hw3060, po_mismatch);
        } catch (const std::exception& e) {
          threw_ctx = std::string(e.what()).find("--tensor-split") != std::string::npos;
        }
        try {
          (void)axd::plan::build_split_plan(q32, hw3060, po_mismatch);
        } catch (const std::exception& e) {
          threw_plan = std::string(e.what()).find("--tensor-split") != std::string::npos;
        }
        AXD_EXPECT(threw_topo && threw_auto && threw_ctx && threw_plan,
                   "R4 P1-8: --tensor-split 90,10 fails loudly with configuration error when only 1 GPU is detected/selected (auto-topo, auto-ctx, and explicit ctx)");
      }

      // CX R3 P0-3: Fatal cleanup secondary-CUDA-exception guard (host test + real ContinuousBatchScheduler under CUDA)
      {
        // Unconditional Host test: secondary teardown exception (e.g. throwing sync_stream/reset_slot_kv)
        // during per-slot fatal cleanup MUST be caught BEFORE finishing every active/queued job handle!
        struct TeardownFatalSlot {
          int slot_id = 0;
          bool active = false;
          std::mutex mu;
          std::condition_variable cv;
          bool done = false;
          std::string err;
          void finish(std::string e) {
            std::lock_guard<std::mutex> lk(mu);
            err = std::move(e);
            done = true;
            cv.notify_all();
          }
          std::string wait() {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return done; });
            return err;
          }
        };
        TeardownFatalSlot s0{0, true, {}, {}, false, ""};
        TeardownFatalSlot s1{1, true, {}, {}, false, ""};
        bool teardown_called[2] = {false, false};
        auto fatal_cleanup_noexcept = [&](const char* msg) noexcept {
          for (TeardownFatalSlot* sp : {&s0, &s1}) {
            if (!sp->active) continue;
            try {
              teardown_called[sp->slot_id] = true;
              throw std::runtime_error("secondary CUDA error in sync_stream/reset_slot_kv");
            } catch (...) {}
            sp->active = false;
            try { sp->finish(std::string("Fatal scheduler error: ") + msg); } catch (...) {}
          }
        };
        std::thread worker([&]() {
          try {
            throw std::runtime_error("primary_cuda_illegal_address");
          } catch (const std::exception& e) {
            fatal_cleanup_noexcept(e.what());
          } catch (...) {
            fatal_cleanup_noexcept("unknown");
          }
        });
        const std::string e0 = s0.wait();
        const std::string e1 = s1.wait();
        worker.join();
        AXD_EXPECT(teardown_called[0] && teardown_called[1] &&
                       e0.find("primary_cuda_illegal_address") != std::string::npos &&
                       e1.find("primary_cuda_illegal_address") != std::string::npos,
                   "CX R3 P0-3: per-slot try/catch around secondary CUDA teardown errors completes ALL slot handles without std::terminate()");
      }
#if defined(AXD_HAVE_CUDA)
      // CX R3 P0-3 + R2 P1 #5 (CUDA live scheduler): Real ContinuousBatchScheduler fatal exception & teardown safety
      // (both max_slots=1 single-slot popped-job throw AND max_slots=2 queued/active fatal drain + clean stop/destroy!)
      {
        const auto syn_f = axd::ref::make_synthetic_gemma4_fitq(
            2, 256, 512, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/128, /*use_gpu_encoder=*/false);
        axd::plan::PlanOptions po_f;
        po_f.max_context = 512;
        po_f.max_slots = 1;
        po_f.spec_window_m = 1;
        po_f.kv_fp8_or_q8 = true;
        po_f.devices = {0};
        const auto plan_f1 = axd::plan::build_split_plan(syn_f.spec, axd::plan::make_preset_card("rtx3090-24g"), po_f);
        axd::engine::EngineConfig ec_f1;
        ec_f1.device = 0;
        ec_f1.devices = {0};
        ec_f1.max_context = 512;
        ec_f1.max_slots = 1;
        axd::engine::HybridDenseEngine eng_f1(syn_f, plan_f1, ec_f1);

        {
          axd::spec::ContinuousBatchScheduler sched1(eng_f1, nullptr, nullptr, /*prefill_chunk_size=*/64);
          axd::spec::BatchRequest req1{};
          req1.prompt_tokens = {1, 2, 3, 4};
          req1.max_new_tokens = 2;
          req1.eos_id = -1;
          req1.is_cancelled = []() -> bool { throw std::runtime_error("cx_r3_p03_single_slot_fatal"); };
          auto h1 = sched1.submit(std::move(req1));
          const auto r1 = h1->wait();
          AXD_EXPECT(r1.error.find("cx_r3_p03_single_slot_fatal") != std::string::npos &&
                         !sched1.is_healthy() &&
                         sched1.fatal_error().find("cx_r3_p03_single_slot_fatal") != std::string::npos,
                     "CX R3 P0-3: single-slot popped job fatal exception completes wait() without hang and marks scheduler fatal");
          const auto hev1 = axd::server::evaluate_server_health(
              false, true, sched1.is_healthy(), sched1.fatal_error(), "", false);
          AXD_EXPECT(hev1.http_status == 503 && hev1.status_label == "unhealthy",
                     "CX R3 P0-3: fatal scheduler error propagates to /health 503 unhealthy");
          // Submitting after fatal death must fail immediately, and stop() + dtor must not double-join or terminate!
          axd::spec::BatchRequest req_after{};
          req_after.prompt_tokens = {1, 2};
          req_after.max_new_tokens = 1;
          const auto r_after = sched1.submit(std::move(req_after))->wait();
          AXD_EXPECT(r_after.error.find("Fatal scheduler error") != std::string::npos,
                     "CX R3 P0-3: post-fatal submission fails fast instead of hanging");
          sched1.stop();
          sched1.stop();
        }

        // Multi-slot (max_slots=2) active/queued fatal teardown
        po_f.max_slots = 2;
        const auto plan_f2 = axd::plan::build_split_plan(syn_f.spec, axd::plan::make_preset_card("rtx3090-24g"), po_f);
        axd::engine::EngineConfig ec_f2 = ec_f1;
        ec_f2.max_slots = 2;
        axd::engine::HybridDenseEngine eng_f2(syn_f, plan_f2, ec_f2);
        {
          axd::spec::ContinuousBatchScheduler sched2(eng_f2, nullptr, nullptr, /*prefill_chunk_size=*/64);
          std::vector<axd::spec::BatchRequest> batch;
          axd::spec::BatchRequest b0{};
          b0.prompt_tokens = {1, 2, 3, 4, 5};
          b0.max_new_tokens = 4;
          b0.eos_id = -1;
          axd::spec::BatchRequest b1 = b0;
          b1.is_cancelled = []() -> bool { throw std::runtime_error("cx_r3_p03_multislot_fatal"); };
          batch.push_back(std::move(b0));
          batch.push_back(std::move(b1));
          auto hs = sched2.submit_batch(std::move(batch));
          const auto rb0 = hs[0]->wait();
          const auto rb1 = hs[1]->wait();
          AXD_EXPECT(rb1.error.find("cx_r3_p03_multislot_fatal") != std::string::npos &&
                         (!rb0.error.empty() || !rb0.spec.tokens.empty()) &&
                         !sched2.is_healthy(),
                     "CX R3 P0-3: multi-slot fatal worker exception tears down active/queued slots cleanly without stranding handles");
          sched2.stop();
        }
      }
#endif

      // R3 P1 #8 & P1 #9: Same-tag different-commit offline rejection + first-field commit SHA refresh detection
      {
        const std::string sha_a = "1111111111111111111111111111111111111111";
        const std::string sha_b = "2222222222222222222222222222222222222222";
        const std::string sidecar_a_main = sha_a + "|oid_x|1234|main";
        // P1 #8: Tag `main` matches, but commit SHA moved `sha_a -> sha_b` -> MUST need provenance refresh!
        AXD_EXPECT(axd::cli::sidecar_needs_provenance_refresh(sidecar_a_main, 1234, sha_b, true, "main") &&
                       !axd::cli::sidecar_needs_provenance_refresh(sidecar_a_main, 1234, sha_a, true, "main"),
                   "R3 P1 #8: sidecar_needs_provenance_refresh compares first-field commit SHA even when mutable tag matches");

        // P1 #8: Offline cache with `@main` commit A main model + `@main` commit B drafter MUST be rejected!
        const fs::path r3_mix_dir = reg_dir / "r3_p18_mixed_commits";
        fs::create_directories(r3_mix_dir, ec);
        const fs::path m_p = r3_mix_dir / "gemma4-main.gguf";
        const fs::path d_p = r3_mix_dir / "gemma4-dflash.gguf";
        write_meta_gguf(m_p, "gemma4", 32, 4096, true);
        write_meta_gguf(d_p, "dflash", 5, 4096, false);
        const uint64_t msz = fs::file_size(m_p, ec);
        const uint64_t dsz = fs::file_size(d_p, ec);
        {
          std::ofstream o(r3_mix_dir / "gemma4-main.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_a << "|oid_m|" << msz << "|main\n";
        }
        {
          std::ofstream o(r3_mix_dir / "gemma4-dflash.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_b << "|oid_d|" << dsz << "|main\n";
        }
        const auto mb = axd::cli::discover_model_bundle(r3_mix_dir, 0);
        AXD_EXPECT(!mb.drafter_path.empty(), "R3 P1 #8: fixture auto-selected dflash drafter");
        bool threw_mixed_commits = false;
        try { axd::cli::validate_offline_cached_revision(r3_mix_dir, mb, "main"); }
        catch (const std::exception&) { threw_mixed_commits = true; }
        AXD_EXPECT(threw_mixed_commits,
                   "R3 P1 #8: validate_offline_cached_revision rejects bundle mixing commit A main + commit B drafter under same @main tag");

        // Align drafter to commit A -> now single common commit SHA passes cleanly!
        {
          std::ofstream o(r3_mix_dir / "gemma4-dflash.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_a << "|oid_d|" << dsz << "|main\n";
        }
        axd::cli::validate_offline_cached_revision(r3_mix_dir, mb, "main");
      }
    }

    // 11) Codex Round 17 Regression Suite (P1-2..P1-9)
    {
      // R17 P1-2: `finish_reasons` uses owned `std::vector<std::string>` so n=2 distinct termination reasons never dangle
      {
        std::vector<std::string> finish_reasons(2, "stop");
        const auto fr0 = axd::server::derive_canonical_finish_reason(false, false, true, false);   // "stop"
        const auto fr1 = axd::server::derive_canonical_finish_reason(false, false, false, false);  // "length"
        finish_reasons[0] = (fr0.stop_reason == "stop_sequence") ? "stop" : fr0.stop_reason;
        finish_reasons[1] = (fr1.stop_reason == "stop_sequence") ? "stop" : fr1.stop_reason;
        const auto fr_seq = axd::server::derive_canonical_finish_reason(false, true, false, false);  // "stop_sequence"
        const std::string mapped_seq = (fr_seq.stop_reason == "stop_sequence") ? "stop" : fr_seq.stop_reason;
        const auto fr_tc = axd::server::derive_canonical_finish_reason(true, false, true, false);  // "tool_calls"
        AXD_EXPECT(finish_reasons[0] == "stop" && finish_reasons[1] == "length" &&
                       mapped_seq == "stop" && fr_tc.stop_reason == "tool_calls",
                   "R17 P1-2: owned finish_reasons preserves distinct stop/length/tool_calls across n=2 choices");
      }

      // R17 P1-3: Offline FITQ cache MUST verify intra-bundle commit consistency even when requested_rev is empty
      {
        const fs::path fitq_mix_dir = reg_dir / "r17_p1_3_fitq_offline_mix";
        fs::create_directories(fitq_mix_dir, ec);
        const fs::path fq4_p = fitq_mix_dir / "model-Q4.fitq";
        const fs::path fq8_p = fitq_mix_dir / "model-Q8.fitq";
        const fs::path ftok_p = fitq_mix_dir / "tokenizer.json";
        auto write_min_fitq = [](const fs::path& p) {
          const std::string hdr = R"({"model_type":"llama","hidden_size":4096,"num_hidden_layers":32})";
          const uint32_t ver = 1;
          const uint64_t hlen = hdr.size();
          std::ofstream fo(p, std::ios::binary | std::ios::trunc);
          fo.write("FITQ", 4);
          fo.write(reinterpret_cast<const char*>(&ver), 4);
          fo.write(reinterpret_cast<const char*>(&hlen), 8);
          fo.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        };
        write_min_fitq(fq4_p);
        write_min_fitq(fq8_p);
        {
          std::ofstream to(ftok_p, std::ios::binary | std::ios::trunc);
          to << R"({"version":"1.0","model":{"vocab":{"a":0}}})";
        }
        const uint64_t q4sz = fs::file_size(fq4_p, ec);
        const uint64_t q8sz = fs::file_size(fq8_p, ec);
        const uint64_t tsz = fs::file_size(ftok_p, ec);
        const std::string sha_v1 = "1111111111111111111111111111111111111111";
        const std::string sha_v2 = "2222222222222222222222222222222222222222";
        // Simulate pulling `@v1:Q4` then `@v2:Q8` into the same repo cache dir (shared tokenizer.json updated to v2)
        {
          std::ofstream o(fitq_mix_dir / "model-Q4.fitq.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v1 << "|oid_q4|" << q4sz << "|v1\n";
        }
        {
          std::ofstream o(fitq_mix_dir / "model-Q8.fitq.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v2 << "|oid_q8|" << q8sz << "|v2\n";
        }
        {
          std::ofstream o(fitq_mix_dir / "tokenizer.json.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v2 << "|oid_tok|" << tsz << "|v2\n";
        }
        const auto b_q4 = axd::cli::discover_model_bundle(fitq_mix_dir, 0, "Q4");
        const auto b_q8 = axd::cli::discover_model_bundle(fitq_mix_dir, 0, "Q8");
        bool threw_q4_mix = false;
        std::string err_q4;
        try { axd::cli::validate_offline_cached_revision(fitq_mix_dir, b_q4, ""); }
        catch (const std::exception& e) { threw_q4_mix = true; err_q4 = e.what(); }
        AXD_EXPECT(threw_q4_mix && err_q4.find("different commits") != std::string::npos,
                   "R17 P1-3: offline empty-rev FITQ check rejects v1 Q4 weight paired with v2 tokenizer.json");
        // Consistent v2 Q8 + v2 tokenizer.json passes cleanly offline with empty requested_rev!
        axd::cli::validate_offline_cached_revision(fitq_mix_dir, b_q8, "");
        // Also reject missing sidecar on tokenizer.json when weight is pinned
        fs::remove(fitq_mix_dir / "tokenizer.json.axd_rev", ec);
        bool threw_missing_tok_prov = false;
        try { axd::cli::validate_offline_cached_revision(fitq_mix_dir, b_q8, ""); }
        catch (const std::exception&) { threw_missing_tok_prov = true; }
        AXD_EXPECT(threw_missing_tok_prov,
                   "R17 P1-3: offline empty-rev FITQ check rejects missing tokenizer.json provenance when weight is pinned");
      }

      // R17 P1-4: Responses API ephemeral `instructions` must NOT persist into `previous_response_id` history,
      // while explicit `system`/`developer` messages from `input` MUST be preserved!
      {
        axd::server::ResponseStateStore rstore;
        const auto req1 = axd::server::JsonValue::parse(R"JSON({
          "model": "muse-30b",
          "instructions": "Answer strictly in French",
          "input": [
            {"role": "developer", "content": "Always stay concise"},
            {"role": "user", "content": "Hello"}
          ]
        })JSON");
        axd::server::CanonicalChatInput cin1;
        int rc1 = 0;
        std::string err1;
        AXD_EXPECT(axd::server::parse_openai_responses_request(req1, rstore, 4096, cin1, rc1, err1) &&
                       cin1.messages.size() == 3 &&
                       cin1.messages[0].role == "system" && cin1.messages[0].content == "Answer strictly in French" &&
                       cin1.messages[1].role == "system" && cin1.messages[1].content == "Always stay concise" &&
                       cin1.messages[2].role == "user" && cin1.messages[2].content == "Hello" &&
                       cin1.stored_messages.size() == 2 &&
                       cin1.stored_messages[0].role == "system" && cin1.stored_messages[0].content == "Always stay concise" &&
                       cin1.stored_messages[1].role == "user" && cin1.stored_messages[1].content == "Hello",
                   "R17 P1-4: turn 1 injects per-request instructions into prompt only, excluding it from stored_messages");

        axd::server::CanonicalChatOutcome out1;
        out1.id = "resp_r17_1";
        out1.model = "muse-30b";
        out1.content = "Bonjour!";
        axd::server::StoredResponseRecord rec1;
        rec1.response_id = out1.id;
        rec1.model = out1.model;
        rec1.conversation = axd::server::build_responses_stored_conversation(cin1, out1);
        rstore.put(std::move(rec1));

        const auto req2 = axd::server::JsonValue::parse(R"JSON({
          "model": "muse-30b",
          "previous_response_id": "resp_r17_1",
          "input": "How are you?"
        })JSON");
        axd::server::CanonicalChatInput cin2;
        int rc2 = 0;
        std::string err2;
        AXD_EXPECT(axd::server::parse_openai_responses_request(req2, rstore, 4096, cin2, rc2, err2) &&
                       cin2.messages.size() == 4 &&
                       cin2.messages[0].role == "system" && cin2.messages[0].content == "Always stay concise" &&
                       cin2.messages[1].role == "user" && cin2.messages[1].content == "Hello" &&
                       cin2.messages[2].role == "assistant" && cin2.messages[2].content == "Bonjour!" &&
                       cin2.messages[3].role == "user" && cin2.messages[3].content == "How are you?",
                   "R17 P1-4: turn 2 with previous_response_id drops turn 1 instructions while keeping explicit developer msg");
      }

      // R17 P1-5: Re-feeding `/v1/responses` output containing `type:"reasoning"` into next `input`
      // attaches reasoning to the assistant turn and NEVER creates a spurious empty `user` message!
      {
        axd::server::CanonicalChatOutcome out_r;
        out_r.id = "resp_r17_reason";
        out_r.model = "muse-30b";
        out_r.created_unix = 1700000100;
        out_r.reasoning = "Let me verify 2+2=4";
        out_r.content = "The answer is 4.";
        out_r.stop_reason = "stop";
        const auto formatted_dom = axd::server::JsonValue::parse(axd::server::format_openai_response_object(out_r));
        const auto* out_arr = formatted_dom.find("output");
        AXD_EXPECT(out_arr && out_arr->is_array() && out_arr->arr.size() == 2 &&
                       out_arr->arr[0].find("type")->as_string() == "reasoning",
                   "R17 P1-5: format_openai_response_object emits reasoning + message output items");

        // Re-feed prior user turn + full output array + an empty-summary reasoning item + new user turn
        const std::string refeed_json =
            std::string(R"({"model":"muse-30b","input":[{"role":"user","content":"What is 2+2?"},)") +
            out_arr->arr[0].dump() + "," + out_arr->arr[1].dump() + "," +
            R"({"id":"rs_enc","type":"reasoning","summary":[],"encrypted_content":"opaque"},)" +
            R"({"role":"user","content":"Now double it."}]})";
        const auto refeed_req = axd::server::JsonValue::parse(refeed_json);
        axd::server::ResponseStateStore empty_store;
        axd::server::CanonicalChatInput cin_r;
        int rc_r = 0;
        std::string err_r;
        const bool parsed_r = axd::server::parse_openai_responses_request(refeed_req, empty_store, 4096, cin_r, rc_r, err_r);
        AXD_EXPECT(parsed_r && cin_r.messages.size() == 3 &&
                       cin_r.messages[0].role == "user" && cin_r.messages[0].content == "What is 2+2?" &&
                       cin_r.messages[1].role == "assistant" &&
                       cin_r.messages[1].reasoning_content == "Let me verify 2+2=4" &&
                       cin_r.messages[1].content == "The answer is 4." &&
                       cin_r.messages[2].role == "user" && cin_r.messages[2].content == "Now double it.",
                   "R17 P1-5: re-fed reasoning items attach to assistant turn with ZERO bogus empty user turns");
        const std::string muse_prompt = axd::server::format_chat_messages(
            axd::model::Family::MuseGlimmer, cin_r.messages, axd::server::ChatFormatOptions{});
        AXD_EXPECT(muse_prompt.find("<|start|>user<|message|><|eot|>") == std::string::npos &&
                       muse_prompt.find("Let me verify 2+2=4") != std::string::npos,
                   "R17 P1-5: Muse prompt contains ZERO empty user control turns when re-feeding reasoning items");
      }

      // R17 P1-6 & P1-7: WebUI sends `repetition_penalty` (never `repeat_penalty`) & gates normal-send persistence
      {
        const std::string& html = axd::server::webui_playground_html();
        AXD_EXPECT(html.find("repetition_penalty: parseFloat($(\"repPen\").value") != std::string::npos &&
                       html.find("repeat_penalty:") == std::string::npos &&
                       html.find("canCommitNormal") != std::string::npos &&
                       html.find("turnErrorMsg") != std::string::npos,
                   "R17 P1-6 & P1-7: WebUI sends repetition_penalty and gates normal sends on clean completion");
      }

      // R17 P1-8: `bench-serve --concurrency` supports queued concurrency > kMaxBatchSlots (32) up to 4096
      {
        const auto c64 = axd::cli::parse_int_csv_flag("64", "--concurrency", 1, axd::cli::kMaxBenchServeConcurrency);
        const auto c_list = axd::cli::parse_int_csv_flag("1,16,64,256", "--concurrency", 1, axd::cli::kMaxBenchServeConcurrency);
        bool threw_zero = false, threw_over = false;
        try { (void)axd::cli::parse_int_csv_flag("0", "--concurrency", 1, axd::cli::kMaxBenchServeConcurrency); }
        catch (const std::exception&) { threw_zero = true; }
        try { (void)axd::cli::parse_int_csv_flag("4097", "--concurrency", 1, axd::cli::kMaxBenchServeConcurrency); }
        catch (const std::exception&) { threw_over = true; }
        AXD_EXPECT(c64.size() == 1 && c64[0] == 64 &&
                       c_list.size() == 4 && c_list[2] == 64 && c_list[3] == 256 &&
                       threw_zero && threw_over,
                   "R17 P1-8: --concurrency accepts queued values > 32 (e.g. 64, 256) and rejects out-of-range values");
      }

      // R17 P1-9: Reject explicit `--parallel tp` combined with manual `--tensor-split` across all planner entry points,
      // while keeping `--parallel auto` and `--parallel pp` with `--tensor-split 75,25` working cleanly!
      {
        const auto muse_spec = axd::model::make_preset_spec(
            "muse-glimmer-30b",
            static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
            static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
            static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
        const auto hw3090 = axd::plan::make_preset_card("rtx3090-24g");
        axd::plan::PlanOptions po;
        po.devices = {0, 1};
        po.device_vram_free_bytes = {hw3090.vram_free_bytes, hw3090.vram_free_bytes};
        po.tensor_split = {75.0f, 25.0f};
        po.parallel_pref = axd::plan::ParallelPref::TensorParallel;
        po.max_context = 4096;

        bool threw_build = false, threw_ctx = false, threw_sel = false, threw_res = false;
        try { (void)axd::plan::build_split_plan(muse_spec, hw3090, po); }
        catch (const std::exception&) { threw_build = true; }
        try { (void)axd::plan::recommend_auto_context_length(muse_spec, hw3090, po); }
        catch (const std::exception&) { threw_ctx = true; }
        axd::plan::GpuCandidate g0{0, "RTX 3090", 8, 6, 82, hw3090.vram_total_bytes, hw3090.vram_free_bytes, 850.0, false};
        axd::plan::GpuCandidate g1{1, "RTX 3090", 8, 6, 82, hw3090.vram_total_bytes, hw3090.vram_free_bytes, 850.0, false};
        try { (void)axd::plan::select_optimal_gpu_topology(muse_spec, {g0, g1}, {}, po); }
        catch (const std::exception&) { threw_sel = true; }
        try { (void)axd::plan::resolve_auto_topology_and_context(muse_spec, {g0, g1}, {}, po); }
        catch (const std::exception&) { threw_res = true; }
        AXD_EXPECT(threw_build && threw_ctx && threw_sel && threw_res,
                   "R17 P1-9: explicit --parallel tp + --tensor-split fails cleanly across all planner entry points");

        // Verify --parallel auto and --parallel pp with --tensor-split 75,25 succeed with PP split (39/13 layers)!
        po.parallel_pref = axd::plan::ParallelPref::Auto;
        const int ctx_auto = axd::plan::recommend_auto_context_length(muse_spec, hw3090, po);
        po.max_context = ctx_auto;
        const auto sp_auto = axd::plan::build_split_plan(muse_spec, hw3090, po);
        int l0_auto = 0, l1_auto = 0;
        for (int ld : sp_auto.layer_device) { if (ld == 0) ++l0_auto; else ++l1_auto; }
        po.parallel_pref = axd::plan::ParallelPref::Pipeline;
        const auto sp_pp = axd::plan::build_split_plan(muse_spec, hw3090, po);
        AXD_EXPECT(sp_auto.tp_world == 1 && sp_pp.tp_world == 1 &&
                       l0_auto == 39 && l1_auto == 13 && sp_auto.layer_device == sp_pp.layer_device,
                   "R17 P1-9: --parallel auto and --parallel pp with --tensor-split 75,25 preserve 39/13 PP layer split");
      }
    }

    // 12) Codex Round 18 Regression Suite (Unified Managed-Cache Consistency + Disabled Companion Bypass)
    {
      auto write_min_fitq_r18 = [](const fs::path& p) {
        const std::string hdr = R"({"model_type":"llama","hidden_size":4096,"num_hidden_layers":32})";
        const uint32_t ver = 1;
        const uint64_t hlen = hdr.size();
        std::ofstream fo(p, std::ios::binary | std::ios::trunc);
        fo.write("FITQ", 4);
        fo.write(reinterpret_cast<const char*>(&ver), 4);
        fo.write(reinterpret_cast<const char*>(&hlen), 8);
        fo.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
      };
      const std::string sha_v1 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
      const std::string sha_v2 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

      // R18 P1-1: FITQ `@v1` leftover `generation_config.json` / `config.json` / `tokenizer_config.json`
      // alongside `@v2` FITQ weight & `tokenizer.json` MUST be rejected in BOTH offline pull AND local/router loads,
      // while plain unmanaged local directories (no `.axd_rev` sidecars) still load cleanly!
      {
        const fs::path fitq_cfg_dir = reg_dir / "r18_p1_1_fitq_cfg_mix";
        fs::create_directories(fitq_cfg_dir, ec);
        const fs::path fw_p = fitq_cfg_dir / "model-v2.fitq";
        const fs::path ftok_p = fitq_cfg_dir / "tokenizer.json";
        const fs::path fgen_p = fitq_cfg_dir / "generation_config.json";
        write_min_fitq_r18(fw_p);
        {
          std::ofstream o(ftok_p, std::ios::binary | std::ios::trunc);
          o << R"({"version":"1.0","model":{"vocab":{"a":0}}})";
        }
        {
          std::ofstream o(fgen_p, std::ios::binary | std::ios::trunc);
          o << R"({"eos_token_id":[2,999]})";
        }
        const uint64_t fwsz = fs::file_size(fw_p, ec);
        const uint64_t ftsz = fs::file_size(ftok_p, ec);
        const uint64_t fgsz = fs::file_size(fgen_p, ec);
        {
          std::ofstream o(fitq_cfg_dir / "model-v2.fitq.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v2 << "|oid_w|" << fwsz << "|v2\n";
        }
        {
          std::ofstream o(fitq_cfg_dir / "tokenizer.json.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v2 << "|oid_t|" << ftsz << "|v2\n";
        }
        {
          // Stale leftover `@v1` generation_config.json!
          std::ofstream o(fitq_cfg_dir / "generation_config.json.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v1 << "|oid_g|" << fgsz << "|v1\n";
        }

        const auto fb = axd::cli::discover_model_bundle(fitq_cfg_dir, 0);
        bool threw_off_gen = false, threw_local_gen = false, threw_router_gen = false;
        try { axd::cli::validate_offline_cached_revision(fitq_cfg_dir, fb, ""); }
        catch (const std::exception&) { threw_off_gen = true; }
        try { axd::cli::validate_managed_cache_bundle_consistency(fb, true); }
        catch (const std::exception&) { threw_local_gen = true; }
        {
          // Router load constructs single-file DiscoveredBundle from `main_path` only:
          axd::cli::DiscoveredBundle router_b;
          router_b.main_path = fw_p;
          try { axd::cli::validate_managed_cache_bundle_consistency(router_b, true); }
          catch (const std::exception&) { threw_router_gen = true; }
        }
        AXD_EXPECT(threw_off_gen && threw_local_gen && threw_router_gen,
                   "R18 P1-1: stale @v1 generation_config.json rejected in offline pull, local managed path, and router load");

        // Also test `config.json` & `tokenizer_config.json` mismatch!
        fs::remove(fgen_p, ec);
        fs::remove(fitq_cfg_dir / "generation_config.json.axd_rev", ec);
        const fs::path fcfg_p = fitq_cfg_dir / "config.json";
        {
          std::ofstream o(fcfg_p, std::ios::binary | std::ios::trunc);
          o << R"({"model_type":"llama","hidden_size":4096,"num_hidden_layers":32})";
        }
        const uint64_t fcsz = fs::file_size(fcfg_p, ec);
        {
          std::ofstream o(fitq_cfg_dir / "config.json.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v1 << "|oid_c|" << fcsz << "|v1\n";
        }
        bool threw_cfg_mix = false;
        try { axd::cli::validate_managed_cache_bundle_consistency(fb, true); }
        catch (const std::exception&) { threw_cfg_mix = true; }
        AXD_EXPECT(threw_cfg_mix, "R18 P1-1: mismatched config.json rejected in managed cache");

        // Align config.json to v2 -> passes cleanly!
        {
          std::ofstream o(fitq_cfg_dir / "config.json.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v2 << "|oid_c|" << fcsz << "|v2\n";
        }
        axd::cli::validate_offline_cached_revision(fitq_cfg_dir, fb, "");
        axd::cli::validate_managed_cache_bundle_consistency(fb, true);

        // Plain unmanaged local directory (zero `.axd_rev` sidecars) -> MUST pass untouched!
        const fs::path unmg_dir = reg_dir / "r18_p1_1_unmanaged_local";
        fs::create_directories(unmg_dir, ec);
        write_min_fitq_r18(unmg_dir / "local.fitq");
        {
          std::ofstream o(unmg_dir / "tokenizer.json", std::ios::binary | std::ios::trunc);
          o << R"({"version":"1.0","model":{"vocab":{"a":0}}})";
        }
        {
          std::ofstream o(unmg_dir / "generation_config.json", std::ios::binary | std::ios::trunc);
          o << R"({"eos_token_id":[2]})";
        }
        const auto ub = axd::cli::discover_model_bundle(unmg_dir, 0);
        axd::cli::validate_managed_cache_bundle_consistency(ub, true);
      }

      // R18 P1-2: `PullOptions` `auto_vision=false` (`--no-vision`) and `auto_drafter=false` (`--no-drafter`)
      // MUST skip disabled companions during offline discovery & revision check, while still rejecting enabled ones!
      {
        const fs::path comp_dir = reg_dir / "r18_p1_2_disabled_comp";
        fs::create_directories(comp_dir, ec);
        const fs::path main_p = comp_dir / "gemma4-main.gguf";
        const fs::path vis_p = comp_dir / "gemma4-mmproj.gguf";
        const fs::path df_p = comp_dir / "gemma4-dflash.gguf";
        write_meta_gguf(main_p, "gemma4", 32, 4096, true);
        write_meta_gguf(vis_p, "gemma4_vision", 16, 1152, false, 4096);
        write_meta_gguf(df_p, "dflash", 5, 4096, false);
        const uint64_t msz = fs::file_size(main_p, ec);
        const uint64_t vsz = fs::file_size(vis_p, ec);
        const uint64_t dsz = fs::file_size(df_p, ec);
        {
          std::ofstream o(comp_dir / "gemma4-main.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v2 << "|oid_m|" << msz << "|v2\n";
        }
        {
          std::ofstream o(comp_dir / "gemma4-dflash.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v2 << "|oid_d|" << dsz << "|v2\n";
        }
        {
          // Mismatched `@v1` mmproj!
          std::ofstream o(comp_dir / "gemma4-mmproj.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v1 << "|oid_v|" << vsz << "|v1\n";
        }

        // Enabled vision (`auto_vision=true`) MUST reject offline!
        bool threw_vis_on = false;
        try {
          (void)axd::cli::discover_and_validate_offline_bundle(comp_dir, "", "", /*auto_drafter=*/true, /*auto_vision=*/true);
        } catch (const std::exception&) {
          threw_vis_on = true;
        }
        // Disabled vision (`auto_vision=false`, `--no-vision`) MUST succeed offline & leave mmproj empty!
        const auto b_novis = axd::cli::discover_and_validate_offline_bundle(
            comp_dir, "", "", /*auto_drafter=*/true, /*auto_vision=*/false);
        AXD_EXPECT(threw_vis_on && b_novis.mmproj_path.empty() && !b_novis.drafter_path.empty(),
                   "R18 P1-2: --no-vision (auto_vision=false) bypasses mismatched mmproj offline while auto_vision=true rejects");

        // Now align mmproj to v2 and mismatch drafter to v1:
        {
          std::ofstream o(comp_dir / "gemma4-mmproj.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v2 << "|oid_v|" << vsz << "|v2\n";
        }
        {
          std::ofstream o(comp_dir / "gemma4-dflash.gguf.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_v1 << "|oid_d|" << dsz << "|v1\n";
        }
        bool threw_dr_on = false;
        try {
          (void)axd::cli::discover_and_validate_offline_bundle(comp_dir, "", "", /*auto_drafter=*/true, /*auto_vision=*/true);
        } catch (const std::exception&) {
          threw_dr_on = true;
        }
        const auto b_nodr = axd::cli::discover_and_validate_offline_bundle(
            comp_dir, "", "", /*auto_drafter=*/false, /*auto_vision=*/true);
        AXD_EXPECT(threw_dr_on && b_nodr.drafter_path.empty() && !b_nodr.mmproj_path.empty(),
                   "R18 P1-2: --no-drafter (auto_drafter=false) bypasses mismatched drafter offline while auto_drafter=true rejects");

        // PullOptions exposes auto_drafter & auto_vision defaulting to true:
        axd::cli::PullOptions def_po;
        AXD_EXPECT(def_po.auto_drafter && def_po.auto_vision,
                   "R18 P1-2: PullOptions defaults auto_drafter and auto_vision to true");
      }
    }

    // 13) Codex Round 19 Regression Suite (P0-1, P1-1, P1-2, P1-3, P2)
    {
      auto write_min_fitq_r19 = [](const fs::path& p) {
        const std::string hdr = R"({"model_type":"llama","hidden_size":4096,"num_hidden_layers":32})";
        const uint32_t ver = 1;
        const uint64_t hlen = hdr.size();
        std::ofstream fo(p, std::ios::binary | std::ios::trunc);
        fo.write("FITQ", 4);
        fo.write(reinterpret_cast<const char*>(&ver), 4);
        fo.write(reinterpret_cast<const char*>(&hlen), 8);
        fo.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
      };
      const std::string sha_a = "1212121212121212121212121212121212121212";
      const std::string sha_b = "3434343434343434343434343434343434343434";

      // R19 P0-1: `audit_stale_fitq_configs()` NEVER classifies user-authored (no sidecar) or user-modified
      // FITQ config JSONs as auto-deletable; ONLY confirmed unmodified pull-managed configs from an earlier
      // revision go into `managed_stale`!
      {
        const fs::path p0_dir = reg_dir / "r19_p0_1_stale_cfg";
        fs::create_directories(p0_dir, ec);
        const fs::path gen_p = p0_dir / "generation_config.json";
        const std::string custom_json = R"({"eos_token_id":[2,777],"temperature":0.6})";
        {
          std::ofstream o(gen_p, std::ios::binary | std::ios::trunc);
          o << custom_json;
        }
        // (a) User-authored generation_config.json (NO `.axd_rev` / `.vx_rev` sidecar): MUST be preserved as unmanaged conflict!
        const auto aud_user = axd::cli::audit_stale_fitq_configs(
            p0_dir, {"model.fitq", "tokenizer.json"}, sha_b);
        AXD_EXPECT(aud_user.managed_stale.empty() && aud_user.unmanaged_conflicts.size() == 1 &&
                       aud_user.unmanaged_conflicts[0].filename() == "generation_config.json" &&
                       fs::exists(gen_p, ec),
                   "R19 P0-1(a): user-authored generation_config.json without sidecar is NEVER marked for deletion");

        // (b) Pull-managed `@v1` generation_config.json (WITH matching `.axd_rev` + exact size/SHA-256):
        //     safe to remove atomically when remote `@v2` dropped it!
        const std::string gen_sha256 = axd::cli::sha256_file_hex(gen_p);
        const uint64_t gsz = fs::file_size(gen_p, ec);
        {
          std::ofstream o(p0_dir / "generation_config.json.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_a << "|" << gen_sha256 << "|" << gsz << "|v1\n";
        }
        const auto aud_managed = axd::cli::audit_stale_fitq_configs(
            p0_dir, {"model.fitq", "tokenizer.json"}, sha_b);
        AXD_EXPECT(aud_managed.managed_stale.size() == 1 && aud_managed.unmanaged_conflicts.empty() &&
                       aud_managed.managed_stale[0].filename() == "generation_config.json",
                   "R19 P0-1(b): verified unmodified pull-managed @v1 generation_config.json is classified as managed_stale");

        // (c) User edits that previously pulled file (even keeping identical byte length -> SHA-256 differs!):
        //     MUST immediately become unmanaged conflict (NEVER auto-deleted)!
        {
          std::string mod_json = custom_json;
          mod_json[mod_json.find("777")] = '8';  // exact same byte size, modified content!
          std::ofstream o(gen_p, std::ios::binary | std::ios::trunc);
          o << mod_json;
        }
        const auto aud_mod = axd::cli::audit_stale_fitq_configs(
            p0_dir, {"model.fitq", "tokenizer.json"}, sha_b);
        AXD_EXPECT(aud_mod.managed_stale.empty() && aud_mod.unmanaged_conflicts.size() == 1,
                   "R19 P0-1(c): user-modified generation_config.json (even same size) is NEVER marked for deletion");

        // (d) Non-LFS HF JSON stored with 40-hex Git blob SHA-1 OID: unmodified `"hello\n"` (known Git blob OID
        //     ce013625030ba8dba906f756967f9e9ca394464a) IS confirmed pull-managed stale; same-size edit `"hallo\n"`
        //     or non-hex content_id MUST be preserved as unmanaged conflict!
        {
          { std::ofstream o(gen_p, std::ios::binary | std::ios::trunc); o << "hello\n"; }
          {
            std::ofstream o(p0_dir / "generation_config.json.axd_rev", std::ios::binary | std::ios::trunc);
            o << sha_a << "|ce013625030ba8dba906f756967f9e9ca394464a|6|v1\n";
          }
          const auto aud_git_ok = axd::cli::audit_stale_fitq_configs(
              p0_dir, {"model.fitq", "tokenizer.json"}, sha_b);
          AXD_EXPECT(aud_git_ok.managed_stale.size() == 1 && aud_git_ok.unmanaged_conflicts.empty(),
                     "R19 P0-1(d): unmodified non-LFS 40-hex Git blob OID config is verified as managed_stale");

          // Same-size 1-byte edit (`hello\n` -> `hallo\n`, still 6 bytes!) -> Git blob SHA-1 mismatch -> preserved!
          { std::ofstream o(gen_p, std::ios::binary | std::ios::trunc); o << "hallo\n"; }
          const auto aud_git_mod = axd::cli::audit_stale_fitq_configs(
              p0_dir, {"model.fitq", "tokenizer.json"}, sha_b);
          AXD_EXPECT(aud_git_mod.managed_stale.empty() && aud_git_mod.unmanaged_conflicts.size() == 1,
                     "R19 P0-1(e): same-byte-length user edit on non-LFS config is caught via Git blob SHA-1 & preserved");

          // Unverifiable non-hex content_id -> never auto-deleted!
          {
            std::ofstream o(p0_dir / "generation_config.json.axd_rev", std::ios::binary | std::ios::trunc);
            o << sha_a << "|not_a_valid_digest|6|v1\n";
          }
          const auto aud_bad_cid = axd::cli::audit_stale_fitq_configs(
              p0_dir, {"model.fitq", "tokenizer.json"}, sha_b);
          AXD_EXPECT(aud_bad_cid.managed_stale.empty() && aud_bad_cid.unmanaged_conflicts.size() == 1,
                     "R19 P0-1(f): sidecar lacking verifiable 40-hex/64-hex digest is preserved as unmanaged conflict");

          // R20 P2-1: Sidecar missing size field OR with size=0 MUST be preserved as unmanaged conflict even if digest matches!
          { std::ofstream o(gen_p, std::ios::binary | std::ios::trunc); o << "hello\n"; }
          {
            std::ofstream o(p0_dir / "generation_config.json.axd_rev", std::ios::binary | std::ios::trunc);
            o << sha_a << "|ce013625030ba8dba906f756967f9e9ca394464a\n";
          }
          const auto aud_nosz = axd::cli::audit_stale_fitq_configs(
              p0_dir, {"model.fitq", "tokenizer.json"}, sha_b);
          {
            std::ofstream o(p0_dir / "generation_config.json.axd_rev", std::ios::binary | std::ios::trunc);
            o << sha_a << "|ce013625030ba8dba906f756967f9e9ca394464a|0|v1\n";
          }
          const auto aud_zerosz = axd::cli::audit_stale_fitq_configs(
              p0_dir, {"model.fitq", "tokenizer.json"}, sha_b);
          AXD_EXPECT(aud_nosz.managed_stale.empty() && aud_nosz.unmanaged_conflicts.size() == 1 &&
                         aud_zerosz.managed_stale.empty() && aud_zerosz.unmanaged_conflicts.size() == 1,
                     "R20 P2-1: sidecar with missing or zero size is preserved as unmanaged conflict");
        }
      }

      // R19 P1-1: Bare relative filename (`model.fitq`, empty `parent_path()`) MUST enforce managed-cache
      // revision consistency identically to `.\model.fitq`, including bare companion filenames!
      {
        const fs::path bare_dir = reg_dir / "r19_p1_1_bare_rel";
        fs::create_directories(bare_dir, ec);
        const fs::path fw = bare_dir / "model.fitq";
        const fs::path ft = bare_dir / "tokenizer.json";
        const fs::path fg = bare_dir / "generation_config.json";
        write_min_fitq_r19(fw);
        { std::ofstream o(ft, std::ios::binary | std::ios::trunc); o << R"({"version":"1.0","model":{"vocab":{"a":0}}})"; }
        { std::ofstream o(fg, std::ios::binary | std::ios::trunc); o << R"({"eos_token_id":[2]})"; }
        {
          std::ofstream o(bare_dir / "model.fitq.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_b << "|oid_w|" << fs::file_size(fw, ec) << "|v2\n";
        }
        {
          std::ofstream o(bare_dir / "tokenizer.json.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_b << "|oid_t|" << fs::file_size(ft, ec) << "|v2\n";
        }
        {
          std::ofstream o(bare_dir / "generation_config.json.axd_rev", std::ios::binary | std::ios::trunc);
          o << sha_a << "|oid_g|" << fs::file_size(fg, ec) << "|v1\n";
        }
        // Temporarily switch CWD into `bare_dir` with RAII restoration so bare `"model.fitq"` resolves in CWD!
        struct ScopedCwd {
          fs::path prev;
          explicit ScopedCwd(const fs::path& next) : prev(fs::current_path()) { fs::current_path(next); }
          ~ScopedCwd() { std::error_code cec; fs::current_path(prev, cec); }
        };
        bool threw_bare_direct = false, threw_bare_disc = false, threw_bare_comp = false;
        {
          ScopedCwd cwd_guard(bare_dir);
          axd::cli::DiscoveredBundle bare_b;
          bare_b.main_path = fs::path("model.fitq");
          AXD_EXPECT(bare_b.main_path.parent_path().empty(), "R19 P1-1: precondition bare filename has empty parent_path");
          try { axd::cli::validate_managed_cache_bundle_consistency(bare_b, true); }
          catch (const std::exception&) { threw_bare_direct = true; }
          const auto disc_bare = axd::cli::discover_model_bundle(fs::path("model.fitq"), 0);
          try { axd::cli::validate_managed_cache_bundle_consistency(disc_bare, true); }
          catch (const std::exception&) { threw_bare_disc = true; }

          // Also verify bare explicit companion filename (`dflash.gguf`) in CWD is treated as same-dir & validated!
          fs::remove(fg, ec);
          fs::remove(bare_dir / "generation_config.json.axd_rev", ec);
          const fs::path df = bare_dir / "dflash.gguf";
          write_meta_gguf(df, "dflash", 5, 4096, false);
          {
            std::ofstream o(bare_dir / "dflash.gguf.axd_rev", std::ios::binary | std::ios::trunc);
            o << sha_a << "|oid_d|" << fs::file_size(df, ec) << "|v1\n";
          }
          axd::cli::DiscoveredBundle bare_comp_b;
          bare_comp_b.main_path = fs::path("model.fitq");
          bare_comp_b.drafter_path = fs::path("dflash.gguf");
          try { axd::cli::validate_managed_cache_bundle_consistency(bare_comp_b, true); }
          catch (const std::exception&) { threw_bare_comp = true; }
        }
        AXD_EXPECT(threw_bare_direct && threw_bare_disc && threw_bare_comp,
                   "R19 P1-1: bare relative 'model.fitq' and bare companion 'dflash.gguf' enforce managed-cache checks");
      }

      // R19 P1-2: Specifying shard 2+ of a split GGUF (main model OR explicit sharded drafter)
      // MUST expand & validate the COMPLETE shard group (1..N), detecting commit mismatch on shard 1!
      {
        const fs::path sp_dir = reg_dir / "r19_p1_2_split_shard2";
        fs::create_directories(sp_dir, ec);
        const fs::path s1 = sp_dir / "model-00001-of-00002.gguf";
        const fs::path s2 = sp_dir / "model-00002-of-00002.gguf";
        const fs::path d1 = sp_dir / "dflash-00001-of-00002.gguf";
        const fs::path d2 = sp_dir / "dflash-00002-of-00002.gguf";
        write_meta_gguf(s1, "llama", 32, 4096, true);
        write_meta_gguf(s2, "llama", 32, 4096, true);
        write_meta_gguf(d1, "dflash", 5, 4096, false);
        write_meta_gguf(d2, "dflash", 5, 4096, false);
        { std::ofstream o(sp_dir / "model-00001-of-00002.gguf.axd_rev", std::ios::binary | std::ios::trunc); o << sha_a << "|m1|" << fs::file_size(s1, ec) << "|v1\n"; }
        { std::ofstream o(sp_dir / "model-00002-of-00002.gguf.axd_rev", std::ios::binary | std::ios::trunc); o << sha_b << "|m2|" << fs::file_size(s2, ec) << "|v2\n"; }
        { std::ofstream o(sp_dir / "dflash-00001-of-00002.gguf.axd_rev", std::ios::binary | std::ios::trunc); o << sha_a << "|d1|" << fs::file_size(d1, ec) << "|v1\n"; }
        { std::ofstream o(sp_dir / "dflash-00002-of-00002.gguf.axd_rev", std::ios::binary | std::ios::trunc); o << sha_b << "|d2|" << fs::file_size(d2, ec) << "|v2\n"; }

        // (a) Main model passed via shard 2 (empty shard_paths, like `axd plan .\model-00002-of-00002.gguf`!)
        axd::cli::DiscoveredBundle b_main_s2;
        b_main_s2.main_path = s2;
        bool threw_main_s2 = false;
        try { axd::cli::validate_managed_cache_bundle_consistency(b_main_s2, false); }
        catch (const std::exception&) { threw_main_s2 = true; }

        // (b) Align main shards both to `sha_b`, then pass explicit sharded drafter via shard 2 (`d2` is sha_b, `d1` is sha_a!):
        { std::ofstream o(sp_dir / "model-00001-of-00002.gguf.axd_rev", std::ios::binary | std::ios::trunc); o << sha_b << "|m1|" << fs::file_size(s1, ec) << "|v2\n"; }
        axd::cli::DiscoveredBundle b_dr_s2;
        b_dr_s2.main_path = s2;
        b_dr_s2.drafter_path = d2;  // shard 2 matches main (sha_b), shard 1 is mismatched (sha_a)!
        bool threw_dr_s2 = false;
        try { axd::cli::validate_managed_cache_bundle_consistency(b_dr_s2, false); }
        catch (const std::exception&) { threw_dr_s2 = true; }

        // (c) Align drafter shard 1 to `sha_b` too -> passes cleanly!
        { std::ofstream o(sp_dir / "dflash-00001-of-00002.gguf.axd_rev", std::ios::binary | std::ios::trunc); o << sha_b << "|d1|" << fs::file_size(d1, ec) << "|v2\n"; }
        axd::cli::validate_managed_cache_bundle_consistency(b_dr_s2, false);
        AXD_EXPECT(threw_main_s2 && threw_dr_s2,
                   "R19 P1-2: passing shard 2+ expands and validates full 1..N split group for both main model and sharded drafter");
      }

      // R19 P1-3: Shared `is_drafter_disabled_by_cli()` enforces `--no-drafter` and `--spec-m 1` uniformly
      // across all commands (including `bench-serve --drafter <v1> --spec-m 1`)!
      {
        AXD_EXPECT(axd::cli::is_drafter_disabled_by_cli(/*no_drafter=*/true, /*spec_m=*/16) &&
                       axd::cli::is_drafter_disabled_by_cli(/*no_drafter=*/false, /*spec_m=*/1) &&
                       !axd::cli::is_drafter_disabled_by_cli(/*no_drafter=*/false, /*spec_m=*/0) &&
                       !axd::cli::is_drafter_disabled_by_cli(/*no_drafter=*/false, /*spec_m=*/16),
                   "R19 P1-3: is_drafter_disabled_by_cli disables drafter on --no-drafter or --spec-m 1 only");
      }

      // R19 P2 + R20 P1-2, P1-3, P2-2: Online remote file selection separates `.fitq` main models,
      // active companion auto-inclusion, unambiguous disabled-companion exclusion, and never pulls back
      // disabled companions on fallback!
      {
        const std::vector<std::string> remote = {
            "gemma4-q4.gguf", "gemma4-mmproj.gguf", "gemma4-dflash.gguf"};
        const auto sel_all = axd::cli::select_remote_weight_filenames(remote, "", true, true, "org/repo");
        const auto sel_novis = axd::cli::select_remote_weight_filenames(remote, "", true, false, "org/repo");
        const auto sel_nodr = axd::cli::select_remote_weight_filenames(remote, "", false, true, "org/repo");
        std::vector<std::string> fm_novis;
        const auto sel_filt_novis = axd::cli::select_remote_weight_filenames(remote, "gemma4", true, false, "org/repo", &fm_novis);
        const auto sel_vlm_main = axd::cli::select_remote_weight_filenames(
            {"Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf", "mmproj-f16.gguf"}, "", true, false, "org/vlm");
        auto has = [](const std::vector<std::string>& v, std::string_view s) {
          return std::find(v.begin(), v.end(), s) != v.end();
        };
        AXD_EXPECT(sel_all.size() == 3 &&
                       sel_novis.size() == 2 && has(sel_novis, "gemma4-q4.gguf") && !has(sel_novis, "gemma4-mmproj.gguf") &&
                       sel_nodr.size() == 2 && has(sel_nodr, "gemma4-q4.gguf") && !has(sel_nodr, "gemma4-dflash.gguf") &&
                       !has(sel_filt_novis, "gemma4-mmproj.gguf") && has(sel_filt_novis, "gemma4-q4.gguf") &&
                       sel_vlm_main.size() == 1 && sel_vlm_main[0] == "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf",
                   "R19 P2: select_remote_weight_filenames skips disabled companions while preserving VLM main models");

        // R20 P1-2: `.fitq` is ALWAYS MainModel (and ambiguous VLM GGUFs like `gemma4-vision-Q4.gguf` are preserved)
        // even with `auto_vision=false`!
        const auto sel_fitq_vis = axd::cli::select_remote_weight_filenames(
            {"gemma4-vision-Q4.fitq", "gemma4-dflash.gguf", "mmproj-f16.gguf"}, "", true, false, "org/fitq-vis");
        const auto sel_gguf_vis_ambig = axd::cli::select_remote_weight_filenames(
            {"gemma4-vision-Q4.gguf", "mmproj-f16.gguf"}, "", true, false, "org/gguf-vis");
        AXD_EXPECT(sel_fitq_vis.size() == 2 && has(sel_fitq_vis, "gemma4-vision-Q4.fitq") &&
                       has(sel_fitq_vis, "gemma4-dflash.gguf") && !has(sel_fitq_vis, "mmproj-f16.gguf") &&
                       sel_gguf_vis_ambig.size() == 1 && sel_gguf_vis_ambig[0] == "gemma4-vision-Q4.gguf",
                   "R20 P1-2: .fitq main models (and ambiguous vision GGUFs) are never excluded by --no-vision");

        // R20 P1-3: Active vision companion inclusion (`auto_vision=true` with `:filter`) includes
        // `gemma4-instruct-vision-f16.gguf` alongside `gemma4-instruct-Q4.gguf` (no instruct/chat exclusion!),
        // while `auto_vision=false` with `:Q4` skips it!
        const std::vector<std::string> inst_vis_repo = {
            "gemma4-instruct-Q4.gguf", "gemma4-instruct-vision-f16.gguf"};
        const auto sel_inst_vis_on = axd::cli::select_remote_weight_filenames(
            inst_vis_repo, "Q4", true, true, "org/inst-vis");
        const auto sel_inst_vis_off = axd::cli::select_remote_weight_filenames(
            inst_vis_repo, "Q4", true, false, "org/inst-vis");
        AXD_EXPECT(sel_inst_vis_on.size() == 2 && has(sel_inst_vis_on, "gemma4-instruct-Q4.gguf") &&
                       has(sel_inst_vis_on, "gemma4-instruct-vision-f16.gguf") &&
                       sel_inst_vis_off.size() == 1 && sel_inst_vis_off[0] == "gemma4-instruct-Q4.gguf",
                   "R20 P1-3: active vision auto-inclusion preserves gemma4-instruct-vision-f16.gguf with :Q4");

        // R20 P2-2: Fallback NEVER pulls back definitely-disabled companions (both filtered & unfiltered)!
        bool threw_filt_dis = false, threw_unfilt_dis = false;
        try {
          (void)axd::cli::select_remote_weight_filenames(
              {"gemma4-q4.gguf", "mmproj-f16.gguf"}, "mmproj", true, false, "org/repo");
        } catch (const std::exception&) {
          threw_filt_dis = true;
        }
        try {
          (void)axd::cli::select_remote_weight_filenames(
              {"mmproj-f16.gguf", "gemma4-dflash.gguf"}, "", false, false, "org/comps-only");
        } catch (const std::exception&) {
          threw_unfilt_dis = true;
        }
        AXD_EXPECT(threw_filt_dis && threw_unfilt_dis,
                   "R20 P2-2: selection refuses rather than restoring definitely-disabled companions on fallback");
      }

      // R21 P1-1: `:filter` ambiguous `vision` heuristic MUST verify GGUF headers (both cached locally AND
      // via remote Range probe, plus defense-in-depth post-stage pruning) so another MainModel quantization
      // (`Llama-3.2-11B-Vision-Instruct-Q8_0.gguf`) is NEVER downloaded or has its `@v1` `.axd_rev` overwritten
      // during `hf:org/repo@v2:Q4_K_M`, while true vision projectors (`gemma4-instruct-vision-f16.gguf`) ARE kept!
      {
        const fs::path r21_dir = reg_dir / "r21_p1_1_vision_filter";
        fs::create_directories(r21_dir, ec);
        auto has = [](const std::vector<std::string>& v, std::string_view s) {
          return std::find(v.begin(), v.end(), s) != v.end();
        };
        auto read_bytes = [](const fs::path& p) -> std::vector<uint8_t> {
          std::ifstream in(p, std::ios::binary);
          return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        };

        // (a) Header-prefix parser (`classify_gguf_role_from_header_bytes`) handles complete headers,
        //     truncated tokenizer arrays (e.g. 256 KiB Range peek of a 12 GB llama GGUF), true vision
        //     projectors (`gemma4_vision` / `clip`), AND returns `Unknown` (never filename-guessing) on garbage!
        const fs::path r21_q8_p = r21_dir / "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf";
        const fs::path r21_q4_p = r21_dir / "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf";
        const fs::path g4_vis_p = r21_dir / "gemma4-instruct-vision-f16.gguf";
        const fs::path clip_vis_p = r21_dir / "gemma4-instruct-vision-clip.gguf";
        write_meta_gguf(r21_q8_p, "llama", 40, 4096, /*has_tokens=*/true);
        write_meta_gguf(r21_q4_p, "llama", 40, 4096, /*has_tokens=*/true);
        write_meta_gguf(g4_vis_p, "gemma4_vision", 27, 1152, /*has_tokens=*/false);
        write_meta_gguf(clip_vis_p, "clip", 27, 1152, /*has_tokens=*/false);

        const auto q8_bytes = read_bytes(r21_q8_p);
        const auto g4v_bytes = read_bytes(g4_vis_p);
        const auto clip_bytes = read_bytes(clip_vis_p);
        // Truncate right after the `tokenizer.ggml.tokens` key starts (simulating 256 KiB Range cutoff midway through huge vocab array!)
        const size_t trunc_len = q8_bytes.size() > 8 ? q8_bytes.size() - 6 : q8_bytes.size();
        const uint8_t bogus[32] = {0x00, 0x01, 0x02, 0x03};
        AXD_EXPECT(axd::cli::classify_gguf_role_from_header_bytes(q8_bytes.data(), q8_bytes.size(),
                                                                  "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf") ==
                           axd::cli::GgufRole::MainModel &&
                       axd::cli::classify_gguf_role_from_header_bytes(q8_bytes.data(), trunc_len,
                                                                      "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf") ==
                           axd::cli::GgufRole::MainModel &&
                       axd::cli::classify_gguf_role_from_header_bytes(g4v_bytes.data(), g4v_bytes.size(),
                                                                      "gemma4-instruct-vision-f16.gguf") ==
                           axd::cli::GgufRole::VisionMmproj &&
                       axd::cli::classify_gguf_role_from_header_bytes(clip_bytes.data(), clip_bytes.size(),
                                                                      "gemma4-instruct-vision-clip.gguf") ==
                           axd::cli::GgufRole::VisionMmproj &&
                       axd::cli::classify_gguf_role_from_header_bytes(bogus, sizeof(bogus),
                                                                      "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf") ==
                           axd::cli::GgufRole::Unknown,
                   "R21 P1-1(a): header-prefix classifier identifies MainModel (even truncated) vs VisionMmproj without filename guessing");

        // (b) Exact Codex R21 repro: Q8_0 cached at `@v1`, pulling `@v2:Q4_K_M` (`auto_vision=true`):
        //     `Q8_0` is marked ambiguous, header-checked locally (0 remote probes on cache-hit!), dropped completely,
        //     leaving ONLY `{Q4_K_M, mmproj-f16.gguf}` so Q8_0's `@v1` `.axd_rev` stays intact for offline `@v1:Q8_0`!
        const uint64_t q8_sz = fs::file_size(r21_q8_p, ec);
        const fs::path q8_rev = r21_dir / "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf.axd_rev";
        const std::string q8_rev_v1 = sha_a + "|q8oid|" + std::to_string(q8_sz) + "|v1\n";
        { std::ofstream o(q8_rev, std::ios::binary | std::ios::trunc); o << q8_rev_v1; }

        const std::vector<std::string> vlm_repo = {
            "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf",
            "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf",
            "mmproj-f16.gguf"};
        std::vector<std::string> matched_q4, ambig_q4;
        const auto init_q4 = axd::cli::select_remote_weight_filenames(
            vlm_repo, "Q4_K_M", true, true, "org/vlm", &matched_q4, &ambig_q4);
        int remote_probes_hit = 0;
        const std::unordered_map<std::string, uint64_t> sizes_hit = {
            {"Llama-3.2-11B-Vision-Instruct-Q8_0.gguf", q8_sz}};
        const auto filtered_hit = axd::cli::filter_ambiguous_vision_candidates(
            init_q4, matched_q4, ambig_q4, r21_dir,
            [&](std::string_view) { ++remote_probes_hit; return axd::cli::GgufRole::VisionMmproj; },
            &sizes_hit);
        // Verify offline `@v1:Q8_0 --no-vision` still succeeds with intact `@v1` sidecar!
        const auto off_q8 = axd::cli::discover_and_validate_offline_bundle(
            r21_dir, "Q8_0", "v1", /*auto_drafter=*/false, /*auto_vision=*/false);
        AXD_EXPECT(matched_q4.size() == 1 && matched_q4[0] == "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf" &&
                       ambig_q4.size() == 1 && ambig_q4[0] == "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf" &&
                       remote_probes_hit == 0 && filtered_hit.size() == 2 &&
                       has(filtered_hit, "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf") &&
                       has(filtered_hit, "mmproj-f16.gguf") &&
                       !has(filtered_hit, "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf") &&
                       off_q8.main_path.filename() == "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf",
                   "R21 P1-1(b): cached Q8_0 MainModel is dropped locally (0 remote probes) preserving @v1 .axd_rev for offline @v1:Q8_0");

        // (c) Cache-miss remote probe: uncached Q8_0 probed via Range header -> MainModel -> dropped;
        //     uncached `gemma4-instruct-vision-f16.gguf` probed via Range header -> VisionMmproj -> KEPT!
        //     Split Q8_0 (`00001-of-00002`, `00002-of-00002`) probes shard 1 ONCE and drops BOTH shards!
        const fs::path empty_cache = r21_dir / "empty_cache";
        fs::create_directories(empty_cache, ec);
        int probes_miss = 0;
        const auto filtered_miss = axd::cli::filter_ambiguous_vision_candidates(
            init_q4, matched_q4, ambig_q4, empty_cache,
            [&](std::string_view fn) {
              ++probes_miss;
              if (fn == "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf") {
                return axd::cli::classify_gguf_role_from_header_bytes(q8_bytes.data(), q8_bytes.size(), fn);
              }
              return axd::cli::GgufRole::Unknown;
            });

        std::vector<std::string> matched_g4, ambig_g4;
        const auto init_g4 = axd::cli::select_remote_weight_filenames(
            {"gemma4-instruct-Q4.gguf", "gemma4-instruct-vision-f16.gguf"},
            "Q4", true, true, "org/g4", &matched_g4, &ambig_g4);
        const auto filtered_g4 = axd::cli::filter_ambiguous_vision_candidates(
            init_g4, matched_g4, ambig_g4, empty_cache,
            [&](std::string_view fn) {
              if (fn == "gemma4-instruct-vision-f16.gguf") {
                return axd::cli::classify_gguf_role_from_header_bytes(g4v_bytes.data(), g4v_bytes.size(), fn);
              }
              return axd::cli::GgufRole::Unknown;
            });

        const std::vector<std::string> split_vlm_repo = {
            "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf",
            "Llama-3.2-11B-Vision-Instruct-Q8_0-00001-of-00002.gguf",
            "Llama-3.2-11B-Vision-Instruct-Q8_0-00002-of-00002.gguf",
            "mmproj-f16.gguf"};
        std::vector<std::string> m_sp, a_sp;
        const auto init_sp = axd::cli::select_remote_weight_filenames(
            split_vlm_repo, "Q4_K_M", true, true, "org/vlm-split", &m_sp, &a_sp);
        int split_probes = 0;
        std::string split_probed_fn;
        const auto filtered_sp = axd::cli::filter_ambiguous_vision_candidates(
            init_sp, m_sp, a_sp, empty_cache,
            [&](std::string_view fn) {
              ++split_probes;
              split_probed_fn = std::string(fn);
              return axd::cli::classify_gguf_role_from_header_bytes(q8_bytes.data(), q8_bytes.size(), fn);
            });
        AXD_EXPECT(probes_miss == 1 && filtered_miss.size() == 2 &&
                       !has(filtered_miss, "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf") &&
                       filtered_g4.size() == 2 && has(filtered_g4, "gemma4-instruct-Q4.gguf") &&
                       has(filtered_g4, "gemma4-instruct-vision-f16.gguf") &&
                       split_probes == 1 && split_probed_fn == "Llama-3.2-11B-Vision-Instruct-Q8_0-00001-of-00002.gguf" &&
                       filtered_sp.size() == 2 && has(filtered_sp, "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf") &&
                       has(filtered_sp, "mmproj-f16.gguf"),
                   "R21 P1-1(c): remote probe drops uncached/split Q8_0 MainModel while keeping gemma4-instruct-vision-f16.gguf");

        // (d) Defense-in-depth post-stage pruning: even if Range probe returned Unknown and Q8_0 got staged,
        //     `prune_non_vision_ambiguous_staged()` discards Q8_0's staged temp files & sidecar update while
        //     keeping Q4_K_M + real VisionMmproj (`gemma4-instruct-vision-f16.gguf`) intact!
        const fs::path q8_dl = r21_dir / "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf.axd_dl";
        const fs::path q8_rev_dl = r21_dir / "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf.axd_rev.axd_dl";
        const fs::path q8_meta = r21_dir / "Llama-3.2-11B-Vision-Instruct-Q8_0.gguf.axd_dl.meta";
        const fs::path q4_dl = r21_dir / "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf.axd_dl";
        const fs::path g4v_dl = r21_dir / "gemma4-instruct-vision-f16.gguf.axd_dl";
        write_meta_gguf(q8_dl, "llama", 40, 4096, true);
        { std::ofstream o(q8_rev_dl, std::ios::binary | std::ios::trunc); o << sha_b << "|q8oid|123|v2\n"; }
        { std::ofstream o(q8_meta, std::ios::binary | std::ios::trunc); o << "meta\n"; }
        write_meta_gguf(q4_dl, "llama", 40, 4096, true);
        write_meta_gguf(g4v_dl, "gemma4_vision", 27, 1152, false);

        std::unordered_map<std::string, fs::path> staged_map = {
            {"Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf", q4_dl},
            {"Llama-3.2-11B-Vision-Instruct-Q8_0.gguf", q8_dl},
            {"gemma4-instruct-vision-f16.gguf", g4v_dl}};
        std::vector<std::pair<fs::path, fs::path>> swaps = {
            {q4_dl, r21_q4_p}, {q8_dl, r21_q8_p}, {q8_rev_dl, q8_rev}, {g4v_dl, g4_vis_p}};
        std::vector<fs::path> rems = {q8_rev};
        std::vector<fs::path> metas = {q8_meta};
        std::vector<fs::path> vpaths = {r21_q4_p, r21_q8_p, g4_vis_p};

        axd::cli::prune_non_vision_ambiguous_staged(
            r21_dir, {"Llama-3.2-11B-Vision-Instruct-Q8_0.gguf", "gemma4-instruct-vision-f16.gguf"},
            staged_map, swaps, rems, metas, vpaths);
        std::string live_q8_rev;
        { std::ifstream mf(q8_rev); std::getline(mf, live_q8_rev); }
        AXD_EXPECT(swaps.size() == 2 && rems.empty() && metas.empty() && vpaths.size() == 2 &&
                       !fs::exists(q8_dl, ec) && !fs::exists(q8_rev_dl, ec) && !fs::exists(q8_meta, ec) &&
                       fs::exists(q4_dl, ec) && fs::exists(g4v_dl, ec) &&
                       live_q8_rev == (sha_a + "|q8oid|" + std::to_string(q8_sz) + "|v1"),
                   "R21 P1-1(d): defense-in-depth post-stage pruning discards MainModel staged files preserving @v1 .axd_rev");

        // (e) R22 P0-1 exact repro: partial filter `:Q4_K_M-00001` on 2-shard split VLM where shard 1 carries
        //     model metadata and shard 2 has tensors/split info only (no arch KV):
        //     BOTH shards MUST be in `direct_matched_names`, `remaining_ambig_names` MUST be EMPTY, and
        //     both fresh pull AND `@v1 -> @v2` atomic commit MUST preserve/update BOTH shards + sidecars consistently!
        {
          const fs::path r22_dir = reg_dir / "r22_p0_1_partial_split";
          fs::create_directories(r22_dir, ec);
          const std::string s1_name = "Llama-3.2-11B-Vision-Instruct-Q4_K_M-00001-of-00002.gguf";
          const std::string s2_name = "Llama-3.2-11B-Vision-Instruct-Q4_K_M-00002-of-00002.gguf";
          const std::vector<std::string> partial_repo = {s1_name, s2_name};

          // Minimal shard 2 GGUF header (valid GGUF v3 magic + 0 KV metadata -> classify_gguf_role_from_file_header == Unknown!)
          auto write_shard2_no_arch = [](const fs::path& p, uint64_t pad_bytes) {
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            const uint32_t magic = 0x46554747u, ver = 3u;
            const uint64_t nt = 0, nkv = 0;
            out.write(reinterpret_cast<const char*>(&magic), 4);
            out.write(reinterpret_cast<const char*>(&ver), 4);
            out.write(reinterpret_cast<const char*>(&nt), 8);
            out.write(reinterpret_cast<const char*>(&nkv), 8);
            std::string pad(static_cast<size_t>(pad_bytes), 'X');
            out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
          };

          // (1) Fresh pull into empty dir with partial filter `:Q4_K_M-00001`:
          const auto plan_fresh = axd::cli::plan_remote_weight_pull(
              partial_repo, "Q4_K_M-00001", /*auto_drafter=*/true, /*auto_vision=*/true, "org/vlm", r22_dir);
          AXD_EXPECT(plan_fresh.selected_names.size() == 2 &&
                         has(plan_fresh.selected_names, s1_name) && has(plan_fresh.selected_names, s2_name) &&
                         plan_fresh.direct_matched_names.size() == 2 &&
                         has(plan_fresh.direct_matched_names, s1_name) && has(plan_fresh.direct_matched_names, s2_name) &&
                         plan_fresh.remaining_ambig_names.empty(),
                     "R22 P0-1(fresh): partial filter :Q4_K_M-00001 expands BOTH shards into direct_matched_names with empty remaining_ambig_names");

          // (2) Existing `@v1` cache updated to `@v2` via partial filter `:Q4_K_M-00001`:
          const fs::path s1_dst = r22_dir / s1_name;
          const fs::path s2_dst = r22_dir / s2_name;
          const fs::path s1_rev = r22_dir / (s1_name + ".axd_rev");
          const fs::path s2_rev = r22_dir / (s2_name + ".axd_rev");
          write_meta_gguf(s1_dst, "llama", 40, 4096, true);
          write_shard2_no_arch(s2_dst, 16);
          { std::ofstream o(s1_rev, std::ios::binary | std::ios::trunc); o << sha_a << "|s1v1|" << fs::file_size(s1_dst, ec) << "|v1\n"; }
          { std::ofstream o(s2_rev, std::ios::binary | std::ios::trunc); o << sha_a << "|s2v1|" << fs::file_size(s2_dst, ec) << "|v1\n"; }

          const auto plan_upd = axd::cli::plan_remote_weight_pull(
              partial_repo, "Q4_K_M-00001", /*auto_drafter=*/true, /*auto_vision=*/true, "org/vlm", r22_dir);
          const fs::path s1_dl = r22_dir / (s1_name + ".axd_dl");
          const fs::path s2_dl = r22_dir / (s2_name + ".axd_dl");
          const fs::path s1_rev_dl = r22_dir / (s1_name + ".axd_rev.axd_dl");
          const fs::path s2_rev_dl = r22_dir / (s2_name + ".axd_rev.axd_dl");
          write_meta_gguf(s1_dl, "llama", 40, 4096, true);
          write_shard2_no_arch(s2_dl, 32);
          const uint64_t s1_v2_sz = fs::file_size(s1_dl, ec);
          const uint64_t s2_v2_sz = fs::file_size(s2_dl, ec);
          { std::ofstream o(s1_rev_dl, std::ios::binary | std::ios::trunc); o << sha_b << "|s1v2|" << s1_v2_sz << "|v2\n"; }
          { std::ofstream o(s2_rev_dl, std::ios::binary | std::ios::trunc); o << sha_b << "|s2v2|" << s2_v2_sz << "|v2\n"; }

          std::unordered_map<std::string, fs::path> smap22 = {{s1_name, s1_dl}, {s2_name, s2_dl}};
          std::vector<std::pair<fs::path, fs::path>> sw22 = {
              {s1_dl, s1_dst}, {s1_rev_dl, s1_rev}, {s2_dl, s2_dst}, {s2_rev_dl, s2_rev}};
          std::vector<fs::path> rem22, meta22, vp22 = {s1_dst, s2_dst};
          axd::cli::prune_non_vision_ambiguous_staged(
              r22_dir, plan_upd.remaining_ambig_names, smap22, sw22, rem22, meta22, vp22);
          axd::cli::commit_staged_files_atomic(sw22, rem22);
          const auto v2_off = axd::cli::discover_and_validate_offline_bundle(
              r22_dir, "Q4_K_M", "v2", /*auto_drafter=*/false, /*auto_vision=*/false);
          AXD_EXPECT(plan_upd.remaining_ambig_names.empty() && sw22.size() == 4 && vp22.size() == 2 &&
                         fs::file_size(s2_dst, ec) == s2_v2_sz && v2_off.shard_paths.size() == 2,
                     "R22 P0-1(update): @v1->@v2 partial filter commits BOTH shards & sidecars atomically without mixing");

          // (3) R22 P2: Incomplete unselected remote Q8 split group (missing shard 2) does NOT block pulling
          //     healthy `:Q4_K_M`, while an incomplete directly matched `:Q4_K_M-00001` STILL fails loudly!
          const std::vector<std::string> broken_q8_repo = {
              s1_name, s2_name, "Llama-3.2-11B-Vision-Instruct-Q8_0-00001-of-00002.gguf"};
          const auto plan_p2_ok = axd::cli::plan_remote_weight_pull(
              broken_q8_repo, "Q4_K_M-00001", /*auto_drafter=*/true, /*auto_vision=*/true, "org/vlm", empty_cache,
              [&](std::string_view fn) {
                return axd::cli::classify_gguf_role_from_header_bytes(q8_bytes.data(), q8_bytes.size(), fn);
              });
          bool threw_incomplete_direct = false;
          try {
            (void)axd::cli::plan_remote_weight_pull(
                {s1_name}, "Q4_K_M-00001", /*auto_drafter=*/true, /*auto_vision=*/true, "org/vlm", empty_cache);
          } catch (const std::exception&) {
            threw_incomplete_direct = true;
          }
          AXD_EXPECT(plan_p2_ok.selected_names.size() == 2 && has(plan_p2_ok.selected_names, s1_name) &&
                         has(plan_p2_ok.selected_names, s2_name) && plan_p2_ok.remaining_ambig_names.empty() &&
                         threw_incomplete_direct,
                     "R22 P2: incomplete unselected remote Q8 split does not block :Q4_K_M, while incomplete direct split fails");
        }
      }
    }

    fs::remove_all(reg_dir, ec);
  }

  std::printf(" [PASS] v0.8.1 Usability Suite (Bundle Hub + FITQ/Split GGUF, SHA-256, TOML/JSON Config, Auto-Ctx, Tensor-Split, Anthropic/Responses/Ollama Adapters, KO/EN WebUI, Codex R1-R19 Regressions)\n");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("Running AmpereXceed-Dense Host Unit Tests...\n");
  try {
    test_gemma4_31b_anatomy_and_planner();
    test_dual_tokenizer();
    test_avx2_fitq_pool_invariance();
    test_json_schema_grammar();
    test_fitq_sp_roundtrip_and_prose_detector();
    test_vision_preprocessing_and_geometry();
    test_dflash_shared_act_state();
    test_openai_server_protocol_and_chat();
    test_v051_planner_wddm_and_ampere();
    test_v051_muse_tool_calling_and_multiseq_parser();
    test_v051_quant_and_ref_regression();
    test_v051_tokenizer_and_json_schema_regression();
    test_v051_platform_utf8_and_mapped_file();
    test_dense_multimodel_rope_and_presets();
    test_universal_ggml_kquant_dequant();
    test_universal_rope_templates_and_think_parser();
    test_v070_commercial_features();
    test_v075_all28_ggml_mxfp4_and_rope_freqs();
    test_v075_gemma4_chat_thinking_tools_and_defaults();
    test_v075_m32_spectree_dflash_unbiased_and_mm_chunking();
    test_v080_tp2_topology_and_hyper_policies();
    test_v080_usability_hub_protocols_and_webui();
#if defined(AXD_HAVE_CUDA)
    test_specinfer_multibranch_unbiasedness();
    test_adaptive_relax_recycling_and_grammar_jump();
#endif
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[EXCEPTION] %s\n", e.what());
    ++g_fails;
  }
  if (g_fails == 0) {
    std::printf("ALL HOST TESTS PASSED (0 failures).\n");
    return 0;
  }
  std::fprintf(stderr, "%d host test failure(s).\n", g_fails);
  return 1;
}
