#pragma once
// Native FITQ 1.0 (`.fitq`) & FITQ 2.0 (Container v2 sharded safetensors + `fitq_manifest.json`)
// Dense Model Binder & Bit-Exact Horizontal FFN Slicer.
// Supports Muse-Glimmer-1.5-30B (Standard & Uncensored), Gemma 4 12B/31B, Llama 3.3 70B, Qwen3 32B, Mistral, Phi.
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "fitq/fitq_file.h"
#include "fitq/fitq2_codec.h"
#include "fitq/fitq2_file.h"
#include "model/dense_model.h"

namespace axd::fitq {

struct Fitq1MatrixView {
  bool is_fitq2 = false;      // true for FITQ 2.0 (`input_major`, FP32 `s_row_f32`, 15 `fq0p5..fq6` codes)
  bool input_major = false;   // true for FITQ 2.0 `[K/16, N/16, W]` tile order; false for FITQ 1.0 `[N/16, K/16, W]`
  vx::fitq::StorageKind kind = vx::fitq::StorageKind::Unknown;
  vx::fitq::ExactDtype exact_dtype = vx::fitq::ExactDtype::Unknown;
  uint8_t code = 0;           // FITQ 1.0: 1..7 (`vx::fitq::CodeType`) | FITQ 2.0: 1..15 (`vx::fitq2::Fitq2Code`)
  int nrows = 0;              // N (output features)
  int ncols = 0;              // K (input features)
  int rot_in = 1;
  int rot_out = 1;
  int a8_block_size = 128;    // FITQ 2.0 `meta.a8_block_size` (0 = whole-token A8)
  float unit = 0.0f;
  float centre = 0.0f;        // FITQ 2.0 exact centre (`c256 / 256.0f`)
  int32_t c256 = 0;
  int tile_words = 0;         // u32 words per 16x16 tile (for Packed)

  const uint32_t* streams = nullptr;        // [(N/16)*(K/16)*W] (Packed)
  const uint8_t* u8 = nullptr;              // [N*K] (Plain8 / Int8Row)
  const uint8_t* exact_data = nullptr;      // [N*K*elem_bytes] (Exact: F16/BF16/F32)
  const uint16_t* s_row = nullptr;          // [N] fp16 (FITQ 1.0)
  const float* s_row_f32 = nullptr;         // [N] fp32 (FITQ 2.0 packed / plain8)
  const uint32_t* out_signs = nullptr;      // [ceil(N/32)] u32 (nullptr if rot_out <= 1)
  const uint32_t* sign_in = nullptr;        // [ceil(K/32)] u32 (nullptr if rot_in <= 1)
  std::vector<uint32_t> owned_streams;      // Owned sliced streams when splitting fused `input_major` gate_up
  std::vector<float> owned_s_row_f32;       // Owned promoted FP32 row scales (e.g. FITQ 2.0 tied Int8Row head)
  std::vector<uint32_t> owned_out_signs;    // Owned shifted sign bits when slicing non-32-aligned fused gate_up
  std::string sign_in_name;

  uint64_t streams_bytes = 0;
  uint64_t s_row_bytes = 0;
  uint64_t out_signs_bytes = 0;
  uint64_t sign_in_bytes = 0;
  uint64_t total_bytes = 0;

  bool valid() const {
    return nrows > 0 && ncols > 0 &&
           (eff_streams() != nullptr || u8 != nullptr || exact_data != nullptr);
  }
  bool is_packed() const { return kind == vx::fitq::StorageKind::Packed && eff_streams() != nullptr; }
  bool is_plain8() const {
    return (kind == vx::fitq::StorageKind::Plain8 || kind == vx::fitq::StorageKind::Int8Row) && u8 != nullptr;
  }
  bool is_exact() const { return kind == vx::fitq::StorageKind::Exact && exact_data != nullptr; }
  const uint32_t* eff_streams() const { return !owned_streams.empty() ? owned_streams.data() : streams; }
  const float* eff_s_row_f32() const { return !owned_s_row_f32.empty() ? owned_s_row_f32.data() : s_row_f32; }
  const uint32_t* eff_out_signs() const { return !owned_out_signs.empty() ? owned_out_signs.data() : out_signs; }
};

struct Fitq1LayerWeights {
  std::vector<float> attn_norm;
  std::vector<float> attn_norm_bias;
  std::vector<float> post_attn_norm;
  std::vector<float> ffn_norm;
  std::vector<float> ffn_norm_bias;
  std::vector<float> post_ffn_norm;
  std::vector<float> q_norm;
  std::vector<float> k_norm;
  std::vector<float> bq;
  std::vector<float> bk;
  std::vector<float> bv;
  std::vector<float> bo;
  std::vector<float> b_ffn_gate;
  std::vector<float> b_ffn_up;
  std::vector<float> b_ffn_down;
  float layer_scalar = 1.0f;
  bool has_layer_scalar = false;

  Fitq1MatrixView wq;
  Fitq1MatrixView wk;
  Fitq1MatrixView wv;
  Fitq1MatrixView wqkv;  // Fused `self_attn.qkv_proj.weight` (Phi-3/4, InternLM2, Falcon)
  Fitq1MatrixView wgate;
  Fitq1MatrixView wo;

  Fitq1MatrixView ffn_gate;
  Fitq1MatrixView ffn_up;
  Fitq1MatrixView ffn_down;

  int ffn_rot_align = 128;  // lcm(128, gate.rot_out, up.rot_out, down.rot_in), or lcm(16, ...) when n_ff % 128 != 0
};

struct Fitq1DenseWeights {
  bool is_fitq2 = false;
  int a8_block_size = 128;
  std::shared_ptr<vx::fitq::FitqFile> file;
  std::shared_ptr<vx::fitq2::Fitq2Model> file_v2;
  axd::model::DenseModelSpec spec;

  const vx::fitq::TensorRecord* embed_rec = nullptr;
  const vx::fitq2::TensorRecord* embed_rec_v2 = nullptr;
  Fitq1MatrixView head;
  std::vector<float> output_norm;
  std::vector<float> output_norm_bias;
  std::vector<Fitq1LayerWeights> layers;

  int32_t bos_id = -1;
  int32_t eos_id = -1;
  int32_t pad_id = -1;
  std::filesystem::path tokenizer_json_path;
  bool has_vision_weights = false;
  std::filesystem::path vision_fitq2_path;  // Non-empty when embedded vision tower lives in the FITQ 2.0 folder

  // Decodes token embedding row `token_id` into `out_f32[0..n_embd-1]` multiplied by `scale`.
  void decode_embedding_row(int32_t token_id, float* out_f32, float scale = 1.0f) const;
};

// Returns true if `path` is a FITQ 2.0 directory (`fitq_manifest.json` version == 2),
// a `fitq_manifest.json` file, or a `.safetensors` shard inside a FITQ 2.0 directory.
bool is_fitq2_path(const std::filesystem::path& path);

// Returns true if `path` is a standalone FITQ 2.0 DFlash/DFlash2 drafter (`meta.drafter` present).
bool is_fitq2_drafter_path(const std::filesystem::path& path);

// Returns true if `path` is a FITQ 2.0 container containing embedded vision tower tensors (`model.vision_tower.*` etc.).
bool is_fitq2_vision_path(const std::filesystem::path& path);

// Returns true if `path` is either FITQ 1.0 (`.fitq`) or FITQ 2.0 (Container v2).
bool is_any_fitq_path(const std::filesystem::path& path);

// Opens a FITQ 1.0 (`.fitq`) OR FITQ 2.0 (directory / `fitq_manifest.json` / shard) checkpoint and binds all dense weights.
Fitq1DenseWeights bind_dense_fitq(const std::filesystem::path& path,
                                  const vx::fitq::OpenOptions& open_opts = {});

// Opens a FITQ 2.0 checkpoint directly and binds all dense weights.
Fitq1DenseWeights bind_dense_fitq2(const std::filesystem::path& path,
                                   const vx::fitq2::OpenOptions& open_opts = {});

// Bit-exact horizontal row slice [r0 .. r0 + nrows_slice) of a Packed matrix [N, K] (FITQ 1.0 row-major OR FITQ 2.0 input_major).
size_t packed_row_slice_streams_bytes(const Fitq1MatrixView& m, int nrows_slice);
void copy_packed_row_slice(const Fitq1MatrixView& m, int r0, int nrows_slice,
                           uint32_t* streams_dst, uint16_t* s_row_dst, uint32_t* out_signs_dst,
                           float* s_row_f32_dst = nullptr);

// Bit-exact horizontal column slice [c0 .. c0 + ncols_slice) of a Packed matrix [N, K] (FITQ 1.0 row-major OR FITQ 2.0 input_major).
size_t packed_col_slice_streams_bytes(const Fitq1MatrixView& m, int ncols_slice);
void copy_packed_col_slice(const Fitq1MatrixView& m, int c0, int ncols_slice,
                           uint32_t* streams_dst, uint32_t* sign_in_dst);

}  // namespace axd::fitq
