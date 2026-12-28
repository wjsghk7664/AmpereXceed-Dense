#pragma once
// Host CPU AVX2/FMA/F16C + scalar fallback FITQ 2.0 execution engine and async FFN offload worker pool:
//   - All 15 FITQ 2.0 codes (`fq0p5..fq6`) on `input_major` `[K/16, N/16, W]` tiles
//   - Unconditional FP32 `s_row`, Block-128 dynamic INT8 activations (`A8`), factored-`centre` epilogue
//   - Signed `s8 x s8` overflow-free AVX2 (`_mm256_cvtepi8_epi16` + `_mm256_madd_epi16`) across all 15 codes + `plain8`
//   - `packedrow` & `int8row` lookup row decoding (with short tail rings)
//   - Non-blocking multi-threaded `Fitq2DenseFfnCpuPool` for 3-tier `VRAM <-> PCIe DMA <-> CPU RAM` FFN overlap
#include <cstdint>
#include <memory>
#include <vector>

namespace vx::dense_fitq2_cpu {

enum class CpuIsa : uint8_t {
  Scalar = 0,
  Avx2 = 1,
};

CpuIsa select_cpu_isa();
const char* cpu_isa_name(CpuIsa isa);
int default_cpu_threads();

// Input rotation `R_in(x)` + Block-`b_a8` dynamic INT8 quantization (`1e-8f` floor, ties-to-even).
// `x_scale` and `x_sum` have layout `[M, n_blocks]`; `x_wsum` (optional) has layout `[M]`.
void rot_a8_cpu(const float* x, const uint32_t* sign_in,
                int M, int K, int rot_in, int a8_block_size,
                int8_t* x_i8, float* x_scale, int32_t* x_sum, float* x_wsum,
                CpuIsa isa = CpuIsa::Avx2);

// Output inverse rotation `R_out^{-1}(y_tilde)` = FWHT(rot_out) then out_signs flip.
// Safe when `y_tilde == y_out` and `!add_to_y`.
void inv_rot_out_cpu(const float* y_tilde, const uint32_t* out_signs,
                     int M, int N, int rot_out, bool add_to_y, float* y_out);

// Packed FITQ 2.0 linear (`input_major` `[K/16, N/16, W]`, FP32 `s_row`, ALL 15 `fq0p5..fq6` codes).
// Supports both single-token Decode (`M = 1`) and batched Prefill (`M > 1`) with optional multithreading.
void packed_linear_a8_cpu(uint8_t code_v2, const uint32_t* streams, const float* s_row,
                          const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                          const float* x_wsum,
                          int M, int N, int K, bool add_to_y, float* y_out,
                          CpuIsa isa = CpuIsa::Avx2, int n_threads = 1);

// Plain8 FITQ 2.0 linear (`u8[N, K]`, FP32 `s_row[N]`, signed `u8 ^ 0x80` with `eff_centre = 0`).
void plain8_linear_a8_cpu(const uint8_t* u8_w, const float* s_row,
                          const uint32_t* out_signs, int rot_out, int a8_block_size,
                          const int8_t* x_i8, const float* x_scale,
                          int M, int N, int K, bool add_to_y, float* y_out,
                          CpuIsa isa = CpuIsa::Avx2, int n_threads = 1);

// Lookup-table row decoders (`packedrow` with full 256-pieces + tail ring, and `int8row`).
void decode_packedrow_row_cpu(uint8_t code_v2, const uint32_t* streams, const uint16_t* scales_f16,
                              float unit, int64_t row_idx, int d,
                              float* out_f32, float embd_scale = 1.0f);

void decode_int8row_row_cpu(const uint8_t* u8, const uint16_t* scales_f16,
                            int64_t row_idx, int d,
                            float* out_f32, float embd_scale = 1.0f);

// One NUMA-local packed FITQ 2.0 stripe (0% cross-NUMA / cross-socket DRAM traffic on multi-NUMA servers).
struct Fitq2NumaPackedStripe {
  int numa_node = -1;
  int p1_nt0 = 0;  // Phase 1 (gate/up) N-tile begin (global row0 = p1_nt0 * 16)
  int p1_nt1 = 0;  // Phase 1 N-tile end
  int p2_nt0 = 0;  // Phase 2 (down) N-tile begin (global row0 = p2_nt0 * 16)
  int p2_nt1 = 0;  // Phase 2 N-tile end
  const uint32_t* gate_streams = nullptr;  // [K/16, p1_nt1 - p1_nt0, W_gate] in node-local DRAM
  const uint32_t* up_streams = nullptr;    // [K/16, p1_nt1 - p1_nt0, W_up]   in node-local DRAM
  const uint32_t* dn_streams = nullptr;    // [n_cpu/16, p2_nt1 - p2_nt0, W_dn] in node-local DRAM
};

// Horizontal FFN CPU slice descriptor for FITQ 2.0 3-tier offload (`input_major` tiles, FP32 `s_row`, Block-128 `A8`).
struct DenseFfnJob2 {
  // Gate projection [n_cpu, n_embd] (input_major [n_embd/16, n_cpu/16, W_g])
  const uint32_t* gate_streams = nullptr;
  const float* gate_s_row = nullptr;
  const uint32_t* gate_out_signs = nullptr;
  float gate_unit = 0.0f;
  uint8_t gate_code = 0;
  uint16_t gate_rot_out = 1;

  // Up projection [n_cpu, n_embd] (input_major [n_embd/16, n_cpu/16, W_u])
  const uint32_t* up_streams = nullptr;
  const float* up_s_row = nullptr;
  const uint32_t* up_out_signs = nullptr;
  float up_unit = 0.0f;
  uint8_t up_code = 0;
  uint16_t up_rot_out = 1;

  // Down projection [n_embd, n_cpu] (input_major [n_cpu/16, n_embd/16, W_d])
  const uint32_t* dn_streams = nullptr;
  const float* dn_s_row = nullptr;
  const uint32_t* dn_out_signs = nullptr;
  const uint32_t* dn_sign_in = nullptr;
  float dn_unit = 0.0f;
  uint8_t dn_code = 0;
  uint16_t dn_rot_in = 1;
  uint16_t dn_rot_out = 1;

  // Pre-rotated Block-`b_a8` A8 input activations [R, n_embd]
  const int8_t* x_i8 = nullptr;
  const float* x_scale = nullptr;   // [R, n_blocks_in]
  const int32_t* x_sum = nullptr;   // [R, n_blocks_in]
  const float* x_wsum = nullptr;    // [R] (optional)

  // Optional biases
  const float* b_gate = nullptr;  // [n_cpu]
  const float* b_up = nullptr;    // [n_cpu]

  int R = 0;
  int n_embd = 0;
  int n_cpu = 0;
  int a8_block_size = 128;
  bool is_geglu = false;
  bool has_gate = true;
  bool apply_dn_rot_out = true;

  // Optional NUMA-local packed stripes (1 per active NUMA node; bypasses cross-socket memory traffic!)
  const Fitq2NumaPackedStripe* numa_stripes = nullptr;
  int num_numa_stripes = 0;

  // Destination [R, n_embd] FP32 output (overwritten with CPU FFN partial)
  float* y_out = nullptr;
};

// Persistent spin-then-sleep multi-threaded worker pool for FITQ 2.0 CPU-offloaded FFN layers.
class Fitq2DenseFfnCpuPool {
 public:
  Fitq2DenseFfnCpuPool(int n_threads, CpuIsa isa, const std::vector<int>& active_numa_nodes = {});
  ~Fitq2DenseFfnCpuPool();
  Fitq2DenseFfnCpuPool(const Fitq2DenseFfnCpuPool&) = delete;
  Fitq2DenseFfnCpuPool& operator=(const Fitq2DenseFfnCpuPool&) = delete;

  int num_threads() const;
  CpuIsa isa() const;

  void submit(const DenseFfnJob2& job);
  double wait();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::dense_fitq2_cpu
