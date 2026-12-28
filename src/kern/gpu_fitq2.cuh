#pragma once
// Native FITQ 2.0 Dense Engine CUDA Kernels (`sm_70` Volta .. `sm_121a` Blackwell):
//   - All 15 `fq0p5..fq6` circular/split-trellis codes on `input_major` `[K/16, N/16, W]` tiles
//   - Unconditional FP32 `s_row`, Block-128 dynamic INT8 activations (`A8`), factored-`centre` epilogue
//   - Signed `s8 x s8` fast path (zero XOR for `fq0p5..fq4p5`, `q ^ 0x80` + `centre - 128` for `fq5/fq5p5/fq6/plain8`)
//   - Decode roofline GEMV (`M = 1..B`) + Prefill batched tiled GEMM (`M > 1`, IMMA on `sm_80+` / tiled `dp4a` on `sm_70`)
//   - `plain8` linear + fused LM-head argmax, `packedrow` & `int8row` lookup decode, `rot_in` / `rot_out` FWHT
//   - Strict `0 B` `ptxas` register spill invariant (`<= 128` regs)
#include <cstdint>

#include <cuda_runtime.h>

namespace vx::dense_fitq2 {

struct Fitq2OutSeg4 {
  float* y[4] = {nullptr, nullptr, nullptr, nullptr};
  int end_row[4] = {0, 0, 0, 0};
  int ldy[4] = {0, 0, 0, 0};
  int nseg = 0;
};

// Resolves normative FITQ 2.0 A8 block size: min(manifest_block_size, largest_pow2_divisor(K)) or K if <= 0.
int resolve_fitq2_a8_block_size(int K, int manifest_block_size) noexcept;

// Computes number of A8 blocks per token for `(K, manifest_block_size)`.
int count_fitq2_a8_blocks(int K, int manifest_block_size) noexcept;

// Input rotation `R_in(x)` (FP32) + Block-`b_a8` dynamic INT8 quantization (`1e-8` floor, ties-to-even `rintf`).
// Outputs:
//   - `x_i8_out`:   `[R, K]` signed int8
//   - `x_scale_out`: `[R, n_blocks]` FP32 per-block scales (`amax / 127.0f`)
//   - `x_sum_out`:  `[R, n_blocks]` int32 per-block activation sums (optional if `x_wsum_out` is used)
//   - `x_wsum_out`: `[R]` FP32 precomputed `sum_b (scale[r, b] * sum_a[r, b])` (optional)
//   - `f32_tmp`:    `[R, K]` scratch buffer required only for general `(rot_in, b_a8)` combinations
void launch_fitq2_rot_a8(
    const float* x, const uint32_t* sign_in,
    int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    float* f32_tmp, cudaStream_t s);

// Fused SwiGLU / GeGLU + Input rotation `R_in` + Block-`b_a8` A8 quantization.
void launch_fitq2_glu_rot_a8(
    const float* gate, const float* up, const uint32_t* sign_in,
    int R, int K, int rot_in, int a8_block_size, bool is_geglu,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    float* f32_tmp, cudaStream_t s);

// Pre-allocate / release per-(device, stream) persistent CUDA-Graph-safe Split-K & multi-CTA reduction scratch.
void prealloc_fitq2_scratch(cudaStream_t s);
void release_fitq2_scratch(cudaStream_t s);

// Fused RMSNorm + Input rotation `R_in` (128|256|512) + Block-128 `A8` quantization (K <= 8192).
// Returns false if unsupported shape/config so caller falls back to separate norm + rot_a8.
bool launch_fitq2_rmsnorm_rot_a8(
    const float* x, const float* norm_w, float rms_eps, bool add_unit_offset,
    const uint32_t* sign_in, int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    float* x_norm_out, cudaStream_t s);

// Fused Sigmoid Gate + Input rotation `R_in` (128|256|512) + Block-128 `A8` quantization (K <= 8192).
bool launch_fitq2_sigmoid_gate_rot_a8(
    const float* x, const float* gate, const uint32_t* sign_in,
    int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    cudaStream_t s);

// Fused Post-Sublayer RMSNorm + Residual + Optional layer_scalar + Next Pre-RMSNorm + `R_in` + Block-128 `A8` (K <= 8192).
bool launch_fitq2_postnorm_res_rmsnorm_rot_a8(
    float* x_res, const float* proj_a, const float* proj_b,
    const float* post_norm_w, const float* layer_scalar_ptr, float post_eps,
    const float* next_norm_w, float next_eps, bool add_unit_offset,
    const uint32_t* sign_in, int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    cudaStream_t s);

// Fused Split-KV FlashAttention Combine + Optional Sigmoid Gate + `R_in` (128|256|512) + Block-128 `A8` (K <= 8192).
bool launch_fitq2_flash_combine_rot_a8(
    const float* part_o, const float* part_m, const float* part_l, int n_splits,
    int n_head, int head_dim, const float* gate, const uint32_t* sign_in,
    int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    cudaStream_t s);

// Exact FP32 input rotation `R_in(x)` for `A16` (`rot_in == 1` or `--exact` mode).
void launch_fitq2_rot_f32(
    const float* x, const uint32_t* sign_in,
    int R, int K, int rot_in,
    float* x_rot_out, cudaStream_t s);

// Inverse output rotation `R_out^{-1}(y_tilde)` = FWHT(rot_out) then out_signs flip (safe in-place when `!add_to_y`).
void launch_fitq2_inv_rot_out(
    const float* y_tilde, const uint32_t* out_signs,
    int R, int N, int ld_in, int ld_out, int rot_out,
    bool add_to_y, float* y_out, cudaStream_t s);

// Packed FITQ 2.0 linear (`input_major` `[K/16, N/16, W]`, FP32 `s_row`, ALL 15 `fq0p5..fq6` codes):
// Multi-segment output (`Q/K/V/Gate` or `Gate/Up` fusion).
void launch_fitq2_packed_linear_segs(
    uint8_t code_v2, const uint32_t* streams, const float* s_row,
    const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    const float* x_rot_f32,
    int R, int N, int K, const Fitq2OutSeg4& segs,
    bool add_to_y, bool exact_mode, bool det_mode,
    cudaStream_t s);

// Packed FITQ 2.0 linear (single output tensor).
void launch_fitq2_packed_linear(
    uint8_t code_v2, const uint32_t* streams, const float* s_row,
    const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    const float* x_rot_f32,
    int R, int N, int K, int ld_y, bool add_to_y,
    bool exact_mode, bool det_mode,
    float* y_out, float* y_tmp, cudaStream_t s);

// Plain8 FITQ 2.0 linear (`u8[N, K]`, FP32 `s_row[N]`, signed `u8 ^ 0x80` fast path with `eff_centre = 0`).
void launch_fitq2_plain8_linear(
    const uint8_t* u8_w, const float* s_row,
    const uint32_t* out_signs, int rot_out, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const float* x_rot_f32,
    int R, int N, int K, int ld_y, bool add_to_y,
    bool exact_mode, bool det_mode,
    float* y_out, float* y_tmp, cudaStream_t s);

// Fused Plain8 FITQ 2.0 LM-Head Argmax (zero full-vocab logit writeback for greedy decode).
void launch_fitq2_plain8_lm_head_argmax(
    const uint8_t* u8_w, const float* s_row, int a8_block_size,
    const int8_t* x_i8, const float* x_scale,
    int R, int V, int K,
    float* d_blk_val, int32_t* d_blk_idx,
    int32_t* d_argmax_out, float* d_maxval_out,
    cudaStream_t s);

// Fused Packed FITQ 2.0 LM-Head Argmax (`rot_out == 1`, zero full-vocab logit DRAM writeback for R <= 8).
void launch_fitq2_packed_lm_head_argmax(
    uint8_t code_v2, const uint32_t* streams, const float* s_row, float unit, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    int R, int V, int v0_offset, int K,
    float output_multiplier, float final_logit_softcap,
    float* d_blk_val, int32_t* d_blk_idx,
    int32_t* d_argmax_out, float* d_maxval_out,
    cudaStream_t s);

// Lookup-table GPU decoders for `packedrow` and `int8row` (FP16 row scales).
void launch_fitq2_packedrow_lookup(
    uint8_t code_v2, const uint32_t* streams, const uint16_t* scales_f16, float unit,
    const int32_t* token_ids, int M, int d,
    float* out_f32, float embd_scale, cudaStream_t s);

void launch_fitq2_int8row_lookup(
    const uint8_t* u8, const uint16_t* scales_f16,
    const int32_t* token_ids, int M, int d,
    float* out_f32, float embd_scale, cudaStream_t s);

// Comprehensive synthetic GPU verification suite for `vx dense kcheck`:
// Tests ALL 15 `fq0p5..fq6` codes + `plain8` + `packedrow` + `int8row` + Block-128 `A8` +
// `rot_in=128` / `rot_out=128` + Decode (`M=1`) & Prefill (`M=16`) vs FP64/FP32 reference.
int run_fitq2_synthetic_kcheck(int device);

}  // namespace vx::dense_fitq2
