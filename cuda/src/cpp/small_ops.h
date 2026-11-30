// The small per-step ops of Surya 2.5's language model around the GEMMs.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "attn_decode.h"
#include "gdn_decode.h"
#include "vit_attn.h"

namespace surya {

constexpr int kHidden = 1024;
constexpr int kMlp = 3584;
static_assert(kHidden % 256 == 0, "rmsnorm_add: one warp of 8-wide chunks per row");
static_assert(kMlp % 8 == 0, "silu_mul works on 8-wide chunks");
// Full-attention qkv row: [kAttnHeads x (q 256 | gate 256)] [k kAttnKvHeads x 256] [v kAttnKvHeads x 256].
constexpr int kAttnQGate = kAttnHeads * 2 * kAttnHeadDim;                    // 4,096
constexpr int kAttnQkvWidth = kAttnQGate + 2 * kAttnKvHeads * kAttnHeadDim;  // 5,120

// residual_out = bf16(x + residual); out = bf16(rmsnorm(residual_out) * (1 + w)), eps 1e-6.
// x may be null (then residual_out = residual). Rows of kHidden, contiguous.
cudaError_t rmsnorm_add(const void* x, const void* residual, void* residual_out, void* out, const void* w, int M,
                        cudaStream_t stream);

// DeltaNet prefill of a fresh sequence: out[t][c] = bf16(silu(sum_j w[c][j] x[t - 3 + j][c])) for the
// kGdnChannels (6,144) qkv channels (zero history), the decode kernel's conv arithmetic in the same order.
// x: [n] rows of row stride x_stride; w: [kGdnChannels][4]; out: [n][kGdnChannels].
cudaError_t conv_silu_prefill(const void* x, int64_t x_stride, const void* w, void* out, int n,
                              cudaStream_t stream);

// DeltaNet gated RMSNorm per (row, head) of 128: out = bf16(o * rsqrt(mean(o^2) + 1e-6) * w * silu(z)),
// as the decode kernel's epilogue. o: [n][kGdnValueHeads][128] BF16 (contiguous); z: [n] rows of z_stride;
// out: [n][kGdnValueHeads * 128].
cudaError_t gated_rmsnorm(const void* o, const void* z, int64_t z_stride, const void* w, void* out, int n,
                          cudaStream_t stream);

// Vision tower rotary (rotate-half, head dim 64) of q and k straight from the qkv GEMM's output, with
// transformers' FP32 arithmetic in its order: out = bf16(x * cos + rotate_half(x) * sin), each product and
// the sum rounded to FP32 (no FMA), so the result is bitwise transformers'.
// qkv: [n] rows of qkv_stride ([q kVitHeads x 64 | k kVitHeads x 64 | v ...]); cos, sin: [n][64] FP32;
// q_out, k_out: [n][kVitHeads][64] contiguous.
cudaError_t vit_rope(const void* qkv, int64_t qkv_stride, const float* cos, const float* sin, void* q_out,
                     void* k_out, int n, cudaStream_t stream);

// out[m][j] = bf16(silu(gu[m][j]) * gu[m][F + j]) for gate_up rows [M][2 * F] (F % 8 == 0).
cudaError_t silu_mul(const void* gate_up, void* out, int M, cudaStream_t stream, int F = kMlp);

// Full-attention layer, after the merged qkv GEMM: row m of qkv is
// [8 heads x (q 256 | gate 256)] [k 2 x 256] [v 2 x 256] (kAttnQkvWidth = 5,120 BF16).
// q heads: RMSNorm (1 + q_norm_w) and partial interleaved mRoPE (first 64 dims), into
// q_out [M][kAttnHeads][256]. k heads: RMSNorm (1 + k_norm_w) and the same RoPE; k and v are
// written into the paged cache [pages][kAttnKvHeads][64][256] at (page[m], slot[m]).
// pos: [M][3] int32 (t, h, w) positions; frequency f of the rotary half uses axis f % 3.
struct QkNormRopeArgs {
  const void* qkv;
  int64_t qkv_stride;
  const void* q_norm_w;
  const void* k_norm_w;
  const int* pos;
  float rope_theta;
  void* q_out;
  void* k_cache;
  void* v_cache;
  const int* page;
  const int* slot;
  int M;
  float* k_scale;  // INT8 cache: [pages][kAttnKvHeads][64] per (token, head) scales (absmax / 127); null for BF16
  float* v_scale;
};
cudaError_t qk_norm_rope_kv(const QkNormRopeArgs& a, cudaStream_t stream);

// Greedy pick and its log-probability from written BF16 logits: for each row m of logits [M] (row
// stride ld elements) over columns 0 .. n - 1 (n <= ld; padded vocabulary columns past n are ignored),
// token[m] = the column of the largest value, the lowest on ties (decode_gemm_argmax's pick), and
// logprob[m] = logit[token] - logsumexp(logits[0 .. n)) in FP32 (vLLM's raw logprob of the pick).
cudaError_t argmax_logprob(const void* logits, int64_t ld, int n, int M, int64_t* token, float* logprob,
                           cudaStream_t stream);

}  // namespace surya
