// Decode / verify attention for Surya 2.5's full-attention layers: 8 query heads,
// 2 KV heads (GQA 4:1), head_dim 256, paged BF16 KV cache, sigmoid output gate.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace surya {

constexpr int kAttnHeads = 8;
constexpr int kAttnKvHeads = 2;
constexpr int kAttnGroup = kAttnHeads / kAttnKvHeads;  // query heads per KV head
// A CTA's rows are (token, query head of its KV head) = t * 4 + h: the kernel is built for GQA 4.
static_assert(kAttnGroup == 4 && kAttnHeads % kAttnKvHeads == 0, "attn_decode is written for GQA 4:1");
constexpr int kAttnHeadDim = 256;
constexpr int kAttnPageTokens = 64;  // KV cache page: [page][kv_head][64][256]

struct AttnDecodeArgs {
  // Queries, gates and outputs: token i = b * n_q + t; head h at column offset h * head_stride.
  const void* q;
  int64_t q_token_stride;  // elements
  int q_head_stride;
  const void* gate;
  int64_t gate_token_stride;
  int gate_head_stride;
  void* out;
  int64_t out_token_stride;
  int out_head_stride;
  const void* k_cache;  // [pages][kAttnKvHeads][64][256] BF16, or INT8 when k_scale is set
  const void* v_cache;
  const float* k_scale;  // [pages][kAttnKvHeads][64]: INT8 KV, x = int8 * scale per (token, head); null for BF16
  const float* v_scale;
  const int* block_table;  // [B][block_table_stride] page ids
  int block_table_stride;
  const int* ctx_lens;  // [B] tokens in the cache, including this step's n_q
  float* partial_o;     // [B][kAttnKvHeads][max_splits][16][256]
  float* partial_ml;    // [B][kAttnKvHeads][max_splits][16][2]
  unsigned* tickets;    // [B][kAttnKvHeads], zero before the first call, left at zero
  int B;
  int n_q;               // 1 (decode) to 4 (verify of 3 draft tokens)
  int stages_per_split;  // 32-key stages per CTA
  int max_splits;
};

// Splits for a batch whose longest context is max_ctx, on `sms` SMs.
void attn_decode_split(int B, int max_ctx, int sms, int* stages_per_split, int* max_splits);

cudaError_t attn_decode(const AttnDecodeArgs& a, cudaStream_t stream);

}  // namespace surya
