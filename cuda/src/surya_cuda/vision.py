"""transformers' Qwen3.5 vision tower, made faster in place.

patch_vision(model) patches the tower's modules (on that model only):
* attention: q and k's rotary in one kernel from the qkv projection's output (vit_rope, bitwise
  transformers' FP32 rotary), then vLLM's FlashAttention-2 over all images of the call at once
  (varlen, non-causal) instead of one scaled_dot_product_attention per image;
* patch embedding: the Conv3d whose stride equals its kernel as the matrix product it is (one GEMM
  instead of a cuDNN implicit-GEMM convolution), as vLLM computes it.
Everything else (position embeddings, rotary tables, MLPs, merger) stays transformers'.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F

from . import vit_rope

VIT_HEADS, VIT_HEAD_DIM = 12, 64  # Surya 2.5's vision tower: the shapes vit_rope is built for


def _attention_forward(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    n = hidden_states.shape[0]
    qkv = self.qkv(hidden_states)
    cos, sin = position_embeddings
    q, k = vit_rope(qkv, cos, sin)  # [n, heads, 64] each
    v = qkv.view(n, 3, self.num_heads, -1)[:, 2].contiguous()
    cu = cu_seqlens.to(torch.int32)
    if max_seqlen is None:
        max_seqlen = int((cu[1:] - cu[:-1]).max())
    out = flash_attn_varlen_func(q=q, k=k, v=v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=int(max_seqlen),
                                 max_seqlen_k=int(max_seqlen), softmax_scale=self.scaling, causal=False,
                                 fa_version=2)
    return self.proj(out.reshape(n, -1))


def _patch_embed_forward(self, hidden_states):
    w = self.proj.weight
    return F.linear(hidden_states.to(w.dtype).reshape(-1, w[0].numel()), w.reshape(w.shape[0], -1), self.proj.bias)


def patch_vision(model) -> int:
    """Patch the Qwen3.5 vision attention and patch-embedding modules under `model`; returns how many
    attention modules were patched."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    count = 0
    for mod in model.modules():
        if isinstance(mod, mq.Qwen3_5VisionAttention) and mod.head_dim == VIT_HEAD_DIM and mod.num_heads == VIT_HEADS:
            mod.forward = types.MethodType(_attention_forward, mod)
            count += 1
        elif isinstance(mod, mq.Qwen3_5VisionPatchEmbed):
            mod.forward = types.MethodType(_patch_embed_forward, mod)
    return count
