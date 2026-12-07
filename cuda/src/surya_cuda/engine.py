"""Surya 2.5's language model on surya_cuda's kernels.

`Decoder` loads the language model's weights from the checkpoint into merged, packed layouts
(DeltaNet qkv | z | b | a, attention q | k | v, MLP gate | up), owns a paged KV cache for the 6
full-attention layers and a state slot plus conv ring per sequence for the 18 Gated DeltaNet layers,
runs a page's prefill into a slot, and builds CUDA-graph decode steps.

Sequence s owns KV pages [s * pps, (s + 1) * pps) and state / ring slot s + 1 (slot 0 is scratch:
graphs are warmed up and captured on it).

A decode step (`GraphStep`) feeds its own outputs back on the device: the greedy token becomes the
next step's input and every length advances by one, so steps can be replayed back to back while the
host reads the previous step's tokens. Rows that need the host to pick the token (sampling,
constrained decoding) overwrite the input before the next replay.
"""

from __future__ import annotations

import json
import math
import os

import torch

from . import (DecodeLinear, DecodeLinearFP8, DecodeLinearINT4, DecodeLinearINT8, LMHead, argmax_logprob,
               attn_decode, gdn_decode, qk_norm_rope_kv, rmsnorm_add, silu_mul)

WEIGHT_FORMATS = {"bf16": DecodeLinear, "fp8": DecodeLinearFP8, "int8": DecodeLinearINT8, "int4": DecodeLinearINT4}

PAGE = 64
ROWS = 64  # the decode GEMMs take up to 64 rows per call

# Surya 2.5 (Qwen3.5 text model, 1024 hidden): the kernels are compiled for these.
HIDDEN = 1024
ATT_HEADS, KV_HEADS, HEAD_DIM = 8, 2, 256
GDN_HEADS, GDN_DIM = 16, 128
GDN_QKV = 3 * GDN_HEADS * GDN_DIM  # q 2048 | k 2048 | v 2048
GDN_Z = GDN_HEADS * GDN_DIM
QKVZBA_ROWS = 8320  # 6144 + 2048 + 16 + 16 = 8224, padded to 65 tiles of 128


class Linear:
    """A decoder linear layer for both phases. Decode batches of up to 64 rows use surya_cuda's GEMM
    when `ours` is set: the weight streams once from its packed layout, in the chosen format, and a
    row's result does not depend on the other rows. Everything else (prefill, batches over 64 rows,
    `ours` unset) multiplies by the BF16 weight in cuBLAS (for a quantized format, by its codes and
    row scales, the same weights). epilogue "silu_mul": the weight is [gate; up] and the output
    silu(gate) * up."""

    def __init__(self, lin: DecodeLinear, ours: bool, prefill_w8a8: bool = False):
        from . import deinterleave_gate_up

        self.lin = lin
        self.ours = ours
        self.epilogue = lin.epilogue
        self.sc = None
        if type(lin) is DecodeLinear:
            self.w = lin.unpacked()  # BF16, original row order
        else:
            # The layer's codes (exact in BF16 for INT8 and FP8) and row scales, so the cuBLAS path
            # computes (x @ q.T) * scale as the layer's own prefill does.
            deq = lin.dequantized()
            sc = getattr(lin, "scale", None)
            if sc is not None and sc.dim() == 1:
                q, sc = deq / sc[:, None], sc.float()
            else:  # group scales (INT4): the dequantized weight
                q, sc = deq, None
            if self.epilogue:
                q = deinterleave_gate_up(q)
                sc = None if sc is None else deinterleave_gate_up(sc[:, None])[:, 0]
            self.w, self.sc = q.to(torch.bfloat16).contiguous(), sc
        self.prefill_w8a8 = prefill_w8a8 and hasattr(lin, "prefill_w8a8")

    def _cublas(self, x):
        y = x @ self.w.T
        if self.sc is not None:
            y = (y.float() * self.sc[None, :]).to(torch.bfloat16)
        return silu_mul(y.contiguous()) if self.epilogue else y

    def __call__(self, x):
        if self.ours and x.shape[0] <= ROWS:
            return self.lin(x)
        return self._cublas(x)

    def prefill(self, x):
        if self.prefill_w8a8:
            y = self.lin.prefill_w8a8(x)
            return silu_mul(y.contiguous()) if self.epilogue else y
        return self._cublas(x)


def snapshot_dir(name: str) -> str:
    """A local checkpoint directory for a hub name (downloaded if needed) or a path."""
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download

    return snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"])


class Decoder:
    def __init__(self, ckpt_dir: str, device: str = "cuda", max_seqs: int = 64, max_ctx: int = 18944,
                 state_dtype: torch.dtype = torch.float32, weights: str = "bf16", kv: str = "bf16",
                 attn_split_keys: int | None = 1024, autotune: bool = True, prefill_w8a8: bool | None = None,
                 batch_invariant: bool = True):
        """weights: the format of the decoder layers' linear weights. kv: "bf16", or "int8" (symmetric
        per token and head). state_dtype: the DeltaNet state (FP32 as the checkpoint, or FP16).
        batch_invariant: every decode GEMM in surya_cuda's kernels, so a sequence's tokens do not depend
        on the other sequences in the step (False: the narrow BF16 layers in cuBLAS)."""
        if kv not in ("bf16", "int8"):
            raise ValueError(kv)
        if weights not in WEIGHT_FORMATS:
            raise ValueError(weights)
        self.prefill_w8a8 = (weights == "int8") if prefill_w8a8 is None else prefill_w8a8
        self.kv = kv
        self.attn_split_keys = attn_split_keys
        from safetensors import safe_open

        cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))["text_config"]
        if (cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"],
                cfg["linear_num_value_heads"], cfg["linear_num_key_heads"]) != (
                HIDDEN, ATT_HEADS, KV_HEADS, HEAD_DIM, GDN_HEADS, GDN_HEADS):
            raise ValueError("surya_cuda's kernels are built for Surya 2.5's language model shapes")
        self.layer_types = cfg["layer_types"]
        self.rope_theta = float(cfg["rope_parameters"]["rope_theta"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.vocab = int(cfg["vocab_size"])
        self.device = torch.device(device)
        self.ckpt_dir = ckpt_dir
        self.max_seqs, self.max_ctx = max_seqs, max_ctx
        f = safe_open(os.path.join(ckpt_dir, "model.safetensors"), "pt", device=str(self.device))
        g = f.get_tensor
        P = "model.language_model."
        self.embed = g(P + "embed_tokens.weight")  # tied: also the LM head
        self.final_w = g(P + "norm.weight")
        self.lm_head = LMHead(self.embed)
        Fmt = WEIGHT_FORMATS[weights]
        # The narrow layers (1,024 output rows) run a little faster in cuBLAS in BF16, but cuBLAS picks
        # its algorithm by batch size, so a row's result would depend on the batch: only on request.
        narrow_ours = batch_invariant or weights != "bf16"
        w8a8 = self.prefill_w8a8

        def Lin(w, epilogue=None, narrow=False):
            lin = Fmt(w, epilogue=epilogue) if epilogue else Fmt(w)
            return Linear(lin, ours=narrow_ours or not narrow, prefill_w8a8=w8a8)

        def mlp(p):
            return dict(
                w_in=g(p + "input_layernorm.weight"),
                w_post=g(p + "post_attention_layernorm.weight"),
                gate_up=Lin(torch.cat([g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")]),
                            epilogue="silu_mul"),
                down=Lin(g(p + "mlp.down_proj.weight"), narrow=True),
            )

        self.layers = []
        for i, t in enumerate(self.layer_types):
            p = f"{P}layers.{i}."
            L = mlp(p)
            L["type"] = t
            if t == "linear_attention":
                a = p + "linear_attn."
                pad = QKVZBA_ROWS - (GDN_QKV + GDN_Z + 2 * GDN_HEADS)
                L.update(
                    qkvzba=Lin(torch.cat([g(a + "in_proj_qkv.weight"), g(a + "in_proj_z.weight"),
                                          g(a + "in_proj_b.weight"), g(a + "in_proj_a.weight"),
                                          torch.zeros(pad, HIDDEN, dtype=torch.bfloat16, device=self.device)])),
                    out=Lin(g(a + "out_proj.weight"), narrow=True),
                    conv_w=g(a + "conv1d.weight").reshape(GDN_QKV, 4).contiguous(),
                    A_log=g(a + "A_log").float(),
                    dt_bias=g(a + "dt_bias"),
                    norm_w=g(a + "norm.weight"),
                )
            else:
                a = p + "self_attn."
                L.update(
                    qkv=Lin(torch.cat([g(a + "q_proj.weight"), g(a + "k_proj.weight"), g(a + "v_proj.weight")])),
                    o=Lin(g(a + "o_proj.weight"), narrow=True),
                    q_norm=g(a + "q_norm.weight"),
                    k_norm=g(a + "k_norm.weight"),
                )
            self.layers.append(L)
        torch.cuda.empty_cache()
        if autotune:  # each decode GEMM's plan, once per GPU and shape (cached on disk)
            from . import autotune_plans

            lins = [v.lin for L in self.layers for v in L.values() if isinstance(v, Linear) and v.ours]
            self.plans = autotune_plans(lins)

        dev = self.device
        # +2 positions: a pipelined step may run once more for a sequence that already finished.
        self.pps = math.ceil((max_ctx + 2) / PAGE)
        pages = max_seqs * self.pps
        self.ring = 4
        self.block_table = torch.arange(pages, dtype=torch.int32, device=dev).reshape(max_seqs, self.pps)
        for L in self.layers:
            if L["type"] == "linear_attention":
                L["state"] = torch.zeros(max_seqs + 1, GDN_HEADS, GDN_DIM, GDN_DIM, dtype=state_dtype, device=dev)
                L["ring"] = torch.zeros(max_seqs + 1, self.ring, GDN_QKV, dtype=torch.bfloat16, device=dev)
            else:
                dt = torch.int8 if kv == "int8" else torch.bfloat16
                L["k_cache"] = torch.zeros(pages, KV_HEADS, PAGE, HEAD_DIM, dtype=dt, device=dev)
                L["v_cache"] = torch.zeros_like(L["k_cache"])
                if kv == "int8":
                    L["k_scale"] = torch.ones(pages, KV_HEADS, PAGE, dtype=torch.float32, device=dev)
                    L["v_scale"] = torch.ones_like(L["k_scale"])
        self.length = [0] * max_seqs  # tokens in the cache per sequence
        self.rope_delta = [0] * max_seqs

    # ---- the LM head ------------------------------------------------------------------------

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """BF16 logits [m, vocab] of final-norm hidden states (the tied head), in cuBLAS: safe beside
        running decode graphs (no shared scratch buffers)."""
        return hidden @ self.embed.T

    def head(self, hidden: torch.Tensor, graph: bool = False):
        """Greedy next tokens [m] int64 (lowest index on ties) and their log-probabilities [m] FP32
        (logit - logsumexp over the vocabulary, as vLLM reports raw logprobs). graph=True: the decode
        steps' head (surya_cuda's streamed LM head GEMM, up to 64 rows; it owns scratch buffers, so only
        the decode graphs use it); otherwise cuBLAS."""
        if graph and hidden.shape[0] <= ROWS:
            return self.lm_head.pick_logprob(hidden.contiguous())
        return argmax_logprob(self.logits(hidden), self.vocab)

    # ---- prefill ----------------------------------------------------------------------------

    @torch.no_grad()
    def prefill(self, seq: int, embeds: torch.Tensor, pos3: torch.Tensor, rope_delta: int):
        """A prompt through the language model into sequence seq's caches (its KV pages, DeltaNet state
        and conv ring): embeds [n, 1024] BF16 (text embeddings with the image features in place), pos3
        [n, 3] int32 (t, h, w) positions, rope_delta for the positions after the prompt. GEMMs in cuBLAS
        (or CUTLASS W8A8 for INT8 weights); the DeltaNet layers use vLLM's chunked FLA kernel, attention
        FlashAttention-2. Returns (final-norm hidden state at the last position [1, 1024], the greedy
        next token [1], its log-probability [1])."""
        import torch.nn.functional as F

        from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        from . import conv_silu_prefill, gated_rmsnorm

        dev = self.device
        n = embeds.shape[0]
        if n + 2 > self.pps * PAGE:
            raise ValueError(f"prompt of {n} tokens > the {self.max_ctx}-token context")
        pos = torch.arange(n, dtype=torch.int64, device=dev)
        page = self.block_table[seq, pos // PAGE].contiguous()
        in_page = (pos % PAGE).to(torch.int32)
        pos3 = pos3.to(dev, torch.int32).contiguous()
        cu = torch.tensor([0, n], dtype=torch.int32, device=dev)
        npg = math.ceil(n / PAGE)
        pages = self.block_table[seq, :npg].long()

        def lin(L, key, x):
            return L[key].prefill(x)

        res = embeds.to(dev, torch.bfloat16).contiguous()
        prev = None
        for L in self.layers:
            xn, res = rmsnorm_add(res, L["w_in"], x=prev)
            if L["type"] == "linear_attention":
                y = lin(L, "qkvzba", xn)
                raw = y[:, :GDN_QKV]
                z = y[:, GDN_QKV : GDN_QKV + GDN_Z]
                b = y[:, GDN_QKV + GDN_Z : GDN_QKV + GDN_Z + GDN_HEADS]
                a = y[:, GDN_QKV + GDN_Z + GDN_HEADS : GDN_QKV + GDN_Z + 2 * GDN_HEADS]
                mixed = conv_silu_prefill(raw, L["conv_w"])  # [n, 6144], BF16 as vLLM's conv output
                w = GDN_HEADS * GDN_DIM
                q = mixed[:, :w].reshape(1, n, GDN_HEADS, GDN_DIM)
                k = mixed[:, w : 2 * w].reshape(1, n, GDN_HEADS, GDN_DIM)
                v = mixed[:, 2 * w :].reshape(1, n, GDN_HEADS, GDN_DIM)
                gl = -torch.exp(L["A_log"]) * F.softplus(a.float() + L["dt_bias"].float())
                beta = torch.sigmoid(b.float()).to(torch.bfloat16)
                o, st = chunk_gated_delta_rule(q.contiguous(), k.contiguous(), v.contiguous(), g=gl[None],
                                               beta=beta[None], initial_state=None, output_final_state=True,
                                               use_qk_l2norm_in_kernel=True)
                L["state"][seq + 1] = st[0].to(L["state"].dtype)  # vLLM's FLA keeps [H, V, K]: ours [v][k]
                for j in range(1, 4):
                    if n - j >= 0:
                        L["ring"][seq + 1, (n - j) % self.ring] = raw[n - j]
                gated = gated_rmsnorm(o[0].to(torch.bfloat16), z, L["norm_w"])  # o rounded to BF16, as vLLM
                y = lin(L, "out", gated)
            else:
                qkv = lin(L, "qkv", xn).contiguous()
                q = qk_norm_rope_kv(qkv, L["q_norm"], L["k_norm"], pos3, L["k_cache"], L["v_cache"], page,
                                    in_page, rope_theta=self.rope_theta, k_scale=L.get("k_scale"),
                                    v_scale=L.get("v_scale"))

                def gather(c, sc):
                    x = c[pages]  # [npg, 2, 64, 256]
                    if sc is not None:
                        x = (x.float() * sc[pages][..., None]).to(torch.bfloat16)
                    return x.permute(0, 2, 1, 3).reshape(npg * PAGE, KV_HEADS, HEAD_DIM)[:n].contiguous()

                kk, vv = gather(L["k_cache"], L.get("k_scale")), gather(L["v_cache"], L.get("v_scale"))
                att = flash_attn_varlen_func(q=q, k=kk, v=vv, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=n,
                                             max_seqlen_k=n, softmax_scale=HEAD_DIM ** -0.5, causal=True,
                                             fa_version=2)
                gate = qkv[:, : ATT_HEADS * 2 * HEAD_DIM].view(n, ATT_HEADS, 2 * HEAD_DIM)[..., HEAD_DIM:]
                out = (att.to(torch.bfloat16).float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
                y = lin(L, "o", out.reshape(n, ATT_HEADS * HEAD_DIM))
            xn, res = rmsnorm_add(res, L["w_post"], x=y)
            prev = lin(L, "down", lin(L, "gate_up", xn))
        last = res[-1:]
        hidden, _ = rmsnorm_add(last.contiguous(), self.final_w, x=prev[-1:].contiguous())
        self.length[seq] = n
        self.rope_delta[seq] = int(rope_delta)
        tok, lp = self.head(hidden)
        return hidden, tok, lp

    # ---- decode -----------------------------------------------------------------------------

    def positions_dev(self, lens, delta, bt):
        """Per-row positions of one token per sequence at lens [B] (device), rope deltas, block rows."""
        rope = lens + delta
        pos3 = rope[:, None].expand(-1, 3).contiguous()
        page = bt.gather(1, (lens // PAGE).long()[:, None])[:, 0].contiguous()
        in_page = (lens % PAGE).to(torch.int32)
        return pos3, page, in_page

    def _attention(self, L, xn, pos3, page, in_page, bt, ctx, max_ctx):
        m = xn.shape[0]
        qkv = L["qkv"](xn)
        q = qk_norm_rope_kv(qkv, L["q_norm"], L["k_norm"], pos3, L["k_cache"], L["v_cache"], page, in_page,
                            rope_theta=self.rope_theta, k_scale=L.get("k_scale"), v_scale=L.get("v_scale"))
        gate = qkv[:, : ATT_HEADS * 2 * HEAD_DIM].view(m, ATT_HEADS, 2 * HEAD_DIM)[..., HEAD_DIM:]
        att = attn_decode(q, gate, L["k_cache"], L["v_cache"], bt, ctx, n_q=1, max_ctx=max_ctx,
                          k_scale=L.get("k_scale"), v_scale=L.get("v_scale"), split_keys=self.attn_split_keys)
        return L["o"](att.reshape(m, ATT_HEADS * HEAD_DIM))

    def forward_dev(self, tokens, slot, lens, delta, bt):
        """One token per sequence at positions lens (device tensors only: what a graph captures).
        Returns the final-norm hidden states [B, 1024]."""
        pos3, page, in_page = self.positions_dev(lens, delta, bt)
        ctx = lens + 1
        res = self.embed[tokens]
        prev = None
        q0, q1 = GDN_QKV, GDN_QKV + GDN_Z
        for L in self.layers:
            xn, res = rmsnorm_add(res, L["w_in"], x=prev)
            if L["type"] == "linear_attention":
                y4 = L["qkvzba"](xn)
                o = gdn_decode(y4[:, :q0], y4[:, q0:q1], y4[:, q1 : q1 + GDN_HEADS],
                               y4[:, q1 + GDN_HEADS : q1 + 2 * GDN_HEADS], L["A_log"], L["dt_bias"], L["conv_w"],
                               L["norm_w"], L["state"], slot, slot, L["ring"], slot, lens, T=1)
                y = L["out"](o)
            else:
                y = self._attention(L, xn, pos3, page, in_page, bt, ctx, self.max_ctx)
            xn, res = rmsnorm_add(res, L["w_post"], x=y)
            prev = L["down"](L["gate_up"](xn))
        hidden, _ = rmsnorm_add(res, self.final_w, x=prev)
        return hidden

    def graph_step(self, seqs: list[int], pool=None) -> "GraphStep":
        """A CUDA graph of one decode step for len(seqs) sequences; call rebind before replaying."""
        return GraphStep(self, seqs, pool)


class GraphStep:
    """One decode step for a fixed number of sequences as a CUDA graph. Inputs live in static device
    buffers (token, length, rope delta, state slot, block-table rows); `rebind` points it at another
    set of as many sequences. Each replay writes the greedy tokens into the token buffer and advances
    the lengths, so the next replay continues every sequence without the host. Warm-up and capture run
    on state slot 0 and KV positions at or after each sequence's length (not yet valid)."""

    def __init__(self, dec: Decoder, seqs: list[int], pool=None):
        """pool: a graph memory pool shared by steps that never run at the same time. Their outputs
        (hidden, next, logprob) are valid until another step sharing the pool replays."""
        dev = dec.device
        b = len(seqs)
        self.dec, self.seqs = dec, list(seqs)
        lens = torch.tensor([dec.length[s] for s in seqs], dtype=torch.int32, device=dev)
        self.tok = torch.zeros(b, dtype=torch.int64, device=dev)
        self.lens = lens.clone()
        self.delta = torch.tensor([dec.rope_delta[s] for s in seqs], dtype=torch.int32, device=dev)
        self.slot = torch.zeros(b, dtype=torch.int32, device=dev)  # scratch state slot 0 while capturing
        self.bt = dec.block_table[torch.tensor(seqs, device=dev)].contiguous()

        def run():
            h = dec.forward_dev(self.tok, self.slot, self.lens, self.delta, self.bt)
            t, lp = dec.head(h, graph=True)
            self.tok.copy_(t)
            self.lens.add_(1)
            return h, t, lp

        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(2):  # KV writes at positions >= each length: not yet valid, overwritten later
                self.lens.copy_(lens)
                run()
        torch.cuda.current_stream(dev).wait_stream(side)
        self.lens.copy_(lens)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool, capture_error_mode="thread_local"), torch.no_grad():
            self.hidden, self.next, self.logprob = run()

    def rebind(self, seqs: list[int], tokens: list[int]):
        """Point the step at len(seqs) sequences (in this order) whose next inputs are `tokens`, at the
        decoder's host lengths."""
        if len(seqs) != len(self.seqs):
            raise ValueError("rebind needs the same number of sequences")
        d, dev = self.dec, self.dec.device
        self.seqs = list(seqs)
        self.bt.copy_(d.block_table[torch.tensor(seqs, device=dev)])
        self.delta.copy_(torch.tensor([d.rope_delta[s] for s in seqs], dtype=torch.int32), non_blocking=True)
        self.lens.copy_(torch.tensor([d.length[s] for s in seqs], dtype=torch.int32), non_blocking=True)
        self.slot.copy_(torch.tensor([s + 1 for s in seqs], dtype=torch.int32), non_blocking=True)
        self.tok.copy_(torch.tensor(tokens, dtype=torch.int64), non_blocking=True)

    def replay(self):
        """One step: every sequence's length grows by one on the device (the host mirrors it)."""
        self.graph.replay()
        for s in self.seqs:
            self.dec.length[s] += 1
