"""The decoder and the scheduler on a small random checkpoint (Surya 2.5's layer shapes, 4 layers, a
4,000-token vocabulary, not a multiple of the LM head's 128-row tiles)."""

import json

import pytest
import torch

surya_cuda = pytest.importorskip("surya_cuda")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
pytest.importorskip("vllm")  # prefill uses vLLM's chunked DeltaNet and FlashAttention-2 kernels
from surya_cuda.engine import Decoder  # noqa: E402

VOCAB, H, MLP = 4000, 1024, 3584
LAYERS = ["linear_attention", "full_attention", "linear_attention", "full_attention"]


def _lin(g, n, k):
    return (torch.randn(n, k, device="cuda", generator=g) * k**-0.5).to(torch.bfloat16)


def _norm(g, n, base=0.0):
    return (base + 0.1 * torch.randn(n, device="cuda", generator=g)).to(torch.bfloat16)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from safetensors.torch import save_file

    g = torch.Generator(device="cuda").manual_seed(0)
    w = {}
    P = "model.language_model."
    w[P + "embed_tokens.weight"] = torch.randn(VOCAB, H, device="cuda", generator=g).to(torch.bfloat16)
    w[P + "norm.weight"] = _norm(g, H)
    for i, t in enumerate(LAYERS):
        p = f"{P}layers.{i}."
        w[p + "input_layernorm.weight"] = _norm(g, H)
        w[p + "post_attention_layernorm.weight"] = _norm(g, H)
        w[p + "mlp.gate_proj.weight"] = _lin(g, MLP, H)
        w[p + "mlp.up_proj.weight"] = _lin(g, MLP, H)
        w[p + "mlp.down_proj.weight"] = _lin(g, H, MLP)
        if t == "full_attention":
            a = p + "self_attn."
            w[a + "q_proj.weight"] = _lin(g, 4096, H)
            w[a + "k_proj.weight"] = _lin(g, 512, H)
            w[a + "v_proj.weight"] = _lin(g, 512, H)
            w[a + "o_proj.weight"] = _lin(g, H, 2048)
            w[a + "q_norm.weight"] = _norm(g, 256)
            w[a + "k_norm.weight"] = _norm(g, 256)
        else:
            a = p + "linear_attn."
            w[a + "in_proj_qkv.weight"] = _lin(g, 6144, H)
            w[a + "in_proj_z.weight"] = _lin(g, 2048, H)
            w[a + "in_proj_b.weight"] = _lin(g, 16, H)
            w[a + "in_proj_a.weight"] = _lin(g, 16, H)
            w[a + "out_proj.weight"] = _lin(g, H, 2048)
            w[a + "conv1d.weight"] = (0.4 * torch.randn(6144, 1, 4, device="cuda", generator=g)).to(torch.bfloat16)
            w[a + "A_log"] = (0.5 * torch.randn(16, device="cuda", generator=g)).to(torch.bfloat16)
            w[a + "dt_bias"] = (0.5 * torch.randn(16, device="cuda", generator=g)).to(torch.bfloat16)
            w[a + "norm.weight"] = _norm(g, 128, base=1.0)
    d = tmp_path_factory.mktemp("ckpt")
    save_file({k: v.cpu().contiguous() for k, v in w.items()}, str(d / "model.safetensors"))
    cfg = {"hidden_size": H, "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 256,
           "linear_num_value_heads": 16, "linear_num_key_heads": 16, "vocab_size": VOCAB, "layer_types": LAYERS,
           "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 1e7}}
    json.dump({"text_config": cfg}, open(d / "config.json", "w"))
    return str(d)


def _pos3(n):
    return torch.arange(n, dtype=torch.int32, device="cuda")[:, None].expand(n, 3).contiguous()


def eager_step(dec, seqs, toks):
    """One decode step without a graph: tokens [B] at the sequences' lengths -> (next tokens, logprobs)."""
    dev = dec.device
    lens = torch.tensor([dec.length[s] for s in seqs], dtype=torch.int32, device=dev)
    delta = torch.tensor([dec.rope_delta[s] for s in seqs], dtype=torch.int32, device=dev)
    slot = torch.tensor([s + 1 for s in seqs], dtype=torch.int32, device=dev)
    bt = dec.block_table[torch.tensor(seqs, device=dev)].contiguous()
    h = dec.forward_dev(toks, slot, lens, delta, bt)
    for s in seqs:
        dec.length[s] += 1
    return dec.head(h, graph=True)


def _prompts(seed, sizes):
    torch.manual_seed(seed)
    return [torch.randint(0, VOCAB, (n,), device="cuda") for n in sizes]


def alone(ckpt, prompt, steps):
    """Tokens and log-probs of decoding one prompt by itself (prefill, then eager steps)."""
    dec = Decoder(ckpt, max_seqs=1, max_ctx=512, autotune=False)
    _, t, lp = dec.prefill(0, dec.embed[prompt], _pos3(prompt.shape[0]), 0)
    toks, lps = [int(t)], [float(lp)]
    while len(toks) < steps:
        t, lp = eager_step(dec, [0], t)
        toks.append(int(t))
        lps.append(float(lp))
    return toks, lps


def test_graph_steps_match_eager_steps(ckpt):
    """Graph replays (tokens fed back on the device, lengths advanced on the device) give the eager
    steps' tokens bit for bit, also after re-pointing the graph at a different set of sequences."""
    prompts = _prompts(11, (40, 70, 55))
    a = Decoder(ckpt, max_seqs=3, max_ctx=512, autotune=False)
    b = Decoder(ckpt, max_seqs=3, max_ctx=512, autotune=False)
    first = []
    for s, p in enumerate(prompts):
        _, ta, _ = a.prefill(s, a.embed[p], _pos3(p.shape[0]), 0)
        _, tb, _ = b.prefill(s, b.embed[p], _pos3(p.shape[0]), 0)
        assert int(ta) == int(tb)
        first.append(int(ta))
    seqs = [0, 1, 2]
    ta = torch.tensor(first, device="cuda")
    g = b.graph_step(seqs)
    g.rebind(seqs, first)
    for _ in range(12):
        ta, lpa = eager_step(a, seqs, ta)
        g.replay()
        assert g.next.tolist() == ta.tolist()
        assert torch.equal(g.logprob, lpa)
    assert a.length == b.length
    # the same graph (3 rows) re-pointed at the sequences in another order
    order = [2, 0, 1]
    last = {s: int(t) for s, t in zip(seqs, ta.tolist())}
    g.rebind(order, [last[s] for s in order])
    tb_ = torch.tensor([last[s] for s in order], device="cuda")
    for _ in range(6):
        tb_, _ = eager_step(a, order, tb_)
        g.replay()
        assert g.next.tolist() == tb_.tolist()


def test_decode_rows_do_not_depend_on_the_batch(ckpt):
    """A sequence's token and log-prob in a decode step are the same alone as among 47 other
    sequences: every decode kernel, the GEMMs of the narrow layers included, is batch-invariant."""
    prompts = _prompts(13, [40 + 3 * i for i in range(48)])
    a = Decoder(ckpt, max_seqs=48, max_ctx=512, autotune=False)
    b = Decoder(ckpt, max_seqs=1, max_ctx=512, autotune=False)
    first = []
    for s, p in enumerate(prompts):
        _, t, _ = a.prefill(s, a.embed[p], _pos3(p.shape[0]), 0)
        first.append(int(t))
    _, tb, _ = b.prefill(0, b.embed[prompts[0]], _pos3(prompts[0].shape[0]), 0)
    assert int(tb) == first[0]
    ta = torch.tensor(first, device="cuda")
    for _ in range(8):
        ta, la = eager_step(a, list(range(48)), ta)
        tb, lb = eager_step(b, [0], tb)
        assert int(ta[0]) == int(tb[0]) and torch.equal(la[:1], lb)


def test_prefill_equals_step_by_step_decoding(ckpt):
    """Prefill (chunked FLA DeltaNet, FA2, cuBLAS) leaves the caches that feeding the prompt one token
    at a time through decode steps leaves, to rounding, and picks the same next token."""
    (prompt,) = _prompts(21, (150,))
    n = prompt.shape[0]
    a = Decoder(ckpt, max_seqs=1, max_ctx=512, autotune=False)
    for t in prompt[:-1]:
        eager_step(a, [0], t[None])
    nxt, _ = eager_step(a, [0], prompt[-1:])
    b = Decoder(ckpt, max_seqs=1, max_ctx=512, autotune=False)
    _, first, _ = b.prefill(0, b.embed[prompt], _pos3(n), 0)
    assert int(first) == int(nxt)
    assert b.length[0] == a.length[0] == n
    for La, Lb in zip(a.layers, b.layers):
        if La["type"] == "linear_attention":
            sa, sb = La["state"][1].float(), Lb["state"][1].float()
            assert ((sa - sb).norm() / sa.norm()).item() < 3e-2
        else:
            npg = (n + 63) // 64
            for c in ("k_cache", "v_cache"):
                ca, cb = La[c][:npg].float(), Lb[c][:npg].float()
                assert ((ca - cb).norm() / ca.norm()).item() < 3e-2, c


def _generator(ckpt, slots, parts=None):
    from surya_cuda.generator import Generator

    class Tok:
        def decode(self, ids, **kw):
            return " ".join(map(str, ids))

        def convert_ids_to_tokens(self, ids):
            return [str(i) for i in ids]

    gen = object.__new__(Generator)
    gen.device = torch.device("cuda", torch.cuda.current_device())
    gen.dec = Decoder(ckpt, max_seqs=slots, max_ctx=512, autotune=False)
    gen.tokenizer = Tok()
    gen.eos = set()
    gen._prepare = lambda req: {"ids": req.image}
    gen._vision = lambda batch: [(gen.dec.embed[p["ids"]], _pos3(p["ids"].shape[0]), 0) for p in batch]
    gen._start(slots, cpu_workers=2, vision_batch=2, parts=parts)
    return gen


def _check_against_alone(ckpt, gen, prompts, max_new):
    from surya_cuda.generator import Request

    try:
        outs = gen.generate([Request(image=p, prompt="", max_tokens=max_new) for p in prompts])
    finally:
        gen.close()
    for p, o in zip(prompts, outs):
        toks, lps = alone(ckpt, p, max_new)
        assert o.text == " ".join(map(str, toks)), (o.text[:60], toks[:8])
        assert o.token_count == max_new and o.finish_reason == "length"
        assert abs(o.mean_token_prob - sum(torch.tensor(lps).exp().tolist()) / len(lps)) < 1e-6


def test_scheduler_matches_single_page_decoding(ckpt):
    """Continuous batching (pages join and leave, graphs re-pointed, pipelined steps) gives each page
    the tokens of decoding it alone (FP32 state, batch-invariant kernels: bit-exact)."""
    prompts = _prompts(31, (90, 130, 70, 110, 100))
    gen = _generator(ckpt, slots=2)
    _check_against_alone(ckpt, gen, prompts, max_new=20)


def test_overlap_matches_single_page_decoding(ckpt):
    """With overlap (vision and prefill on one SM partition in a worker thread, decode steps on the
    other), each page still gets the tokens of decoding it alone."""
    from surya_cuda.partition import sm_partitions

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    parts = sm_partitions(torch.device("cuda", torch.cuda.current_device()), max(4, 2 * round(sms / 10)))
    if parts is None:
        pytest.skip("no green contexts on this driver")
    prompts = _prompts(32, (90, 130, 70, 110, 100, 60, 120))
    gen = _generator(ckpt, slots=3, parts=parts)
    _check_against_alone(ckpt, gen, prompts, max_new=20)


def test_end_token_and_sampling(ckpt):
    """A sequence stops at an end token ("stop"); a sampled request at a tiny temperature picks the
    greedy token."""
    from surya_cuda.generator import Request

    (p,) = _prompts(41, (80,))
    toks, _ = alone(ckpt, p, 12)
    gen = _generator(ckpt, slots=2)
    gen.eos = {toks[5]}
    try:
        cut = toks[: toks.index(toks[5]) + 1]
        o = gen.generate([Request(image=p, prompt="", max_tokens=12)])[0]
        assert o.finish_reason == "stop" and o.token_count == len(cut)
        assert o.text == " ".join(map(str, cut[:-1]))
        gen.eos = set()
        o = gen.generate([Request(image=p, prompt="", max_tokens=12, temperature=1e-4, top_p=0.95)])[0]
        assert o.text == " ".join(map(str, toks))
    finally:
        gen.close()
