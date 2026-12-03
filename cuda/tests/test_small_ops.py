"""rmsnorm_add, silu_mul and qk_norm_rope_kv against references written as transformers'
Qwen3.5 code computes them (FP32 math, BF16 at the model's rounding points)."""

import pytest
import torch
import torch.nn.functional as F

surya_cuda = pytest.importorskip("surya_cuda")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

# Surya 2.5: hidden 1,024, MLP 3,584; attention 8 q heads / 2 KV heads of 256 (q | gate per head);
# Gated DeltaNet 16 key and 16 value heads of 128 (qkv channels q 2048 | k 2048 | v 2048).
HIDDEN, MLP = 1024, 3584
H, KVH = 8, 2
QG = H * 512  # [H x (q 256 | gate 256)]
GV, GC = 16, 6144
PROJ = GC + 2048 + 2 * 16  # qkv | z | b | a of the merged GDN in_proj (before padding)


def ulp_close(a, b, ulps=2):
    """Elementwise within `ulps` BF16 steps of b (relative), for BF16 outputs."""
    a, b = a.float(), b.float()
    step = b.abs().clamp_min(1e-3) * 2**-7
    return bool(((a - b).abs() <= ulps * step).all())


@pytest.mark.parametrize("m", [1, 7, 64])
def test_rmsnorm_add(m):
    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, HIDDEN, device="cuda", generator=g).to(torch.bfloat16)
    res = torch.randn(m, HIDDEN, device="cuda", generator=g).to(torch.bfloat16)
    w = (0.1 * torch.randn(HIDDEN, device="cuda", generator=g)).to(torch.bfloat16)
    out, r = surya_cuda.rmsnorm_add(res, w, x=x)
    ref_r = res + x  # BF16 add, as the model's residual stream
    assert torch.equal(r, ref_r)
    rf = ref_r.float()
    ref = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w.float())).to(torch.bfloat16)
    assert ulp_close(out, ref)
    out2, r2 = surya_cuda.rmsnorm_add(res, w)  # no add
    rf = res.float()
    assert r2 is res
    assert ulp_close(out2, (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w.float())).to(torch.bfloat16))


@pytest.mark.parametrize("m", [1, 33])
def test_silu_mul(m):
    gu = torch.randn(m, 2 * MLP, device="cuda").to(torch.bfloat16)
    out = surya_cuda.silu_mul(gu)
    ref = (F.silu(gu[:, :MLP].float()) * gu[:, MLP:].float()).to(torch.bfloat16)
    assert ulp_close(out, ref, ulps=1)


def rope_ref(x, pos, theta=1e7):
    """x: [M, H, 256] BF16 after the norm; pos: [M, 3]. Partial interleaved mRoPE as transformers."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float, device=x.device) / 64))  # [32]
    axis = torch.arange(32, device=x.device) % 3
    p = pos.float()[:, axis]  # [M, 32]
    freqs = p * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)  # [M, 64]
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]
    xf = x.float()
    rot, rest = xf[..., :64], xf[..., 64:]
    half = torch.cat([-rot[..., 32:], rot[..., :32]], dim=-1)
    return torch.cat([rot * cos + half * sin, rest], dim=-1).to(torch.bfloat16)


def norm_ref(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w.float())).to(torch.bfloat16)


@pytest.mark.parametrize("m", [1, 6])
def test_qk_norm_rope_kv(m):
    g = torch.Generator(device="cuda").manual_seed(40 + m)
    qkv = torch.randn(m, QG + 2 * KVH * 256, device="cuda", generator=g).to(torch.bfloat16)
    qw = (0.2 * torch.randn(256, device="cuda", generator=g)).to(torch.bfloat16)
    kw = (0.2 * torch.randn(256, device="cuda", generator=g)).to(torch.bfloat16)
    pos = torch.randint(0, 9000, (m, 3), device="cuda", dtype=torch.int32, generator=g)
    pos[0] = torch.tensor([7123, 7123, 7123], device="cuda")  # a text token: all axes equal
    kc = torch.zeros(5, KVH, 64, 256, device="cuda", dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    page = torch.randint(0, 5, (m,), device="cuda", dtype=torch.int32, generator=g)
    slot = torch.randperm(64, device="cuda", generator=g)[:m].to(torch.int32)
    q = surya_cuda.qk_norm_rope_kv(qkv, qw, kw, pos, kc, vc, page, slot)
    heads = qkv[:, :QG].view(m, H, 512)
    q_ref = rope_ref(norm_ref(heads[..., :256], qw), pos)
    k_ref = rope_ref(norm_ref(qkv[:, QG : QG + KVH * 256].view(m, KVH, 256), kw), pos)
    v_ref = qkv[:, QG + KVH * 256 :].view(m, KVH, 256)
    assert ulp_close(q, q_ref, ulps=3)
    for i in range(m):
        assert ulp_close(kc[page[i], :, slot[i]], k_ref[i], ulps=3)
        assert torch.equal(vc[page[i], :, slot[i]], v_ref[i])


def test_conv_silu_prefill_matches_reference():
    torch.manual_seed(41)
    n = 97
    y = torch.randn(n, PROJ, device="cuda").to(torch.bfloat16)
    x = y[:, :GC]
    w = (0.4 * torch.randn(GC, 4, device="cuda")).to(torch.bfloat16)
    got = surya_cuda.conv_silu_prefill(x, w).float()
    conv = torch.nn.functional.conv1d(x.T.float()[None], w.float()[:, None, :], padding=3, groups=GC)[0, :, :n]
    ref = torch.nn.functional.silu(conv).T
    assert (got - ref).abs().max().item() <= 2e-2 * ref.abs().max().item()


def test_gated_rmsnorm_matches_reference():
    torch.manual_seed(42)
    n = 53
    o = torch.randn(n, GV, 128, device="cuda").to(torch.bfloat16)
    zz = torch.randn(n, PROJ, device="cuda").to(torch.bfloat16)
    z = zz[:, GC : GC + GV * 128]
    w = (1 + 0.1 * torch.randn(128, device="cuda")).to(torch.bfloat16)
    got = surya_cuda.gated_rmsnorm(o, z, w).float()
    of = o.float()
    on = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + 1e-6)
    ref = (on * w.float() * torch.nn.functional.silu(z.float().reshape(n, GV, 128))).reshape(n, GV * 128)
    assert (got - ref).abs().max().item() <= 2e-2 * ref.abs().max().item()



def test_shape_constants_are_surya():
    assert (surya_cuda.HIDDEN, surya_cuda.MLP) == (HIDDEN, MLP)
    assert (surya_cuda.HEADS, surya_cuda.KV_HEADS, surya_cuda.HEAD_DIM) == (H, KVH, 256)
    assert (surya_cuda.GDN_KEY_HEADS, surya_cuda.GDN_VALUE_HEADS, surya_cuda.GDN_CHANNELS) == (16, GV, GC)
    assert (surya_cuda.VIT_HEADS, surya_cuda.VIT_DIM, surya_cuda.ATTN_QKV_WIDTH) == (12, 64, QG + 2 * KVH * 256)
