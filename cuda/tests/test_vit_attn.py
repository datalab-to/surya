"""vit_attn against PyTorch scaled_dot_product_attention (FP32) on packed images."""

import pytest
import torch
import torch.nn.functional as F

surya_cuda = pytest.importorskip("surya_cuda")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

NH, HD = 12, 64  # Surya 2.5's vision tower: 12 heads of 64 (hidden 768)


@pytest.mark.parametrize("version", [1, 2, 4])
@pytest.mark.parametrize("lens", [[1], [64], [300], [1000, 77, 4096], [13940], [24552]])
def test_matches_sdpa(lens, version):
    g = torch.Generator(device="cuda").manual_seed(sum(lens))
    n = sum(lens)
    qkv = torch.randn(n, 3, NH, HD, device="cuda", generator=g).to(torch.bfloat16)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device="cuda")
    got = surya_cuda.vit_attn(q, k, v, cu, max(lens), version=version).float()
    for i, ln in enumerate(lens):
        s = int(cu[i])
        qi, ki, vi = (x[s : s + ln].transpose(0, 1).float()[None] for x in (q, k, v))  # [1, NH, L, 64]
        if ln > 4096:  # check a slice of the queries of the long image (the reference is O(L^2))
            qi = qi[:, :, :: ln // 1024]
            ref = F.scaled_dot_product_attention(qi, ki, vi)[0].transpose(0, 1)
            sub = got[s : s + ln : ln // 1024]
        else:
            ref = F.scaled_dot_product_attention(qi, ki, vi)[0].transpose(0, 1)
            sub = got[s : s + ln]
        assert (sub - ref).abs().max().item() < 1e-2, (ln, (sub - ref).abs().max().item())


@pytest.mark.parametrize("version", [3, 5])
@pytest.mark.parametrize("lens", [[300], [1000, 77, 4096], [13940], [24552]])
def test_int8_qk_close_to_sdpa(lens, version):
    """Approximate (INT8 Q and K): relative L1 error against FP32, as SageAttention reports it."""
    g = torch.Generator(device="cuda").manual_seed(sum(lens) + 1)
    n = sum(lens)
    qkv = torch.randn(n, 3, NH, HD, device="cuda", generator=g).to(torch.bfloat16)
    qkv[:, 1] += 0.7  # a K mean, which the smoothing removes
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device="cuda")
    got = surya_cuda.vit_attn(q, k, v, cu, max(lens), version=version).float()
    for i, ln in enumerate(lens):
        s = int(cu[i])
        step = max(1, ln // 1024)
        qi, ki, vi = (x[s : s + ln].transpose(0, 1).float()[None] for x in (q, k, v))
        ref = F.scaled_dot_product_attention(qi[:, :, ::step], ki, vi)[0].transpose(0, 1)
        sub = got[s : s + ln : step]
        rel = ((sub - ref).abs().sum() / ref.abs().sum()).item()
        assert rel < 0.02, (ln, rel)


def test_vit_rope_bitwise_transformers():
    mq = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    torch.manual_seed(51)
    n = 333
    qkv = torch.randn(n, 3 * NH * HD, device="cuda").to(torch.bfloat16)
    ang = torch.randn(n, 32, device="cuda") * 20
    emb = torch.cat([ang, ang], -1)
    cos, sin = emb.cos(), emb.sin()
    q, k = surya_cuda.vit_rope(qkv, cos, sin)
    q0, k0, _ = qkv.reshape(n, 3, NH, HD).permute(1, 0, 2, 3).unbind(0)
    qr, kr = mq.apply_rotary_pos_emb_vision(q0, k0, cos, sin)
    assert torch.equal(q, qr) and torch.equal(k, kr)


def test_patched_vision_attention_matches_transformers():
    """The patched attention (fused rotary, vLLM's FlashAttention-2 over all images of the call) gives
    transformers' per-image SDPA output to BF16 rounding, with and without max_seqlen."""
    mq = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    pytest.importorskip("vllm")
    from surya_cuda.vision import patch_vision

    cfg = mq.Qwen3_5VisionConfig(hidden_size=NH * HD, num_heads=NH)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(52)
    att = mq.Qwen3_5VisionAttention(cfg).to("cuda", torch.bfloat16).eval()
    n = 900
    x = torch.randn(n, NH * HD, device="cuda").to(torch.bfloat16)
    ang = torch.randn(n, 32, device="cuda") * 20
    emb = torch.cat([ang, ang], -1)
    pe = (emb.cos(), emb.sin())
    cu = torch.tensor([0, 400, 900], device="cuda", dtype=torch.int32)
    with torch.no_grad():
        ref = att(x, cu, position_embeddings=pe).float()
        assert patch_vision(torch.nn.ModuleList([att])) == 1
        got = att(x, cu, position_embeddings=pe).float()
        got2 = att(x, cu, position_embeddings=pe, max_seqlen=500).float()
    assert torch.equal(got, got2)
    assert ((got - ref).norm() / ref.norm()).item() < 1e-2
    assert (got - ref).abs().max().item() <= 0.02 * ref.abs().max().item()


def test_patched_patch_embed_matches_conv():
    """The patch embedding as one GEMM gives the Conv3d's output to BF16 rounding."""
    mq = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from surya_cuda.vision import patch_vision

    cfg = mq.Qwen3_5VisionConfig(hidden_size=NH * HD, num_heads=NH)
    torch.manual_seed(53)
    pe = mq.Qwen3_5VisionPatchEmbed(cfg).to("cuda", torch.bfloat16).eval()
    x = torch.randn(500, 3 * 2 * 16 * 16, device="cuda")
    with torch.no_grad():
        ref = pe(x).float()
        patch_vision(torch.nn.ModuleList([pe]))
        got = pe(x).float()
    assert got.shape == ref.shape
    assert ((got - ref).norm() / ref.norm()).item() < 1e-2

