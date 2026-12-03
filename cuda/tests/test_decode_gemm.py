"""DecodeLinear against an FP32 reference, and its batch invariance."""

import pytest
import torch

surya_cuda = pytest.importorskip("surya_cuda")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

# (N, K) of Surya 2.5's decode GEMMs: merged GDN qkvzba (8,224 rows padded to 8,320), a narrow
# one (GDN b | a), GDN out_proj and attention o_proj, merged full-attention qkv (with the output
# gate), merged gate_up, down.
SHAPES = [(8320, 1024), (32, 1024), (1024, 2048), (5120, 1024), (7168, 1024), (1024, 3584)]
VOCAB = 88526  # not a multiple of 128: the LM heads pad it
ROWS = [1, 2, 7, 8, 9, 16, 17, 31, 32, 33, 48, 63, 64]


@pytest.mark.parametrize("n,k", SHAPES)
def test_matches_fp32_reference(n, k):
    torch.manual_seed(n + k)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinear(w)
    for m in ROWS:
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        ref = x.float() @ w.float().T
        got = lin(x).float()
        err = (got - ref).abs().max().item()
        scale = ref.abs().max().item()
        # BF16 output rounding (2^-8 relative) dominates; FP32 accumulation order differs.
        assert err <= scale * 2**-7 + 1e-3, (m, err, scale)


@pytest.mark.parametrize("n,k", [(1024, 3584), (32, 1024), (8320, 1024)])
def test_same_result_at_every_batch_size(n, k):
    torch.manual_seed(1)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinear(w)
    x = torch.randn(64, k, device="cuda").to(torch.bfloat16)
    full = lin(x)
    for m in ROWS:
        assert torch.equal(lin(x[:m]), full[:m]), m


def test_repeated_calls_reset_counters():
    w = (torch.randn(32, 1024, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinear(w)
    x = torch.randn(8, 1024, device="cuda").to(torch.bfloat16)
    first = lin(x)
    for _ in range(5):
        assert torch.equal(lin(x), first)
    assert int(lin.counters.abs().sum()) == 0


@pytest.mark.parametrize("n,k", [(VOCAB, 1024), (4096, 1024)])
def test_lm_head_argmax_matches_its_logits(n, k):
    torch.manual_seed(5)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    head = surya_cuda.LMHead(w)
    assert head.vocab == n and head.n % 128 == 0 and head.n - n < 128
    lin = surya_cuda.DecodeLinear(surya_cuda.pad_vocab(w))
    agree = total = 0
    for m in ROWS:
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        ids = head(x)
        # Same accumulation as DecodeLinear, so the same BF16 logits: an exact match.
        assert torch.equal(ids, lin(x).float()[:, :n].argmax(dim=-1)), m
        assert int(ids.max()) < n
        agree += int((ids == torch.nn.functional.linear(x, w).float().argmax(dim=-1)).sum())
        total += m
    assert agree >= 0.97 * total  # cuBLAS rounds some logits differently (near-ties)


def test_lm_head_ties_go_to_the_lowest_index():
    torch.manual_seed(6)
    w = (torch.randn(1024, 1024, device="cuda") * 0.02).to(torch.bfloat16)
    x = torch.randn(8, 1024, device="cuda").to(torch.bfloat16)
    best = torch.nn.functional.linear(x, w).float().argmax(dim=-1)
    w2 = w.clone()
    w2[1000] = w[int(best[0])]  # a later copy of token 0's best row
    w2[3] = w[int(best[0])]  # and an earlier one
    ids = surya_cuda.LMHead(w2)(x)
    assert int(ids[0]) == min(3, int(best[0]))


def test_padded_vocabulary_rows_never_win():
    """Every real logit negative: the padding rows (copies of row 0) tie row 0 and lose to it."""
    torch.manual_seed(18)
    n, k = 1000, 1024  # padded to 1,024
    w = -(torch.rand(n, k, device="cuda") * 0.02 + 0.001).to(torch.bfloat16)
    x = (torch.rand(5, k, device="cuda") + 0.1).to(torch.bfloat16)
    ref = torch.nn.functional.linear(x, w).float()
    assert (ref < 0).all()
    for head in (surya_cuda.LMHead(w), surya_cuda.LMHeadFP8(w), surya_cuda.LMHeadExact(w)):
        assert int(head(x).max()) < n
    w[0] = -w[0]  # row 0 now the best for every token: its later copies must not take the pick
    assert bool((surya_cuda.LMHead(w)(x) == 0).all())
    assert bool((surya_cuda.LMHeadExact(w)(x) == 0).all())


@pytest.mark.parametrize("m", [1, 7, 64])
def test_lm_head_logprob_matches_log_softmax(m):
    torch.manual_seed(19 + m)
    w = (torch.randn(VOCAB, 1024, device="cuda") * 0.03).to(torch.bfloat16)
    head = surya_cuda.LMHead(w)
    x = torch.randn(m, 1024, device="cuda").to(torch.bfloat16)
    logits = head.logits(x)
    assert logits.shape == (m, head.n)
    tok, lp = head.pick_logprob(x)
    assert torch.equal(tok, head(x))  # the fused argmax's pick
    ref = torch.log_softmax(logits[:, :VOCAB].float(), dim=-1)
    assert torch.equal(tok, logits[:, :VOCAB].float().argmax(dim=-1))
    assert torch.allclose(lp, ref.gather(1, tok[:, None])[:, 0], atol=1e-4, rtol=1e-5)
    # Padding columns are ignored by the log-sum-exp.
    big = logits.clone()
    big[:, VOCAB:] = 100.0
    t2, l2 = surya_cuda.argmax_logprob(big, VOCAB)
    assert torch.equal(t2, tok) and torch.allclose(l2, lp, atol=1e-5)
    # Unaligned row stride (scalar path) gives the same answer.
    odd = torch.empty(m, VOCAB + 3, dtype=torch.bfloat16, device="cuda")
    odd[:, :VOCAB] = logits[:, :VOCAB]
    t3, l3 = surya_cuda.argmax_logprob(odd[:, :VOCAB])
    assert torch.equal(t3, tok) and torch.allclose(l3, lp, atol=1e-5)


@pytest.mark.parametrize("n,k", [s for s in SHAPES if s[0] % 32 == 0])
def test_fp8_matches_its_dequantized_weight(n, k):
    torch.manual_seed(n * 7 + k)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinearFP8(w)
    wd = lin.dequantized()
    # The quantization itself: within e4m3's relative step (2^-3) of each weight.
    assert ((wd - w.float()).abs() <= w.float().abs() * 2**-3 + lin.scale[:, None] * 2**-9).all()
    for m in ROWS:
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        ref = x.float() @ wd.T
        got = lin(x).float()
        assert (got - ref).abs().max().item() <= ref.abs().max().item() * 2**-7 + 1e-3, m


def test_fp8_same_result_at_every_batch_size():
    torch.manual_seed(2)
    w = (torch.randn(1024, 3584, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinearFP8(w)
    x = torch.randn(64, 3584, device="cuda").to(torch.bfloat16)
    full = lin(x)
    for m in ROWS:
        assert torch.equal(lin(x[:m]), full[:m]), m


def test_fp8_lm_head_matches_fp8_logits():
    torch.manual_seed(8)
    n, k = VOCAB, 1024
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    head = surya_cuda.LMHeadFP8(w)
    lin = surya_cuda.DecodeLinearFP8(surya_cuda.pad_vocab(w))  # one split at this N: the same accumulation
    for m in (1, 9, 33, 64):
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        assert torch.equal(head(x), lin(x).float()[:, :n].argmax(dim=-1)), m


def test_fp8_lm_head_subset_returns_vocabulary_ids():
    torch.manual_seed(9)
    w = (torch.randn(8192, 1024, device="cuda") * 0.02).to(torch.bfloat16)
    rows = torch.randperm(8192, device="cuda")[:1000].sort().values  # not a multiple of 128
    head = surya_cuda.LMHeadFP8(w, rows=rows)
    x = torch.randn(16, 1024, device="cuda").to(torch.bfloat16)
    got = head(x)
    assert bool(torch.isin(got, rows).all())
    ref = torch.nn.functional.linear(x, w[rows]).float()
    best = ref.max(dim=-1).values
    picked = ref.gather(1, torch.searchsorted(rows, got)[:, None])[:, 0]
    assert ((best - picked) <= 0.05 * best.abs() + 0.05).all()  # FP8 weights: near the BF16 best


@pytest.mark.parametrize("n,k", [s for s in SHAPES if s[0] % 64 == 0])
def test_fp4_matches_its_dequantized_weight(n, k):
    torch.manual_seed(n * 3 + k)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinearFP4(w, keep_codes=True)
    wd = lin.dequantized()
    rel = ((wd - w.float()).norm() / w.float().norm()).item()
    assert rel < 0.15, rel  # e2m1 with a shared power-of-two scale: ~9% RMS error on Gaussian weights
    for m in ROWS:
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        ref = x.float() @ wd.T
        got = lin(x).float()
        assert (got - ref).abs().max().item() <= ref.abs().max().item() * 2**-7 + 1e-3, m


def test_fp4_same_result_at_every_batch_size():
    torch.manual_seed(4)
    w = (torch.randn(1024, 3584, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinearFP4(w)
    x = torch.randn(64, 3584, device="cuda").to(torch.bfloat16)
    full = lin(x)
    for m in (1, 5, 17, 40):
        assert torch.equal(lin(x[:m]), full[:m]), m


def test_mxfp4_quantize_matches_vllm():
    try:
        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import mxfp4_quantize as vq
    except Exception:  # noqa: BLE001
        pytest.skip("vLLM not importable")
    torch.manual_seed(12)
    w = (torch.randn(512, 1024, device="cuda") * 0.03).to(torch.bfloat16)
    w[0, :32] = 0  # an all-zero block
    w[1, 5] = 6.5  # a large outlier
    codes, exps = surya_cuda.mxfp4_quantize(w)
    vp, vs = vq(w.contiguous())
    vcodes = torch.stack([vp & 0xF, vp >> 4], dim=-1).reshape(512, 1024)
    assert torch.equal(exps, vs.view(torch.uint8).reshape(512, -1))
    assert torch.equal(codes, vcodes)


def test_exact_lm_head_equals_bf16_head():
    torch.manual_seed(13)
    n, k = VOCAB, 1024
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    head = surya_cuda.LMHead(w)
    ex = surya_cuda.LMHeadExact(w, head)
    cands = []
    for m in (1, 7, 16, 33, 64):
        for scale in (1.0, 4.0):  # flat logits (many near-ties) and peaked ones
            x = (torch.randn(m, k, device="cuda") * scale).to(torch.bfloat16)
            assert torch.equal(ex(x), head(x)), (m, scale)
            cands.append(ex.candidate_tiles(x).float().mean().item())
    # Rows that tie in BF16 with a later copy: the re-check keeps the lowest index.
    x = torch.randn(4, k, device="cuda").to(torch.bfloat16)
    best = head(x)
    w2 = w.clone()
    w2[n - 1] = w[int(best[0])]
    w2[100] = w[int(best[0])]
    h2 = surya_cuda.LMHead(w2)
    assert torch.equal(surya_cuda.LMHeadExact(w2, h2)(x), h2(x))
    print("mean candidate tiles per token:", [round(c, 1) for c in cands])


@pytest.mark.parametrize("fmt", ["bf16", "fp8", "fp4", "int4", "int8"])
@pytest.mark.parametrize("f,k", [(3584, 1024), (512, 3584)])  # the MLP; a narrow one, split along K
def test_silu_mul_epilogue_equals_separate_ops(fmt, f, k):
    torch.manual_seed(f + k)
    w = (torch.randn(2 * f, k, device="cuda") * 0.02).to(torch.bfloat16)
    cls = {"bf16": surya_cuda.DecodeLinear, "fp8": surya_cuda.DecodeLinearFP8,
           "fp4": surya_cuda.DecodeLinearFP4, "int4": surya_cuda.DecodeLinearINT4,
           "int8": surya_cuda.DecodeLinearINT8}[fmt]
    plain, fused = cls(w), cls(w, epilogue="silu_mul")
    for m in (1, 9, 33, 64):
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        assert torch.equal(fused(x), surya_cuda.silu_mul(plain(x))), (fmt, m)


@pytest.mark.parametrize("n,k", [s for s in SHAPES if s[0] % 64 == 0])
def test_int4_matches_its_dequantized_weight(n, k):
    torch.manual_seed(n * 5 + k)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinearINT4(w, keep_codes=True)
    wd = lin.dequantized()
    rel = ((wd - w.float()).norm() / w.float().norm()).item()
    assert rel < 0.12, rel  # 16 levels over the group's range
    for m in ROWS:
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        ref = x.float() @ wd.T
        got = lin(x).float()
        assert (got - ref).abs().max().item() <= ref.abs().max().item() * 2**-7 + 1e-3, m


def test_int4_quantizer_matches_the_checkpoint_writer():
    """The engine's INT4 g128 weights are the ones vLLM is gated on (make_ct_checkpoint.py)."""
    import importlib.util
    import pathlib

    here = pathlib.Path(__file__).resolve()
    path = next((d / "bench" / "make_ct_checkpoint.py" for d in (here.parents[1], here.parents[2])
                 if (d / "bench" / "make_ct_checkpoint.py").exists()), None)
    if path is None:
        pytest.skip("bench/make_ct_checkpoint.py not in this checkout")
    spec = importlib.util.spec_from_file_location("mkct", path)
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    torch.manual_seed(14)
    w = (torch.randn(256, 1024, device="cuda") * 0.03).to(torch.bfloat16)
    q, s = surya_cuda.int4_g128_quantize(w)
    packed, s2 = mk.quant_w4_g128(w)
    assert torch.equal(s, s2)
    unpacked = torch.stack([(packed >> (4 * i)) & 0xF for i in range(8)], dim=-1).reshape(256, 1024) - 8
    assert torch.equal(q.to(torch.int32), unpacked.to(torch.int32))


@pytest.mark.parametrize("fmt", ["bf16", "fp4"])
@pytest.mark.parametrize("n,k,ctas", [(8320, 1024, 168), (1024, 2048, 168), (7168, 1024, 252), (1024, 3584, 84)])
def test_stream_k_plan(fmt, n, k, ctas):
    """Stream-K (forced plan): matches the reference and stays batch-invariant."""
    torch.manual_seed(n + k + ctas)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    surya_cuda._core.set_decode_gemm_plan(n, k, 8, -ctas)
    try:
        lin = (surya_cuda.DecodeLinear(w) if fmt == "bf16" else surya_cuda.DecodeLinearFP4(w, keep_codes=True))
        wd = w.float() if fmt == "bf16" else lin.dequantized()
        x = torch.randn(64, k, device="cuda").to(torch.bfloat16)
        full = lin(x)
        ref = x.float() @ wd.T
        assert (full.float() - ref).abs().max().item() <= ref.abs().max().item() * 2**-7 + 1e-3
        for m in (1, 9, 33):
            assert torch.equal(lin(x[:m]), full[:m]), m
        silu = (surya_cuda.DecodeLinear(w, epilogue="silu_mul") if fmt == "bf16"
                else surya_cuda.DecodeLinearFP4(w, epilogue="silu_mul"))
        plain = lin if fmt == "bf16" else surya_cuda.DecodeLinearFP4(w)
        # The interleaved rows sit in other tiles, whose K split points differ under stream-K: equal
        # within rounding (the classic plans split every tile alike and match bit for bit).
        a, b = silu(x[:17]).float(), surya_cuda.silu_mul(plain(x[:17])).float()
        assert (a - b).abs().max().item() <= b.abs().max().item() * 2**-6 + 1e-2
    finally:
        surya_cuda._core.set_decode_gemm_plan(n, k, 0, 0)


def test_autotuned_plan_is_batch_invariant(tmp_path, monkeypatch):
    monkeypatch.setenv("SURYA_CUDA_CACHE", str(tmp_path))
    torch.manual_seed(15)
    w = (torch.randn(1024, 2048, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinear(w)
    try:
        chosen = surya_cuda.autotune_plans([lin], reps=3)
        assert (1024, 2048, 0) in chosen and (tmp_path / "decode_gemm_plans.json").exists()
        x = torch.randn(64, 2048, device="cuda").to(torch.bfloat16)
        full = lin(x)
        for m in (1, 17, 40):
            assert torch.equal(lin(x[:m]), full[:m])
        ref = x.float() @ w.float().T
        assert (full.float() - ref).abs().max().item() <= ref.abs().max().item() * 2**-7 + 1e-3
        again = surya_cuda.autotune_plans([surya_cuda.DecodeLinear(w)], reps=3)  # from the cache
        assert again == chosen
    finally:
        surya_cuda._core.set_decode_gemm_plan(1024, 2048, 0, 0, 0)



@pytest.mark.parametrize("fmt", ["bf16", "fp8", "fp4", "int4", "int8"])
@pytest.mark.parametrize("epi", [None, "silu_mul"])
def test_prefill_matmul_uses_the_decode_weights(fmt, epi):
    """prefill(x) (cuBLAS on the unpacked weight) matches the decode kernel within rounding."""
    torch.manual_seed(16)
    w = (torch.randn(2048, 1024, device="cuda") * 0.02).to(torch.bfloat16)
    cls = {"bf16": surya_cuda.DecodeLinear, "fp8": surya_cuda.DecodeLinearFP8,
           "fp4": surya_cuda.DecodeLinearFP4, "int4": surya_cuda.DecodeLinearINT4,
           "int8": surya_cuda.DecodeLinearINT8}[fmt]
    lin = cls(w, epilogue=epi)
    x = torch.randn(200, 1024, device="cuda").to(torch.bfloat16)
    pre = lin.prefill(x)
    if epi:
        pre = surya_cuda.silu_mul(pre.contiguous())
    dec = torch.cat([lin(x[i : i + 64]) for i in range(0, 200, 64)])
    assert (pre.float() - dec.float()).abs().max().item() <= dec.float().abs().max().item() * 2**-6 + 1e-2
    if fmt == "bf16" and epi is None:
        assert torch.equal(lin.unpacked(), w)


@pytest.mark.parametrize("n,k", [s for s in SHAPES if s[0] % 32 == 0 and s[1] % 256 == 0])
def test_int8_matches_its_dequantized_weight(n, k):
    torch.manual_seed(n * 11 + k)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinearINT8(w)
    wd = lin.dequantized()
    assert ((wd - w.float()).abs() <= lin.scale[:, None] * 0.5 + 1e-7).all()  # round to nearest
    for m in ROWS:
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        ref = x.float() @ wd.T
        got = lin(x).float()
        assert (got - ref).abs().max().item() <= ref.abs().max().item() * 2**-7 + 1e-3, m


@pytest.mark.parametrize("epi", [None, "silu_mul"])
def test_int8_prefill_w8a8_close_to_w8a16(epi):
    pytest.importorskip("vllm")
    torch.manual_seed(17)
    w = (torch.randn(2048, 1024, device="cuda") * 0.02).to(torch.bfloat16)
    lin = surya_cuda.DecodeLinearINT8(w, epilogue=epi)
    x = torch.randn(300, 1024, device="cuda").to(torch.bfloat16)
    a, b = lin.prefill_w8a8(x).float(), lin.prefill(x).float()
    assert ((a - b).norm() / b.norm()).item() < 2e-2  # per-token INT8 activations: ~1% error

