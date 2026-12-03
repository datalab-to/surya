"""cuda backend request mapping and retries (no GPU, no surya_cuda: the generator is faked)."""

import sys
import types
from concurrent.futures import Future
from dataclasses import dataclass

import pytest
from PIL import Image

from surya.inference import _build_backend
from surya.inference.backends import cuda as cuda_backend
from surya.inference.prompts import PROMPT_MAPPING
from surya.inference.schema import BatchInputItem
from surya.settings import settings


@dataclass
class _Req:
    image: object
    prompt: str
    max_tokens: int = 2048
    temperature: float = 0.0
    top_p: float = 1.0
    logprobs: bool = False
    json_schema: dict | None = None
    seed: int | None = None


@dataclass
class _Out:
    text: str
    token_count: int
    finish_reason: str
    prompt_tokens: int = 10
    mean_token_prob: float | None = 0.9
    logprobs: list | None = None


class _FakeGen:
    def __init__(self, texts):
        self.texts = list(texts)  # outputs (or exceptions) in submit order
        self.reqs = []

    def submit(self, req):
        self.reqs.append(req)
        fut = Future()
        nxt = self.texts.pop(0)
        if isinstance(nxt, Exception):
            fut.set_exception(nxt)
        else:
            fut.set_result(_Out(text=nxt, token_count=len(nxt), finish_reason="stop"))
        return fut

    def close(self):
        pass


@pytest.fixture
def fake_module(monkeypatch):
    mod = types.ModuleType("surya_cuda.generator")
    mod.Request = _Req
    pkg = types.ModuleType("surya_cuda")
    pkg.generator = mod
    monkeypatch.setitem(sys.modules, "surya_cuda", pkg)
    monkeypatch.setitem(sys.modules, "surya_cuda.generator", mod)
    monkeypatch.setattr(cuda_backend.time, "sleep", lambda s: None)
    return mod


def _backend(gen):
    b = cuda_backend.CudaBackend()
    b._gen = gen
    b.handle = object()
    return b


def _img():
    return Image.new("RGB", (1792, 2304), "white")


def test_build_backend_cuda():
    assert isinstance(_build_backend("cuda"), cuda_backend.CudaBackend)


def test_start_without_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "surya_cuda", None)
    monkeypatch.setitem(sys.modules, "surya_cuda.generator", None)
    with pytest.raises(RuntimeError, match="surya-cuda"):
        cuda_backend.CudaBackend().start()


def test_request_mapping(fake_module):
    gen = _FakeGen(["<p>a</p>", "[]"])
    schema = {"type": "array"}
    items = [
        BatchInputItem(image=_img(), prompt_type="high_accuracy_bbox", max_tokens=12288, metadata={"i": 0}),
        BatchInputItem(image=_img(), prompt_type="layout", guided_json=schema, metadata={"i": 1}),
    ]
    outs = _backend(gen).generate(items)
    r0, r1 = gen.reqs
    assert r0.prompt == PROMPT_MAPPING["high_accuracy_bbox"] and r0.max_tokens == 12288
    assert r0.temperature == 0.0 and r0.top_p == 0.1 and r0.json_schema is None
    assert r1.prompt == PROMPT_MAPPING["layout"] and r1.json_schema == schema
    assert r1.max_tokens == cuda_backend.DEFAULT_MAX_TOKENS
    assert [o.raw for o in outs] == ["<p>a</p>", "[]"]
    assert [o.metadata for o in outs] == [{"i": 0}, {"i": 1}]
    assert outs[0].finish_reason == "stop" and not outs[0].error


def test_repeat_is_retried_with_sampling(fake_module, monkeypatch):
    monkeypatch.setattr(settings, "SURYA_INFERENCE_LOGPROBS", True)
    loop = "ab" * 400
    gen = _FakeGen([loop, loop, "<p>fine</p>"])
    out = _backend(gen).generate([BatchInputItem(image=_img(), prompt_type="block")])[0]
    assert out.raw == "<p>fine</p>" and out.mean_token_prob == 0.9
    assert [(r.temperature, r.top_p) for r in gen.reqs] == [(0.0, 0.1), (0.2, 0.95), (0.4, 0.95)]


def test_errors_retry_then_fail(fake_module):
    gen = _FakeGen([RuntimeError("x")] * 4)
    out = _backend(gen).generate([BatchInputItem(image=_img(), prompt_type="block")])[0]
    assert out.error and out.raw == "" and len(gen.reqs) == 4
    # errors keep the request's sampling settings (as chat_completions_batch)
    assert {r.top_p for r in gen.reqs} == {0.1}


def test_item_temperature_wins(fake_module):
    loop = "ab" * 400
    gen = _FakeGen([loop, "<p>ok</p>"])
    item = BatchInputItem(image=_img(), prompt_type="block", temperature=0.6, top_p=0.9)
    _backend(gen).generate([item])
    assert [(r.temperature, r.top_p) for r in gen.reqs] == [(0.6, 0.9), (0.6, 0.9)]
