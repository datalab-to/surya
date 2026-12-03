"""cuda backend: Surya in this process on the optional surya-cuda engine (NVIDIA GPU).

Install:    pip install --no-build-isolation ./cuda     (needs the CUDA toolkit, torch and vllm; see cuda/README.md)
Select it:  SURYA_INFERENCE_BACKEND=cuda   (auto-detection still picks vllm / llamacpp)

There is no server: the engine loads the checkpoint on first use and runs layout, OCR and table
requests in the calling process. Requests from any number of threads share one continuous batch.
Retries follow the OpenAI client's rule (a failed or repeating generation is generated again with
sampling, up to three times), so callers see the same behavior as with vllm.
"""

from __future__ import annotations

import threading
import time
from typing import List, Optional

from surya.inference.backends.base import Backend, ServerHandle
from surya.inference.backends.openai_client import _should_retry
from surya.inference.prompts import PROMPT_MAPPING
from surya.inference.schema import BatchInputItem, BatchOutputItem, GenerationResult
from surya.inference.util import scale_to_fit
from surya.logging import get_logger
from surya.settings import settings

logger = get_logger()

MAX_RETRIES = 3
DEFAULT_MAX_TOKENS = 2048


class CudaBackend(Backend):
    name = "cuda"

    def __init__(self):
        self.handle: Optional[ServerHandle] = None
        self._gen = None
        self._lock = threading.Lock()

    def capacity(self) -> int:
        return settings.SURYA_CUDA_SLOTS

    def start(self) -> ServerHandle:
        with self._lock:
            if self.handle is not None:
                return self.handle
            try:
                from surya_cuda.generator import Generator
            except ImportError as e:
                raise RuntimeError(
                    "SURYA_INFERENCE_BACKEND=cuda needs the surya-cuda package: "
                    "pip install --no-build-isolation ./cuda (see cuda/README.md)"
                ) from e
            logger.info(
                f"Loading {settings.SURYA_MODEL_CHECKPOINT} on surya-cuda "
                f"({settings.SURYA_CUDA_SLOTS} slots, weights {settings.SURYA_CUDA_WEIGHTS}, "
                f"KV {settings.SURYA_CUDA_KV}, state {settings.SURYA_CUDA_STATE})"
            )
            self._gen = Generator(
                checkpoint=settings.SURYA_MODEL_CHECKPOINT,
                slots=settings.SURYA_CUDA_SLOTS,
                weights=settings.SURYA_CUDA_WEIGHTS,
                kv=settings.SURYA_CUDA_KV,
                state=settings.SURYA_CUDA_STATE,
                overlap=settings.SURYA_CUDA_OVERLAP,
                decode_sms=settings.SURYA_CUDA_DECODE_SMS,
                max_output_tokens=max(
                    settings.SURYA_MAX_TOKENS_FULL_PAGE,
                    settings.SURYA_MAX_TOKENS_BLOCK_CEILING,
                    settings.SURYA_MAX_TOKENS_LAYOUT,
                ),
            )
            self.handle = ServerHandle(
                base_url="inprocess://surya-cuda",
                model_name=settings.SURYA_MODEL_CHECKPOINT,
                spawned_by_us=True,
                cleanup_fn=self._gen.close,
            )
            return self.handle

    def stop(self) -> None:
        with self._lock:
            if self._gen is not None:
                try:
                    self._gen.close()
                except Exception:
                    pass
            self._gen = None
            self.handle = None

    def _request(self, item: BatchInputItem, temperature: float, top_p: float, attempt: int):
        from surya_cuda.generator import Request

        return Request(
            image=scale_to_fit(item.image),
            prompt=item.prompt or PROMPT_MAPPING[item.prompt_type],
            max_tokens=item.max_tokens or DEFAULT_MAX_TOKENS,
            temperature=temperature,
            top_p=top_p,
            logprobs=bool(item.request_logprobs),
            json_schema=item.guided_json,
            seed=attempt,
        )

    @staticmethod
    def _result(fut, item: BatchInputItem) -> GenerationResult:
        try:
            out = fut.result()
        except Exception as e:  # noqa: BLE001 - one bad page must not fail the batch
            logger.warning(f"Inference error: {e}")
            return GenerationResult(raw="", token_count=0, error=True)
        want_mean = item.request_logprobs or settings.SURYA_INFERENCE_LOGPROBS
        return GenerationResult(
            raw=out.text,
            token_count=out.token_count,
            error=False,
            mean_token_prob=out.mean_token_prob if want_mean else None,
            logprobs=out.logprobs if item.request_logprobs else None,
            finish_reason=out.finish_reason,
        )

    def generate(self, batch: List[BatchInputItem]) -> List[BatchOutputItem]:
        if not batch:
            return []
        if self._gen is None:
            self.start()
        gen = self._gen
        assert gen is not None
        base_t, base_p = 0.0, 0.1  # the OpenAI client's defaults (greedy)

        def temps(item, retries, result):
            # as chat_completions_batch: hotter sampling for repeats, the same settings after errors;
            # an item's own temperature / top_p win on every attempt, as in _generate_one
            t, p = base_t, base_p
            if retries:
                t = min(base_t + 0.2 * retries, 0.8)
                p = 0.95 if not result.error else base_p
            return (
                item.temperature if item.temperature is not None else t,
                item.top_p if item.top_p is not None else p,
            )

        retries = [0] * len(batch)
        results: List[GenerationResult] = [
            GenerationResult(raw="", token_count=0, error=True) for _ in batch
        ]
        futs = {}
        for i, item in enumerate(batch):
            t, p = temps(item, 0, None)
            futs[i] = gen.submit(self._request(item, t, p, 0))
        while futs:
            nxt = {}
            for i, fut in futs.items():
                r = self._result(fut, batch[i])
                if _should_retry(r, retries[i], MAX_RETRIES):
                    if r.error:
                        time.sleep(1.5 * (retries[i] + 1))
                    retries[i] += 1
                    t, p = temps(batch[i], retries[i], r)
                    nxt[i] = gen.submit(self._request(batch[i], t, p, retries[i]))
                else:
                    results[i] = r
            futs = nxt
        return [
            BatchOutputItem(
                raw=r.raw,
                token_count=r.token_count,
                error=r.error,
                mean_token_prob=r.mean_token_prob,
                logprobs=r.logprobs,
                metadata=item.metadata,
                finish_reason=r.finish_reason,
            )
            for item, r in zip(batch, results)
        ]
