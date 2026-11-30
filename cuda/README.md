# surya-cuda

An optional in-process CUDA engine for Surya 2.5 (`SURYA_INFERENCE_BACKEND=cuda`). Without this package
Surya runs exactly as before (vLLM, llama.cpp or MLX). With it, layout, OCR and table requests run in the
calling process on the engine's kernels: no server, and no PNG encode and decode per request.

transformers provides the processor, the vision tower (patched, see below) and the (t, h, w) positions;
the engine runs the language model's prefill and decode.

## Use

```bash
SURYA_CUDA_ARCHS="80;86;89;90" pip install --no-build-isolation ./cuda   # default: the local GPU's arch
SURYA_INFERENCE_BACKEND=cuda surya_ocr input.pdf
```

```python
from surya.inference import SuryaInferenceManager
from surya.recognition import RecognitionPredictor

manager = SuryaInferenceManager(method="cuda")
predictions = RecognitionPredictor(manager)(images)
```

Settings (environment variables, see `surya/settings.py`). The defaults are the configuration that passed
the olmOCR-bench gate; `SURYA_CUDA_KV=bf16 SURYA_CUDA_STATE=fp32` gives the checkpoint's own formats.

| setting | default | |
|---|---|---|
| `SURYA_CUDA_SLOTS` | 64 | pages decoding at once |
| `SURYA_CUDA_KV` | `int8` | full-attention KV cache: `int8` (one scale per token and head) or `bf16` |
| `SURYA_CUDA_STATE` | `fp16` | Gated DeltaNet state: `fp16` or `fp32` |
| `SURYA_CUDA_WEIGHTS` | `bf16` | decoder linear weights: `bf16`, `int8`, `fp8`, `int4` |
| `SURYA_CUDA_OVERLAP` | on | vision and prefill beside decode on split SMs (green contexts) |
| `SURYA_CUDA_DECODE_SMS` | ~28% | decode's SMs while vision or prefill runs |

Requirements:
- The CUDA toolkit (12.8 or newer) and a C++20 compiler to build.
- vLLM in the environment: prefill uses vLLM's chunked Gated DeltaNet kernel and its FlashAttention-2
  build. Tested with vLLM 0.34, torch 2.14 and transformers 5.22.
- An sm_80 or newer GPU (Ampere and later). Measured on RTX A6000s (sm_86) only.
- Overlap needs a driver with green contexts (CUDA 12.4+ driver API); without them the engine runs
  vision, prefill and decode in turn.

## How it works

**Requests.** `surya_cuda.generator.Generator` owns the GPU in one engine thread. Requests from any number
of threads join one continuous batch; each returns text, token count, finish reason (`stop` or `length`),
the mean token probability (Surya's block confidence) and, on request, per-token log-probabilities.
Sampling (Surya's retries of repeating output) and JSON-schema decoding (layout, through xgrammar) are
supported. The backend applies the OpenAI client's retry rule, so callers see the same behavior as with vLLM.

**Scheduling.**
- CPU preprocessing (processor, positions, the vision tower's per-patch metadata) runs ahead in worker
  threads, so the vision tower runs without host syncs.
- Prepared pages go through the vision tower several at a time (one FlashAttention launch per layer for
  all of them), then each page's prefill fills a free slot.
- Decode steps are CUDA graphs, one per number of decoding pages, captured at start and re-pointed at the
  current pages. A step writes its greedy tokens back into its own input and advances the lengths on the
  device, so the host reads step N's tokens while step N + 1 runs.
- With overlap, a worker thread runs vision and prefill on most of the SMs while the decode steps run on
  the rest, and on the whole GPU while the worker is idle. A prefilled page joins the decoding set once
  its prefill has finished on the GPU, without either thread waiting for the other.

**Determinism.** A page's tokens do not depend on the other pages in flight or on timing. Vision and
prefill run one page at a time, and every decode kernel, the GEMMs included, gives a row the same result
whatever the batch and however many SMs it runs on. `bench/determinism.py` checks this end to end: the
same pages, all at once and then staggered in reverse order, give identical text.

**Kernels** (`src/cpp`):
- Decode attention (`attn_decode.cu`): gated attention for head dim 256, GQA 8/2, BF16 or INT8 KV,
  keys split into fixed chunks (results do not depend on the batch).
- Gated DeltaNet step (`gdn_decode.cu`): causal conv, gates, delta rule and gated RMSNorm fused, one read
  and one write of the state per step, FP32 or FP16 state.
- Decode GEMMs (`decode_gemm.cu`), 1 to 64 rows: weights streamed once from a packed layout, in BF16, FP8,
  INT8, MXFP4 or INT4; fused SiLU-and-mul; the LM head's argmax, and its log-probability (`argmax_logprob`).
  Every decode layer uses them. cuBLAS is a little faster on the narrow 1,024-row layers, but its results
  change with the batch and, under overlap, from run to run (11 of 24 pages kept their text in that
  configuration). Batches over 64 rows fall back to cuBLAS.
- Small fused ops (`small_ops.cu`): add + RMSNorm, q/k norm + mRoPE + KV write, prefill conv, gated norm,
  the vision tower's rotary.
- The vision tower runs transformers' modules, with the patch embedding as one GEMM, the fused rotary, and
  vLLM's FlashAttention-2 over all images of a call.

The kernels are a port of chandra-cuda (Chandra OCR 2 uses the same Qwen3.5 architecture at a larger size)
to Surya 2.5's shapes: 8/2 attention heads, 16/16 DeltaNet heads, a 1,024-wide hidden state and an
88,526-token vocabulary.

## Tests and benchmarks

```bash
pytest cuda/tests                                    # kernels against references; decoder and scheduler
python cuda/bench/bench_decode_gemm.py --rows 64     # decode GEMMs vs cuBLAS, per format
python cuda/bench/bench_attn_decode.py               # decode attention vs FlashAttention-2
python cuda/bench/bench_gdn_decode.py                # DeltaNet step vs vLLM's kernel

# All olmOCR-bench pages through Surya's client (pip install chandra-ocr "olmocr[bench]"), then the score.
SURYA_INFERENCE_BACKEND=cuda python cuda/bench/olmocr_bench.py --bench-dir BENCH_DATA_DIR \
    --candidate cuda --backend cuda --workers 64 --timings cuda.json
python -m olmocr.bench.benchmark --dir BENCH_DATA_DIR --candidate cuda
```

`BENCH_DATA_DIR` is olmOCR-bench's `bench_data` (`allenai/olmOCR-bench` on the Hugging Face hub).
