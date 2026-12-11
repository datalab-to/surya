# Benchmarks

Surya 2.5 is one VLM for layout analysis, OCR (full-page or per block) and table reading. We score it
end to end on [OmniParseBench](https://huggingface.co/datasets/datalab-to/omni_parse_bench), our open
parsing benchmark, and on [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench).

## OmniParseBench

<img src="../static/images/opb_size_chart.png" width="700"/>

Headline score (the mean of the text, table and layout scores) against model size for open models. Surya 2.5 scores 85.9 against 83.3 for Surya 2 (both run through this package), in 689M parameters. Scores for the other models are from the [OmniParseBench dataset card](https://huggingface.co/datasets/datalab-to/omni_parse_bench).

| | Headline | Text | Tables | Layout |
|---|---:|---:|---:|---:|
| Surya 2 | 83.3 | 81.0 | 74.3 | 94.5 |
| **Surya 2.5** | **85.9** | **83.8** | **78.3** | **95.7** |

Both rows are Surya run through this package at 192 DPI, public scorer, one run per model. The paired differences (Surya 2.5 minus Surya 2, 95% bootstrap interval over pages) are +2.7 [+1.6, +3.7] headline, +2.8 [+1.7, +3.9] text, +4.0 [+1.3, +6.8] tables and +1.2 [+0.3, +2.2] layout.

## olmOCR-bench

Surya 2 and Surya 2.5 on the same harness and settings (mean of three passes, plain model output):

| Model     | Score |
|-----------|------:|
| Surya 2   |  82.8 |
| **Surya 2.5** | **83.7** |

Per-source pass rate:

| Model     | ArXiv | Base | Hdr/Ftr | TinyTxt | MultCol | OldScan | OldMath | Tables |
|-----------|------:|-----:|--------:|--------:|--------:|--------:|--------:|-------:|
| Surya 2   |  86.7 | 99.7 |    90.7 |    94.4 |    81.3 |    43.2 |    79.0 |   87.4 |
| Surya 2.5 |  87.0 | 99.9 |    90.9 |    94.8 |    83.3 |    44.3 |    78.6 |   90.9 |

## Multilingual

We also evaluate Surya 2.5 against a 91-language internal benchmark covering
text accuracy, layout, tables, math, and reading order in documents drawn
from each language.

**Overall pass rate: 74.9% across 91 languages (Surya 2: 74.5%),** on a newer, harder version of the benchmark than the 87.2% reported for Surya 2. 21 of the
91 languages score ≥ 90%; 52 score ≥ 80%. Multilingual tables improved
(58.1 vs 54.5); text accuracy is level.

Top 15 widely-spoken languages:

| Code | Language    | Surya 2 | Surya 2.5 |
|------|-------------|--------:|----------:|
| `ar` | Arabic      |   46.0% |     45.4% |
| `bn` | Bengali     |   61.6% |     55.3% |
| `zh` | Chinese     |   66.7% |     75.7% |
| `en` | English     |   94.3% |     90.3% |
| `fr` | French      |   88.0% |     90.9% |
| `de` | German      |   86.1% |     91.6% |
| `hi` | Hindi       |   69.6% |     67.6% |
| `it` | Italian     |   90.9% |     94.0% |
| `ja` | Japanese    |   78.8% |     80.5% |
| `ko` | Korean      |   77.3% |     77.9% |
| `fa` | Persian     |   63.8% |     67.9% |
| `pt` | Portuguese  |   94.1% |     91.1% |
| `ru` | Russian     |   77.8% |     71.7% |
| `es` | Spanish     |   92.2% |     93.7% |
| `vi` | Vietnamese  |   57.9% |     63.6% |

See [static/docs/multilingual.md](../static/docs/multilingual.md) for the full 91-language table.

## Throughput

Full-page OCR throughput against a running inference server, measured client-side.

### H100 (vllm)

`vllm/vllm-openai:v0.25.1`, single H100 80 GB, 32 concurrent requests, full-page OCR, no stop string, 300 OmniParseBench pages per resolution. Pages/s counts pages that finished before the token cap.

| Render DPI | Surya 2 | Surya 2 + MTP | Surya 2.5 |
|-----------:|--------:|--------------:|----------:|
|         96 |    2.28 |          2.64 |  **6.19** |
|        150 |    2.44 |          2.64 |  **6.03** |
|        192 |    2.24 |          2.72 |  **4.52** |
|        300 |    1.80 |          2.33 |  **2.68** |

At 192 DPI a page takes about 1,514 output tokens in Surya 2.5 and 3,917 in Surya 2; median and 95th percentile latency per page is 6.8 s and 11.3 s for Surya 2.5, 12.0 s and 31.3 s for Surya 2, and 9.9 s and 26.0 s for Surya 2 with MTP.

### Apple Silicon (llama.cpp / Metal)

`llama-server` (llama.cpp `bbeb89d`) with the Metal backend on an M4 Max (36 GB), on AC power. `--parallel 8`, 8 concurrent requests, 96 DPI full-page OCR, no stop string, 16 OmniParseBench pages sent twice (32 requests), 12,288-token cap. Pages/s counts pages that finished before the cap.

| Model | Pages/s | Tokens/s | p50 (s) | p95 (s) | avg tok/page | Peak RSS |
|-------|--------:|---------:|--------:|--------:|-------------:|---------:|
| Surya 2 (bf16) | 0.061 | 274 | 80.6 | 213.8 | 3,907 | 5,875 MB |
| Surya 2.5 (bf16) | **0.190** | 270 | 38.9 | 55.7 | 1,424 | 4,764 MB |
| Surya 2.5 (Q8_0) | **0.198** | 285 | 39.8 | 55.1 | 1,443 | 4,278 MB |

Surya 2 finished 28 of 32 pages before the cap; Surya 2.5 finished all 32. Tokens per second are about the same; Surya 2.5 writes about a third as many tokens per page.

## Reproducing

We score Surya 2.5 on olmOCR-bench by serving the model with `vllm` (or
`llama.cpp`) and running the olmOCR-bench harness from
[allenai/olmocr](https://github.com/allenai/olmocr), with some adjustments applied to account for our output HTML format.

OmniParseBench runs use the Surya adapter in [omni_parse_bench](https://github.com/datalab-to/omni_parse_bench) at 192 DPI.
