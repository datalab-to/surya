# Changelog

The newest release is at the top. Each section is written in the pull request that bumps the version, and
the release's GitHub notes are copied from it.

## 0.24.1

Fixed:

- The MLX backend no longer returns garbled accented characters (`�`) when a recent transformers is installed.
  transformers 5.18 and later load Surya's tokenizer incorrectly
  ([huggingface/transformers#50902](https://github.com/huggingface/transformers/issues/50902)), and
  `pip install mlx-vlm==0.7.10` pulls in the latest transformers. Install
  `pip install mlx-vlm==0.7.10 "transformers<5.18"`; Surya now warns when it starts the MLX server with
  transformers 5.18 or later.
- The `build` extra caps transformers below 5.18, since the GGUF and MLX build scripts load the tokenizer.

Changed:

- The README lists supported transformers and vLLM versions. The default vLLM image stays
  `vllm/vllm-openai:v0.25.1`, which is unaffected.
- New issues use Datalab's shared issue forms.

## 0.24.0

Surya now runs the Surya 2.5 model ([`datalab-to/surya-ocr-2.5`](https://huggingface.co/datalab-to/surya-ocr-2.5)),
a 689M-parameter vision-language model for OCR, layout and reading order, LaTeX math and HTML tables in
90+ languages. It scores 85.9 on OmniParseBench and 83.7% on olmOCR-bench, and runs about 1.7x faster than
Surya 2 (4.5 pages/s on one H100 at 192 DPI).

Breaking:

- `surya-ocr` no longer installs PyTorch, transformers, OpenCV or Streamlit. It is a lightweight client that
  starts and talks to an inference server: vLLM (Docker or Podman) on NVIDIA GPUs, llama.cpp on CPU and Apple
  Silicon, or mlx-vlm on Apple Silicon. Install one of these before upgrading (see the README's inference
  backend prerequisites).
- The legacy v1 models and code are removed, including the standalone text-line detector (`surya_detect`,
  `DetectionPredictor`) and the Streamlit app.

New:

- `surya_gui`: a built-in web viewer for PDFs and images, with no extra dependencies. Switch between full-page
  OCR, block OCR, layout and table recognition, and inspect boxes, reading order, rendered math, tables and
  JSON.
- Import `SuryaInferenceManager`, `LayoutPredictor`, `RecognitionPredictor`, `TableRecPredictor` and
  `__version__` directly from `surya`.
- `RecognitionPredictor(skip_labels=[])` also reads text inside figures and diagrams.
- CLI: `--stdout` streams JSON from `surya_ocr`, `surya_layout` and `surya_table`; `surya_ocr --block_mode` runs
  layout and then OCR per block; `--recursive` processes folders; `--keep_server` reuses the inference server
  between runs; `--skill` and `--install_skill` print or install the bundled agent skill.
- Podman is detected automatically alongside Docker (override with `SURYA_CONTAINER_RUNTIME`).
- `SURYA_INFERENCE_URL` works with servers that host several models, and `SURYA_INFERENCE_API_KEY` sets the
  key for authenticated servers.

Changed:

- When full-page OCR labels a table but returns no table markup, Surya re-reads that region on its own so the
  table structure is kept.

Fixed:

- Container ports bind to `127.0.0.1` by default, and HTML output is sanitized (no `<script>`, `<iframe>`, event
  handler attributes or `javascript:` links).
