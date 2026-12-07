# Changelog

## 0.24.2 - 2026-12-07

Fixed:

- Test entry for the changelog check.

## 0.24.1 - 2026-12-04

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

## 0.24.0 - 2026-11-13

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
- Container ports bind to `127.0.0.1` by default. To reach the server from another machine, set
  `SURYA_INFERENCE_HOST=0.0.0.0`.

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

- HTML output is sanitized (no `<script>`, `<iframe>`, event handler attributes or `javascript:` links).

## 0.23.0 - 2026-10-29

Breaking:

- The default model is Surya 2.5 (`datalab-to/surya-ocr-2.5`). To stay on Surya 2, set
  `SURYA_MODEL_CHECKPOINT=datalab-to/surya-ocr-2`, and for llama.cpp also
  `SURYA_GGUF_REPO=datalab-to/surya-ocr-2-gguf`, `SURYA_GGUF_MODEL_FILE=surya-2.gguf` and
  `SURYA_GGUF_MMPROJ_FILE=surya-2-mmproj.gguf`.
- `surya_table` defaults to `--mode full` (table HTML). Surya 2.5 doesn't return row and column
  geometry; use `--mode simple` with a Surya 2 checkpoint for that.

New:

- Reads Surya 2.5's compact output and restores the block HTML and real `colspan` and `rowspan`.
- An experimental MLX backend for Apple Silicon (`SURYA_INFERENCE_BACKEND=mlx`).
- Optional `SURYA_STOP_STRINGS` and `SURYA_STOP_TOKEN_IDS`.

Changed:

- The vLLM backend uses `vllm/vllm-openai:v0.25.1` and turns on speculative decoding when the model
  supports it (`VLLM_ENABLE_MTP` overrides).

Fixed:

- Output cut off by the token limit is no longer returned as a complete page: full-page OCR falls
  back to block mode, and block and table results are flagged as errors.

## 0.22.1 - 2026-07-20

- Fast layout merges duplicate boxes of the same label, and `requests` is declared as a dependency.

## 0.22.0 - 2026-07-17

- Better recovery from failed pages, and the fast models are served from the inference server.

## 0.21.2 - 2026-07-15

- Packaging update.

## 0.21.1 - 2026-07-08

- Code cleanups.

## 0.21.0 - 2026-07-08

- Adds fast layout and table models, and retries full-page OCR at higher temperature when it fails.

## 0.20.0 - 2026-05-27

- Surya 2: one 650M-parameter model for OCR, layout and tables, served by vLLM or llama.cpp. Breaking
  API and output changes; see the release notes to upgrade.

## 0.17.1 - 2026-01-31

- Fixes LaTeX unescaping and restores the Apache 2.0 license on code derived from other projects.

## 0.17.0 - 2025-09-23

- New layout model and a unified tokenizer.

## 0.16.7 - 2025-09-08

- Internal changes to the flash attention functions.

## 0.16.6 - 2025-09-08

- The attention method can be set.

## 0.16.5 - 2025-09-08

- Fixes initializing the foundation predictor.

## 0.16.4 - 2025-09-08

- Faster foundation model.

## 0.16.3 - 2025-09-05

- Reverts the model checkpoint from 0.16.2.

## 0.16.2 - 2025-09-05

- Multi-token decoding.

## 0.16.1 - 2025-09-02

- Removes an unused import.

## 0.16.0 - 2025-08-29

- New tokenizer and encoder, and an updated commercial license description.

## 0.15.4 - 2025-08-12

- Better accuracy on math.

## 0.15.3 - 2025-08-09

- Download progress for each file, a tokenizer fix for script tokens, and a fine-tuning script.

## 0.15.2 - 2025-08-04

- Fixes an edge case with empty tags.

## 0.15.1 - 2025-08-04

- Updates the OCR model.

## 0.15.0 - 2025-08-04

- New foundation OCR model.

## 0.14.7 - 2025-07-25

- Handles empty box lists and pins the transformers version.

## 0.14.6 - 2025-06-11

- Removes stray `<br>` and doubled end tags in math output.

## 0.14.5 - 2025-06-02

- Fixes the encoder chunk size setting.

## 0.14.4 - 2025-06-02

- A flag to drop repeated OCR text, a configurable `ENCODER_CHUNK_SIZE`, and a fix for NaN in JSON
  output.

## 0.14.3 - 2025-05-29

- Faster inference, and math is no longer wrapped around single digits.

## 0.14.2 - 2025-05-20

- Fixes very large images.

## 0.14.1 - 2025-05-16

- A more accurate and robust OCR model.

## 0.14.0 - 2025-05-13

- New foundation model with continuous batching and other speedups.

## 0.13.1 - 2025-03-26

- Fixes mapping inline predictions back to the original image.

## 0.13.0 - 2025-02-28

- New text detection model.

## 0.12.1 - 2025-02-24

- New inline math model.

## 0.12.0 - 2025-02-19

- Loads models from S3 and uses headless OpenCV.

## 0.11.1 - 2025-02-13

- Fixes the Streamlit app and inline detection.

## 0.11.0 - 2025-02-10

- Inline math detection, a new line detection model and XLA support.

## 0.10.3 - 2025-02-06

- Fixes misplaced boxes on tall images in text detection.

## 0.10.2 - 2025-01-31

- Fixes running on Apple Silicon (MPS) with PyTorch 2.6.

## 0.10.1 - 2025-01-30

- Pins PyTorch below 2.6 on Apple Silicon.

## 0.10.0 - 2025-01-29

- Adds LaTeX OCR.

## 0.9.3 - 2025-01-24

- Fixes CLI scripts with folders.

## 0.9.2 - 2025-01-24

- Better type checking of polygons.

## 0.9.1 - 2025-01-23

- Table predictions include row spans.

## 0.9.0 - 2025-01-22

- New table model and layout improvements.

## 0.8.3 - 2025-01-01

- Pins pypdfium2.

## 0.8.2 - 2024-12-30

- Updates the layout model.

## 0.8.1 - 2024-12-19

- Adds an OCR error detection model and `top_k` for layout.

## 0.8.0 - 2024-12-12

- Uses pdftext 0.4.0's faster, more accurate segmentation.

## 0.7.0 - 2024-11-27

- New layout model and compiled inference.

## 0.6.13 - 2024-10-30

- Faster postprocessing.

## 0.6.12 - 2024-10-28

- Overlaps postprocessing with inference for larger batches, and flattens form fields with tables.

## 0.6.11 - 2024-10-25

- Fixes for PyTorch 2.5 and transformers 4.46.

## 0.6.10 - 2024-10-23

- Removes threading, which failed on some devices.

## 0.6.9 - 2024-10-23

- Layout 30% faster and text detection 20% faster, without the deadlocks in 0.6.7.

## 0.6.8 - 2024-10-22

- Reverts the threading change from 0.6.7.

## 0.6.7 - 2024-10-22

- Overlaps postprocessing with inference (withdrawn in 0.6.8).

## 0.6.6 - 2024-10-18

- Fixes column detection.

## 0.6.5 - 2024-10-18

- Fixes table recognition and OCR crashing on Apple Silicon.

## 0.6.4 - 2024-10-18

- Fixes loading from folders and updates pdftext.

## 0.6.3 - 2024-10-14

- Requires Python 3.10 or later.

## 0.6.2 - 2024-10-14

- Better cell extraction from PDFs; cell assignment moves to the tabled library.

## 0.6.1 - 2024-10-08

- Fixes a bug in table recognition.

## 0.6.0 - 2024-10-08

- Adds a table recognition model, and uses less memory for layout and text detection.

## 0.5.0 - 2024-08-16

- New OCR model: 20% faster, detects the language automatically, and handles old documents and
  basic English handwriting better.

## 0.4.15 - 2024-07-12

- New text detection and layout architecture, much faster on CPU and Apple Silicon.

## 0.4.14 - 2024-06-30

- Works with newer transformers versions.

## 0.4.12 - 2024-05-28

- Fixes rotation and copy bugs.

## 0.4.11 - 2024-05-28

- Fixes RGBA images.

## 0.4.10 - 2024-05-28

- Resizes images with PIL instead of OpenCV.

## 0.4.9 - 2024-05-27

- OCR about 15-20% faster with 25% less memory.

## 0.4.8 - 2024-05-23

- OCR uses all color channels, and detection is a bit faster.

## 0.4.7 - 2024-05-18

- OCR takes half the time.

## 0.4.6 - 2024-05-17

- About 2x faster layout and text detection.

## 0.4.5 - 2024-05-16

- Fixes a memory leak with large batches.

## 0.4.4 - 2024-05-09

- Smaller OCR model in memory, and torch is no longer pinned.

## 0.4.3 - 2024-05-08

- Fixes publishing.

## 0.4.2 - 2024-05-08

- Adds a batch size for OCR.

## 0.4.1 - 2024-05-08

- Batch sizes can be set for every model.

## 0.4.0 - 2024-04-22

- Adds a reading order model.

## 0.3.0 - 2024-03-26

- Adds a layout model.

## 0.2.4 - 2024-03-06

- Fixes an import error.

## 0.2.3 - 2024-03-06

- Better line detection, confidence scores and a beta layout model.

## 0.2.2 - 2024-02-16

- JSON output as UTF-8, a clearer output schema, and basic line ordering.

## 0.2.1 - 2024-02-12

- Fixes downloading fonts for OCR.

## 0.2.0 - 2024-02-12

- Adds text recognition (OCR) and a Streamlit demo app.

## 0.1.6 - 2024-01-16

- Better on scanned and old documents, and supports rotated boxes.

## 0.1.5 - 2024-01-12

- Processes whole folders.

## 0.1.4 - 2024-01-12

- First release: text detection.
