<p align="center">
  <img src="static/datalab-logo.png" alt="Datalab Logo" width="150"/>
</p>
<h1 align="center">Datalab</h1>
<p align="center">
  <strong>State of the art models for document intelligence</strong>
</p>
<p align="center">
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg" alt="Code License"></a>
  <a href="https://www.datalab.to/pricing?utm_source=gh-surya&utm_medium=readme"><img src="https://img.shields.io/badge/Model%20License-OpenRAIL--M-blue.svg" alt="Model License"></a>
  <a href="https://www.datalab.to/community?utm_source=gh-surya&utm_medium=readme"><img src="https://img.shields.io/badge/Slack-Join%20the%20community-4A154B?logo=slack&logoColor=white" alt="Slack"></a>
  <a href="https://huggingface.co/datalab-to/surya-ocr-2.5"><img src="https://img.shields.io/badge/Models-Hugging%20Face-yellow" alt="Models"></a>
</p>
<p align="center">
  <a href="https://www.datalab.to/?utm_source=gh-surya&utm_medium=readme"><img src="https://img.shields.io/badge/Homepage-datalab.to-blue" alt="Homepage"></a>
  <a href="https://docs.datalab.to"><img src="https://img.shields.io/badge/Docs-Read%20the%20docs-blue" alt="Docs"></a>
  <a href="https://www.datalab.to/playground?utm_source=gh-surya&utm_medium=readme"><img src="https://img.shields.io/badge/Datalab%20Playground-Try%20it-orange" alt="Datalab Playground"></a>
</p>

<hr/>

# Surya

Surya is a 689M-parameter vision-language model for document OCR and layout, with a lightweight
client that runs it on an NVIDIA GPU, a CPU or Apple Silicon.

- **Accuracy** - scores 85.9 on [OmniParseBench](https://huggingface.co/datasets/datalab-to/omni_parse_bench), the highest of the open models under 1B parameters we have scored, and 83.7% on [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench)
- **Speed** - 4.5 pages/s on one H100 at 192 DPI, 1.7x Surya 2 with MTP (see [throughput](docs/benchmarks.md#throughput))
- **Multilingual** - scores 74.9% on an internal benchmark set of 91 languages (more in [docs/benchmarks.md](docs/benchmarks.md#multilingual))
- **Layout analysis** (`Table`, `Picture`, `SectionHeader`, `Equation`, `Form`, etc.) with reading order and token-count estimates
- **Tables** as HTML (`<table>`, `<tr>`, `<th>`, `<td>`) with merged cells as `colspan` / `rowspan`
- **No heavy local ML dependencies** - `surya-ocr` is a lightweight client that talks to `vllm` (Docker / Podman), `llama-server` (llama.cpp), or `mlx_vlm.server` (Apple Silicon)

<img src="static/images/opb_size_chart.png" width="700"/>

### Examples

Each row links to annotated views of the same page: OCR, layout, and reading order (Surya 2.5).

| Name              |              Original               |                                       OCR |                                       Layout |                                          Order |
|-------------------|:-----------------------------------:|------------------------------------------:|---------------------------------------------:|------------------------------------------------:|
| Newspaper | [Image](static/images/newspaper.png) | [Image](static/images/newspaper_text.png) | [Image](static/images/newspaper_layout.png) | [Image](static/images/newspaper_reading.png) |
| Reference book | [Image](static/images/reference.png) | [Image](static/images/reference_text.png) | [Image](static/images/reference_layout.png) | [Image](static/images/reference_reading.png) |
| Math paper | [Image](static/images/math.png) | [Image](static/images/math_text.png) | [Image](static/images/math_layout.png) | [Image](static/images/math_reading.png) |
| Government form | [Image](static/images/form.png) | [Image](static/images/form_text.png) | [Image](static/images/form_layout.png) | [Image](static/images/form_reading.png) |
| Handwritten letter | [Image](static/images/handwritten.png) | [Image](static/images/handwritten_text.png) | [Image](static/images/handwritten_layout.png) | [Image](static/images/handwritten_reading.png) |
| Corporate doc | [Image](static/images/corporate.png) | [Image](static/images/corporate_text.png) | [Image](static/images/corporate_layout.png) | [Image](static/images/corporate_reading.png) |
| Japanese tax form | [Image](static/images/japanese.png) | [Image](static/images/japanese_text.png) | [Image](static/images/japanese_layout.png) | [Image](static/images/japanese_reading.png) |

The example pages are public pages from [OmniParseBench](https://huggingface.co/datasets/datalab-to/omni_parse_bench). The newspaper (The Alpha, 1881), reference book and math paper are from [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench) (Ai2, ODC-BY 1.0). The government form is a US federal form (public domain). The handwritten letter is from the Library of Congress, Manuscript Division, Carrie Chapman Catt Papers (public domain). The corporate page is from [ParseBench](https://huggingface.co/datasets/llamaindex/ParseBench) (Apache 2.0). The Japanese form is made from a form of the National Tax Agency, Japan, under the Public Data License 1.0: 「国税庁の様式」（国税庁）（https://www.nta.go.jp/）を加工して作成.

## Try Datalab's Managed Platform

Our managed platform runs Surya, [Chandra](https://github.com/datalab-to/chandra), our most accurate model, and other models. The Datalab API turns documents into verifiable knowledge your agents act on. Every result traces back to its page and position, and one API can parse, extract, fill and edit documents.

Get started with **about 5,000 free convert pages every month** (work email): [sign up](https://www.datalab.to/?utm_source=gh-surya&utm_medium=readme) (takes under 30 seconds) or try the free [public playground](https://www.datalab.to/playground?utm_source=gh-surya&utm_medium=readme).

## Quickstart

```shell
pip install surya-ocr
surya_ocr page.png        # writes results.json with every block's label, position and HTML
```

`surya-ocr` has no heavy ML dependencies: on first use it starts an inference server for you, so install one of these first:

- **NVIDIA GPU:** [Docker](https://docs.docker.com/get-docker/) or [Podman](https://podman.io/), plus the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Surya runs vLLM in a container.
- **CPU or Apple Silicon:** the `llama-server` binary from llama.cpp (`brew install llama.cpp`, or a [release](https://github.com/ggml-org/llama.cpp/releases)).

The first run downloads the weights from Hugging Face: about 1.4 GB of safetensors for vLLM (plus the vLLM container image), or about 1.4 GB of GGUF (model and vision projector) for llama.cpp.

## Tested versions

<!-- Updated in every release PR that changes them; the same table is in MODEL_CARD.md. Ranges here
match the bounds in pyproject.toml. -->

| | Tested |
|---|---|
| Python | 3.10 or later (CI runs 3.11) |
| vLLM (NVIDIA GPU) | `vllm/vllm-openai:v0.25.1` (Surya's default image) |
| llama.cpp (CPU, Apple Silicon, CUDA) | `b9037` |
| MLX (Apple Silicon, experimental, opt-in) | `mlx-vlm==0.7.10` with `transformers<5.18` |
| Models | Hugging Face [`datalab-to/surya-ocr-2.5`](https://huggingface.co/datalab-to/surya-ocr-2.5) and [`datalab-to/surya-ocr-2.5-gguf`](https://huggingface.co/datalab-to/surya-ocr-2.5-gguf), `main` |

transformers 5.18 and later load Surya's tokenizer incorrectly, so accented characters come back as `�` ([huggingface/transformers#50902](https://github.com/huggingface/transformers/issues/50902)). The default vLLM image is unaffected; if you run a newer vLLM image yourself, install `transformers==5.17.0` in it. Backend settings, attaching to a running server, MLX, and building GGUF or MLX weights: [docs/backends.md](docs/backends.md).

## Usage

Surya 2.5 runs layout, OCR and table recognition through a single VLM.

### Installation

```shell
pip install surya-ocr
```

Install an inference backend as described in the [Quickstart](#quickstart). Every setting in `surya/settings.py` can be overridden with an environment variable (for example `SURYA_INFERENCE_BACKEND=vllm`).

To develop Surya, install it from source with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/datalab-to/surya.git
cd surya
uv sync --group dev      # runtime and dev dependencies
uv run surya_ocr ...     # or `source .venv/bin/activate`
```

Upgrading from Surya v1? See [docs/upgrading-from-v1.md](docs/upgrading-from-v1.md).

### CLI

Each command takes `DATA_PATH`, an image, a PDF, or a folder of images and PDFs, and writes a `results.json` file (described under [Output](#output)). Options every command takes:

- `--images` saves images of the pages with the detected blocks, layout boxes or cropped tables (optional)
- `--output_dir` specifies the directory to save results to instead of the default
- `--page_range` specifies the page range to process in the PDF, specified as a single number, a comma separated list, a range, or comma separated ranges - example: `0,5-10,20`.
- `--stdout` writes the JSON result directly to stdout instead of saving to a directory (ideal for AI agents and shell pipelines)
- `--recursive` / `-r` recursively searches subdirectories when `DATA_PATH` is a folder
- `--keep_server` leaves the inference server running after the command exits so later commands reuse it (see [Server lifecycle](#server-lifecycle---keep_server))
- `--skill` prints the bundled Surya AI agent skill (`SKILL.md`) to stdout; `--install_skill [DIR]` installs it into `.agents/skills/surya/SKILL.md`.

**OCR (text recognition).** Detected blocks, labels, bboxes and HTML content:

```shell
surya_ocr DATA_PATH
```

- `--block_mode` runs layout detection first and then OCRs each detected block crop individually (default is single-call full-page OCR)

**Layout and reading order.** Detected layout boxes in reading order:

```shell
surya_layout DATA_PATH
```

**Table recognition.** Each detected table as HTML (with `colspan` / `rowspan` for merged cells). For full document conversion to Markdown, JSON, HTML, or RAG chunks, check out [Marker](https://github.com/datalab-to/marker).

```shell
surya_table DATA_PATH
```

- `--skip_table_detection` tells table recognition not to detect tables first. Use this if your image is already cropped to a table.

**Math.** Surya 2.5 handles math inline as part of OCR: recognized equations come back inside `<math>...</math>` tags in the same HTML output as surrounding prose, in KaTeX-compatible LaTeX. No separate LaTeX OCR pass is needed.

#### Server lifecycle (`--keep_server`)

By default each CLI command spawns the VLM server on startup and shuts it down on
exit — so running several commands in a row pays the startup (and, on GPU, the
model-load) cost every time. Pass `--keep_server` to leave the server running
so later commands attach to it instead of re-spawning:

```shell
surya_ocr    DATA_PATH --keep_server   # spawns the server and leaves it up
surya_layout DATA_PATH                 # attaches to the running server
surya_table  DATA_PATH                 # ...and so on, no re-spawn
```

`--keep_server` works on every command. Stop the server when you're done
(`docker stop` / `podman stop` the `surya-vllm-*` container, or kill the `llama-server`
process), or set `SURYA_INFERENCE_KEEP_ALIVE=1` to make keep-alive the default.

#### Interactive app

`surya_gui` launches a self-contained interactive web viewer in your browser (with zero extra dependencies) where you can drop PDFs or images and inspect layout boxes, reading order, KaTeX-rendered math, HTML tables, and JSON page by page across all Surya modes (`Full-Page OCR`, `Block OCR`, `Layout`, and `Table Rec`):

```shell
surya_gui --port 8000
```

#### Performance tips

- Throughput is governed by the inference backend. With `vllm`, raise `--max-num-seqs` / `--max-num-batched-tokens` (or `SURYA_INFERENCE_PARALLEL` on the client side) to keep more pages in flight. With `llama.cpp`, set `SURYA_INFERENCE_PARALLEL` to match `--parallel` on `llama-server`.
- DPI can also impact throughput significantly - you can adjust `IMAGE_DPI_HIGHRES` to make the right throughput/accuracy tradeoff for your use case. Try going from 192 to 96 for improved throughput.
- MTP can also impact latency/throughput. It is turned on automatically only when the checkpoint config declares an MTP head; set `VLLM_ENABLE_MTP=true|false` to override, and `VLLM_MTP_TOKENS` to change the draft length.
- `VLLM_MAMBA_SSM_CACHE_DTYPE=float16` keeps the Gated DeltaNet state of the 18 linear-attention layers in FP16 instead of FP32, and `VLLM_PREFIX_CACHING=false` turns off prefix caching (pages are distinct images, so it only adds state bookkeeping). Together they gave +14.8% pages/s on olmOCR-bench on one RTX A6000 with the same score; neither is on by default.
- `VLLM_GPU_TYPE` also accepts the 48 GB cards `a6000`, `a40`, `l40` and `6000ada` (sized like `l40s`).

### From Python

```python
from PIL import Image
from surya import LayoutPredictor, RecognitionPredictor, SuryaInferenceManager

manager = SuryaInferenceManager()
recognition_predictor = RecognitionPredictor(manager)

# Default: full-page OCR. One VLM call per page. Returns one PageOCRResult per
# image: `.blocks` (each with label, html, polygon, bbox, confidence, ...) and
# `.image_bbox` — the same schema as block mode.
image = Image.open(IMAGE_PATH)
predictions = recognition_predictor([image])

# Optional: pass skip_labels=[] to also OCR text inside Figure / Picture / Diagram blocks
predictions_all = recognition_predictor([image], skip_labels=[])

# Block mode: pre-run layout (or pass full_page=False to run layout automatically),
# then per-block OCR. Same return schema as above.
layout = LayoutPredictor(manager)
layouts = layout([image])
predictions = recognition_predictor([image], layouts)
```

Layout and reading order, and table recognition:

```python
from PIL import Image
from surya.inference import SuryaInferenceManager
from surya.layout import LayoutPredictor
from surya.table_rec import TableRecPredictor

manager = SuryaInferenceManager()
layout_predictions = LayoutPredictor(manager)([Image.open(IMAGE_PATH)])
table_predictions = TableRecPredictor(manager)([Image.open(IMAGE_PATH)])
```

### Output

Each command's `results.json` file contains a dict keyed by input filename (no extension).

**`surya_ocr`**: each value is a list of page dicts. Each page dict contains:

- `blocks` - per-block OCR results in reading order
  - `label` - canonicalized layout label (e.g. `Text`, `SectionHeader`, `Table`, `Equation`, `Picture`, `Form`, `PageHeader`, ...). See `surya/layout/label.py:LAYOUT_PRED_RELABEL` for the full canonical-name set.
  - `raw_label` - original label emitted by the model, before canonicalization
  - `reading_order` - 0-indexed position in layout output
  - `html` - block content as HTML (math wrapped in `<math>...</math>`, tables as `<table>...</table>`, etc.). `""` if the block was skipped
  - `polygon` - 4-corner polygon in `[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]` order
  - `bbox` - axis-aligned `[x0, y0, x1, y1]` derived from the polygon
  - `confidence` - mean per-token probability across the block's decode (0-1)
  - `skipped` - true if the block was a visual label (e.g. `Picture`) and not OCR'd
  - `error` - true if the block OCR call failed
- `image_bbox` - `[0, 0, width, height]` for the page image

**`surya_layout`**: each value is a list of page dicts. Each page dict contains:

- `bboxes` - layout boxes in reading order
  - `polygon` - 4-corner polygon `[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]`
  - `bbox` - axis-aligned `[x0, y0, x1, y1]` derived from the polygon
  - `label` - canonicalized label. One of `Caption`, `Footnote`, `Equation`, `ListGroup`, `PageHeader`, `PageFooter`, `Picture`, `SectionHeader`, `Table`, `Text`, `Figure`, `Code`, `Form`, `TableOfContents`, `ChemicalBlock`, `Diagram`, `Bibliography`, `BlankPage`
  - `raw_label` - original label emitted by the model
  - `position` - 0-indexed reading order
  - `count` - model's token estimate for OCR'ing this block (rounded to multiples of 50; used to size the per-block decode budget)
  - `confidence` - mean per-token probability across the layout decode (0-1)
- `image_bbox` - `[0, 0, width, height]`
- `raw` - raw JSON the layout model emitted, for debugging
- `error` - true if the layout call failed

**`surya_table`**: each value is a list of per-table dicts. Each table dict contains:

- `html` - full `<table>...</table>` HTML (including `colspan`, `rowspan`, `<th>`, `<td>`)
- `image_bbox` - the table crop bbox `[0, 0, width, height]`
- `error` - true if the table_rec call failed or hit the token cap
- `raw` - raw model output, for debugging

The `surya-ocr` package decodes the model's raw output into this JSON. For the raw format and how to parse it yourself, see [Serving Surya 2.5 yourself](docs/self-hosting.md#parse-the-output).

## Serving the model yourself

To run the model on your own server without this package, see
[docs/self-hosting.md](docs/self-hosting.md): tested server commands, the exact prompts, sampling
settings and how to parse the output. The weights are on Hugging Face ([`datalab-to/surya-ocr-2.5`](https://huggingface.co/datalab-to/surya-ocr-2.5), and GGUF for llama.cpp in [`datalab-to/surya-ocr-2.5-gguf`](https://huggingface.co/datalab-to/surya-ocr-2.5-gguf)).

## Benchmarks

| | Headline | Text | Tables | Layout |
|---|---:|---:|---:|---:|
| Surya 2 | 83.3 | 81.0 | 74.3 | 94.5 |
| **Surya 2.5** | **85.9** | **83.8** | **78.3** | **95.7** |

[OmniParseBench](https://huggingface.co/datasets/datalab-to/omni_parse_bench), both run through this package at 192 DPI. On [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench), Surya 2.5 scores 83.7 (Surya 2: 82.8). On one H100 it reads 4.5 pages/s at 192 DPI. Full results, the 91-language table, throughput and how to reproduce them: [docs/benchmarks.md](docs/benchmarks.md).

## Troubleshooting

- **Accented characters come back as `�`.** Your server has transformers 5.18 or later. Use the default vLLM image (`v0.25.1`), or install `transformers<5.18` (see [Tested versions](#tested-versions)).
- **The server doesn't start.** For vLLM, check that `docker run --gpus all` works (it needs the NVIDIA Container Toolkit); for llama.cpp, check that `llama-server` is on your `PATH`. The llama.cpp log is in Surya's cache directory (`llamacpp_server.log`).
- **Text is misread or missed.** Render at a higher resolution (`IMAGE_DPI_HIGHRES=192` or `300`); very large images are scaled to fit within 3072 × 2048 pixels. Binarizing or deskewing old or blurry scans can help.
- **Slow on many pages.** Start the server once with `--keep_server`, and raise `SURYA_INFERENCE_PARALLEL` (with llama.cpp, match `--parallel`). Lowering `IMAGE_DPI_HIGHRES` from 192 to 96 reads about 1.4 times as many pages per second (6.2 against 4.5 on an H100), at some cost in accuracy.
- **Photos or natural scenes.** Surya is built for documents; results on photos aren't a goal. For hard documents (handwriting, complex tables, math) or large volumes, the hosted [Datalab API](https://www.datalab.to/?utm_source=gh-surya&utm_medium=readme) uses Chandra and other models, with no infrastructure to manage.

Something else? Ask in the [Slack community](https://www.datalab.to/community?utm_source=gh-surya&utm_medium=readme) or open a [GitHub issue](https://github.com/datalab-to/surya/issues).

## License

| Part | Where it comes from | License |
|---|---|---|
| Code (this repository, the `surya-ocr` package) | GitHub, PyPI | [Apache 2.0](LICENSE) |
| Model weights | [Hugging Face](https://huggingface.co/datalab-to/surya-ocr-2.5) | Modified OpenRAIL-M: [MODEL_LICENSE](MODEL_LICENSE) |

## Commercial usage

<!-- Keep these license terms in step with the License section of MODEL_CARD.md. -->

The code is Apache 2.0. The model weights use a modified OpenRAIL-M license: free for research,
personal use, and startups under $5M in funding or revenue, and not for use that competes with the
Datalab API. To remove the OpenRAIL license requirements, or for broader commercial licensing,
see our [pricing page](https://www.datalab.to/pricing?utm_source=gh-surya&utm_medium=readme).

## Citation

If you use Surya in your work or research, please cite:

```bibtex
@misc{paruchuri2025surya,
  author       = {Vikas Paruchuri and Datalab Team},
  title        = {Surya: A lightweight document OCR and analysis toolkit},
  year         = {2025},
  howpublished = {\url{https://github.com/datalab-to/surya}},
  note         = {GitHub repository},
}
```

## Community

Join the [Datalab Slack community](https://www.datalab.to/community?utm_source=gh-surya&utm_medium=readme) to ask questions, share what you're building and hear about new releases. Report bugs and request features in [GitHub issues](https://github.com/datalab-to/surya/issues). For help fine-tuning Surya on your own data, or to use our managed training stack, email hi@datalab.to.

## Credits

Surya is a vision-language model built on the Qwen3.5 architecture (~690M parameters), trained on diverse document images to write either a layout JSON or full-page or per-block HTML, depending on the prompt. Surya is named for the [Hindu sun god](https://en.wikipedia.org/wiki/Surya), who has universal vision.

This work builds on open source AI work: [Qwen3.5](https://huggingface.co/Qwen) from Alibaba, [vLLM](https://github.com/vllm-project/vllm) and [llama.cpp](https://github.com/ggml-org/llama.cpp) for inference, and [transformers](https://github.com/huggingface/transformers) from Hugging Face. Thank you to everyone who makes open source AI possible.
