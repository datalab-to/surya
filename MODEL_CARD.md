---
license: other
license_name: datalab-openrail-m
license_link: LICENSE
library_name: transformers
pipeline_tag: image-text-to-text
language: [ar, bn, zh, en, fr, de, hi, it, ja, ko, fa, pt, ru, es, vi]
tags: [ocr, pdf, layout, document-parsing, tables, multilingual]
---

<!--
  The model card of https://huggingface.co/datalab-to/surya-ocr-2.5. Its source is MODEL_CARD.md in
  https://github.com/datalab-to/surya; edit it there. The "Model card" workflow uploads it as README.md.
-->

<p align="center">
  <img src="static/datalab-logo.png" alt="Datalab Logo" width="150"/>
</p>
<h1 align="center">Surya 2.5</h1>
<p align="center">
  <a href="https://github.com/datalab-to/surya"><img src="https://img.shields.io/badge/GitHub-surya-black?logo=github" alt="GitHub"></a>
  <a href="https://pypi.org/project/surya-ocr/"><img src="https://img.shields.io/pypi/v/surya-ocr" alt="PyPI"></a>
  <a href="https://www.datalab.to/pricing?utm_source=hf-surya-ocr-2.5&utm_medium=model-card"><img src="https://img.shields.io/badge/Model%20License-OpenRAIL--M-blue.svg" alt="Model License"></a>
  <a href="https://www.datalab.to/community?utm_source=hf-surya-ocr-2.5&utm_medium=model-card"><img src="https://img.shields.io/badge/Slack-Join%20the%20community-4A154B?logo=slack&logoColor=white" alt="Slack"></a>
</p>

Surya 2.5 is a 689M-parameter vision-language model for document OCR and layout. One model reads a
page and returns every block with its type, position and content, in reading order: text and
headings, tables as HTML with merged cells, equations as LaTeX, captions, and page headers and
footers, in 90+ languages.

<img src="static/images/opb_size_chart.png" width="700"/>

## Intended use

- **For:** scanned and digital documents: PDF pages, forms, papers, books, newspapers, handwriting,
  tables and math.
- **Not for:** photos and natural scenes. For the hardest documents or large volumes, use the hosted
  [Datalab API](https://www.datalab.to/?utm_source=hf-surya-ocr-2.5&utm_medium=model-card).

## Quickstart

The [`surya-ocr`](https://github.com/datalab-to/surya) package starts an inference server, sends the
pages and parses the output for you:

```shell
pip install surya-ocr
surya_ocr page.png        # writes results.json with every block's label, position and HTML
```

```python
from PIL import Image
from surya import RecognitionPredictor, SuryaInferenceManager

manager = SuryaInferenceManager()   # starts vLLM (NVIDIA GPU) or llama.cpp (CPU, Apple Silicon)
page = RecognitionPredictor(manager)([Image.open("page.png")])[0]
for block in page.blocks:
    print(block.label, block.bbox, block.html)
```

## Serving the model without the package

Any OpenAI-compatible server works. With vLLM:

```bash
docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/root/.cache/huggingface -p 8000:8000 \
  vllm/vllm-openai:v0.25.1 --model datalab-to/surya-ocr-2.5 --dtype bfloat16 --max-model-len 24576 \
  --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 6291456}'
```

Send one user message with the page image, then the prompt, and sample greedily
(`temperature=0`, `top_p=0.1`). Use these prompts exactly; the model was trained on them:

| Task | Prompt | Max tokens |
|---|---|---:|
| Full-page OCR | `OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000).` | 12,288 |
| Layout and reading order | `Output the layout of this image as JSON. Each entry is a dict with "label", "bbox", and "count" fields. Bbox is x0 y0 x1 y1, normalized 0-1000.` | 3,072 |
| One block | `OCR this block image to HTML.` | up to 8,192 |

Full-page output is compact: each block starts with special tokens for its label and coordinates
(normalized to 0–1000), then its HTML. Tables leave out closing tags and mark merged cells as
parent/ghost spans. `surya-ocr` has parsers for all of it (`surya.inference.parsers`), and needs no ML
dependencies.

The full guide, with llama.cpp and MLX commands, image sizes, structured layout output and parsing:
[Serving Surya 2.5 yourself](https://github.com/datalab-to/surya/blob/master/docs/self-hosting.md).
GGUF weights (bf16 and Q8_0) are in
[`datalab-to/surya-ocr-2.5-gguf`](https://huggingface.co/datalab-to/surya-ocr-2.5-gguf).

## Tested versions

<!-- The same table as the README's. Update both in the release PR that changes them. -->

| Backend | Tested version |
|---|---|
| vLLM | `vllm/vllm-openai:v0.25.1` |
| llama.cpp | `b9037` (run `llama-server` with `--special`) |
| MLX (experimental) | `mlx-vlm==0.7.10` with `transformers<5.18` |

transformers 5.18 and later load the tokenizer incorrectly, so accented characters come back as `�`
([huggingface/transformers#50902](https://github.com/huggingface/transformers/issues/50902)). On a
vLLM image newer than v0.25.1, install `transformers==5.17.0`.

## Benchmarks

| | Headline | Text | Tables | Layout |
|---|---:|---:|---:|---:|
| Surya 2 | 83.3 | 81.0 | 74.3 | 94.5 |
| **Surya 2.5** | **85.9** | **83.8** | **78.3** | **95.7** |

[OmniParseBench](https://huggingface.co/datasets/datalab-to/omni_parse_bench), both models at 192 DPI;
85.9 is the highest score of the open models under 1B parameters we have scored. On
[olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench), Surya 2.5 scores 83.7
(Surya 2: 82.8). It reads 4.5 pages/s on one H100 at 192 DPI, and scores 74.9% on an internal benchmark
of 91 languages ([full table](static/docs/multilingual.md)). The Hub's evaluation results for this
model are read from the dataset's published per-test results (omni-parse-bench 1.10.6): headline
85.96, text 83.74, tables 78.35, layout 95.8. Full results, throughput and how to
reproduce them: [benchmarks](https://github.com/datalab-to/surya/blob/master/docs/benchmarks.md).

## Model details

- **Architecture:** Qwen3.5 vision-language architecture, about 690M parameters, with a
  character-level tokenizer of its own.
- **Training:** diverse document images, to write either a layout JSON or full-page or per-block
  HTML, depending on the prompt.
- **Fine-tuning:** for help fine-tuning Surya on your own data, or to use our managed training stack,
  email hi@datalab.to.

## License

<!-- Keep these license terms in step with the Commercial usage section of the README. -->

The model weights use a modified OpenRAIL-M license ([LICENSE](LICENSE)): free for research,
personal use, and startups under $5M in funding or revenue, and not for use that competes with the
Datalab API. For broader commercial licensing, see our
[pricing page](https://www.datalab.to/pricing?utm_source=hf-surya-ocr-2.5&utm_medium=model-card).
The `surya-ocr` code is Apache 2.0.

## Citation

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

Join the [Datalab Slack community](https://www.datalab.to/community?utm_source=hf-surya-ocr-2.5&utm_medium=model-card)
for questions and release news. Report bugs in
[GitHub issues](https://github.com/datalab-to/surya/issues).
