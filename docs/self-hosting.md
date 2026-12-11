# Serving Surya 2.5 yourself

The `surya-ocr` package starts and talks to an inference server for you. This page is for running
the model without it: your own vLLM, llama.cpp or MLX server, called from your own code. Everything
here matches what `surya-ocr` sends; the source is `surya/inference/` in this repo.

Weights: [`datalab-to/surya-ocr-2.5`](https://huggingface.co/datalab-to/surya-ocr-2.5) (safetensors,
for vLLM) and [`datalab-to/surya-ocr-2.5-gguf`](https://huggingface.co/datalab-to/surya-ocr-2.5-gguf)
(bf16 and Q8_0 GGUF plus the vision projector, for llama.cpp).

## Tested versions

| Backend | Tested version | Notes |
|---|---|---|
| vLLM | `vllm/vllm-openai:v0.25.1` | Newer images ship transformers 5.18 or later, which loads the tokenizer incorrectly ([huggingface/transformers#50902](https://github.com/huggingface/transformers/issues/50902)); on a newer image, install `transformers==5.17.0`. |
| llama.cpp | `b9037` | The build behind the Apple Silicon numbers in [benchmarks](benchmarks.md#apple-silicon-llamacpp--metal). |
| MLX | `mlx-vlm==0.7.10` with `transformers<5.18` | Experimental. Build the MLX weights with `surya/scripts/build_mlx.py`. |

## Start a server

### vLLM (NVIDIA GPU)

```bash
docker run --rm --gpus all --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 \
  vllm/vllm-openai:v0.25.1 \
  --model datalab-to/surya-ocr-2.5 \
  --served-model-name datalab-to/surya-ocr-2.5 \
  --dtype bfloat16 \
  --max-model-len 24576 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 6291456}'
```

`--max-model-len` must hold the largest image (about 8,000 tokens), the prompt and the output budget
(12,288 tokens for a full page). Raise `--max-num-seqs` and `--max-num-batched-tokens` for more
throughput. Surya 2.5 has no MTP head, so don't pass `--speculative-config`.

### llama.cpp (CPU, Apple Silicon, CUDA)

```bash
hf download datalab-to/surya-ocr-2.5-gguf surya-2.5.gguf surya-2.5-mmproj.gguf --local-dir surya-gguf

llama-server \
  -m surya-gguf/surya-2.5.gguf \
  --mmproj surya-gguf/surya-2.5-mmproj.gguf \
  -ngl 99 --port 8000 \
  --parallel 8 --ctx-size 98304 \
  --alias datalab-to/surya-ocr-2.5 \
  --jinja --special
```

`--special` is required: the block labels and coordinates are special tokens, and without it
llama-server drops them from the text. Give each parallel slot 12,288 tokens of context
(`--ctx-size` = `--parallel` × 12288). `surya-2.5-Q8_0.gguf` is about as accurate and uses less memory.

### MLX (Apple Silicon)

```bash
pip install mlx-vlm==0.7.10 "transformers<5.18"
python -m mlx_vlm.server --model /path/to/surya-mlx --port 8000
```

## Send a request

All three servers take OpenAI-compatible chat requests: one user message with the page image first,
then the prompt.

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
image_b64 = base64.b64encode(open("page.png", "rb").read()).decode()

response = client.chat.completions.create(
    model="datalab-to/surya-ocr-2.5",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            {"type": "text", "text": "OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000)."},
        ],
    }],
    max_tokens=12288,
    temperature=0.0,
    top_p=0.1,
)
raw = response.choices[0].message.content
```

### Prompts

Use these strings exactly, as the package sends them. The model was trained on them, and other
wording gives worse output.

| Task | Prompt | Max tokens |
|---|---|---:|
| Full-page OCR | `OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000).` | 12,288 |
| Layout and reading order | `Output the layout of this image as JSON. Each entry is a dict with "label", "bbox", and "count" fields. Bbox is x0 y0 x1 y1, normalized 0-1000.` | 3,072 |
| One block (a crop from the layout) | `OCR this block image to HTML.` | the layout's `count` for the block, up to 8,192 |

### Images and sampling

- **Resolution:** render PDF pages at 192 DPI for OCR and 96 DPI for layout. Images are scaled to
  fit within 3072 × 2048 pixels, in multiples of 28 (`surya/inference/util.py:scale_to_fit`).
- **Sampling:** greedy (`temperature=0`, `top_p=0.1`). On a truncated or failed page, `surya-ocr`
  retries with the temperature raised by 0.2 each time, up to 0.8.
- **Layout:** constrain the output with `response_format` set to the JSON schema in
  `surya/inference/prompts.py` (`LAYOUT_JSON_SCHEMA`), so the model can't return malformed JSON.
  vLLM and llama.cpp both support it.

## Parse the output

Coordinates are normalized to 0–1000; multiply by the image width or height and divide by 1000 to get
pixels.

**Full-page OCR** returns one block after another, each a header of special tokens followed by its HTML:

```
<|Text|><|120|><|87|><|881|><|255|><p>...</p><|Table|><|96|><|300|><|904|><|612|><table>...
```

The header is the label and `x0 y0 x1 y1`. To keep pages short, tables leave out closing tags and
mark merged cells as `data-kind="parent"` / `"ghost"` spans with `data-cs` / `data-rs`. With
llama-server `--special`, the end token `<|im_end|>` is also at the end of the text; remove it before
parsing (the parsers below keep it in the last block).

Decoding this by hand is easy to get wrong. Install `surya-ocr` (it has no ML dependencies) and use its
parsers:

```python
from surya.inference.parsers import parse_full_page_html, parse_layout, clean_block_html

blocks = parse_full_page_html(raw)       # full-page OCR: label, bbox and clean HTML per block
layout = parse_layout(raw_layout)        # layout: label, bbox and token count per block
html = clean_block_html(raw_block)       # one block: clean HTML, merged cells as colspan / rowspan
```

`surya.inference.compact.decode` alone restores the block divs but doesn't convert the merged-cell
spans; use the functions above.

**Layout** returns a JSON array in reading order:

```json
[{"label": "Section-Header", "bbox": "102 64 590 98", "count": 50}, {"label": "Text", "bbox": "102 110 898 402", "count": 450}]
```

`count` is the model's estimate of the tokens needed to OCR that block, rounded to multiples of 50.
Labels: `Caption`, `Footnote`, `Equation-Block`, `List-Group`, `Page-Header`, `Page-Footer`, `Image`,
`Section-Header`, `Table`, `Text`, `Complex-Block`, `Code-Block`, `Form`, `Table-Of-Contents`,
`Figure`, `Chemical-Block`, `Diagram`, `Bibliography`, `Blank-Page`. `surya-ocr` skips OCR for
`Figure`, `Image`, `Diagram` and `Blank-Page`.

Math comes back inside `<math>...</math>` as KaTeX-compatible LaTeX, in the same HTML as the text
around it.
