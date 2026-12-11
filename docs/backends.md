# Inference backends

Layout, OCR and table recognition share one VLM, served by `vllm` (NVIDIA GPU), `llama.cpp` (CPU,
Apple Silicon) or `mlx_vlm` (Apple Silicon). `SuryaInferenceManager` starts one for you; you can also
point it at a server that's already running:

```bash
# Attach to an existing vllm or llama-server
export SURYA_INFERENCE_BACKEND=vllm
export SURYA_INFERENCE_URL=http://localhost:8000/v1
export SURYA_INFERENCE_API_KEY=your-api-key   # optional
```

| Setting                           | Default                           | Notes                                                  |
|-----------------------------------|-----------------------------------|--------------------------------------------------------|
| `SURYA_INFERENCE_BACKEND`         | auto (vllm if NVIDIA, else llamacpp) | `vllm` \| `llamacpp` \| `mlx` \| unset (auto)         |
| `SURYA_INFERENCE_URL`             | (auto-spawn)                      | Attach to a running OpenAI-compatible server          |
| `SURYA_INFERENCE_API_KEY`         | `"EMPTY"` (or `VLLM_API_KEY`)     | API key for authenticated OpenAI-compatible servers   |
| `SURYA_CONTAINER_RUNTIME`         | auto (`docker` then `podman`)     | Container runtime used to launch `vllm/vllm-openai`   |
| `SURYA_INFERENCE_PARALLEL`        | auto (GPU-scaled for vllm, 8 for llamacpp) | Client-side concurrency to the backend      |
| `SURYA_INFERENCE_KEEP_ALIVE`      | false                             | Leave the spawned server up after exit (cf. `--keep_server`) |
| `SURYA_GUIDED_LAYOUT`             | true                              | JSON-schema-constrained layout decode                 |
| `VLLM_MAX_MODEL_LEN`              | 24576                             | Must hold the largest image (~8k tokens) + prompt + `SURYA_MAX_TOKENS_FULL_PAGE` (12288) |
| `VLLM_ENABLE_MTP`                 | auto                              | Auto = on only if the checkpoint config declares an MTP head |
| `SURYA_MLX_MODEL`                 | (none)                            | MLX checkpoint (local dir or HF repo) for `SURYA_INFERENCE_BACKEND=mlx` |
| `SURYA_STOP_STRINGS`              | (none)                            | Comma-separated stop strings sent with every request  |
| `SURYA_STOP_TOKEN_IDS`            | (none)                            | Comma-separated stop token ids (vllm only; ignored by llama.cpp) |
| `LLAMA_CPP_SPECIAL`               | true                              | Pass `--special` to llama-server so block labels and coordinates (special tokens in Surya 2.5 output) are returned in the text |

## MLX backend (Apple Silicon)

```bash
pip install mlx-vlm==0.7.10 "transformers<5.18"   # tested versions; experimental backend
export SURYA_INFERENCE_BACKEND=mlx
export SURYA_MLX_MODEL=/path/to/surya-mlx-int8     # or an HF repo with MLX weights
surya_ocr page.png
```

The manager spawns `mlx_vlm.server` for that checkpoint (or attaches to one at `SURYA_INFERENCE_URL`) and uses the same OpenAI-compatible client as the other backends. Auto-detection still picks vllm / llama.cpp; MLX is opt-in.

## Building GGUF and MLX models for a checkpoint

```bash
pip install "surya-ocr[build]"

# llama.cpp (Metal / CPU / CUDA): writes <name>.gguf and <name>-mmproj.gguf
python -m surya.scripts.build_gguf --checkpoint <repo-or-dir> --out-dir ./gguf-build --name <name> --outtype bf16

# MLX (Apple Silicon), optionally quantized (needs `pip install mlx-vlm==0.7.10 "transformers<5.18"`)
python surya/scripts/build_mlx.py --checkpoint <repo-or-dir> --out-dir ./mlx-build --q-bits 8
```

Both scripts repair things the stock converters get wrong for the character-level vocabulary: the GGUF script registers the checkpoint's pre-tokenizer hash and, when the Hugging Face tokenizer spells `<|im_end|>` in prompts (Surya 2.5), renames the token's text so llama.cpp tokenizes the prompt the same way; the MLX script restores the original tokenizer files and the end-token id after conversion.

To run the model without `surya-ocr` at all, see [Serving Surya 2.5 yourself](self-hosting.md).
