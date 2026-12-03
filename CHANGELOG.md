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
