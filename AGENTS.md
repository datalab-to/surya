# surya

Surya is a document OCR, layout and table recognition model, and the lightweight Python client that
runs it through a vLLM, llama.cpp or MLX server. Published to PyPI as `surya-ocr`. User
documentation: [README.md](README.md) and [docs/](docs/).

## Layout

| Path | What it is |
| --- | --- |
| `surya/` | The library: predictors, settings (`surya/settings.py`) and input loading |
| `surya/inference/` | Server management, prompts, request client and output parsers |
| `surya/inference/backends/` | The vLLM, llama.cpp and MLX backends |
| `surya/scripts/` | The CLI entry points (`surya_ocr`, `surya_layout`, `surya_table`, `surya_gui`) and the GGUF and MLX build scripts |
| `surya/skills/SKILL.md` | The agent skill shipped with the package |
| `tests/` | Unit tests; the tests that need the model skip when no vLLM or llama.cpp server can start |
| `docs/` | Benchmarks, backends, self-hosting and the v1 upgrade guide |
| `MODEL_CARD.md` | The Hugging Face card for `datalab-to/surya-ocr-2.5` |

## Setup and checks

```bash
uv sync --frozen --group dev                 # what CI installs
uv run pytest                                # what CI runs on every PR
uv run pre-commit run --files <changed files>   # ruff lint and format
```

Run the pre-commit hooks on the files you changed only: older files aren't all ruff-formatted, and
reformatting them doesn't belong in your PR. With `llama-server` (llama.cpp) on your `PATH`, or
Docker and an NVIDIA GPU, `uv run pytest` also runs the tests that need the model; without one,
they skip.

GPU tests run `uv run pytest` and the CLI commands on a T4 runner. On pull requests they run only
from `gpu.yml` on master: a branch in this repo starts them automatically, and a maintainer starts
them for a fork's pull request after reviewing it.

## Rules

- Follow the [org guide](https://github.com/datalab-to/.github/blob/main/CONTRIBUTING.md).
  Write PR descriptions with the headings in the PR template.
- Title PRs as Conventional Commits, `<type>(<scope>): <description>`; the guide lists the types.
  Add a scope naming the part of the repo you changed, usually a package or top-level folder
  (`fix(cli): ...`); leave it out only when no single part fits. PRs are squash-merged, so the
  title becomes the commit message.
- Keep each PR to one change. Match the patterns and tests near the code you change, and don't
  reformat unrelated files.
- Run the smallest relevant checks first, and say in the PR which checks you didn't run and why.
- Don't bump the version or edit `CHANGELOG.md` unless a maintainer asks: merging a version bump
  publishes to PyPI. When asked, load the `release` skill.
- When you change a CLI flag, Python API or output format, update `surya/skills/SKILL.md` and
  the README to match.
- Don't commit model weights, API keys, or sample documents you don't have the rights to share.
- `MODEL_CARD.md` is the source of the Hugging Face card. Edit it there, never on the Hub; a
  maintainer uploads it with the "Model card" workflow. When you change a tested version (a bound
  in `pyproject.toml`, a server image or build), update the Tested versions tables in the README,
  `MODEL_CARD.md` and `docs/self-hosting.md` in the same PR.
- Take prompts, image sizes and sampling settings from the package's code, never from the Hub's
  generated "Use this model" snippets.
- Keep `transformers<5.18` in the `build` extra and in the MLX backend's check
  (`surya/inference/backends/mlx.py`) until a transformers release includes
  huggingface/transformers#50971; see the comment in `pyproject.toml`.
- When you add or change a backend setting in `surya/settings.py`, update the settings table in
  `docs/backends.md`.
- Contributors sign the [contributor agreement](CLA.md) by replying to the CLA bot's comment on
  their pull request.

## Skills

Skills live in `.agents/skills/`; `.claude/skills` is a link to the same folder.

- `surya`: how to use the package. A link to the `surya/skills/` folder, the skill the package
  ships.
- `release`: bump the version and write the changelog section.
