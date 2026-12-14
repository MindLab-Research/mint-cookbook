# mint-render

Chat renderers for MinT training. The package turns a message list into tokens and a loss mask. The core is independent of `tinker-cookbook`; the `tinker` extra supplies the Inkling adapter.

Registered names:

- `MindLab/qwen35`
- `MindLab/qwen38`
- `MindLab/qwen38_disable_thinking`
- `MindLab/glm52` (legacy alias: `MindLab/glm52_high_reasoning`)
- `MindLab/glm53`
- `MindLab/glm52_disable_thinking`
- `MindLab/glm53_flash`
- `MindLab/deepseek_v4_1_flash`
- `MindLab/deepseek_v4_1_flash_disable_thinking`
- `deepseekv4_1_preserve_thinking`

Built-in vendored parent names also accepted by `get_renderer`: `qwen3_5`, `qwen3_5_disable_thinking`.

`import mint_render` registers those names. `get_renderer`, `get_tokenizer`, `get_image_processor`, and `conversation_to_datum` are exported at the top level. Chunk and Datum types come from `tinker`.

The behavior contract is [CONTRACT.md](CONTRACT.md), carried over from mindlab-toolkit. Qwen's parent renderer additionally matches the official Qwen3.5 chat template on trimmed message text and trimmed reasoning (`content|trim` and `reasoning_content|trim`), consecutive tool responses in one user block, and a blank line before `<tool_call>` only when the message still has visible text. An assistant turn with no reasoning and `supervise_reasoning=False` keeps the whole empty `<think>\n\n</think>\n\n` block out of the loss. `MindLab/qwen38` adds the Qwen3.8 effort sentence, drops an empty system message, and writes tool arguments as JSON `true` / `null`.

Files under `src/mint_render/base.py`, `qwen3.py`, `qwen3_5.py`, `exceptions.py`, `tokenizer.py`, `image.py`, and `supervised.py` are adapted from tinker-cookbook 0.4.1 (Apache-2.0). See [VENDOR_LICENSE](VENDOR_LICENSE).

Video frame extraction for `MindLab/glm53_flash` is the `video` extra (`av`). Text rendering does not need it.

## Model API shared by managed training and preview

Install `mint-render[tinker] @ git+https://github.com/MindLab-Research/mint-cookbook.git@<commit>#subdirectory=render`. The distribution is `mint-render`; the Python import is `mint_render`.

```python
from mint_render import resolve_model, load_model_tokenizer, get_model_renderer
from mint_render.training import build_datum
from mint_render.preview import RenderOptions, render_row

model = resolve_model(render_alias)
tokenizer = load_model_tokenizer(render_alias)
renderer = get_model_renderer(render_alias, tokenizer, train_on_cot=True)
preview = render_row(row, RenderOptions(render_alias))
```

`models.py` owns render names, aliases, tokenizer bindings and renderer construction. It does not decide whether a training or inference engine serves that model. Numeric context suffixes reuse a known model binding; unknown snapshots are rejected. `training.py` owns message/media normalization, tools, reasoning and loss masks; `preview.py` adds token segments from the same renderer and Datum rules. Consumers pass aliases and options without maintaining a model list. `supported_models()` lists previewable bindings.

Run `python -m mint_render.assets --model <render-alias> --output <directory>` to prepare the selected tokenizer, or omit `--model` to prepare all bindings. HF assets are pinned by revision and SHA256 in the package's `tokenizers.lock.json`; set `MF_TOKENIZER_ROOT` to that directory. Only tokenizer files are downloaded, never model weights or Python code.

The platform owns per-model installation URLs. Empty/latest means official main, resolved to a commit before dispatch. Explicit Git or HTTPS artifact sources take precedence; retries retain the frozen source. Managed training installs before importing algorithm modules, with core SDK and tensor versions constrained by its image. Incompatible core dependency changes still require a runtime image upgrade.

## CI integration

The render workflow checks tests and builds the wheel. After render changes reach main it dispatches `mindverse-ltd/mint-recursive-service`'s `ci.yml` on alpha with the exact cookbook SHA. That repository pins and locks the dependency, preserves a tagged source snapshot, checks/builds the utility, then updates its alpha module through the existing deployment API.

One-time setup: maintainers must set `COOKBOOK_DEPLOY_TOKEN` here with Actions write permission on the private target repository. There, configure `UTILITY_DEPLOY_TARGET_ALPHA` (deployment target ID) and optionally `UTILITY_ALPHA_MODULE_NAME`; existing `GCP_SA_KEY` and `DEPLOYMENT_CALLBACK_TOKEN` are reused. No production update is dispatched by this workflow.

Validate with `uv sync --locked --extra test --extra tinker`, `uv run --frozen --extra test --extra tinker pytest -q`, and `uv build --wheel` from `render/`.
