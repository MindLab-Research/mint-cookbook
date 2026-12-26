# mint-render

Chat renderers for MinT training. The package turns a message list into tokens and a loss mask. The core is independent of `tinker-cookbook`. Only the older Inkling Small adapter requires the `tinker` extra.

Registered names:

- `muse_glimmer` (Muse Glimmer 30B text SFT and preview)
- `kimi_k3` (moonshotai/Kimi-K3 text SFT and preview)
- `inkling2` (thinkingmachines/Inkling-2-Small text SFT and preview)
- `MindLab/qwen35`
- `MindLab/qwen38`
- `MindLab/qwen38_disable_thinking`
- `MindLab/qwen4`
- `MindLab/qwen4_disable_thinking`
- `MindLab/glm52` (legacy alias: `MindLab/glm52_high_reasoning`)
- `MindLab/glm53`
- `MindLab/glm52_disable_thinking`
- `MindLab/glm53_flash`
- `MindLab/deepseek_v4_1_flash`
- `MindLab/deepseek_v4_1_flash_disable_thinking`
- `deepseekv4_1_preserve_thinking`

Built-in vendored parent names also accepted by `get_renderer`: `qwen3_5`, `qwen3_5_disable_thinking`.

`import mint_render` registers those names. `get_renderer`, `get_tokenizer`, `get_image_processor`, and `conversation_to_datum` are exported at the top level. Chunk and Datum types come from `tinker`.

The behavior contract is [CONTRACT.md](CONTRACT.md). Qwen's parent renderer additionally matches the official Qwen3.5 chat template on trimmed message text and trimmed reasoning (`content|trim` and `reasoning_content|trim`), consecutive tool responses in one user block, and a blank line before `<tool_call>` only when the message still has visible text. An assistant turn with no reasoning and `supervise_reasoning=False` keeps the whole empty `<think>\n\n</think>\n\n` block out of the loss. `MindLab/qwen38` adds the Qwen3.8 effort sentence, drops an empty system message, and writes tool arguments as JSON `true` / `null`. `MindLab/qwen4` tokenizes each segment on its own: protocol tokens may be special, message text may not. The effort sentence is its own system turn (`high` by default; `off` still writes the sentence). Think blocks have no padding newlines, and tool results stay on a `tool` role. An image is `<|vision_start|>`, an `ImageChunk`, and `<|vision_end|>`. Video and audio stay on the official placeholder tokens; a video with `video_grid_thw` expands in token space and keeps the outer vision delimiters.

Files under `src/mint_render/base.py`, `qwen3.py`, `qwen3_5.py`, `exceptions.py`, `tokenizer.py`, `image.py`, and `supervised.py` are adapted from tinker-cookbook 0.4.1 (Apache-2.0). See [VENDOR_LICENSE](VENDOR_LICENSE).

Video frame extraction for `MindLab/glm53_flash` is the `video` extra (`av`). Text rendering does not need it.

## Model API

Use a render name to load the tokenizer and chat template. The optional `tinker` extra provides the `tml_v0` renderer.

```python
from mint_render import get_model_renderer, load_model_tokenizer, resolve_model

name = "Qwen/Qwen3.8-27B"
tokenizer = load_model_tokenizer(name)
renderer = get_model_renderer(name, tokenizer)
messages = resolve_model(name).adapt_messages([
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi"},
])
```

`adapt_messages` translates reasoning fields into the selected renderer's format without modifying the input. Numeric context suffixes reuse a known binding. Unknown snapshots raise `RendererError`.

Use `Qwen/Qwen4-35B-A3B` to select `MindLab/qwen4`. The bundled tokenizer reads the pinned `tiktoken.model` and JSON configuration locally. The renderer encodes protocol markers separately from literal message text.

Use the checkpoint names `moonshotai/Kimi-K3` and `thinkingmachines/Inkling-2-Small` for text SFT and preview. The platform resolves provider IDs before calling the renderer. Run `tests/test_text_sft.py` with the locked assets to check token IDs and supervised spans against the reference fixtures. Media and serving tool-call parsing are outside the scope of these two adapters.

Run `python -m mint_render.assets --model <render-alias> --output <directory>` to prepare the selected tokenizer, or omit `--model` to prepare all bindings. HF assets are pinned by revision and SHA256 in the package's `tokenizers.lock.json`; set `MF_TOKENIZER_ROOT` to that directory. Only tokenizer files are downloaded, never model weights or Python code.

## Supervised preview

```python
from mint_render import TrainOnWhat, render_preview

preview = render_preview(messages, renderer, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES)
print(preview.segments, preview.total_tokens, preview.supervised_tokens)
```

The preview records message boundaries during supervised rendering and takes loss weights from the training datum. Each segment provides `kind`, `text`, `tokens`, `loss`, and `message_index`. Use `original_messages` to keep source indices when adding a tool prefix. Template-only turns have a null index. Pass `max_length` to preview truncation.

The base renderer records headers and outputs. Renderers with custom encoding can record their own boundaries during that pass. If the structure cannot be aligned, `preview.aligned` is false and the datum still supplies token counts and loss weights.

## Local checks

Validate with `uv sync --locked --extra test --extra tinker`, `uv run --frozen --extra test --extra tinker pytest -q`, and `uv build --wheel` from `render/`.
