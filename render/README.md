# mint-render

Chat renderers for MinT training. The package turns a message list into tokens and a loss mask. It does not depend on `tinker-cookbook`.

Registered names:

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
