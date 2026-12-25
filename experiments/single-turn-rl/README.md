# Single-turn RL

Single-prompt GRPO. The model writes one structured answer and ends with a marked final line.
The verifier looks that answer up in a local score table. Training and sampling both use
the MinT runtime in `mint_cookbook.runtime`, which calls the `mind-recursive` SDK.

This directory is an experiment. It moves to `recipes/` only after a real MinT run is recorded here:
command, model, metrics, wall-clock time, and the `RunWriter` artifacts.

## Data

`--data-dir` points at a local directory. The tables stay outside git. The directory holds:

- one prompt `.txt`
- one item table with `id` and `charge`
- one score table with four part columns and one score column

The answer marker and prefix are read from the prompt. The part token is read from the item ids.
The task interface is three calls: `read_prompt()`, `parse_answer(text)`, and `reward(...)`.
`score_texts()` still applies duplicate decay across the group after every answer is parsed.

## Commands

From `mint-cookbook/`:

```sh
uv sync --extra dev
uv run python experiments/single-turn-rl/train.py --data-dir <dir> --dry-run
uv run python experiments/single-turn-rl/train.py --data-dir <dir> --smoke-test --output-dir runs/single-turn-rl-smoke
```

`--smoke-test` stays offline: it uses the fake backend and `OfflineRenderer`, and does not need MinT
credentials or `mint_render`. `--data-dir` is still required.

A live run needs the standalone `mint_render` package, a local tokenizer, and
`MIND_RECURSIVE_API_KEY`. `MIND_RECURSIVE_BASE_URL` is optional. From `mint-cookbook/`:

```sh
uv sync --extra dev
uv sync --project render
uv run --project render python -m mint_render.assets --model deepseek-ai/DeepSeek-V4.1-Flash-1214 --output <tokenizer-dir>
```

Point `MF_TOKENIZER_ROOT` at `<tokenizer-dir>`, then run training in the cookbook
environment with `mint_render` installed:

```sh
uv run --with-editable ./render python experiments/single-turn-rl/train.py --data-dir <dir> --model deepseek-ai/DeepSeek-V4.1-Flash-1214:1M --steps 30 --group-size 128 --mini-batch 32 --rank 32 --lr 1e-4 --output-dir runs/single-turn-rl --run-name single-turn-rl
```

Prompts and answers go through `mint_render`: `resolve_model`, `load_model_tokenizer`, and
`get_model_renderer`. The default model is `deepseek-ai/DeepSeek-V4.1-Flash-1214:1M`, which selects
`deepseekv4_1_preserve_thinking`. LoRA rank is 32. Sampling is raw
(`temperature=1`, `top_p=1`) so the importance-sampling ratio is defined. Adam uses `beta1=0.9`,
`beta2=0.95`, `eps=1e-15`, and gradient clipping at `grad_clip_norm=1.0`. The default learning rate is
`1e-4`. Advantages are standard GRPO: center on the group mean, divide by the group reward standard
deviation, and clip to `[-5.0, 5.0]`. Each supervised token keeps weight `1` (`token_reduction="raw"`),
so a longer response contributes more gradient than a shorter one. Duplicate answers in one group keep the first copy's table score and decay each later copy by `0.99` (`--duplicate-mode sequential`). `--duplicate-mode all` restores the earlier rule that multiplies every copy by `duplicate_decay ** (copies - 1)`. Responses that enter the last 16384 tokens of the budget get a
linear overlong penalty. Each step logs `actor/entropy` as the mean sampled `-logprob` over response
tokens, plus reward, advantage, length, timing, and `train_infer_mismatch/*` from the trainer logprobs
returned by `forward_backward` before `optim_step`. `--score-centering` keeps the sampler top-`--sc-k`
logprobs on every generated token and turns on MinT score centering for the same MIS loss. The default
`--sc-k` is 20, the largest width the current 1214 sampler accepts.

The first rollouts sample the base model. A fresh LoRA is still an all-zero adapter, and MinT does not
save or export that. Each step samples `--group-size` answers, then splits them into mini-batches of
`--mini-batch` trajectories. Each mini-batch is one `forward_backward` plus one `optim_step`. After
those updates the run calls `save_state` and `save_weights_only`, writes both paths to
`checkpoints.jsonl`, and deploys the next sampler from that `sampler_path`. A save that fails with
`Checkpoint upload failed before publication` is retried up to two more times on the same name, after
checking whether the artifact is already ready. A sampler deployment that fails with
`采样部署失败` is retried up to two more times on the already saved weights, without saving again.
Resume with both `--resume-state` and `--resume-sampler`. The trainer is created with `create_model`, then the checkpoint is loaded. Before sampling, the loaded trainer exports a probe adapter and deploys it; if Fleet rejects that export, a fresh trainer is created and the checkpoint is loaded again. The next step number is the checkpoint step plus 1, unless `--start-step` is set. `--steps` stays the final step number.
