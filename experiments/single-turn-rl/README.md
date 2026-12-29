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
`1e-4` with optional `--lr-schedule` (`constant`, `linear`, `cosine`), `--lr-warmup-steps`, and
`--lr-min-ratio`. `--mini-batch` defaults to `0` (full group, i.e., one `optim_step` per published
version, matching Fireworks `async_rl_loop`; pass a positive size such as `--mini-batch 32` to split
a group into multiple optimizer updates). Advantages are standard GRPO: center on the group mean,
divide by the group reward standard deviation, and clip to `[-5.0, 5.0]`. `--loss-fn` supports
`importance_sampling` (default), `ppo` (GRPO clipping with `--clip-low` / `--clip-high` for
Clip-Higher), and `cispo`. For `importance_sampling`, `--weighting` selects `none`, `mis` (Fireworks
default `[0.5, 5.0]`), or `tis` (default `2.0`); when `--score-centering` is enabled without an
explicit weighting flag, it defaults to `none` to match Fireworks' score-centering baseline. Loss
weights default to `--token-reduction batch_token_mean` (matching Fireworks `NUM_LOSS_TOKENS` / DAPO
token-mean so gradient norm and clipping do not scale with batch tokens); `--token-reduction
token_mean` normalizes per episode, and `--token-reduction raw` keeps weight `1` per supervised
token. `--truncated-policy` controls length-truncated rollouts (`stop_reason == "length"`): `drop`
(default, `Outcome.no_verdict("truncated")`, excluded from group advantages and loss), `mask` (kept
in the group reward baseline with `stale_masked=True` so it contributes zero loss and gradient), or
`keep`. Duplicate answers in one group keep the first copy's table score and decay each later copy
by `0.99` (`--duplicate-mode sequential`). `--duplicate-mode all` restores the earlier rule that
multiplies every copy by `duplicate_decay ** (copies - 1)`. Clean completions that enter the last
16384 tokens of the budget get a linear overlong penalty. Each step logs `actor/entropy`, reward,
advantage, length, timing, full-step `rollout_corr/*` across all mini-batches, same-weight
`train_infer_mismatch/*` only when `staleness == 0` on the first mini-batch, `rollouts.jsonl`,
Perfetto/Chrome spans in `events.jsonl` (via `TraceRecorder`), and optional `token_audit.jsonl`
(`--token-audit-limit`). `--score-centering` keeps the sampler top-`--sc-k` logprobs on every
generated token (default `--sc-k 20`, the largest width the current 1214 sampler accepts).

`--async` overlaps later groups with the current train and publish window, following Fireworks
`sampling_steps_ahead`. The default ahead count is 1: a completion-order pool (`AsyncGroupPool`)
admits up to `1 + ahead` groups and consumes whichever finishes first without head-of-line blocking,
refilling capacity on completion and publication. Pass `--random-rollout-buffer` to draw uniformly
from ready groups and automatically expire groups older than `ahead` (or `--max-staleness`).
Resample rounds for zero-variance groups and `lost_connection` recovery refresh to the latest
published sampler. `--min-group-size` sets the minimum surviving rollouts per group, and a Fireworks
circuit breaker (`--cb-max-consecutive 5`, `--cb-max-failure-rate 0.5`) stops runaway infra failures.
`--eval-every N` runs fail-open version-scoped held-out evaluation overlapped with training and
joined before the next weight publish (`eval/weight_sync_wait_time`).
`--sampling-steps-ahead 0` stays fully on-policy and turns the overlap off.
The run logs `async/staleness_mean` / `async/staleness_max` (published-version lag),
`async/optim_lag_mean` / `async/optim_lag_max` (actual optimizer-step lag across mini-batches),
`async/trainer_version`, `async/in_flight_groups`, `async/buffer_groups`,
`async/stale_group_drops`, `async/completion_refills`, `async/circuit_breaker_failures`, plus
`timing_s/buffer_wait` and `timing_s/rollout_wall`. `--max-concurrency` caps in-flight rollouts across
groups; live runs automatically raise the SDK `sample-stream` pool above 64 when needed while
preserving stream read timeouts, HTTP/2, and TCP keepalive options.

The first rollouts sample the base model. A fresh LoRA is still an all-zero adapter, and MinT does not
save or export that. Each step samples `--group-size` answers, then splits them into mini-batches of
`--mini-batch` trajectories. Each mini-batch is one `forward_backward` plus one `optim_step`. After
those updates the run calls `save_state` and `save_weights_only`, writes both paths to
`checkpoints.jsonl`, and deploys the next sampler from that `sampler_path`. A save that fails with
`Checkpoint upload failed before publication` is retried up to two more times on the same name, after
checking whether the artifact is already ready. A sampler deployment that fails with
`采样部署失败` is retried up to two more times on the already saved weights, without saving again.
Resume with both `--resume-state` and `--resume-sampler`. The trainer is created with `create_model`, then the checkpoint is loaded. Before sampling, the loaded trainer exports a probe adapter and deploys it; if Fleet rejects that export, a fresh trainer is created and the checkpoint is loaded again. The next step number is the checkpoint step plus 1, unless `--start-step` is set. `--steps` stays the final step number.
