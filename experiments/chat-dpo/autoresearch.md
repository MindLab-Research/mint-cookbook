# Autoresearch: chat-dpo

`autoresearch.sh` is the canonical automation wrapper for this experiment's current runnable line.
It is not automatically the final report or confirmation command.
This file is the wrapper protocol for run work. Keep environment setup, data materialization, and full reproduction commands in `README.md`.

This experiment reproduces the tinker-cookbook DPO recipe on the `hhh`, `helpsteer3`, and `ultrafeedback` chat-quality preference families. It is not an open-ended autoresearch search line: the wrapper pins the official recipe, and this file documents that fixed protocol plus the recovery and confirmation path.

## Objective

Reproduce the official tinker DPO recipe on each preference family and report held-out pairwise preference results on `data/eval/<family>/full.jsonl`, not redefine the benchmark.

## Current wrapper

- entrypoint: `bash autoresearch.sh <hhh|helpsteer3|ultrafeedback> [extra train.py args...]`
- base model: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- train data: `data/train/<family>/full.jsonl`
- final eval data: `data/eval/<family>/full.jsonl`
- train config: `rank=32`, `learning_rate=1e-5`, `dpo_beta=0.1`, `batch_size=256`, `num_epochs=1`, `max_steps=0`, `max_length=8192`, `lr_schedule=linear`
- cadence: `eval_every=0`, `save_every=20`
- runtime controls: `max_concurrent_requests=0`, `mint_timeout=600`, `drop_partial_batch`, `allow_train_eval_overlap`, `skip_final_eval`
- log path: `artifacts/runs/autoresearch-<family>-qwen-qwen3-30b-a3b-instruct-2507-<timestamp>/` unless overridden with `--log-path`

Run it with:

```bash
bash autoresearch.sh helpsteer3
```

Intentional variants should still go through CLI overrides to this wrapper, for example:

```bash
bash autoresearch.sh hhh --learning-rate 5e-6
bash autoresearch.sh ultrafeedback --batch-size 64 --max-steps 100
```

## Search signals

- Primary search signal: `eval_pair_accuracy`
- Secondary diagnostics: `eval_margin`, `eval_chosen_score`, `eval_rejected_score`
- Train-side diagnostics: `train_dpo_loss`, train-side `accuracy`/`margin`, and step timing

## Mutable surface

- DPO recipe knobs such as `--learning-rate`, `--dpo-beta`, `--batch-size`, `--num-epochs`, `--max-steps`, `--eval-every`, and `--save-every`
- runtime controls such as `--max-concurrent-requests`, `--mint-timeout`, and `--drop-partial-batch`
- prompt normalization and pair-shape compatibility logic in `train.py` when the held-out pairwise scoring meaning stays fixed
- wrapper defaults and local data materialization details once they are documented together with `README.md`
- the concrete files that normally move together are `train.py`, `data/build_tinker_preference_data.py`, `data/sources.yaml`, `README.md`, and `autoresearch.sh`

## Frozen contract

- the meaning of `eval_pair_accuracy`
- the held-out pairwise scoring rule: chosen should score above rejected on the same prompt
- the separation between `--dry-run`, `--eval-only`, and train mode
- the requirement that reportable runs use materialized real local train and eval pairs rather than scaffold placeholder rows
- the official tinker recipe knobs as the reproduction anchor; deviate only through explicit, documented CLI overrides

## Recovery and confirmation

- Checkpoint cadence: the default wrapper uses `save_every=20`, so `train/checkpoints.jsonl` records a `state_path` and `sampler_path` every 20 completed steps.
- Same-run resume: rerun the same wrapper or training command with the same `--log-path` so the latest recorded `state_path` continues the interrupted run.
- Fresh restart: use `--load-checkpoint-path <state_path>` to start a new run directory from saved weights only.
- Skipped inline eval: the wrapper runs with `--skip-final-eval`, so a wrapper run ends after saving checkpoints. Always run a separate confirmation eval from the saved `sampler_path`.
- Clean confirmation: use a recorded `sampler_path` for later `--eval-only --eval-data data/eval/<family>/full.jsonl --base-model <sampler_path>` reruns, for example:

```bash
uv run train.py --eval-only \
  --base-model '<sampler_path>' \
  --eval-data data/eval/hhh/full.jsonl
```

## Run budget and stopping

- Do not treat falling `train_dpo_loss` alone as success; held-out pair metrics are the real oracle here
- Keep a candidate running while held-out pair metrics are still improving or while the run has not yet produced enough evidence to separate noise from signal
- Stop when held-out pair metrics are repeatedly flat or worse across comparable reruns, or when the current wall-clock or step budget is exhausted
- If a checkpoint looks promising, promote it to a clean `--eval-only` rerun on `data/eval/<family>/full.jsonl` instead of extending one candidate indefinitely

Keep `autoresearch.sh`, `autoresearch.md`, and `README.md` aligned whenever the wrapper recipe changes.
