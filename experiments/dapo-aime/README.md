# dapo-aime

This directory is a self-contained MinT experiment that trains direct GRPO on a local materialization of `BytedTsinghua-SIA/DAPO-Math-17k`, keeps AIME 2024 as the fixed reportable benchmark, and also ships local AIME 2025 and AIME 2026 eval manifests under the same row contract.
It does not do an SFT warm start.

Current runnable scope:

- benchmark anchor: AIME 2024 from `data/eval/aime2024.jsonl`
- auxiliary eval manifests: `data/eval/aime2025.jsonl`, `data/eval/aime2026.jsonl`
- base model: `Qwen/Qwen3-4B-Instruct-2507`
- training route: direct GRPO on `data/train/full.jsonl`
- primary metrics: `METRIC eval_accuracy=...`, `METRIC eval_greedy_accuracy=...`, `METRIC eval_pass_at_k=...`
- multi-eval metrics: when `--eval-data` names multiple manifests, the first dataset remains the unprefixed primary metric stream and additional datasets emit prefixed metrics such as `METRIC aime2025_eval_accuracy=...`
- reportable benchmark data: `data/eval/aime2024.jsonl`

## Quickstart

The fastest way to reproduce the current repo-local workflow is:

1. sync the environment and source the shared cache helper
2. use the checked-in eval-side split files for explicit smoke validation and AIME 2024 benchmark confirmation, then materialize `data/train/full.jsonl` before training
3. run `--dry-run --eval-data data/eval/smoke.jsonl` for credential-free local validation, or pass all three year manifests to validate the multi-eval path
4. run a bounded live eval-only smoke check before the slower AIME 2024 benchmark rerun, and only then decide whether you need the full benchmark or the combined multi-year final eval
5. run the live smoke suite or the canonical GRPO wrapper
6. pick a saved `sampler_path` from `train/checkpoints.jsonl` and rerun `--eval-only --eval-data data/eval/aime2024.jsonl --base-model <sampler_path>`

Set up the environment and local credentials:

```bash
cd experiments/dapo-aime
source ./cache-env.sh
uv sync
cp ../../.env.example .env  # if needed
# then fill in MINT_API_KEY and optional MINT_BASE_URL in .env, or export them in the shell
```

If `data/train/full.jsonl` is missing, materialize the split local artifacts first:

```bash
python data/download_and_prepare.py
```

Validate local data and prompt wiring without remote calls:

```bash
uv run train.py --dry-run \
  --eval-data data/eval/smoke.jsonl
```

Validate the multi-eval path and inspect the fixed periodic-eval mix:

```bash
uv run train.py --dry-run \
  --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl
```

For the cheapest real live eval-only confirmation, run the dedicated live smoke test first:

```bash
uv run python -m unittest tests.test_train.LiveDAPOAIMEFlowTest.test_eval_only_live_smoke
```

Run the frozen eval-only benchmark:

```bash
uv run train.py --eval-only \
  --eval-data data/eval/aime2024.jsonl \
  --base-model Qwen/Qwen3-4B-Instruct-2507
```

Run one final eval sweep that writes all three year manifests in one run:

```bash
uv run train.py --eval-only \
  --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl \
  --base-model Qwen/Qwen3-4B-Instruct-2507
```

Run the canonical long GRPO line:

```bash
bash autoresearch.sh
```

If you want an extra named final export appended to `train/checkpoints.jsonl` on top of the per-step checkpoints, pass `--save-state-name <label>`.

Evaluate a saved checkpoint export:

```bash
uv run train.py --eval-only \
  --eval-data data/eval/aime2024.jsonl \
  --base-model '<sampler_path>'
```

For each reportable run, keep the evidence bundle together: `run.json`, `console.log`, `eval/metrics.json`, the per-dataset final eval directories under `eval/` when multi-eval is enabled, and `train/checkpoints.jsonl` when checkpoints are produced.

### Run modes and restore

- `uv run train.py --dry-run --eval-data data/eval/smoke.jsonl` validates data shape and prompt construction without remote calls.
- `uv run train.py --eval-only --eval-data data/eval/aime2024.jsonl --base-model <hf_id_or_sampler_path>` is the frozen benchmark confirmation path.
- `--eval-data` also accepts comma-separated `name:path` or plain-path entries. Final eval writes one full snapshot per named dataset under `eval/<name>/...`; training-time periodic eval uses one stable random third from each named dataset to form a single mixed eval set.
- `bash autoresearch.sh` is the canonical automation wrapper for the current practical GRPO line.
- same-run resume is directory-driven: rerun the same training command with the same `--log-path` and `train.py` restores from the latest resumable `state_path` row in `train/checkpoints.jsonl`.
- `--load-checkpoint-path` is the fresh weight-only start path; it is ignored when the current `--log-path` already has a resumable `state_path`.

In the chosen `--log-path` (default `artifacts/latest`), the most useful files are:

- `run.json`, `console.log`
- `eval/metrics.json`, `eval/predictions.jsonl`, `eval/metrics.jsonl`
- `eval/<dataset_name>/metrics.json`, `eval/<dataset_name>/predictions.jsonl` when `--eval-data` names multiple eval manifests
- `train/checkpoints.jsonl`, `train/metrics.jsonl`
- `train/rollouts.jsonl`, `train/failures.jsonl`, `train/failures.log`

## Live smoke tests

Default train-flow validation uses the real MinT backend:

```bash
uv run python -m unittest tests.test_train
```

This live validation covers the main user-facing happy paths on minimal local data:

- `--eval-only`
- smoke train
- interrupted same-run resume by rerunning the same command in the same `--log-path`
- fresh `--eval-only --eval-data data/eval/aime2024.jsonl --base-model <sampler_path>` from a saved sampler checkpoint

If you only need the bounded remote eval-only check, run the single test method instead of the whole suite:

```bash
uv run python -m unittest tests.test_train.LiveDAPOAIMEFlowTest.test_eval_only_live_smoke
```

## Data

The local dataset layout is split by train side and eval side:

- default train: `data/train/full.jsonl` (materialized locally from `BytedTsinghua-SIA/DAPO-Math-17k`)
- train smoke: `data/train/smoke.jsonl` (checked in for tiny local validation)
- train raw snapshot: `data/train/raw_dapo_math_17k.parquet`
- default eval: `data/eval/aime2024.jsonl` (the frozen AIME 2024 benchmark file; checked in for explicit eval-only validation)
- named eval manifests: `data/eval/aime2024.jsonl`, `data/eval/aime2025.jsonl`, `data/eval/aime2026.jsonl` (AIME 2024 is the reportable benchmark; AIME 2025/2026 are additional eval manifests under the same schema)
- eval smoke: `data/eval/smoke.jsonl` (built from one row each from AIME 2024, 2025, and 2026 for explicit dry-run validation)
- eval raw snapshots: `data/eval/raw_aime_2024.jsonl`, `data/eval/raw_aime_2025.parquet`, `data/eval/raw_aime_2026.parquet`
- provenance: `data/sources.yaml`

`python data/download_and_prepare.py` maintains the raw snapshots plus the year-named eval manifests under `data/eval/`, and rebuilds `data/eval/smoke.jsonl` from one prefix row per AIME year.
When multiple eval manifests are passed to `--eval-data`, final eval runs every manifest in full while training-time periodic eval builds one fixed mixed set by sampling one third from each named manifest.

Train row contract:

```json
{"id": "...", "question": "...", "answer": "34", "source": "BytedTsinghua-SIA/DAPO-Math-17k"}
```

Eval row contract:

```json
{"ID": "2024-I-1", "Problem": "...", "Answer": 204}
```

### Benchmark contract

- prompt: one `user` message rendered with `tokenizer.apply_chat_template(..., add_generation_prompt=True)`
- answer parsing: grade the last parseable `Answer: ...` line
- grading: normalized exact match

Primary metrics:

```text
METRIC eval_accuracy=...
METRIC eval_greedy_accuracy=...
METRIC eval_pass_at_k=...
```

## Current results

Status: `checked`

The checked results below are recipe variants for this experiment, not replacements for the canonical `autoresearch.sh` wrapper.
The figures combine two different signals: solid lines are train-side metrics from `train/metrics.jsonl`, while red points are held-out AIME 2024 eval checkpoints from `eval/steps/*/metrics.json`.
Do not read train-side accuracy as held-out benchmark accuracy.

Lightweight machine-readable summaries live in `results/dapo_aime_checked_results.json`, with the curve data in `results/dapo_aime_train_eval_curve.csv`.
Full raw run logs are not vendored here; the checked evidence bundle is identified by the run labels in those result files.

### 4B 32k GRPO Variant

Run context:

- data: `data/train/full.jsonl` for training, `data/eval/aime2024.jsonl` for held-out periodic eval
- base model: `Qwen/Qwen3-4B-Instruct-2507`
- train config: direct GRPO, `grpo_steps_target=200`, `groups_per_batch=32`, `group_size=16`, `rl_learning_rate=1e-4`, `rl_temperature=1.0`, `rl_max_tokens=32768`
- long-context runtime override: `inference_dp=4`, `max_model_len=65536`, `max_num_batched_tokens=1024`, `max_lora_rank=64`
- eval config: `eval_num_samples=1`, `eval_temperature=1.0`, `eval_top_p=0.7`, `eval_every_steps=5`
- checked source runs: `4b-32k-step001-045`, `4b-32k-step046-050`, `4b-32k-step051-150`

| Signal | Step range | Result |
| --- | ---: | --- |
| train-side accuracy raw | `1-114` | first `0.3750`, last `0.5625`, max `0.8438` |
| train-side accuracy EMA | `1-114` | last `0.5274`, max `0.6608` |
| AIME 2024 held-out eval | `5-150` | best `0.7000` at steps `20` and `50`; step `100` was `0.6333`; step `150` was `0.4667` |
| AIME 2024 final-answer format success | step `150` | `0.8333` |
| AIME 2024 avg completion tokens | step `150` | `15424.2` |

![4B DAPO-AIME train and eval curve](figures/dapo-aime-4b-train-eval.png)

### 8B Long-Context GRPO Variant

Run context:

- data: `data/train/full.jsonl` for training; `data/eval/aime2024.jsonl`, `data/eval/aime2025.jsonl`, and `data/eval/aime2026.jsonl` for final confirmation
- base model: `Qwen/Qwen3-8B`
- train config: direct GRPO, `rank=16`, `grpo_steps=240`, `groups_per_batch=4`, `group_size=8`, `stream_minibatches_per_step=2`, `max_train_prompts=64`
- long-context sampling config: `rl_temperature=0.7`, `rl_max_tokens=31219`, `eval_max_tokens=31219`, no dynamic sampling filter, `tail_grace_seconds=1800`
- eval cadence and throughput: `eval_every_steps=20`, `save_every_steps=10`, `max_concurrent_requests=32`, `mint_timeout=9000`, `client_create_timeout=1800`
- final eval config: `eval_num_samples=1`, `eval_temperature=1.0`, `eval_top_p=0.7`
- checked source runs: `8b-longctx-train-step001-240`, `8b-longctx-final-eval-step240`

| Signal | Step range | Result |
| --- | ---: | --- |
| train-side accuracy raw | `1-240` | first `0.1875`, last `0.7500`, max `1.0000` |
| train-side accuracy EMA | `1-240` | last `0.6880`, max `0.8410` |
| AIME 2024 held-out eval | `20-240` | best `0.8333` at step `40`; step `240` was `0.6667` |
| AIME 2024 final-answer format success | step `240` | `0.9000` |
| AIME 2024 avg completion tokens | step `240` | `14851.1` |

Final step-240 sampler confirmation:

| Eval split | `eval_accuracy` | Solved | Final-answer format success | Avg completion tokens |
| --- | ---: | ---: | ---: | ---: |
| AIME 2024 | `0.6667` | `20/30` | `0.9000` | `14851.1` |
| AIME 2025 | `0.6333` | `19/30` | `0.8667` | `15511.3` |
| AIME 2026 | `0.6000` | `18/30` | `0.7667` | `14289.4` |

The final multi-year eval run took `3737.2s` wall clock with `max_concurrent_requests=32`.

![8B DAPO-AIME train and eval curve](figures/dapo-aime-8b-train-eval.png)

## References

- Upstream model and method line: `BytedTsinghua-SIA/DAPO`
- Upstream train corpus: `BytedTsinghua-SIA/DAPO-Math-17k`
- Local provenance: `data/sources.yaml`
