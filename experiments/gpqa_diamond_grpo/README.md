# gpqa_diamond_grpo

This directory is a self-contained MinT experiment for **GRPO on GPQA-Diamond**.
It evaluates GPQA-Diamond under one fixed local benchmark contract, and uses the
same 198 rows as the RL training signal.

Current runnable scope:

- benchmark: GPQA-Diamond, 198 rows (Chemistry 93 / Physics 86 / Biology 19)
- base model: `Qwen/Qwen3.6-35B-A3B`
- training route: GRPO (importance-sampling surrogate, no KL, no reward model)
- primary metric: `METRIC gpqa_diamond_accuracy=...`
- reportable data: `data/eval/full.csv`

This experiment does not claim the upstream paper's numbers. It reproduces the
**method shape** (simple-evals prompt + deterministic scorer + GRPO) on a much
smaller base model with a shorter run than the reference campaign.

## Train-on-test

GPQA-Diamond has no official training split, so this experiment deliberately
trains and evaluates on the **same 198 rows**. That is a design choice, not an
oversight: the loop is RL self-improvement on a fixed problem set, and the
policy is never shown the gold letter (only the option text). The reward comes
from the model's own sampled answer being checked by regex.

Consequences to keep in mind when reading results:

- the reported accuracy is **not** a held-out generalization number;
- it measures whether the model can learn to solve these 198 questions;
- `data/train/full.csv` and `data/eval/full.csv` are kept byte-identical on
  purpose and a regression test pins that.

## Quickstart

```bash
cd experiments/gpqa_diamond_grpo
uv sync
cp ../../.env.example .env          # fill in MINT_BASE_URL + MINT_API_KEY
```

Validate data, prompt, and scorer wiring with no credentials:

```bash
uv run train.py --dry-run --eval-data data/eval/smoke.csv
```

Run the frozen benchmark baseline (no training):

```bash
uv run train.py --eval-only \
  --base-model Qwen/Qwen3.6-35B-A3B \
  --eval-data data/eval/full.csv \
  --eval-limit 0 \
  --eval-max-tokens 32768 \
  --max-concurrent-requests 64 \
  --log-path artifacts/runs/eval-only-$(date +%Y%m%d-%H%M%S)
```

Run GRPO training plus the frozen final eval:

```bash
uv run train.py \
  --base-model Qwen/Qwen3.6-35B-A3B \
  --train-data data/train/full.csv \
  --eval-data data/eval/full.csv \
  --log-path artifacts/runs/grpo-$(date +%Y%m%d-%H%M%S)
```

Or run the canonical wrapper (dry-run → baseline → train+eval):

```bash
bash autoresearch.sh
```

After a run, read `run.json` for `sampler_path` / `state_path`.

### Run modes

| Mode | Command | Purpose |
| --- | --- | --- |
| dry run | `uv run train.py --dry-run --eval-data data/eval/smoke.csv` | validate data + prompt/scorer wiring, no credentials |
| eval only | `uv run train.py --eval-only --eval-data data/eval/full.csv` | frozen benchmark baseline or checkpoint eval |
| train and eval | `uv run train.py --train-data data/train/full.csv --eval-data data/eval/full.csv` | GRPO then the same final eval |
| wrapper | `bash autoresearch.sh` | canonical automation wrapper |

### Key knobs

| Flag | Default | Meaning |
| --- | --- | --- |
| `--groups-per-batch` | `64` | distinct questions per optim step |
| `--group-size` | `16` | samples per question (GRPO needs ≥ 2) |
| `--grpo-steps` | `20` | optimizer steps |
| `--rl-learning-rate` | `1e-5` | Adam LR for the optimizer step |
| `--rl-temperature` / `--rl-top-p` | `1.0` / `0.95` | rollout sampling |
| `--rl-max-tokens` | `131072` | completion cap during rollout |
| `--max-concurrent-requests` | `64` | in-flight sampler fan-out |
| `--eval-num-samples` | `1` | samples per question at eval |
| `--eval-every-steps` | `0` | periodic eval cadence (0 = off) |
| `--save-state-every-steps` | `0` | checkpoint cadence (0 = final only) |

`--groups-per-batch` is a multiple of the dataset size handled by cycling: with
198 rows and `--groups-per-batch 64`, a step takes the next 64 rows in file
order, wrapping around, so every row is seen once per ~3.1 steps and never
twice inside a step.

## Data

| Split | Path | Rows | Source | Reportable use |
| --- | --- | ---: | --- | --- |
| eval smoke | `data/eval/smoke.csv` | 8 | first 8 full rows | validation only |
| eval full | `data/eval/full.csv` | 198 | GPQA-Diamond release CSV | final benchmark |
| train smoke | `data/train/smoke.csv` | 8 | first 8 full rows | validation only |
| train full | `data/train/full.csv` | 198 | GPQA-Diamond release CSV | RL loop |

Eval row contract (`data/eval/*.csv`):

```csv
Question,Correct Answer,Incorrect Answer 1,Incorrect Answer 2,Incorrect Answer 3,High-level domain,Subdomain
```

Provenance and split rules live in `data/sources.yaml`. Smoke rows are not
reportable benchmark results.

### Benchmark contract

Primary metric:

```text
METRIC gpqa_diamond_accuracy=...
```

Companion metrics:

- `METRIC gpqa_diamond_first_sample_accuracy=...`
- `METRIC gpqa_diamond_format_rate=...`
- `METRIC gpqa_diamond_reward_mean=...`

Prompt, parser, grader contract:

- prompt shape: `simple-evals` `QUERY_TEMPLATE_MULTICHOICE`, single user message,
  answer options randomized **once per rollout group** and shared by all samples
  in that group (GRPO compares inside a group, so members must see one order)
- parser: `simple-evals` `ANSWER_PATTERN_MULTICHOICE` regex; the **last**
  `Answer: X` line wins
- scorer: exact string equality on the extracted letter; reward `1.0` / `0.0`.
  There is no LLM judge, so scoring is deterministic and free
- aggregation: `accuracy` = mean reward over all sampled trajectories;
  `first_sample_accuracy` = accuracy of each question's first sample
- eval ordering constraint: option order uses `random.Random(--seed)`, so the
  same seed reproduces the same benchmark prompt set
- official scorer runtime requirement: none (pure Python regex, no network)

## Current results

Status: `placeholder`

No maintained reportable run is checked in yet. Fill this in with a checked
run's train config, eval config, primary metric, artifact path, and wall-clock
timing before switching to `Status: \`checked\``.

Result-format rules for GRPO: record steps, group size, groups per batch,
learning rate, and rank.

### Local validation, not a maintained run (2026-10-08)

Run on the H20-3e dev stack (mlite EP4 trainer on GPUs 0-3, BF16 vLLM TP4/EP4
sampler on GPUs 4-7). These numbers exist to prove the port's plumbing and are
**not** a reportable benchmark result:

| run | config | outcome |
| --- | --- | --- |
| SDK probe | rank 8, 1 prompt | `len(logprobs) == len(tokens)` (7/7); `save_weights_and_get_sampling_client` round-trips |
| preflight | rank 8, `cross_entropy` | mean NLL 0.212 (healthy range) |
| smoke, 1 step | 2 groups × 2, rank 32 | `reward_mean=1.0 format_rate=1.0 loss_mean=0.0 ratio_mean=0.99990`, 66.9 s/step |
| Tinker alignment | rank 8, 2 datums | `loss:sum` -30.526360 (mint) vs -30.523950 (Tinker) — relative delta **7.9e-5** |
| GRPO validation, 10 steps | 8 groups × 4, rank 32, `--rl-max-tokens 32768` | step rewards 0.66–1.00, `ratio_mean` 0.9982–0.9993, `loss_mean` ≈ ±0.06, `grad_norm` 8.5k–27k (stable), final eval accuracy **0.875** on 64 questions; checkpoint `gpqa-diamond-grpo-step-000010` |

Known behaviour worth planning around: with the default `--rl-max-tokens
131072`, a minority of trajectories run to the cap (observed generations
running 11+ minutes against a 131072-token budget), so a step's wall clock is
set by its longest sample rather than by the average one. The validation above
used 32768 for the rollouts; the final eval kept the full 131072 per-request
budget.

## References

- Paper: [GPQA: A Graduate-Level Google-Proof Q&A Benchmark](https://arxiv.org/abs/2311.12022)
- Dataset: [idavidrein/gpqa](https://github.com/idavidrein/gpqa) (Diamond subset)
- Scorer reference: [openai/simple-evals](https://github.com/openai/simple-evals) (`gpqa_eval.py`, `common.py`)
- Porting source: `MindLab-Research/HLE-Hard-RL` PR #3 `feat(gpqa): add GPQA-Diamond RL benchmark`
- MinT GRPO precedent in this repo: `experiments/dapo-aime`
