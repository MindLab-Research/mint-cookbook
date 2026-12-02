# chat-dpo

This directory is a self-contained, eval-first MinT DPO experiment for
chat-quality preference pairs. It reproduces the tinker-cookbook DPO recipe on
the `hhh`, `helpsteer3`, and `ultrafeedback` preference datasets.
The evaluation contract is held-out pairwise accuracy: on each prompt, the
model should assign a higher completion score to `chosen` than to `rejected`.

Current runnable scope:

- benchmark family: held-out pairwise preference eval
- supported datasets: `hhh`, `helpsteer3`, `ultrafeedback`
- primary recipe reproduction model: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- currently checked full-eval model: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- currently checked smoke-train model: `Qwen/Qwen3-4B-Instruct-2507`
- primary metric: `METRIC eval_pair_accuracy=...`
- default local train path: `data/train/mix/full.jsonl`
- default local eval path: `data/eval/hhh/full.jsonl`

## Quickstart

Set up the environment and local credentials:

```bash
cd experiments/chat-dpo
uv sync
cp ../../.env.example .env  # if needed
```

On a fresh checkout, `uv sync` downloads a CPU torch wheel (about 250 MB) and may take one to two minutes before the package cache is warm.

Materialize the local pair files from Hugging Face:

```bash
uv run python data/build_tinker_preference_data.py
```

The materializer follows the tinker-cookbook dataset lineup:

- `hhh`: `Anthropic/hh-rlhf`
- `helpsteer3`: `nvidia/HelpSteer3` with config `preference`
- `ultrafeedback`: `argilla/ultrafeedback-binarized-preferences`

Validation and base-model eval:

```bash
uv run train.py --dry-run --eval-data data/eval/hhh/smoke.jsonl
uv run train.py --eval-only --eval-data data/eval/hhh/full.jsonl --base-model Qwen/Qwen3-4B-Instruct-2507
uv run train.py --eval-only --eval-data data/eval/helpsteer3/full.jsonl --base-model Qwen/Qwen3-4B-Instruct-2507
uv run train.py --eval-only --eval-data data/eval/ultrafeedback/full.jsonl --base-model Qwen/Qwen3-4B-Instruct-2507
```

If the current MinT backend still has the known 4B pinned-node outage, use the
same commands with `--base-model Qwen/Qwen3-30B-A3B-Instruct-2507` for live
validation. The 4B commands above remain the target benchmark path, but they
are not currently expected to succeed until backend availability is restored.

Train one single-family line with the closest local equivalent of the official tinker DPO recipe:

```bash
bash autoresearch.sh helpsteer3
```

That wrapper is the canonical reproduction path in this directory. It follows the same control-line style as `lawbench`: the wrapper accepts an explicit `--log-path` override for the run directory, writes a `run.log`, and the checked result bundle lives under the run directory.

See [AGENTS.md](./AGENTS.md) for the local wrapper contract and result-reporting notes.

After training, inspect `train/checkpoints.jsonl` to find a saved
`sampler_path`, then rerun eval-only:

```bash
uv run train.py --eval-only \
  --eval-data data/eval/hhh/full.jsonl \
  --base-model <sampler_path>
```

### Run modes and restore

- `uv run train.py --dry-run --eval-data data/eval/<family>/smoke.jsonl` validates the canonical pair schema and overlap rules without MinT calls.
- `uv run train.py --eval-only --eval-data data/eval/<family>/full.jsonl` is the held-out benchmark path for one dataset family.
- `bash autoresearch.sh <family>` is the canonical single-dataset official-recipe reproduction path. It writes one run directory at the wrapper-selected path, and you can override that path with `--log-path`. The base eval, train, and post-train eval artifacts live underneath that directory.
- `uv run train.py --train-data data/train/<family>/full.jsonl --eval-data data/eval/<family>/full.jsonl --allow-train-eval-overlap --skip-final-eval` is the matching low-level CLI form when you want the official upstream split behavior without wrapper defaults.
- same-run resume is directory-driven: rerun the same training command with the same `--log-path`.
- `--load-checkpoint-path` is the fresh weight-only start path for a new run directory.

## Live smoke tests

```bash
uv run python -m unittest tests.test_train
```

The maintained suite currently contains:

- five pure local regression tests, including runtime-probe timeout and custom-loss regressions
- one real local-pair `--eval-only` live smoke run
- three checked-in train/resume/checkpoint live tests that are skipped on the
  current endpoint because the practical smoke path is blocked by backend limits

The live tests currently default to `Qwen/Qwen3-30B-A3B-Instruct-2507` because the
MinT route for multiple smaller Qwen3 pinned actors has been intermittently
unavailable on `mint-cn.macaron.xin`. When that infrastructure issue is active,
tests may skip instead of reporting a code regression.

At the moment, the expected unittest outcomes are:

- local no-credential validation: `PYTHONPATH=. python -m unittest discover -s tests -p test_train.py` -> `Ran 5 tests ... OK (skipped=1)`
- remote live validation against a live MinT endpoint: `uv run python -m unittest tests.test_train` -> `Ran 9 tests ... OK (skipped=3)`

That breaks down as:

- five pure local regression tests pass
- one live `--eval-only` smoke test on `Qwen/Qwen3-30B-A3B-Instruct-2507` passes
- three training-path tests skip with an explicit endpoint note because the
  current MinT endpoint can serve 30B eval, but the training-step smoke path is
  still too heavy there while smaller Qwen3 routes remain pinned-node blocked.
  A direct 30B DPO smoke attempt on `data/train/mix/smoke.jsonl` with `--max-steps 1`
  also stayed stuck before the first step on the current endpoint, so those skips
  are backed by a real train-path repro rather than only by 4B route failures.

## Data

This experiment uses a dataset-family layout because the upstream DPO guide
points at three different preference corpora.

- train family dirs:
  - `data/train/hhh/`
  - `data/train/helpsteer3/`
  - `data/train/ultrafeedback/`
  - `data/train/mix/`
  - `data/train/mock/`
- eval family dirs:
  - `data/eval/hhh/`
  - `data/eval/helpsteer3/`
  - `data/eval/ultrafeedback/`
  - `data/eval/mock/`
- provenance and split rules: `data/README.md` and `data/sources.yaml`

The `mock` family holds the checked-in hand-written placeholder pairs
(`source: scaffold_placeholder`). Unlike the three real families, it is not
materialized from Hugging Face: the rows are committed directly so `--dry-run`
and credential-free schema checks work immediately after checkout. Do not report
`mock` runs as benchmark results.

The default `data/train/mix/full.jsonl` file is not a raw concat. It removes any
train row whose normalized prompt overlaps any held-out eval-family prompt so
the default mixed-family DPO path satisfies the experiment's overlap audit.

Eval row contract:

```json
{
  "pair_id": "hhh-train-000001",
  "messages": [{"role": "user", "content": "..."}],
  "chosen": [{"role": "assistant", "content": "..."}],
  "rejected": [{"role": "assistant", "content": "..."}],
  "group_id": "prompt-42",
  "source": "hhh",
  "metadata": {}
}
```

### Benchmark contract

Primary metric:

```text
METRIC eval_pair_accuracy=...
```

Companion eval metrics:

- `METRIC eval_margin=...`
- `METRIC eval_chosen_score=...`
- `METRIC eval_rejected_score=...`
- `METRIC eval_num_pairs=...`

Interpretation:

- `eval_pair_accuracy`: fraction of eval pairs where `chosen` outscores `rejected`
- `eval_margin`: average `chosen_score - rejected_score`
- `eval_chosen_score` / `eval_rejected_score`: average weighted completion logprob sums

## Current results

Status: `checked`

Checked base-model eval sweep on `Qwen/Qwen3-30B-A3B-Instruct-2507`:

- `data/eval/hhh/full.jsonl`
- `data/eval/helpsteer3/full.jsonl`
- `data/eval/ultrafeedback/full.jsonl`

Current infrastructure note:

- `Qwen/Qwen3-4B-Instruct-2507` recovered enough on `https://mint-cn.macaron.xin` to run smoke eval again on all three families on May 9, 2026:
  - `data/eval/hhh/smoke.jsonl`: `eval_pair_accuracy=0.5000`, `eval_margin=7.0382`, artifact `artifacts/runs/eval-hhh-smoke-qwen3-4b-retry-after-recovery/`
  - `data/eval/helpsteer3/smoke.jsonl`: `eval_pair_accuracy=0.7500`, `eval_margin=-30.2516`, artifact `artifacts/runs/eval-helpsteer3-smoke-qwen3-4b-recovered-serial/`
  - `data/eval/ultrafeedback/smoke.jsonl`: `eval_pair_accuracy=0.3750`, `eval_margin=-42.3481`, artifact `artifacts/runs/eval-ultrafeedback-smoke-qwen3-4b-recovered-serial/`
- The recovered 4B route can also finish at least one DPO train step again. `artifacts/runs/train-smoke-qwen3-4b-1step-after-recovery/` trained one pair from `data/train/mix/smoke.jsonl`, recorded `dpo_loss=0.6922`, `accuracy=1.0000`, `margin=0.0018`, saved both `state_path` and `sampler_path`, and a separate sampler eval rerun on `data/eval/hhh/smoke.jsonl` completed from that checkpoint at `eval_pair_accuracy=0.5000` with `eval_margin=7.0743`.
- Family-level overlap is now an explicit constraint on single-family runs. A `2026-05-10` overlap audit found `ultrafeedback` clean, `hhh` with `75` prompt collisions between `train/full` and `eval/full`, and `helpsteer3` with `1143` such collisions; `helpsteer3 train/full` versus `eval/smoke` still collides on `16` prompts. The canonical `autoresearch.sh` path therefore runs the official upstream split behavior with `--allow-train-eval-overlap` when exact reproduction is the goal.
- Fresh `helpsteer3` smoke probes on May 10, 2026 now provide a clean apples-to-apples 32-pair comparison for the recovered 4B route:
  - base eval on `data/eval/helpsteer3/smoke.jsonl`: `eval_pair_accuracy=0.5000`, `eval_margin=-43.2259`, artifact `artifacts/runs/eval-helpsteer3-base-qwen3-4b-smoke32-20260510/`
  - 1-step same-family smoke train on `data/train/helpsteer3/smoke.jsonl`: post-train `eval_pair_accuracy=0.5000`, `eval_margin=-43.4568`, artifact pair `artifacts/runs/train-helpsteer3-qwen-qwen3-4b-instruct-2507-20260510-023043/` and `artifacts/runs/eval-helpsteer3-trained-qwen-qwen3-4b-instruct-2507-20260510-023043/`
  - 10-step filtered full-train pilot on `34,297` kept rows from `artifacts/derived_data/train-helpsteer3-full-minus-full.jsonl`: post-train `eval_pair_accuracy=0.5000`, `eval_margin=-42.9703`, artifact pair `artifacts/runs/train-helpsteer3-qwen-qwen3-4b-instruct-2507-20260510-024239/` and `artifacts/runs/eval-helpsteer3-trained-qwen-qwen3-4b-instruct-2507-20260510-024239/`
- The remaining 4B instability has shifted from “cannot train at all” to “full eval and inline post-train eval are still flaky.” Fresh full-family 4B reruns on May 9, 2026 used `--max-concurrent-requests 2`; `ultrafeedback` failed with `EngineDeadError`, while the `hhh` and `helpsteer3` attempts wrote progress but never reached a checked completed state.
- `--skip-final-eval` exists for that reason. Use it when you want the train run to end cleanly after saving checkpoints, then rerun `--eval-only` from the saved `sampler_path` in a separate command.
- `Qwen/Qwen3-30B-A3B-Instruct-2507` still works for full base-model eval and remains the only checked full-eval path in this README.
- 30B DPO training is now verified on the single-family `hhh` path. On May 10, 2026, the base eval on `data/eval/hhh/smoke.jsonl` scored `eval_pair_accuracy=0.5000`, `eval_margin=20.5597`, artifact `artifacts/runs/eval-hhh-base-qwen-qwen3-30b-a3b-instruct-2507-20260510-030604/`.
- The closest current match to the official tinker recipe is the checked `hhh` family run:
  - `family=hhh`, `data/train/hhh/full.jsonl`, `data/eval/hhh/smoke.jsonl`
  - `Qwen/Qwen3-30B-A3B-Instruct-2507`, `learning_rate=1e-5`, `dpo_beta=0.1`, `rank=32`, `max_length=8192`, `num_epochs=1`, `lr_schedule=linear`
  - backend adaptation: `batch_size=32` to shrink fanout, `--max-concurrent-requests 0`, `save_every=20`, `max_steps=5`
  - train run `artifacts/runs/train-hhh-official-qwen-qwen3-30b-a3b-instruct-2507-20260510-042711/`: finished all 5 steps in `368.3s`
  - post-train eval `artifacts/runs/eval-hhh-trained-qwen-qwen3-30b-a3b-instruct-2507-20260510-042711/`: `eval_pair_accuracy=0.5312`, `eval_margin=20.3913`, `eval_num_pairs=32`
- The checked `hhh` result confirms the exact recipe still gives a small positive lift on the held-out smoke eval: base `eval_pair_accuracy=0.5000` to post-train `eval_pair_accuracy=0.5312`, with margin staying roughly in the same band (`20.5597` to `20.3913`) rather than exploding.
- The sharper checkpoint on the same `hhh` run family so far is still the step-2 sampler from the bounded-concurrency diagnostic pass `artifacts/runs/train-hhh-official-qwen-qwen3-30b-a3b-instruct-2507-20260510-040238/`:
  - step 1 eval `artifacts/runs/eval-hhh-step1-qwen3-30b-b32-20260510-040238/`: `eval_pair_accuracy=0.5000`, `eval_margin=22.1083`
  - step 2 eval `artifacts/runs/eval-hhh-step2-qwen3-30b-b32-20260510-040238/`: `eval_pair_accuracy=0.5312`, `eval_margin=21.7472`
  - step 3 eval `artifacts/runs/eval-hhh-step3-qwen3-30b-b32-20260510-040238/`: `eval_pair_accuracy=0.5000`, `eval_margin=20.8255`
  - step 4 eval `artifacts/runs/eval-hhh-step4-qwen3-30b-b32-20260510-040238/`: `eval_pair_accuracy=0.5312`, `eval_margin=20.5503`
  - final eval `artifacts/runs/eval-hhh-trained-qwen-qwen3-30b-a3b-instruct-2507-20260510-040238/`: `eval_pair_accuracy=0.5312`, `eval_margin=20.0871`
- Failure boundary on the current 30B route: the stale `2026-05-09` mix-data runs never completed a step; on May 10, 2026, `batch_size=256` with official unbounded reference logprob fanout hit repeated `429 rate_limited`, `batch_size=256` with bounded training concurrency got past `429` but OOMed in backward, and `batch_size=64/128` still failed before a stable 5-step completion.
- `helpsteer3` now also has a verified 30B smoke train/eval path with the same configuration family:
  - base eval on `data/eval/helpsteer3/smoke.jsonl`: `eval_pair_accuracy=0.4688`, `eval_margin=-15.7915`, artifact `artifacts/runs/eval-helpsteer3-base-qwen-qwen3-30b-a3b-instruct-2507-20260510-043901/`
  - train run `artifacts/runs/train-helpsteer3-official-qwen-qwen3-30b-a3b-instruct-2507-20260510-043901/`: finished all 5 steps in `727.3s`
  - post-train eval `artifacts/runs/eval-helpsteer3-trained-qwen-qwen3-30b-a3b-instruct-2507-20260510-043901/`: `eval_pair_accuracy=0.5000`, `eval_margin=-8.0069`, `eval_num_pairs=32`
- The best train-side `helpsteer3` signal in that run was step 4, where the logged train metrics reached `accuracy=0.6562` and `margin=0.9519`; the final eval still improved primary accuracy over base, but only modestly.
- Full 30B base-model evals completed for all three families:
  - `data/eval/hhh/full.jsonl`: `eval_pair_accuracy=0.4762`, `eval_margin=-4.5702`, `eval_num_pairs=8541`, `--max-concurrent-requests 8` (concurrent pair scoring), per-run wall clock `8161.4s`, artifact `artifacts/runs/eval-hhh-base-qwen3-30b-/`
  - `data/eval/helpsteer3/full.jsonl`: `eval_pair_accuracy=0.4194`, `eval_margin=-47.3110`, `eval_num_pairs=1917`, `--max-concurrent-requests 8` (concurrent pair scoring), per-run wall clock `2732.1s`, artifact `artifacts/runs/eval-helpsteer3-base-qwen3-30b-/`
  - `data/eval/ultrafeedback/full.jsonl`: `eval_pair_accuracy=0.3828`, `eval_margin=-108.6009`, `eval_num_pairs=1024`, `--max-concurrent-requests 8` (concurrent pair scoring), per-run wall clock `1842.5s`, artifact `artifacts/runs/eval-ultrafeedback-base-qwen3-30b-/`
- The official tinker DPO guide defines the dataset lineup, hyperparameter recipe, and DPO metric semantics, but it does not publish an official `hhh/helpsteer3/ultrafeedback` benchmark score table. Comparisons in this experiment therefore align to the official recipe and metric contract, not to a released official accuracy leaderboard.
- Related literature on this data family supports the “DPO can show noticeable fluctuation and overfitting” interpretation. In *3D-Properties: Identifying Challenges in DPO and Charting a Path Forward* (ICLR 2025), the authors describe DPO as showing stronger fluctuation and overfitting signals on HH-RLHF and UltraFeedback, especially after the second epoch. This is the paper behind the README note about HH-RLHF fluctuation / overfit.

Current code fix note:

- `train.py` now matches the official tinker DPO truncation direction for training datums: truncate from the right at `--max-length`, default `8192`, instead of preserving completion tokens by left-truncating prompt history.
- The local data materializer now matches the official HHH conversation parse and the official UltraFeedback shuffle seed (`0`) so dataset rows line up with the upstream recipe more closely.
- `run_eval()` now advances in bounded batches and prints `eval_progress: completed=...` lines so long full-family runs are observable instead of appearing stuck.
- `--max-concurrent-requests` currently controls concurrent preference pairs, not individual chosen/rejected logprob RPCs; timing comparisons in this README use the same setting across all three checked runs.
- `--skip-final-eval` now lets this harness separate “training completed and sampler saved” from “post-train eval also succeeded.” `autoresearch.sh` uses that path by default so the training run can finish cleanly before a separate eval rerun.

When you add a maintained result here, keep the evidence bundle together:
train config, eval config, result metrics, wall-clock timing, and artifact path.

## References

- Tinker DPO guide: https://tinker-docs.thinkingmachines.ai/cookbook/preferences/dpo-guide/
- Local data guide: `data/README.md`
- Local provenance: `data/sources.yaml`
- ICLR 2025 paper: https://openreview.net/forum?id=9Hxdixed7p
