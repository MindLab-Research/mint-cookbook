# Autoresearch: vitabench

`autoresearch.sh` is the canonical thin SFT wrapper for this experiment's current runnable line.
It is not automatically the final report or confirmation command.
This file is the wrapper protocol for search work. Keep environment setup, data preparation, and full reproduction commands in `README.md`.

## Objective

Establish stronger post-SFT `delivery/full` results on the official VitaBench single-scenario subsets without redefining the official benchmark contract.

- default wrapper train target: `data/train/delivery_only.jsonl` (128 rows)
- default wrapper eval target: `data/eval/delivery/full.jsonl` (100 tasks)
- sibling single-scenario manifests: `data/eval/instore/full.jsonl`, `data/eval/ota/full.jsonl`
- secondary cross-scenario line: `data/eval/cross_domain/full.jsonl`
- baseline anchor: `eval_avg_reward=0.4747` (eval-only, delivery/full, `Qwen/Qwen3.6-35B-A3B` native, concurrency=64)
- baseline artifact: `artifacts/runs/eval-only-vitabench-delivery-full-native-uncapped-concurrency64-20260512-212203`

## Contract

- Wrapper:
  - `bash autoresearch.sh`
  - current wrapper contract: delivery-only agentic chat/tool SFT on `data/train/delivery_only.jsonl` + post-train official `delivery/full` eval in one invocation, with `--seed 42`, `--rank 16`, `--max-concurrent-requests 32`, `--eval-max-tokens 0`, `--eval-max-input-tokens 65536`, `--eval-temperature 0.0`, and `--eval-top-p 1.0` as the maintained defaults
  - `train.py` owns post-train eval: when `--eval-data` is present, the script trains, then immediately evaluates the resulting sampler against the full eval dataset in the same run directory
- Benchmark:
  - reportable confirmation path is always:
    - `uv run train.py --eval-only --eval-data data/eval/delivery/full.jsonl --base-model <sampler_path> --user-model zai-org/glm-5.1 --evaluator-model zai-org/glm-5.1`
  - cross-scenario confirmation:
    - `uv run train.py --eval-only --eval-data data/eval/cross_domain/full.jsonl --base-model <sampler_path> --user-model zai-org/glm-5.1 --evaluator-model zai-org/glm-5.1`
- Metric:
  - benchmark promotion metric is `eval_avg_reward`
  - companion metrics are diagnostic only: `eval_pass_at_1`, `eval_pass_hat_1`, `eval_total_duration_seconds`

## Current wrapper

The wrapper follows the maintained scaffold shape: one run per invocation, one run directory, and all overrides flow through CLI flags.
The default recipe is:

```bash
# full runs → artifacts/runs/, smoke runs → artifacts/smoke/
LOG_PATH="artifacts/runs/vitabench-sft-$(date +%Y%m%d-%H%M%S)"

uv run train.py \
  --train-data data/train/delivery_only.jsonl \
  --base-model Qwen/Qwen3.6-35B-A3B \
  --user-model zai-org/glm-5.1 \
  --evaluator-model zai-org/glm-5.1 \
  --eval-data data/eval/delivery/full.jsonl \
  --seed 42 \
  --eval-max-tokens 0 \
  --eval-max-input-tokens 65536 \
  --eval-temperature 0.0 \
  --eval-top-p 1.0 \
  --max-concurrent-requests 32 \
  --num-epochs 3 \
  --batch-size 32 \
  --rank 16 \
  --learning-rate 2e-5 \
  --max-conversation-messages 50 \
  --train-max-length 32768 \
  --save-every 100 \
  --train-metrics-every 10 \
  --train-print-every 10 \
  --log-path "$LOG_PATH" \
  "$@" 2>&1 | tee "$LOG_PATH/run.log"
```

Run it with:

```bash
bash autoresearch.sh
bash autoresearch.sh --train-data data/train/delivery_only_smoke.jsonl --eval-data data/eval/delivery/smoke.jsonl
bash autoresearch.sh --eval-data data/eval/instore/full.jsonl
bash autoresearch.sh --eval-data data/eval/ota/full.jsonl
bash autoresearch.sh --eval-data data/eval/cross_domain/full.jsonl
```

All overrides go through CLI flags passed after `bash autoresearch.sh`; the wrapper no longer reads env vars.

## Search axes

- **data quality**: chat history normalization, turn structure, trajectory filtering via `--max-conversation-messages` (drop long/inefficient conversations), domain coverage
- **data volume**: conversation count, multi-domain vs delivery-only, single-sequence training (one example per conversation with `ALL_ASSISTANT_MESSAGES` loss masking)
- **hyperparams**: learning rate, batch size, rank, num epochs, max steps, save cadence
- **loss strategy**: uniform loss on all assistant tokens (thinking + visible text + tool_calls), answer-focused vs uniform loss, dynamic scheduling (SCALe-style)
- **code** (`train.py`): renderer choice, loss masking strategy (`TrainOnWhat`), single-sequence vs prefix expansion, message normalization

The agent chooses which axis to explore based on diagnostic evidence, not a fixed order.

## Research directions

Investigated approaches from Qwen3, DeepSeek, OpenHands, RepoForge, AgenticQwen, and related work. Key directions ranked by expected impact:

### Near-term (SFT improvements)

1. **Answer-focused loss weighting**: Zero out or down-weight thinking tokens in the supervised turn, concentrate gradient on visible text + tool_calls. Key-Tag (arxiv 2512.21017) shows answer-only loss improves accuracy but weakens formatting; SCALe uses cosine scheduling from thinking-heavy to answer-heavy during training. Try if v2 thinking-heavy loss dilutes action signal.

2. **Trajectory quality filtering**: RepoForge (ICLR 2026) shows SFT data quality matters more than quantity. Score trajectories by task completion rate, turn efficiency, and tool-call accuracy; drop low-quality trajectories instead of training on everything.

3. **Multi-domain data**: Current training is delivery-only (128 rows). Adding instore/ota trajectories may improve generalization, but needs care to avoid domain confusion.

### Medium-term (training paradigm)

4. **~~Full-trajectory training vs prefix expansion~~ (done)**: v2 switched to single-sequence with `ALL_ASSISTANT_MESSAGES` and `strip_thinking_from_history=False` (`has_extension_property=True`). Prefix expansion is removed.

### References

- Qwen3 multi-turn SFT: strip thinking from history, loss on assistant replies only — github.com/QwenLM/Qwen3/discussions/1398
- Masked Thought (arxiv 2403.02178): masking partial reasoning tokens improves accuracy 5-10%
- SCALe: dynamic loss scheduling from thinking to answer across training
- Key-Tag vs SFT-Tag (arxiv 2512.21017): answer-focused loss trades formatting for accuracy
- RepoForge (ICLR 2026, arxiv 2508.01550): quality SFT data matters more than quantity
- DeepSeek V3 (arxiv 2412.19437): SFT from rejection sampling, 316k synthetic tool-use data
- FireAct (arxiv 2310.05915): multi-method trajectory generation from GPT-4
- OpenHands CodeAct: full-trajectory training on 67K SWE-bench trajectories

## Search signals

- Primary search signal: `METRIC eval_avg_reward=...`
- Secondary diagnostics: `eval_pass_at_1`, `eval_pass_hat_1`, total duration, per-task reward breakdown from `eval/official_results.json`, and the event traces saved under the run directory
- Per-task analysis: extract `reward_info.nl_rubrics` from `official_results.json` to understand which rubric criteria pass vs fail at the task level

## Mutable surface

- wrapper defaults that preserve the benchmark contract
- bounded `train.py` implementation details that preserve the official VitaBench semantics, including post-train eval
- manifest choice across the checked-in `delivery`, `instore`, `ota`, and `cross_domain` eval datasets
- the in-process `vita` transport patching strategy and artifact layout

## Frozen contract

- the meaning of `eval_avg_reward`
- official VitaBench task assets, task loading, prompts, evaluator logic, success criteria, and metric aggregation
- the role of `uv run train.py --eval-only --eval-data data/eval/delivery/full.jsonl` as the cleanest single-domain confirmation entrypoint
- the role of `uv run train.py --eval-only --eval-data data/eval/cross_domain/full.jsonl` as the explicit cross-scenario confirmation entrypoint
- the rule that shell wrappers stay thin and `train.py` owns post-train full eval when `--eval-data` is present
- the rule that abandoned merge/upweight/synthetic train-data lines do not stay on the maintained wrapper path

## Recovery and confirmation

- Clean single-domain confirmation remains `uv run train.py --eval-only --eval-data data/eval/delivery/full.jsonl --base-model <sampler_path> --user-model zai-org/glm-5.1 --evaluator-model zai-org/glm-5.1`.
- For those sampler-backed confirmation reruns, `sampler_path` is still the only public eval handle. VitaBench's native-agent bridge separately recovers the underlying HF base model from `sampler.get_base_model()` for tokenizer and renderer selection and records it in `run.json`; do not add or rely on a second public reference-model flag.
- The wrapper default is the delivery SFT line; switch train/eval inputs via `bash autoresearch.sh --train-data ... --eval-data ...`.
- Keep the wrapper, this file, and `README.md` aligned when the eval recipe changes.
- Do not add more `.sh` orchestration layers. If a new search idea needs control flow beyond one training invocation plus the built-in post-train eval, put it in `train.py` or drop it.

## Evidence and bookkeeping

- `autoresearch.md` owns the maintained search protocol, baseline anchor, and evidence boundary.
- `artifacts/research/` owns run-by-run notes, probes, and local investigation summaries.
- Append one complete row to `artifacts/research/results.tsv` only after the run is analyzed and assigned a final status.
- Wrapper output is search evidence only; it does not automatically equal a checked benchmark claim.

## Run budget and stopping

- Stop when the benchmark path is stable, the outputs are interpretable, and the remaining variance is understood.
- Keep `delivery`, `instore`, and `ota` comparisons explicit; do not collapse them into a synthetic local metric unless the aggregation rule is documented and justified.
