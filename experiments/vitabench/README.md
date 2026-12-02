# vitabench

This directory is a self-contained MinT experiment for official VitaBench evaluation with `Qwen/Qwen3.6-35B-A3B` as `agent_llm` and `zai-org/glm-5.1` as both `user_llm` and `evaluator_llm`.
It evaluates VitaBench under one fixed local benchmark contract and keeps the canonical repo entrypoint as `uv run train.py`.

Current runnable scope:

- benchmark: official VitaBench eval suite on `delivery`, `instore`, `ota`, and `cross_domain`
- primary local reportable baseline: `single-scenario` suite (`delivery`, `instore`, `ota`)
- secondary line: `cross_domain`
- agent model: `Qwen/Qwen3.6-35B-A3B`
- user/evaluator model: `zai-org/glm-5.1`
- training route: official eval-only baseline plus an agentic chat/tool LoRA SFT path
- primary metric: `METRIC eval_avg_reward=...`
- reportable data: `data/eval/delivery/full.jsonl`, `data/eval/instore/full.jsonl`, and `data/eval/ota/full.jsonl`

This experiment now has a checked local delivery benchmark anchor on the native-agent eval path, but does not yet claim a training-based improvement line.
The current directory freezes the eval contract, provides a runnable `--dry-run` and `--eval-only` path around the official VitaBench codebase, and now supports agentic chat/tool LoRA SFT with the maintained delivery-only train line under `data/train/delivery_only.jsonl`. Official VitaBench papers foreground `cross_domain` as the main results line, but this local experiment currently prioritizes the `single-scenario` suite for faster iteration and clearer domain-level debugging. Eval runs save the official simulation JSON under `artifacts/runs/<run>/eval/official_results.json`; you can still inspect those files with the reference `vita view` and `vita log-view` tooling.

## Quickstart

The fastest way to validate the current repo-local setup is:

1. sync the environment
2. set `MINT_API_KEY`, `MINT_BASE_URL`, and `NOVITA_API_KEY`
3. run the credential-free dry-run path
4. run the frozen `single-scenario` benchmark path
5. inspect the saved run artifacts

Set up the environment and local credentials:

```bash
cd experiments/vitabench
uv sync
cp ../../.env.example .env  # if needed
# fill in MINT_API_KEY, MINT_BASE_URL, and NOVITA_API_KEY in .env, or export them in the shell
```

Materialize or refresh the local official task snapshot:

```bash
bash data/download_eval_data.sh
```

This refreshes `data/vita/domains/...` and rebuilds `data/eval/{delivery,instore,ota,cross_domain}/{full,smoke}.jsonl`, where each `full.jsonl` contains the full local task set and each `smoke.jsonl` is the first row of its matching `full.jsonl`.

Validate local eval dataset wiring without remote credentials:

```bash
uv run train.py --dry-run   --eval-data data/eval/delivery/smoke.jsonl
```

Run the canonical thin SFT wrapper on the maintained delivery-only train/eval line:

```bash
bash autoresearch.sh
```

Run another checked-in train/eval combination by override:

```bash
bash autoresearch.sh --train-data data/train/delivery_only_smoke.jsonl --eval-data data/eval/delivery/smoke.jsonl
```

Run one single-domain benchmark directly:

```bash
uv run train.py --eval-only   --base-model Qwen/Qwen3.6-35B-A3B   --user-model zai-org/glm-5.1   --evaluator-model zai-org/glm-5.1   --eval-data data/eval/delivery/full.jsonl   --eval-limit 0   --log-path artifacts/runs/eval-vitabench-delivery-qwen36-$(date +%Y%m%d-%H%M%S)
```

Run the `cross_domain` benchmark when you explicitly want the cross-scenario line:

```bash
uv run train.py --eval-only   --base-model Qwen/Qwen3.6-35B-A3B   --user-model zai-org/glm-5.1   --evaluator-model zai-org/glm-5.1   --eval-data data/eval/cross_domain/full.jsonl   --eval-limit 0   --log-path artifacts/runs/eval-vitabench-cross-domain-qwen36-$(date +%Y%m%d-%H%M%S)
```

Run the agentic SFT smoke:

```bash
uv run train.py   --train-data data/train/delivery_only_smoke.jsonl   --base-model Qwen/Qwen3.6-35B-A3B   --num-epochs 1   --batch-size 1   --max-steps 1   --rank 16   --learning-rate 2e-5   --max-conversation-messages 50   --train-max-length 32768   --log-path artifacts/smoke/sft-smoke-qwen36-$(date +%Y%m%d-%H%M%S)
```

Run a short agentic SFT train on the maintained delivery-only chat dataset and immediately evaluate the resulting sampler on delivery/full:

```bash
uv run train.py   --train-data data/train/delivery_only.jsonl   --eval-data data/eval/delivery/full.jsonl   --base-model Qwen/Qwen3.6-35B-A3B   --user-model zai-org/glm-5.1   --evaluator-model zai-org/glm-5.1   --num-epochs 3   --batch-size 32   --rank 16   --learning-rate 2e-5   --max-conversation-messages 50   --train-max-length 32768   --save-every 100   --train-metrics-every 10   --train-print-every 10   --log-path artifacts/runs/sft-agentic-full-qwen36-$(date +%Y%m%d-%H%M%S)
```

Run the canonical wrapper:

```bash
bash autoresearch.sh
```

`bash autoresearch.sh` is the only maintained wrapper for this experiment: one invocation, one run directory, one selected local train dataset, and one selected local eval dataset. By default it trains on `data/train/delivery_only.jsonl` with `--seed 42`, `--rank 16`, and `--max-concurrent-requests 32`, then immediately runs official `delivery/full` eval in the same run directory with `--eval-max-tokens 0`, `--eval-max-input-tokens 65536`, `--eval-temperature 0.0`, and `--eval-top-p 1.0`. Override datasets via `--train-data ...` and `--eval-data ...`, and override the run directory with `--log-path` when needed.
`uv run train.py --eval-only --eval-data data/eval/delivery/full.jsonl` remains the cleanest pure benchmark confirmation entrypoint, while `cross_domain/full.jsonl` stays available as the cross-scenario line.

The current maintained path does not keep extra shell orchestration or public merge-data builders. If a data-augmentation idea does not show value against the checked delivery baseline, it should not remain on the canonical wrapper path.

Each run directory writes `run.json` up front and now records the resolved eval contract under `resolved_eval`, including role models, eval sampling controls, effective eval concurrency after CLI overrides, and the actual eval-side `agent_llm` used by `--eval-only` or post-train eval.
When `--base-model` points at a saved `sampler_path`, the public rerun contract still stays `--base-model <sampler_path>`. Internally, the native-agent eval path recovers the underlying HF base model from `sampler.get_base_model()` for tokenizer and renderer selection, then records that value in `resolved_eval.agent_reference_model` so the checkpoint rerun stays inspectable without introducing another CLI flag.

### Run modes

| Mode | Command | Purpose |
| --- | --- | --- |
| dry run | `uv run train.py --dry-run --eval-data data/eval/delivery/smoke.jsonl` | validate local eval task data and artifact wiring on the prioritized single-scenario line |
| eval only: single-domain | `uv run train.py --eval-only --eval-data data/eval/delivery/full.jsonl` | one of the primary single-domain baselines; swap `delivery` for `instore` or `ota` as needed |
| eval only: cross-domain | `uv run train.py --eval-only --eval-data data/eval/cross_domain/full.jsonl` | secondary cross-scenario benchmark line |
| train | `uv run train.py --train-data data/train/delivery_only.jsonl --eval-data data/eval/delivery/full.jsonl --max-steps 8 --batch-size 1 --train-max-length 32768` | short delivery-only agentic chat/tool LoRA SFT run with post-train full eval in the same run directory |
| wrapper | `bash autoresearch.sh` | canonical thin SFT wrapper; defaults to `train/delivery_only.jsonl` plus `delivery/full.jsonl` with explicit eval sampling controls, accepts `--train-data` and `--eval-data` overrides, and lets `--log-path` select the run directory |
| train curriculum | `uv run train.py --train-data data/train/delivery_only.jsonl --base-model Qwen/Qwen3.6-35B-A3B --num-epochs 2 --batch-size 1 --max-steps 1 --rank 16 --learning-rate 2e-5 --max-conversation-messages 50 --train-max-length 32768 --train-curriculum bucketed` | optional bucketed curriculum that stages easy/tool-heavy examples before harder repair and replan examples |

Important knobs for interpreting reported runs:

| Flag | Reported value | Meaning |
| --- | --- | --- |
| `--base-model` | `Qwen/Qwen3.6-35B-A3B` | `agent_llm` unless the CLI override changes it |
| `--seed` | `42` | shared run seed for train ordering, official eval, and LoRA initialization |
| `--user-model` | `zai-org/glm-5.1` | `user_llm` override; default is the experiment-frozen simulator model |
| `--evaluator-model` | `zai-org/glm-5.1` | `evaluator_llm` override; default is the experiment-frozen judge model |
| `--eval-max-tokens` | `0` | completion budget passed through to each eval LLM call; `0` leaves the provider default unchanged, any positive override changes the benchmark run budget and must be recorded with the run |
| `--eval-max-input-tokens` | `65536` | declared eval prompt token budget for each role model |
| `--eval-temperature` | `0.0` | sampling temperature passed through to each eval LLM call |
| `--eval-top-p` | `1.0` | nucleus sampling top-p passed through to each eval LLM call |
| `--max-concurrent-requests` | `32` | concurrency passed through to in-process official `vita.run.run_tasks(...)`; `0` keeps the dataset default (`32` for full eval datasets, `1` for smoke) |
| `--eval-limit` | `0` | use all tasks defined by the selected local eval dataset |
| `language` | dataset-driven | `chinese` or `english` task snapshot variant; CLI overrides must match the selected file |
| `evaluation_type` | fixed local contract | official VitaBench evaluator mode |

Current eval runtime policy on long multi-turn trajectories:

- the wrapper keeps `enable_think` for all checked-in eval datasets
- the wrapper keeps the official retry semantics from `vita.run` rather than adding local context-budget preflight or task-level fail-fast
- the local eval transport is fixed by role: `agent_llm` always uses Tinker native sampling, while `user_llm` and `evaluator_llm` stay on OpenAI-compatible HTTP; native eval logs the resolved sampling parameters, and the older agent compat branch is no longer maintained
- both transport paths normalize provider responses that inline `</think>` plus explicit XML tool-call markers such as `<tool_call>...</tool_call>` or standalone `<function=...></function>` blocks, and rewrite the stored raw assistant choice to the same reference-like `content` plus `reasoning_content` plus structured `tool_calls` shape; absent those explicit markers, content is treated as ordinary visible text

## Fast contract tests

This experiment currently keeps a credential-free dry-run contract path per task set. The default smoke path is:

```bash
uv run train.py --dry-run --eval-data data/eval/delivery/smoke.jsonl
```

Additional smoke paths are checked in under `data/eval/{instore,ota,cross_domain}/smoke.jsonl`.

## Live smoke tests

No maintained live unittest tier exists yet.
The current live smoke paths are:

```bash
uv run train.py --eval-only --eval-data data/eval/delivery/smoke.jsonl --eval-limit 1
uv run train.py --eval-only --eval-data data/eval/instore/smoke.jsonl --eval-limit 1
uv run train.py --eval-only --eval-data data/eval/ota/smoke.jsonl --eval-limit 1
uv run train.py --eval-only --eval-data data/eval/cross_domain/smoke.jsonl --eval-limit 1
uv run train.py --train-data data/train/delivery_only_smoke.jsonl --max-steps 1 --batch-size 1
```

## Data

| Split | Path | Rows | Source | Build command | Reportable use |
| --- | --- | ---: | --- | --- | --- |
| eval smoke: delivery | `data/eval/delivery/smoke.jsonl` | `1` | checked-in local task row derived from `data/vita/domains/delivery/tasks.json` | `bash data/download_eval_data.sh` | prioritized validation path |
| eval full: delivery | `data/eval/delivery/full.jsonl` | `100` | checked-in local task dataset derived from `data/vita/domains/delivery/tasks.json` | `bash data/download_eval_data.sh` | primary single-scenario benchmark contract |
| eval smoke: instore | `data/eval/instore/smoke.jsonl` | `1` | checked-in local task row derived from `data/vita/domains/instore/tasks.json` | `bash data/download_eval_data.sh` | prioritized validation path |
| eval full: instore | `data/eval/instore/full.jsonl` | `100` | checked-in local task dataset derived from `data/vita/domains/instore/tasks.json` | `bash data/download_eval_data.sh` | primary single-scenario benchmark contract |
| eval smoke: ota | `data/eval/ota/smoke.jsonl` | `1` | checked-in local task row derived from `data/vita/domains/ota/tasks.json` | `bash data/download_eval_data.sh` | prioritized validation path |
| eval full: ota | `data/eval/ota/full.jsonl` | `100` | checked-in local task dataset derived from `data/vita/domains/ota/tasks.json` | `bash data/download_eval_data.sh` | primary single-scenario benchmark contract |
| eval smoke: cross-domain | `data/eval/cross_domain/smoke.jsonl` | `1` | checked-in local task row derived from `data/vita/domains/cross_domain/tasks.json` | `bash data/download_eval_data.sh` | secondary validation path |
| eval full: cross-domain | `data/eval/cross_domain/full.jsonl` | `100` | checked-in local task dataset derived from `data/vita/domains/cross_domain/tasks.json` | `bash data/download_eval_data.sh` | secondary cross-scenario benchmark contract |
| train smoke | `data/train/delivery_only_smoke.jsonl` | `1` | checked-in delivery-only agentic chat/tool conversation row | derived from local delivery-only train split | pipeline validation only |
| train full | `data/train/delivery_only.jsonl` | `128` | checked-in delivery-only agentic chat/tool conversations | derived from local delivery-only train split | maintained SFT training input; not a benchmark result by itself |

Representative eval row contracts:

```json
{
  "id": "A0812003",
  "domain": "delivery,ota,instore",
  "environment": { "...": "..." },
  "user_scenario": { "...": "..." },
  "instructions": "...",
  "evaluation_criteria": { "...": "..." },
  "message_history": null
}
```

```json
{
  "id": "10711001",
  "domain": "delivery",
  "environment": { "...": "..." },
  "user_scenario": { "...": "..." },
  "instructions": "...",
  "evaluation_criteria": { "...": "..." },
  "message_history": null
}
```

Provenance and split rules:

- eval and train artifacts are managed as separate local workflows
- `data/sources.yaml` records upstream sources, split rules, and the local regeneration path for official task assets
- train/eval overlap policy: benchmark tasks and their replay outputs must not flow into training data
- the current train split is agentic chat/tool supervision stored as OpenAI-style `messages` rows; `train.py` normalizes tool calls and builds single-sequence training examples with `ALL_ASSISTANT_MESSAGES` loss masking. For `Qwen/Qwen3.6-35B-A3B`, the renderer is `qwen3_5` with `strip_thinking_from_history=False`; thinking blocks are preserved as `<think>...</think>` in all assistant turns (history and supervised), matching inference-time format; all assistant tokens (thinking, visible text, tool_calls) receive uniform loss weight.
- smoke rows are not reportable benchmark results
- benchmark-native layout: this experiment checks in materialized per-task eval JSONL under `data/eval/...`, regenerated from local official snapshots under `data/vita/domains`

### Benchmark contract

Primary metrics:

```text
METRIC eval_avg_reward=...
```

Companion metrics:

- `METRIC eval_pass_at_1=...`
- `METRIC eval_pass_hat_1=...`
- `METRIC eval_total_duration_seconds=...`

Prompt, parser, grader, or scorer contract:

- official benchmark semantics are preserved end-to-end; the local wrapper only adapts transport, local task-dataset loading, logging, and artifact layout around the official `vita` runtime
- prompt shape: delegated to the official VitaBench agent prompt selected by `vita.environment.environment.get_agent_policy(...)` for the chosen `language`; local code must not add extra agent system-prompt rules on top of the reference prompt
- parser: delegated to official VitaBench agent/tool parser
- scorer: delegated to official VitaBench evaluator selected by `evaluation_type` and `evaluator_llm`
- aggregation: current local baseline reports single-run aggregates from official results JSON; future checked `@4` reporting must stay aligned with official multi-trial formulas
- eval ordering or batching constraint: official `single-scenario` evaluation is the set of three separate datasets `delivery`, `instore`, and `ota`; `cross_domain` uses task rows whose `domain` is the cross-environment literal from the official snapshot
- official scorer runtime requirement: the `vita` package plus the checked-in local eval datasets and their source snapshots under `data/vita/domains`; the current runtime patches `vita` in-process, sends the Qwen `agent_llm` through Tinker native sampling backed by the MinT service named by `MINT_BASE_URL`, logs the resolved native sampling parameters, and keeps `zai-org/glm-5.1` on the OpenAI-compatible path keyed by `NOVITA_API_KEY`

## Current results

Status: `checked`

Checked delivery full eval:

- run: `artifacts/runs/eval-only-vitabench-delivery-full-native-uncapped-concurrency64-20260512-212203`
- command: `uv run train.py --eval-only --eval-data data/eval/delivery/full.jsonl --base-model Qwen/Qwen3.6-35B-A3B --user-model zai-org/glm-5.1 --evaluator-model zai-org/glm-5.1 --max-concurrent-requests 64 --log-path artifacts/runs/eval-only-vitabench-delivery-full-native-uncapped-concurrency64-20260512-212203`
- contract: `agent_llm` on native Tinker sampling, `max_concurrent_requests=64`, `eval_max_tokens=0` (provider default, no local completion cap)
- outcome: `tasks=100`, `simulations=99`, `eval_pass_at_1=0.47474747474747475`, `eval_avg_reward=0.47474747474747475`, `official avg_reward_breakdown.NL_ASSERTION=0.8390808171420414`
- duration: `eval_total_duration_seconds=2897.0`, `wall_time_seconds=3535.486920595169`
- termination summary: `agent_stop=98`, `invalid_agent_message=1`
- failed-to-materialize task: `C0715001`, which exhausted 4 attempts and never became a final simulation because the prompt exceeded the 65536-token context window late in the trajectory

This is the current checked delivery benchmark anchor for the local native-agent path. Earlier noisy runs and partial slices still belong in `artifacts/research/results.tsv` or the per-run artifacts, but should not replace this checked line as the main README result.

Latest completed SFT follow-up as of 2026-05-16:

- latest completed comparison control: `artifacts/runs/curriculum-compare-plus-synth-none-3ep-r16-lr2e5-c100-conc128-20260516-111407`
- training config: `train_data=artifacts/research/train_delivery_only_plus_assistant_view_synth_20260514.jsonl` (`172` source rows), `num_epochs=3`, `batch_size=32`, `rank=16`, `learning_rate=2e-5`, `max_conversation_messages=100`, `max_concurrent_requests=128`
- outcome: `status=completed`, `eval_pass_at_1=0.48`, `eval_avg_reward=0.48`, `eval_success_count=48`, `eval_total_simulations=100`, `eval_total_duration_seconds=7361.0`

Matched curriculum comparison on the same `plus_assistant_view_synth` train file:

- `artifacts/runs/curriculum-compare-plus-synth-none-3ep-r16-lr2e5-c60-conc128-20260516-124431` tightened the cap to `max_conversation_messages=60` and reached `eval_avg_reward=0.5`, `eval_pass_at_1=0.5`, `eval_success_count=49`, `eval_total_simulations=98`, and `eval_total_duration_seconds=7576.0`; failed task IDs were `40711001` and `90714001`
- `artifacts/runs/curriculum-compare-plus-synth-bucketed-3ep-r16-lr2e5-c60-conc128-20260516-134213` kept the `60`-message cap and enabled `--train-curriculum bucketed`, reaching `eval_avg_reward=0.59375`, `eval_pass_at_1=0.59375`, `eval_success_count=57`, `eval_total_simulations=96`, and `eval_total_duration_seconds=7699.0`

Comparison and promotion status:

- the bucketed `c60` run beat its matched `none` control by `+0.09375` `eval_avg_reward` and `+8` successes, and it also recovered `10721003`, which was the lone dropped task in the prior best line
- it is not promoted as the maintained best SFT line yet, because it also lost `40721001`, `C0715001`, `E0716002`, and `I0716001` to eval-side `glm-5.1` overload / retry exhaustion under `max_concurrent_requests=128`
- the stronger completed local SFT comparison line therefore remains `artifacts/runs/vitabench-sft-delivery-plus-assistant-view-synth-3ep-r16-lr2e5-c100-20260514-184344`, which used the same `plus_assistant_view_synth` train file with `max_conversation_messages=60` and `max_concurrent_requests=100`, and finished at `eval_avg_reward=0.5858585858585859`, `eval_pass_at_1=0.5858585858585859`, `eval_success_count=58`, and `eval_total_simulations=99`

3-domain SFT (2026-05-19):

- training run: `artifacts/runs/vitabench-sft-delivery-ota-instore-assistant-view-synth-dsv4pro-glm51-3ep-r16-lr2e5-c100-20260519-20260519-110009`
- train data: `data/train/sft_assistant_view_delivery_ota_instore_synth_dsv4pro_glm51_20260519.jsonl` (221 rows: delivery 50 + ota 85 + instore 86, all reward=1.0 synthetic conversations from DeepSeek-V4-Pro agent + GLM-5.1 user/evaluator)
- train config: `base_model=Qwen/Qwen3.6-35B-A3B`, `num_epochs=3`, `batch_size=32`, `rank=16`, `learning_rate=2e-5`, `max_conversation_messages=100`, `train_max_length=32768`, `seed=42`, `train_curriculum=none`
- train loss: step 1 NLL 0.683 → step 21 NLL 0.582
- eval runs (all with `max_concurrent_requests=100`, `eval_temperature=0.0`, `eval_top_p=1.0`):

| Suite | Run | pass@1 | Success | Simulations | Duration | Failed tasks |
| --- | --- | --- | --- | --- | --- | --- |
| delivery | `eval-only-delivery-sft-dsv4pro-glm51-3ep-conc100-20260519-132500` | 0.48 | 48/100 | 100 | 6561s | — |
| instore | `eval-only-instore-sft-dsv4pro-glm51-3ep-conc100-20260519-132500` | 0.50 | 50/100 | 100 | 4536s | — |
| ota | `eval-only-ota-sft-dsv4pro-glm51-3ep-conc100-20260519-132500` | 0.36 | 35/97 | 97 | 8526s | 70808004, D0807001, 70806002 (context overflow >65536) |

## References

- Requirement doc: `requirements/vitabench-on-mint/README.md`
- Official VitaBench repo: `https://github.com/meituan-longcat/vitabench`
- Official VitaBench website: `https://vitabench.github.io/`
- `vitabench-view` reference repo: `https://github.com/Ori-Replication/vitabench-view`
- `Qwen/Qwen3.6-35B-A3B` model card: `https://huggingface.co/Qwen/Qwen3.6-35B-A3B`
