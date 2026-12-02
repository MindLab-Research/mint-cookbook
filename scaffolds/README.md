# Scaffolds

This directory is the repo-level harness for new MinT cookbook experiments.
Use it to keep experiments self-contained, single-file runnable, and aligned to one shared contract.

## Quick Summary

- `scaffolds/` is the source of truth for repo-wide experiment templates, profiles, naming, and the full artifact naming contract for new experiments.
- Every new experiment starts from the canonical single-file template and the eval profile.
- Every experiment follows the same lifecycle: `--dry-run --eval-data <smoke_eval_path>` -> `--eval-only --eval-data <full_eval_path>` -> optional training.
- Scaffolded `train.py` files expose `--seed` with default `42`; wrappers and benchmark commands pass `--seed 42` unless the experiment deliberately overrides it.
- `uv run train.py --eval-only --eval-data <full_eval_path>` stays the benchmark confirmation entrypoint. Standard split-layout experiments should pass `data/eval/smoke.jsonl` for local validation and `data/eval/full.jsonl` for the frozen benchmark explicitly. Multi-dataset experiments may instead use documented dataset-family eval specs, but the path still must stay explicit. `autoresearch.sh` remains the canonical automation wrapper for the current practical line, `autoresearch.md` should explain that wrapper as the maintained search protocol, and an experiment may keep a tracked `autoresearch_registry.md` as the attempt index while process evidence lives under `artifacts/research/`.
- New experiments should preserve their local data pipeline: either separate `data/eval/` and `data/train/` sides, or for multi-dataset work a documented dataset-family layout under `data/`. In both cases, keep raw snapshots when applicable, keep download or snapshot scripts plus build or adjustment scripts under `data/`, and materialize smoke before full when a cheap slice exists.
- Experiments stay self-contained under `experiments/<name>/`; do not import helpers across experiments.
- Concrete experiment `AGENTS.md` files should stay thin and record only experiment-local deltas, not the full shared doc-role matrix or repo-wide workflow boilerplate.
- Baseline scaffolds write a complete eval artifact set (`eval/examples.jsonl`, `eval/predictions.jsonl`, `eval/metrics.json`); the canonical generic SFT path can also emit the shared train/eval append streams when its cadence flags are enabled, while benchmark-specific long-run logging still belongs to research-grade upgrades.

## Canonical Template

Start from one template family only:

- `scaffolds/single_file_experiment/train.py.tpl` - canonical `train.py`; ships the eval path plus a generic SFT baseline distilled from `fingpt` / `lawbench` (shared CLI, explicit eval-data contract, generic `run_train`, automatic same-run resume helpers, and optional cadence-driven append streams), so supervised experiments can copy more directly and only replace task adapters or benchmark-specific training details
- `scaffolds/single_file_experiment/README.md.tpl` - experiment README; default top-level flow now follows `experiments/fingpt/README.md`: `Quickstart`, `Fast contract tests`, `Live smoke tests`, `Data`, `Current results`, `References`. Start `Current results` with `Status: \`placeholder\`` until a checked run exists, then switch it to `Status: \`checked\`` only when the reported run is actually checked; maintained experiments later keep that line aligned with `experiments/maintained.json`. Experiment-specific benchmark contract notes, run-mode notes, checkpoint semantics, and artifact pointers should usually live as subsections inside `Quickstart` or `Data` rather than as extra top-level sections. When stable result figures exist and are checked in, embed them directly in `Current results` instead of only mentioning the file path.
- `scaffolds/single_file_experiment/autoresearch.sh.tpl` - wrapper entrypoint; the default template shape is `SCRIPT_DIR` + a single wrapper-selected `LOG_PATH` under `artifacts/runs/` + `exec uv run train.py ...`, with `--log-path` parsed specially so the wrapper keeps one run-directory source of truth. When the wrapper grows beyond a minimal eval-only command, keep flags grouped by semantics: data/output, train recipe, training-time proxy eval, final benchmark confirm, and runtime controls
- `scaffolds/single_file_experiment/autoresearch.md.tpl` - maintained search protocol: objective, current recipe, signals, mutable surface, frozen contract, evidence ownership, recovery, and stopping
- `scaffolds/single_file_experiment/autoresearch_registry.md.tpl` - optional tracked attempt index for maintained autoresearch lines
- `scaffolds/single_file_experiment/pyproject.toml.tpl` - dependencies; current scaffold pin follows the checked-in MinT compatibility chain: `mindlab-toolkit` + `tinker==0.15.0` + `transformers`. The package pin is still published under `tinker==0.15.0`, but scaffold-derived code should use `mint` runtime names by default.
- `scaffolds/single_file_experiment/env.tpl` - scaffold source for a local `.env` seed; do not treat it as a second checked-in `.env.example`
- `scaffolds/single_file_experiment/data/sources.yaml.tpl` - data provenance

See `scaffolds/single_file_experiment/naming.md` for helper naming and function signatures.

## Lifecycle

Every experiment follows the same eval-first sequence:

1. Copy the canonical template.
2. Customize the five task adapter functions.
3. Run `uv run train.py --dry-run --eval-data <smoke_eval_path>`.
4. Run `uv run train.py --eval-only --eval-data <full_eval_path>`.
5. Add training only after the eval contract is stable.

See `scaffolds/lifecycle.md` for the full rationale and taxonomy.

## Profiles

Profiles extend the template. They are documentation, not alternate template trees.

| Profile | When to use |
|---------|-------------|
| `profiles/eval.md` | Default startup for every experiment |
| `profiles/sft.md` | Add supervised fine-tuning after eval is stable |
| `profiles/dpo.md` | Add pairwise preference optimization after eval is stable |
| `profiles/grpo.md` | Add RL optimization after eval is stable |
| `profiles/opsd.md` | Add on-policy self-distillation after eval is stable |

Start from `eval.md`. Add the others only when the experiment actually needs them.
The promoted DPO profile is documentation-first: it standardizes the shared pairwise helper and resume shape without making DPO the canonical template default.

## Contract Split: Who Owns What

Use this table when deciding where a change belongs and which files must move together in one commit if the repo-wide contract shifts. For logging, artifacts, and stdout markers, also follow `AGENTS.md` -> `When you change logging, artifacts, or stdout contracts`.

| Layer | Primary locations | Owns | Does not own |
|-------|-------------------|------|--------------|
| Scaffold templates | `scaffolds/single_file_experiment/*.tpl` | Baseline directory shape, default eval/train artifact layout, baseline `write_outputs` behavior, comments pointing at profiles | Task-specific prompts, graders, or metric definitions |
| Scaffold docs | `scaffolds/README.md` | Baseline vs research artifact tables, lifecycle, template architecture, and repo-wide README reporting conventions for measured runs | Per-benchmark README prose |
| Naming spec | `scaffolds/single_file_experiment/naming.md` | Stable infrastructure helper names; promoted SFT/DPO/RL helper names once the repo adopts the shared shape | Experiment-local grader names |
| Profiles | `scaffolds/profiles/*.md` | Extension recipes, flag sketches, eval timing notes | Concrete `train.py` implementations |
| Concrete experiment | `experiments/<name>/train.py`, `README.md`, tests | Task adapters, benchmark contract, artifact/logging notes, cadence CLI, optional research JSONL, optional `analysis_manifest.json` + `ANALYSIS_MANIFEST` stdout | Cross-experiment imports |
| `$new-experiment` skill | `skills/new-experiment/SKILL.md` | Bootstrap workflow plus scaffold-owned artifact/logging guidance for new experiments | Deep long-run upgrade playbooks |
| `$new-experiment-plus` skill | `skills/new-experiment-plus/SKILL.md`, `references/*.md` | Upgrade workflow, SFT/DPO/RL checklists, tinker-cookbook field mapping, throughput/resume guidance | Canonical baseline artifact naming |

Same-commit sync:

- If you change baseline artifact names, baseline eval/train directory layout, required `run.json` keys for new scaffolds, or a promoted helper name, update the relevant templates, `naming.md`, affected profiles, any reference experiment, both skills, `experiments/README.md` if shared policy changes, and `AGENTS.md` if a hard rule changes.
- If you change the preferred data-management workflow for new experiments, update the relevant templates, profiles, `data/sources.yaml.tpl`, both skills, `experiments/README.md`, and `AGENTS.md` together so train/eval split, raw snapshots, and build-script expectations do not drift.
- If you change the promoted `autoresearch.sh` wrapper shape or its documented recipe conventions, update `autoresearch.sh.tpl`, `autoresearch.md.tpl`, `autoresearch_registry.md.tpl` when relevant, `README.md.tpl`, the matching skills/reference docs, and any touched experiment `README.md` / `autoresearch.md` / `autoresearch.sh` in the same commit. Keep the wrapper protocol aligned: objective, current recipe, search signals, mutable surface, frozen contract, evidence ownership, recovery path, and stopping rules.
- If you change the default README section flow or measured-run reporting convention for new experiments, update `README.md.tpl`, the relevant profiles (`eval.md`, `sft.md`, `dpo.md`, `grpo.md`, `opsd.md`), and any skills or reference docs that repeat that guidance in the same commit.
- If you promote the optional `analysis_manifest.json` / `ANALYSIS_MANIFEST` pattern repo-wide, update the research logging table here, `naming.md`, `AGENTS.md`, and the matching skills in the same commit.
- Keep deep tinker-cookbook-specific field mapping in `skills/new-experiment-plus/references/logging.md` so this file stays repo-neutral.

## README Reporting Convention

When an experiment `README.md` reports measured runs, keep the evidence bundle together:

- train config
- eval config
- primary result metrics
- wall-clock timing

Specific requirements:

- Eval-only baseline reruns still count as measured runs: record at least the eval config, primary metric, and wall-clock timing.
- For SFT runs, record at least `num_epochs`, `batch_size`, `learning_rate`, and `rank`.
- For non-SFT training runs, record the smallest set of training knobs needed to interpret the result inside that experiment.
- For eval timing, record the relevant `max_concurrent_requests`.
- Use wall clock consistently for reported time.
- When eval timing is batch wall-clock rather than per-run wall-clock, say so explicitly.
- When parallel vs sequential execution materially affects interpretation, say so explicitly.
- Throughput may be included as a supplementary metric, but it does not replace wall-clock timing.
- When stable result figures exist and are checked in, embed them directly in the results section instead of only pointing at the image file path.

## Template Architecture

The canonical template separates shared framework from task-local benchmark logic.

## Data Workflow

For new experiments, keep dataset management reproducible inside the experiment directory:

1. keep train and eval as separate workflows under `data/train/` and `data/eval/`
   or, for multi-dataset experiments, keep a documented dataset-family layout under `data/`
2. preserve raw snapshots when local materialization is required
3. keep download or snapshot scripts under `data/`, next to the artifacts they feed
4. keep build or adjustment scripts under `data/`, next to the artifacts they materialize
5. materialize a smoke artifact first when a cheap validation slice is practical
6. materialize the full local artifact after the smoke path is validated

The exact filenames may follow the benchmark or upstream baseline, but the split between train and eval, the provenance chain, and the ability to reconstruct the local manifests should stay explicit in `README.md` and `data/sources.yaml`.

### Shared Framework

Keep these layers structurally stable unless the scaffold contract itself changes:

- env loading, CLI, and backend compatibility
- tokenizer cache and loading
- data loading helpers such as `load_records` and `load_jsonl`
- sampling helpers such as `sample_assistant_text`, message-first variants such as `sample_assistant_message`, and `build_generation_prompt_tokens`
- artifact writing helpers such as `write_outputs`, `write_json`, and `write_jsonl`
- metric emission via `emit_metric_lines`
- `main_async` orchestration

### Task Adapters

Customize these five functions for each benchmark:

```python
normalize_eval_rows(path)
normalize_train_rows(path)
build_eval_messages(row)
grade_assistant_text(assistant_text, row)
compute_eval_metrics(predictions)
```

The template ships simple defaults. Replace them with benchmark-specific logic without moving task semantics into shared helpers.

Accepted variant: pairwise DPO eval may replace the generation-oriented `build_eval_messages(...)` / `grade_assistant_text(...)` path with pairwise scorers and a custom `run_eval(...)` that compares chosen vs rejected continuations on the same prompt. Keep the pairwise scoring rule explicit in the experiment and in `scaffolds/profiles/dpo.md`.

Naming rule: use `assistant_message` / `assistant_text` for chat outputs, and reserve `completion` for token-level suffixes or SFT target spans where Tinker already uses prompt/completion terminology.

### Render Paths: messages → tokens → loss mask

The pipeline from data to trainable tokens has three layers, and the repo supports two paths through the tokenization layer:

**Layer model:**

```
data row → [prompt construction] → chat messages → [tokenization] → token_ids → [loss masking] → training datum
```

**Path A: Local `apply_chat_template` (default for most experiments)**

Use when the conversation is simple: single-turn user→assistant, no tool calls, no thinking tokens.

```python
# Tokenization: prefer HuggingFace chat template
tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)

# Fallback when tokenizer has no chat template:
rendered = "\n\n".join(f"{msg['role']}:\n{msg['content']}" for msg in messages)
tokens = tokenizer.encode(rendered + "\n\nassistant:", add_special_tokens=True)

# Loss masking: manual prompt/completion boundary
prompt_tokens = build_generation_prompt_tokens(tokenizer, messages)
full_tokens = tokenizer.apply_chat_template([*messages, assistant_msg])
# prompt portion weight=0, completion portion weight=1
```

Experiments using this path: `opsd-aime`, `lawbench`, `chat-dpo`.

**Path B: `tinker_cookbook.renderers` (for multi-turn agent conversations)**

Use when the data has tool calls, thinking tokens, multi-turn episodes, or needs per-message loss control.

```python
from tinker_cookbook.renderers import get_renderer, TrainOnWhat
from tinker_cookbook.supervised.data import conversation_to_datum

renderer = get_renderer(renderer_name, tokenizer, model_name=base_model)
datum = conversation_to_datum(messages, renderer=renderer, max_length=max_length, train_on_what=train_on_what)
```

The renderer handles: model-specific chat template (Qwen3.5 XML tool calls, DeepSeek thinking, etc.), per-message `header`/`output` splitting for loss masking, and `TrainOnWhat` enum for fine-grained control (`LAST_ASSISTANT_MESSAGE`, `ALL_ASSISTANT_MESSAGES`, `CUSTOMIZED`, etc.).

Experiments using this path: `vitabench`.

**Decision rule:**

| Condition | Path |
|-----------|------|
| Single-turn eval or SFT, no tool calls | A (local) |
| DPO with single-assistant chosen/rejected | A (local) |
| Multi-turn agent SFT with tool calls | B (`tinker_cookbook`) |
| Model-specific thinking token handling needed | B (`tinker_cookbook`) |
| Per-message granularity loss masking needed | B (`tinker_cookbook`) |

Path B requires `tinker_cookbook` as a dependency in `pyproject.toml`. Path A has zero external dependencies beyond `transformers`.

### Runtime Flow

`main_async` owns the high-level flow:

1. load data
2. create the service client
3. dispatch to dry run, eval, or training
4. write outputs and emit metrics

The canonical template now includes a generic SFT path after eval is stable.
Benchmark-specific training policy, promoted DPO loops, richer logging, and other non-SFT variants remain explicit extension points.

## Source Experiments

The canonical scaffold is distilled from the bundled experiments:

- `experiments/fingpt` - multi-benchmark SFT with merged periodic-eval rows and cadence flags
- `experiments/lawbench` - SFT with periodic eval/checkpointing and prompt lineage
- `experiments/dapo-aime` - GRPO runtime, checkpointing, and resume
- `experiments/chat-dpo` - pairwise DPO with held-out preference eval and directory-driven same-run resume
- `experiments/opsd-aime` - OPSD self-distillation with teacher logprob advantages

## Artifact And Logging Contract

Treat the baseline scaffold and the research-grade upgrade as two layers:

- **Baseline (`$new-experiment`)** gives every new experiment the same small, readable eval snapshot.
- **Research-grade (`$new-experiment-plus`)** keeps that baseline and adds benchmark-specific or high-volume train/eval streams when long runs need better observability, recovery, or throughput than the generic scaffold-owned SFT path.

### Baseline Logging

Every baseline run should be understandable from the same default layout:

```text
<run-dir>/
├── run.json
├── console.log
└── eval/
    ├── examples.jsonl
    ├── predictions.jsonl
    └── metrics.json
```

| File | Purpose |
|------|---------|
| `run.json` | Run metadata and provenance. Write it in two phases: `status:"running"` at start, then `status:"completed"` or `status:"failed"` at the end. Include `args`, raw `argv`, shell-safe `command`, `env`, timing, lightweight git provenance when available, and nested `artifacts.eval` / `artifacts.train` pointers when present. |
| `console.log` | Tee of stdout+stderr for the whole run. |
| `eval/examples.jsonl` | Input-side eval snapshot: rendered `messages` plus the normalized `eval_row` used for that eval. |
| `eval/predictions.jsonl` | Output-side per-example predictions for the same eval snapshot. |
| `eval/metrics.json` | Aggregate metrics for the current eval snapshot. |

Also emit `METRIC name=value` lines to stdout for automation.

Run directory convention:

- `--log-path` is the run-directory flag for quick interactive runs; the wrapper-selected default path should stay visible in the wrapper itself rather than being duplicated as a second public contract.
- Formal runs should use `artifacts/runs/{mode}-{detail}-{model}-{YYYYMMDD}-{HHMMSS}`.
- Smoke runs go under `artifacts/smoke/` instead of `artifacts/runs/`; `prepare_run_dir` creates `artifacts/smoke/latest` -> run dir when the directory name contains `smoke`.
- Formal runs should not create that symlink, so parallel runs do not fight over one shared pointer.

Baseline naming rules:

- Use phase directories, not file-name prefixes: `eval/` and `train/`.
- Keep the default eval snapshot flat: `eval/examples.jsonl`, `eval/predictions.jsonl`, `eval/metrics.json`.
- Do not add an extra `main/` layer unless one run truly stores multiple named eval snapshots.
- Keep basenames role-based (`examples`, `predictions`, `metrics`, `periodic`, `checkpoints`, `batches`) so the directory already answers whether the file belongs to eval or train.

Optional `analysis_manifest.json` plus stdout `ANALYSIS_MANIFEST path=...` is not part of the default baseline template until the repo promotes it.

The canonical generic SFT path keeps that eval snapshot as the required
minimum, then opt-ins to `train/checkpoints.jsonl`, `eval/periodic.jsonl`,
streamed `train/metrics.jsonl`, and optional `train/batches.jsonl` only when
the matching cadence flags are enabled.

### Research-Grade Logging

Keep the baseline eval snapshot above. Add the following only when long runs must stay inspectable and recoverable:

| File | Purpose |
|------|---------|
| `train/metrics.jsonl` | Streamed per-step train diagnostics. SFT usually logs loss/lr/timing/throughput; DPO usually logs `dpo_loss`/accuracy/margin/lr/timing/throughput; RL usually logs reward/accuracy/format/datums/timing/throughput. |
| `train/batches.jsonl` (optional) | SFT prompt lineage or DPO pair lineage when reviewers need to see which examples reached a step. |
| `eval/periodic.jsonl` | SFT or DPO periodic eval history keyed by train step; may include bounded prediction samples. |
| `train/rollouts.jsonl` | RL rollout records with per-group rewards, correctness, advantages, and text preview. |
| `train/failures.jsonl` + `train/failures.log` | RL failure logs in structured and human-readable form. |
| `eval/metrics.jsonl` | RL periodic eval history; step-specific details can live under `eval/steps/step-NNNN/`. |
| `train/checkpoints.jsonl` | Checkpoint registry and restore source of truth. Rows should usually carry a human-readable logical `name`. SFT/DPO rows should carry `state_path`, `step`, and the next loop position (`epoch`, `batch`); RL rows should carry `state_path`, `completed_steps`, and `next_step`. `sampler_path` stays alongside those fields when later eval needs a durable sampler export, but the runtime save names behind `state_path` and `sampler_path` should stay distinct. |
| `analysis_manifest.json` (optional) | End-of-run AI/script index when the experiment explicitly implements it. |

Research-grade rules:

- Reset run-scoped append streams at the start of each fresh run unless the run is intentionally resuming: truncate/create the streams enabled by the active cadence flags, and remove disabled stream files left behind by an older run in the same directory so the file set stays exact.
- Overwrite summary files such as `run.json`, `eval/examples.jsonl`, `eval/predictions.jsonl`, and `eval/metrics.json` on each run as usual.
- Prefer `run.json` provenance fields such as `args`, raw `argv`, and shell-safe `command`.
- For SFT, mirror the information shape of upstream tinker-cookbook supervised logging while keeping this repo's local JSONL names.
- For DPO, keep the same phase-first naming and pairwise metric / preview shape as `experiments/chat-dpo`.
- For RL, keep the same phase-first naming and borrow record shape / loop structure from `experiments/dapo-aime`.
- The scaffold default keeps same-run resume directory-driven across SFT, DPO, and GRPO profiles whenever the current run directory actually has a resumable checkpoint row: rerun the same training command with the same run directory (exposed as `--log-path`). `train.py` auto-reads the latest resumable `state_path` from that run's `train/checkpoints.jsonl`, restores optimizer plus loop state from the matched row through a fresh LoRA training client and `load_state_with_optimizer(...)`, keeps the run-scoped JSONL, and appends `console.log`. No dedicated `--resume-from` flag is reserved for this default. SFT and DPO read loop state as `(step, epoch, batch)`; GRPO reads it as `(completed_steps, next_step)` from the same kind of checkpoint row.
- `--load-checkpoint-path` starts a fresh run from saved weights only. It takes effect only when the current run directory has no resumable checkpoint row, and it starts fresh append-only logs plus a fresh `console.log`. The generic scaffold SFT path only creates `train/checkpoints.jsonl` when checkpointing is actually enabled, so the minimal train-and-final-eval path can stay small while still supporting later opt-in resume.
- `experiments/dapo-aime` uses the same directory-driven training resume and `--load-checkpoint-path` behavior as the SFT/DPO experiments; `--eval-only` uses `--base-model` with a `sampler_path`. Prefer the checkpoint row dict from `get_last_resumable_checkpoint(...)` over experiment-local `ResumeLoopState` wrappers in new GRPO code.
- Do not gate automatic same-run resume on run-scoped append-only streams being exactly aligned to the last checkpoint row. SFT/DPO streams (`train/metrics.jsonl`, `train/batches.jsonl`, `eval/periodic.jsonl`) and RL streams (`train/metrics.jsonl`, `train/rollouts.jsonl`, `train/failures.jsonl`, `eval/metrics.jsonl`) may slide past the last resumable checkpoint without that being a resume failure.
- Do not treat checkpoint path text as the scaffold's restore oracle. The checkpoint row in `train/checkpoints.jsonl` is the restore contract; parsing step numbers from checkpoint names is experiment-local compatibility logic only.

Checkpoint row guidelines:

- SFT/DPO rows should record completed optimizer `step` plus the next loop position as `epoch` and `batch`, matching the tinker-cookbook supervised resume shape.
- RL rows should record `completed_steps` and `next_step`, matching the tinker-cookbook RL resume shape.
- Rows should usually carry one logical `name`, while the underlying runtime save names for the resumable state and the durable sampler export stay distinct, for example `<name>-state` and `<name>-sampler`.
- Final checkpoint rows may also carry `final: true`, but that flag does not replace the loop-state fields above.

## Runtime Naming

The canonical scaffold now uses current `mint` runtime names inside `train.py`:

- `import mint` / `from mint import types`
- `MINT_API_KEY` / `MINT_BASE_URL`
- `--mint-timeout`
- `pyproject.toml.tpl` still pins `mindlab-toolkit` plus `tinker==0.15.0` because that package currently exposes the MinT-compatible runtime surface used by the maintained experiments and scaffold code

If you are migrating older code that already imports `tinker`, the narrow bridge is
`import mint as tinker`, then point endpoint and auth wiring at `MINT_BASE_URL`
and `MINT_API_KEY`. Keep that alias local to migration work; new scaffold-derived
code should still import `mint` directly.

Concrete experiments may intentionally diverge, but the runtime choice should stay self-consistent within that experiment's `README.md`, CLI flags, env keys, and backend compatibility section.
Keep backend-specific code concentrated in that compatibility section so future migration stays localized.
