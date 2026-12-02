# Agent Guide

This repository is a monorepo of independent MinT paper and method reproductions.
The default work unit is one directory under `experiments/`.
Current work may focus on one topic such as AIME, but the repo itself is not AIME-only.
Environment setup is experiment-local: the repo root is not a shared Python project, so install dependencies from the target `experiments/<name>/` directory with `uv sync`.

## Context layers

Treat agent context as a layered system with different scopes and half-lives.

- **Global instructions / developer prompt** - long-lived reasoning discipline and evidence standards
- **This file (`AGENTS.md`)** - repo-wide structure, lifecycle, and hard rules that should stay stable across tasks
- **`experiments/<name>/AGENTS.md`** - experiment-local truth only: benchmark anchors, local command lines, wrapper semantics, data-manifest meaning, sharp edges, and any experiment-specific reporting or eval discipline; keep this stable within one experiment and do not duplicate repo-wide policy there
- **`PROMPT.md`** - the current task package; use the repo root `PROMPT.md` for repo-wide work and `experiments/<name>/PROMPT.md` for single-experiment work
- **Harness-mode prompt** - disposable unattended-execution policy injected by the runner

Keep these layers separate:

- do not turn `AGENTS.md` into a task tracker
- do not turn `PROMPT.md` into a long-lived knowledge base
- do not copy experiment-local facts into the repo root unless they truly become cross-experiment policy
- do not put benchmark anchors, current wrapper recipes, local eval/train manifest semantics, or experiment-specific reporting rules in the repo root `AGENTS.md`
- keep `README.md` and `AGENTS.md` synchronized whenever they both describe the same experiment or repo surface: `README.md` is human-facing, `AGENTS.md` is agent-facing, but benchmark anchors, canonical commands, wrapper meaning, result-status meaning, and other shared contract facts must not diverge between them

## Default workflow

1. Enter the target experiment directory.
2. Read that experiment's `AGENTS.md` if it exists, then the active `PROMPT.md`, `README.md`, and `train.py`.
3. Run `uv sync` in that experiment directory before `uv run ...`; do not assume a repo-root environment.
4. If the next step needs live MinT access, copy `../../.env.example` to the local `.env` beside the experiment entrypoint and fill `MINT_*`.
5. If the task starts from only a benchmark name, identify the target method first; default to the latest benchmark-tested method unless the user wants an exact alternative.
6. Validate the fast path first: fetch or materialize smoke data when available, then run `uv run train.py --dry-run --eval-data <smoke_eval_path>` before changing logic.
7. Validate the benchmark path with `uv run train.py --eval-only --eval-data <full_eval_path>` before changing training.
8. Only after the eval path is stable should you change training or wrappers. If the experiment ships a local autoresearch contract doc or ignored local research ledger, read that experiment's documented search contract before launching or modifying autoresearch runs.

### Environment troubleshooting

If `uv sync` fails or imports break, common patterns: torch CUDA wheel bloat (pin CPU wheels in `pyproject.toml`), missing `.env` credentials (copy from `../../.env.example`), transitive dependency import errors (check if actually needed). The standard self-check is: `uv sync` → `--dry-run` → `--eval-only`. For experiment-specific issues, check the experiment's `README.md` or `AGENTS.md`.

## Repo-wide rules

### Scope and ownership

- Keep each experiment self-contained.
- Do not import helpers from another experiment.
- Prefer editing one experiment at a time unless the task is explicitly repo-wide.
- Keep stable repo policy, scaffold contract, and repo-wide workflow in the repo root `AGENTS.md`; keep benchmark anchors, local commands, wrapper behavior, manifest meaning, and other experiment-local truth in `experiments/<name>/AGENTS.md`.
- Treat `README.md` as the human-facing entrypoint and `AGENTS.md` as the agent-facing contract. They serve different audiences, but if both files describe the same benchmark path, wrapper, status line, data meaning, or runnable command, update them together in the same change set.
- Maintained experiments should ship a local `AGENTS.md` with benchmark anchor, canonical commands, wrapper semantics, local data/eval meaning, sharp edges, and any experiment-specific reporting or eval discipline.
- Keep one shared checked-in live env template at the repo root `.env.example`; experiments and `tests/` may keep local `.env` files, but not separate checked-in `.env.example` copies.
- Keep personal machine routing, sync setup, host/path details, and local agent-tool configuration out of checked-in repo contract files; the open-source repo should document experiment commands, not one developer's execution topology.
- Client-only experiments holding real PII (currently `experiments/customer_service/`) live on internal branches such as `develop` and must never reach the open-source line (`main` and `v*` release tags). A versioned `pre-push` hook under `.githooks/` and the `Guard open-source line` CI workflow enforce this; enable the hook once per clone with `git config core.hooksPath .githooks`.
- The maintained experiment set lives in `experiments/maintained.json`; when that set changes, update the registry and the human-facing repo docs in the same change set.

### Runtime and harness contract

- `train.py` must support `--eval-only`.
- `train.py` should support `--dry-run` when possible for credential-free validation.
- `train.py` must expose `--seed` with default `42` and thread it into sampling or training randomness where applicable.
- `train.py` must print `METRIC name=value` lines for benchmark metrics.
- Keep non-performance, non-readability, non-usability runtime checks out of `train.py`; put backend diagnosis in `tests/` or a standalone test-only probe script instead.
- When reproducing a paper, GitHub repo, or any other external codebase, treat the upstream implementation as a behavioral reference, not as a structural template. Re-express the method in the current `mint-cookbook` style instead of copying the source repo layout, helper sprawl, wrapper stack, or notebook-first workflow.
- When experiments share the same workflow shape, keep the same `# ===== ... =====` section order and the same promoted helper order from `scaffolds/single_file_experiment/naming.md`; omit sections or helpers that do not apply, but do not reshuffle shared logic into different blocks.
- `uv run train.py --eval-only --eval-data <full_eval_path>` is the canonical benchmark entrypoint. If an experiment ships `autoresearch.sh` and it differs from the clean benchmark path, document that distinction in `README.md` and `autoresearch.md`.
- When an experiment separates stable rules from autoresearch policy, keep tracked docs for contract and promotion rules only; keep run-by-run search state in ignored local ledgers under `artifacts/` or another documented local path.
- Treat experimental feature additions as provisional until benchmark evidence says otherwise. If an added training objective, flag family, runtime branch, or wrapper path does not show clear value, remove it or revert it instead of letting dead ablations accumulate in the maintained contract.

### Data and reporting contract

- If an experiment has both train and benchmark-eval data, manage them as separate artifacts and separate workflows: keep the local train and eval manifests distinct, keep overlap or leakage checks explicit in code and docs, and preserve separate download or snapshot scripts plus adjustment or materialization scripts for each side.
- Prefer a split dataset layout under `data/` for single-train and single-benchmark experiments: keep train-side artifacts under `data/train/` and eval-side artifacts under `data/eval/`. Multi-dataset or multi-benchmark experiments may instead use a documented dataset-family layout such as `data/<family>/...` plus `data/benchmarks/<suite>/...`.
- Treat dataset management as a preserved local pipeline, not a one-off file drop: keep the raw snapshot directory, the download or snapshot script, the build or adjustment script, and one smoke tier under `data/`. Prefer a raw -> smoke -> full flow when feasible; document explicit exceptions in `README.md` and `data/sources.yaml`.
- If an experiment keeps provenance symlinks or references a shared corpus, keep the default train/eval files local to the experiment and make the split rule explicit in `README.md` and in code.
- In maintained experiment `README.md` files, `## Current results` should start with a `Status:` line: use `Status: \`placeholder\`` until a maintained run is actually checked, switch it to `Status: \`checked\`` only when the reported run is actually checked, and keep that line aligned with `experiments/maintained.json`.
- When an experiment `README.md` reports measured runs, keep the evidence bundle together: train config, eval config, result metrics, and wall-clock timing. For SFT runs, record at least `num_epochs`, `batch_size`, `learning_rate`, and `rank`; for eval timing, record the relevant `max_concurrent_requests` and whether the number is batch or per-run wall clock.
- Keep reported metrics comparable within one recipe. A loss or score ranks versions only inside a fixed (base model, dataset, eval/judge contract) cell; do not compare absolute values across model families, across datasets, or across a frozen-contract change (judge prompt, split, or metric redefinition). When the contract changes, retire the prior numbers as not-comparable rather than presenting them on one axis. When comparing across datasets is unavoidable, report improvement over the per-cell pretrained baseline rather than absolute loss, since absolute NLL is confounded by token load.
- If an algorithm change, hypothesis, or autoresearch version is motivated by a specific paper, record the paper title in the experiment's tracked bookkeeping files when you document that change or result. At minimum, include the paper title in the relevant `autoresearch.md` / `autoresearch_registry.md` entry; if the paper motivation is reflected in reported maintained results or experiment docs, keep `README.md` synchronized as well.
- Keep one analyzed result's bookkeeping in one change set: if a result row, registry entry, search-state update, or README evidence-bundle detail is added immediately after the result-recording commit, amend or fold it into that same commit instead of leaving a follow-up cleanup commit.
- After each completed autoresearch version that yields a meaningful comparison point, record its metrics and artifact paths in the experiment's bookkeeping files before moving on. At minimum, update the experiment-root `results.tsv` and the experiment's autoresearch bookkeeping files such as `autoresearch.md` and `autoresearch_registry.md` when that experiment uses them. Do not leave usable version data only in chat, `LOG.md`, or transient run output.
- Optional **AI-native** aid: an experiment may emit a single-line **`ANALYSIS_MANIFEST path=…`** stdout marker and write **`analysis_manifest.json`** under `--output-dir`; if that filename or marker becomes a repo-wide contract, update `scaffolds/README.md`, `naming.md`, skills, and this file in the same change set.

### Docs and task-package contract

- For repo-wide work, put the active task package in the repo root `PROMPT.md`. For single-experiment work, prefer `experiments/<name>/PROMPT.md`.
- Keep `PROMPT.md` focused on objective, workbench, context, tasks, and constraints; remove or rewrite it when the task package changes materially.
- Keep docs and code in sync. No behavior-only commits for logging, artifact, or stdout-contract changes.
- Store the main `results.tsv` attempt ledger at the corresponding experiment root (`experiments/<name>/results.tsv`), not under `artifacts/`; use `artifacts/research/` for run-by-run notes, probes, and investigation summaries.
- After finishing an `autoresearch` iteration series or closing an experiment phase, run a documentation sync pass before calling the work done: update the experiment `README.md`, local `AGENTS.md`, `autoresearch.md`, `autoresearch_registry.md`, experiment-root `results.tsv`, figures, and any maintained-experiment registry/status fields that report the same results or contract.
- When reporting autoresearch progress or conclusions in chat, include a compact comparison table for the current valuable versions directly in the response instead of only describing them in prose. "Valuable versions" means the baseline, the current best checked version, and any other versions that materially changed the frontier, exposed a tradeoff, or remain plausible candidates. Keep this table in chat output; do not treat the chat table as a substitute for updating the tracked bookkeeping files.
- Use `scaffolds/README.md` -> `Contract split: who owns what` as the primary sync checklist. Typical touch sets are scaffold docs and templates, `scaffolds/single_file_experiment/naming.md`, `scaffolds/profiles/`, `skills/new-experiment*`, `experiments/README.md`, this file, and the concrete experiment docs/code/tests that implement the behavior.

## Project harness rules

For repo-wide or new-experiment work, treat `scaffolds/` as the harness source of truth.

- Start new experiments from the canonical single-file template under `scaffolds/single_file_experiment/`.
- Start every new experiment from `scaffolds/profiles/eval.md`.
- For external reproductions, rewrite the runnable code into the current cookbook harness instead of vendoring or lightly patching the upstream repo structure. Preserve method semantics and benchmark behavior, but make the local experiment look and operate like a native `mint-cookbook` experiment.
- Do not look for a preset layer; `scaffolds/profiles/` is the only specialization layer.
- Add `scaffolds/profiles/sft.md`, `scaffolds/profiles/dpo.md`, `scaffolds/profiles/grpo.md`, or `scaffolds/profiles/opsd.md` only after the eval path is stable.
- The promoted DPO profile is documentation-first: use `scaffolds/profiles/dpo.md` to standardize pairwise preference training without turning DPO into the canonical template default.
- Keep the experiment runtime single-file: `experiments/<name>/train.py`.
- Preserve stable helper names when the behavior is the same across experiments.
- If two experiments need the same helper shape, update the canonical scaffold instead of letting both drift.
- Prefer promoting reusable patterns into `scaffolds/` rather than creating a fourth local style.
- **Baseline** experiments (`$new-experiment`): keep logging to the minimal artifact set in `scaffolds/README.md` (the scaffold-owned eval snapshot files + `METRIC` lines). **Research-grade** harnesses (`$new-experiment-plus`): when they add run-scoped training JSONL (`eval/periodic.jsonl`, `train/checkpoints.jsonl`, streamed `train/metrics.jsonl`, optional prompt-lineage `train/batches.jsonl`, RL stream logs, …), those files must stay **run-scoped** on reused `--output-dir` (truncate at fresh-run entry unless intentionally resuming); when `train/batches.jsonl` is present, prefer storing only the first few prompt rows per completed step unless the experiment needs the full batch; see `scaffolds/README.md`.
- Keep task-specific logic local: prompts, graders, reward functions, tool semantics, and dataset mapping still belong in the concrete experiment.
- In code, prefer the current maintained `mint` runtime surface for new scaffold-derived experiments and keep runtime naming consistent across code, `.env`, CLI flags, and README wording.
- The standard development sequence is: **get the experiment working on `mint` first** (dry-run, eval-only, then training if applicable). Do not start a new scaffold-derived experiment from a tinker-first runtime skeleton unless the concrete experiment documents that exception explicitly.

## Experiment index

<!-- maintained-experiments:start -->
- `chat-dpo`: pairwise chat DPO reproducing the tinker-cookbook recipe on hhh/helpsteer3/ultrafeedback with held-out preference eval
- `dapo-aime`: direct GRPO on DAPO-Math-17k with an AIME 2024 benchmark plus AIME 2025/2026 eval manifests
- `fingpt`: FinGPT reproduction scaffold with Fineval + sentiment eval and an SFT path
- `lawbench`: LawBench benchmark-first scaffold with a maintained LoRA SFT line
- `opsd-aime`: on-policy self-distillation (OPSD) on AIME 2024/2025/2026 plus an HMMT25 diagnostic split, with a numbered autoresearch line
<!-- maintained-experiments:end -->
