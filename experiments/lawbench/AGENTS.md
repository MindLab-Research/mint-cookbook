# lawbench agent notes

## Scope

- This file owns experiment-local contract only: benchmark target, evidence classes, canonical commands, and LawBench-specific sharp edges.
- Repo-wide workflow, shared doc ownership, scaffold policy, and shared harness rules belong to the repo-root `AGENTS.md`; do not restate or mutate them here.

## Experiment contract

- The only reportable benchmark target is `eval_lawbench_avg` on `data/eval/full.jsonl`.
- `data/eval/smoke.jsonl`, `data/eval/train_eval_200.jsonl`, and `data/eval/train_eval_1000.jsonl` are validation or search aids, not final benchmark claims.
- Keep four evidence classes separate in both execution and reporting:
  - benchmark confirmation: clean `--eval-only --eval-data data/eval/full.jsonl --base-model <sampler_path>` reruns
  - proxy search: `train_eval_1000` and occasional `train_eval_200` slices for ranking or pruning
  - runtime control: smoke runs, `max_steps=1`, and test probes used to judge backend health
  - recovery path: sampler rehydration or checkpoint-reload flows used for diagnosis
- Keep `--eval-data` explicit. Use smoke for local dry-run validation, `train_eval_1000` for the maintained proxy line, `train_eval_200` only as a cheap prescreen, and `full.jsonl` for benchmark confirmation.
- Treat proxy results as search evidence only. A proxy win is not a benchmark claim; run the clean full benchmark path only for promising checkpoints selected from proxy evidence.
- For `autoresearch.sh`, keep periodic eval on `--train-eval-data` and final reporting on `--eval-data`; do not collapse proxy periodic eval into final full-benchmark eval.
- The current `autoresearch.sh` wrapper is the public `DISC-Law-SFT` control on `data/train/full.jsonl` with the `v23` hyperparameter recipe; treat it as control evidence, not as an automatically numbered new search version.
- `train.py` defaults `--train-data` to `data/train/full.jsonl`; wrapper-specific train-manifest overrides are wrapper policy, not experiment contract.
- `--log-path` is the run-directory flag for `train.py`. `autoresearch.sh` honors an explicit `--log-path` override and otherwise falls back to its internal default stamp-based path. `--output-dir` belongs only to dataset materialization scripts that define it.
- Treat runtime, infra, export, and recovery failures as non-recipe evidence until the relevant control path passes on the active environment.
- Automatic same-run resume follows the repo-standard same-`--log-path` contract.
- Use `--load-checkpoint-path` only for fresh weight-only starts or diagnosis; it is not same-run resume.
- Keep same-run resume, fresh weight-only loads, and clean sampler-path benchmark confirmation as three distinct flows in both docs and commands.
- When autoresearch edits `train.py`, treat the change as hypothesis work: keep it uncommitted while testing, commit only after positive evidence, and revert failed hypotheses instead of leaving dead code or commit/revert churn.

## Reporting matrix

- Treat each research version as unfinished until its outcome is written to the owning autoresearch docs.
- Before launching the next version, finish the previous version's bookkeeping in the same work cycle.
- Only versions that produce interpretable recipe evidence belong in the main numbered comparison chain. If a launch dies before step-1 metrics or before any comparable proxy/full eval signal exists, treat it as runtime evidence, not as a completed research version.
- Update these files immediately after a version reaches an analyzed decision (`discard`, `hold`, `promote`, `confirm_failed`, or equivalent):
  - `results.tsv`: one machine-readable row per analyzed version
  - `autoresearch_registry.md`: the full attempt record, metrics, artifacts, and decision
  - `artifacts/research/*.md`: any structural investigation, incident note, or diagnosis that explains the decision
- For pure runtime blockers or infrastructure incidents with no recipe result, keep the tracked record minimal: one short note in `autoresearch_registry.md` or `artifacts/research/` pointing to the failing artifacts and the blocking error. Do not add a normal comparison row to `results.tsv`, do not treat the incident as a frontier candidate, and do not let it crowd the maintained version chain.
- Update `autoresearch.md` only when the maintained search state changes:
  - canonical best / frontmatter
  - maintained version chain
  - search defaults or gates
  - next-version pointer
  - durable diagnostic summary that should steer future search
- `README.md` is not part of routine autoresearch bookkeeping. Leave it unchanged during normal version-to-version updates, even when a new canonical best is found.
- Update `README.md` only as an explicit manual sync step after the autoresearch docs above are already consistent, or when the user explicitly asks for that human-facing summary refresh.
- The maintained research chain currently runs through `v28`; `v24` is the cleaned-scorer accounting contract, and `v25`-`v28` are legal-consultation composites that failed the final gate.

## Canonical commands

```bash
cd experiments/lawbench
uv sync
uv run train.py --dry-run --eval-data data/eval/smoke.jsonl
uv run train.py --eval-only --eval-data data/eval/full.jsonl --base-model Qwen/Qwen3-4B-Instruct-2507
uv run python -m unittest tests.test_train
bash autoresearch.sh
```

## Sharp edges

- Keep `data/train/full.jsonl` and `data/eval/full.jsonl` as separate local pipelines with explicit overlap checks.
- `data/train/full.jsonl` intentionally preserves source-level duplicates from `DISC-Law-SFT`; repeated prompts are not, by themselves, evidence of a resume bug.
- The official scorer under `third_party/lawbench_official/evaluation/` is part of the benchmark contract. Keep its task ordering and aggregation intact.
- The official scorer writes local scratch files under `third_party/lawbench_official/evaluation/utils/`; keep them ignored by git and sync tooling.
- Concurrent LawBench eval processes share scorer-side scratch space, so overlapping runs must serialize around scoring rather than treat scorer corruption as recipe evidence.
