# opsd-aime agent notes

## Scope

- This file owns experiment-local contract only: benchmark target, evidence classes, canonical commands, wrapper semantics, reporting discipline, and OPSD-AIME-specific sharp edges.
- Repo-wide workflow, shared doc ownership, scaffold policy, and shared harness rules belong to the repo-root `AGENTS.md`; do not restate or mutate them here.
- The active autoresearch line has been reset to a fresh `v0, v1, ...` namespace. Archived `mean@16` runs are background evidence only, not active baselines or version numbers.

## Experiment contract

- Base model: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- Full benchmark eval target: `data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl`
- Full-AIME aggregate includes AIME2024, AIME2025, and AIME2026 only.
- HMMT25 is reported separately and never averaged into full-AIME.
- Full eval sampling: `eval_num_samples=32`, `eval_temperature=0.6`, `eval_top_p=0.95`, `eval_top_k=-1`, `eval_max_tokens=32768`.
- Primary benchmark metric: full-AIME `mean@32`.
- Companion benchmark metrics: `pass@32`, `cons@32`.
- Proxy eval during training: `data/eval/train_eval_30.jsonl`, `train_eval_num_samples=16`, `eval_temperature=0.6`; report proxy `mean@16`.
- Always record `AIME2024 mean@32`, `AIME2025 mean@32`, `AIME2026 mean@32`, and `HMMT25 mean@32` on final confirmation runs.
- Do not compare restart `mean@32` results directly against archived `mean@16` results except as qualitative background.
- `data/eval/smoke.jsonl` is validation-only and is not a benchmark claim.
- `data/eval/full.jsonl` is a compatibility alias for the AIME 2024 manifest only. New docs, wrappers, and commands should use the year-named eval files directly.

## Fixed training contract

- Restart baseline: vanilla OPSD with fixed teacher and `--teacher-reason-first`.
- Default train data: `data/train/full.jsonl`.
- Maintained train knobs: `rank=64`, `learning_rate=5e-6`, `grad_clip=0.1`, `train_steps=100`, `train_batch_size=32`, `train_max_tokens=1024` for v1.
- Train rollout sampling is fixed for this restart: `train_temperature=1.1`, `train_top_p=0.95`, `train_top_k=20`.
- Do not tune `train_temperature`, `train_top_p`, or `train_top_k` unless the experiment contract is explicitly reopened.
- Search rollout length, checkpoint selection, objective/code hypotheses, entropy behavior, and optimizer settings instead.

## Evidence classes

Keep four evidence classes separate in execution and reporting:

- benchmark confirmation: clean `--eval-only` reruns on the year-named AIME manifests plus separate HMMT25
- proxy search: periodic `data/eval/train_eval_30.jsonl` checkpoints used to rank or prune candidate lines
- runtime control: `--dry-run`, live smoke tests, and short control runs used to judge backend health
- recovery path: explicit state-path evals, sampler rechecks, and resume probes used for diagnosis

Treat proxy results as search evidence only. A proxy win is not a benchmark claim; run the clean benchmark path only for promising checkpoints selected from proxy evidence.

If a benchmark-confirmation run is already conclusively below the canonical best on the completed AIME splits, it is acceptable to stop the remaining datasets early and move to the next version instead of forcing a full 4-split completion. Only do this when the completed splits are enough to support a discard decision under the current search contract; do not relabel the partial evidence as a full confirmation run.

## Reporting matrix

- Treat each research version as unfinished until its outcome is written to the owning autoresearch docs.
- Before launching the next version, finish the previous version's bookkeeping in the same work cycle.
- Keep one analyzed version's bookkeeping in one change set: if a result row, registry entry, search-state update, or README evidence bundle is added after the initial commit, amend or fold it into that same result-recording commit instead of leaving a follow-up cleanup commit.
- If a version is stopped early after partial benchmark evidence, write the stop reason before launching the next version. Record which datasets completed, which datasets were skipped or unfinished, and whether the stop was an intentional discard gate or an infra/runtime failure.
- Update these files after a version reaches an analyzed decision:
  - `results.tsv`: one machine-readable row per analyzed restart version
  - `autoresearch_registry.md`: the attempt record, metrics, artifacts, and decision
  - `artifacts/research/*.md`: structural investigations, incident notes, or diagnoses that explain the decision
- For partial benchmark rows in `results.tsv`, leave missing split fields blank and make the partial scope explicit in `autoresearch_registry.md` and `README.md`; do not invent a synthetic full-AIME or HMMT25 result from incomplete coverage.
- Update `autoresearch.md` when maintained search state changes: locked baseline, canonical best, next-version pointer, search defaults, gates, or durable diagnostic summary.
- `README.md` is the human-facing summary. Keep it synchronized when benchmark contract, wrapper meaning, result-status meaning, checked current results, or evidence-bundle fields change.
- The old archived `v1`-`v27` results must not be copied back into active ledgers. Refer to them only as archived evidence for prioritization.

## Canonical commands

```bash
cd experiments/opsd-aime
uv sync
uv run train.py --dry-run --train-data data/train/smoke.jsonl --eval-data data/eval/smoke.jsonl
uv run train.py --eval-only --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl --eval-num-samples 32 --eval-temperature 0.6 --eval-top-p 0.95 --eval-top-k -1 --eval-max-tokens 32768 --base-model Qwen/Qwen3-30B-A3B-Instruct-2507
uv run python -m unittest tests.test_train
bash autoresearch.sh <overrides>
```

## Wrapper semantics

- `autoresearch.sh` is a thin vanilla OPSD v1 wrapper with fixed defaults plus passthrough overrides.
- `train.py` parser defaults match the restart contract for reportable runs; smoke and validation runs should pass explicit low-cost overrides.
- `--log-path` is the maintained run-directory surface. Same-run resume happens automatically from `train/checkpoints.jsonl`; `--load-checkpoint-path` is a separate weight-only load path.
- Checkpoint confirmation: a checked benchmark claim comes from a fresh eval-only rerun on a saved sampler, `uv run train.py --eval-only --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl --base-model <sampler_path>`; `--load-checkpoint-path` is the weight-only restart path, not the eval-confirmation path.
- The wrapper accepts an explicit `--log-path` override and strips it before forwarding the remaining args.
- Use `bash autoresearch.sh <overrides>` as the default launch path for maintained OPSD-AIME runs.
- Do not hand-roll `nohup uv run train.py ... > *.console.log 2>&1 &` launches unless intentionally doing a one-off recovery probe.
- If the base run slug changes, update the wrapper's default run slug in the same change set.
- Training-time proxy eval emits `PROXY_METRIC ...` lines; reserve plain `METRIC ...` lines for final benchmark confirmation output.

## Sharp edges

- Keep the year-named eval manifests explicit. Do not collapse the maintained eval target back into `full.jsonl` or an AIME24-only shorthand.
- `data/eval/train_eval_30.jsonl` is a noisy proxy. It fixes membership at 10 questions per year, so a one-question swing is not enough evidence.
- `train_batch_size` means prompt rows per MinT train step, not HuggingFace per-device microbatch.
- Multi-sample eval must use `eval_num_samples` individual `num_samples=1` requests per question, not a single `num_samples=N` request.
- Do not let eval share live mutable training state. Saved-sampler periodic proxy eval may overlap later train steps, but live-state train/eval overlap is a contract bug.
- When autoresearch edits `train.py`, treat the change as hypothesis work: keep it uncommitted while testing, commit only after positive evidence, and revert failed hypotheses instead of leaving dead code.
- Current default for live training/autoresearch runs: `--max-concurrent-requests 128`. If mint rate limits recur, explicitly lower it to `--max-concurrent-requests 1` with `--mint-timeout 180`.
