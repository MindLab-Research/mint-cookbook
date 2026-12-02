# lawbench

This directory is a self-contained MinT experiment for LawBench.
It keeps one fixed local benchmark contract, one tracked numbered 4B LoRA SFT research lineage (`v1` -> `v28` in `autoresearch.md` / `autoresearch_registry.md`, current canonical best `v24`), and one current runnable wrapper entrypoint. Larger-model runs (30B/235B) are kept as single-shot reference experiments, not as numbered 4B versions.

## Benchmark contract

- Reportable benchmark: `data/eval/full.jsonl`
- Maintained search proxy: `data/eval/train_eval_1000.jsonl`
- Optional cheap prescreen: `data/eval/train_eval_200.jsonl`
- Base model: `Qwen/Qwen3-4B-Instruct-2507`
- Primary metric: `METRIC eval_lawbench_avg=...`
- Canonical benchmark confirmation path:
  - `uv run train.py --eval-only --eval-data data/eval/full.jsonl --base-model <sampler_path>`
- Current wrapper entrypoint:
  - `bash autoresearch.sh`
- current wrapper contract: `Qwen3-4B-Instruct + SFT on data/train/full.jsonl + background periodic train_eval_1000 + final full eval + 120 steps`
- `autoresearch.sh` accepts an explicit `--log-path` override; otherwise it uses the control-line default stamp-based path. The wrapper strips any duplicate `--log-path` from passthrough args before invoking `train.py`.

## Qwen3-4B-Instruct + SFT comparison

- family: `control_fulljsonl_v23recipe_step120`
- train data: `data/train/full.jsonl`
- train config: `num_epochs=1, batch_size=256, learning_rate=1e-4, rank=16, max_steps=120, lr_schedule=cosine`
- training artifact: `artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-4b-20260508-134556`
- selected checkpoint step: `120`
- periodic eval on `train_eval_1000`: `0.5070`
- original-scorer benchmark confirm artifact: `artifacts/runs/eval-full-control-disc-lawsft-v23recipe-step120-confirm-20260508-2048`
- original-scorer `eval_lawbench_avg=0.4712` on `data/eval/full.jsonl`
- original-scorer delta vs base model full: `+0.0085` (`0.4712 - 0.4628`)
- original-scorer delta vs v23 checked best: `-0.0367` (`0.4712 - 0.5079`)
- cleaned-scorer confirm artifact: `artifacts/runs/eval-full-control-disc-lawsft-v23recipe-step120-cleanedscorer-20260512-1101`
- cleaned-scorer `eval_lawbench_avg=0.4914` on `data/eval/full.jsonl`
- cleaned-scorer delta vs base model full: `+0.0122` (`0.4914 - 0.4793`)
- cleaned-scorer delta vs v24 checked best: `-0.0477` (`0.4914 - 0.5391`)
- note: this is a baseline-style control on `data/train/full.jsonl`, not a new numbered search version and not the same family as `v23_weighted_aligned_120step`

- latest rerun note: the 2026-05-08 `data/train/full.jsonl` control stalled inside the wrapper before benchmark confirm; checked evidence therefore comes from the separate eval-only full confirm `artifacts/runs/eval-full-control-disc-lawsft-v23recipe-step120-confirm-20260508-2048`, with the cleaned-scorer accounting rerun materialized at `artifacts/runs/eval-full-control-disc-lawsft-v23recipe-step120-cleanedscorer-20260512-1101`
- numbered research lineage and promotion decisions live in `autoresearch.md`, `autoresearch_registry.md`, and `results.tsv`; the current wrapper should not be read as an automatically numbered new version

The official scorer under `third_party/lawbench_official/evaluation/` is part of the benchmark contract.
`train.py` evaluates one official task at a time and aggregates the resulting task scores into:

- `eval_lawbench_avg`
- `eval_mem_avg`
- `eval_understanding_avg`
- `eval_application_avg`
- `eval_abstention_rate`

## Quickstart

The fastest repo-local order is:

1. sync the environment and set `MINT_*`
2. run the credential-free dry-run smoke path with `--eval-data data/eval/smoke.jsonl`
3. run a base-model `--eval-only` smoke check before the full benchmark
4. run the wrapper (`bash autoresearch.sh`) for an SFT search run, or a manual SFT command
5. confirm a saved sampler with `uv run train.py --eval-only --eval-data data/eval/full.jsonl --base-model <sampler_path>`

```bash
cd experiments/lawbench
uv sync
cp ../../.env.example .env  # if needed, then fill MINT_BASE_URL and MINT_API_KEY
uv run train.py --dry-run --eval-data data/eval/smoke.jsonl
```

## Canonical commands

```bash
cd experiments/lawbench
uv sync
uv run train.py --dry-run --eval-data data/eval/smoke.jsonl
uv run train.py --eval-only --eval-data data/eval/full.jsonl --base-model Qwen/Qwen3-4B-Instruct-2507
uv run python -m unittest tests.test_train
bash autoresearch.sh
```

Evaluate a saved sampler checkpoint:

```bash
uv run train.py --eval-only \
  --eval-data data/eval/full.jsonl \
  --base-model '<sampler_path>'
```

## Data contract

| Split | Path | Role |
| --- | --- | --- |
| eval smoke | `data/eval/smoke.jsonl` | local validation only |
| eval full | `data/eval/full.jsonl` | final benchmark |
| eval proxy small | `data/eval/train_eval_200.jsonl` | cheap prescreen only |
| eval proxy large | `data/eval/train_eval_1000.jsonl` | maintained search proxy |
| train smoke | `data/train/smoke.jsonl` | local validation only |
| train full | `data/train/full.jsonl` | canonical train artifact |

Keep train and eval as separate local pipelines with separate raw snapshots, build scripts, and overlap checks.
Data materialization details live in `data/README.md`.

## Current results

Status: `checked`

- Canonical 4B numbered best: `v24` (cleaned-scorer accounting on the `v23` step-100 sampler), `eval_lawbench_avg=0.5391` on `data/eval/full.jsonl`, vs `0.4793` base and `0.4914` SFT control.
- 4B numbered research line runs `v1` -> `v28`; `v25`-`v28` did not beat `v24`. Larger-model runs (30B/235B) are single-shot reference experiments, not numbered 4B versions.
- The table below keeps the main comparison points aligned to the current benchmark contract. For the 4B rows, the cleaned-scorer values are the right comparison set against `v24`; for the 30B and 235B SFT rows, treat the runs as baseline-style reference evidence rather than numbered search versions.

## Model comparison table

All rows use `data/eval/full.jsonl` and `eval_lawbench_avg` unless stated otherwise.

| Model / run | Role | Key config | `eval_lawbench_avg` | Companion metrics | Artifact |
| --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | Base | `eval_only, max_concurrent_requests=32, mint_timeout=3600` | `0.5376` | `eval_mem_avg=0.5556`, `eval_understanding_avg=0.4578`, `eval_application_avg=0.6327`, `eval_abstention_rate=0.0180` | `artifacts/runs/eval-base-qwen3-30b-20260515-013000-r32` |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | SFT control | `num_epochs=1, batch_size=256, learning_rate=1e-4, rank=16, max_steps=120, lr_schedule=cosine` | `0.5605` | `eval_mem_avg=0.5596`, `eval_understanding_avg=0.5027`, `eval_application_avg=0.6331`, `eval_abstention_rate=0.0121` | `artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-30b-20260516-013000-bs32` |
| `Qwen/Qwen3-235B-A22B-Instruct-2507` | Base | `eval_only, max_concurrent_requests=128, mint_timeout=600` | `0.5944` | `eval_mem_avg=0.6679`, `eval_understanding_avg=0.5168`, `eval_application_avg=0.6729`, `eval_abstention_rate=0.0092` | `artifacts/runs/eval-base-qwen3-235b-20260514-235000` |
| `Qwen/Qwen3-235B-A22B-Instruct-2507` | SFT control | `num_epochs=1, batch_size=8, learning_rate=1e-4, rank=16, max_steps=120, lr_schedule=cosine` | `0.6113` | `eval_mem_avg=0.6953`, `eval_understanding_avg=0.5404`, `eval_application_avg=0.6789`, `eval_abstention_rate=0.0081` | `artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-235b-20260517-013930-bs8-tmux` |
| `Qwen/Qwen3-4B-Instruct-2507` | Base | `eval_only, max_concurrent_requests=128, mint_timeout=600` | `0.4793` | `eval_mem_avg=0.3773`, `eval_understanding_avg=0.4338`, `eval_application_avg=0.5615`, `eval_abstention_rate=0.0173` | `artifacts/runs/eval-base-qwen3-4b-full-cleanedscorer-20260512-1101` |
| `Qwen/Qwen3-4B-Instruct-2507` | SFT control | `num_epochs=1, batch_size=256, learning_rate=1e-4, rank=16, max_steps=120, lr_schedule=cosine` | `0.4914` | `eval_mem_avg=0.4105`, `eval_understanding_avg=0.4622`, `eval_application_avg=0.5482`, `eval_abstention_rate=0.0187` | `artifacts/runs/eval-full-control-disc-lawsft-v23recipe-step120-cleanedscorer-20260512-1101` |
| `Qwen/Qwen3-4B-Instruct-2507` | SFT checked best (`v10`) | `num_epochs=1, batch_size=256, learning_rate=1e-4, rank=16, max_steps=80, lr_schedule=cosine` | `0.4889` | `eval_mem_avg=0.4069`, `eval_understanding_avg=0.4969`, `eval_application_avg=0.5469`, `eval_abstention_rate=0.0134` | `artifacts/runs/eval-full-v10-step40-confirm-20260507-044221` |
| `Qwen/Qwen3-4B-Instruct-2507` | SFT-AR checked best (`v24` cleaned scorer) | `num_epochs=1, batch_size=256, learning_rate=1e-4, rank=16, max_steps=120, lr_schedule=cosine` | `0.5391` | `eval_mem_avg=0.4172`, `eval_understanding_avg=0.5553`, `eval_application_avg=0.5493`, `eval_abstention_rate=0.0135` | `artifacts/runs/eval-full-v24-step100-cleanedscorer-confirm-20260512-1101` |

Short note on `v24`:

- `v24` is a cookbook evaluation bugfix version, not a new training run.
- Before opening a fresh `v24` recipe, an autoresearch scorer audit found that the LawBench official scorer path was consuming raw `assistant_text` instead of cleaned final-answer text.
- Re-scoring the existing `v23` full-confirm predictions under the fixed path moved the same checkpoint from `0.5079` to `0.5391` on `data/eval/full.jsonl`.
- The detailed evidence bundle is `artifacts/research/investigation_v24_cleaned_scorer_bugfix_20260511.md` plus `artifacts/research/cleaned_scorer_recompute_20260510.json`.

Short note on `v25`:

- `v25` is the merged legal-consultation-basis composite on top of `data/train/v22_weighted_aligned.jsonl`, built as `data/train/v25_legal_consultation_basis.jsonl`.
- Training artifact: `artifacts/runs/sft-v25-legal-consultation-basis-async2-20260511-122106`
- Train config: `num_epochs=1, batch_size=256, learning_rate=1e-4, rank=16, max_steps=120, lr_schedule=cosine`
- Periodic proxy peaked at step 120 with `eval_lawbench_avg=0.5631680261061187`, but the final cleaned full eval landed at `eval_lawbench_avg=0.5206`
- Companion full-eval metrics: `eval_mem_avg=0.4147`, `eval_understanding_avg=0.5492`, `eval_application_avg=0.5113`, `eval_abstention_rate=0.0181`
- Decision: `discard_full_gate_fail`
- Diagnostic: the high-confidence legal-consultation basis slice is useful only as a merge candidate; by itself it is too small for `batch_size=256`, and the merged run still regressed on the final full benchmark

Short note on `v26`-`v28`:

- `v26` (`data/train/v26_legal_consultation_basis.jsonl`) spiked to step-40 proxy `0.5749`, but the completed wrapper run finished at full `eval_lawbench_avg=0.5154` with `eval_mem_avg=0.4144`, `eval_understanding_avg=0.5274`, `eval_application_avg=0.5256`, and `eval_abstention_rate=0.0304`; decision: `discard_full_gate_fail`
- `v27` (`data/train/v27_legal_consultation_format_aligned.jsonl`) reached 19/20-task full `0.5308` before a `429 rate_limited` failure on `3-8`; the standalone `3-8` confirm scored `0.2023`, yielding merged full `0.5144`; decision: `discard_full_gate_fail`
- `v28` (`data/train/v28_legal_consultation_format_tight.jsonl`) kept the proxy competitive through step 120 (`0.5666`, with a step-80 peak of `0.5679`) but still finished at full `eval_lawbench_avg=0.5155`; companion metrics were `eval_mem_avg=0.4151`, `eval_understanding_avg=0.5206`, `eval_application_avg=0.5342`, `eval_abstention_rate=0.0222`, and `3-8 legal-consultation=0.1725`; decision: `discard_full_gate_fail`

Qwen3-235B-Instruct (Base) result:

- family: `base-model`
- checkpoint: `Qwen/Qwen3-235B-A22B-Instruct-2507`
- eval data: `data/eval/full.jsonl`
- eval config: `eval_only, eval_max_tokens=1024, max_concurrent_requests=128, mint_timeout=600`
- wall clock: `6016.3s`
- artifact: `artifacts/runs/eval-base-qwen3-235b-20260514-235000`
- `eval_lawbench_avg=0.5944` on `data/eval/full.jsonl`
- companion metrics: `eval_mem_avg=0.6679`, `eval_understanding_avg=0.5168`, `eval_application_avg=0.6729`, `eval_abstention_rate=0.0092`

Qwen3-235B-Instruct (Control) result:

- family: `disc_lawsft_fulljsonl_v23recipe_control_235b`
- checkpoint: `Qwen/Qwen3-235B-A22B-Instruct-2507`
- train data: `data/train/full.jsonl`
- train config: `num_epochs=1, batch_size=8, learning_rate=1e-4, rank=16, max_steps=120, lr_schedule=cosine`
- train artifact: `artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-235b-20260517-013930-bs8-tmux`
- train wall clock: `12805.5s`
- full run wall clock: `18883.5s`
- `eval_lawbench_avg=0.6113` on `data/eval/full.jsonl`
- companion metrics: `eval_mem_avg=0.6953`, `eval_understanding_avg=0.5404`, `eval_application_avg=0.6789`, `eval_abstention_rate=0.0081`
- periodic proxy trajectory on `data/eval/train_eval_1000.jsonl`: step20 `0.6584`, step40 `0.6647`, step60 `0.6687`, step80 `0.6786`, step100 `0.6734`, step120 `0.6727`
- note: the final full benchmark beats the 235B base by `+0.0170`, but the proxy/full gap remains substantial

Qwen3-30B-Instruct (Base) result:

- family: `base-model`
- checkpoint: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- eval data: `data/eval/full.jsonl`
- eval config: `eval_only, eval_max_tokens=1024, max_concurrent_requests=32, mint_timeout=3600`
- wall clock: `14282.7s`
- artifact: `artifacts/runs/eval-base-qwen3-30b-20260515-013000-r32`
- `eval_lawbench_avg=0.5376` on `data/eval/full.jsonl`
- companion metrics: `eval_mem_avg=0.5556`, `eval_understanding_avg=0.4578`, `eval_application_avg=0.6327`, `eval_abstention_rate=0.0180`

Qwen3-4B-Instruct (Base) result:

- family: `base-model`
- checkpoint: `Qwen/Qwen3-4B-Instruct-2507`
- eval data: `data/eval/full.jsonl`
- eval config: `eval_only, eval_max_tokens=1024, max_concurrent_requests=128, mint_timeout=600`
- wall clock: `1655.1s`
- original-scorer artifact: `artifacts/runs/eval-base-qwen3-4b-full-20260505-0138`
- original-scorer `eval_lawbench_avg=0.4628` on `data/eval/full.jsonl`
- cleaned-scorer artifact: `artifacts/runs/eval-base-qwen3-4b-full-cleanedscorer-20260512-1101`
- cleaned-scorer `eval_lawbench_avg=0.4793` on `data/eval/full.jsonl`
- `eval_lawbench_avg=0.4920` on `data/eval/train_eval_1000.jsonl`

Qwen3-4B-Instruct (SFT) result:

- family: `qwen3b-sft-ar-control-disc-lawsft-v23recipe-step120`
- train data: `data/train/full.jsonl`
- recipe: `lr=1e-4, rank=16, batch_size=256, max_steps=120, lr_schedule=cosine`
- selected checkpoint step: `120`
- proxy trajectory on `data/eval/train_eval_1000.jsonl`: step120 `0.5070`
- original-scorer clean confirm artifact: `artifacts/runs/eval-full-control-disc-lawsft-v23recipe-step120-confirm-20260508-2048`
- eval data: `data/eval/full.jsonl`
- eval config: `eval_only, eval_max_tokens=1024, max_concurrent_requests=32, mint_timeout=600`
- original-scorer `eval_lawbench_avg=0.4712` on `data/eval/full.jsonl`
- original-scorer companion metrics: `eval_mem_avg=0.4031`, `eval_understanding_avg=0.4251`, `eval_application_avg=0.5459`, `eval_abstention_rate=0.0187`
- original-scorer delta vs base: `+0.0085` (`0.4712 - 0.4628`)
- original-scorer delta vs SFT-AR: `-0.0367` (`0.4712 - 0.5079`)
- cleaned-scorer clean confirm artifact: `artifacts/runs/eval-full-control-disc-lawsft-v23recipe-step120-cleanedscorer-20260512-1101`
- cleaned-scorer `eval_lawbench_avg=0.4914` on `data/eval/full.jsonl`
- cleaned-scorer companion metrics: `eval_mem_avg=0.4105`, `eval_understanding_avg=0.4622`, `eval_application_avg=0.5482`, `eval_abstention_rate=0.0187`
- cleaned-scorer delta vs base: `+0.0122` (`0.4914 - 0.4793`)
- cleaned-scorer delta vs SFT-AR: `-0.0477` (`0.4914 - 0.5391`)

Qwen3-4B-Instruct (SFT-AR) checked best:

Current checked best:

- family: `v23_weighted_aligned_120step`
- train data: `data/train/v22_weighted_aligned.jsonl`
- train config: `num_epochs=1, batch_size=256, learning_rate=1e-4, rank=16, max_steps=120, lr_schedule=cosine`
- training artifact: `artifacts/runs/sft-v23-weighted-aligned-120step-lr1e4-search-qwen3-4b-20260508-051304`
- selected checkpoint step: `100`
- original-scorer clean confirm artifact: `artifacts/runs/eval-full-v23-step100-confirm-20260508-084052`
- eval data: `data/eval/full.jsonl`
- eval config: `eval_only, eval_max_tokens=1024, max_concurrent_requests=32, mint_timeout=600`
- train wall clock: `~11164s` summed from per-step timings (`~3.10h`)
- eval wall clock: artifact not stably recorded in `run.json`
- original-scorer `eval_lawbench_avg=0.5079` on `data/eval/full.jsonl`
- original-scorer companion metrics: `eval_mem_avg=0.4069`, `eval_understanding_avg=0.4969`, `eval_application_avg=0.5469`, `eval_abstention_rate=0.0134`
- original-scorer delta vs previous checked best `v10`: `+0.0191` (`0.5079 - 0.4889`)
- cleaned-scorer clean confirm artifact: `artifacts/runs/eval-full-v24-step100-cleanedscorer-confirm-20260512-1101`
- cleaned-scorer `eval_lawbench_avg=0.5391` on `data/eval/full.jsonl`
- cleaned-scorer companion metrics: `eval_mem_avg=0.4172`, `eval_understanding_avg=0.5553`, `eval_application_avg=0.5493`, `eval_abstention_rate=0.0135`

![](figures/lawbench_qwen3_4b_comparison_snapshot.png)

This figure compares the checked 4B / 30B / 235B Base, SFT, and current SFT-AR LawBench results, while the per-task delta panels remain focused on the 4B SFT-AR checkpoint against GPT-4 and the 4B SFT control.

Key checked comparisons:

- cleaned-scorer 4B full confirms used in the figure: Base `0.4793`, SFT `0.4914`, SFT-AR `0.5391`
- larger-model full confirms used in the figure: 30B Base `0.5376` (old scorer `0.5245`), 30B SFT `0.5605` (old scorer `0.5412`), 30B SFT-AR reference `0.5907` (`sftar_qwen3_30b_weighted_aligned`, on-disk stamp `v32`, old scorer `0.5676`), 235B Base `0.5944` (old scorer `0.5730`), 235B SFT `0.6113` (old scorer `0.5866`), and 235B SFT-AR reference `0.6393` (`sftar_qwen3_235b_weighted_aligned_step40`, on-disk stamp `v29`, old scorer `0.6059`); these larger-model SFT-AR rows are single-shot reference experiments, not numbered 4B versions; old scorer values are recomputed offline from the saved full-benchmark predictions by feeding raw `assistant_text` back into the official scorer path
- `v10` checked best: `eval_lawbench_avg=0.4889` from `artifacts/runs/eval-full-v10-step40-confirm-20260507-044221`
- `v23` main proxy trajectory on `data/eval/train_eval_1000.jsonl`: step20 `0.5219`, step40 `0.5268`, step60 `0.5430`, step80 `0.5475`, step100 `0.5554`, step120 `0.5550`
- `v22` on the same weighted-aligned manifest under the old 80-step search line peaked at step40 `0.5279`, which was a near miss and led to the exposure diagnosis that motivated `v23`

![](figures/lawbench_qwen3_4b_autoresearch.png)

This figure shows the numbered SFT-AR search trajectory through `v23`: gray points are discarded proxy runs, green points and the green step line are retained proxy variants, and amber points are available full-eval confirmations. Detailed per-version decisions live in `autoresearch.md`, `autoresearch_registry.md`, and `results.tsv`.
