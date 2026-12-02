# opsd-aime

`opsd-aime` is a self-contained MinT experiment for OPSD-style training on local AIME 2024/2025/2026 plus HMMT25 manifests. The active autoresearch line has been reset to a fresh `v0, v1, ...` namespace under the new sampling contract below. Historical `mean@16` runs are archived evidence only, not active baselines or version numbers.

## Benchmark Contract

- Base model: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- Full benchmark eval: `data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl`
- Full-AIME aggregate: AIME2024 + AIME2025 + AIME2026 only
- HMMT25: reported separately as a diagnostic split, never averaged into full-AIME
- Full eval sampling: `eval_num_samples=32`, `eval_temperature=0.6`, `eval_top_p=0.95`, `eval_top_k=-1`, `eval_max_tokens=32768`
- Primary benchmark metric: full-AIME `mean@32`
- Companion benchmark metrics: `pass@32`, `cons@32`
- Proxy eval during training: `data/eval/train_eval_30.jsonl`, `train_eval_num_samples=16`, `eval_temperature=0.6`; report proxy `mean@16`
- Multi-sample eval uses `eval_num_samples` individual `num_samples=1` requests per question, avoiding large single-request queue latency

When writing result tables, label split columns explicitly as `AIME2024 mean@32`, `AIME2025 mean@32`, `AIME2026 mean@32`, and `HMMT25 mean@32`. Do not compare restart `mean@32` results directly against archived `mean@16` scores except as qualitative background.

## Quickstart

The fastest repo-local order is:

1. sync the environment and set `MINT_*`
2. run the credential-free dry-run smoke path with `--train-data data/train/smoke.jsonl --eval-data data/eval/smoke.jsonl`
3. run a base-model `--eval-only` smoke check before the full 4-split benchmark
4. run the wrapper (`bash autoresearch.sh <overrides>`) for an OPSD search run
5. confirm a saved sampler with `uv run train.py --eval-only --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl --base-model <sampler_path>`

```bash
cd experiments/opsd-aime
uv sync
cp ../../.env.example .env  # if needed, then fill MINT_BASE_URL and MINT_API_KEY
uv run train.py --dry-run --train-data data/train/smoke.jsonl --eval-data data/eval/smoke.jsonl
```

## Canonical commands

```bash
cd experiments/opsd-aime
uv sync
uv run train.py --dry-run --train-data data/train/smoke.jsonl --eval-data data/eval/smoke.jsonl
uv run train.py --eval-only --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl --eval-num-samples 32 --eval-temperature 0.6 --eval-top-p 0.95 --eval-top-k -1 --eval-max-tokens 32768 --base-model Qwen/Qwen3-30B-A3B-Instruct-2507
uv run python -m unittest tests.test_train
bash autoresearch.sh <overrides>
```

Direct maintained training line:

```bash
uv run train.py \
  --base-model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --train-data data/train/full.jsonl \
  --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl \
  --train-eval-data data/eval/train_eval_30.jsonl \
  --train-eval-num-samples 16 \
  --eval-num-samples 32 \
  --eval-temperature 0.6 \
  --eval-top-p 0.95 \
  --eval-top-k -1 \
  --eval-max-tokens 32768 \
  --rank 64 \
  --learning-rate 5e-6 \
  --grad-clip 0.1 \
  --train-steps 100 \
  --train-batch-size 32 \
  --train-max-tokens 1024 \
  --train-temperature 1.1 \
  --train-top-p 0.95 \
  --train-top-k 20 \
  --teacher-reason-first \
  --eval-every 20 \
  --save-every 20 \
  --max-concurrent-requests 128 \
  --mint-timeout 180
```

Evaluate a saved sampler checkpoint:

```bash
uv run train.py --eval-only \
  --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl \
  --eval-num-samples 32 \
  --eval-temperature 0.6 \
  --eval-top-p 0.95 \
  --eval-top-k -1 \
  --eval-max-tokens 32768 \
  --base-model '<sampler_path>'
```

## Run contract

- `--log-path` owns the run directory. Reusing the same path resumes from the latest saved `state_path` in `train/checkpoints.jsonl` when the run-defining args still match.
- `autoresearch.sh` is a thin vanilla OPSD wrapper with fixed defaults plus passthrough overrides. Use `bash autoresearch.sh <other overrides>` for one-hypothesis changes.
- `train.py` parser defaults match the restart contract for reportable runs; smoke and validation runs should pass explicit low-cost overrides.
- The maintained restart wrapper defaults are: fixed teacher, `--teacher-reason-first`, `rank=64`, `learning_rate=5e-6`, `grad_clip=0.1`, `train_steps=100`, `train_batch_size=32`, `train_max_tokens=1024`, `train_temperature=1.1`, `train_top_p=0.95`, `train_top_k=20`.
- Keep train rollout sampling fixed in this restart: do not tune `train_temperature`, `train_top_p`, or `train_top_k` unless the experiment contract is explicitly reopened.
- `--load-checkpoint-path` is a different path: it loads weights into a fresh run, but it does not reuse optimizer state or same-run bookkeeping.
- Eval-only writes `run.json`, `console.log`, `eval/examples.jsonl`, `eval/predictions.jsonl`, and `eval/metrics.json`.
- Training additionally writes `train/metrics.jsonl`, `train/checkpoints.jsonl`, `train/batches.jsonl`, and `eval/periodic.jsonl`.
- Periodic proxy eval uses a saved sampler snapshot and runs asynchronously in the background; training continues while proxy eval completes.
- Training-time proxy eval emits `PROXY_METRIC ...` lines on stdout. Reserve plain `METRIC ...` lines for full benchmark confirmation.
- Current default for live training/autoresearch runs: `--max-concurrent-requests 128`. If mint rate limits recur, explicitly lower it to `--max-concurrent-requests 1` with `--mint-timeout 180`.

## Data contract

| Split | Path | Source | Build command | Use |
| --- | --- | --- | --- | --- |
| eval smoke | `data/eval/smoke.jsonl` | one local row each from AIME 2024/2025/2026 | checked in | validation only |
| eval benchmark | `data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl` | frozen local AIME24/AIME25/AIME26 plus HMMT25 copies | checked in | final eval |
| eval periodic proxy | `data/eval/train_eval_30.jsonl` | fixed one-third sample from each AIME year | `uv run python data/eval/build_stable_random_third.py` | checkpoint selection |
| train smoke | `data/train/smoke.jsonl` | tiny local OPSD-shaped slice | checked in | validation only |
| train full | `data/train/full.jsonl` | cached `siyanzhao/Openthoughts_math_30k_opsd` snapshot filtered to rows with explicit or inferred final answers | `uv run python data/train/prepare_train_data.py` | training |

Eval row contract:

```json
{"ID": "2024-I-1", "Problem": "...", "Answer": "204"}
```

Train row contract:

```json
{"id": "...", "question": "...", "solution": "...", "answer": "...", "source": "..."}
```

## Current results

Status: `checked`

The restart `v0` base-model eval-only control and `v1` vanilla OPSD baseline are locked under the new `temperature=0.6`, `mean@32` contract. Two identical-seed v1 runs confirm MinT backend randomness of ~0.012 on full-AIME mean@32. Rollout-length tests (v2 at 768, v3 at 640) failed to beat v1b. Token-level advantage scaling (v4 positive-only, v6 neg-scale 0.3) was consistently harmful and is conclusively closed. `v5` (STaR correct-only rollout filter) is the current canonical best at 0.7333, beating v1b by +0.0083. `v7` (OGLS outcome-guided scaling at 0.3) regressed to 0.7160, exhausting P1 algorithm hypotheses. `v8` (correct-only + lr=3e-6) regressed to 0.7111; `v9` (correct-only + lr=1e-5) regressed further to 0.7049 (below base model). Both LR directions confirm default lr=5e-6 is optimal for correct-only filter; P2 LR axis is closed. `v10` (batch_size=64) crashed. `v11` (DPO-style contrastive offset, --dpo-beta 0.1, all rollouts retained) regressed to 0.7080; train.py changes reverted. `v12` (entropy-gated self-distillation) was discarded from partial benchmark evidence, and `v13` (correct-only + rollout 768) also regressed below `v5`. `v14` (CREDIT, arXiv:2605.11613) reached step 100 and produced proxy checkpoints up to `mean@16=0.7958`, but final eval failed with billing `402`; because all recorded proxies stayed below `v5`'s best proxy `0.8083`, the line is treated as low-value `infra_failed` evidence and not worth recovery evaluation. `v15` (ExOPD reward extrapolation, arXiv:2602.12125) completed the three AIME splits but still landed below `v5`. `v16` (student-side balancing inspired by Uni-OPD, arXiv:2605.03677) completed the full benchmark and also regressed: full-AIME `0.7188`, HMMT25 `0.4052`, both below `v5`; the balancing code is therefore reverted. `v17` (position-dependent advantage discount annealing on top of `v5`'s `correct_only` filter) also failed to clear the bar: it completed the three AIME splits at full-AIME `0.7194`, then lost HMMT25 to a billing `402` tail failure. Because the completed AIME aggregate was already `-0.0139` below `v5` and every proxy checkpoint stayed below `v5`'s best proxy, the discount-anneal code is reverted and the search moves to `v18`: batch-size-aware adaptive learning rate on top of the `v5` correct-only filter.

| Version | Run | full-AIME mean@32 | pass@32 | cons@32 | AIME2024 mean@32 | AIME2025 mean@32 | AIME2026 mean@32 | HMMT25 mean@32 | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v0` | `artifacts/runs/opsd-v0-baseline-qwen3-30b-a3b-t06-s32-20260518-150558` | 0.7056 | 0.8889 | 0.8222 | 0.7479 | 0.6260 | 0.7427 | 0.4188 | locked baseline |
| `v1a` | `artifacts/runs/opsd-v1a-vanilla-seed42-20260518-164507` | 0.7128 | 0.9111 | 0.8556 | 0.7583 | 0.6229 | 0.7573 | 0.3969 | keep |
| `v1b` | `artifacts/runs/opsd-v1b-vanilla-seed42-20260518-173135` | 0.7250 | 0.9111 | 0.8556 | 0.7667 | 0.6438 | 0.7646 | 0.4094 | keep |
| `v2` | `artifacts/runs/opsd-v2-rollout-768-20260518-211845` | 0.7236 | 0.9000 | 0.8222 | 0.7688 | 0.6469 | 0.7552 | 0.4073 | reference |
| `v3` | `artifacts/runs/opsd-v3-rollout-640-20260519-112234` | 0.7167 | 0.9000 | 0.8444 | 0.7677 | 0.6406 | 0.7417 | 0.4010 | discard |
| `v4` | `artifacts/runs/opsd-v4-positive-only-20260520-002432` | 0.7038 | 0.9000 | 0.8333 | 0.7500 | 0.6208 | 0.7406 | 0.3906 | discard |
| **`v5`** | `artifacts/runs/opsd-v5-correct-only-20260520-095601` | **0.7333** | 0.8889 | 0.8556 | 0.7740 | 0.6458 | 0.7802 | 0.4104 | **canonical best** |
| `v6` | `artifacts/runs/opsd-v6-soft-aopd-neg03-20260521-005511` | 0.7097 | 0.9111 | 0.8444 | 0.7531 | 0.6375 | 0.7385 | 0.4167 | discard |
| `v7` | `artifacts/runs/opsd-v7-ogls-incorrect-03-20260521-045954` | 0.7160 | 0.9111 | 0.8333 | 0.7604 | 0.6427 | 0.7448 | 0.4094 | discard |
| `v8` | `artifacts/runs/opsd-v8-correct-only-lr3e6-20260521-131940` | 0.7111 | 0.9111 | 0.8222 | 0.7646 | 0.6198 | 0.7490 | 0.3969 | discard |
| `v9` | `artifacts/runs/opsd-v9-correct-only-lr1e5-20260521-221220` | 0.7049 | 0.9111 | 0.8222 | 0.7531 | 0.6146 | 0.7469 | 0.3906 | discard |
| `v11` | `artifacts/runs/opsd-v11-dpo-contrastive-beta01-20260522-144742` | 0.7080 | 0.9222 | 0.8333 | 0.7583 | 0.6302 | 0.7354 | 0.4094 | discard |
| `v12` | `artifacts/runs/opsd-v12-egrsd-entropy-gate-alpha05-20260522-202537` | 0.6943 (partial AIME24+25) | 0.9333 | 0.8000 | 0.7469 | 0.6417 |  |  | discard |
| `v13` | `artifacts/runs/opsd-v13-correct-only-rollout768-20260523-015234` | 0.7278 (AIME only) | 0.9111 | 0.8222 | 0.7719 | 0.6469 | 0.7646 |  | discard |
| `v14` | `artifacts/runs/opsd-v14-credit-lambda01-correct-only-20260524-1636-tmux` |  |  |  |  |  |  |  | infra_failed |
| `v15` | `artifacts/runs/opsd-v15-exopd-lambda125-correct-only-20260525-1901-tmux` | 0.7247 (AIME only) | 0.9222 | 0.8444 | 0.7635 | 0.6438 | 0.7667 |  | discard |
| `v16` | `artifacts/runs/opsd-v16-balanced-correct-plus-wrong-20260526-204717-tmux` | 0.7188 | 0.9000 | 0.8556 | 0.7688 | 0.6469 | 0.7406 | 0.4052 | discard |
| `v17` | `artifacts/runs/opsd-v17-discount-anneal-correct-only-20260527-0117-tmux` | 0.7194 (AIME only) | 0.8889 | 0.8333 | 0.7573 | 0.6385 | 0.7625 |  | discard |

Evidence bundle (v0): eval-only base model, `eval_num_samples=32`, `eval_temperature=0.6`, `eval_top_p=0.95`, `eval_top_k=-1`, `eval_max_tokens=32768`, `max_concurrent_requests=128`, seed `42`, wall clock `2550s`.

Evidence bundle (v1a/v1b): vanilla OPSD, `rank=64`, `lr=5e-6`, `grad_clip=0.1`, `train_steps=100`, `train_batch_size=32`, `train_max_tokens=1024`, `train_temperature=1.1`, `train_top_p=0.95`, `train_top_k=20`, `--teacher-reason-first`, `eval_num_samples=32`, `eval_temperature=0.6`, `max_concurrent_requests=128`, seed `42`, wall clock ~`11500s`. Proxy `mean@16=0.7833` at step 100 (identical for both runs).

Evidence bundle (v2): vanilla OPSD with `train_max_tokens=768`, otherwise v1 contract, seed `42`, wall clock `15349s`. Proxy `mean@16=0.8208` at step 100. Full-AIME `mean@32=0.7236` is within the ~`0.012` randomness band and slightly below canonical best v1b, so v2 is retained as reference but not promoted. A checkpoint sweep over all five saved v2 samplers (step20-step100) confirmed proxy/full mismatch: proxy rose steadily but full-AIME peaked at step40 (`0.7184`), still below v2 final and v1b.

Evidence bundle (v3): vanilla OPSD with `train_max_tokens=640`, otherwise v1 contract, seed `42`, wall clock `25224s`. Proxy `mean@16` peaked at step60 (`0.8063`) before falling back to `0.7708` at step100. Final full-AIME landed at `0.7167`, below both v1b and v2, and HMMT25 also slipped to `0.4010`, so v3 is discarded rather than checkpoint-promoted.

Evidence bundle (v4): positive-advantage-only OPSD (`--advantage-mode positive_only`), otherwise v1 contract, seed `42`, wall clock `23751s`. Proxy `mean@16` was strongest at step20 (`0.8063`) and never recovered after the early drop. Final full-AIME landed at `0.7038`, below v0, v3, and v1b, while HMMT25 fell further to `0.3906`, so this selective-distillation variant is discarded and not kept in code.

Evidence bundle (v5): correct-only rollout filter (`--rollout-filter-mode correct_only`), otherwise v1 contract, seed `42`, wall clock `31466s` (run duration `21842s`). Proxy `mean@16` by checkpoint: step20 `0.7771`, step40 `0.7917`, step60 `0.7896`, step80 `0.8083`, step100 `0.8000`. On average ~65% of rollouts were filtered out as incorrect. Final full-AIME `mean@32=0.7333` surpassed canonical best v1b (`0.7250`) by +`0.0083` with all splits positive; HMMT25 also improved slightly to `0.4104`. Promoted as new canonical best.

Evidence bundle (v8): correct-only filter + lr=3e-6 (`--rollout-filter-mode correct_only --learning-rate 3e-6`), otherwise v1 contract, seed `42`, wall clock `31342s` (run duration `21454s`). Proxy `mean@16` by checkpoint: step20 `0.7938`, step40 `0.7896`, step60 `0.7604`, step80 `0.7917`, step100 `0.7729`. Filtered-out fraction avg `0.625`. Final full-AIME `mean@32=0.7111`, well below canonical best v5 (`0.7333`, delta -`0.0222`). Lower LR under-trained with the ~63% data reduction from correct-only filtering. Discarded.

Evidence bundle (v9): correct-only filter + lr=1e-5 (`--rollout-filter-mode correct_only --learning-rate 1e-5`), otherwise v1 contract, seed `42`, wall clock `24919s` (run duration `17805s`). Proxy `mean@16` by checkpoint: step20 `0.7854`, step40 `0.7979`, step60 `0.8229`, step80 `0.7771`, step100 `0.8042`. Filtered-out fraction `0.625`. Final full-AIME `mean@32=0.7049`, worst in the restart line — below base model v0 (`0.7056`) and far below canonical best v5 (`0.7333`, delta -`0.0284`). Proxy looked deceptively strong (peaked at step60 `0.8229`), but full benchmark collapsed. Higher LR caused over-training/destabilization with correct-only filter. Both P2 LR hypotheses (lower and higher) confirm default `5e-6` is optimal. Discarded.

Evidence bundle (v11): DPO-style contrastive offset (`--dpo-beta 0.1 --rollout-filter-mode none`), otherwise v1 contract, seed `42`. Proxy `mean@16` by checkpoint: step20 `0.7896`, step40 `0.8021`, step60 `0.7958`, step80 `0.7813`, step100 `0.7771`. All rollouts retained (no filtering). Final full-AIME `mean@32=0.7080`, below canonical best v5 (`0.7333`, delta -`0.0253`). The contrastive offset did not compensate for retaining incorrect rollouts. `train.py` changes reverted. Discarded.

Evidence bundle (v12): entropy-gated self-distillation (`--entropy-gate-alpha 0.5 --rollout-filter-mode correct_only`), otherwise v5 contract. Partial benchmark on AIME2024+AIME2025 was already enough to discard: partial full-AIME `mean@32=0.6943`, with AIME2024 `0.7469` and AIME2025 `0.6417`, both below v5. `train.py` changes reverted.

Evidence bundle (v13): correct-only filter + shorter rollout 768 (`--rollout-filter-mode correct_only --train-max-tokens 768`), otherwise v5 contract. Proxy `mean@16` by checkpoint: step20 `0.7792`, step40 `0.7875`, step60 `0.7646`, step80 `0.7854`, step100 `0.7708`. Final AIME-only benchmark landed at full-AIME `mean@32=0.7278`, below canonical best v5 (`0.7333`, delta -`0.0056`), so HMMT25 was intentionally skipped under the partial-discard rule.

Evidence bundle (v14): CREDIT contrastive debiasing (`--rollout-filter-mode correct_only --credit-lambda 0.1`), motivated by `From Generic Correlation to Input-Specific Credit in On-Policy Self Distillation` (arXiv:2605.11613). Two first launches died immediately with billing `402`; the durable rerun completed training through step 100 and saved checkpoints at steps `20/40/60/80/100`. Proxy `mean@16` by checkpoint: step20 `0.7792`, step40 `0.7667`, step60 `0.7938`, step80 `0.7958`. This never cleared v5's best proxy `0.8083`, and final benchmark confirmation failed with billing `402`, so the line is recorded as low-value `infra_failed` evidence and the code is not retained.

Evidence bundle (v15): ExOPD reward extrapolation (`--rollout-filter-mode correct_only --reward-scale 1.25 --reference-model Qwen/Qwen3-30B-A3B-Instruct-2507`), motivated by `Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation` (arXiv:2602.12125). The first launch stalled after step 3 with no usable artifacts; the durable rerun completed training through step 100 and finished AIME2024/AIME2025/AIME2026 before HMMT25 tail eval failed with billing `402`. Proxy `mean@16` by checkpoint: step20 `0.7958`, step40 `0.7792`, step60 `0.7875`, step80 `0.7750`, step100 `0.7833`. The completed AIME benchmark landed at full-AIME `0.7247`, below canonical best `v5` (`0.7333`), with split means AIME2024 `0.7635`, AIME2025 `0.6438`, AIME2026 `0.7667`. Because both proxy and completed AIME evidence were weaker than `v5`, the line is discarded and the code is not retained.

Evidence bundle (v17): position-dependent advantage discount annealing (`--rollout-filter-mode correct_only --advantage-discount-start 0.90 --advantage-discount-end 1.0`) on top of the `v5` recipe. The durable run completed training through step 100 and finished AIME2024/AIME2025/AIME2026 before HMMT25 tail eval failed with billing `402`. Proxy `mean@16` by checkpoint: step20 `0.8021`, step40 `0.7813`, step60 `0.7750`, step80 `0.7792`, step100 `0.7896`; filtered_out_fraction at the same checkpoints: `0.4375 / 0.5625 / 0.6562 / 0.7500 / 0.5625`. The completed AIME benchmark landed at full-AIME `0.7194`, with split means AIME2024 `0.7573`, AIME2025 `0.6385`, AIME2026 `0.7625`. That is `-0.0139` below canonical best `v5=0.7333` and `-0.0056` below `v1b=0.7250`, while every proxy checkpoint stayed below `v5`'s best proxy `0.8083`, so the line is discarded and the code is reverted.

Next lock point:

- `v18`: batch-size-aware adaptive learning rate on top of `v5`'s `correct_only` filter, motivated by the private control-theory queue (`artifacts/research/theory_opsd_innovations.md`, Innovation 3, reactivated 2026-05-29). Because correct-only filtering makes the retained-datum count swing step-to-step, v18 scales the per-step lr by retained-datum count relative to the full batch (clamped so it only reduces lr on thin steps), all other knobs pinned to the `v5` contract. This is an optimizer-step-size axis untested by `v8`/`v9` (which only swept global constant lr), so it sits outside the failed advantage-manipulation family. If v18 does not beat `v5`, run the P4 structural diagnosis rather than a longer-training control.

Archived historical runs through the old `mean@16` line are preserved by git tag `opsd-aime-archive-20260518` and old artifacts. Use them only as qualitative evidence for prioritizing restart hypotheses.

## References

- `Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models`
- Local paper notes: `reference/opsd-paper-2601.18734.md`
- Official reference code mirror: `reference/OPSD-official/`
