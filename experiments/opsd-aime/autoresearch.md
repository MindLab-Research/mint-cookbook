---
locked_baseline:
  version: v0
  run: artifacts/runs/opsd-v0-baseline-qwen3-30b-a3b-t06-s32-20260518-150558
  full_avg: 0.7056
  primary_metric: mean@32
  companion_metrics: pass@32, cons@32
  split:
    aime2024: 0.7479
    aime2025: 0.6260
    aime2026: 0.7427
    hmmt25: 0.4188
canonical_best:
  version: v5
  run: artifacts/runs/opsd-v5-correct-only-20260520-095601
  full_avg: 0.7333
randomness_estimate: ~0.012 on full-AIME mean@32 (two identical-seed runs)
next_version: v18
defaults:
  base_model: Qwen/Qwen3-30B-A3B-Instruct-2507
  teacher_model: Qwen/Qwen3-30B-A3B-Instruct-2507
  lr: 5e-6
  grad_clip: 0.1
  rank: 64
  train_steps: 100
  train_batch_size: 32
  rollout_max_tokens: 1024
  train_temperature: 1.1
  train_top_p: 0.95
  train_top_k: 20
  eval_temperature: 0.6
  eval_num_samples: 32
  train_eval_num_samples: 16
  eval_top_p: 0.95
  eval_top_k: -1
  eval_max_tokens: 32768
  eval_every: 20
  save_every: 20
  teacher_prompt_contract: reference_solution_then_own_approach
  objective_contract: response_only_sampled_token_advantages
search_state:
  status: v18_ready_after_v17_partial_discard
  registry_reset: true
  current_proxy_leader: v5
  next_hypothesis: batch_size_aware_adaptive_lr_correct_only
  latest_error: 2026-05-27 v17_hmmt25_tail_failed_with_billing_402_after_aime_completion
  latest_failed_run: artifacts/runs/opsd-v17-discount-anneal-correct-only-20260527-0117-tmux
  latest_completed_run: artifacts/runs/opsd-v17-discount-anneal-correct-only-20260527-0117-tmux
infra_status: benchmark_path_checked
---

# Autoresearch: opsd-aime

## Goal

Start a fresh OPSD-AIME autoresearch line from `v0` under the new sampling contract, then improve Qwen3-30B-A3B-Instruct-2507 on full-AIME while keeping HMMT25 as a separate diagnostic split.

- full benchmark target: `data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl`
- full-AIME aggregate: AIME2024 + AIME2025 + AIME2026 only
- HMMT25: separate diagnostic split, never averaged into full-AIME
- full benchmark sampling: `eval_temperature=0.6`, `eval_num_samples=32`, `eval_top_p=0.95`, `eval_top_k=-1`, `eval_max_tokens=32768`
- primary metric: full-AIME `mean@32`
- companion metrics: `pass@32`, `cons@32`
- proxy eval during training: `eval_temperature=0.6`, `train_eval_num_samples=16`; report proxy `mean@16`

Archived `mean@16` runs are qualitative background only. Do not compare restart `mean@32` results directly against archived `mean@16` scores as benchmark claims.

## Contract

### Version namespace

- `v0`: base-model eval-only control under the new eval contract.
- `v1`: vanilla OPSD baseline under the fixed training contract.
- `v2+`: one isolated hypothesis per version.

### Fixed training contract

- base model: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- teacher: fixed teacher, same model unless explicitly changed later
- `--teacher-reason-first`
- `rank=64`
- `learning_rate=5e-6`
- `grad_clip=0.1`
- `train_steps=100`
- `train_batch_size=32`
- `train_max_tokens=1024` for the first vanilla baseline
- fixed train rollout sampling: `train_temperature=1.1`, `train_top_p=0.95`, `train_top_k=20`

Do not tune `train_temperature`, `train_top_p`, or `train_top_k` in this restart unless the experiment contract is explicitly reopened.

### Wrapper

- Default launch path: `bash autoresearch.sh <overrides>`.
- The wrapper is the vanilla OPSD v1 launch with passthrough overrides for later hypotheses.
- `train.py` parser defaults match the restart contract for reportable runs; smoke and validation runs should pass explicit low-cost overrides.
- `autoresearch.sh` does not mutate `results.tsv`; append one complete row only after the run is analyzed and assigned a final status.
- Training-time proxy eval emits `PROXY_METRIC ...` lines. Final benchmark confirmation emits plain `METRIC ...` lines.

## Recovery and confirmation

- Checkpoint cadence: training saves periodic samplers in `train/checkpoints.jsonl`; each saved `sampler_path` is the clean weights export to confirm from.
- Same-run resume: rerun with the same `--log-path` so the latest recorded `state_path` continues an interrupted run. This is operational recovery only and is not a benchmark claim.
- Fresh restart: `--load-checkpoint-path <state_path>` loads weights into a new run directory; it is the restart path, not the eval-confirmation path.
- Clean confirmation: a checked benchmark claim always comes from a fresh eval-only rerun on the saved `sampler_path`, never from proxy/wrapper output and never from `--load-checkpoint-path`:

```bash
uv run train.py --eval-only \
  --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl \
  --eval-num-samples 32 --eval-temperature 0.6 --eval-top-p 0.95 --eval-top-k -1 --eval-max-tokens 32768 \
  --base-model <sampler_path>
```

## Start sequence

### v0: base-model eval control

Run the base model under the new eval contract:

```bash
uv run train.py --eval-only \
  --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl \
  --eval-num-samples 32 \
  --eval-temperature 0.6 \
  --eval-top-p 0.95 \
  --eval-top-k -1 \
  --eval-max-tokens 32768 \
  --base-model Qwen/Qwen3-30B-A3B-Instruct-2507
```

Record full-AIME `mean@32`, split AIME2024/2025/2026 `mean@32`, HMMT25 `mean@32`, `pass@32`, and `cons@32`.

### v1: vanilla OPSD baseline

Run standard OPSD under the new proxy/full eval contract:

```bash
bash autoresearch.sh \
  --log-path artifacts/runs/opsd-v1-vanilla-opsd-qwen3-30b-a3b-$(date +%Y%m%d-%H%M%S)
```

This establishes the new baseline for all later recipe comparisons. Do not reuse archived v2/v27 numbers as the new baseline.

## Historical evidence for prioritization

Archived results suggest the following ordering, but they do not define active version numbers:

1. Vanilla fixed-teacher + `reason_first` worked better than dynamic teacher, removing `reason_first`, or partial teacher exposure.
2. Shorter rollout was the only clearly positive historical new axis; `train_max_tokens=768` is the highest-priority axis after v1.
3. Proxy can be misleading; shortlist checkpoints by proxy but require clean full eval for promotion.
4. AntiSD, confidence gating, OGLS, softsign, normalization, standardization, response-tail weighting, answer-window-only, and late-step annealing failed under the old contract, but selected ideas can be retried under the new eval contract.
5. Data filtering and rank reduction were not helpful; `rank=16` was negative, and `rank=128` exceeded the supported max.
6. Train sampling is fixed; search rollout length, objective, entropy, and checkpoint selection instead.

## Priority queue after v1

### P0: rollout length and checkpoint selection

Run these first because archived evidence suggests this is the most promising axis:

1. v2: `train_max_tokens=768`, otherwise vanilla OPSD — **completed, reference only**; checkpoint sweep confirmed no intermediate checkpoint beat v2 final or v1b
2. v3: `train_max_tokens=640` — **completed, discard**; proxy peaked at step60 but final full-AIME regressed to `0.7167`, with HMMT25 also below v1b
3. `train_max_tokens=512` — de-prioritized after the user rejected further rollout shortening and an aborted launch produced no usable evidence

### P1: algorithm/code hypotheses to retry under the new contract

After v0/v1 and the rollout-length probe cluster, retry selected algorithm ideas instead of treating the old failures as final. Use one isolated code hypothesis per version.

Recommended order:

1. v4: positive-advantage-only OPSD — **completed, discard**; zeroing non-positive token advantages hurt all tracked splits, so the smallest AntiSD-family step did not transfer under the restart contract.
2. v5: STaR-style correct-only rollout filter — **completed, reference / new canonical best**; correct-only filtering improved full-AIME mean@32 to `0.7333` (+`0.0083` over v1b), consistently positive across all splits but within the ~`0.012` randomness band; ~65% of rollouts were filtered out on average.
3. v6: soft AOPD approximation via `--advantage-neg-scale 0.3` — **completed, discard**; full AOPD requires teacher top-K distribution transport (unavailable), so the soft approximation tested moderate negative-advantage dampening; regressed to `0.7097`, confirming the negative-advantage-dampening family (v4 at 0.0, v6 at 0.3) is monotonically harmful. Token-level advantage scaling is conclusively closed.
4. v7: OGLS-style outcome-guided advantage scaling — **completed, discard**; `--incorrect-advantage-scale 0.3` regressed to `0.7160` (below v5 by `0.0173`, outside randomness band); softer outcome-based scaling is less effective than v5's binary filter. P1 algorithm hypotheses exhausted.
5. Entropy-aware OPD / KL mix: deferred — requires full token-distribution infrastructure not currently exposed by the harness.

### P2: optimizer refinement on the best rollout length

Only after a rollout length is chosen:

- `learning_rate=3e-6` — **completed (v8), discard**; regressed to `0.7111`, lower LR under-trained with ~63% data filtered out
- `learning_rate=1e-5` — **completed (v9), discard**; regressed to `0.7049` (below base model v0), higher LR caused over-training/destabilization; both LR directions confirm default `5e-6` is optimal for correct-only filter
- optionally `train_batch_size=16` or `64` if LR alone is inconclusive

### P3: literature-driven queue after `v14` (2026-05-24 refresh)

This queue was refreshed against the latest OPD / OPSD literature as of 2026-05-24. Prioritization favors papers from strong groups when that signal is clear, but compatibility with the current `opsd-aime` harness comes first. The current objective contract remains `response_only_sampled_token_advantages`, so exact methods that require full teacher logits or grouped multi-rollout training should not be weakly approximated and relabeled as the original paper method.

Latest completed search evidence:

1. `v14`: CREDIT on top of `v5`-style correct-only filtering.
   Paper: `From Generic Correlation to Input-Specific Credit in On-Policy Self Distillation` (arXiv:2605.11613).
   Outcome: the durable run `artifacts/runs/opsd-v14-credit-lambda01-correct-only-20260524-1636-tmux` completed training through step 100 and produced proxy `mean@16` checkpoints `0.7792 / 0.7667 / 0.7938 / 0.7958` at steps `20 / 40 / 60 / 80`, all below `v5`'s best proxy `0.8083`. Final benchmark confirmation then failed with billing `402`, so `v14` remains `infra_failed` and cannot be written into `results.tsv` as a benchmark row; strategically it is also a low-value line because even the best proxy only beat `v1b`'s proxy by about `+0.0125`, not enough to justify another expensive recovery eval. The pending CREDIT `train.py` hypothesis should therefore be dropped rather than preserved.

Post-`v14` run order:

1. `v15`: ExOPD reward extrapolation on the current sampled-token OPSD transport, starting conservatively from `v5` or the best post-`v14` recipe.
   Paper: `Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation` (arXiv:2602.12125; Renmin University of China + Tencent).
   Why first: among the latest OPD papers, this is still the cleanest direct fit to the current harness after discarding `v14`. The exact ExOPD recipe requires a fixed reference model and `lambda > 1`; in the local harness that means keeping the `v5` correct-only data filter, evaluating teacher and reference logprobs on the sampled student response, and replacing vanilla `teacher - student` token advantages with `(teacher - student) + (lambda - 1) * (teacher - reference)`.
   Launch default: start with `--rollout-filter-mode correct_only --reward-scale 1.25 --reference-model Qwen/Qwen3-30B-A3B-Instruct-2507`.
   Outcome: the durable rerun `artifacts/runs/opsd-v15-exopd-lambda125-correct-only-20260525-1901-tmux` finished training through step 100, completed all three AIME benchmark splits, and then failed on HMMT25 tail eval with billing `402`. The completed AIME result was full-AIME `mean@32=0.7247`, `pass@32=0.9222`, `cons@32=0.8444`; split `mean@32`: AIME2024 `0.7635`, AIME2025 `0.6438`, AIME2026 `0.7667`. Proxy `mean@16` checkpoints were `0.7958 / 0.7792 / 0.7875 / 0.7750 / 0.7833` at steps `20 / 40 / 60 / 80 / 100`, all below `v5`'s best proxy `0.8083`. This is enough usable algorithm evidence to discard the line without recovering HMMT25, because the completed AIME benchmark already lands below `v5` by `-0.0087` and below the randomness bar for promotion.
   Guardrail: do not relabel a plain multiplicative advantage rescale as ExOPD. Keep the fixed reference-model term explicit so this remains aligned with the paper's reward-extrapolation definition.

2. `v16`: Uni-OPD student-side balancing before any teacher-side margin calibration.
   Paper: `Uni-OPD: Unifying On-Policy Distillation with a Dual-Perspective Recipe` (arXiv:2605.03677; current affiliation signal points to Zhejiang University + Tencent).
   Why second: `v5` says correctness filtering helps, but it discards roughly 65% of rollouts. Uni-OPD suggests recovering useful student states through balancing instead of pure rejection. Under the current harness, the first implementable step is student-side balancing; teacher-side margin calibration should wait until a stronger sequence-level return surrogate is defined.
   Launch default: start with `--rollout-filter-mode balanced_correct_plus_wrong` so each step keeps all correct rollouts plus up to the same number of incorrect rollouts, forming a step-local 1:1 retained set without touching the token-level OPSD loss.
   Outcome: the durable rerun `artifacts/runs/opsd-v16-balanced-correct-plus-wrong-20260526-204717-tmux` completed full benchmark confirmation with full-AIME `mean@32=0.71875`, `pass@32=0.9000`, `cons@32=0.8556`; split `mean@32`: AIME2024 `0.76875`, AIME2025 `0.646875`, AIME2026 `0.740625`, HMMT25 `0.40520833333333334`. Proxy `mean@16` checkpoints were `0.7896 / 0.7854 / 0.8188 / 0.7979 / 0.7854` at steps `20 / 40 / 60 / 80 / 100`. This is a clean discard: full-AIME lands `-0.0146` below canonical best `v5` and also below `v1b`, outside the current `~0.012` randomness estimate.
   Guardrail: do not claim full Uni-OPD from a weak partial port. A balanced candidate-selection or retained-datum balancing step is only the first half of the paper's recipe, and the first half alone is not worth keeping in code.

3. `v17`: private innovation queue item 1, position-dependent advantage discount annealing on top of `v5`'s correct-only filter.
   Why third: after `v16` discarded the first-half Uni-OPD balancing port, the next lowest-effort private hypothesis was to treat OPSD as a sequence-length curriculum problem rather than a new data-selection rule.
   Launch default: `--rollout-filter-mode correct_only --advantage-discount-start 0.9 --advantage-discount-end 1.0`.
   Outcome: the durable run `artifacts/runs/opsd-v17-discount-anneal-correct-only-20260527-0117-tmux` completed AIME2024/AIME2025/AIME2026 and then failed on the HMMT25 tail with billing `402`. The completed AIME result was full-AIME `mean@32=0.7194`, `pass@32=0.8889`, `cons@32=0.8333`; split `mean@32`: AIME2024 `0.7573`, AIME2025 `0.6385`, AIME2026 `0.7625`. Proxy `mean@16` checkpoints were `0.8021 / 0.7813 / 0.7750 / 0.7792 / 0.7896` at steps `20 / 40 / 60 / 80 / 100`, all below `v5`'s best proxy `0.8083`. This is enough usable evidence to discard the line without recovering HMMT25, because the completed AIME aggregate already lands `-0.0139` below canonical best `v5`, outside the current `~0.012` randomness estimate.

4. `v18`: batch-size-aware adaptive learning rate on top of `v5`'s correct-only filter.
   Why next: the private control-theory queue (`artifacts/research/theory_opsd_innovations.md`, Innovation 3) was reactivated on 2026-05-29 after its earlier SKIP verdict was found inaccurate. That SKIP claimed Innovation 3 was "already tested by v8/v9," but v8/v9 only swept *global constant* lr (`3e-6`, `1e-5`); they never adapted lr per step. Under correct-only filtering the retained-datum count swings step-to-step (`v17` alone logged `filtered_out_fraction` from `0.4375` to `0.7500`), so a fixed lr is an oversized effective step on thin steps. v18 scales the per-step lr by retained-datum count relative to the full batch, clamped so it only reduces lr on thin steps.
   Launch default: start with `--rollout-filter-mode correct_only` plus the new batch-size-aware lr flags, all other knobs pinned to the `v5` contract (`rank=64`, base `lr=5e-6`, `train_steps=100`, `train_batch_size=32`, `train_max_tokens=1024`).
   Guardrail: one isolated hypothesis — lr scaling only. Do not stack discount/staleness/CVaR. This touches optimizer step size, not token advantages, so it is outside the failed advantage-manipulation family (`v4/v6/v7/v11/v16/v17`). Low-medium confidence; if it does not beat `v5`, run the P4 structural diagnosis before opening another code family.

### P4: structural diagnosis before broad sweeps

If P0/P1/P2/P3 stall, inspect before launching broad parameter sweeps:

- final-answer format failures
- reasoning length and truncation
- per-year split collapse, especially AIME2025
- proxy/full mismatch on shortlisted checkpoints
- output diversity or repeated wrong-answer patterns

Write the diagnosis under `artifacts/research/` before opening a larger code family.

## Recording rules

- One version = one main hypothesis.
- Use proxy eval for checkpoint selection, not as a benchmark claim.
- Promote only after full-AIME eval under the new `temperature=0.6`, `mean@32` contract.
- Update `results.tsv`, `autoresearch_registry.md`, and `autoresearch.md` after each analyzed run.
- Keep archived results and old artifacts as references only; do not continue old version numbering.
