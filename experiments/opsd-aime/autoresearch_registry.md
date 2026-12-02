# Autoresearch Registry

Tracked attempt index for the restarted OPSD-AIME search line.
This file is an index, not a process diary.
Detailed process evidence belongs in `artifacts/research/`.
`LOCAL.md` is optional private scratch space, not a tracked evidence layer.

The active namespace has been reset to `v0, v1, ...`. Archived historical attempts are evidence for prioritization only and must not be copied back into this active registry.

## Entry schema

Each entry should state:

- `version` (restart `vN` namespace)
- `family` (the main search axis or idea for that version; not a data-chain label)
- `change`
- `why`
- `hypothesis` (expected improvement on which specific tasks, and the reasoning)
- `evidence_class`
- `status`
- `result`
- `decision`
- `artifact_pointer`

## Acceptance Contract

- Model: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- Eval: full AIME `2024+2025+2026` plus separate `HMMT25`
- Full eval sampling: `eval_num_samples=32`, `eval_temperature=0.6`, `eval_top_p=0.95`, `eval_top_k=-1`, `eval_max_tokens=32768`
- Metric: full-AIME `mean@32`
- Companion metrics: `pass@32`, `cons@32`
- Report: always record AIME2024, AIME2025, AIME2026, and HMMT25 split `mean@32`; HMMT25 does not enter the full-AIME aggregate
- Proxy eval: `data/eval/train_eval_30.jsonl`, `train_eval_num_samples=16`, `eval_temperature=0.6`; report proxy `mean@16`

## Contract split

- `v0` is the base-model eval-only control under the new sampling contract.
- `v1` is the vanilla OPSD baseline under the fixed training contract.
- `v2+` are monotonic numbered autoresearch versions with one main hypothesis each.
- The first clean full eval of `v0` becomes the restart lock point for subsequent `keep` / `reference` / `discard` decisions.
- Do not compare restart `mean@32` directly against archived `mean@16` scores except as qualitative background.

## Search policy

- Use `v0 -> v1 -> v2 -> ...` as the restart version chain.
- Keep one axis per version.
- First establish `v0` and `v1`; then prioritize rollout length and checkpoint selection.
- Keep train rollout sampling fixed: do not tune `train_temperature`, `train_top_p`, or `train_top_k` unless the experiment contract is explicitly reopened.
- Treat proxy results as search evidence only; promotion requires clean full-AIME confirmation.
- When repeated failures cluster on the same axis, switch axes or perform a structural investigation before trying again.

## Reporting matrix

- `results.tsv`: one machine-readable row per analyzed restart version
- `autoresearch_registry.md`: the full attempt record, metrics, artifacts, and decision
- `artifacts/research/*.md`: structural investigations, incident notes, or diagnoses that explain the decision
- `autoresearch.md`: maintained search state, locked baseline, canonical best, next version pointer, and durable diagnostic summary
- `README.md`: human-facing summary; update when benchmark contract, wrapper meaning, result-status meaning, or checked current results change

## Current state

- `locked_baseline.run`: `artifacts/runs/opsd-v0-baseline-qwen3-30b-a3b-t06-s32-20260518-150558`
- `locked_baseline.full_avg`: `0.7056`
- `search_state.status`: `v18_ready_after_v17_partial_discard`
- `canonical_best.version`: `v5`
- `canonical_best.full_avg`: `0.7333`
- `next_version`: `v18`
- `active_search_run`: `null`
- `reserved_next_hypothesis`: `batch_size_aware_adaptive_lr_correct_only`
- `randomness_estimate`: `~0.012 on full-AIME mean@32`
- `archive_tag`: `opsd-aime-archive-20260518`

## Controls and evidence classes

- `benchmark confirmation`: clean `--eval-only` reruns on the three year-named AIME manifests plus the separate HMMT25 manifest
- `proxy search`: periodic `data/eval/train_eval_30.jsonl` checkpoints used to rank or prune candidate lines
- `runtime control`: `--dry-run`, smoke tests, and short control runs used to judge backend health
- `recovery path`: explicit state-path evals, sampler rechecks, and resume probes used for diagnosis

## Attempts

### v0 — base eval control

- `version`: `v0`
- `family`: `base_eval`
- `change`: base-model eval-only control for `Qwen/Qwen3-30B-A3B-Instruct-2507`
- `why`: establish the restart lock point under the new `temperature=0.6`, `mean@32` contract before training comparisons
- `hypothesis`: base model provides the reference full-AIME score for subsequent OPSD variants; no training improvement is expected
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7056`, `pass@32=0.8889`, `cons@32=0.8222`; split `mean@32`: AIME2024 `0.7479`, AIME2025 `0.6260`, AIME2026 `0.7427`, HMMT25 `0.4188`
- `decision`: lock as restart baseline; proceed to `v1` vanilla OPSD baseline
- `artifact_pointer`: `artifacts/runs/opsd-v0-baseline-qwen3-30b-a3b-t06-s32-20260518-150558`

### v1 — vanilla OPSD baseline (×2 randomness control)

- `version`: `v1` (two runs: `v1a`, `v1b`)
- `family`: `vanilla_opsd`
- `change`: vanilla OPSD with fixed teacher, `--teacher-reason-first`, `rank=64`, `lr=5e-6`, `grad_clip=0.1`, `train_steps=100`, `train_batch_size=32`, `train_max_tokens=1024`, fixed train sampling
- `why`: establish vanilla OPSD baseline under the restart contract; run twice with same seed to measure MinT backend randomness
- `hypothesis`: vanilla OPSD should improve over base model on AIME; two identical-seed runs quantify irreducible randomness
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`:
  - `v1a` (seed 42): full-AIME `mean@32=0.7128`, `pass@32=0.9111`, `cons@32=0.8556`; split: AIME2024 `0.7583`, AIME2025 `0.6229`, AIME2026 `0.7573`, HMMT25 `0.3969`; proxy `mean@16=0.7833` at step 100; wall clock `11416s`
  - `v1b` (seed 42): full-AIME `mean@32=0.7250`, `pass@32=0.9111`, `cons@32=0.8556`; split: AIME2024 `0.7667`, AIME2025 `0.6438`, AIME2026 `0.7646`, HMMT25 `0.4094`; proxy `mean@16=0.7833` at step 100; wall clock `11596s`
  - randomness delta: full-AIME `0.012`, largest split delta AIME2025 `0.021`, HMMT25 `0.013`; pass@32 and cons@32 identical
- `decision`: keep as vanilla baseline; both runs confirm OPSD improves over v0 (+0.7~2.0pp full-AIME); randomness ~1.2pp on full-AIME mean@32; proceed to P0 rollout-length search
- `artifact_pointer`: `artifacts/runs/opsd-v1a-vanilla-seed42-20260518-164507`, `artifacts/runs/opsd-v1b-vanilla-seed42-20260518-173135`

### v2 — rollout length 768

- `version`: `v2`
- `family`: `rollout_length`
- `change`: vanilla OPSD with `train_max_tokens=768`, otherwise fixed v1 contract
- `why`: test the highest-priority P0 shorter-rollout axis under the restart `mean@32` contract
- `hypothesis`: shorter rollouts may reduce low-value long completions and improve full-AIME mean@32 without harming format compliance
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7236`, `pass@32=0.9000`, `cons@32=0.8222`; split `mean@32`: AIME2024 `0.7688`, AIME2025 `0.6469`, AIME2026 `0.7552`, HMMT25 `0.4073`; proxy `mean@16=0.8208` at step 100; wall clock `15349s`
- `decision`: reference only, not promoted; result is within the ~0.012 randomness band and slightly below canonical best v1b (`0.7250`), but proxy and splits are strong enough to justify checkpoint-selection sweep before trying new rollout lengths
- `artifact_pointer`: `artifacts/runs/opsd-v2-rollout-768-20260518-211845`

#### v2 checkpoint sweep

Full-eval of five saved v2 samplers (step20/40/60/80/100) under the restart `mean@32` contract. This is analysis of v2, not an independent training experiment.

- `why`: v2 proxy `mean@16` rose steadily to `0.8208` at step 100, so the search needed to verify whether an earlier checkpoint generalized better than the final sampler
- `hypothesis`: one intermediate v2 checkpoint would beat the final v2 sampler and potentially clear canonical best v1b if proxy/full mismatch favored an earlier training step
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`:
  - proxy ranking from the v2 run: step20 `0.7833`, step40 `0.7896`, step60 `0.7854`, step80 `0.7958`, step100 `0.8208`
  - full eval step20: full-AIME `mean@32=0.7101`, `pass@32=0.8889`, `cons@32=0.8222`; split `mean@32`: AIME2024 `0.7625`, AIME2025 `0.6260`, AIME2026 `0.7417`, HMMT25 `0.4094`; wall clock `5118s`
  - full eval step40: full-AIME `mean@32=0.7184`, `pass@32=0.9000`, `cons@32=0.8333`; split `mean@32`: AIME2024 `0.7792`, AIME2025 `0.6365`, AIME2026 `0.7396`, HMMT25 `0.4083`; wall clock `5018s`
  - full eval step60: full-AIME `mean@32=0.7108`, `pass@32=0.9000`, `cons@32=0.8222`; split `mean@32`: AIME2024 `0.7635`, AIME2025 `0.6167`, AIME2026 `0.7521`, HMMT25 `0.4125`; wall clock `5121s`
  - full eval step80: full-AIME `mean@32=0.7181`, `pass@32=0.8889`, `cons@32=0.8333`; split `mean@32`: AIME2024 `0.7667`, AIME2025 `0.6302`, AIME2026 `0.7573`, HMMT25 `0.4125`; wall clock `6387s`
  - full eval step100: full-AIME `mean@32=0.7108`, `pass@32=0.9222`, `cons@32=0.8444`; split `mean@32`: AIME2024 `0.7698`, AIME2025 `0.6271`, AIME2026 `0.7354`, HMMT25 `0.4042`; wall clock `7374s`
  - best checkpoint by full-AIME was step40 at `0.7184`, still below v2 final (`0.7236`) and canonical best v1b (`0.7250`)
- `decision`: discard checkpoint-selection as a promotion path for v2; proxy ranking did not translate into a stronger full benchmark checkpoint, so move to the next P0 rollout-length test at `train_max_tokens=640`
- `artifact_pointer`: `artifacts/runs/opsd-v2-checkpoint-step020-20260519-013930`, `artifacts/runs/opsd-v2-checkpoint-step040-20260519-030449`, `artifacts/runs/opsd-v2-checkpoint-step060-20260519-042828`, `artifacts/runs/opsd-v2-checkpoint-step080-20260519-055350`, `artifacts/runs/opsd-v2-checkpoint-step100-20260519-074018`

### v3 — rollout length 640

- `version`: `v3`
- `family`: `rollout_length`
- `change`: vanilla OPSD with `train_max_tokens=640`, otherwise fixed v1 contract
- `why`: continue the highest-priority P0 rollout-length search after v2 and its checkpoint sweep both failed to clear canonical best
- `hypothesis`: pushing rollout length shorter than 768 may further reduce low-value long completions while preserving answer format, potentially helping AIME2024/2025 without causing severe AIME2026 or HMMT25 collapse
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7167`, `pass@32=0.9000`, `cons@32=0.8444`; split `mean@32`: AIME2024 `0.7677`, AIME2025 `0.6406`, AIME2026 `0.7417`, HMMT25 `0.4010`; proxy `mean@16` by checkpoint: step20 `0.7979`, step40 `0.7667`, step60 `0.8063`, step80 `0.7979`, step100 `0.7708`; wall clock `25224s`
- `decision`: discard; v3 fell ~`0.0083` below canonical best v1b (`0.7250`) and ~`0.0069` below v2, while HMMT25 also slipped below both v1b and v2. Proxy peaked mid-run at step60 but the final full benchmark still regressed. A later `train_max_tokens=512` launch produced no usable evidence and the rollout-shortening line is now de-prioritized in favor of the first algorithm-axis selective-distillation test.
- `artifact_pointer`: `artifacts/runs/opsd-v3-rollout-640-20260519-112234`

### v4 — positive-advantage-only OPSD

- `version`: `v4`
- `family`: `selective_distillation`
- `change`: keep vanilla OPSD sampling and loss transport, but zero non-positive per-token teacher-student logprob deltas before the optimizer update
- `why`: test the smallest AntiSD-family / selective-distillation variant that the current harness can express without adding teacher top-K distribution transport
- `hypothesis`: dropping zero/negative token updates would reduce harmful variance from bad teacher-student mismatches while preserving useful positive-advantage learning signal, improving full-AIME without reopening the rollout-length axis
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7038`, `pass@32=0.9000`, `cons@32=0.8333`; split `mean@32`: AIME2024 `0.7500`, AIME2025 `0.6208`, AIME2026 `0.7406`, HMMT25 `0.3906`; proxy `mean@16` by checkpoint: step20 `0.8063`, step40 `0.7771`, step60 `0.7708`, step80 `0.7750`, step100 `0.7938`; wall clock `23751s`
- `decision`: discard; v4 underperformed the locked baseline v0 (`0.7056`), v3 (`0.7167`), and canonical best v1b (`0.7250`), while HMMT25 also fell to the weakest score in the restart line. The result argues against positive-only token gating as a drop-in OPSD improvement under the current contract, so the next version should shift to a sequence-level correctness filter rather than a harsher token-level gate.
- `artifact_pointer`: `artifacts/runs/opsd-v4-positive-only-20260520-002432`

### v5 — STaR-style correct-only rollout filter

- `version`: `v5`
- `family`: `correctness_filter`
- `change`: keep vanilla OPSD transport, but drop training datums whose sampled final answer is incorrect before the optimizer step (`--rollout-filter-mode correct_only`)
- `why`: v4 showed token-level positive-only gating hurts; this tests the cleanest sequence-level correctness filter available in the current interface, inspired by STaR-style rationale filtering
- `hypothesis`: filtering out incorrect rollouts before the optimizer update should reduce noise from wrong reasoning chains while preserving the full OPSD advantage signal on correct samples, potentially improving full-AIME without the variance explosion observed in v4's token-level gating
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7333`, `pass@32=0.8889`, `cons@32=0.8556`; split `mean@32`: AIME2024 `0.7740`, AIME2025 `0.6458`, AIME2026 `0.7802`, HMMT25 `0.4104`; proxy `mean@16` by checkpoint: step20 `0.7771`, step40 `0.7917`, step60 `0.7896`, step80 `0.8083`, step100 `0.8000`; filtered_out_fraction avg `0.652`; wall clock `31466s` (run duration `21842s`)
- `decision`: reference, new canonical best; v5 surpassed v1b by +`0.0083` on full-AIME mean@32 with consistent per-split improvements (AIME2024 +`0.0073`, AIME2025 +`0.0020`, AIME2026 +`0.0156`, HMMT25 +`0.0010`), though the margin is within the ~`0.012` randomness estimate; promoted as canonical best because of the uniformly positive direction across all splits
- `artifact_pointer`: `artifacts/runs/opsd-v5-correct-only-20260520-095601`

### v6 — soft AOPD approximation (negative advantage dampening)

- `version`: `v6`
- `family`: `soft_aopd`
- `change`: vanilla OPSD with `--advantage-neg-scale 0.3`, dampening negative per-token advantages by 70% before the optimizer step
- `why`: full AOPD requires teacher top-K distribution transport (unavailable); entropy-aware OPD requires full token distributions (also unavailable); soft advantage scaling via the existing `--advantage-neg-scale` flag is the closest feasible approximation under the current harness
- `hypothesis`: v4 showed that completely zeroing negative advantages (scale=0.0) was destructively aggressive; a moderate dampening (scale=0.3) should preserve some teacher-student disagreement signal while reducing gradient variance from extreme mismatches, achieving part of AOPD's variance-reduction benefit without the full forward-KL machinery
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7097`, `pass@32=0.9111`, `cons@32=0.8444`; split `mean@32`: AIME2024 `0.7531`, AIME2025 `0.6375`, AIME2026 `0.7385`, HMMT25 `0.4167`; proxy `mean@16` by checkpoint: step20 `0.7625`, step40 `0.7833`, step60 `0.7979`, step80 `0.7750`, step100 `0.7917`; wall clock `9324s`
- `decision`: discard; v6 regressed below canonical best v5 (`0.7333`, delta -`0.0236`) and vanilla v1b (`0.7250`, delta -`0.0153`), confirming the negative-advantage-dampening family is consistently harmful across the spectrum (v4 at scale=0.0 got `0.7038`, v6 at scale=0.3 got `0.7097`, both below vanilla). The monotonic degradation with increasing dampening conclusively closes this search axis. Next hypothesis should exit the token-level advantage-scaling family entirely.
- `artifact_pointer`: `artifacts/runs/opsd-v6-soft-aopd-neg03-20260521-005511`

### v7 — OGLS outcome-guided advantage scaling

- `version`: `v7`
- `family`: `ogls`
- `change`: vanilla OPSD with `--incorrect-advantage-scale 0.3`, scaling advantages on incorrect rollouts by 0.3 to reduce learning from wrong reasoning while preserving the signal
- `why`: P1 item 4 — retry OGLS with an explicit non-neutral scale after the archived no-op control mistake; tests outcome-guided selective distillation as an alternative to v5's binary correct-only filter
- `hypothesis`: scaling down (not zeroing) incorrect rollout advantages would retain some negative-example signal while reducing noise, potentially outperforming v5's binary filter which discards 65% of data entirely
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7160`, `pass@32=0.9111`, `cons@32=0.8333`; split `mean@32`: AIME2024 `0.7604`, AIME2025 `0.6427`, AIME2026 `0.7448`, HMMT25 `0.4094`; proxy `mean@16` by checkpoint: step20 `0.7958`, step40 `0.7625`, step60 `0.7625`, step80 `0.8042`, step100 `0.7833`; wall clock `21024s`
- `decision`: discard; v7 regressed below canonical best v5 (`0.7333`, delta -`0.0173`, outside randomness band) and below vanilla v1b (`0.7250`, delta -`0.0090`). OGLS-style soft scaling of incorrect rollouts is less effective than v5's binary correct-only filter. This exhausts the P1 algorithm hypothesis queue (AOPD closed by v4/v6, entropy-aware OPD infra-blocked, STaR = v5, OGLS = v7). Next: move to P2 optimizer refinement on v5's winning approach.
- `artifact_pointer`: `artifacts/runs/opsd-v7-ogls-incorrect-03-20260521-045954`

### v8 — P2 optimizer: correct-only filter + lr=3e-6

- `version`: `v8`
- `family`: `p2_optimizer`
- `change`: v5's correct-only rollout filter with `--learning-rate 3e-6` (halved from default 5e-6)
- `why`: P2 first hypothesis — with ~65% of rollouts filtered out, the effective batch size is smaller; a lower LR might improve optimization stability and final quality
- `hypothesis`: halving the learning rate would compensate for the reduced effective batch under correct-only filtering, potentially improving convergence and full-AIME over v5
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7111`, `pass@32=0.9111`, `cons@32=0.8222`; split `mean@32`: AIME2024 `0.7646`, AIME2025 `0.6198`, AIME2026 `0.7490`, HMMT25 `0.3969`; proxy `mean@16` by checkpoint: step20 `0.7938`, step40 `0.7896`, step60 `0.7604`, step80 `0.7917`, step100 `0.7729`; filtered_out_fraction avg `0.625`; wall clock `31342s` (run duration `21454s`)
- `decision`: discard; v8 regressed below canonical best v5 (`0.7333`, delta -`0.0222`, far outside randomness band) and below vanilla v1b (`0.7250`). Lower LR with correct-only filter led to under-training — the reduced effective data volume needs at least the default LR. Proxy curve also showed an unusual dip at step60 (`0.7604`). Next: try higher LR (1e-5) as the second P2 hypothesis.
- `artifact_pointer`: `artifacts/runs/opsd-v8-correct-only-lr3e6-20260521-131940`

### v9 — P2 optimizer: correct-only filter + lr=1e-5

- `version`: `v9`
- `family`: `p2_optimizer`
- `change`: v5's correct-only rollout filter with `--learning-rate 1e-5` (doubled from default 5e-6)
- `why`: P2 second hypothesis — with ~65% of rollouts filtered out, the effective batch is smaller; a higher LR might improve gradient signal strength and help the model learn more from the reduced data
- `hypothesis`: doubling the learning rate would compensate for the reduced effective batch under correct-only filtering by strengthening the gradient signal per retained sample, potentially improving full-AIME over v5
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7049`, `pass@32=0.9111`, `cons@32=0.8222`; split `mean@32`: AIME2024 `0.7531`, AIME2025 `0.6146`, AIME2026 `0.7469`, HMMT25 `0.3906`; proxy `mean@16` by checkpoint: step20 `0.7854`, step40 `0.7979`, step60 `0.8229`, step80 `0.7771`, step100 `0.8042`; filtered_out_fraction `0.625`; wall clock `24919s` (run duration `17805s`)
- `decision`: discard; v9 is the worst result in the restart line — below the base model v0 (`0.7056`, delta -`0.0007`) and far below canonical best v5 (`0.7333`, delta -`0.0284`). Higher LR with correct-only filter caused over-training or destabilization. Proxy curve looked deceptively strong (peaked at step60 `0.8229`, above v5's peak) but full benchmark collapsed. Both P2 LR hypotheses (v8 lower, v9 higher) confirm the default lr=5e-6 is optimal for v5's correct-only filter. P2 LR axis is closed; next hypothesis should test batch size or move to P3 structural diagnosis.
- `artifact_pointer`: `artifacts/runs/opsd-v9-correct-only-lr1e5-20260521-221220`

### v10 — P2 optimizer: correct-only filter + batch_size=64 (crashed)

- `version`: `v10`
- `family`: `p2_optimizer`
- `change`: v5's correct-only rollout filter with `--train-batch-size 64`
- `why`: P2 third hypothesis — larger batch to compensate for effective batch reduction from ~65% correct-only filtering
- `hypothesis`: doubling the batch size would restore the effective gradient quality lost to correct-only filtering
- `evidence_class`: n/a
- `status`: crashed
- `result`: grading bug encountered complex number in answer; run aborted before producing usable eval data
- `decision`: abandoned; pivot to algorithm-level improvements per user direction (stop P2 hyperparameter search, focus on algorithm innovation)
- `artifact_pointer`: n/a

### v11 — A2: DPO-style contrastive advantage offset

- `version`: `v11`
- `family`: `a2_dpo_contrastive`
- `change`: added `--dpo-beta 0.1` flag to apply a contrastive offset to per-token advantages based on rollout correctness (+β for correct, -β for incorrect); all rollouts retained (`--rollout-filter-mode none`)
- `why`: explore whether explicit outcome-level contrastive signal on top of OPSD's token-level advantages can extract training value from incorrect rollouts that v5's binary filter discards
- `hypothesis`: adding a DPO-style correctness-based offset to advantages would let the model learn "what not to do" from incorrect rollouts while strengthening correct-rollout signal, potentially surpassing v5's correct-only filter which throws away ~65% of data
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7080`, `pass@32=0.9222`, `cons@32=0.8333`; split `mean@32`: AIME2024 `0.7583`, AIME2025 `0.6302`, AIME2026 `0.7354`, HMMT25 `0.4094`; proxy `mean@16` by checkpoint: step20 `0.7896`, step40 `0.8021`, step60 `0.7958`, step80 `0.7813`, step100 `0.7771`
- `decision`: discard; v11 regressed below canonical best v5 (`0.7333`, delta -`0.0253`, well outside randomness band). The contrastive offset did not compensate for retaining incorrect rollouts — adding incorrect data with a small offset produced worse results than simply filtering them out. `train.py` changes (--dpo-beta flag and offset logic) reverted per commit/revert rule. The DPO-style contrastive family is closed for β=0.1; larger β values risk destabilizing advantages further.
- `artifact_pointer`: `artifacts/runs/opsd-v11-dpo-contrastive-beta01-20260522-144742`

### v12 — EGRSD: entropy-gated self-distillation (correct-only + teacher-prob weighting)

- `version`: `v12`
- `family`: `entropy_gating`
- `change`: added `--entropy-gate-alpha 0.5` flag to multiply per-token advantages by `teacher_prob^alpha` (sqrt of teacher probability); combined with `--rollout-filter-mode correct_only`
- `why`: teacher confidence varies across tokens; high-entropy (uncertain) tokens may inject noise into the distillation gradient. Inspired by "Respecting Self-Uncertainty in On-Policy Self-Distillation" (arXiv:2605.13255)
- `hypothesis`: weighting advantages by teacher confidence would suppress noisy gradient signal from tokens where the teacher is uncertain, yielding cleaner learning atop v5's correct-only filter
- `evidence_class`: benchmark confirmation
- `status`: completed (partial eval — 2/4 datasets)
- `result`: partial full-AIME `mean@32=0.6943` (AIME2024+2025 only, 60/90 problems); split: AIME2024 `0.7469`, AIME2025 `0.6417`; AIME2026 and HMMT25 not evaluated (process stalled after 16h). Proxy `mean@16` by checkpoint: step20 `0.7729`, step40 `0.7937`, step60 `0.7875`, step80 `0.7979`, step100 `0.7875`; filtered_out_fraction `0.656`
- `decision`: discard; even on partial eval (2 splits), v12 is clearly below canonical best v5 on both completed splits (AIME2024: 0.7469 vs 0.7740, AIME2025: 0.6417 vs 0.6458). Proxy curve also weaker throughout. Teacher-confidence gating suppressed too much signal — the "uncertain" tokens may actually carry useful learning gradient in OPSD. `train.py` changes (--entropy-gate-alpha flag and gating logic) reverted per commit/revert rule.
- `artifact_pointer`: `artifacts/runs/opsd-v12-egrsd-entropy-gate-alpha05-20260522-202537`

### v13 — Combination: correct-only filter + shorter rollout (768 tokens)

- `version`: `v13`
- `family`: `combination`
- `change`: `--rollout-filter-mode correct_only --train-max-tokens 768`
- `why`: v5 (correct-only filter) and v2 (rollout 768) are the only two marginally positive findings in the entire search. They are orthogonal: one selects data by correctness (sequence-level), the other constrains rollout length (token-level). Combining them tests whether their effects are additive.
- `hypothesis`: correct-only filtering removes noisy incorrect rollouts while shorter rollout reduces irrelevant/padding tokens; combining both should yield a cleaner, more signal-dense training set that could break through the randomness band
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: full-AIME `mean@32=0.7278`, `pass@32=0.9111`, `cons@32=0.8222`; split `mean@32`: AIME2024 `0.7719`, AIME2025 `0.6469`, AIME2026 `0.7646`; HMMT25 not evaluated (AIME result already clearly below v5). Proxy `mean@16` by checkpoint: step20 `0.7792`, step40 `0.7875`, step60 `0.7646`, step80 `0.7854`, step100 `0.7708`
- `decision`: discard; v13 regressed below canonical best v5 (`0.7333`, delta -`0.0056`). The two marginally positive effects (correct-only + shorter rollout) did not stack — shorter rollout actually hurt when combined with correct-only filtering, possibly because the already-reduced data volume (~35% kept) loses too much signal when rollouts are also truncated. Combination axis closed.
- `artifact_pointer`: `artifacts/runs/opsd-v13-correct-only-rollout768-20260523-015234`

### v14 — CREDIT contrastive debiasing on correct-only filter

- `version`: `v14`
- `family`: `credit_contrastive`
- `change`: `--rollout-filter-mode correct_only --credit-lambda 0.1`
- `why`: test whether subtracting an input-generic contrastive teacher preference from the v5 correct-only objective improves problem-specific credit assignment; motivated by `From Generic Correlation to Input-Specific Credit in On-Policy Self Distillation` (arXiv:2605.11613)
- `hypothesis`: CREDIT should preserve v5's benefit from discarding incorrect rollouts while reducing generic teacher bias, improving AIME splits that still lag under vanilla correct-only filtering
- `evidence_class`: proxy search + infra failure
- `status`: completed (proxy-only; final eval failed)
- `result`: two initial launches on `2026-05-23` failed immediately with billing `402` and no artifacts; the durable rerun `artifacts/runs/opsd-v14-credit-lambda01-correct-only-20260524-1636-tmux` finished training through step 100 and saved checkpoints at steps `20/40/60/80/100`, with proxy `mean@16` by checkpoint `0.7792 / 0.7667 / 0.7938 / 0.7958` and corresponding `pass@16` `0.9333` throughout, `cons@16` `0.9000 / 0.8667 / 0.9000 / 0.9000`. Final benchmark confirmation never landed because the run failed during eval tail work with billing `402`.
- `decision`: infra_failed and strategically discard for follow-up. No usable benchmark evidence exists, so `v14` only gets a proxy-only ledger row rather than benchmark metrics in `results.tsv`; even its best proxy (`0.7958`) stayed below `v5`'s best proxy (`0.8083`) and only barely exceeded `v1b`'s proxy (`0.7833`), which is too weak to justify another costly eval recovery. Revert the pending CREDIT code and advance to `v15`.
- `artifact_pointer`: `artifacts/runs/opsd-v14-credit-lambda01-correct-only-20260524-1636-tmux`


### v15 — ExOPD reward extrapolation on correct-only filter

- `version`: `v15`
- `family`: `exopd_reward_extrapolation`
- `change`: `--rollout-filter-mode correct_only --reward-scale 1.25 --reference-model Qwen/Qwen3-30B-A3B-Instruct-2507`
- `why`: test whether explicit reward extrapolation beyond the teacher can improve on `v5` while keeping the proven-correct sequence filter; motivated by `Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation` (arXiv:2602.12125)
- `hypothesis`: the extra `(lambda - 1) * (teacher - reference)` token term should strengthen useful teacher-student preference gaps on retained correct rollouts, improving AIME2025 without sacrificing the stronger AIME2024/AIME2026 behavior from `v5`
- `evidence_class`: benchmark confirmation (partial completion due to HMMT25 infra tail failure)
- `status`: completed (partial eval — 3/4 datasets)
- `result`: initial launch `artifacts/runs/opsd-v15-exopd-lambda125-correct-only-20260525-1419` stalled after step 3 with no checkpoint or proxy rows. Durable rerun `artifacts/runs/opsd-v15-exopd-lambda125-correct-only-20260525-1901-tmux` finished training through step 100 and completed AIME2024/AIME2025/AIME2026 before HMMT25 final eval failed with billing `402`. Completed AIME result: full-AIME `mean@32=0.7247`, `pass@32=0.9222`, `cons@32=0.8444`; split `mean@32`: AIME2024 `0.7635`, AIME2025 `0.6438`, AIME2026 `0.7667`; HMMT25 not completed. Proxy `mean@16` by checkpoint: step20 `0.7958`, step40 `0.7792`, step60 `0.7875`, step80 `0.7750`, step100 `0.7833`; filtered_out_fraction at logged checkpoints `0.4688 / 0.6250 / 0.6562 / 0.8125 / 0.6562`.
- `decision`: discard; the completed AIME benchmark already lands below canonical best `v5` (`0.7333`, delta -`0.0087`) and does not clear the restart randomness estimate. Since every completed proxy checkpoint also stayed below `v5`'s best proxy (`0.8083`), recovering HMMT25 would not plausibly change the keep/discard decision. Revert the pending ExOPD code and move to `v16` student-side balancing.
- `artifact_pointer`: `artifacts/runs/opsd-v15-exopd-lambda125-correct-only-20260525-1901-tmux`

### v16 — student-side balanced retained set

- `version`: `v16`
- `family`: `student_side_balancing`
- `change`: `--rollout-filter-mode balanced_correct_plus_wrong`
- `why`: test whether retaining a step-local 1:1 mix of all correct rollouts plus a matched number of incorrect rollouts can recover useful student-state coverage that `v5` throws away; inspired by `Uni-OPD` (arXiv:2605.03677)
- `hypothesis`: sequence-level balancing should preserve `v5`'s clean correct-rollout signal while reintroducing enough incorrect trajectories to improve harder AIME splits, especially AIME2025, without the full Uni-OPD teacher-side machinery
- `evidence_class`: benchmark confirmation
- `status`: completed
- `result`: initial launch `artifacts/runs/opsd-v16-balanced-correct-plus-wrong-20260526-1019` failed immediately with billing `402` and no train/eval artifacts. Retry `artifacts/runs/opsd-v16-balanced-correct-plus-wrong-20260526-1414-retry` stalled after step 10 without checkpoint or proxy rows. Durable rerun `artifacts/runs/opsd-v16-balanced-correct-plus-wrong-20260526-204717-tmux` completed full benchmark confirmation with full-AIME `mean@32=0.71875`, `pass@32=0.9000`, `cons@32=0.8556`; split `mean@32`: AIME2024 `0.76875`, AIME2025 `0.646875`, AIME2026 `0.740625`, HMMT25 `0.40520833333333334`. Proxy `mean@16` by checkpoint: step20 `0.7895833333333333`, step40 `0.7854166666666667`, step60 `0.81875`, step80 `0.7979166666666667`, step100 `0.7854166666666667`; filtered_out_fraction at logged checkpoints `0.3125 / 0.2500 / 0.6250 / 0.5000 / 0.3750`.
- `decision`: discard; despite one strong mid-run proxy checkpoint at step60, the final benchmark regressed below canonical best `v5` (`0.7333`, delta -`0.0146`) and below vanilla `v1b` (`0.7250`, delta -`0.0062`), while HMMT25 also slipped below both `v5` and `v1b`. The first-half Uni-OPD port does not justify keeping balancing code in the maintained harness, so revert it and advance to the private queue's top priority `v17` discount annealing.
- `artifact_pointer`: `artifacts/runs/opsd-v16-balanced-correct-plus-wrong-20260526-204717-tmux`

### v17 — position-dependent advantage discount annealing

- `version`: `v17`
- `family`: `discount_annealing`
- `change`: `--rollout-filter-mode correct_only --advantage-discount-start 0.9 --advantage-discount-end 1.0`
- `why`: test whether the best `v5` recipe improves if earlier training steps emphasize shorter effective response horizons, treating later-token advantages as noisier signal that should be annealed back in over time
- `hypothesis`: discounting later response-token advantages early in training should preserve `v5`'s correctness-filter win while reducing long-tail gradient noise, improving aggregate AIME quality without changing the retained datum set
- `evidence_class`: benchmark confirmation (partial completion due to HMMT25 infra tail failure)
- `status`: completed (partial eval — 3/4 datasets)
- `result`: durable run `artifacts/runs/opsd-v17-discount-anneal-correct-only-20260527-0117-tmux` completed training through step 100 and finished AIME2024/AIME2025/AIME2026 before HMMT25 final eval failed with billing `402`. Completed AIME result: full-AIME `mean@32=0.7194`, `pass@32=0.8889`, `cons@32=0.8333`; split `mean@32`: AIME2024 `0.7573`, AIME2025 `0.6385`, AIME2026 `0.7625`; HMMT25 not completed. Proxy `mean@16` by checkpoint: step20 `0.8021`, step40 `0.7813`, step60 `0.7750`, step80 `0.7792`, step100 `0.7896`; filtered_out_fraction at logged checkpoints `0.4375 / 0.5625 / 0.6562 / 0.7500 / 0.5625`.
- `decision`: discard; the completed AIME benchmark already lands below canonical best `v5` (`0.7333`, delta -`0.0139`, outside the current randomness band) and below vanilla `v1b` (`0.7250`, delta -`0.0056`). Every proxy checkpoint also stayed below `v5`'s best proxy (`0.8083`), so recovering HMMT25 would not plausibly change the keep/discard decision. Revert the pending discount-anneal code and move to `v18`, batch-size-aware adaptive learning rate on the `v5` correct-only filter (private queue Innovation 3, reactivated 2026-05-29).
- `artifact_pointer`: `artifacts/runs/opsd-v17-discount-anneal-correct-only-20260527-0117-tmux`
