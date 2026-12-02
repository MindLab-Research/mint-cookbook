# RL hyperparameter priors — repo-grounded (GRPO / OPSD)

Source: this repo's own checked RL lines (`dapo-aime` direct-GRPO, `opsd-aime`
on-policy self-distillation) plus the `$mint-api` RL section. Unlike
`sft-priors-baseten.md` (one external paper), this table is distilled from
in-repo autoresearch evidence, so its "scope" is the MinT RL harness itself.

Use these to **seed** an RL sweep grid (step 3 of the search loop), not to skip
the run. RL optima are far more task- and reward-shape-dependent than SFT, so
treat every number here as a starting point the experiment's own metric must
confirm.

## The measurable defaults

| Lever | Prior default | Uncertainty / scope |
|-------|---------------|---------------------|
| RL learning rate | **5e-6** (OPSD) / **1e-4** (direct-GRPO) | strongly objective-dependent. `opsd-aime` swept both directions off 5e-6 and **both regressed** (3e-6 under-trained at ~63% data filtered → 0.711; 1e-5 over-trained → 0.705), confirming 5e-6 optimal *for that correct-only-filter objective*. `dapo-aime` runs 1e-4. No transferable cross-objective RL LR. |
| LoRA rank | **32–64** | `dapo-aime` rank 32 (long-ctx rank 16); `opsd-aime` rank 64. `opsd-aime` found **rank 16 negative and rank 128 over the supported max** — so 32–64 is the usable band, smaller hurts. (Matches `$mint-api`: RL small ranks often suffice, but here <32 regressed.) |
| `group_size` (trajectories/prompt) | **8–16** | `$mint-api` range 4–16; `dapo-aime` uses 16 (8 on long-context). Trades reward signal quality vs rollout cost. |
| `groups_per_batch` | **32** (short) / **4** (long-ctx) | the closest verl-style train-batch knob; `dapo-aime` 32 at 4k ctx, 4 at 32k ctx — scales **down** as rollout length grows to fit memory/throughput. |
| Train temperature | **1.0–1.1** | `dapo-aime` 1.0, `opsd-aime` 1.1 (with top_p 0.95, top_k 20). Higher = more exploration. **Often frozen, not swept** — `opsd-aime` explicitly fixes train sampling and searches elsewhere. |
| Eval temperature | **0.6** | `opsd-aime` eval at 0.6 / num_samples 32 / top_p 0.95 for `mean@k`; keep eval sampling fixed and separate from train sampling. |
| Rollout length (`max_tokens`) | **task-dependent; shorter often wins** | `opsd-aime`'s single clearly-positive new axis was **shorter** rollout (`train_max_tokens=768`). Highest-priority axis to sweep after a baseline; long-context needs an explicit runtime override (`dapo-aime` 32k). |
| Objective / reward shaping | **the real RL search axis** | bigger lever than LR. `opsd-aime` v5 STaR-style **correct-only rollout filter** was the new canonical best (mean@32 0.733, +0.008); `dapo-aime` uses dynamic-sampling filter + overlong-buffer penalty. Sweep objective/filter/entropy before micro-tuning LR. |

## What ranks an RL version

- Primary signal is the benchmark metric (e.g. `mean@k` pass rate), **not**
  training loss — RL has no clean validation-NLL analogue, so the SFT
  "select-by-loss within recipe" rule does not transfer. Select by the held-out
  task metric directly.
- Watch train-side diagnostics as health, not as the selection signal: reward
  stability, accepted-vs-trained groups, rollout-wave behavior, throughput,
  client health (`dapo-aime` signal list).
- Improvements within the per-run randomness band (`opsd-aime` quotes ~±0.012 on
  mean@32) are not real frontier moves — confirm with repeated eval before
  recording a kept point.

## How these line up with this repo's RL lines

- **`opsd-aime`**: rank 64, train_temp 1.1 (frozen), LR 5e-6 (confirmed optimal
  for correct-only filter), objective = `response_only_sampled_token_advantages`.
  Search axes: rollout length, objective/filter, entropy, checkpoint selection —
  **not** train sampling.
- **`dapo-aime`**: rank 32, GRPO 180 steps, groups_per_batch 32, group_size 16,
  rl_lr 1e-4, rl_temp 1.0, dynamic-sampling + overlong-buffer shaping. Long-ctx
  variant drops to rank 16 / gpb 4 / group_size 8 for 32k rollouts.

## Caveat

RL priors are weaker than SFT priors: optima move with the reward definition,
the filter, and the rollout budget, and the two in-repo lines already disagree
on LR (5e-6 vs 1e-4) because their objectives differ. Read this table as
"where the repo's RL lines have landed and what they found load-bearing," not as
a transferable law. The objective/reward axis dominates; tune it before the
scalar knobs.
