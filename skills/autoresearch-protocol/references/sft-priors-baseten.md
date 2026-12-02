# SFT hyperparameter priors — Baseten

Source: **"Post-Training Science for Supervised Fine-Tuning"**, O'Neill,
Jayasekara, Partridge (Baseten). One-factor-at-a-time sweeps across Qwen3
(0.6B–32B) and Llama 3.1/3.2 (1B/3B/8B), three Qwen3 MoEs (30B-A3B, 80B-A3B,
235B-A22B), LoRA and full fine-tuning, on four real customer SFT datasets, each
with a customer-built task judge. Selections made on validation NLL; cross-cell
comparisons reported as improvement over the pretrained baseline.

Use these to **seed** a sweep grid (step 3 of the search loop), not to skip the
run. Directions are the robust findings; magnitudes carry the quoted
uncertainty. The arbiter is always the experiment's own primary metric.

## The measurable defaults

| Lever | Prior default | Uncertainty / scope |
|-------|---------------|---------------------|
| LoRA learning rate | **1e-3** | flat across 0.6–32B and both families; size exponent brackets 0. Committing to 1e-3 everywhere costs < 0.01 nats vs per-cell tuning. Token-heavy data drifts it +0.18 dex/decade (still in basin). |
| Full-FT learning rate | **3e-5** | ~33× below LoRA; loosely identified, drifts up ~2× faster than LoRA with token load (token-heavy data → higher optimum). |
| LR schedule | **cosine** | at the calibrated 1e-3 LoRA rate cosine beats constant by ~0.045 nats and acts as the stability guardrail at high LR; constant only helps when the chosen LR is already too low. |
| Global batch | **16** (default) | no single best value — trades loss vs cost. Smaller batch = more steps = lower loss at fixed token budget; one-epoch wall-clock ~batch-invariant, memory caps it. Optimal LR is ~batch-invariant. |
| LoRA rank | **64**, cheaper **32** | rank adds usable capacity to ~64 then plateaus; rank 32 gives up ≤ 0.003 nats at ~half the params. Rank 8/16 under-capacity; 128 adds < 0.001 nats. (1-epoch, 5k-example regime.) |
| LoRA α | **32** | best scale in every cell at the 1e-3 LR; 16 and 64 both worse. **α/r standard scaling.** |
| Epochs | **~2 ceiling** | val NLL overfits past ~2 epochs while judged task quality does not improve and instruction-following (IFEval) erodes. Adding fresh examples lowers loss but does **not** raise the ~2-epoch ceiling. |
| LoRA vs full-FT | LoRA recovers **~98%** of full-FT improvement | full-FT wins all 72 matched-NLL comparisons but by small margins, while training 3–13% of the params. Gap narrows with scale (~0.008 nats at 0.6B → ~0.003 at 32B). |
| Optimizer (Muon) | LR ≈ **AdamW/3** | marginally lower val NLL + flatter minimum; task quality even; **more** general instruction-following retained. Narrow advantage; tested full-FT only. |

## Does validation loss predict task quality?

- **Within** a fixed (model, dataset, recipe) cell: yes — Spearman −0.38 to
  −0.88. Selection by loss is sound inside a recipe.
- **Across** model families: no — a lower-NLL model can score worse with the
  judge. Never rank across families by loss.
- Loss-landscape flatness (Fisher trace) adds nothing reliable at matched loss
  for in-domain selection; it instead tracks retained general capability.

This is exactly the within-recipe caveat in the skill's search loop.

## MoE placement (informational for this repo)

An MoE fine-tunes like a dense model at roughly the **geometric mean of its
active and total** parameters. For 30B-A3B the measured dense-equivalent is a
median **8.5B** (far above its 3.3B active count), close to the active/total
geometric mean of **10.1B** — so it reaches ~8B-dense quality at a 3B active
cost. The flat 1e-3 LoRA
rule transferred blind to all three MoEs. Relevant if a line ever sweeps
`Qwen3-30B-A3B` (already a judge model in `customer_service`).

## How these line up with this repo's current recipes

Grounding, not prescription — each is a candidate sweep, to be settled by the
experiment's own metric:

- **`customer_service` uses `learning_rate=1e-4`** — 10× below the paper's LoRA
  optimum of 1e-3. A direct sweep candidate. (Note the repo passes this through
  `--learning-rate`; the wrapper recipe is rank32 / 5ep / cosine / bs8.)
- **`customer_service` trains 5 epochs** — above the paper's ~2-epoch ceiling.
  Its registry shows judged `eval_judge_score` rising through ep5 and then
  turning over: under the 4B judge ep4 → ep5 = 0.808 → 0.826, while ep6 and a
  halved-LR (5e-5, swept as the rank32-optimal "lr halved" hypothesis) variant
  were both tried and **rejected below ep5** (5e-5 underfit — train NLL 0.49 vs
  0.16 at 1e-4, not converged in 5 epochs), so ep5 is the adopted optimum (not
  an open ceiling). Re-evaluated under the stricter 30B judge the adopted
  ordering holds (ep4 < ep5; ep6/5e-5 stay below ep5 by the uniform-offset
  argument, not re-run under 30B) — only the headline rescales (0.826 → 0.767), per the within-recipe caveat: the judge
  contract changed, so absolute scores are not comparable across the 4B/30B
  rulers, but the *ranking* survives. This is still a **prior-vs-reality
  disagreement worth recording**: the paper's erosion-driven ~2-epoch ceiling is
  measured on full-context customer data with IFEval as the cross-check, while
  this task's judge rewards exactly the concise material-recall behavior more
  epochs sharpen — so the optimum landed at ep5 here, not ~2. Treat the
  ~2-epoch number as a hypothesis to test per task, not a cap to impose.
- **rank 32 / cosine** — already aligned with the paper (rank 32 = the cheaper
  recommended setting; cosine = the recommended schedule).
- **α is not directly testable in this repo today.** The shared SFT path exposes
  `--rank` but no `--lora-alpha` flag (`train.py` passes only `rank` to the
  training client, no alpha kwarg). The α=32 prior is informational until an alpha knob is added
  to the scaffold's SFT profile and `train.py`.
- **Muon / MoE priors are informational** — no experiment currently runs a Muon
  optimizer arm or full-FT, so these seed future directions rather than an
  immediate sweep.

## Caveat from the source

The paper's datasets are built by iterative SFT to pass their own judge, so the
judge is not independent of the training target (they use IFEval as a
cross-criterion check). Read the priors as "fit-to-task-as-specified"
directions; they are strong defaults to start from, not guarantees for a
differently-constructed task.
