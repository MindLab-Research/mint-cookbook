# Autoresearch Registry

Tracked attempt index for maintained LawBench search lines.
This file is an index, not a process diary.
Detailed process evidence belongs in `artifacts/research/`.
`LOCAL.md` is optional private scratch space, not a tracked evidence layer.

## Entry schema

Each entry should state:

- `version`
- `family`
- `change`
- `why`
- `hypothesis` (expected improvement on which specific tasks, and the reasoning)
- `evidence_class`
- `status`
- `result`
- `decision`
- `artifact_pointer`

## Attempts


### 2026-05-05 attempt 1: `v1_base_reweighted`

- `version`: `v1`
- `family`: `v1_base_reweighted`
- `change`: run the recovered 101070-row foundation manifest `data/train/v1_base_reweighted.jsonl` with wrapper-default `learning_rate=5e-5`, `max_steps=80`; after the wrapper stalled post-checkpoint, promote the saved step-80 sampler through clean eval-only proxy confirmation
- `why`: expose the foundation stage as the first real autoresearch recipe and test whether simple benchmark-aligned reweighting is already competitive before any task-specific overlay is added
- `hypothesis`: `v1_base_reweighted` should improve the base-model proxy baseline broadly, with particular upside on weak baseline tasks such as `2-1`, `1-1`, and `2-10`, while preserving stronger application tasks well enough to become the first canonical proxy leader of the reset search chain
- `evidence_class`: wrapper proxy-search evidence plus clean proxy confirmation; clean full confirmation is still pending rerun after the reset-gate correction
- `status`: `completed`
- `result`: wrapper periodic proxy improved from step-20 `0.5007403272048225` to step-40 `0.5176641500419206` and step-60 `0.5193064414822656`; the wrapper stalled after saving the step-80 sampler, and the clean proxy rerun from that sampler reached `0.5179160024053064`
- `decision`: `keep_as_canonical_proxy_leader` because this is the first completed recipe in the reset search chain and therefore defines the current canonical proxy leader; it has not yet been promoted to checked full-benchmark best because the earlier full confirmation path was aborted under the superseded pre-reset gate rule
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v1-base-reweighted-lr5e5-proxy80-search-qwen3-4b-20260505-095121; clean_proxy=artifacts/runs/eval-proxy-v1-step80-clean-20260505-compare; partial_full_aborted=artifacts/runs/eval-full-v1-step80-clean-20260505-rerun`


### 2026-05-05 attempt 2: `v2_document_corrections`

- `version`: `v2`
- `family`: `v2_document_corrections`
- `change`: run `data/train/v2_document_corrections.jsonl` with wrapper-default `learning_rate=5e-5`, `max_steps=80`, adding the `document_corrections_v1` overlay on top of the canonical reset-chain foundation
- `why`: `v1` established the first reset-chain proxy leader, but `2-1 document-correction` remained a direct targeted repair lever worth isolating before moving to later overlays
- `hypothesis`: `v2_document_corrections` should improve `2-1 document-correction` enough to lift proxy beyond `v1`, while avoiding regressions large enough to erase the broader gains from the foundation reweighting
- `evidence_class`: wrapper proxy-search evidence plus clean proxy/full confirmation
- `status`: `completed`
- `result`: wrapper periodic proxy reached step-20 `0.5040172508079135`, step-40 `0.5194977887894702`, step-60 `0.522933567032006`, and step-80 `0.5219310473851827`; the best wrapper checkpoint was step-60, whose clean proxy rerun reached `0.5220925124628943` while the clean full rerun reached `0.48041830872122615`
- `decision`: `keep_as_canonical_proxy_leader_but_not_checked_full_best` because the clean proxy rerun surpassed `v1` and becomes the new canonical reset-chain proxy leader, but the clean full rerun still missed the checked-full target `0.481771351064637`
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v2-document-corrections-lr5e5-proxy80-search-qwen3-4b-20260505-123227; clean_proxy=artifacts/runs/eval-proxy-v2-step60-clean-20260505-compare; clean_full=artifacts/runs/eval-full-v2-step60-clean-20260505-rerun`


### 2026-05-05 attempt 3: `v3_marriage_disputes`

- `version`: `v3`
- `family`: `v3_marriage_disputes`
- `change`: run `data/train/v3_marriage_disputes.jsonl` with wrapper-default `learning_rate=5e-5`, `max_steps=80`, adding the `marriage_disputes_v2` overlay as the next canonical single-overlay ablation after `v2`
- `why`: `v2` repaired `2-1` enough to become the canonical proxy leader, but `2-3 marriage-dispute-identification` remained flat versus `v1` and still looked like the clearest targeted repair lever
- `hypothesis`: `v3_marriage_disputes` should improve `2-3 marriage-dispute-identification` enough to lift proxy beyond `v2`, while keeping the `2-1` repair and broader application performance intact
- `evidence_class`: wrapper proxy-search evidence plus clean proxy/full confirmation
- `status`: `completed`
- `result`: wrapper periodic proxy reached step-20 `0.5110645610722298`, step-40 `0.5309932846111654`, step-60 `0.5345262044949586`, and step-80 `0.5348552247133409`; wrapper final full reached `0.4835740662448821`; the clean proxy rerun at the best wrapper checkpoint (step-80) reached `0.5335479406651374` and the clean full rerun reached `0.48460760003052067`
- `decision`: `promote_as_canonical_proxy_leader_and_checked_full_best` because the clean proxy rerun surpassed `v2` and the clean full rerun beat the previous checked-full target `0.481771351064637`
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v3-marriage-disputes-lr5e5-proxy80-search-qwen3-4b-20260505-155441; clean_proxy=artifacts/runs/eval-proxy-v3-step80-clean-20260505-compare; clean_full=artifacts/runs/eval-full-v3-step80-clean-20260505-rerun`


### 2026-05-05 attempt 4: `v4_trigger_words`

- `version`: `v4`
- `family`: `v4_trigger_words`
- `change`: run `data/train/v4_trigger_words.jsonl` with wrapper-default `learning_rate=5e-5`, `max_steps=80`, adding the `trigger_words_v7` overlay on top of the shared reweighted foundation branch
- `why`: `v3` established the new checked full-benchmark best, but `2-10 trigger-word-extraction` remains one of the weakest absolute proxy tasks and only improved modestly versus the prior leader
- `hypothesis`: `v4_trigger_words` should improve `2-10 trigger-word-extraction` enough to challenge the new `v3` proxy leader, while preserving the `2-3` repair and the broader gains on `1-2`, `2-8`, and `2-9`
- `evidence_class`: wrapper proxy-search evidence only; clean proxy/full confirmation not attempted because the run failed the step-40 gate
- `status`: `completed`
- `result`: wrapper periodic proxy reached step-20 `0.5107070362058804` and step-40 `0.5236861913365611`; this improved over baseline and `v2`, but still remained below the current canonical proxy leader `0.5335479406651374`
- `decision`: `discard_at_step40_gate` because the targeted `2-10` overlay did not recover enough proxy margin to beat `v3`, so there is no promotion to clean proxy/full confirmation
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v4-trigger-words-lr5e5-proxy80-search-qwen3-4b-20260505-192439`


### 2026-05-05 attempt 5: `v5_legal_qa_choice`

- `version`: `v5`
- `family`: `v5_legal_qa_choice`
- `change`: run `data/train/v5_legal_qa_choice.jsonl` with wrapper-default `learning_rate=5e-5`, `max_steps=80`, adding the strict single-choice legal-QA overlay as the next canonical single-overlay ablation after `v4`
- `why`: `v4` failed the step-40 proxy gate, while `1-2 legal-qa` still shows substantial remaining headroom on the checked-best `v3` line and is the next canonical targeted repair lever in the versioned search chain
- `hypothesis`: `v5_legal_qa_choice` should improve `1-2 legal-qa` enough to challenge the `v3` proxy leader, while preserving the `2-3` marriage-dispute repair and keeping `2-10` from collapsing further
- `evidence_class`: wrapper proxy-search evidence only; clean proxy/full confirmation not attempted because the run failed the step-40 gate
- `status`: `completed`
- `result`: wrapper periodic proxy reached step-20 `0.5077083693382639` and step-40 `0.5160264930096574`; this remained well below the current canonical proxy leader `0.5335479406651374`
- `decision`: `discard_at_step40_gate` because the strict legal-QA overlay did not recover enough proxy margin to challenge `v3`, so there is no promotion to clean proxy/full confirmation
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v5-legal-qa-choice-lr5e5-proxy80-search-qwen3-4b-20260505-203646`


### 2026-05-05 attempt 6: `v6_reading_comprehension`

- `version`: `v6`
- `family`: `v6_reading_comprehension`
- `change`: run `data/train/v6_reading_comprehension.jsonl` with wrapper-default `learning_rate=5e-5`, `max_steps=80`, adding the reading-comprehension overlay as the next canonical maintained line after `v5`
- `why`: `v5` failed the step-40 proxy gate, while `2-5 reading-comprehension` still presents remaining headroom on the checked-best `v3` line and the maintained version chain explicitly reserves `v6` for this overlay
- `hypothesis`: `v6_reading_comprehension` should improve `2-5 reading-comprehension` enough to challenge the `v3` proxy leader, while preserving the `2-3` marriage-dispute repair and not further weakening application tasks
- `evidence_class`: wrapper proxy-search evidence only; clean proxy/full confirmation not attempted because the run failed the step-40 gate
- `status`: `completed`
- `result`: wrapper periodic proxy reached step-20 `0.5008681059508486` and step-40 `0.5226620789657624`; this remained below the current canonical proxy leader `0.5335479406651374`
- `decision`: `discard_at_step40_gate` because the reading-comprehension overlay did not recover enough proxy margin to challenge `v3`, so there is no promotion to clean proxy/full confirmation
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v6-reading-comprehension-lr5e5-proxy80-search-qwen3-4b-20260505-215336`


### 2026-05-05 attempt 7: `v7_trigger_words_plus_reading`

- `version`: `v7`
- `family`: `v7_trigger_words_plus_reading`
- `change`: run `data/train/v7_trigger_words_plus_reading.jsonl` with wrapper-default `learning_rate=5e-5`, `max_steps=80`, combining the trigger-word and reading-comprehension overlays into the first post-maintained composite line
- `why`: `v4` and `v6` both failed as single overlays, but they targeted two of the weakest residual proxy tasks, so a composite overlay is the next documented version in the maintained manifest map and may recover additive gains
- `hypothesis`: `v7_trigger_words_plus_reading` should improve both `2-10 trigger-word-extraction` and `2-5 reading-comprehension` enough to narrow the gap to the `v3` proxy leader, while preserving the already-validated `2-3` repair
- `evidence_class`: wrapper proxy-search evidence only; clean proxy/full confirmation not attempted because the run failed the step-40 gate
- `status`: `completed`
- `result`: wrapper periodic proxy reached step-20 `0.5102156854846969`, step-40 `0.5231988297113725`, step-60 `0.5268060217230699`, and step-80 `0.5229228938345936`; peak was step-60 but still remained well below the current canonical proxy leader `0.5335479406651374`; wrapper final full reached `0.48319045937223654`
- `decision`: `discard_at_step40_gate` because the composite trigger-word + reading-comprehension overlay did not recover enough proxy margin to challenge `v3`, so there is no promotion to clean proxy/full confirmation
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v7-trigger-words-plus-reading-lr5e5-proxy80-search-qwen3-4b-20260505-224723`


### 2026-05-06 attempt 8: `v8_lr3e5`

- `version`: `v8`
- `family`: `v8_lr3e5`
- `change`: run `data/train/v3_marriage_disputes.jsonl` (canonical best manifest) with `learning_rate=3e-5` instead of default `5e-5`, all other params at default (`max_steps=80`, `rank=16`, `batch_size=256`)
- `why`: v3 canonical best shows category-3 legal reasoning regressions (-0.058 on 3-5, -0.057 on 3-3, -0.039 on 3-1, -0.036 on 3-2) suggesting SFT is degrading pretrained knowledge; a lower lr should reduce parameter disruption and preserve base capabilities
- `hypothesis`: lr=3e-5 should reduce category-3 regressions by making smaller parameter changes, at the cost of slower category-2 gains, with net positive on proxy avg
- `evidence_class`: wrapper proxy-search evidence only; stopped at step-40 gate failure
- `status`: `completed`
- `result`: step-20 proxy `0.4922` (barely above baseline `0.4920`), step-40 proxy `0.4942`; only +0.002 gain from step 20 to step 40; application-level avg held at `0.5752` (suggesting base knowledge preserved) but overall proxy far too low due to insufficient learning on category-2 tasks
- `decision`: `discard_at_step40_gate` because lr=3e-5 is too conservative — the model barely learns above baseline within 40 steps, and the cosine schedule causes effective lr to decay too fast at this low base rate
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v8-lr3e5-proxy80-search-qwen3-4b-20260506-214148`


### 2026-05-07 attempt 9: `v9_warmup01`

- `version`: `v9`
- `family`: `v9_warmup01`
- `change`: code axis — added `--warmup-ratio` CLI flag to train.py, ran `data/train/v3_marriage_disputes.jsonl` with `warmup_ratio=0.1` (8 steps linear warmup) and default `learning_rate=5e-5`
- `why`: category-3 regressions may be caused by large early parameter updates disrupting pretrained knowledge; linear warmup reduces initial disruption
- `hypothesis`: 10% warmup should preserve base model knowledge during early steps, reducing category-3 regressions while maintaining category-2 gains at lr=5e-5
- `evidence_class`: wrapper proxy-search evidence only; stopped early at step 20
- `status`: `completed`
- `result`: step-20 proxy `0.4942` — identical to v8's step-40 result and barely above baseline; warmup slowed early learning (by design) but the fundamental issue is lr=5e-5 being suboptimal for LoRA
- `decision`: `discard_early_stop` because step-20 signal shows warmup at lr=5e-5 is still too slow; per LoRA literature (Biderman et al. 2024), optimal LoRA lr should be ~10x higher (~1e-4); pivoting to higher lr
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v9-warmup01-proxy80-search-qwen3-4b-20260507-011620`
- `code_commit`: `3f2119a` (warmup-ratio feature) — reverted in `3a4f485`


### 2026-05-07 attempt 10: `v10_lr1e4`

- `version`: `v10`
- `family`: `v10_lr1e4`
- `change`: run `data/train/v3_marriage_disputes.jsonl` (canonical best manifest) with `learning_rate=1e-4` instead of default `5e-5`, all other params at default (`max_steps=80`, `rank=16`, `batch_size=256`)
- `why`: per LoRA literature (Biderman et al. 2024), optimal LoRA learning rate is ~10x higher than full fine-tuning; all prior experiments used lr=5e-5 which is suboptimal for LoRA rank=16
- `hypothesis`: lr=1e-4 should produce faster convergence and potentially better proxy/full results, especially on category-2 understanding tasks that showed strong improvement potential; risk of degeneration at higher lr
- `evidence_class`: wrapper proxy-search evidence plus clean full-benchmark confirmation
- `status`: `completed`
- `result`: proxy trajectory: step-20 `0.5268`, step-40 `0.5355` (peak, passes proxy gate vs 0.5335), step-60 `0.5236`, step-80 `0.5266`; wrapper full (step-80) `0.4879`; **clean full (step-40) `0.4889`** — both beat canonical best full `0.4846`; step-40 is the optimal checkpoint — faster convergence at higher lr means peak earlier, then overfitting past step 40; step-20 showed 1/5 repetition degeneration which resolved by step 40 as lr decayed; loss curve healthy, no spikes
- `decision`: `promote_as_new_canonical_best` — step-40 clean full eval `0.4889` beats v3 checked full `0.4846` (+0.004); key task improvements: 3-1 (+0.045), 2-10 (+0.049), 2-3 (+0.022), 2-1 (+0.017); main regression: 2-9 (-0.033); confirms LoRA-optimal lr hypothesis
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v10-lr1e4-proxy80-search-qwen3-4b-20260507-015355; clean_full_step40=artifacts/runs/eval-full-v10-step40-confirm-20260507-044221`


### 2026-05-07 attempt 11: `v11_lr1e4_step40`

- `version`: `v11`
- `family`: `v11_lr1e4_step40`
- `change`: run `data/train/v3_marriage_disputes.jsonl` with `learning_rate=1e-4` and `max_steps=40` (40-step cosine schedule, fully converged at step 40) instead of v10's 80-step cosine with step-40 checkpoint
- `why`: v10 peaks at step 40 from an 80-step cosine (lr≈52% at step 40); a 40-step cosine should converge more completely at the same step budget, potentially giving better final quality
- `hypothesis`: 40-step cosine should produce a fully converged model at step 40 (lr≈0), eliminating residual learning noise and potentially improving both proxy and full; expected risk is overfit if convergence is too tight
- `evidence_class`: wrapper proxy-search evidence plus clean full-benchmark confirmation
- `status`: `completed`
- `result`: proxy `0.5685` (dramatically better than v10's `0.5355`, +0.033); but clean full eval `0.4858` — BELOW v10's `0.4889` (-0.003); key regressions vs v10: 2-3 (-0.056), 2-10 (-0.040), 2-1 (-0.018); key improvements: 2-2 (+0.026), 3-3 (+0.020), 2-9 (+0.017); the 40-step cosine overfits to training distribution (inflating proxy) while losing generalization on targeted tasks
- `decision`: `discard_full_gate_fail` — proxy inflated by schedule-dependent overfit to training distribution; full eval does not beat v10; the 80-step cosine step-40 checkpoint has better generalization due to implicit early-stopping (lr still active at step 40)
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v11-lr1e4-step40-search-qwen3-4b-20260507-050858; clean_full=artifacts/runs/eval-full-v11-step40-confirm-20260507-064718`


### 2026-05-07 attempt 12: `v12_trigger_words_lr1e4`

- `version`: `v12`
- `family`: `v12_trigger_words_lr1e4`
- `change`: run `data/train/v4_trigger_words.jsonl` with `learning_rate=1e-4` and `max_steps=40` (40-step cosine), retrying the trigger-words overlay that failed at lr=5e-5 in v4
- `why`: v4 trigger-words overlay failed at lr=5e-5 (proxy 0.5237); lr=1e-4 is confirmed optimal for LoRA — the overlay might work under the better lr regime
- `hypothesis`: trigger-words overlay at lr=1e-4 should improve 2-10 trigger-word-extraction and potentially beat v11's proxy (0.5685), since the overlay was designed for this task and the higher lr enables faster learning
- `evidence_class`: wrapper proxy-search evidence only; stopped at step-40 proxy gate
- `status`: `completed`
- `result`: step-20 proxy `0.5165`, step-40 proxy `0.5275`; fails proxy gate vs v10 (`0.5355`) and dramatically worse than v11 same-schedule baseline (`0.5685`); the v4 trigger-words manifest trades marriage-dispute examples for trigger-word examples, and this trade is net negative
- `decision`: `discard_at_step40_gate` — trigger-words overlay hurts even at lr=1e-4; the marriage-disputes data in v3 is more valuable than trigger-word data
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v12-trigger-words-lr1e4-step40-search-qwen3-4b-20260507-065223`


### 2026-05-07 attempt 13: `v13_pruned_statute`

- `version`: `v13`
- `family`: `v13_pruned_statute`
- `change`: run `data/train/v13_pruned_statute.jsonl` (v3 manifest with statute-interpretation pruned from 42k to 15k, 77k total) with `learning_rate=1e-4`, `max_steps=80` (80-step cosine)
- `why`: statute-interpretation dominates v3 at 41%; reducing it to 19% creates a more balanced distribution, potentially reducing category-3 forgetting by shifting relative training weight toward case-application and other tasks
- `hypothesis`: more balanced task distribution should preserve category-3 capabilities better while maintaining category-2 gains, improving full eval even if proxy drops slightly
- `evidence_class`: wrapper proxy-search evidence only; stopped at step-40 proxy gate
- `status`: `completed`
- `result`: step-20 proxy `0.5154`, step-40 proxy `0.5218`; fails proxy gate vs v10 (`0.5355`, delta -0.014); the pruned manifest is clearly worse — statute-interpretation data provides useful transfer learning, not just noise; step-20→40 gain (+0.006) is smaller than v10's (+0.009)
- `decision`: `discard_at_step40_gate` — data pruning hurts; the full 105k v3 manifest is already well-composed for the current recipe
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v13-pruned-statute-lr1e4-proxy80-search-qwen3-4b-20260507-080846`


### 2026-05-07 attempt 14: `v14_rank32`

- `version`: `v14`
- `family`: `v14_rank32`
- `change`: run `data/train/v3_marriage_disputes.jsonl` with `rank=32` (doubled from default 16), `learning_rate=1e-4`, `max_steps=80` (80-step cosine)
- `why`: rank=16 constrains LoRA capacity; rank=32 doubles trainable parameters, potentially enabling more complex adaptation; data mix axis exhausted (6 failures), switching to rank axis
- `hypothesis`: more LoRA capacity should improve learning on complex tasks while the cosine schedule prevents overfitting; risk is the lr=1e-4 being too aggressive for the higher rank
- `evidence_class`: wrapper proxy-search evidence only; stopped at step-40 proxy gate
- `status`: `completed`
- `result`: step-20 proxy `0.5206` (reasonable, -0.006 vs v10), but step-40 proxy **collapsed** to `0.4940` (below baseline 0.4920!); the step-20→40 delta is -0.027 (vs v10's +0.009); rank=32 at lr=1e-4 causes severe overfitting — model learns too fast with too many parameters, then catastrophically forgets
- `decision`: `discard_at_step40_gate` — rank=32 at lr=1e-4 causes catastrophic overfitting; the optimal lr scales ~1/sqrt(rank), so rank=32 would need lr≈7e-5, but that's untested
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v14-rank32-lr1e4-proxy80-search-qwen3-4b-20260507-092816`


### 2026-05-07 attempt 15: `v15_rank32_lr7e5`

- `version`: `v15`
- `family`: `v15_rank32_lr7e5`
- `change`: run `data/train/v3_marriage_disputes.jsonl` with `rank=32`, `learning_rate=7e-5`, `max_steps=80` (80-step cosine)
- `why`: v14 showed rank=32 at lr=1e-4 causes catastrophic overfitting; per 1/sqrt(rank) scaling, rank=32 should use lr≈7e-5
- `hypothesis`: lr=7e-5 at rank=32 should avoid the catastrophic overfitting seen in v14 while benefiting from increased LoRA capacity
- `evidence_class`: abandoned — user excluded rank axis from this session
- `status`: `completed`
- `result`: killed at step 3; rank axis excluded by user instruction before meaningful results were obtained
- `decision`: `discard_user_excluded_axis` — user explicitly said "先不应该调 rank, 即本次 auto research 不需要调 rank"
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v15-rank32-lr7e5-proxy80-search-qwen3-4b-20260507-114953`


### 2026-05-07 attempt 16: `v16_format_aligned`

- `version`: `v16`
- `family`: `v16_format_aligned`
- `change`: run `data/train/v16_format_aligned.jsonl` — v3 manifest with "You are a Chinese legal assistant.\n...\nAnswer:" wrapper stripped from 82,565/105,166 prompts; all other params at v10 defaults (lr=1e-4, max_steps=80, rank=16, batch_size=256)
- `why`: 78.5% of training data uses an English system-prompt wrapper while all 20 eval tasks use Chinese-native instructions; this format mismatch creates distribution shift between train and eval; notably, marriage-dispute-identification (100% Chinese-native format) shows the largest improvement (+0.115 full vs base), consistent with format alignment helping
- `hypothesis`: stripping the English wrapper should improve format alignment between train and eval, boosting transfer to eval tasks that use structured Chinese instructions; expected improvements on legal-qa (1-2), document-correction (2-1), and category-3 tasks where format differences compound the knowledge transfer gap; risk is that the wrapper provided useful instruction context that aids learning
- `evidence_class`: wrapper proxy-search evidence; early kill at step-20
- `status`: `completed`
- `result`: step-20 proxy `0.4942` — barely above baseline (0.4920), well below v10 step-20 (0.5268); delta vs v10 step-20: -0.033; early kill triggered (>0.02 below leader at step-20); the English wrapper provides critical domain calibration — stripping it leaves bare questions without legal context, degrading the training signal; category breakdowns: mem=0.3672, understanding=0.4546, application=0.5755 (all below v10)
- `decision`: `discard_early_kill_step20` — format alignment hypothesis disproved; the "You are a Chinese legal assistant" wrapper is a feature, not a bug; it provides domain calibration that outweighs format mismatch costs
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v16-format-aligned-lr1e4-proxy80-search-qwen3-4b-20260507-120500`


### 2026-05-07 attempt 17: `v17_batch128`

- `version`: `v17`
- `family`: `v17_batch128`
- `change`: run `data/train/v3_marriage_disputes.jsonl` with `batch_size=128` instead of default 256; all other params at v10 defaults (lr=1e-4, max_steps=80, rank=16)
- `why`: batch_size is an unexplored axis; smaller batch size introduces implicit regularization via noisier gradients; v10 overfits past step 40, so better regularization might extend the useful training window
- `hypothesis`: batch_size=128 should provide more gradient noise → slower overfitting → potentially better step-40 quality or ability to benefit from more steps; risk is that 80 steps with batch_size=128 sees only 10k examples (9.7% of data) vs 20k (19.5%) with batch_size=256
- `evidence_class`: wrapper proxy-search evidence; step-40 proxy gate
- `status`: `abandoned`
- `result`: step-20 eval hung for 2+ hours due to backend saturation; process killed; user redirected to system prompt experiment
- `decision`: `discard_backend_hang` — no interpretable recipe evidence; user redirected to system prompt axis
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v17-batch128-lr1e4-proxy80-search-qwen3-4b-20260507-143500`


### 2026-05-07 attempt 18: `v18_sysprompt`

- `version`: `v18`
- `family`: `v18_sysprompt`
- `change`: code axis — added `EVAL_SYSTEM_PROMPT = "You are a Chinese legal assistant."` to `build_eval_messages`, prepending a system message in both training and eval; ran `data/train/v3_marriage_disputes.jsonl` with v10 defaults (lr=1e-4, max_steps=80, rank=16, batch_size=256)
- `why`: 78.5% of training data includes "You are a Chinese legal assistant" in the user prompt wrapper, but eval prompts don't include it; adding a system message should provide domain calibration at eval time
- `hypothesis`: system prompt should improve eval by providing the legal domain context that the training data's wrapper provides; expected improvements on category-3 reasoning tasks where domain context matters most
- `evidence_class`: wrapper proxy-search evidence; early kill at step-20
- `status`: `completed`
- `result`: step-20 proxy `0.5049` — below v10 step-20 (`0.5268`), delta -0.022; triggered early kill signal (>0.02 below leader); adding system prompt to BOTH training and eval changes the training format (model sees system message + user message instead of just user message), which is detrimental
- `decision`: `discard_early_kill_step20` — system prompt in training changes format and hurts learning; the training data already embeds domain context in the user message
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v18-sysprompt-lr1e4-proxy80-search-qwen3-4b-20260507-164000`


### 2026-05-07 structural investigation: eval-only system prompt

- `version`: n/a (eval-only, no training)
- `family`: `eval_sysprompt_structural`
- `change`: eval-only investigation — ran v10 step-40 weights through full eval with system prompt "You are a Chinese legal assistant." prepended as system message, using the new `--load-checkpoint-path` eval-only feature to recreate sampler from v10 state_path
- `why`: v18 tested system prompt in both train+eval; isolating the eval-only effect determines whether the domain calibration helps at inference time without changing training
- `hypothesis`: eval-only system prompt should provide domain context at inference time, potentially improving category-3 reasoning tasks where the base model's pretrained legal knowledge could be better activated
- `evidence_class`: structural investigation — full-benchmark eval on existing weights with eval-only code change
- `status`: `completed` (19/20 tasks; 3-8 crashed)
- `result`: avg `0.4807` (19 tasks) vs v10 `0.4889` (20 tasks), delta ≈ -0.025; **severe regressions on extraction tasks**: 2-10 (-0.189), 2-1 (-0.158), 2-3 (-0.107), 2-8 (-0.092), 1-1 (-0.053); **improvements on reasoning tasks**: 3-1 (+0.082), 3-3 (+0.070), 3-6 (+0.036), 3-7 (+0.030); system prompt causes the model to generate more verbose, explanatory responses instead of precise extractions
- `decision`: `discard_structural_investigation` — system prompt hurts extraction tasks far more than it helps reasoning tasks; net negative; the model was trained without system messages, so adding one at eval time shifts generation behavior away from the trained distribution
- `artifact_pointer`: `full=artifacts/runs/eval-full-v10-sysprompt-20260507-164500`


### 2026-05-07 attempt 19: `v19_batch128`

- `version`: `v19`
- `family`: `v19_batch128`
- `change`: run `data/train/v3_marriage_disputes.jsonl` with `batch_size=128` instead of default 256; all other params at v10 defaults (lr=1e-4, max_steps=80, rank=16); clean rerun of v17 batch_size axis (v17 was abandoned due to backend hang)
- `why`: batch_size is the last unexplored hyperparameter axis; smaller batch size provides implicit regularization via noisier gradients; v10 overfits past step 40, so better regularization might extend the useful training window
- `hypothesis`: batch_size=128 should provide more gradient noise → slower overfitting → potentially better step-40 quality; with half the batch, each step sees fewer examples but has more stochastic gradient updates
- `evidence_class`: wrapper proxy-search evidence; step-40 proxy gate
- `status`: `completed`
- `result`: step-20 proxy `0.5155` (vs v10 step-20 `0.5268`, delta -0.011); step-40 proxy `0.5219` (vs v10 step-40 `0.5355`, delta -0.014); category breakdown at step 40: mem=0.4403, understanding=0.5260, application=0.5372; training speed ~53-60s/step (vs ~97s at batch_size=256, as expected); loss curve: step-10 `1.222`, step-20 `0.980`, step-30 `0.856`, step-40 `0.981`
- `decision`: `discard_at_step40_gate` — batch_size=128 consistently underperforms batch_size=256 at both step-20 and step-40 checkpoints; the noisier gradients don't provide useful regularization, they just slow convergence; the 80-step cosine schedule with batch_size=256 already provides sufficient regularization via lr decay
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v19-batch128-lr1e4-proxy80-search-qwen3-4b-20260507-180000`


### 2026-05-07 attempt 20: `v20_weight_decay`

- `version`: `v20`
- `family`: `v20_weight_decay`
- `change`: code axis — add `weight_decay=0.01` to the optimizer while keeping the v10 data and training recipe (`data/train/v3_marriage_disputes.jsonl`, `lr=1e-4`, `max_steps=80`, `rank=16`, `batch_size=256`)
- `why`: v10 still leaves category-3 regressions, especially `3-1 statute-prediction-fact`; mild weight decay was the cleanest optimizer-side regularization lever that might preserve pretrained legal knowledge without changing prompts or data
- `hypothesis`: weight decay should reduce overfit and help category-3 reasoning, especially `3-1`, while preserving v10's gains on `2-3` and `2-10`
- `evidence_class`: wrapper proxy-search evidence plus clean full-benchmark confirmation
- `status`: `completed`
- `result`: step-20 proxy `0.5268`, step-40 proxy `0.5361` (slightly above v10's `0.5355`), so the line passed proxy gate; but clean full confirmation reached only `0.4871` vs v10's `0.4889` (-0.0018). Weight decay improved most category-3 tasks except `3-1`, which regressed catastrophically by about `-0.046`; `2-8` also regressed by about `-0.018`
- `decision`: `discard_full_gate_fail` — weight decay helps some reasoning slices but the `3-1` collapse is too large and wipes out the gains
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v20-wd01-lr1e4-proxy80-search-qwen3-4b-20260507-193507; clean_full=artifacts/runs/eval-full-v20-step40-retry2-20260507-225131`


### 2026-05-08 attempt 21: `v21_gradclip1`

- `version`: `v21`
- `family`: `v21_gradclip1`
- `change`: code axis — add `grad_clip_norm=1.0` in the training step while keeping the v10 recipe (`data/train/v3_marriage_disputes.jsonl`, `lr=1e-4`, `max_steps=80`, `rank=16`, `batch_size=256`)
- `why`: v10 and v20 both showed late-step instability or task collapse; gradient clipping was the next bounded optimizer-side stabilization hypothesis after weight decay failed on full eval
- `hypothesis`: clipping large updates should keep the useful step-20 learning while preventing the late-step degradation seen in unstable lines, giving a safer step-40 proxy
- `evidence_class`: wrapper proxy-search evidence; step-40 proxy gate
- `status`: `completed`
- `result`: step-20 proxy `0.5240` (close to v10 step-20 `0.5268`), but step-40 collapsed to `0.4938`; category breakdown at step 40 was mem `0.3679`, understanding `0.4525`, application `0.5770`
- `decision`: `discard_at_step40_gate` — gradient clipping preserved early learning but made late-step quality much worse, so it is not the right stabilization lever for this line
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v21-gradclip1-lr1e4-proxy80-search-qwen3-4b-20260508-011322`


### 2026-05-08 attempt 22: `v22_weighted_aligned`

- `version`: `v22`
- `family`: `v22_weighted_aligned`
- `change`: data-mix axis — build `data/train/v22_weighted_aligned.jsonl` by starting from `v3_marriage_disputes` and upweighting rows already tagged with `benchmark_contract_v1`, `document_corrections_v1`, `marriage_disputes_v2`, and `trigger_words_v6`, while preserving unique example ids
- `why`: v10 still underperformed on `2-3`, `2-10`, and `3-1`; the weighted-aligned manifest targets exactly those already-validated benchmark-relevant subsets without introducing a brand new task family
- `hypothesis`: the aligned subsets are the highest-signal rows in the existing corpus, so emphasizing them should improve the benchmark-critical extraction and marriage-dispute slices while keeping the legal reasoning recovery from v10
- `evidence_class`: wrapper proxy-search evidence under the maintained 80-step line
- `status`: `completed`
- `result`: step-20 proxy `0.5176`, step-40 proxy `0.5279`; this was still below v10's `0.5355`, so the line failed the maintained step-40 gate even though the curve was still rising and losses remained stable
- `decision`: `hold_for_structural_investigation` — the recipe did not clear the maintained gate, but the larger 150,368-row manifest looked underexposed rather than intrinsically bad
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v22-weighted-aligned-lr1e4-proxy80-search-qwen3-4b-20260508-034324; manifest=data/train/v22_weighted_aligned.jsonl`


### 2026-05-08 structural investigation: `v22` exposure gate

- `version`: `n/a`
- `family`: `weighted_aligned_exposure_structural`
- `change`: no-training diagnosis written to `artifacts/research/investigation_v22_exposure_gate_20260508.md`, comparing effective exposure fraction for `v10` vs `v22` under the maintained step-40 gate
- `why`: `v22` was a near miss, but its larger manifest meant the old gate was no longer comparing like for like
- `hypothesis`: the step-40 miss was caused by underexposure rather than a bad data mix; if the larger manifest is given matched exposure, it should surpass v10
- `evidence_class`: structural investigation
- `status`: `completed`
- `result`: step40 sees `10,240` examples in both runs, but that is `9.74%` of v10's 105,166-row manifest versus only `6.81%` of v22's 150,368-row manifest; a matched-exposure comparison point is around step60 on the larger manifest
- `decision`: `promote_to_longer_rerun` — do not judge the weighted-aligned line by step40 alone; rerun it with `max_steps=120` and use step60+ as the real proxy checkpoints
- `artifact_pointer`: `note=artifacts/research/investigation_v22_exposure_gate_20260508.md`


### 2026-05-08 attempt 23: `v23_weighted_aligned_120step`

- `version`: `v23`
- `family`: `v23_weighted_aligned_120step`
- `change`: rerun the same `data/train/v22_weighted_aligned.jsonl` recipe as `v22`, but with `max_steps=120`, `eval_every=20`, and `save_every=20` so the larger manifest gets exposure matched to and beyond v10
- `why`: the structural diagnosis on `v22` said the new data mix was underexposed under the historical 80-step gate; this rerun tests that claim directly
- `hypothesis`: once exposure is matched, the weighted-aligned manifest should recover `3-1` while improving `2-3` and `2-10`, and should beat v10 on both proxy and checked full eval
- `evidence_class`: wrapper proxy-search evidence plus clean full-benchmark confirmation
- `status`: `completed`
- `result`: proxy rose from step20 `0.5219` to step40 `0.5268`, step60 `0.5430`, step80 `0.5475`, and peaked at step100 `0.5554` before flattening slightly at step120 `0.5550`. The built-in post-train full eval failed from runtime infrastructure (`vLLM missing sampled-token logprob`), not from the recipe. Clean full confirmation on the step100 sampler reached `0.5079`, beating v10 by `+0.0191`
- `decision`: `promote_as_new_canonical_best` — the weighted-aligned line is the first post-v10 recipe with both a decisive proxy win and a checked full-benchmark improvement
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v23-weighted-aligned-120step-lr1e4-search-qwen3-4b-20260508-051304; clean_full=artifacts/runs/eval-full-v23-step100-confirm-20260508-084052`

### 2026-05-08 control rerun: `DISC-Law-SFT` full.jsonl + `v23` recipe

- `version`: `control`
- `family`: `disc_lawsft_fulljsonl_v23recipe_control`
- `change`: rerun the same `v23` hyperparameter recipe on `data/train/full.jsonl` to isolate the effect of switching back from the weighted-aligned manifest to the public DISC-Law-SFT full manifest
- `why`: compare a baseline-style supervised finetune on the original full train manifest against the promoted weighted-aligned best without changing optimizer, rank, batch size, or step budget
- `hypothesis`: the full manifest should still beat the raw base model, but should lag the exposure-matched weighted-aligned best because the training mix is less targeted
- `evidence_class`: control periodic proxy evidence plus separate clean full confirmation
- `status`: `completed`
- `result`: step-120 periodic proxy `0.5069978193225259`; separate eval-only full confirm on the saved step-120 sampler reached `0.47122110940398826`; this is `+0.0085` vs base-model full `0.4627609243226892`, but `-0.0367` vs `v23` checked best `0.5079`
- `decision`: `keep_as_control_baseline_only` — useful as an ablation of the `data/train/full.jsonl` manifest under the v23 recipe, but not a new numbered search version and not a replacement for the promoted weighted-aligned best
- `artifact_pointer`: `wrapper=artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-4b-20260508-134556; periodic=artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-4b-20260508-134556; full_confirm=artifacts/runs/eval-full-control-disc-lawsft-v23recipe-step120-confirm-20260508-2048`


### 2026-05-10 attempt 24: `v24_cleaned_scorer_bugfix`

- `version`: `v24`
- `family`: `v24_cleaned_scorer_bugfix`
- `change`: code axis bugfix in the cookbook evaluation path; switch the LawBench official scorer input from raw `assistant_text` to cleaned final-answer text so chat-template residue such as `<|im_end|>` is not scored as part of the answer
- `why`: structural scorer audit before resuming `v24` training showed that the cookbook integration was feeding raw chat output into the official scorer, while the official scorer contract assumes a clean `prediction` string; this risked systematically under-scoring historical full confirms
- `hypothesis`: if the low scores on weak tasks like `1-1`, `2-1`, `2-10`, and `3-2` were partly caused by residue contamination rather than model quality, then rescoring the same historical predictions with cleaned answer text should raise benchmark scores without changing model weights or ranking order
- `evidence_class`: evaluation-accounting correction plus historical full-confirm recomputation
- `status`: `completed`
- `result`: no new weights were trained and no new predictions were sampled. Using the existing `v23` full-confirm predictions from `artifacts/runs/eval-full-v23-step100-confirm-20260508-084052`, the cleaned scorer path raised `eval_lawbench_avg` from `0.5079264080828072` to `0.539103909232533` on the same prediction file. Historical recomputation bundle `artifacts/research/cleaned_scorer_recompute_20260510.json` also showed the same direction on `baseline`, `v10`, `v20`, and the `control` confirm, while preserving the ranking order
- `decision`: `promote_as_new_canonical_scoring_contract` — treat this as a numbered cookbook bugfix version because it changes the benchmark accounting contract materially, but record clearly that it is not a new training recipe or new model checkpoint
- `artifact_pointer`: `code=train.py,tests/test_train.py; canonical_best_sampler=artifacts/runs/eval-full-v23-step100-confirm-20260508-084052; recompute_bundle=artifacts/research/cleaned_scorer_recompute_20260510.json`


### 2026-05-11 attempt 25: `v25_legal_consultation_basis`

- `version`: `v25`
- `family`: `v25_legal_consultation_basis`
- `change`: build `data/train/v25_legal_consultation_basis.jsonl` by merging the high-confidence legal-consultation basis supplement onto `data/train/v22_weighted_aligned.jsonl`, then run the maintained 120-step lr=1e-4 recipe on the composite
- `why`: the prior weighted-aligned line was still underexposed at step 40 on the proxy gate, and the legal-consultation 3-8 slice looked like a plausible targeted repair lever if it could be merged into a larger batch-256-safe manifest
- `hypothesis`: adding the high-purity legal-consultation basis overlay should improve `3-8 legal-consultation` and possibly the broader 3-x slice without erasing the weighted-aligned gains; because the merged manifest stays large, the recipe should remain batch-compatible and should not stall the way the isolated supplement did
- `evidence_class`: wrapper proxy-search evidence plus clean full-benchmark confirmation
- `status`: `completed`
- `result`: periodic proxy on `data/eval/train_eval_1000.jsonl` climbed to step-20 `0.5526170865224073`, step-40 `0.5611343796458503`, step-60 `0.5558423535335488`, step-80 `0.5560062144592559`, step-100 `0.5611530293923634`, and step-120 `0.5631680261061187`. The final cleaned full eval from the completed run was `eval_lawbench_avg=0.5206` with companion metrics `eval_mem_avg=0.4147`, `eval_understanding_avg=0.5492`, `eval_application_avg=0.5113`, `eval_abstention_rate=0.0181`, so the proxy/full gap stayed large and the attempt did not beat the canonical best
- `decision`: `discard_full_gate_fail` — the merged legal-consultation basis composite is a useful diagnostic, but the final full benchmark regressed materially below the cleaned canonical best, so it should not be promoted as a new numbered best
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v25-legal-consultation-basis-async2-20260511-122106; basis_builder=data/train/build_legal_consultation_basis_manifest.py; merged_train=data/train/v25_legal_consultation_basis.jsonl; note=artifacts/research/v25_legal_consultation_basis_20260511.md`

### 2026-05-11 attempt 26: `v26_legal_consultation_shortbasis`

- `version`: `v26`
- `family`: `v26_legal_consultation_shortbasis`
- `change`: build `data/train/v26_legal_consultation_basis.jsonl` by filtering the v25 legal-consultation supplement down to shorter legal-basis segments, then rerun the maintained 120-step lr=1e-4 recipe on the composite
- `why`: v25 showed a large proxy/full gap, and the long basis segment looked like a plausible source of scorer mismatch; a shorter basis filter could better match the official 3-8 gold length distribution
- `hypothesis`: shorter legal-basis outputs would improve proxy-full alignment on 3-8 and reduce the overlong-answer penalty without erasing the weighted-aligned gains
- `evidence_class`: wrapper proxy-search evidence plus completed full-benchmark evaluation
- `status`: `completed`
- `result`: step-20 proxy reached `0.5169412217427671` on `data/eval/train_eval_1000.jsonl`, then rose to step-40 `0.5749367117775788`, step-60 `0.5508677261488029`, step-80 `0.5517595867017079`, step-100 `0.5566302597980395`, and step-120 `0.5567197890760859`. The completed wrapper run finished at final full `eval_lawbench_avg=0.5153629889309708` with `eval_mem_avg=0.41444008424821455`, `eval_understanding_avg=0.5273678791325024`, `eval_application_avg=0.5255876023497452`, and `eval_abstention_rate=0.0304`, so the short-basis filter still left a large proxy/full gap and did not beat the canonical best
- `decision`: `discard_full_gate_fail` because the step-40 proxy spike did not survive to the completed full benchmark, so the short-basis filter should remain a diagnostic line rather than a promoted recipe
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v26-legal-consultation-shortbasis-20260511-2100; full=artifacts/runs/sft-v26-legal-consultation-shortbasis-20260511-2100/eval/metrics.json; train_data=data/train/v26_legal_consultation_basis.jsonl; note=artifacts/research/v25_legal_consultation_basis_20260511.md`

### 2026-05-12 attempt 27: `v27_legal_consultation_format_aligned`

- `version`: `v27`
- `family`: `v27_legal_consultation_format_aligned`
- `change`: run `data/train/v27_legal_consultation_format_aligned.jsonl` with `learning_rate=1e-4`, `max_steps=120`, and a capped legal-consultation basis overlay (`--max-basis-chars 400`) merged onto `v22_weighted_aligned`
- `why`: `v25` and `v26` established that basis-length tuning alone did not resolve the proxy/full gap, so this run tested a format/contract alignment variant while preserving the weighted-aligned base
- `hypothesis`: capping the basis overlay should better match the scorer-facing answer shape, improve `3-8` without destroying `1-x`/`2-x` tasks, and narrow the proxy/full gap
- `evidence_class`: wrapper proxy-search evidence plus eval-only task-split confirm on the missing `3-8` slice
- `status`: `completed`
- `result`: wrapper periodic proxy reached step-20 `0.5729411049800215`, step-40 `0.5594617554696399`, step-60 `0.5328264837391522`, step-80 `0.5556`, step-100 `0.5645496792027003`, and step-120 `0.5682490629691662`; the 19/20 full confirm reached `0.5308403526030009` before a `429 rate_limited` failure on `3-8`; the standalone `3-8` confirm scored `0.20225003292637805`; the merged full average was `0.5144108366191698`
- `decision`: `discard_full_gate_fail` and move the next search axis to structural diagnosis
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v27-legal-consultation-format-aligned-20260511-2359; partial_full=artifacts/runs/sft-v27-legal-consultation-format-aligned-20260511-2359/eval/metrics.json; task38_only=artifacts/runs/eval-v27-task38-only-20260512-0001/eval/metrics.json; merged_full=0.5144108366191698`

### 2026-05-12 attempt 28: `v28_legal_consultation_format_tight`

- `version`: `v28`
- `family`: `v28_legal_consultation_format_tight`
- `change`: run `data/train/v28_legal_consultation_format_tight.jsonl` with `learning_rate=1e-4`, `max_steps=120`, and a tighter legal-consultation answer-format overlay merged onto `v22_weighted_aligned`
- `why`: `v27` kept the proxy strong but still failed the final full benchmark, so this run tightened the answer contract further to test whether more aggressive formatting would improve scorer-facing legal-consultation outputs
- `hypothesis`: a tighter legal-consultation format should preserve the strong proxy trajectory from `v27`, improve `3-8`, and reduce the proxy/full gap without erasing the weighted-aligned gains on the rest of the benchmark
- `evidence_class`: wrapper proxy-search evidence plus completed full-benchmark evaluation
- `status`: `completed`
- `result`: wrapper periodic proxy reached step-20 `0.5610512261885459`, step-40 `0.5341873188791812`, step-60 `0.5665499460082615`, step-80 `0.5679056130680216`, step-100 `0.5640314403095199`, and step-120 `0.5665736491377166`. The completed wrapper run finished at final full `eval_lawbench_avg=0.5154780206040775` with `eval_mem_avg=0.4150698481572322`, `eval_understanding_avg=0.5205991792097044`, `eval_application_avg=0.5341786154587553`, `eval_abstention_rate=0.0222`, and `3-8 legal-consultation=0.1724868546178743`, so the tighter format still did not beat the canonical best or close the proxy/full gap
- `decision`: `discard_full_gate_fail` and stop spending search budget on this legal-consultation formatting sub-axis
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v28-legal-consultation-format-tight-20260512-1030; full=artifacts/runs/sft-v28-legal-consultation-format-tight-20260512-1030/eval/metrics.json`

### 2026-05-15 base-model eval: `Qwen3-235B-A22B-Instruct-2507`

- `checkpoint`: `Qwen/Qwen3-235B-A22B-Instruct-2507`
- `change`: run `uv run train.py --eval-only --eval-data data/eval/full.jsonl` on the 235B Qwen3 base model to record a larger base-model reference on the same LawBench full benchmark
- `why`: keep a direct base-model comparison point alongside the maintained 4B base and SFT-AR lines
- `evidence_class`: completed full-benchmark evaluation
- `status`: `completed`
- `result`: the full benchmark completed at `eval_lawbench_avg=0.5943603765235503` with `eval_mem_avg=0.6679071654357989`, `eval_understanding_avg=0.5168415691633587`, `eval_application_avg=0.6728721884957278`, and `eval_abstention_rate=0.0092`
- `artifact_pointer`: `full=artifacts/runs/eval-base-qwen3-235b-20260514-235000; duration_seconds=6016.3`

### 2026-05-15 base-model eval: `Qwen3-30B-A3B-Instruct-2507`

- `checkpoint`: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- `change`: run `uv run train.py --eval-only --eval-data data/eval/full.jsonl` on the 30B Qwen3 base model to record a medium-size base-model reference on the same LawBench full benchmark
- `why`: keep a direct base-model comparison point between the maintained 4B and 235B base references
- `evidence_class`: completed full-benchmark evaluation
- `status`: `completed`
- `result`: the full benchmark completed at `eval_lawbench_avg=0.5375574528162134` with `eval_mem_avg=0.5555502431634985`, `eval_understanding_avg=0.4578414959216233`, `eval_application_avg=0.6327042013476297`, and `eval_abstention_rate=0.018`, with `duration_seconds=14282.7`
- `artifact_pointer`: `full=artifacts/runs/eval-base-qwen3-30b-20260515-013000-r32`

### 2026-05-16 control run: `Qwen3-30B-A3B-Instruct-2507` + `v23` recipe

- `version`: `control`
- `family`: `disc_lawsft_fulljsonl_v23recipe_control_30b`
- `checkpoint`: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- `change`: rerun the maintained `v23`-style control recipe on `data/train/full.jsonl` with the 30B base model to record a baseline-style SFT control point at the larger model scale
- `why`: establish a 30B control reference that can be compared directly against the 30B base and the 4B control / SFT-AR lines without promoting it into the numbered search chain
- `hypothesis`: the 30B control should beat the raw 30B base model because the DISC-Law-SFT control manifest still carries supervised signal, but it should remain a control-style reference rather than a numbered best
- `evidence_class`: control periodic proxy evidence plus final full confirmation
- `status`: `completed`
- `result`: the completed run reached `eval_lawbench_avg=0.5605403654088261` with `eval_mem_avg=0.5596485017324282`, `eval_understanding_avg=0.5027075581618733`, `eval_application_avg=0.6330543403866166`, `eval_abstention_rate=0.0121`, `train_steps=120`, `train_duration_seconds=7572.3`, `train_mean_nll=0.9036292118013148`, and `duration_seconds=16353.2`
- `decision`: `keep_as_control_baseline_only`
- `artifact_pointer`: `wrapper=artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-30b-20260516-013000-bs32; full=artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-30b-20260516-013000-bs32/eval/metrics.json`

### 2026-05-17 control run: `Qwen3-235B-A22B-Instruct-2507` + `v23` recipe

- `version`: `control`
- `family`: `disc_lawsft_fulljsonl_v23recipe_control_235b`
- `checkpoint`: `Qwen/Qwen3-235B-A22B-Instruct-2507`
- `change`: rerun the maintained `v23`-style control recipe on `data/train/full.jsonl` with the 235B base model to record a large-scale baseline-style SFT control point on the same LawBench full benchmark
- `why`: establish a direct 235B control reference against the existing 235B base model and the 30B / 4B control-style lines without promoting it into the numbered search chain
- `hypothesis`: the 235B control should beat the raw 235B base model because the DISC-Law-SFT control manifest still adds supervised signal, but the proxy/full gap may remain visible at larger scale
- `evidence_class`: control periodic proxy evidence plus final full confirmation
- `status`: `completed`
- `result`: the completed run reached periodic proxy scores of step20 `0.658357438189766`, step40 `0.6646896666891811`, step60 `0.6686808591327092`, step80 `0.6786030805778334`, step100 `0.6733888611305433`, and step120 `0.6727277805658942`; the final full benchmark landed at `eval_lawbench_avg=0.6113168447893116` with `eval_mem_avg=0.6952640996117343`, `eval_understanding_avg=0.5404221694599093`, `eval_application_avg=0.678948375245459`, `eval_abstention_rate=0.0081`, `train_steps=120`, `train_duration_seconds=12805.5`, `train_mean_nll=0.753363285861687`, and `duration_seconds=18883.5`
- `decision`: `keep_as_control_baseline_only`
- `artifact_pointer`: `wrapper=artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-235b-20260517-013930-bs8-tmux; full=artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-235b-20260517-013930-bs8-tmux/eval/metrics.json`

### 2026-05-19 large-model reference: `sftar_qwen3_235b_weighted_aligned_step40`

- `version`: `n/a` (large-model reference experiment, not a 4B numbered version; on-disk run dir retains the legacy `sft-v29-...` stamp)
- `family`: `sftar_qwen3_235b_weighted_aligned_step40`
- `change`: run `data/train/v22_weighted_aligned.jsonl` on `Qwen/Qwen3-235B-A22B-Instruct-2507` with `learning_rate=1e-4`, `rank=16`, `batch_size=8`, and a fresh `max_steps=40` cosine rerun, keeping periodic proxy on `data/eval/train_eval_1000.jsonl` and the final full benchmark on `data/eval/full.jsonl`
- `why`: the 235B control on `data/train/full.jsonl` already beat the raw 235B base model, so the next high-value question was whether the stronger 4B weighted-aligned recipe transfers upward at 235B scale before spending more budget on new data mixes or code axes
- `hypothesis`: the weighted-aligned manifest should raise the 235B proxy above the `data/train/full.jsonl` control by improving understanding-heavy and application-heavy tasks without reopening the legal-consultation proxy/full failure mode; if step-40 proxy is still rising over step-20, the next version should stay on the same recipe and extend steps rather than switch axes
- `evidence_class`: wrapper periodic proxy evidence plus completed full-benchmark evaluation
- `status`: `completed`
- `result`: periodic proxy on `data/eval/train_eval_1000.jsonl` reached step20 `0.6938816733550587` and step40 `0.7015290640419137`, both above the 235B control at the same checkpoints (`0.658357438189766` and `0.6646896666891811`). The completed full benchmark landed at `eval_lawbench_avg=0.639296003042282` with `eval_mem_avg=0.7033795316749617`, `eval_understanding_avg=0.5872946611208162`, `eval_application_avg=0.6882767982859441`, `eval_abstention_rate=0.0087`, `train_steps=40`, `train_duration_seconds=4475.0`, and `train_mean_nll=0.5274`. Two `429 rate_limited` sampler retrievals were retried during full eval, but the run still completed and wrote the final metrics cleanly
- `decision`: `keep_as_235b_reference` because this is the first 235B recipe that clearly beats the 235B control on both proxy and full benchmark (`+0.0368` at step-40 proxy, `+0.0280` on full); it is large-model reference evidence that the weighted-aligned mix scales upward, and does NOT change the 4B numbered canonical (`v24`)
- `artifact_pointer`: `wrapper=artifacts/runs/sft-v29-weighted-aligned-lr1e4-40step-search-qwen3-235b-20260518-234231-bs8; periodic=artifacts/runs/sft-v29-weighted-aligned-lr1e4-40step-search-qwen3-235b-20260518-234231-bs8/eval/periodic.jsonl; full=artifacts/runs/sft-v29-weighted-aligned-lr1e4-40step-search-qwen3-235b-20260518-234231-bs8/eval/metrics.json`

### 2026-05-19 runtime note: blocked 235B steps-axis reference continuation

- Intended next 235B reference recipe was a fresh `max_steps=80` continuation on `Qwen/Qwen3-235B-A22B-Instruct-2507` with `data/train/v22_weighted_aligned.jsonl`, `learning_rate=1e-4`, `rank=16`, and `batch_size=8` (on-disk run dirs use the legacy `sft-v30-...` stamp).
- This did not produce a reportable result. Two fresh launches failed before step 1 with the same train-side backend error, `MegatronRankWorker ActorDiedError`, during `save_adapter_state` / `_ensure_session_loaded` on the first `forward_backward` request.
- A separate `max_steps=1` wrapper probe reproduced the same train-side failure, while the repo-local `tests/wip/runtime_probe.py` still passed in eval mode. Treat this as runtime evidence only, not as a comparison point.
- Keep `sftar_qwen3_235b_weighted_aligned_step40` as the current 235B reference best and retry the longer-step 235B reference experiment only after the backend recovers. This is reference work and does not affect the 4B numbered line (canonical `v24`, next numbered version `v29`).
- Artifacts: `retry1=artifacts/runs/sft-v30-weighted-aligned-lr1e4-80step-search-qwen3-235b-20260519-100210-bs8; retry2=artifacts/runs/sft-v30-weighted-aligned-lr1e4-80step-search-qwen3-235b-20260519-100324-bs8-retry1; wrapper_probe=artifacts/runs/runtime-probe-qwen3-235b-20260519-100410-step1; tests_probe=tests/wip/runtime_probe.py`
