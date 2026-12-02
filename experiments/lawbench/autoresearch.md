---
canonical_best:
  version: v24
  base_model: Qwen/Qwen3-4B-Instruct-2507
  manifest: data/train/v22_weighted_aligned.jsonl
  lr: 1e-4
  rank: 16
  batch_size: 256
  max_steps: 120
  checkpoint_step: 100
  proxy_avg: 0.5922371451881699
  full_avg: 0.539103909232533
  training_artifact: artifacts/runs/sft-v23-weighted-aligned-120step-lr1e4-search-qwen3-4b-20260508-051304
  proxy_artifact: artifacts/runs/eval-proxy-v24-step100-cleanedscorer-confirm-20260512-1159
  confirm_artifact: artifacts/runs/eval-full-v24-step100-cleanedscorer-confirm-20260512-1101
  note: v24 is the cleaned-scorer rescoring of the v23 step-100 4B sampler; it is the canonical 4B numbered best. v25-v28 are later 4B attempts that did not beat it.
large_model_reference:
  note: these are single-shot larger-model reference experiments on the same weighted-aligned data, NOT part of the 4B numbered autoresearch line; the on-disk run dirs retain their legacy v29/v32 stamps.
  qwen3_235b_sftar:
    ledger_name: sftar_qwen3_235b_weighted_aligned_step40
    base_model: Qwen/Qwen3-235B-A22B-Instruct-2507
    max_steps: 40
    full_avg: 0.639296003042282
    artifact: artifacts/runs/sft-v29-weighted-aligned-lr1e4-40step-search-qwen3-235b-20260518-234231-bs8
  qwen3_30b_sftar:
    ledger_name: sftar_qwen3_30b_weighted_aligned
    base_model: Qwen/Qwen3-30B-A3B-Instruct-2507
    full_avg: 0.5907
    note: cleaned-scorer reference value carried in README figure caption only
next_version: 29
defaults:
  lr: 1e-4
  max_steps: 120
  rank: 16
  batch_size: 256
proxy_gate:
  check_step: 40
  max_task_regression: 0.06
axis_failures:
  data_mix: 6
  lr: 0
  steps: 1
  rank: 1
  batch_size: 1
  data_quality: 2
  code: 4
diagnostic:
  proxy_artifacts:
    baseline: artifacts/runs/eval-base-qwen3-4b-train_eval_1000-20260505-0206
    best: artifacts/runs/eval-proxy-v24-step100-cleanedscorer-confirm-20260512-1159
  full_artifacts:
    baseline: artifacts/runs/eval-base-qwen3-4b-full-20260505-0138
    best: artifacts/runs/eval-full-v24-step100-cleanedscorer-confirm-20260512-1101
  task_deltas_vs_base_full:
    1-1_statute-recitation: +0.0474
    1-2_legal-qa: +0.0240
    2-1_document-correction: +0.1849
    2-2_dispute-focus-identification: -0.0240
    2-3_marriage-dispute-identification: +0.3662
    2-4_question-topic-identification: +0.0280
    2-5_reading-comprehension: -0.0182
    2-6_named-entity-recognition: +0.0531
    2-7_public-opinion-summary: +0.0534
    2-8_argument-mining: +0.0580
    2-9_event-detection: -0.0186
    2-10_trigger-word-extraction: +0.2440
    3-1_statute-prediction-fact: -0.0260
    3-2_statute-prediction-scenario: -0.0147
    3-3_charge-prediction: -0.0392
    3-4_sentence-prediction-without-statute: +0.0014
    3-5_sentence-prediction-with-statute: -0.0057
    3-6_case-analysis: +0.0160
    3-7_crime-amount-calculation: -0.0260
    3-8_legal-consultation: -0.0007
  task_deltas_vs_v3_full:
    1-1_statute-recitation: -0.0023
    1-2_legal-qa: +0.0060
    2-1_document-correction: +0.0560
    2-10_trigger-word-extraction: +0.1066
    2-2_dispute-focus-identification: -0.0200
    2-3_marriage-dispute-identification: +0.2737
    2-4_question-topic-identification: +0.0000
    2-5_reading-comprehension: -0.0007
    2-6_named-entity-recognition: -0.0202
    2-7_public-opinion-summary: +0.0242
    2-8_argument-mining: -0.0480
    2-9_event-detection: -0.0303
    3-1_statute-prediction-fact: +0.1010
    3-2_statute-prediction-scenario: -0.0025
    3-3_charge-prediction: +0.0049
    3-4_sentence-prediction-without-statute: -0.0074
    3-5_sentence-prediction-with-statute: -0.0063
    3-6_case-analysis: +0.0360
    3-7_crime-amount-calculation: -0.0080
    3-8_legal-consultation: +0.0038
  top_regressions_vs_base: [3-3, 3-7, 3-2, 2-2, 2-9]
  top_improvements_vs_v3: [2-3, 2-10, 3-1, 2-1, 3-6]
  top_regressions_vs_v3: [2-8, 2-9, 2-6, 2-2, 3-7]
  weakest_absolute: [3-8, 1-1, 3-2, 2-1, 2-7]
  key_finding: before opening a fresh v24 training axis, a structural scorer audit found that the cookbook evaluation path was feeding raw chat output into the official scorer; fixing that bug and rescoring the existing v23 proxy and full predictions raised the checked scores materially without changing weights, so the canonical accounting contract now uses cleaned final-answer text
  v25_v26_diagnosis: the legal-consultation basis axis did not resolve the proxy/full gap. v25 raised the proxy to 0.5631680261061187 but full eval fell to 0.5206; v26 shortbasis spiked to step40 proxy 0.5749367117775788, but the completed wrapper run settled at step120 proxy 0.5567197890760859 and full 0.5153629889309708. The next search axis should move away from basis-length tuning and toward format/contract alignment.
  v27_format_contract_diagnosis: v27 tested format/contract alignment by capping the legal-consultation basis overlay at 400 chars and merging it onto v22_weighted_aligned. The proxy trajectory peaked at step 20=0.5729411049800215, step 40=0.5594617554696399, step 60=0.5328264837391522, step 80=0.5556, step 100=0.5645496792027003, and step 120=0.5682490629691662. The 19/20 full confirm reached 0.5308403526030009 before a 429 rate limit on 3-8; the standalone 3-8 confirm scored 0.20225003292637805; the merged full average was 0.5144108366191698. The basis overlay cap did not fix the proxy/full gap, so the next search axis should move to a different structural diagnosis rather than more basis-length tuning.
  v28_format_tight_diagnosis: v28 tightened the legal-consultation answer contract further with `data/train/v28_legal_consultation_format_tight.jsonl`. Its proxy trajectory reached step20=0.5610512261885459, step40=0.5341873188791812, step60=0.5665499460082615, step80=0.5679056130680216, step100=0.5640314403095199, and step120=0.5665736491377166; the final full eval was 0.5154780206040775 with `3-8 legal-consultation=0.1724868546178743`. The tighter answer format still did not close the proxy/full gap, so future search should move away from this legal-consultation formatting axis.
  qwen3_235b_sftar_reference: a single-shot 235B reference experiment (ledger `sftar_qwen3_235b_weighted_aligned_step40`, on-disk stamp `sft-v29-...`) ran `Qwen/Qwen3-235B-A22B-Instruct-2507` on `data/train/v22_weighted_aligned.jsonl`. The proxy rose from step20=0.6938816733550587 to step40=0.7015290640419137, and the completed full benchmark reached 0.639296003042282, beating the 235B control by +0.0280. This is large-model reference evidence only; the 4B numbered canonical stays at v24. It confirms the weighted-aligned data mix scales to larger models, but does not change the 4B search line.
---

# Autoresearch: lawbench

## Goal

Beat the canonical best on `data/eval/full.jsonl` (see YAML frontmatter for current state).

- benchmark target: `data/eval/full.jsonl`
- metric: `eval_lawbench_avg`


## Contract

- Wrapper:
  - `bash autoresearch.sh`
  - current wrapper contract: `DISC-Law-SFT control on data/train/full.jsonl + periodic train_eval_1000 + final full eval + 120 steps`; the 4B numbered research line is `v1 -> v2 -> v3 -> v4 -> v5 -> v6 -> v7 -> v8 -> v9 -> v10 -> v20 -> v21 -> v22 -> v23 -> v24 -> v25 -> v26 -> v27 -> v28` where `v1=data/train/v1_base_reweighted.jsonl`, `v2=data/train/v2_document_corrections.jsonl`, `v3=data/train/v3_marriage_disputes.jsonl`, `v4=data/train/v4_trigger_words.jsonl`, `v5=data/train/v5_legal_qa_choice.jsonl`, `v6=data/train/v6_reading_comprehension.jsonl`, `v7=data/train/v7_trigger_words_plus_reading.jsonl`, `v8=lr3e5(discard)`, `v9=warmup01(discard)`, `v10=lr1e4(previous_best,step40)`, `v20=weight_decay(discard_full_fail)`, `v21=grad_clip(discard_step40_collapse)`, `v22=weighted_aligned_underexposed`, `v23=weighted_aligned_120step(step100_best_sampler)`, `v24=cleaned_scorer_bugfix(canonical_4b_best)`, `v25=legal_consultation_basis(discard_full_gate_fail)`, `v26=legal_consultation_shortbasis(discard_full_gate_fail)`, `v27=legal_consultation_format_aligned(discard_full_gate_fail)`, and `v28=legal_consultation_format_tight(discard_full_gate_fail)`. The next 4B numbered version is `v29`. Larger-model runs are tracked separately as `sftar_qwen3_235b_weighted_aligned_step40` (235B, full=0.6393; on-disk stamp `sft-v29-...`) and `sftar_qwen3_30b_weighted_aligned` (30B reference); these are NOT part of the 4B numbered line.
  - control rerun note: the 2026-05-08 `data/train/full.jsonl` control reached step-120 periodic eval (`0.5069978193225259`) and the separate eval-only full confirm on the saved step-120 sampler completed at `0.47122110940398826`; treat this as baseline-style control evidence (+0.0085 vs base, -0.0367 vs v23), not as a new numbered version
  - control naming rule: the `DISC-Law-SFT` rerun under the `v23` recipe is control evidence, not `v24`
  - family gate: when resuming new-recipe search after the control, use 40 steps as the maintained proxy gate
  - post-best exploration: keep the maintained line on fresh-run evidence until a cleaner longer-step contract is promoted
  - evidence boundary: wrapper output is search evidence only; it does not automatically equal a checked benchmark claim or earn promotion
- Benchmark:
  - reportable confirmation path is always:
    - `uv run train.py --eval-only --eval-data data/eval/full.jsonl --base-model <sampler_path>`
- Metric:
  - benchmark promotion metric is `eval_lawbench_avg`
  - companion metrics are diagnostic only unless a task explicitly depends on them

## Recovery and confirmation

- Checkpoint cadence: the wrapper saves periodic checkpoints; each saved `sampler_path` is the clean weights export to confirm from.
- Same-run resume: rerun the same wrapper or training command with the same `--log-path` so the latest recorded `state_path` continues an interrupted run. This is operational recovery only and does not earn benchmark promotion.
- Fresh restart: use `--load-checkpoint-path <state_path>` to start a new run directory from saved weights; this is the restart path, not the eval-confirmation path.
- Clean confirmation: a checked benchmark claim always comes from a fresh eval-only rerun on the saved `sampler_path`, never from wrapper output and never from `--load-checkpoint-path`:

```bash
uv run train.py --eval-only \
  --eval-data data/eval/full.jsonl \
  --base-model <sampler_path>
```

## Search strategy

### Constraints

- Search axes (no fixed priority — choose based on diagnostic evidence):
  - **data mix**: composition, weighting, overlays, quality filtering, format alignment
  - **data quality**: cleaning, deduplication, format repair, length normalization, decontamination
  - **learning rate**: sweep range 3e-5 to 1e-4
  - **training steps**: extend only when proxy is still rising at current horizon
  - **rank / batch size**: LoRA rank, effective batch size as implicit regularization
  - **code** (`train.py`): prompt template, system prompt, eval sampling params, optimizer tuning, loss masking, lr warmup strategy, and other changes that require modifying `train.py`
- The agent chooses which axis to explore based on the current diagnostic evidence and prior failure records, not a predetermined order. The only hard rule: declare the hypothesis, expected task impact, and verification method before running.
- Axis exhaustion rule: if 3 consecutive attempts on the same axis fail the proxy gate without a new structural diagnosis, the agent must switch to a different axis or perform a structural investigation (scorer audit, format analysis, length distribution, data quality audit) before continuing.
- Proxy gate: use the step-40 periodic eval on `train_eval_1000` as the primary gate. Step-20 may be used as an early kill signal when proxy is clearly off-track (>0.02 below leader at step-20).
- `autoresearch.sh` parses `--log-path` specially so the wrapper keeps a single run-directory source of truth; other passthrough flags still reach `train.py`.
- `autoresearch.sh` now defaults to the public `DISC-Law-SFT` control recipe; the canonical autoresearch version chain is still driven by explicit `--train-data` overrides in the search loop so artifact names stay aligned with the active research version.
- After an explicit reset of the canonical autoresearch process, the proxy gate leader also resets: compare new versions only against the best clean proxy inside the reset chain (`baseline -> v1 -> v2 -> ...`), while older pre-reset peaks remain historical reference only.
- Parallel exploration: when compute allows, run up to 2 experiments in parallel on different axes to increase information gain per wall-clock hour.

### Process view

- Stage 0: contract validation plus baseline anchoring (`dry-run`, unit tests, base-model full/proxy eval).
- Stage 1+: versioned recipe search under one monotonic namespace: `v1=v1_base_reweighted`, `v2=v2_document_corrections`, `v3=v3_marriage_disputes`, `v4-v7=data_overlays(discarded)`, `v8=lr3e5(discard)`, `v9=warmup01(discard)`, `v10=lr1e4(previous_best,step40)`, `v20=weight_decay(discard_full_fail)`, `v21=grad_clip(discard)`, `v22=weighted_aligned(step40_underexposed)`, `v23=weighted_aligned_120step(canonical_best,step100)`.
- Exploratory composites and lr/steps sweeps continue the same research-version namespace after the maintained chain is exhausted.

### Search loop

1. **Diagnose**: compare baseline vs current canonical-best task-level proxy breakdown; identify top regressed and under-improved tasks.
2. **Hypothesize**: propose an improvement based on diagnosis and prior failure records.
   - Can target any axis: data mix, data quality, lr, steps, rank, batch size, code.
   - Can also target structural issues: prompt format alignment, scorer artifacts, output length distribution.
   - Must state expected impact on specific tasks.
   - If the last 3 attempts targeted the same axis, must justify why this axis still has remaining signal or switch axes.
3. **Experiment**: run via `bash autoresearch.sh <overrides>`. Use the step-40 periodic eval as the proxy gate.
4. **Analyze**: task-level breakdown of result vs hypothesis.
   - Which tasks moved and by how much?
   - Did the expected tasks improve? Any unexpected regressions?
   - Loss curve shape: stable descent, plateau, or spike?
5. **Decide**:
   - Proxy positive on target tasks without major regression: extend steps, then confirm full eval.
   - Proxy negative or flat: record failure reason and what was learned, return to step 2.
   - Proxy mixed (target improved but new regression): decide whether net gain justifies extension or needs a follow-up patch first.
6. **Record**: after the run is analyzed, append one complete row to `results.tsv` and update docs per the AGENTS.md reporting matrix. If promoted, update the YAML frontmatter in this file.

### Axis-specific guidance

**Data mix** (composition & weighting):
- Data quality matters more than data quantity. Adding data is not always better — reducing low-value or harmful examples can outperform overlays.
- Diagnose which tasks regress most vs base; these are repair targets.
- Use `build_reweighted_manifest.py --budget` to adjust per-task allocation.
- Use `build_composite_manifest.py` to overlay task-specific patches.
- Repairing regressions has higher ROI than boosting already-weak tasks.
- Consider both directions: overlay (add targeted data) and pruning (remove data that hurts target tasks). A smaller, cleaner manifest can beat a larger noisy one.
- Consider small-experiment data mixing: run 2-3 short budget runs (step-20 only) with different task weights to estimate task-transfer relationships before committing to a full 80-step run.
- CLI pattern: `bash autoresearch.sh --train-data data/train/<new_variant>.jsonl`

**Data quality** (cleaning, format, decontamination):
- Quality over quantity: pruning harmful, redundant, or misaligned examples from the current best recipe can outperform adding new data.
- Audit training data format alignment with scorer expectations before adding more data.
- Check output length distribution: too-long outputs waste capacity, too-short may be penalized by scorer.
- Look for degenerate patterns in training data (repetition, truncation, format drift) that could cause generation loops at inference.
- When category-specific regressions persist across hyperparameter changes, suspect data quality issues in those categories rather than continuing parametric search.
- CLI pattern: rebuild manifest with filtered data, then `bash autoresearch.sh --train-data data/train/<cleaned_variant>.jsonl`

**Learning rate**:
- Range: 3e-5 to 1e-4 in 3-4 points.
- CLI pattern: `bash autoresearch.sh --learning-rate 4e-5`
- Look for: can a lower lr avoid late-training loss spikes, reduce generation degeneration, and safely extend to more steps?
- Evidence trigger: generation repetition/degeneration in eval samples suggests lr may be too high.

**Training steps**:
- Extend only when proxy is still rising at the current horizon.
- Watch for loss spikes as the signal to stop extending.
- A cosine schedule depends on `max_steps`, so longer runs are fresh reruns, not continuations.
- CLI pattern: `bash autoresearch.sh --max-steps 120 --eval-every 20`

**Batch size**:
- Smaller batch size has implicit regularization effect that may help fine-grained tasks.
- CLI pattern: `bash autoresearch.sh --batch-size 128`

**Code** (`train.py`):
- `train.py` is a valid search target. Changes include: prompt template, system prompt, eval sampling params (temperature, top_p), optimizer tuning (betas, weight decay schedule), loss masking strategy, lr warmup, and other logic changes.
- Harness contract invariants — these must not break: `--eval-only`, `--dry-run`, `METRIC` stdout lines, `--log-path`, CLI flag interface.
- Git discipline: keep `train.py` changes uncommitted while running the experiment. Only `git add && git commit` after the proxy gate passes. If the experiment fails, discard changes with `git checkout train.py` — do not create a commit/revert pair.
- Run `uv run python -m unittest tests.test_train` after every code change before launching a training run.
- Prefer small, isolated changes. One hypothesis per commit — do not bundle unrelated code changes.
- Code vs data interaction: a committed code change becomes the new code baseline — all subsequent experiments on any axis run on top of it. This means code commits are global state changes, not local experiments that can be silently discarded. Only commit a code change after it passes the proxy gate; revert before trying a different axis if the code change was not promoted.

### Structural investigations

Before resuming axis search after exhaustion, perform one or more of these (no training run required):

- **Scorer audit**: verify scorer behavior on weak tasks (3-8, 1-1, 3-2) — are scores low due to model quality or scorer limitations?
- **Format analysis**: compare model output format vs scorer-expected format on low-scoring tasks.
- **Length distribution**: compare token counts of model outputs vs gold references.
- **Proxy/full gap**: identify which tasks diverge most between proxy and full eval to validate proxy reliability.
- **Degeneration diagnosis**: identify tasks with repetitive/looping outputs and trace to training data quality.

Structural investigations should produce a written diagnosis in `artifacts/research/` before the next training experiment.

### Analysis guidance

- Always look at task-level deltas, not just avg.
- Regressed tasks (SFT made worse vs base) are higher priority than under-improved tasks.
- Loss curve dynamics (`train_mean_nll` trend, `grad_norm`) inform lr and step decisions.
- Failed experiments are valuable: record why the hypothesis was wrong so future attempts avoid the same dead end.
- When multiple consecutive attempts fail, step back and ask whether the issue is structural (format, scorer, data quality) rather than parametric (weights, lr, steps).

## Explorable directions

Current state: `v24` is the current maintained 4B numbered best on `data/eval/full.jsonl` (cleaned-scorer accounting contract on top of the `v23` step-100 sampler, `eval_lawbench_avg=0.5391`). v25-v28 are later 4B attempts that did not beat it. The next 4B numbered version is `v29`. Larger-model runs (235B/30B) are kept as single-shot reference experiments below, not as 4B numbered versions.

Base-model reference: `Qwen/Qwen3-235B-A22B-Instruct-2507` full eval on `data/eval/full.jsonl` reached `eval_lawbench_avg=0.5943603765235503` with `eval_mem_avg=0.6679071654357989`, `eval_understanding_avg=0.5168415691633587`, `eval_application_avg=0.6728721884957278`, and `eval_abstention_rate=0.0092`; artifact: `artifacts/runs/eval-base-qwen3-235b-20260514-235000`.

235B control reference: the baseline-style SFT control on `Qwen/Qwen3-235B-A22B-Instruct-2507` with `data/train/full.jsonl` completed at `eval_lawbench_avg=0.6113168447893116` with `eval_mem_avg=0.6952640996117343`, `eval_understanding_avg=0.5404221694599093`, `eval_application_avg=0.678948375245459`, `eval_abstention_rate=0.0081`, `train_steps=120`, `train_duration_seconds=12805.5`, `train_mean_nll=0.753363285861687`, and `duration_seconds=18883.5`. Its periodic proxy trajectory reached step20 `0.658357438189766`, step40 `0.6646896666891811`, step60 `0.6686808591327092`, step80 `0.6786030805778334`, step100 `0.6733888611305433`, and step120 `0.6727277805658942`, so it beat the 235B base by about `+0.0170` on full eval but still preserved a sizable proxy/full gap; artifact: `artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-235b-20260517-013930-bs8-tmux`.

235B weighted-aligned reference: `sftar_qwen3_235b_weighted_aligned_step40` (on-disk stamp `sft-v29-...`) reran `data/train/v22_weighted_aligned.jsonl` on `Qwen/Qwen3-235B-A22B-Instruct-2507` with `batch_size=8`, `rank=16`, `learning_rate=1e-4`, and `max_steps=40`. Its periodic proxy reached step20 `0.6938816733550587` and step40 `0.7015290640419137`, and the completed full benchmark landed at `eval_lawbench_avg=0.639296003042282` with `eval_mem_avg=0.7033795316749617`, `eval_understanding_avg=0.5872946611208162`, `eval_application_avg=0.6882767982859441`, `eval_abstention_rate=0.0087`, `train_steps=40`, `train_duration_seconds=4475.0`, and `train_mean_nll=0.5274`. This is `+0.0280` above the 235B control on full eval and `+0.0368` above it at the step-40 proxy gate, confirming the weighted-aligned data mix scales upward; it is large-model reference evidence and does not change the 4B numbered canonical (`v24`); artifact: `artifacts/runs/sft-v29-weighted-aligned-lr1e4-40step-search-qwen3-235b-20260518-234231-bs8`.

30B control reference: `Qwen/Qwen3-30B-A3B-Instruct-2507` full eval on `data/eval/full.jsonl` reached `eval_lawbench_avg=0.5375574528162134` with `eval_mem_avg=0.5555502431634985`, `eval_understanding_avg=0.4578414959216233`, `eval_application_avg=0.6327042013476297`, and `eval_abstention_rate=0.018`; the baseline-style SFT control on `data/train/full.jsonl` completed at `eval_lawbench_avg=0.5605403654088261` with `eval_mem_avg=0.5596485017324282`, `eval_understanding_avg=0.5027075581618733`, `eval_application_avg=0.6330543403866166`, `eval_abstention_rate=0.0121`, `train_steps=120`, `train_duration_seconds=7572.3`, `train_mean_nll=0.9036292118013148`, and `duration_seconds=16353.2`; artifacts: `artifacts/runs/eval-base-qwen3-30b-20260515-013000-r32` and `artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-30b-20260516-013000-bs32`.

Confirmed findings:
- lr=1e-4 is dramatically better than 5e-5 for LoRA rank=16 (+0.004 full, +0.002 proxy at step 40 vs v3 at step 80)
- for the original `v3`-sized manifest, the 80-step cosine with a step-40 checkpoint is the best short-horizon recipe; v11 confirms that a fully converged 40-step cosine inflates proxy and loses on full eval
- 40-step cosine (fully converged at step 40, lr≈0) overfits to training distribution: proxy inflated +0.033 but full eval -0.003 vs v10; regressions on 2-3 (-0.056), 2-10 (-0.040)
- Step-20 repetition degeneration resolves by step 40 as lr decays
- the eval-only and train+eval system-prompt lines are both negative: they improve some category-3 reasoning tasks but damage extraction badly enough to lose overall
- v13 data pruning (statute-interpretation 42k→15k) hurts proxy (-0.014 vs v10) and causes faster overfitting — more data is better for regularization
- v16 format stripping (removing "You are a Chinese legal assistant" wrapper) hurts step-20 proxy drastically (-0.033 vs v10) — the English wrapper provides critical domain calibration that outweighs any format mismatch cost
- v18 system prompt in both train+eval (adding system message "You are a Chinese legal assistant." to build_eval_messages) hurts step-20 proxy (-0.022 vs v10 step-20); early-killed
- Eval-only system prompt (v10 weights + system message at eval time only): hurts full eval by -0.025 avg vs v10; severe regressions on extraction tasks (2-10: -0.189, 2-1: -0.158, 2-3: -0.107, 2-8: -0.092) while helping reasoning tasks (3-1: +0.082, 3-3: +0.070, 3-6: +0.036, 3-7: +0.030). System prompt shifts generation toward verbose reasoning and away from precise extraction.
- v19 batch_size=128 consistently underperforms batch_size=256 (step-20: -0.011, step-40: -0.014 vs v10). Noisier gradients don't provide useful regularization — they just slow convergence. The 80-step cosine schedule already provides sufficient regularization via lr decay.
- v20 weight_decay=0.01 passes proxy gate (0.5361 vs v10 0.5355) but loses on full eval (0.4871 vs 0.4889, -0.0018). Weight decay improves most cat 3 tasks (3-3: +0.005, 3-5: +0.007, 3-6: +0.008, 3-8: +0.006) but catastrophically hurts 3-1 statute-prediction-fact (-0.046). Also regresses 2-8 (-0.018). The 3-1 regression is the single largest swing and overwhelms all gains.
- v21 grad clipping (`grad_clip_norm=1.0`) is not a stable fix: step-20 is close to v10 (`0.5240` vs `0.5268`) but step-40 collapses to `0.4938`, indicating worse late-step instability rather than better regularization
- v22 weighted-aligned data mix is a real signal, but the historical step-40 gate underexposes the larger 150,368-row manifest: step40 only covers `6.81%` of v22 vs `9.74%` of v10's smaller manifest
- v23 confirms that the weighted-aligned line works once exposure is matched: step60 already beats v10 step40 (`0.5430` vs `0.5355`), proxy peaks at step100 (`0.5554`), and clean full confirm reaches `0.5079`
- the v23 training run failed only in its built-in final full eval due to runtime infrastructure (`vLLM missing sampled-token logprob`), not because the recipe failed; the clean confirm rerun on step100 is the benchmark evidence
- the 235B weighted-aligned reference (`sftar_qwen3_235b_weighted_aligned_step40`) shows that the weighted-aligned manifest transfers upward to 235B cleanly: step40 proxy `0.7015` and final full `0.6393` both beat the 235B control. This is large-model reference evidence; it informs but does not number the 4B search line.

Remaining axes: the 4B numbered line stays canonical at `v24`; the next 4B numbered version is `v29`. For the 235B reference line specifically, the steps axis is the natural continuation (the step-40 reference was still rising at its proxy gate), but a longer-horizon 235B rerun is reference work, not a 4B numbered version. Code (`train.py`) still needs a cleaner post-train runtime path even after the runtime-recovery patch.

Key diagnostic insight: the main unlock was not a new optimizer tweak but fixing the evidence model for larger manifests. Once the weighted-aligned data mix got equal exposure, `3-1` recovered by `+0.0557` vs v10 while `2-3` gained `+0.2514` and `2-10` gained `+0.0573`, which is enough to outweigh new regressions on `2-8`, `2-2`, and `3-4`.

The agent should form its own hypotheses based on diagnostic evidence and prior failures. Do not prescribe a fixed exploration order — let evidence drive the next experiment.

## Run order

1. validate local contract with `--dry-run` and `tests.test_train`
2. if backend health is in doubt, run a minimal smoke or `max_steps=1` control (runtime evidence only)
3. diagnose: review prior registry entries and proxy artifacts to identify improvement targets
4. hypothesize: propose a concrete change, expected task impact, and verification method
5. experiment: `bash autoresearch.sh <overrides>`, use step-40 periodic eval as proxy gate
6. analyze: task-level proxy breakdown, loss curve, comparison to hypothesis
7. decide: extend / confirm / discard / iterate (see search loop above)
8. record: after analysis, append one complete row to `results.tsv`, update `autoresearch_registry.md` by evidence class (see AGENTS.md reporting matrix)
9. if extending: fresh longer-step rerun, then confirm full eval
10. confirm: `uv run train.py --eval-only --eval-data data/eval/full.jsonl --base-model <sampler_path>`
11. record: append full-eval row to `results.tsv`, update `autoresearch_registry.md` and `autoresearch.md` state if promoted

## Rules

- Judge every attempt by the intended evidence class.
- Promote only checked improvements on `data/eval/full.jsonl`.
- Treat proxy slices as search evidence, not benchmark claims.
- Treat runtime controls and recovery paths as operational evidence, not recipe evidence.
- Do not increase step budget pre-emptively for new families; use longer fresh reruns only after a positive maintained proxy signal.
- Same-run resume is available for operational recovery on the same `--log-path`, but benchmark promotion still depends on clean intended-evidence reruns.
- Do not treat a larger fresh `max_steps` rerun as a pure horizon extension when the LR schedule depends on total steps.
- Keep process narratives out of tracked markdown.

## Evidence

Tracked contract files stay short.
Process evidence belongs in:

- `artifacts/research/`
- optional private scratch notes in `LOCAL.md`

Use `autoresearch_registry.md` as the tracked attempt index.

## Ledger schema

Use the entry schema defined in `autoresearch_registry.md`.

## Stop conditions

Pause or discard a line when:

- it fails to beat the current checked result under checked full-benchmark evidence
- it loses clearly on the maintained proxy without compensating checked evidence
- it is blocked by runtime health and no longer yields interpretable recipe evidence
- only recovery-path evidence remains

When an attempt does not survive its intended evidence class, do not keep it in the maintained contract.
