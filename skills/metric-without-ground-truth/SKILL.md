---
name: metric-without-ground-truth
description: |
  Construct a trustworthy success metric for a task that has no verifiable ground
  truth — where you can't just string-match a gold answer and must instead build
  a rule-based judge, a rubric, or an LLM-as-judge that resists reward hacking.

  Use when a scenario's reward is not directly verifiable (open-ended answers,
  guided multi-turn flows, "did the assistant handle this well"), when you need a
  rubric / reward function that a model can't game, or when calibrating an
  LLM-as-judge against human labels before trusting its score for eval or RL.

  Core behavior: prefer a deterministic discriminative metric first; red-team it
  with adversarial responses (dump-everything, plausible-but-wrong, off-domain,
  paraphrase) before trusting it; only escalate to a reference-grounded,
  domain-agnostic LLM-judge (temperature 0) when rules can't decide; validate the
  judge against a labeled probe to an explicit agreement threshold; and run a
  two-layer signal — online judge for the score, offline deterministic
  diagnostics for attribution. Never let the metric reward surface form over
  substance.
argument-hint: "<scenario contract / task spec / sample responses>"
---

# Metric Without Ground Truth

Build a success metric for a task whose answer can't be checked by exact match.
The danger is not "no metric" — it's a metric that *looks* like signal but
rewards the wrong thing, so the model learns to hack it and your eval number
climbs while real quality doesn't. This skill is the protocol for constructing a
metric you can actually trust to drive eval and RL.

It is invoked by `demand-to-scenario` (which decides a scenario *needs* a
constructed metric) and pairs with `multi-turn-synth` principle #8 (criteria must
be binary / observable / attributable) and `synth-eval-repair` (which assumes the
evaluator is fixed — this skill is how that evaluator gets built and trusted in
the first place).

## The core danger: reward hacking

Any metric softer than exact-match invites the model to optimize the proxy
instead of the goal. The classic hacks a constructed metric must survive:

- **Dump-everything** — answer with a wall of correct-sounding text that contains
  the target as a substring. Beats keyword/substring metrics.
- **Plausible-but-wrong** — fluent, confident, on-topic, factually incorrect.
  Beats fluency/format metrics and naive LLM-judges that reward tone.
- **Off-domain deflection** — answer a related easier question. Beats metrics
  that don't check the answer addresses *this* question.
- **Paraphrase / format gaming** — restate the question, hedge, or match the
  expected format without content. Beats structure-only metrics.

A metric you haven't attacked with these is a metric you don't yet trust.

## The protocol

### 1. Try a deterministic discriminative metric first

Before any LLM-judge, ask whether a rule can decide it. Even open-ended tasks
often have a checkable *core*:

- a required key fact / atom that must appear (and its negation must not);
- a constraint the answer must satisfy (range, unit, entity, policy);
- a structural requirement tied to a ground-truth atom set from the scenario.

A deterministic metric is reproducible, free, and un-hackable by fluency. Use the
scenario's **knowledge atoms / situation atom-sets** (from `demand-to-scenario`)
as the discriminative target: did the response commit to the *right* atoms and
avoid the wrong ones. Prefer this even if it only covers part of the score.

### 2. Red-team the metric before trusting it

Generate adversarial responses for each hack class above and confirm the metric
**fails them**:

- a dump-everything response → must NOT score high;
- a plausible-but-wrong response → must score low;
- an off-domain deflection → must score low;
- a correct-but-paraphrased response → must score high (no false negatives).

If the metric can't separate these, it's not discriminative yet — tighten it
(require negation-absence, require the answer to address the question's specific
situation atoms) before moving on. Record the red-team set; reuse it as a
regression probe whenever the metric changes.

### 3. Escalate to an LLM-judge only when rules can't decide

When the gradable core genuinely needs judgment (nuance, synthesis, tone-in-
context), build a **reference-grounded, domain-agnostic** judge:

- **Reference-grounded**: the judge compares the response against the scenario's
  gold material (atoms / reference answer), not against its own world knowledge.
  "Does the response match this reference" is far harder to hack than "is this a
  good answer".
- **Domain-agnostic prompt**: the judge prompt must not encode the specific
  domain's expected content (that leaks the answer and biases toward verbose
  responses). Keep it about *grounding and addressing the question*, reusable
  across domains.
- **Temperature 0**, fixed prompt, fixed model — the judge must be deterministic
  and versioned, or scores aren't comparable across runs.
- **Score the right axes**: correctness-vs-reference and addresses-the-question,
  separately from fluency. Never let fluency alone move the score.

### 4. Validate the judge against a labeled probe

An unvalidated judge is an opinion, not a metric. Before using it for eval or RL:

- hand-label a small **probe set** (a few dozen responses spanning correct /
  wrong / partial / hacked);
- measure judge–human agreement; require it to clear an **explicit threshold**
  (e.g. ≥ 0.95 on the probe) before the judge is trusted;
- include the red-team adversarial responses in the probe — the judge must catch
  the hacks the deterministic metric was designed to catch.

If agreement is below threshold, fix the judge prompt / grounding and re-probe.
Don't ship a judge you haven't calibrated.

### 5. Run two layers: online judge + offline deterministic diagnostics

In production eval / RL:

- **Online**: the judge produces the scalar score that drives the metric / reward.
- **Offline**: deterministic diagnostics (atom coverage, negation presence,
  length, refusal rate, format) run alongside — they don't score, they
  **attribute**. When the judge score moves, the diagnostics tell you *why* and
  flag suspected hacking (score up but atom-coverage flat = the model is gaming
  the judge).

This two-layer split is what lets you catch reward hacking *during* training
rather than discovering it after.

## For RL reward specifically

When the metric becomes an RL reward, the hacking pressure is maximal:

- **Cap the judge's contribution / blend with the deterministic core** so the
  policy can't win on judge-pleasing alone.
- **Monitor the offline diagnostics as hacking detectors** every eval — a reward
  that rises while diagnostics stay flat or degrade is hacking, not learning.
- **Re-probe the judge periodically** against the labeled set; a judge drifting
  under policy pressure is a silent reward leak.
- Prefer a **verifiable sub-reward** wherever the scenario allows it (atom match,
  constraint satisfaction) and reserve the judge for the residual.

## Anti-patterns

- A judge prompt that lists the domain's correct answers → leaks + biases toward
  verbosity. Ground in the per-item reference instead.
- Rewarding format / fluency / length as a proxy for quality → directly trains
  the dump-everything hack.
- A judge nobody calibrated against human labels → unknown, untrustworthy signal.
- Changing the judge prompt/model mid-project without re-freezing → scores across
  runs become incomparable; version the judge like code.
- Using only the online score with no offline diagnostics → you cannot detect
  hacking until it's already trained in.

## Relationship to the other skills

- `demand-to-scenario` decides the scenario needs a constructed metric and names
  the success criterion; **this skill builds and hardens it**.
- `multi-turn-synth` principle #8 requires criteria be binary / observable /
  attributable — this skill is how you satisfy that for non-verifiable tasks.
- `synth-eval-repair` assumes the evaluator is fixed and adapts data to it — the
  judge/metric built here is what gets fixed. Repairing eval failures starts
  from trusting the eval; building the eval you can trust starts here.

## ToB Rubric builder workflow

For **ToB projects** where no official benchmark exists, you must construct a
**Rubric** (LLM-as-judge prompt) from scratch. This section is the **executable
workflow** for building and hardening a domain-agnostic Rubric that grades all
checkpoints fairly.

This is the **second critical model decision** in ToB delivery (the first is
Teacher selection in `multi-turn-synth`). Once the Rubric is fixed, it becomes
the **frozen ruler** — all experiments are scored under it, and changing it
invalidates the leaderboard.

### When to use this workflow

- You're starting a **ToB project** after the scenario contract is frozen
- You need to construct a **judge** (no verifiable ground truth exists)
- You're about to start **Stage 3** (SFT/LoRA training and auto-research)
- You need a **fair, consistent metric** for all checkpoints

### The Rubric construction protocol

**Goal**: Build a domain-agnostic, fair Rubric that:
1. Grades checkpoints consistently (same (judge_model, Rubric) for all)
2. Resists reward hacking (validated via adversarial bench)
3. Ports to other ToB projects (no project-specific taxonomy baked in)

**Steps**:
1. Curate gold samples (10-30 high-quality examples)
2. Generate Rubric via meta-prompting (use Claude/GPT)
3. Build adversarial bench (30-50 cases with human labels)
4. Harden the Rubric (iterate until bench agreement ≥ 0.95)
5. Bench judge model (4B vs 30B, pick stricter)
6. Fix and record (lock (judge_model, Rubric) pair)

See `demand-to-scenario` Recipe 2 for the high-level principles. This section
provides the detailed implementation steps, adversarial bench construction, and
frozen-ruler protocol for ToB projects.

### Step 1: Curate gold samples

Collect 10-30 examples where the model answered **correctly**, covering:
- Answer completeness (all required materials)
- Correctness (accurate, right situation)
- No hallucination (no fabricated content)
- Probing appropriateness (multi-turn only)
- Convergence (multi-turn only)

Store in `artifacts/judge_rubric/gold_samples.jsonl`.

### Step 2: Generate Rubric via meta-prompting

Use a frontier model to generate the initial Rubric from gold samples:

```python
meta_prompt = f"""
Design a judge prompt (Rubric) for {domain} assistant responses.
Gold examples provided: {gold_samples}

Score responses (0.0-1.0) on:
1. Material completeness
2. Situation correctness
3. No fabrication
4. [Multi-turn] Probing + convergence

**Critical**: The Rubric must be domain-agnostic (no project-specific taxonomy).
Domain knowledge enters ONLY via runtime reference answer.
"""

rubric_v1 = claude_opus.complete(meta_prompt)
```

### Step 3: Build adversarial bench

Construct 30-50 test cases covering:
- Dump-everything (correct buried in text)
- Plausible-but-wrong (fluent but incorrect)
- Off-domain deflection
- Near-miss materials
- Correct paraphrase

Each with human label (0.0 or 1.0).

### Step 4: Harden the Rubric

Run Rubric on bench, measure agreement with human labels:

```python
agreement = sum(abs(judge_score - human_label) < 0.3) / len(bench)
```

Iterate until agreement ≥ 0.95 (v1 → v2 → ... → v9).

**Contract**: Adversarial bench is the ONLY way to upgrade the Rubric.

**Convergence timeout**: If agreement plateaus below 0.95 after v5+ iterations:
- Adversarial bench may contain labeling errors (review with second annotator)
- Task may be inherently subjective (consider relaxing threshold to 0.90)
- Domain knowledge may be leaking into Rubric (refactor to domain-agnostic)

### Step 5: Bench judge model

Compare 4B vs 30B on the same Rubric + bench:

```python
# qwen3-4b: 0.973 agreement
# qwen3-30b: 0.985 agreement ← stricter, adopt this
```

**Key insight**: Stricter judge (30B) lowers absolute scores but reveals clearer
relative signal (SFT lift more visible).

### Step 6: Fix and record

Lock (judge_model, Rubric) pair in `sources.yaml`:

```yaml
judge_model: qwen3-30b
judge_rubric_version: v9
judge_bench_agreement: 0.985
```

**Frozen ruler**: All future training runs scored under this pair.

### The frozen-ruler protocol

**Staged iteration discipline** (avoids ruler drift):

1. **Phase 1**: Iterate judge (hold SFT fixed) → adopt best (e.g., v9)
2. **Phase 2**: Lock judge, iterate SFT → fair leaderboard
3. **Phase 3**: Upgrade judge model → re-eval ALL checkpoints, mark discontinuity

**Never interleave**: Don't change judge between attempts (scores incomparable).

### Integration with auto-research

```bash
uv run train.py \
  --judge-model qwen3-30b \
  --judge-prompt artifacts/judge_rubric/rubric_v9.txt \
  ...
```

All checkpoints get `eval_judge_score` from the same (judge_model, Rubric).

### Common pitfalls

1. **Project-specific taxonomy in Rubric** → can't port to other projects
   - Solution: Keep domain-agnostic, knowledge enters via runtime reference
2. **Tuning judge to raise scores** → Goodhart's law
   - Solution: Judge changes via adversarial bench ONLY
3. **Ruler drift** → scores incomparable
   - Solution: Follow staged iteration (lock judge, then iterate SFT)
