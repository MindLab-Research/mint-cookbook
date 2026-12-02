---
name: demand-to-scenario
description: |
  Turn a fuzzy business / customer demand (meeting notes, call recordings, raw
  data exports, a vague "make our assistant better") into a single unified
  scenario spec that all downstream MinT work derives from: the benchmark (eval
  slice), the SFT/RL training stages, and the multi-turn data synthesis all read
  one source of truth.

  Use when starting a ToB / business MinT project from a customer's real demand
  rather than a public benchmark — when you must convert unstructured
  requirements + private data into an explicit, gradable, leakage-safe scenario
  definition and a staged training plan. This is the entry point of the
  "business" workflow (vs the public-benchmark reproduction workflow owned by
  `benchmark-requirement-writer`).

  Core behavior: measure the real data distribution before designing anything;
  define the scenario as an MDP (state / action / tool environment + ground
  truth), not as a pile of QA pairs; freeze a scenario contract (source, split
  rule, zero-leakage assertion, row schema, metric, staged plan, provenance) as
  the single source of truth; derive the benchmark and every training stage from
  it; hand the metric question to `metric-without-ground-truth` and the data
  generation to `multi-turn-synth`. Never bake client-specific content into
  reusable artifacts.
argument-hint: "<path to demand materials / experiment dir>"
---

# Demand → Scenario

Convert a fuzzy business demand into **one unified scenario spec** that the
benchmark, the training stages, and the data synthesis all derive from. The
scenario — not the benchmark — is the single source of truth. A benchmark is the
*eval slice* of a scenario; training data is *reward=1 trajectories harvested
from the same scenario*; a single-turn knowledge-QA set is a *degenerate
scenario* (no tools, no world state). Define the scenario once, derive the rest.

This is the **business** counterpart to `benchmark-requirement-writer` (which
reproduces *public* benchmarks with known leaderboard numbers). They do not
overlap: if the demand is "reproduce GSM8K / SWE-bench", use that skill; if the
demand is "our customer wants their support agent to do X", use this one.

This skill is **layered**: the body is the general methodology. Bind it to a
concrete project with a `references/<project>.md` instance doc (kept free of
client-confidential content — see the red line below).

## The red line: no client content in reusable artifacts

ToB deliverables are typically **not open-sourced**, and this repo's convention
is that personal / client-specific facts never enter checked-in files. So:

- The SKILL and any committed reference use **placeholder taxonomy** (`domain_A`,
  a generic `topic / sub-topic / situation` hierarchy), never the client's real
  taxonomy, scores, file paths, or scenario content.
- Client raw data, exports, and distilled corpora live under a **gitignored**
  working dir (`ref/`, `data/raw/`), referenced by shape, never by content.
- When you must record a concrete number or finding, put it in the
  **experiment's** docs (which may itself be a private repo/branch), not in the
  shared skill.

## What this skill is — and is not

It **is**: the discipline of converting unstructured demand + private data into
(a) a measured understanding of the data, (b) an MDP-shaped scenario definition,
(c) a frozen scenario contract that is the single source of truth, and (d) a
staged training plan derived from it.

It is **not**:

- **Not** `benchmark-requirement-writer` — that assumes a public benchmark with a
  leaderboard and researches SOTA methods. A bespoke client demand has neither.
- **Not** the metric designer. *Whether* a verifiable metric exists and *how* to
  construct one without ground truth is owned by `metric-without-ground-truth`.
  This skill decides the scenario needs a metric and names the success criterion;
  that skill builds and hardens it.
- **Not** the data generator. Once the scenario contract is frozen,
  `multi-turn-synth` synthesizes the trajectories and `synth-eval-repair`
  cleans eval failures. This skill produces the spec they consume.

## Non-negotiable principles

1. **Measure the data before you design anything.** The first deliverable is a
   data audit, not a plan. Distill the raw export, count the real distribution
   (topic mix, question granularity, how often answers are stated vs inferred,
   single- vs multi-turn share), and let *that* decide the split rule, the
   knowledge granularity, and the metric — not your prior assumptions. A plan
   written before the audit is a guess.

2. **Define the scenario as an MDP, not as QA pairs.** Name the **state space**
   (what the world/session contains), the **action space** (what the agent can
   do — tools, replies), the **observation channel** (what the agent can see at
   runtime), and the **reward** (success criterion). "A pile of Q→A rows" is the
   degenerate case (state = the question, action = one reply, reward = answer
   match); say so explicitly rather than skipping the framing. If you can't write
   the MDP, the demand isn't understood yet.

3. **One scenario contract is the single source of truth; benchmark and training
   stages are projections of it.** The eval set, every SFT/RL stage, and the
   synthesis goals must all read the same frozen contract (source, split, schema,
   metric). The moment the benchmark and the training data are defined by
   separate documents, they drift — the eval stops measuring what you train.

4. **Freeze the contract before any training claim.** "Frozen" means: source
   files + provenance, the exact split rule, a **zero-leakage assertion**
   (eval/train share no item, no near-duplicate across the split boundary), the
   row schema, the metric definition, the staged plan, and the acceptance
   milestones. Anything not frozen is not a result.

5. **Zero leakage is asserted deterministically, across the right boundary.**
   Choose the split boundary that matches the real generalization target (e.g.
   split *within* a topic by paraphrase-angle so eval tests the same knowledge
   said differently, not a held-out topic) and assert no exact/near-duplicate
   crosses it — with a script, not by inspection.

6. **Stage the plan; each stage has its own eval-first baseline.** Decompose into
   explicit MinT stages (e.g. Stage-1 single-turn knowledge injection → Stage-2
   user-simulator + judge → Stage-3 guided multi-turn SFT/RL). Each stage states
   what it adds, what data it needs, and how it's measured *before* it's trained.

7. **Hand off the hard sub-problems; don't reinvent them here.** The metric
   (especially when no ground truth exists) → `metric-without-ground-truth`. The
   multi-turn data generation → `multi-turn-synth`. The post-eval repair loop →
   `synth-eval-repair`. This skill's job is the spec, not the implementation.

## The scenario contract (the artifact this skill produces)

The deliverable is a frozen contract — a living spec, the "mint-business SDD".
It can be one doc or a small set (`README.md` scope + a `sources.yaml` +
schema), but it must contain all of:

| Section | Freezes | Notes |
|---------|---------|-------|
| **Goal & scope** | the demand restated as a measurable objective + what's out of scope | one paragraph, no hedging |
| **Scenario / MDP** | state space, action space, tool environment, observation channel, reward criterion | this is the heart — see principle 2 |
| **Source & provenance** | which raw artifacts, how distilled, where they live (gitignored), how to regenerate | trace every row to its origin |
| **Split rule** | exact deterministic rule + the generalization boundary it tests + zero-leakage assertion | runnable as a script |
| **Row schema** | the JSONL field contract for each `kind` (single_turn / multi_turn / kb) | quote keys explicitly |
| **Metric** | the success criterion + verifiability status (verifiable rule? or judge?) | defer construction to `metric-without-ground-truth` |
| **Staged plan** | the ordered MinT stages, each with data need + measurement | eval-first per stage |
| **Acceptance milestones** | M0 (baseline) / M1 / M2 thresholds on the metric | numbers, not adjectives |

This contract is what `multi-turn-synth`, `synth-eval-repair`, and the training
harness all read. A builder script should **conformance-check against it** (row
schema valid, split rule satisfied, leakage assertion passes) rather than
trusting hand-built data.

## Workflow

1. **Gather & distill.** Collect the demand materials (notes, recordings, raw
   exports). Distill private raw data into a normalized corpus under a gitignored
   working dir. Record provenance (which source → which rows).
2. **Audit the distribution.** Write a data-audit note: real topic/intent mix,
   answer-granularity, stated-vs-inferred ratio, turn-count distribution,
   duplication. This empirically grounds every later design choice. Delegate the
   fan-out reading to subagents if the corpus is large.
3. **Frame the MDP.** From the audit, write the scenario as state / action / tool
   env / observation / reward. Identify whether the reward is verifiable by rule
   or needs a constructed metric → if the latter, invoke
   `metric-without-ground-truth`.
4. **Design the split + schema.** Choose the generalization boundary, write the
   deterministic split rule + zero-leakage assertion, fix the row schema per
   `kind`.
5. **Stage the plan.** Decompose into MinT stages, each eval-first, each naming
   its data need. The benchmark is Stage-0's eval slice of the scenario.
6. **Freeze the contract.** Write the scenario contract doc(s). Make a builder
   conformance-check against it.
7. **Hand off.** `multi-turn-synth` for Stage-N multi-turn data;
   `metric-without-ground-truth` for the judge; `synth-eval-repair` after the
   first eval. Loop: eval → repair → regenerate.

## ToB delivery recipe: the staged iteration protocol

For ToB projects with multi-turn guidance requirements (Stage 2/3), two critical
decisions precede training work: (1) which frontier model to use as the Teacher
for data synthesis, and (2) how to construct a fair, domain-agnostic Judge that
grades all checkpoints under one fixed ruler. Below is the standardized workflow
distilled from production ToB delivery experience.

### Recipe 1: Teacher model selection (Stage 2 data synthesis)

**Goal**: Pick the frontier model that generates the highest-quality multi-turn
training data (probing depth, convergence rate, no role confusion).

**Workflow**:
1. **Candidate pool**: Gemini 2.0 / GPT-4o / Claude Opus / Qwen3-30B+ / other
   frontier models. Prefer frontier closed models for data quality ceiling; fall
   back to open-weight 30B+ if cost/latency constrains.
2. **Smoke test** (~100 representative scenarios):
   - Sample 100 goals covering all scenario dimensions (diverse domains, difficulty
     levels, interaction patterns).
   - Run each candidate Teacher through the multi-turn synthesis pipeline (user
     simulator + teacher).
   - Measure quality gates: no role leakage, guidance turn count ≥ 1, convergence rate.
3. **Human comparison** (the irreducible step):
   - Present 10-20 sampled dialogues per Teacher to domain expert or PM.
   - Compare: probing depth (does it ask the right clarifying questions?),
     convergence quality (does it give the answer when info is sufficient?),
     role confusion (does the Teacher leak into user's voice?).
   - **Common pitfall**: Frontier models (GPT/Claude) often blur user vs assistant
     roles when generating both sides of a dialogue. If detected, apply **prefix
     constraint**: specify role explicitly in the prompt, only let the model
     generate assistant turns, construct user turns separately.
4. **Select best Teacher**:
   - Rank by: (a) convergence rate, (b) probing depth (human judgment), (c) no
     role leakage.
   - Lock the Teacher for full-scale generation (Stage 2 scale-up from smoke to
     production size, e.g., 45 rows → 200+ rows).
5. **Full generation**: scale to target size (200+ rows for multi-turn guidance SFT).
   - Monitor scenario balance (e.g., domain_A vs domain_B distribution). If
     imbalanced, apply stratified sampling or oversampling to balance coverage.

**Output**: `data/train/multiturn_full_v{N}.jsonl`, ready for Stage 3 SFT.

**Key lesson**: Frontier models (Gemini/GPT/Opus) > 30B open-weight for data
quality ceiling, but watch for role confusion and apply mitigation (prefix
constraint, separate turn generation).

### Recipe 2: Judge construction and the frozen-ruler protocol

**Goal**: Construct a domain-agnostic, fair Judge (LLM-as-judge or rubric) that
grades all checkpoints consistently across all stages. The Judge is the **frozen
ruler** — once fixed, it judges all experiments; changing it invalidates the
leaderboard (requires full re-eval).

**Workflow**:
1. **Curate gold samples** (10-30 high-quality examples):
   - Human-annotate or filter from smoke: examples where the model answered
     correctly (accurate, no hallucination), handled ambiguity well (probed when
     needed, converged when sufficient), and followed instructions (no role
     confusion).
   - Cover all eval dimensions: answer completeness, correctness, no fabrication,
     and (for multi-turn) probing appropriateness + convergence.
2. **Generate Judge prompt via meta-prompting** (if LLM-as-judge):
   - Prompt a frontier model (Claude/GPT): "Given these {10-30} gold examples of
     correct behavior in {domain}, generate a judge prompt that scores future
     responses on: (a) answer completeness, (b) correctness, (c) no hallucination,
     (d) [multi-turn only] probing appropriateness + convergence."
   - Specify: the judge must be **domain-agnostic** (no project-specific taxonomy
     or background baked in; domain knowledge enters only via the runtime reference
     answer). This ensures the Judge ports to other ToB projects.
   - Output: a judge prompt (v1).
3. **Harden the Judge via adversarial bench**:
   - Collect 30-50 **adversarial cases** (pairs of model outputs where one is
     clearly better/worse, or edge cases like near-miss answers, plausible
     hallucinations, off-domain queries).
   - Run v1 Judge on the bench; measure agreement with human labels (accuracy or
     correlation).
   - If agreement < threshold (e.g., 0.95), iterate the Judge (v2, v3, ...) until
     bench agreement ≥ threshold.
   - **Contract**: The adversarial bench is the ONLY way to upgrade the Judge.
     Never tune the judge to "make eval_judge_score go up" on the training
     leaderboard — that's Goodhart's law (optimizing the metric, not the goal).
4. **Fix the judge model + prompt**:
   - Judge model: 30B+ (e.g., Qwen3-30B) preferred over 4B for stricter
     discrimination. Bench the judge model upgrade (4B vs 30B) before switching;
     if 30B wins on adversarial bench, adopt it and re-eval all prior checkpoints
     (ledger recalibration).
   - Judge prompt: lock a version (e.g., v9). Record in `sources.yaml` + experiment
     contract.
5. **All future checkpoints graded under the frozen ruler**:
   - Every training run (Stage 1 / Stage 3 / hyper-param sweeps) gets
     eval_judge_score from the same (judge_model, judge_prompt) pair.
   - Leaderboard sorts by eval_judge_score; top checkpoint deploys.

**Output**: `judge_prompt_v{N}.txt` + `judge_model` binding in experiment contract.

**Key lesson**: A stricter Judge (30B > 4B) may lower all absolute scores but
reveals clearer relative signal (SFT lift is MORE visible under stricter judge).
Judge changes are one-way doors — bench them first, get approval, then re-eval
ALL prior checkpoints before resuming iteration.

### Recipe 3: Staged iteration discipline (avoiding ruler drift)

**Challenge**: If you iterate judge prompt or judge model during auto-research,
how do you fairly compare experiments across ruler changes?

**Solution — staged iteration protocol**:
1. **Phase 1: Iterate judge** (hold SFT fixed at one checkpoint):
   - Iterate judge prompt (v2 → v10) on the adversarial bench while holding SFT
     fixed at the Stage-1 best checkpoint.
   - Goal: find the judge version with highest agreement to human labels.
   - Adopt the winning judge (e.g., v9), reject others.
2. **Phase 2: Lock judge, iterate SFT** (hold judge fixed):
   - Lock judge prompt (v9 adopted); now iterate SFT (hyperparams, data mix,
     epochs, rank).
   - All auto-research attempts are scored under the same judge → leaderboard is
     fair and comparable.
3. **Phase 3: Upgrade judge model** (if needed, with full recalibration):
   - If upgrading judge model (e.g., 4B → 30B), **pause auto-research**.
   - Bench the new judge model on adversarial cases; if it wins (higher agreement),
     **re-eval ALL prior checkpoints** (base, all adopted Stage-1/3 models) under
     the new judge.
   - Update the ledger; mark the discontinuity ("30B judge ledger, recalibrated
     YYYY-MM-DD"). All future work cites the new ledger.
   - Resume auto-research under the new ruler.
4. **Never interleave**: Don't run "attempt N with v5 judge" then "attempt N+1 with
   v6 judge" — the scores are incomparable. Finish the judge iteration phase first,
   then lock the ruler and iterate SFT.
5. **Human-in-the-loop for ruler changes**: Don't auto-upgrade the judge. Present
   the bench gain (e.g., 30B agreement 0.985 > 4B 0.973) to the user, explain the
   re-eval cost (6-8 eval runs to rebuild the ledger), get explicit approval. This
   is a one-way door.

**Output**: A **time-partitioned leaderboard** where each partition uses one ruler,
and ruler upgrades trigger full recalibration.

**Key lesson**: Staged iteration prevents ruler drift. If you must change the
judge mid-project, treat it as a ledger reset — re-eval all prior checkpoints,
document the discontinuity, and resume under the new ruler. The cost is high
(6-8 eval runs), but the result is a fair leaderboard.

### Recipe 4: Data synthesis workflow (auto-researchable Stage 2)

**Challenge**: Stage 2 (multi-turn data synthesis) is hard to auto-research because
data quality is hard to measure without human inspection.

**Workflow** (from production experience):
1. **Taxonomy and coverage**: Define a scenario taxonomy (e.g., domains, sub-topics,
   situations) and a **coverage target** (must generate at least N examples per
   leaf category).
2. **Diverse paraphrase angles**: For each knowledge point, generate multiple
   phrasings (diverse question angles) to avoid memorization.
3. **Quality gates** (automated):
   - No role leakage (user turns don't sound like assistant, and vice versa).
   - Guidance turn count ≥ 1 (the teacher must probe before converging).
   - Convergence rate (the dialogue must reach the answer, not loop forever).
4. **Noise detection and feedback loop** (semi-automated):
   - Run the teacher eval on synthesized data (eval the teacher's own output).
   - Identify failure modes (e.g., fabricated answers, off-topic probing, premature
     convergence).
   - Feed failure cases back to the synthesis prompt (e.g., "avoid giving the
     answer in the first turn; probe the user's actual situation first").
   - Regenerate failed examples; iterate until quality gates pass.
5. **Human spot-check**: Sample 10-20 dialogues, present to domain expert, confirm
   the data is realistic and the teacher probes at the right depth.

**Output**: `data/train/multiturn_full_v{N}.jsonl` (N increments with each
iteration).

**Key lesson**: Data synthesis can be semi-automated (quality gates + teacher eval
feedback loop), but teacher selection and final spot-check require human judgment.

### Recipe 5: Meta-level judge (future direction)

**Vision**: Instead of manually comparing data batches, use a **meta-judge** (a
frontier model like Claude) to compare two data generation runs and report which
is better.

**Workflow** (experimental):
1. Generate two data batches (e.g., Teacher A vs Teacher B, or v1 synthesis vs v2).
2. Prompt Claude: "Given these two batches of multi-turn dialogues, compare them
   on: (a) probing depth, (b) convergence quality, (c) no role confusion, (d) no
   fabrication. Which batch is better overall, and why?"
3. Use the meta-judge's answer to select the winning batch.
4. Validate the meta-judge's decision with human spot-check (sample 10 examples).

**Key lesson**: Meta-judge reduces human labor but still needs human validation
(to avoid the meta-judge optimizing for its own biases).

## How to apply this recipe to a new ToB project

1. **Stage 0-1**: Follow the main workflow (gather data → audit → frame MDP →
   design split → stage plan). Lock the scenario contract.
2. **Before Stage 2** (multi-turn synthesis): Run **Recipe 1** (Teacher selection).
   Budget 1-2 days for smoke test + human comparison. Don't skip this — the Teacher
   sets the student's ceiling.
3. **Before Stage 1 eval**: Run **Recipe 2** (Judge construction). Budget 2-3 days
   for gold curation + meta-prompting + adversarial bench. Lock the Judge before
   any training starts.
4. **During auto-research**: Follow **Recipe 3** (staged iteration discipline). If
   you must upgrade the judge mid-project, pause auto-research, run full
   recalibration, then resume under the new ruler.
5. **Stage 2 data synthesis**: Use **Recipe 4** (quality gates + feedback loop +
   human spot-check). Iterate synthesis prompt until quality gates pass.
6. **Bind to experiment docs**: Record the Teacher choice (model + smoke test
   summary), Judge version (vN + bench agreement score), and ledger recalibration
   dates in the experiment's `README.md` and `sources.yaml`.

## How the business flow differs from the research flow

The single concrete difference (the team's own framing): **in research you are
*given* a benchmark and reproduce a known number; in business you must *create*
the benchmark from a demand, and there is no golden standard for "is this
benchmark right".** Consequences this skill must handle that
`benchmark-requirement-writer` does not:

- No leaderboard to research; the "SOTA method" step is meaningless. The work is
  understanding the demand and the data, not surveying papers.
- No pre-existing metric; you may have to construct and harden one (→
  `metric-without-ground-truth`).
- The benchmark's validity is a *design judgment*, not a lookup — aim for a
  defensible "60-point" benchmark fast, then iterate, rather than waiting for a
  perfect one. An agent-built benchmark that's measured and leakage-safe beats a
  hand-perfected one that ships late.

## Bind to a project

Add `references/<project>.md` recording the concrete (non-confidential) bindings:
which materials, the audit note location, the split rule shape, the row schema,
the staged plan, and the metric decision. Keep client taxonomy/scores/paths out;
reference them by shape. See the red-line section.

