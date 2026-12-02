---
name: multi-turn-synth
description: |
  Synthesize multi-turn agent / tool-call SFT training data from scratch: design
  a causally-consistent scenario (persona + world + tool environment), generate
  the user intent, tool schemas, and ground-truth environment, gate feasibility,
  run a teacher to produce trajectories, and extract reward=1 multi-turn traces
  for SFT.

  Use when building or extending a pipeline that produces multi-turn
  conversational / function-calling training data — new domain, new scenario
  family, or a fresh synthesis pipeline — and you need the data to be internally
  consistent, gradable, and free of leakage/fabrication before any teacher eval.

  Core behavior: derive everything from one seed (single source of truth), keep
  the environment as the only fact warehouse with ground truth separated from
  agent-visible data, prefer deterministic construction over LLM calls, hard-
  reject (never fabricate) ungrounded content, gate every task with a
  feasibility suite, plan noise at generation time but inject at runtime, and
  make evaluation criteria binary + observable + attributable before generating
  trajectories. Repairing an existing pipeline's eval failures is the sibling
  skill `synth-eval-repair`; this skill is about generating clean data in the
  first place.
argument-hint: "<domain-or-scenario-family> or <synth pipeline path>"
---

# Multi-Turn Agent SFT Data Synthesis

Build a pipeline that turns a **single seed** into complete, causally-consistent
multi-turn agent tasks, runs a teacher over them, and harvests `reward=1`
trajectories as SFT training data. The data must be internally consistent,
gradable, and free of leakage/fabrication **before** it ever reaches a teacher —
otherwise the teacher's reward signal is noise and the SFT set is poisoned.

This skill is **layered**: the body below is the general methodology. Two worked
instances bind it to real pipelines:

- `references/vitabench-synth.md` — the in-repo `vitabench-synth` pipeline
  (delivery / ota / instore), Gaode-anchored environments, hard-reject LLM
  strategy, anti-leak guards, parallel worker isolation.
- `references/livingbench.md` — the LivingBench-Data pipeline (seed → persona →
  world → tool-db → noise → judge → checklist → check) as a reference
  architecture for the persona/world/noise dimensions.

Apply the methodology to a new pipeline by re-binding those anchors.

## What this skill is — and is not

It **is**: a discipline for *generating* multi-turn agent SFT data that a teacher
can score truthfully — scenario design, environment + tool-data construction,
feasibility gating, trajectory harvesting, and the quality gates that keep the
set clean.

It is **not**:

- **Not** `synth-eval-repair`. That skill starts from an eval run full of
  `reward=0` and repairs an existing pipeline + cleans existing data. This skill
  starts from nothing and builds the generator. They share principles (official
  ground truth, no fabrication, deterministic-over-LLM, feasibility) and hand off
  to each other: generate here → eval → repair there → regenerate here.
- **Not** an evaluator-builder. If an official benchmark / evaluator exists, the
  synthesized data must satisfy *its real behavior*; you do not design the judge
  to fit your data. When no verifiable metric exists at all, the judge/rubric is
  built and hardened by `metric-without-ground-truth`, not here.
- **Not** the scenario definer. For a business / customer demand, the scenario
  spec this skill consumes (persona + world + tool env + reward criterion) is
  produced upstream by `demand-to-scenario`. This skill generates trajectories
  *from* a scenario; it doesn't extract the scenario from raw demand.
- **Not** a prompt-only effort. The durable parts of a synthesis pipeline are
  deterministic construction, schema validation, and feasibility rules — prompts
  are the smallest, most fragile layer.

## The purpose chain

```
seed (single source of truth)
  → scenario: persona + world + tool environment (all derived, never invented)
  → task: user intent + tool schemas + ground-truth env + required end-state
  → feasibility gate: drop any task whose own gold answer is unreachable
  → teacher eval: run the teacher → trajectories + reward
  → harvest: keep reward=1 multi-turn traces → SFT data
```

Clean generation is the **means**; a trustworthy `reward=1` SFT set is the
**end**. Every principle below exists to protect that end.

## Non-negotiable principles

These are red lines. Each one, when violated, silently corrupts either the
teacher's reward signal or the SFT set it feeds.

1. **One seed is the single source of truth; every stage derives, never
   invents.** Persona derives from seed; world derives from persona; tool data
   derives from world; evaluation criteria derive from the task. A later stage
   may *elaborate* an upstream fact but may never introduce an entity, role, or
   constraint the upstream didn't establish. The moment two stages can each
   author the same fact independently, they drift into contradiction.

2. **The environment is the only fact warehouse, and ground truth is physically
   separated from what the agent sees.** Tools read from the environment; the
   environment carries the true values; agent-visible tool returns are a scrubbed
   projection. Keep `ground_truth` / `hidden` fields in their own region, never
   inline in the data the agent can observe. An answer the agent can read off a
   tool return is not a test.

3. **No fallback, no fabrication — hard-reject instead.** When an LLM step can't
   produce grounded content (an instruction, a rubric, a required order), raise a
   synthesis error and **drop the task**. Never fill the gap with template
   content. A dropped task costs only dataset size; a fabricated one poisons both
   eval and SFT. Distinguish defensive empty-container guards (`x or {}` — keep)
   from content-fabricating fallbacks (`_fallback_*` — forbidden).

4. **Deterministic over LLM.** If a rule can construct or decide it — availability
   from inventory, coordinates from a geocoder, a time window, a price range,
   field presence, ID consistency — use the rule. LLM calls are for open-ended
   content (persona prose, intent phrasing), not for facts a rule owns. Every
   avoidable LLM call is an avoidable inconsistency.

5. **Never leak the answer into the prompt.** The user instruction must not name
   the thing the agent is supposed to find or decide (the specific train number,
   the ticket type, the exact store). Leakage makes the synthesized task trivially
   easier than the official benchmark and inflates the teacher's reward — the
   opposite of useful SFT signal. Guard it deterministically (see §anti-leak).

6. **Every task must be feasible against its own gold answer.** Before a task
   leaves the pipeline, prove its required end-state is reachable in its own
   environment and satisfies its own rubric. A task whose gold answer violates
   its own rubric is 100% a data bug regardless of any agent. Gate it out.

7. **Plan noise at generation time; inject it at runtime; score against clean
   data.** Perturbations (distractor entities, corrupted fields, user behavioral
   noise) are *planned* into the case but the clean environment retains the truth;
   the evaluator always scores against the clean ground truth. Noise must be
   causal (trace to the scenario), never random.

8. **Evaluation criteria are binary, observable, and attributable to the
   assistant.** A rubric/checklist item must be checkable from the trajectory
   (not subjective "handled well"), must test something the agent can actually
   observe at runtime, and must target the assistant's contribution (not a user
   action or a pure world state). A rubric that checks a field no runtime tool
   exposes is unjudgeable — it manufactures false `reward=0`.

9. **Coverage is engineered; content is sampled.** Decide the distribution
   (domains, task archetypes, difficulty axes) deterministically up front so the
   set matches the target benchmark distribution, then sample content stochastically
   within each cell. Don't let the LLM's defaults decide your distribution.

## Mental model: author conditions, not scripts

The deepest design choice (shared by both reference pipelines) is that you do
**not** write the dialogue. You write the *situation* — who the user is, what's
true in the world, what the tools return, what end-state counts as success — and
let a runtime (user-simulator + agent-under-test + evaluator) generate the actual
multi-turn trajectory. Concretely:

- **No turn numbers anywhere.** Behavior is condition-based ("if the agent asks
  for the budget, the user reveals it"), never "on turn 3 the user says X".
- **The agent-under-test sees only**: what the user-simulator says, the tool
  schemas, and the tool returns. It never reads the persona file, the world file,
  the rubric, or the ground truth. If a fact must influence the agent, it has to
  arrive through one of those three channels.
- **Information flow between sub-agents is explicit and asymmetric.** The
  user-simulator knows the persona; the world/tool-runtime knows the environment;
  the evaluator knows the ground truth. Don't feed the persona facts only the
  world should own, or the user-simulator will "know" things it shouldn't.

This is why a synthesized *task* is a bundle of materials, not a transcript:
intent/persona material (→ user-simulator), environment + tool schemas (→ tool
runtime), and rubric + ground truth (→ evaluator).

## Pipeline stages

A multi-turn synthesis pipeline is a dependency-ordered chain. Each stage names
what it consumes, what it produces, who owns it, and whether it's LLM or
deterministic. Stages may be collapsed for a simpler domain, but the **order and
the derive-only dependency** must hold. (Both reference instances implement this
shape; see the reference docs for their concrete module names.)

| # | Stage | Consumes | Produces | LLM / Det |
|---|-------|----------|----------|-----------|
| 0 | **Coverage allocation** | target count + distribution | per-task `(domain, archetype, difficulty, …)` cell | **Det** (seedable, marginal-balanced) |
| 1 | **Blueprint / seed** | a cell | the task's defining spec (sub_type, axes, phrasing variant) | Det sample (+ optional LLM seed need) |
| 2 | **Persona / profile** | seed | user identity + preferences + history | LLM (+ deterministic enrichment, e.g. geocoded anchors) |
| 3 | **World / service environment** | seed + persona | the fact warehouse: entities, inventory, times, orders | LLM for entities + **Det for derived facts** (availability, coords, IDs) |
| 4 | **Tool schemas + tool data** | environment + a tool registry | per-task tool set + tool DB with ground truth separated | Det registry lookup + LLM data + **Det validation** |
| 5 | **Task build** | blueprint + persona + environment | user instruction + required end-state (gold) | LLM intent + **Det order/state expansion** |
| 6 | **Anti-leak + sanity guards** | built task | same task, or **reject** | **Det** |
| 7 | **Feasibility gate** | task + its environment | feasible / drop + per-task report | **Det rule suite** |
| 8 | **Evaluation criteria** | task + ground truth | rubric / checklist (binary, gated, observable) | LLM + **Det validation/filter** |
| 9 | **Teacher eval** | feasible tasks | trajectories + reward | runtime (user-sim + agent + evaluator) |
| 10 | **Harvest** | trajectories | `reward=1` multi-turn traces → SFT JSONL | **Det** (+ trace hygiene) |
| 11 | **Quality check** | generated cases | defect report, gates output | **Det linter** |

Operational properties the chain should have (both instances do):

- **Idempotent + resumable per stage.** Guard each stage (`if not already_done`)
  so a re-run resumes rather than recomputes; checkpoint progress.
- **Parallel by task, sequential within a task.** Run many tasks concurrently,
  but keep one task's stages strictly ordered. Under parallelism, give each
  worker its own mutable clients (LLM call-budget, geocoder cache) — shared
  mutable clients race and starve the call budget. (See `references/vitabench-synth.md`
  → worker isolation; this was a real bug.)
- **Fail loud on structural invariants.** ID consistency, schema whitelist, no
  ground-truth leakage — these `raise`, they don't warn-and-continue.

## Cross-cutting disciplines

### Environment + ground-truth separation

The environment holds the truth; the agent sees a projection. Build it so that:

- Tool returns are a **scrubbed view** — control markers (`_visibility`,
  `_value`, `_noise_eligible`) are stripped out into a separate `ground_truth` /
  `hidden_items` / `constraints` region keyed by path.
- A deterministic validator asserts **no marker leaks** into agent-visible data,
  every `ground_truth` path resolves, and IDs are cross-consistent (a `details`
  key exists in `listings`, a `contact_name` exists in `contacts`).
- Derived facts (availability from inventory, distance from coordinates) are
  **computed**, not LLM-generated, so they can't contradict their source.

### Hard-reject vs fabrication (the no-fallback rule)

Wrap each LLM content step so that a failure to produce grounded output raises a
domain synthesis error the worker catches and **skips the task**. Concretely:

- A `_fallback_build_rubric()` that emits template text when the LLM fails is
  **forbidden** — it manufactures ungrounded supervision.
- A defensive `data.get("orders") or {}` that guards an empty container is
  **fine** — it's not fabricating content.
- Hard-reject counters must account for legitimately-sparse tasks (a pure-cancel
  task has few rubrics) — don't reject a valid sparse task for being short.

### Anti-leak guards

For every task family where the instruction could name its own answer, install a
deterministic guard that **rejects** (not rewrites) the task when the answer
string appears in the instruction. Resolve the answer from the environment (the
actual train number / flight number / ticket type for this task), then check the
instruction text against it with word-boundary matching. Reasoning tasks
("compare and pick the cheaper") are the high-risk class; explicit tasks ("book
train G123") legitimately name it — scope the guard by task type. (See
`references/vitabench-synth.md` for the OTA transport-number / ticket-type guards
and the `_assert_no_*_leak` pattern.)

### Self-consistency (the gold answer must satisfy its own rubric)

The single most common synthesis defect is an internally-contradictory task:
instruction says one thing, the gold `required_orders` say another, the rubric
checks a third. Before feasibility, assert that the task's own expected end-state
satisfies its own machine-checkable rubrics (time within deadline, price within
budget, quantity available, address matches scenario). If the gold answer
violates its own rubric, the task is a guaranteed `reward=0` for reasons that
have nothing to do with the model. Drop or repair it at generation time.

### Distribution fidelity

If you're synthesizing to match an official benchmark, measure the official
distribution first (task-type mix, order-count distribution, how often IDs are
given in instructions, soft vs hard time phrasing) and make your coverage
allocator reproduce it. A synthesized set that's systematically easier or
shaped differently than the benchmark trains the model on the wrong distribution
even when every individual task is clean.

### Teacher-eval + harvest hygiene

- The teacher's reward is only as trustworthy as the data is clean — run the
  quality gates (guards, self-consistency, feasibility) **before** spending
  teacher compute, not after.
- When harvesting `reward=1` traces, keep a small, healthy fraction of
  "mistake-then-recover" trajectories (the agent erred then fixed it) — they
  teach recovery. Don't filter to only first-try-perfect. (See
  `references/vitabench-synth.md` for the observed healthy band and the alarm
  threshold.)
- A task that never reached evaluation (hit `max_steps`, runtime error) is a
  distinct class from `reward=0` — don't lump it into "model failure."

## When the data fails eval → hand off to `synth-eval-repair`

This skill ends at a generated, gated, harvested SFT set. When you then run a
teacher eval and see a pile of `reward=0`, switch to **`synth-eval-repair`**: it
owns the attribution loop (data bug vs real model failure vs not-evaluable),
proves data-bug claims against the official benchmark, fixes the pipeline, cleans
existing data, and keeps a fix ledger. Then come back here to regenerate. The two
skills are a generate ⇄ repair cycle around the same pipeline.

## Deliverables

- A synthesis pipeline (or new domain in one) following the stage chain, with
  deterministic construction + validation for everything a rule can own.
- Per-task feasibility report + anti-leak/self-consistency guards with tests.
- A quality-check pass (defect linter) gating output.
- A harvested `reward=1` multi-turn SFT JSONL with documented trace hygiene.
- If matching a benchmark: a distribution-fidelity note (synth vs official).

## Re-bind checklist for a new pipeline

1. What is the **seed** (the minimal spec every task derives from)? What does the
   coverage allocator balance over?
2. What is the **environment** (fact warehouse), and how is ground truth
   separated from agent-visible tool returns?
3. What is the **tool registry** (SSOT for tool names/schemas), and how are tool
   descriptions kept authoritative (deterministic override)?
4. Where is the **single deterministic chokepoint** every task-build path flows
   through (the place to install guards + sanitizers)?
5. What are the **anti-leak** classes (which task types could name their own
   answer) and how is the answer resolved from the environment to check against?
6. What are the **feasibility rules**, and what's their canonical return shape?
   (See `synth-eval-repair` + `references/vitabench-synth.md` for the canonical
   `summarize_feasibility` per-task contract.)
7. What makes a rubric **gradable** here (binary / observable / attributable),
   and what's the deterministic validator that drops invalid items?
8. Under parallelism, what mutable clients need **per-worker isolation**?

## Teacher model selection for ToB projects

When synthesizing multi-turn data for a ToB project (not reproducing a public
benchmark), the choice of **Teacher model** directly impacts the student's quality
ceiling. A better Teacher generates higher-quality training data, which translates
to better final deployed models.

This section is the **executable workflow** for selecting the best Teacher. The
high-level principles live in `demand-to-scenario` Recipe 1; this is the
implementation detail for `multi-turn-synth` pipelines.

### When to run Teacher selection

- At the start of every **new ToB project** (different domains favor different
  Teachers)
- When a **new frontier model** is released (e.g., Gemini 2.5, GPT-5)
- When the **smoke test pass rate drops** below 80% (model quality regression)
- When **human feedback** indicates generated data is low-quality

### The selection protocol

**Goal**: Pick the frontier model that generates the highest-quality multi-turn
training data (probing depth, convergence rate, no role confusion).

**Steps**:

1. **Sample representative goals** (100 from the KB, stratified by category)
2. **Run smoke test** (parallel generation across 5 candidate Teachers)
3. **Apply quality gates** (role leakage / convergence / fabrication)
4. **Human comparison** (10-20 dialogues per Teacher, domain expert review)
5. **Select best Teacher** (rank by pass rate + human score)
6. **Record decision** (store in `artifacts/teacher_selection_<date>.md`)

**Candidate Teachers**: GLM-4-plus / DeepSeek / Gemini 2.0 / GPT-4o / Claude Opus

### Smoke test implementation

```python
# Example: smoke test across multiple Teachers
candidate_teachers = [
    "glm-4-plus", "deepseek-chat", "gemini-2.0-flash-exp",
    "gpt-4o", "claude-opus-4"
]

smoke_goals = stratified_sample(kb, n=100)  # from Step 1
results = {}

for teacher in candidate_teachers:
    dialogues = []
    for goal in smoke_goals:
        dialogue = generate_dialogue(
            goal=goal,
            teacher_model=teacher,
            user_simulator_model="qwen3-4b",  # fixed for fair comparison
            max_turns=10,
        )
        dialogues.append(dialogue)
    
    # Apply quality gates
    passed = [d for d in dialogues if quality_gate(d)]
    pass_rate = len(passed) / len(dialogues)
    
    results[teacher] = {
        "dialogues": passed,
        "pass_rate": pass_rate,
    }
    print(f"{teacher}: {pass_rate:.1%} pass rate ({len(passed)}/{len(dialogues)})")
```

### Quality gates for Teacher selection

```python
def quality_gate(dialogue):
    """Filter out dialogues that fail basic quality checks."""
    # Gate 1: No role leakage (user turns don't sound like assistant)
    if detect_role_leakage(dialogue):
        return False
    
    # Gate 2: Guidance turn count ≥ 1 (teacher must probe before converging)
    if count_guidance_turns(dialogue) < 1:
        return False
    
    # Gate 3: Convergence (dialogue reaches answer, not infinite loop)
    if not converged(dialogue):
        return False
    
    # Gate 4: No fabrication (teacher's answer must come from KB)
    if fabricated_answer(dialogue, kb):
        return False
    
    return True
```

### Common Teacher pitfalls

**1. Role confusion (GPT/Claude)**

**Symptom**: User turns sound too formal or AI-like ("I appreciate your assistance").

**Root cause**: When generating both user and assistant turns, frontier models
leak their speaking pattern into the user's voice.

**Solution**: Apply **prefix constraint**:
- Only let the Teacher generate **assistant turns**
- Construct **user turns separately** (via fixed user simulator)
- Prompt: "You are the assistant. Only generate assistant turns."

**2. Zero convergence**

**Symptom**: Teacher probes forever without giving the answer (10+ turns).

**Solution**:
- Add explicit convergence instruction in the Teacher prompt
- Increase temperature (0.3 → 0.5) to reduce over-caution
- Filter dialogues with >10 turns in quality gates

**3. Fabricated answers**

**Symptom**: Teacher invents materials not in the KB (hallucination).

**Solution**:
- Strengthen grounding constraint: "All materials must come from the KB."
- Add fabrication detector: `answer_materials ⊆ kb_materials`
- Switch to RAG-augmented Teacher if fabrication rate >5%

### Human comparison (the irreducible step)

After quality gates, sample 10-20 dialogues per Teacher for human review:

**Comparison dimensions**:
1. **Probing depth**: Does the Teacher ask the right clarifying questions?
2. **Convergence quality**: Does it give the answer when info is sufficient?
3. **Role confusion**: Does the Teacher leak into user's voice?
4. **Answer correctness**: Are the materials accurate?

**Comparison method**:
- Pairwise comparison (show two dialogues, ask "Which is better?")
- Likert scale (rate each Teacher 1-5 on each dimension)
- Meta-judge assist (use Claude to batch-compare, validate with spot-check)

### Recording the decision

Store the final decision in `artifacts/teacher_selection_<date>.md`:

```markdown
## Teacher Selection Decision (2026-06-18)

**Selected Teacher**: Gemini 2.0 Flash

**Rationale**:
- Highest pass rate: 92% (92/100 passed quality gates)
- Best human comparison score: 4.7/5 overall
- No role confusion detected in sample
- Excellent convergence quality

**Cost consideration**:
- Gemini 2.0 Flash: $0.30 per 1M tokens
- GPT-4o: $2.50 per 1M tokens
- Quality delta does not justify 8x cost increase

**Final decision**: Use Gemini 2.0 Flash for full-scale generation.
```

Also record briefly in `sources.yaml`:

```yaml
teacher_model: gemini-2.0-flash-exp
teacher_selection_date: 2026-06-18
teacher_selection_rationale: "Best pass rate (92%) + convergence quality (4.8/5)"
```

### Integration with multi-turn-synth pipeline

Once the Teacher is selected, pass it to the full-scale generation:

```bash
# Example: generate full training data (200+ rows)
uv run python data/train/build_multiturn_sft.py \
  --teacher-model gemini-2.0-flash-exp \
  --mode generate \
  --num-goals 0 \
  --goal-split train
```

The pipeline should accept `--teacher-model` as a parameter and support multiple
providers (GLM / DeepSeek / Gemini / GPT / Claude) through a unified API wrapper.

### Cost and time budget

- **Smoke test**: 100 goals × 5 models × ~2500 tokens/dialogue = ~1.25M tokens
  total. At $0.50/M (average), **~$0.65** for smoke test.
- **Human comparison**: 20 dialogues × 5 models = 100 dialogues to review. At 2
  min/dialogue, **~3.5 hours** of human time.
- **Total time**: 1-2 days (including setup, generation, comparison, decision)

This is a high-value investment: the Teacher sets the student's ceiling, and
choosing the wrong one wastes weeks of training on low-quality data.


