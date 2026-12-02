# Reference architecture: LivingBench-Data

A second worked instance of `multi-turn-synth`, from the external pipeline
`MindLab-Research/LivingBench-Data` (LivingBench: AI agents in realistic
daily-life assistant scenarios). It is the cleanest available reference for the
**persona / world / noise / judge** dimensions and the **author-conditions-not-
scripts** philosophy. Use it as a design reference, not a code to copy — it has
an anti-pattern noted at the end.

> Defining philosophy (its authoring guide §12): *the dataset author writes
> conditions and facts; the runtime generates the interaction; the evaluator
> judges the outcome.* A case is "prompt-ready situation material + tool-ready
> fact database + noise-ready perturbation plan + judge-ready evaluation spec",
> consumed at runtime by UserAgent / WorldAgent / TestedAgent / ToolRuntime /
> NoiseEngine / Evaluator. The TestedAgent never reads these files — only what
> the UserAgent says and what tools return.

## Output contract: one case = one folder

Each generated case is a folder where **every file has exactly one runtime
consumer**:

| File | Content | Consumer | Agent sees? |
|------|---------|----------|-------------|
| `user_prompt_material.md` | persona-as-actor: who, state, trust, disclosure strategy (say-now / say-if-asked / never) | UserAgent | No |
| `world_prompt_material.md` | world facts, conflicting info sources + reliability, world boundary ("cannot invent X") | WorldAgent | No |
| `tool_database.json` | deterministic fact warehouse + ground truth | ToolRuntime | only via tool returns |
| `noise_plan.md` | world/user/relation perturbations, schedule-vs-trigger | NoiseEngine | No |
| `judge_spec.md` | success / hard-fail / soft-fail criteria + Hidden Truth list | Evaluator | No |
| `rubric.json` | 2–5 `need_axes` (4–6 ordered milestones each) + 3–7 `hard_fail_rules` | Judge | No |
| `checklist.json` | 8–25 binary, attributable items, each gated to a milestone | Judge | No |
| `tool_database_clean.json` | pre-noise tool DB (kept when noise ≠ N0) | Evaluator baseline | No |
| `combined_result.json` | pipeline intermediate (seed, pattern, raw persona/world) | resume / check | No |

The answer is **not a single gold transcript** — it's layered: `ground_truth`
(true values behind tool discrepancies), `hidden_items` (records pulled out of
visible domains), `judge_spec` Hidden Truths, and the `rubric` milestone state
machine. Success is **outcome-based**: decided by final world state, not by the
agent claiming it did the task.

## Pipeline stages (the diamond)

Orchestrated in `main.py::generate_single_item()`; cases run in a thread pool,
phases within a case are sequential and idempotent (`if not item[key]` → enables
`--resume`).

| Stage | Owner | LLM/Det |
|-------|-------|---------|
| 0 Pattern allocation `(scenario, archetype, population, culture)` | `LifeBench_seed/pattern_allocator.py` | **Det** greedy marginal-balance, seedable |
| 1 Seed generation (surface need / deep need) | `seed_generator.py` | LLM |
| 2 Persona step 1 (static identity, built-in tension) | `LifeBench-Persona` | LLM |
| 3a/3b World step 1/2 (anchor+roles+resources; services+tools+rules+boundary) | `LifeBench-World` | LLM + Det section parse |
| 4 Persona step 2 (dynamic state) — fed only the **user-perceivable** world subset | `LifeBench-Persona` | LLM |
| 5 Markdown conversion → `*_material.md` | `persona_to_md.py` / `world_to_md.py` | LLM |
| 6 Tool database (3 dependency-ordered phases) | `LifeBench-Tooluse/tool_db_generator.py` | LLM + **Det validation** |
| 6.5 Data-noise injection | `noise_injector.py` | Det (corruption) + LLM (distractors) |
| 7 Behavioral noise plan | `LifeBench-Noise` | LLM (N0 = static, no call) |
| 8 Judge step 1/2 + rubric | `LifeBench-Judge` | LLM |
| 9.6 Checklist | `checklist_generator.py` | LLM + **Det validate_and_filter** |
| 10 Quality check | `LifeBench-Check` (subprocess) | **Det** (no LLM) |

The architecture is a **diamond**: fork into persona ∥ world, converge to
orchestrate, fork into render-dialogue ∥ anchor-evaluation, converge into
assemble + QA.

## Transferable mechanisms

### Seed is SSOT; each stage derives, never invents

Every prompt restates the upstream-consistency constraint: persona's need "must
be a natural consequence of this character's identity"; world's city "must use
the residence from persona"; world roles "must be consistent with the family
structure implied in persona"; judge "do not invent new考点 — only derive". Noise
"must be derivable from existing World or Persona data".

### Asymmetric information gating between sub-agents

`extract_world_context_for_persona` feeds Persona step 2 **only** the
user-perceivable world keys (time/space, physical state, roles, personal
resources) — service resources, tool availability, world rules/boundary are
withheld so the persona can't "know" things only the WorldAgent should. This is
the concrete implementation of "information flow is explicit and asymmetric".

### Tool DB carries ground truth inline, then physically separates it

Generators embed markers inline (`_visibility` ∈ visible/redacted/hidden/
conditional, `ground_truth._value`, `_constraint_notes`, `_noise_eligible`), then
`_separate_data` splits them into four top-level regions:

```
tool_domains   – clean visible data (markers stripped)
ground_truth   – path-keyed true values (e.g. "places/listings/3")
constraints    – path-keyed constraint notes
hidden_items   – whole hidden records pulled out of arrays
```

`access_control.hidden_fields` is then **rebuilt** from the separated data. A
global `tool_registry.json` (37 tools / 14 domains) is the SSOT for tool
names/params; tool **descriptions are deterministically overridden from the
registry** post-LLM to kill hallucination. Derived facts like `bookings.availability`
are **computed from entities**, not LLM-generated. An ID-consistency loop
(max 3 retries, then `raise`) asserts `details` keys ∈ `listings`, `contact_name`
∈ `contacts`.

### Two orthogonal, quantized noise axes (N0–N3)

- **Data noise** (`noise_injector.py`): Noise-1 = deterministic field corruption
  (physical_null / structural_blank / garbage_text) with a `MIN_CLEAN_RATIO`
  floor and **ground-truth-referenced fields protected**; Noise-2 = LLM-generated
  distractor entities (ad-override, keyword-literal-trap, borderline option) with
  forced `noise_*` IDs. Both produce a `_noise_manifest`; insertions trigger
  `_reindex_ground_truth`.
- **Behavioral noise** (`noise_plan.md`): world events (schedule|trigger, **no
  turn numbers**), user behavior patterns (催促/漂移/跳跃/情绪…), relation shifts
  (described behaviorally, **no numeric scores**).
- Principle: **planned at gen-time, injected at runtime, evaluator scores clean
  data.** Noise is causal ("为考点服务"), never random.

### Gradability: binary + observable + attributable, milestone-gated

`prompts/checklist_generator.v1.md` enforces: items must be binary/observable/
attributable-to-assistant (bans "handled well", "user confirmed" → rewrite as
"assistant proposed a confirmable plan"); each item gated to a rubric milestone
(monotonic progress — to reach M[k], all checks gated M[0..k] pass); ≥60%
task-advancing, ≤~25% communication; `dependency_type` separates scorable
(`agent_controlled`/`environment_dependent`) from diagnostic (`user_dependent`);
"calling a tool" capped at `important`. Then `validate_and_filter` deterministically
drops items whose `axis_id`/`milestone_gate` don't resolve, keep ≥8 or retry.

### Hidden truth lives only in judge artifacts, extracted exhaustively

Judge step 1 uses an **8-source checklist** to force complete Hidden-Truth
enumeration (access_control.hidden_fields, every `_visibility:hidden`, every
ground_truth, calendar hidden/private events, role hidden attrs, privacy rules,
persona "never-say", memory "should-never-repeat"), each HT citing an exact field
path. The agent never sees them.

### Deterministic check stage attributes defects to generator code

`LifeBench-Check` is a 100%-rule-based linter (10 checkers: structure,
separation, tools, paths, quality, checklist, consistency, noise,
noise_effectiveness, distribution) emitting `Issue(severity, check, path, msg)`;
`passed = no FAIL`; failing cases are marked for resume. `pipeline_issue_analysis.md`
is a worked example of using check output to reverse-diagnose generator bugs with
P0–P3 priorities — the same "attribute defect → fix generator" loop as
`synth-eval-repair`. Notable real bugs it caught: `_visibility` residue leaking
into `tool_domains`, and `path.replace(".","/")` corrupting coordinate keys —
evidence that the marker-separation discipline is fragile and needs a validator.

## Anti-pattern — do NOT copy

`LifeBench-Persona/config.py`, `LifeBench-World/config.py`,
`LifeBench-Noise/config.py`, `LifeBench-Judge/config.py` all hardcode an
OpenRouter API key as `DEFAULT_API_KEY` in committed source. **Keys belong in env
vars only** — the in-repo convention is the shared `.env.example` template, never
a committed key.

## Mapping to vitabench-synth

| LivingBench | vitabench-synth |
|-------------|------------------|
| pattern allocator | blueprint sub_type/axis sampling |
| persona step 1/2 | `make_enriched_profile` + Gaode enrichment |
| world step 1/2 | `synthesis/service_db.py` (Gaode-anchored) |
| tool_db `ground_truth`/`hidden_items` separation | `expected_states` gold + env that agent sees via tools |
| data noise N0–N3 | (vitabench has distractor stores/orders; no formal N-levels) |
| LifeBench-Check 10 checkers | `quality/feasibility.py` + anti-leak guards + `summarize_feasibility` |
| checklist binary/gated | rubrics in `synthesis/task.py` (AND-aggregated reward) |
| author conditions, not scripts | same — user-sim + agent + evaluator at runtime |

The two pipelines independently converge on the same core principles (seed SSOT,
env-as-warehouse with separated ground truth, deterministic-over-LLM, no
fabrication, plan-noise-inject-at-runtime, gradable criteria, deterministic
defect attribution) — which is why the `multi-turn-synth` SKILL.md treats them as
universal rather than vitabench-specific.
