---
name: synth-eval-repair
description: |
  Diagnose teacher-eval failures on synthetic task data, separate genuine model
  weakness from data-synthesis defects, and fix the synthesis pipeline (plus
  clean already-generated data) so the next eval reflects real model ability.

  Use when a synthetic benchmark has many reward=0 (or low-reward) tasks and you
  need to know how many are data bugs vs real failures, when optimizing a task-
  synthesis pipeline, or when "rescuing" tasks that were scored wrong due to
  synthesis defects — never to inflate scores on real failures.

  Core behavior: attribute each failure with deterministic evidence, prove any
  "data bug" claim against the official benchmark as ground truth, fix the
  synthesis code (deterministic post-processing + prompt constraints + hard-
  reject instead of fallback), clean existing data with the same function,
  review with a subagent, quantify real-data impact, and keep a fix ledger so
  failures are never re-attributed or re-fixed.
argument-hint: "<eval-run-json> or <experiment/data path>"
---

# Synthetic-Data Eval Repair

Use this skill when a synthetic task dataset is scored by a teacher/judge eval
and the failures (`reward=0`) are a mix of **real model weakness** and **data-
synthesis defects**. The goal is to make the next eval's score reflect model
ability, not data noise — by fixing the synthesis pipeline and cleaning
generated data, never by touching the evaluator or rescuing real failures.

This skill is **layered**: the body below is the general methodology; the
concrete file paths, fields, and official-benchmark locations for the
`vitabench-synth` experiment (delivery domain) live in
`references/vitabench-delivery.md` as a worked instance. Apply the methodology
to other synth pipelines by re-binding those anchors.

## What this skill is — and is not

It **is**: a disciplined loop that turns a noisy `reward=0` pile into
(a) attributed root causes, (b) grounded synthesis-pipeline fixes, (c) cleaned
data, (d) a fix ledger.

It is **not** a score-inflation tool. The purpose chain is:

```
teacher eval reward=0
  → attribute: data bug / real model failure / not-evaluable
  → data bug:  fix synthesis pipeline + clean generated data
  → next eval score is clean → can actually guide model/SFT work
```

Synthesis-pipeline optimization is the **means**; a trustworthy eval signal is
the **end**.

## Non-negotiable principles

These are red lines. Violating any of them corrupts the eval signal the skill
exists to protect.

1. **Official benchmark is the only ground truth.** Every "this is a data bug"
   claim must be proven by showing the synthesis output diverges from how the
   official benchmark builds the same thing. Never "fix" data into a shape the
   official set would never produce.
2. **The evaluator is not yours to change.** It is part of the official harness.
   Adapt the synthesized data to the evaluator's *real* behavior (e.g. literal
   string matching), not to what its prompt *claims* (e.g. "functional
   equivalence"). If the evaluator matches literally, the data must satisfy it
   literally.
3. **No fallback, no fabrication.** When synthesis cannot produce grounded
   content (rubric/instruction/order), **hard-reject and drop the task** — do
   not fill it with template-fabricated content. Ungrounded fabrication
   pollutes both eval and SFT. A dropped task costs nothing; a fabricated one
   poisons the set.
4. **Never rescue a real model failure.** Only fix tasks that *should* have been
   `reward=1` but were scored `0` by a data defect. A task where the agent truly
   chose wrong (wrong address, ignored budget) is valid signal — editing it is
   cheating.
5. **Deterministic over LLM.** If a rule can decide it (time slack, price range,
   field presence, substring), use a rule, not a model call.
6. **Quantify before, review after, ledger always.** Measure a fix's real-data
   blast radius before applying; have a subagent review code changes; record
   which tasks each fix touched and whether it actually flips reward.

## Scope

**In scope:**

- Root-causing `reward=0` failures with deterministic evidence first.
- Proving data-bug claims against the official benchmark.
- Fixing synthesis code: deterministic post-processing, prompt constraints,
  fallback→hard-reject.
- Cleaning already-generated data with the same deterministic function.
- Subagent review + real-data impact quantification before/after.
- A fix ledger mapping fixes → affected tasks → reward effect.

**Out of scope:**

- Changing the official evaluator (immutable; only adapt data to its real
  behavior).
- Touching tasks that are genuine model failures (red line).
- Agent / policy / prompt-side changes.
- Any fallback / defensive fabrication to "keep" a task.

## Workflow

### 1. Establish the failure distribution

Load the eval run. Confirm the reward scale (often binary: all rubrics pass → 1,
else 0). Compute: total, reward distribution, per-failure missed-rubric count,
and the near-miss fraction (failures missing exactly one rubric — under binary
scoring these are where single-point data defects dominate). Note any task that
never reached evaluation (e.g. `max_steps`) — that's a distinct execution class.

### 2. Attribute each failure with deterministic evidence

For each `reward=0` task, decide the root cause using evidence in this priority
order (never guess from prose):

1. **Does the task's own expected answer satisfy its own rubric?** Evaluate each
   machine-checkable rubric (time/price/quantity/address) against the task's
   `expected_states`. If the gold answer violates its own rubric → **100% data
   bug** (internally inconsistent), independent of the agent.
2. **What does the evaluator actually score — agent behavior or expected
   state?** Most judges score the agent's *actual* output. So dirt in
   `expected_states` (e.g. wrong attribute) does **not** cause the failure if
   the agent did it right and the rubric is `met`. Read `*.met`, not the
   expected-state dirt, to find the *real* failing dimension.
3. **Are the failing rubric's fields observable at runtime?** If a rubric checks
   a field the runtime tools never expose (e.g. a cancelled order's address) →
   **tool/observability data bug** (rubric is unjudgeable), not agent inability.
4. **Read the trace: was the agent diligent or actually wrong?** Agent called
   the right tool but got empty/error/missing fields → env/data bug. Tools gave
   full info and the agent still chose wrong → **real model failure (do not
   touch)**.

Attribution buckets (tag every failure): `internally-inconsistent`,
`instruction-rubric-conflict`, `not-evaluable/observability`,
`expected-state-dirty-but-not-fatal`, `real-model-failure`, `unconverged`.

**Re-verify prior attributions — they flip.** A label from an earlier pass (even
your own) can be wrong once you read the task type. Classic flip: a rubric scored
against the agent's *observable* output (so it looks like a real model failure —
"agent picked an 18-yuan/3.2-star store") is actually a **misplaced rubric** when
the task is a pure cancel — you don't get to demand a budget/rating of an order
the user only asked to *cancel*. Observable ≠ legitimate. Always check: does this
rubric even make sense for this task type? Re-run attribution on tasks you
previously called "real model failure" — that bucket hides misplaced rubrics.

### 3. Prove data-bug claims against the official benchmark

Before calling anything a synthesis bug, show the divergence from official data.
Typical comparisons: which rubric types carry which constraints, soft vs hard
phrasing of time bounds, what note/remark rubrics are *allowed* to verify, seed
order-status distribution, whether order ids are given in instructions. If the
official set never produces the shape you're about to "fix", you've proven the
synthesis diverged. If the official set *does* produce it, it's not a bug — it's
expected difficulty or agent ability.

### 4. Fix the synthesis pipeline (code)

#### Disposition: fix / drop-task / leave (decide this first)

Every failed task lands in exactly one of three dispositions. Decide which before
touching anything:

```
A failed task
  └─ Is it a real model failure? (tools gave full info, agent still chose wrong:
     wrong address, over budget, omitted a special note it could have written,
     placed an order it shouldn't)
       ├─ YES → LEAVE IT. reward=0 is valid signal. Editing it is cheating. (red line)
       └─ NO (it's a data / rubric defect)
            └─ Does the task still have ANY valid solution?
               (prove it: check the store set / menu actually admits a solution —
                "the agent failed" does NOT mean "unsolvable")
                 ├─ NO (gold answer self-violates with no repair, constraints
                 │       admit no store, or multiple defects compound past repair)
                 │     → DROP THE WHOLE TASK. An unsolvable task poisons eval; a
                 │       dropped task costs only dataset size.
                 └─ YES (local defect only)
                      └─ Is the defect in the rubric, or in the expected answer?
                         ├─ rubric shouldn't exist (unobservable / misplaced on
                         │   wrong task type / redundant with a spec rubric /
                         │   contradicts the instruction) → DELETE THAT RUBRIC
                         └─ rubric is legitimate but the gold answer violates it
                             (time self-violation) → REPAIR THE EXPECTED VALUE
```

Notes:
- **Prefer fix over drop.** Dropping shrinks the benchmark; most failed tasks are
  structurally fine with one or two bad rubrics. Drop only when genuinely
  unsolvable or so multiply-defective that repair would be fabrication.
- **"Unsolvable" must be proven, not assumed.** Distinguish *data-caused
  unsolvable* (gold answer self-violates, constraints admit no store → drop) from
  *hard-but-solvable* (a valid solution exists, the agent just didn't find it →
  that's a real model failure, leave it). Check the store set / menu before
  declaring unsolvable.
- A task with several compounding defects (e.g. note stuffed with task-spec text
  + copy-of-old-order + missing instruction info + self-inconsistency) is a
  drop candidate even if each defect is individually repairable — repairing all
  of them amounts to re-authoring the task, which is fabrication.

#### How to apply a fix (code)

Prefer a single deterministic chokepoint (the function all task-build paths flow
through) over scattered edits. Three fix kinds, in order of robustness:

- **Deterministic post-processing**: rewrite/drop bad rubrics or orders by rule
  at the materialization point. Word-boundary-aware (avoid substring false hits
  on dish names). Idempotent (safe to re-run on already-cleaned data).
- **Prompt constraints**: add explicit prohibitions to the rubric/instruction
  generation prompt so new data is born clean.
- **Hard-reject (no fallback)**: when the LLM fails to produce grounded
  content, raise a synthesis exception the worker catches and *skips*. Never
  substitute template-fabricated content. Distinguish *defensive empty-container
  guards* (`x or {}` — keep) from *content-fabricating fallbacks* (`_fallback_*`
  — replace with reject). Note: hard-reject count gates must account for
  legitimately-short rubric sets (e.g. pure-cancel tasks have few rubrics —
  lower the floor for them, don't reject a valid sparse task).

#### Automate vs hand-fix: the decision rule (the biggest lesson)

A bug class is only safe to fix with a **full-dataset automatic rule** when the
trigger is **machine-decidable from structured fields** — number vs number,
field-present vs absent, value-in-menu vs not. Examples that automate cleanly:
time self-violation (parse deadline, compare to expected delivery_time),
pure-cancel rubric filter (status all cancelled + keyword class), spec-restate
in notes (selectable-spec word list + boundary match).

A bug class must be **hand-fixed per instance** when deciding it requires
**semantic/polarity judgment** that regex/keywords get wrong. These were each
tried as full rules and each was broken by false positives:

- **Spice polarity** ("重口味" vs rubric "微辣"): negation ("别点重辣") and dish
  names ("麻辣烫" is a dish, not an intent) fool the rule.
- **Instruction-scenario conflict** ("晚上吃" vs rubric "中午前送达"): a loose
  upper-bound ("90 分钟内" for a "not urgent" order) is *not* a conflict; only a
  genuine contradiction is. Telling them apart needs reading intent.
- **Schema mismatch** ("热饮" demanded of a porridge with no temp option):
  one-rubric-to-many-products matching and near-synonyms (冰 vs 冰镇) produce
  mass false hits.

Rule of thumb: **before writing a full rule, run it over the whole dataset and
read every hit.** If it fires on cases that are actually correct, do NOT ship the
rule — hand-fix the true positives (usually a handful) and document that the
class is "manual, not automated." Shipping a false-positive-prone rule
manufactures new dirty data, violating the no-fabrication principle.

#### Repair the expected value vs delete the rubric

When the rubric expresses a legitimate test intent but the gold answer violates
it (e.g. time self-violation): **repair the expected value** to satisfy the
rubric (pull delivery_time inside the deadline), keeping the rubric. Do NOT
delete it — the test dimension is valid.

When the rubric itself is illegitimate (unobservable field, misplaced on the
wrong task type, restates a spec already covered, contradicts the instruction):
**delete the rubric**. The gold answer is fine; the rubric shouldn't exist.

Deleting a rubric that should be repaired silently drops a real test; repairing
a rubric that should be deleted entrenches a bad requirement. Decide which side
the defect is on first.

### 5. Review + quantify

- Run the deterministic fix over **all** tasks (not just the target sample) and
  report: how many changed, how many deleted, how many untouched. Confirm zero
  collateral damage on the official set and on legitimate cases.
- Launch a **subagent review** of the code changes (see `agents/` if present):
  it must check correctness, substring/edge false-hits, idempotency, and whether
  a fix replaces one defect with another (e.g. swapping a store that then
  violates a score/category rubric).
- For every reviewer-flagged issue, **quantify real-data triggers** before
  deciding to fix vs accept-as-limitation. A high-severity bug with 0 real
  triggers in this dataset is a latent fix; one with confirmed data damage is
  mandatory.

### 6. Clean existing data + ledger

- Re-generate / clean the affected data file from the original source using the
  *post-review* function (not an earlier buggy version). Verify: loads,
  idempotent, no residual targets. Task count stays the same for fix/repair
  dispositions; it drops only by the number of tasks you deliberately removed as
  unsolvable — record that count explicitly (don't let tasks vanish silently).
- **Data must equal pipeline behavior.** Don't accumulate incremental hand-edits
  on the data file across rounds — they drift from what the code now produces.
  Each round, re-wash the data from the *original source* by running the full
  current pipeline-cleaning function set (note hygiene + rubric filters + time
  repair + reorder swap …) plus any per-instance hand-fixes, in one pass. Then
  the data file is reproducible from code, and a future pipeline run produces the
  same thing.
- **Ledger reward-effect must use the right measure.** For *delete-rubric* fixes,
  reward-flip ≈ "no missed rubric remains." For *repair-expected-value* fixes
  (e.g. time self-violation), the failing **rubric text is still present** — the
  fix made the gold answer satisfy it, so a naive "missed-rubric text ∩ current
  rubrics" check still shows it as failing. Measure those by re-evaluating the
  repaired expected order against the rubric, not by text intersection.
- Update the **fix ledger**: for each fix, which `reward=0` tasks it touched, and
  for each — does it flip reward to 1 (only the sole-cause cases), or does the
  task remain `reward=0` for *other* reasons? This prevents later batches from
  re-attributing or re-fixing the same tasks. Note when a fix *changes a
  failure's category* (e.g. "redundant spec restate" → "genuine missing special
  instruction") rather than resolving it.

## Deliverables per round

- Synthesis-pipeline code fixes (reviewed).
- Cleaned data file (verified, idempotent).
- A per-batch analysis doc (see standard format below).
- An updated fixed/pending ledger.

### Per-batch doc format (standard — every case, same shape)

A batch doc has: title `# Reward=0 批次分析 · 第 N 批（案例 X–Y，按 task_id 排序）`,
a `Run/范围/方法` header block, `## 本批快速读数` (bullet list, NOT a table — counts
+ groupings + key lesson), `## 逐案分析` (every case, fixed 4-line shape below), and
`## 本批小结` (the table: `task | 致败维度 | 归因 | 需改管线 | 修复`).

**Each case is a `### SYN_DELIVERY_XXXX — <一句话归因>（<管线 bug/真实失误>，<已修复/不修>）`
heading followed by exactly these 4 bullets — same order, every case, so the reader
always knows "what broke, what the gold answer was, whose fault, and what was done":**

1. **现象**：agent 实际做了什么 + 哪条 rubric 判 false（带 evaluator 判词关键句）。
2. **期望答案**：该任务的 `expected_states` 标准答案长什么样（订单/note/时间/规格）—
   这是判断"任务本身对不对"的锚点。**必给**，因为归因全靠它（gold 自洽吗？gold 满足
   自己的 rubric 吗？）。
3. **归因 + 证据**：问题在 agent（真实失误）还是数据（rubric 不该存在 / 期望答案自违反 /
   世界不可达）。写清**怎么判定的**：对比指令 vs rubric、期望 vs rubric、门店集 vs 要求、
   官方 vs 合成。
4. **处置**：不修 / 删 rubric / 改期望值 / 放宽，并说明改完**能否 0→1**（以及为何不能：
   还剩哪些真实失误）。

Rules for the 4 bullets:
- Never skip 期望答案 — "agent picked wrong" is only provable against the gold.
- If 处置 = 不修, bullet 3 must show WHY it's a real model failure (tools had full
  info, a valid solution existed), not just assert it.
- If 处置 = 改期望值/删/放宽, bullet 4 must state the exact before→after.
- Keep each bullet 1–3 sentences. The heading already carries the verdict; bullets
  carry the evidence.


## Common attribution traps (learned)

- A note/remark rubric that restates a **selectable product spec** (spice/temp/
  size) is a synthesis bug *if the official set only ever puts such specs in
  spec rubrics* — the agent picks the spec correctly but the literal-matching
  evaluator fails it for not echoing into the note.
- A "copy of the old order" as the reorder expected answer violates "order
  something different" — fix by forcing a distinct store/product, but scope the
  swap to **true reorders only** (not modify-order-derived new orders).
- Zero-slack / self-violating time bounds: the synthesizer set the expected
  delivery time equal to or past the rubric deadline; the agent then nearly
  always misses. Audit with a deterministic slack计算.
- An expected-state field that is dirty (wrong attribute) but the rubric is
  `met` anyway → not a failure cause; it's an SFT-supervision risk, log it
  separately, don't credit it as an eval fix.
- Instruction-scenario conflict: a rubric demands a deadline the instruction
  contradicts ("第二单晚上回去吃" vs rubric "中午前送达"). Real conflict only when
  the instruction states the *opposite* timing — a merely *loose* bound on a
  "not urgent" order is fine. Hand-decide; don't auto-rule.
- Schema mismatch: a rubric demands a spec the chosen product's menu can't
  express ("热饮" of a porridge whose only options are spice levels). Often the
  synthesizer picked the wrong product (another product in the store *does* have
  the option). Usually low-priority and entangled with a real failure — don't
  mass-fix; the one-rubric-to-many-products check is false-positive-prone.
- Multi-order tasks: a missed rubric on order N — read which order it targets
  (订单1/第一单 → index 0). A timing rule applied to the wrong order in the
  expected set produces phantom violations.
- **Persona-grounded-but-not-transposed rubric (the big lesson — don't just
  delete).** A rubric (e.g. "商家评分≥4.3") may look like a fabricated
  requirement absent from `instructions`, BUT the value is often grounded in the
  user **persona / historical_behaviors** (`店铺评分偏好: 4.3分以上`). Before
  deleting: (1) check the persona/profile for the preference; (2) check whether
  the agent can even reach it at runtime (is there a get-profile tool? often
  NO — the persona is for the user-simulator, not the agent). If the preference
  is real but the agent can't see it, the bug is **the instruction failed to
  transpose the persona preference**, not the rubric. The correct fix is
  **transpose the preference into `instructions`** (colloquially, like the
  official set: "记得选评分高点的店(4.3分以上)") and KEEP/restore the rubric —
  not delete it. Deleting discards a legitimate, persona-grounded test point.
  Only delete when the persona has no such preference at all.
  - Sub-case — preference exceeds the world: if the persona wants 4.7 but no
    store in the task ≥4.7, transposing won't help (agent can't satisfy it).
    Relax the rubric to the store-set's achievable max and transpose that value.
  - This is how the official benchmark builds it: persona defines the
    preference, instruction transposes it colloquially, rubric uses the value.
    The synth bug is a broken transposition step, fixable in the instruction
    generator — never by editing the evaluator.

## The vitabench-delivery instance

See `references/vitabench-delivery.md` for the concrete bindings: the eval-run
JSON shape, `feasible_tasks.json` structure, the official benchmark path
(`reference/vitabench-benchmark/data/vita/domains/delivery/tasks.json`), the
`task_synthesizer.py` chokepoints (`_normalize_rubrics`,
`_orders_from_operation_plan`, the `_strip_spec_from_note_rubric` /
`_sanitize_required_orders` / `TaskSynthesisError` machinery), and the existing
finding docs under `docs/analysis/`.
