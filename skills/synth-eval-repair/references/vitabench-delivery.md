# Instance binding: vitabench-synth (delivery)

Concrete anchors for applying the `synth-eval-repair` methodology to the
`experiments/vitabench/data/vitabench-synth` pipeline. Paths are
relative to that experiment dir unless noted.

## Ground truth (official benchmark)

- Official delivery tasks: `reference/vitabench-benchmark/data/vita/domains/delivery/tasks.json` (100 tasks).
- Official tools (immutable, defines real evaluator/runtime behavior):
  `reference/vitabench-benchmark/src/vita/domains/delivery/tools.py`
  - `search_delivery_orders(user_id, status="unpaid")` — default + **exact single
    status match**; an agent must actively query other statuses to find a
    paid/processed order. Official cancel tasks seed mostly `paid`/`processed`
    and give no order_id in instructions/history → "query by status" is expected
    agent ability, not a bug.
  - `cancel_delivery_order` — cancels any non-cancelled status.
- Evaluator (immutable): `reference/vitabench/src/vita/evaluator/`. Its prompt
  claims a "功能等效原则" for note rubrics but it **matches literally** in
  practice — adapt data to literal matching.

## Eval run + data shapes

- Eval run JSON: `data/v5_skeleton/eval_runs/teacher_*.json`
  → `simulations[].reward_info`: `reward` (binary 0/1), `nl_rubrics[].{nl_rubric,met,justification}`,
    `reward_breakdown.NL_ASSERTION`, `window_evaluations[].system_prompt`.
  → `simulations[].messages` (trace), `termination_reason` (`agent_stop` / `max_steps`).
- Task set: `data/v5_skeleton/eval_input/feasible_tasks.json` (list of tasks).
  Task: `id, sub_type, task_category, instructions, user_goal{operations,...},
  environment{stores,orders,...}, evaluation_criteria{overall_rubrics,
  expected_states[].{required_orders, state_rubrics}}`.
- Reward=0 subset (cleaned target): `data/v5_skeleton/eval_input/reward0_tasks.json`.

## Synthesis pipeline chokepoints (`delivery_synth/`)

- `task_synthesizer.py`
  - `build_delivery_task` (single-order) and `_build_delivery_task_from_blueprint`
    (multi-order) — the two task-build paths.
  - `_normalize_rubrics(rubrics, fallback)` — **the rubric chokepoint** both
    paths flow through. Now: `fallback=None` → returns None on empty (no
    fabrication). Applies `_drop_spec_restate_note_rubrics`.
  - `_orders_from_operation_plan(...)` — materializes `required_orders`; returns
    via `_sanitize_required_orders(orders, service_db, reorder_order_ids)`.
  - Two rubric-gen prompts carry the "备注禁止复述可选规格" prohibition.

### Deterministic fixes already installed

- `_SELECTABLE_SPEC_WORDS` + `_strip_spec_from_note_rubric` +
  `_drop_spec_restate_note_rubrics`: strip selectable specs (spice/temp/sugar/
  noodle/size) from note rubrics. Prefix-miss → `_strip_spec_words_inline`
  (boundary-aware, never deletes whole rubric). Official 34 note rubrics: 0
  touched.
- `_NOTE_META_PATTERNS` + `_sanitize_order_note`: clear notes that are actually
  blueprint/task-spec text (≥2 meta words). Overlapping patterns removed to
  avoid false-clearing "30分钟内送达".
- `_product_key` + `_sanitize_required_orders`: reorder-must-differ; swaps a
  duplicated reorder to a different product/store, **scoped to
  `reorder_order_ids`** (true reorders only, not modify-derived).
- `TaskSynthesisError`: raised when rubric/instruction is missing → worker in
  `pipeline.py` catches it as a skip (no-fallback). pipeline.py imports it and
  counts it in `skipped`.
- `_filter_pure_cancel_rubrics`: for pure-cancel tasks (all `required_orders`
  cancelled), drop cancel-reason rubrics and content-of-cancelled-order rubrics
  (address/time/score/category/budget). Official has **0 pure-cancel tasks** and
  **0 cancel-reason / 0 cancelled-order-content rubrics** — these are synth-only
  and unobservable/misplaced. Wired before the rubric-count gate in the blueprint
  path; pure-cancel min-rubric floor lowered to 1 (cancel tasks legitimately have
  few rubrics). Fixed batch-01 0022/0023/0024/0025/0026.
- `_repair_self_violating_time_rubrics`: parse each time rubric ("X分钟内" + "X点Y分
  之前/X点半之前") and, if the matched expected order's delivery_time violates it,
  pull delivery_time inside the deadline (1-min margin) so the gold answer is
  self-consistent — keeps the time rubric (preserves the intent) instead of
  deleting it. Wired after the rubric gate in the blueprint path. Idempotent
  (no-op when already satisfied). Fixed batch-02 0033/0035.

## Finding docs (the running ledger)

Under `docs/analysis/`:

- `note-rubric-spec-restate-finding.md` — spec-restate note rubric bug (fixed).
  §10 = connected-impact ledger (which reward=0 tasks touched; only 0001 flips
  to 1; others stay 0 for other reasons).
- `expected-order-malformation-finding.md` — note-meta-fill + copy-old-order +
  internally-inconsistent (fixed; §7 has code changes + subagent review table +
  known limitations).
- `batch-01.md` — per-case analysis of reward=0 tasks 0001–0026.
- `batch-02.md` — per-case analysis of reward=0 tasks 0028–0042.

## Known limitations carried forward

- Store-swap on reorder does not re-check the new store's score/category/time
  rubrics (affects 0004/0013 — already multi-cause reward=0).
- Multi-product reorder swap collapses to single product (no real trigger in
  current data).
- `_fallback_goal_from_catalog` / `_fallback_operation_plan` still exist deeper
  in the goal/operation selection; the top-level rubric+instruction gates now
  hard-reject, but a future pass could push no-fallback deeper if dirty goals
  surface.

## Quick re-bind checklist for another synth pipeline

1. Find the eval-run JSON and the per-task rubric/met structure.
2. Find the official benchmark task file for the same domain.
3. Find the single rubric chokepoint and the order/expected-state materializer.
4. Find the worker loop's skip mechanism (for hard-reject).
5. Reuse the deterministic-fix + subagent-review + ledger loop.
