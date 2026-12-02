# Build checklist — experiment-html-report

A per-run checklist for `SKILL.md`'s build workflow. Two phases: reconcile data,
then skeleton-fill. Do not skip phase 1.

## Phase 1 — reconcile data (before writing any tag)

- [ ] Read `E/README.md` `## Current results`: headline recipe, Status, eval config.
- [ ] Read `E/results.tsv`: note the header comment read-conventions (e.g.
      `judge_score = paired-3-eval mean`, `disc_recall = end-of-train`). Carry
      those conventions into the page so a reader can re-derive the numbers.
- [ ] Read `E/autoresearch_registry.md`: list each attempt's
      `status` / `decision`. Mark which lines are **adopted**, **rejected**,
      **superseded**, **in-progress**. The page must reflect rejections and
      pending work, not just the win.
- [ ] For each headline number, open the cited `artifacts/runs/<run>/eval/metrics.json`
      (and `run.json` for nll / wall-clock / overlap) and confirm it.
- [ ] **Conflict gate:** if README / registry / artifact disagree on any number,
      STOP and surface it to the user. Do not pick one silently. (Real example:
      a recipe's `train_mean_nll` was logged as 0.16 in docs but 0.266 in
      run.json — the whole "not overfit, push more epochs" claim hinged on it.)
- [ ] Assemble a scratch list of final, reconciled numbers + their artifact ids.

## Phase 2 — skeleton-then-fill

- [ ] Write `E/docs/<name>.md` (canonical Markdown source) from the scratch list.
- [ ] Copy `references/template.html` → `E/docs/<name>.html`; set `<title>`.
      One `Write`. Confirm it's valid (8 `SECTION-` markers present).
- [ ] Fill sections **one Edit per turn**, in order 0→7. Each `new_string` ≤ ~3 KB.
      Split a long table into `<!-- SECTION-i.1 -->` inner placeholders if needed.
- [ ] After each Edit: `grep -c '<!-- SECTION-' "$HTML"` dropped by exactly 1.
- [ ] Final: `SECTION-` count is 0; open the file; spot-check headline numbers
      against the phase-1 scratch list.

## Section content map (0→7)

| # | Section | Pull from |
|---|---------|-----------|
| 0 | Header (name, one-liner, date) | README intro |
| 1 | Background (problem, data, constraints/PII) | README + AGENTS.md scope |
| 2 | Stages / phases + status chips | registry decisions + README stages |
| 3 | Benchmark contract (base, metric, eval set) | README benchmark contract |
| 4 | Current best: big-number cards + frontier table (highlight adopted, cite run-id) | results.tsv + README current results |
| 5 | Research-line frontier table (adopted/rejected/in-progress) | autoresearch_registry.md |
| 6 | Risks / lessons / sharp edges | AGENTS.md sharp edges + registry caveats |
| 7 | How to run + pointers (overview.md, registry) | README quickstart |

## Table interactivity wiring (reference)

- Make the frontier / research-line `<th>` sortable: add `data-sort="num"` to
  numeric columns, `data-sort="text"` to text columns.
- To add a filter box above a table: give the `<table id="...">` and add
  `<input data-filter="<that-id>" placeholder="筛选…">`.
- The inline script in the template wires both automatically on load. No other
  JS, no libraries, no network calls.

## Chip vocabulary (keep consistent)

| Chip class | Meaning |
|-----------|---------|
| `good` | adopted / maintained / passing |
| `warn` | caveat / reworked / needs attention |
| `bad` | rejected / regression |
| `live` | in-progress / pending result |
| (none) | neutral baseline / informational |
