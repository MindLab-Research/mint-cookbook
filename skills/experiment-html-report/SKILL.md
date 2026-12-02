---
name: experiment-html-report
description: |
  Turn an experiment's bookkeeping into a single-file, self-contained HTML
  "alignment page" you can open offline and share — a fast project recap of
  background, contract, current best result, research-line frontier, and what's
  in-progress. Produces HTML rendered from a Markdown source, both written
  incrementally so the agent never stalls on a large write.

  Use when someone wants to "quickly align on" an experiment, asks for an HTML
  report / overview / recap / dashboard of results, or needs a shareable status
  artifact for a stakeholder who won't read the raw repo. This is the
  complement to `paper-experiment-figures`: that skill draws publication vector
  figures; this skill builds a scannable status interface for humans.

  Reads the experiment's own contract files as the source of truth
  (results.tsv, autoresearch_registry.md, eval/metrics.json, README.md) — never
  invents numbers. For a single static curve/bar image, use
  paper-experiment-figures instead.
argument-hint: "<experiment-dir> (e.g. experiments/customer_service)"
---

# Experiment HTML Report

Build a single-file HTML alignment page for one experiment. The reader should,
in under a minute, understand: what the experiment is, how it's measured, the
current best result, what's been tried, and what's still running.

This skill exists because long Markdown is the wrong medium when output needs to
be **scanned, filtered, shared, and acted on** — an HTML interface beats it
there (the "HTML is the new Markdown for agents" argument). But a naive one-shot
HTML write stalls the agent past the output-token cap. So the core discipline is
**skeleton-then-incremental-fill**, borrowed from the `html-report` community
skill and adapted to this repo's bookkeeping contract.

## Non-negotiables

- **Single file, self-contained.** One `.html` with all CSS inline in one
  `<style>` block. No external CSS/JS links, no CDN, no build step — it must
  open offline by double-clicking.
- **Numbers come from artifacts, never from memory.** The source of truth is the
  experiment's own files (see "Data sources"). If a number isn't in an artifact,
  don't print it. Cite the artifact run-id next to headline results.
- **Content is the product, not styling.** One palette, one layout. Don't design;
  fill sections.
- **Truth over polish.** If the registry shows a result was rejected, an attempt
  is in-progress, or a metric is sampling-noisy, the page says so. A pretty page
  that overstates progress is a failure.
- **Markdown source alongside.** Write `<name>.md` first (canonical, editable),
  then render `<name>.html` from it. Both land in the experiment's `docs/`.

## Data sources (read these first, in order)

For experiment dir `E`:

1. `E/README.md` → `## Current results` block: headline recipe, Status line,
   eval config, evidence bundle.
2. `E/results.tsv` → the attempt ledger (checked rows + read-conventions header
   comments — respect them, e.g. "judge_score = 3-eval mean").
3. `E/autoresearch_registry.md` → per-attempt status / result / decision; this is
   where you learn which lines are adopted, rejected, or in-progress.
4. `E/artifacts/runs/<run>/eval/metrics.json` and `run.json` → to verify a
   headline number or pull per-scenario / disc_recall / nll / wall-clock.
5. `E/AGENTS.md` → experiment contract (benchmark anchor, sharp edges).

If two sources disagree (e.g. README says nll 0.16 but run.json says 0.266),
**stop and surface the conflict to the user** — do not silently pick one. A
report built on an un-reconciled number is worse than no report.

## Page sections (the project-recap shape)

Emit these in order; omit a section only if the experiment genuinely lacks it.

0. **Header** — experiment name, one-line what-it-is, "last verified" date.
1. **Background** — one card: the problem, the data, key constraints (PII /
   branch limits / scope boundaries).
2. **Stages / plan & progress** — one row per stage or phase with a status chip
   (maintained / in-progress / rejected / superseded).
3. **Benchmark contract** — base model, primary metric, eval set; one line on
   how scoring works.
4. **Current best result** — big-number cards (headline metric, total gain,
   coverage) + the recipe-frontier table (highlight the adopted row), with the
   artifact run-id.
5. **Research-line frontier** — compact table of the search lines and their
   decisions (adopted / rejected / in-progress), so the reader sees what's been
   ruled out, not just the win.
6. **Risks / lessons / sharp edges** — the must-read caveats for whoever takes
   over (noise bands, gate pitfalls, small-n, PII).
7. **How to run** — the canonical wrapper + clean eval entrypoint + pointer to
   the detailed `docs/overview.md` and `autoresearch_registry.md`.
8. **Footer** — "this is a recap; contract files are authoritative" + date.

## Interactivity (minimal inline JS, allowed)

This repo's convention permits a **small inline `<script>`** for table utility —
the one place HTML genuinely beats Markdown. Allowed:

- click-to-sort table headers (the recipe-frontier and research-line tables)
- a scenario / status filter on the results table
- anchor-nav jump links at the top

Keep it to one short inline script, vanilla JS, no libraries. Everything still
works (just unsorted) with JS disabled. Nothing fetches anything. Do **not** add
charts, scroll-spy, or anything needing a network. For real plotted curves, defer
to `paper-experiment-figures` and embed the exported image as a data URI only if
asked.

## Build workflow (skeleton-then-fill — this is how you avoid stalling)

Writing the whole HTML in one call exceeds the output-token cap and hangs. Don't.

1. **Reconcile data first.** Read the data sources, assemble the real numbers in
   a scratch list, and resolve any conflicts with the user. Do this before
   writing a single tag.
2. **Write the Markdown source** (`E/docs/<name>.md`) — canonical, plain headings
   + tables. This is fast and is what you'll mirror into HTML.
3. **Write the HTML skeleton in ONE `Write`** (target 4–7 KB): `<!DOCTYPE>`,
   `<head>` with the full inline `<style>` + the inline `<script>` for
   sort/filter, a hero header, and exactly N ordered placeholder comments
   `<!-- SECTION-0 -->…<!-- SECTION-7 -->`, then closing tags. The skeleton is
   valid HTML on its own.
4. **Fill one section per `Edit`, one per turn.** Replace `<!-- SECTION-i -->`
   with that section's markup. Cap each `new_string` at ~3 KB; if a section is
   bigger (a long table), split into `<!-- SECTION-i.1 -->` inner placeholders.
   Never batch two sections in one turn — that is the stall path.
5. **Checkpoint after every Edit:** `grep -c '<!-- SECTION-' "$HTML"` must drop by
   exactly 1. If it didn't, stop and inspect before continuing.
6. **Verify:** remaining `SECTION-` count is 0; open the file; spot-check that
   headline numbers match the artifacts you read in step 1.

Recovery: if a run stalled, don't restart — `grep` for remaining `SECTION-`
markers and resume from the lowest index; the skeleton is already valid.

## Output

Report back concisely: the Markdown path, the HTML path, and a one-line
`open <html-path>` command. One sentence on what the headline shows. Don't
re-narrate every section.

See `references/template.html` for the canonical skeleton (style + inline
sort/filter script + section placeholders) and `references/build-checklist.md`
for the per-section fill order and the data-reconciliation checklist.
