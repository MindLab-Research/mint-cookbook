---
name: paper-experiment-figures
description: Create publication-ready experiment figures for top-tier conference and journal papers. Use when Codex needs to draw or redraw training curves, evaluation curves, benchmark comparisons, ablation bars, task breakdowns, delta plots, or compact multi-panel figures from experiment artifacts, JSONL logs, CSV tables, or paper result tables. Prefer this skill when the figure must balance paper-grade rigor, clean statistical semantics, vector export, and fast visual scanning.
---

# Paper Experiment Figures

Use this skill to turn experiment outputs into figures that read like strong ML systems paper figures rather than dashboard screenshots or research-blog sketches.

Blend two strengths:

- editorial clarity: one clear takeaway per figure, strong hierarchy, high scan speed
- paper rigor: faithful metric semantics, disciplined axes, compact layouts, vector export, no decorative ambiguity
- editorial research style: modern, technical, high-contrast visuals that feel like a forward-looking lab blog without slipping into loose infographic aesthetics

Do not add decorative elements that do not improve comprehension.
When redrawing an existing chart, preserve decorative cues that are already part of the source unless they obstruct comprehension.

## Default fast path

When the user gives you a log path or run directory and says "draw the experiment figure" without specifying a chart:

1. inspect the run artifacts quickly
2. decide which result is most likely the headline result
3. draw the strongest first figure fast instead of expanding into a long planning phase
4. only ask the user a short confirmation question when there are genuinely multiple plausible headline figures

Default result priority:

- headline benchmark-over-training curve from `eval/periodic.jsonl`
- matching train-loss curve from `train/metrics.jsonl`
- final benchmark snapshot from `eval/metrics.json`
- task breakdown or delta panels only when task-level scores are actually present

If both a benchmark curve and a train-loss curve exist, a strong default is:

- first figure: benchmark curve if it is the headline claim
- second figure: train loss or a 1x2 train-plus-eval figure if the optimization story matters

Read `references/figure-recipes.md` when choosing a figure family or layout. Read `references/artifact-mapping.md` when the source data comes from experiment logs rather than a clean result table. Read `references/log-path-first-workflow.md` when the request starts from a run directory or artifact path rather than from an existing chart. Read `references/templates/README.md` before creating a new payload or ad hoc format. For any figure whose core job is comparing systems, baselines, categories, or per-task deltas, use the generic template note `references/templates/figure_comparison_bars_or_snapshot.md`.

## Workflow

0. If the request starts from a run directory, inventory the artifacts first.
   - Check what actually exists: `run.json`, `train/metrics.jsonl`, `eval/periodic.jsonl`, `eval/metrics.json`, `train/checkpoints.jsonl`, task-level metrics, and any benchmark summary files.
   - Do not commit to a figure family until you know which signals are really present.
   - Normalize the request into one chosen template or one explicit missing-data report.
   - Rank the candidate figures by user value, not by how many plots you could theoretically draw.

1. State the figure question first.
   - Decide what single claim the figure must support.
   - If the figure is trying to prove two different things, split it.

2. Identify the source of truth.
   - Use the artifact or table with the cleanest semantics.
   - Prefer benchmark-only logs for headline eval curves and step logs for optimization curves.
   - Do not mix sparse eval metrics into dense train curves unless the merge semantics are explicit and useful.

3. Choose the simplest figure family that answers the question.
   - training dynamics: line chart
   - benchmark comparison: grouped bars or horizontal ranking bars
   - delta vs baseline: sorted diverging bars
   - many related views: 2x1 or 2x2 multi-panel, not a dashboard wall
   - when optimization and benchmark curves do not need to be read together, split them into separate figures instead of forcing a combined panel
   - when possible, start from an existing template in `references/templates/` instead of inventing a new payload shape

4. Assign semantic roles before colors.
   - main method or main run: one highlight color
   - baselines or context runs: neutral gray or quieter distinction colors
   - reference lines, checkpoints, or confidence bands: secondary styling only
   - use highlight and distinction colors by meaning, not by arbitrary series order
   - do not color by arbitrary order

5. Build the layout around readability.
   - leave real space for title, subtitle, legend, and annotations
   - avoid axis label collisions and clipped tick text
   - keep legends small; prefer direct labels when there are few lines
   - use panel labels only when the figure is truly multi-panel paper content
   - in a single-metric single-panel export, do not repeat the same experiment or metric phrase as both the figure title and an inner panel title
   - shorten, wrap, or move long identifiers rather than shrinking text until crowded
   - when redrawing an existing chart, preserve whether the source has a title, data labels, and legend; do not invent them just to fill space
   - do not add process narration or provenance filler into figure subtitles or footers; avoid lines like "provided by user", "directional comparison", "one-shot", or run provenance unless that text is required to interpret the chart itself

6. Export like a paper figure.
   - export SVG and PNG by default
   - keep SVG as the source-quality artifact for paper assembly
   - verify the PNG at normal viewing size for overlap, crowding, and line visibility
   - when the figure is derived from one specific artifact run, prefer storing the exports under that run's local figure directory unless the user asks for a shared output location

7. Stop cleanly when the artifacts do not support the requested comparison.
   - if the user asks for a paper comparison snapshot but only one run directory exists, do not invent baselines
   - if the task needs per-task deltas or baseline macro scores and those numbers are missing, say exactly which file or table is still needed
   - when a reduced figure is still useful, offer the strongest run-supported figure instead of hallucinating the full comparison

8. Ask only when the ambiguity is real.
   - if one figure is clearly the best default, draw it
   - if there are two or three plausible headline figures, ask one short user-facing question that names the recommended choice first
   - do not dump a long menu of chart types onto the user

## Figure selection rules

- Use line charts for optimization and evaluation over steps, epochs, tokens, or samples.
- Use grouped bars only when the category count is small and pairwise comparison matters.
- Use horizontal bars for rankings or leaderboard-style snapshots.
- Use sorted delta bars for per-task gains or losses against a baseline.
- Avoid heatmaps when a reader needs to answer a fast comparison question.
- Avoid radar charts unless the user explicitly asks for them.
- Avoid mixing metrics with different scales on one axis unless the transformation is obvious.

## Style system

Visual posture:

- default to a data-first editorial research style, not a rigid academic-paper look
- prioritize direct information transmission over stylistic novelty
- do not add new decorative elements
- when restyling an existing chart, preserve the source data, categories, layout logic, label presence, and any non-disruptive decorative cues

Themes:

- default theme: pure white `#FFFFFF` or warm off-white `#F8F9FA` background, soft off-black `#222222` text, dark-gray axes, and faint gray gridlines `#EAEAEA`
- do not use default Matplotlib/Tableau palettes, neon hues, rainbow colormaps, gradients, 3D effects, or heavy shadows
- optional dark theme: black background, white text, white axes, subtle gray grid; use it only when the surrounding asset or user request is dark

Typography and chart grammar:

- prefer Inter, then Helvetica, Arial, sans-serif
- keep default proportional numerals; do not force monospaced or tabular digits unless the surrounding style already does
- preserve an existing chart title if present; do not invent a title when the source chart has none
- preserve the presence or absence of data labels and legends from the source chart when redrawing
- preserve the presence or absence of subtitles and footnotes from the source chart when redrawing
- prefer a top horizontal legend when a legend is needed and space allows
- use thin lines, small markers, very thin but visible axes, and subtle low-opacity grids
- use small corner radii and even spacing for bars
- for grouped bars or dense category clusters, use structural whitespace with visibly larger between-group gaps instead of equal bar spacing everywhere
- keep generous whitespace and avoid crowding text to save space

Good defaults:

- core focus color: `#1F4BFF`; in low-color figures, use this first for the primary method or main claim
- muted family hues: `#5B6C8F`, `#6F7D3C`, `#7A627A`
- within-family luminance pairs: `#A9B7D0 -> #5B6C8F`, `#C2C99E -> #6F7D3C`, `#C8B6CC -> #7A627A`
- quiet support colors: `#6B7280`, `#9CA3AF`, `#D1D5DB`
- annotation overlays: prefer transparent hatching over new solid colors, for example thin diagonal hatch with `linewidth=0.5`
- grouped-bar spacing baseline: start from within-group gap around `0.15 * bar_width` and between-group gap around `0.8 * bar_width`, then adjust to the actual semantic grouping

Use the darkest or highest-contrast hue for the key claim, not for decoration.
Use desaturated grays for baselines, muted family hues for category separation, and luminance shifts within one hue family for progression. Do not introduce extra solid colors when hatching or whitespace can encode the distinction more cleanly.

## Chart semantics

- Do not invent uncertainty bands when there are not multiple runs or real variance estimates.
- Do not smooth away unstable behavior unless the user explicitly asks for smoothing and the raw line remains inspectable.
- Do not crop the x-axis to hide warmup or collapse.
- If a figure highlights a best checkpoint, mark it clearly and state the criterion.
- If baseline metrics come from a different dataset slice or evaluation protocol, say so in the subtitle or caption.

## Multi-panel rules

- Use a multi-panel layout only when panels share a common reading story.
- Keep shared x-axis or shared legend when possible.
- Keep each panel on one metric family.
- Do not default to a combined training-plus-benchmark panel when the two plots will be read and cited separately.
- For training-curve figures, a strong default is:
  - left panel: optimization curve
  - right panel: benchmark curve
- For comparing two experiments of the same algorithm, a strong default is:
  - one row per experiment
  - one column per metric family

## Validation checklist

- Is the figure answering one clear question?
- Is the chosen chart type the shortest path to that answer?
- Are title, subtitle, legend, and annotations separated cleanly?
- If the title is long, did you move extra detail into the subtitle or caption instead of forcing overlap?
- If a top legend competed with the title block, did you move it inside the axes or to a corner?
- Are the metric semantics faithful to the artifact source?
- Does the exported PNG still read cleanly at normal size?
- Would the figure remain understandable in grayscale or for a colorblind reader?

## Output expectations

- Prefer one strong figure over a dense dashboard.
- Preserve source data, category order, and label semantics exactly.
- When redrawing from an existing chart, preserve the presence of titles, legends, and data labels, and keep existing decorative cues unless they harm readability.
- Prefer authored figure text over tool/process narration; if provenance matters, move it to surrounding markdown or caption text instead of the chart canvas.
- Export SVG and PNG when practical.
- Keep code reusable across runs of the same algorithm family.
- Reuse the template catalog before inventing a new payload contract.

## Recent figure lessons

- When a benchmark family has more than one plausible renderer, name the renderer and the basename after the exact family and model variant instead of a generic label. `plot_lawbench_qwen3_4b_comparison_snapshot.py` is easier to reason about than a shared `plot_lawbench_comparison_snapshot.py` once the snapshot is no longer model-agnostic.
- Keep role labels short and stable in comparison snapshots. The cleanest current pattern is `Base`, `SFT`, and `SFT-AR` for the local runs, with the surrounding caption or README carrying the full checkpoint provenance.
- Do not let a comparison snapshot blur into a search-history figure. If the figure story is "who is best now," keep the snapshot separate from the autoresearch trajectory.
- For autoresearch or other lineage plots, encode decision state in the glyph semantics, not just in the x-axis order. Use one color family for kept proxy runs, a quieter family for discarded runs, and a distinct color for full-eval confirmations so the reader can see search progress without rereading the table.
- If a figure contains both paper baselines and local checked results, make the source distinction explicit in the legend or caption. The figure should say which values come from the paper and which come from local confirmed runs without requiring the reader to infer it from color alone.
