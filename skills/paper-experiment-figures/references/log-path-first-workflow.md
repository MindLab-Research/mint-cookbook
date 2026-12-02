# Log Path First Workflow

Use this note when the user gives you a run directory, artifact path, or log path instead of an existing figure or clean result table.

The goal is to avoid two failure modes:

- inventing a comparison chart before checking what the artifacts actually support
- over-analyzing the run so long that no useful first figure gets produced

## 1. Inventory before chart choice

Check which of these files really exist:

- `run.json`
- `train/metrics.jsonl`
- `eval/periodic.jsonl`
- `eval/metrics.json`
- `train/checkpoints.jsonl`
- task-level predictions or per-task metrics
- any benchmark summary table provided separately by the user

Write down the real artifact set before deciding on a figure.

## 2. Decide the figure mode

Before expanding into multiple figures, rank candidate outputs by likely user value.

Default priority:

1. the metric the paper would most likely headline
2. the curve that explains whether that metric improved during training
3. one compact supporting view if it changes interpretation

### A. Single-run dynamics

Use when one run directory gives you a train stream and a periodic eval stream.

Typical signals:

- `train/metrics.jsonl`
- `eval/periodic.jsonl`
- `train/checkpoints.jsonl`

Best output:

- train loss curve
- eval-over-training curve
- or a 1x2 combined figure when both belong to the same reading story

Default recommendation:

- if `eval/periodic.jsonl` contains the benchmark metric the user cares about, lead with the eval curve
- if eval is sparse or absent, lead with train loss only

Start from:

- this workflow note
- `templates/figure_single_run_training_eval_curves.md`

Current renderer example:

- `scripts/plot_training_eval_curves.py`

### B. Single-run eval snapshot

Use when the run has meaningful final metrics but not a useful train-time story.

Typical signals:

- `eval/metrics.json`
- benchmark summary rows

Best output:

- ranking bars
- one grouped comparison panel
- one appendix-style supporting chart

Default recommendation:

- use this when the run has a clear final score table but not a rich optimization story

Start from:

- this workflow note
- `templates/figure_comparison_bars_or_snapshot.md`

### C. Comparison snapshot

Use when the user wants a current run against named baselines or paper numbers.

Required signals:

- current run aggregate metrics
- baseline aggregate metrics
- if showing task deltas: baseline per-task numbers too

Best output:

- compact comparison snapshot
- grouped bars plus delta bars

Default recommendation:

- only use this as the first figure when the necessary baseline files already exist

Start from:

- this workflow note
- `templates/figure_comparison_bars_or_snapshot.md`

Current renderer example:

- `scripts/plot_lawbench_qwen3_4b_comparison_snapshot.py`

Keep the renderer name and output basename specific to the benchmark family and model variant. Once a snapshot has both paper baselines and local checked runs, a generic renderer name becomes ambiguous and is harder to reuse safely.

## 3. Missing-data gate

If the user asks for a comparison but you only have one run directory:

- do not invent baselines
- do not infer paper numbers from bar heights unless the task is explicitly chart-redrawing from a screenshot
- say exactly what is missing:
  - baseline summary table
  - per-task baseline scores
  - benchmark family mapping

If the comparison is unsupported but the run still has usable curves, switch to the strongest single-run figure and say why.

## 4. User confirmation rule

Ask the user only when the artifact set supports multiple genuinely plausible headline figures and the choice changes the figure family.

Examples:

- one run has multiple benchmark slices with different stories
- one run has both a clean train-loss story and a benchmark-over-training story, but the user did not say which matters more
- one run plus extra baseline tables could support either a compact comparison snapshot or a simpler leaderboard figure

When asking, recommend one path first and mention only one or two alternatives.

## 5. Output convention

- if the figure is derived from one run directory, default to `<run_dir>/figures/`
- if it is a cross-run or cross-project bundle, use the user-specified output directory
- export both SVG and PNG

## 6. Intermediate normalization

Before plotting, normalize the request into one explicit template instance.

That instance can be:

- a chart-specific markdown payload brief with an embedded JSON example
- or direct CLI arguments when the renderer already has a stable command shape

What matters is that you choose one path and stick to it. Do not let the workflow drift between ad hoc partial payloads.
If you need to record the decision process itself, keep it in working notes or `LOG.md`, not in `references/templates/`.
