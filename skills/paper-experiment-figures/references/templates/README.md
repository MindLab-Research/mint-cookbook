# Template Catalog

This folder is the lightweight normalization layer for the paper-figure skill.

Do not create a new payload shape until you have checked whether one of these templates already matches the task.
Do not start from the template list alone; first decide which result is important enough to deserve the first figure.
All templates here are plain markdown because their job is to tell the skill what to draw and how to normalize the task.

## Design rule

Keep this layer generic and compact.

- good: `figure_single_run_curves`, `figure_comparison`
- bad: exposing many near-duplicate comparison template files when they are really one family with variants

Experiment-specific renderers may still exist, but the template catalog should stay centered on reusable figure families.
Workflow notes and figure-selection checklists do not belong in this folder.
All figure-template filenames should say both the use case and the visual form.

## Classification rule

Classify templates on two axes:

- figure family: what question the figure answers
- visual form: curve, bar, or mix

The filename should encode the figure family, not every inner chart primitive. The template header should say whether the actual visual form is curve, bar, or mix.
Prefer descriptive filenames over short abstract family names.

## Templates

- `figure_single_run_training_eval_curves.md`
  - purpose: drive or adapt a single-run curves renderer
  - use when: one run directory contains train and periodic eval streams
  - family / form: single-run dynamics / curve

- `figure_comparison_bars_or_snapshot.md`
  - purpose: one generic template covering grouped benchmark comparison, task delta bars, and compact comparison snapshots
  - use when: the figure's core job is comparing systems, baselines, categories, or per-task deltas
  - family / form: comparison / bar or mix

## Selection rule

Pick the smallest template that matches the actual data you have.

- only one run directory with train and eval logs: start from `figure_single_run_training_eval_curves.md`
- one run plus baseline table or any comparison-oriented score table: start from `figure_comparison_bars_or_snapshot.md`
- uncertain artifact set: start from `../log-path-first-workflow.md`, then choose one figure template

## First-figure rule

When the user only says "draw the experiment figure from this log path", do this:

1. start from `../log-path-first-workflow.md`
2. identify the likely headline result
3. choose one template for the first figure
4. only ask the user to choose when there are multiple plausible headline stories

## Anti-pattern

Do not jump straight from a run directory into a comparison figure unless the baseline or comparison files are actually present.
