# Figure: Comparison Bars or Snapshot

Figure family: comparison
Visual form: bar or mix

Use this template for any figure whose core job is comparing systems, baselines, benchmark categories, or per-task deltas.

This file intentionally merges several closely related comparison patterns so the skill does not have to choose between near-duplicate template files before it has even chosen the chart.

## First decision

Pick the smallest comparison variant that answers the question:

- grouped benchmark comparison
- task delta bars
- compact comparison snapshot

Variant visual forms:

- grouped benchmark comparison: bar
- task delta bars: bar
- compact comparison snapshot: mix

Do not default to the largest multi-panel figure when a smaller comparison will answer the question faster.

## Variant A: Grouped benchmark comparison

Use when:

- you have a compact system-by-category table
- pairwise comparison across categories matters
- the result is not really a trend over training

Required fields:

- title
- optional subtitle
- optional footnote
- category order
- one or more series
- y-axis label

Example payload:

```json
{
  "title": "",
  "subtitle": "",
  "footnote": "",
  "categories": ["Category A", "Category B", "Category C"],
  "series": [
    {
      "label": "This run",
      "values": [0.0, 0.0, 0.0],
      "color": "#29FD2E",
      "highlight": true
    },
    {
      "label": "Baseline A",
      "values": [0.0, 0.0, 0.0],
      "color": "#6B7280"
    }
  ],
  "y_label": "Score"
}
```

## Variant B: Task delta bars

Use when:

- task-level scores exist
- one named baseline is the comparison target
- direction of gain or loss matters more than absolute scores

Required fields:

- title
- optional subtitle
- optional footnote
- baseline name
- x-axis label
- ordered task groups
- delta value for every task

Example payload:

```json
{
  "title": "",
  "subtitle": "",
  "footnote": "",
  "baseline": "Baseline A",
  "x_label": "This run - Baseline A",
  "task_groups": [
    {
      "name": "Group A",
      "task_ids": ["1", "2"]
    },
    {
      "name": "Group B",
      "task_ids": ["3", "4"]
    }
  ],
  "values": {
    "1": 0.0,
    "2": 0.0,
    "3": 0.0,
    "4": 0.0
  }
}
```

## Variant C: Compact comparison snapshot

Use when one figure needs to answer all of these at once:

- where the current run sits overall
- whether the gain is broad or concentrated in one category
- which tasks improved and which regressed against named baselines

Strong default layout:

- panel A: horizontal ranking bars
- panel B: grouped comparison bars over 3 to 6 macro categories
- panel C: delta vs headline baseline, zero-centered diverging bars
- panel D: delta vs secondary baseline, same task order as panel C

Text rules:

- preserve the source title if it has one
- default to no subtitle and no footer if the source chart does not use them
- do not add process narration to fill empty space
- if provenance or caveats matter, move them to the surrounding markdown, caption, or README instead of printing them inside the chart
- keep panel titles literal and short

Required structured sections:

- title
- optional subtitle
- optional footnote
- overall ranking rows
- macro categories and series
- ordered task groups
- one or more delta panels with full task coverage

Example payload:

```json
{
  "title": "Benchmark comparison",
  "subtitle": "",
  "footnote": "",
  "overall_ranking": [
    {"label": "Baseline A", "value": 0.0},
    {"label": "This run", "value": 0.0, "highlight": true},
    {"label": "Baseline B", "value": 0.0}
  ],
  "macro_groups": {
    "categories": ["AVG", "Group 1", "Group 2", "Group 3"],
    "series": [
      {
        "label": "This run",
        "values": [0.0, 0.0, 0.0, 0.0],
        "color": "#29FD2E",
        "highlight": true
      },
      {
        "label": "Baseline A",
        "values": [0.0, 0.0, 0.0, 0.0],
        "color": "#11807F"
      },
      {
        "label": "Baseline B",
        "values": [0.0, 0.0, 0.0, 0.0],
        "color": "#6B7280"
      }
    ]
  },
  "task_groups": [
    {"name": "Group 1", "task_ids": ["1", "2"]},
    {"name": "Group 2", "task_ids": ["3", "4"]},
    {"name": "Group 3", "task_ids": ["5", "6"]}
  ],
  "delta_panels": [
    {
      "baseline": "Baseline A",
      "values": {
        "1": 0.0,
        "2": 0.0,
        "3": 0.0,
        "4": 0.0,
        "5": 0.0,
        "6": 0.0
      }
    },
    {
      "baseline": "Baseline B",
      "values": {
        "1": 0.0,
        "2": 0.0,
        "3": 0.0,
        "4": 0.0,
        "5": 0.0,
        "6": 0.0
      }
    }
  ]
}
```
