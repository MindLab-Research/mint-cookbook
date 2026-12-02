---
name: autoresearch-protocol
description: |
  Run and bookkeep a per-experiment autoresearch line: the controlled,
  one-factor-at-a-time search that moves an experiment's primary metric, and the
  tracked evidence trail that makes each step reproducible and comparable.

  Use when starting, resuming, or auditing an experiment's autoresearch line —
  when you need to know which knob to sweep next, how to record a kept result,
  when an experiment should graduate from a flat `results.tsv` to a full
  `autoresearch_registry.md`, or how to wire priors (paper-sourced or repo-grounded) into the search.

  Core behavior: read the experiment's frozen contract first, sweep one lever at
  a time against a fixed recipe, select by the experiment's primary metric, and
  record each meaningful comparison point in the experiment's own bookkeeping
  (`results.tsv` / `autoresearch.md` / `autoresearch_registry.md`) before moving
  on. Hard rules live in `AGENTS.md`; this skill is the how-to that applies them.
---

# Autoresearch Protocol

`autoresearch` is how an experiment improves its primary metric **after** the
eval path is stable: a numbered, one-variable-at-a-time search whose every kept
step is recorded so the frontier stays reproducible and comparable.

Each experiment owns its own line. This skill defines the shared shape of that
line — the asset contract, the `autoresearch.md` section template, the search
loop, and how to feed in priors (paper-sourced or repo-grounded) — without re-deciding the hard rules
that already live in `AGENTS.md`.

## When this skill applies

- Starting an experiment's autoresearch line (the eval baseline already runs)
- Picking the next lever to sweep, or queuing explorable directions
- Recording a kept result across `results.tsv` / `autoresearch.md` / `autoresearch_registry.md`
- Deciding whether an experiment should graduate from a flat ledger to a full registry
- Auditing or resuming a search line someone else (or an earlier you) left

Do not use this skill for:

- Creating a new experiment or its eval baseline — use `$new-experiment`
- Adding research-grade logging/resume infrastructure — use `$new-experiment-plus`
- One-off debugging of a single run with no intent to record a comparison point
- MinT SDK call signatures or training-loop API questions — use `$mint-api`

## Source of truth: AGENTS.md owns the hard rules

This skill does not restate or override repo policy. Before changing any
bookkeeping, re-read these `AGENTS.md` rules (Data and reporting contract +
Docs and task-package contract) and treat them as authoritative:

- `results.tsv` lives at `experiments/<name>/results.tsv`, not under `artifacts/`.
- `artifacts/research/` holds run-by-run notes, probes, and investigations.
- One analyzed result's bookkeeping lands in **one change set** (fold follow-ups
  into the result commit).
- Record each meaningful version's metrics + artifact paths before moving on.
- If a change/hypothesis/version is motivated by a paper, record the paper title
  in the tracked bookkeeping.
- Report autoresearch progress in chat with a compact comparison table of the
  valuable versions (baseline, current best, frontier-movers).
- After closing an iteration series, run a docs sync pass (README, local
  AGENTS.md, autoresearch.md, registry, results.tsv, figures, maintained.json).

If a rule here ever seems to conflict with `AGENTS.md`, `AGENTS.md` wins.

## The asset contract

An autoresearch line is carried by up to five assets. The first two are
mandatory once a line exists; the rest are added by size, not by default.

| Asset | Role | When required |
|-------|------|---------------|
| `autoresearch.sh` | thin wrapper around `uv run train.py ...`; pins the current canonical recipe | every experiment with a line |
| `autoresearch.md` | the search **protocol**: objective, current recipe, signals, mutable vs frozen surface, recovery, stopping | every experiment with a line |
| `results.tsv` | flat **attempt ledger** at the experiment root, one row per analyzed version | once you have ≥ ~3 comparable kept versions |
| `autoresearch_registry.md` | structured **attempt index** (per-version schema) | once the line is long/branchy enough that `results.tsv` rows lose their why |
| `artifacts/research/*.md` | run-by-run notes, probes, audits (gitignored or local) | whenever a result needs more than one ledger row to explain |

Current repo state (do not "fix" by backfilling — graduate an experiment only
when its line actually warrants it):

- full line (`results.tsv` + registry): `customer_service`, `lawbench`, `opsd-aime`
- ledger only (`results.tsv`): `vitabench`
- wrapper + protocol only (`autoresearch.sh` + `autoresearch.md`): `chat-dpo`, `dapo-aime`, `fingpt`

### Graduation rule

Start every line with `autoresearch.sh` + `autoresearch.md` only. Add
`results.tsv` when you have at least a baseline plus a couple of comparable kept
versions worth tabulating. Add `autoresearch_registry.md` only when a flat
`results.tsv` row can no longer carry the *why / hypothesis / decision* of a
version — i.e. the line has branched into families or accumulated enough
attempts that the rationale, not just the number, needs a tracked home. Adding a
registry to a three-row line is overhead; withholding one from a 40-row branchy
line loses the reasoning. Match the asset to the line.

### Division of labour (no duplication)

- `autoresearch.md` owns the **protocol and the frozen/mutable boundary**, not the diary.
- `autoresearch_registry.md` owns the **attempt index** (one entry per version), not the protocol.
- `results.tsv` owns the **comparable numbers** (the ledger row), not the prose.
- `artifacts/research/` owns the **process evidence** (probes, audits, dead ends).
- Keep run-by-run search *state* in `artifacts/` or another documented local path; tracked docs hold contract + promotion rules only (`AGENTS.md`).

## `autoresearch.md` section template

Every experiment's `autoresearch.md` already shares a common spine. Keep these
sections, in this order; they are the maximal common subset across the repo's
lines:

```text
# Autoresearch: <experiment>

## Objective            # the primary metric to move, on which frozen eval set
## Current wrapper      # what autoresearch.sh pins now: base model, data, recipe, eval config
## Search signals       # primary signal + secondary diagnostics to read each run
## Mutable surface      # what a search is allowed to change
## Frozen contract      # what a search must NOT change (benchmark meaning, split, metric)
## Recovery and confirmation   # resume rule + the clean --eval-only confirmation entrypoint
## Run budget and stopping     # when to stop searching a lever
```

Add these richer sections once the line warrants a registry (see graduation
rule); `lawbench`, `opsd-aime`, and `customer_service` show the shape:

```text
## Contract             # version namespace + the fixed training contract
## Search strategy      # constraints, the search loop, axis-specific guidance
## Explorable directions / Priority queue   # what to try next, prioritized
## Ledger schema        # the results.tsv column contract for this experiment
## Evidence and bookkeeping   # which file owns what (mirror the division-of-labour list)
```

The **Frozen contract** section is the most important one to get right: it is
what stops a search from silently redefining the benchmark and making scores
non-comparable (e.g. `customer_service` freezes the judge prompt + split so
`eval_judge_score` stays comparable across versions; a judge-contract change
retires all prior scores).

## The search loop

One pass of an autoresearch line, after the eval baseline is stable:

1. **Read the frozen contract first.** Open `autoresearch.md`; confirm what the
   primary metric means and what must not move. Never start a sweep before this.
2. **Pick one lever.** Choose a single knob to vary (learning rate, epochs,
   rank, data mix, …). One factor at a time — never confound two.
3. **Look up the prior.** Before sweeping blind, check whether a prior
   table exists for this lever (`references/`); start the sweep near the prior,
   not at an arbitrary grid. A prior narrows the grid; it does not replace the
   run.
4. **Sweep against a fixed recipe.** Hold every other knob at the current
   canonical recipe. Run the variants through `autoresearch.sh` with CLI
   overrides, distinct `--log-path` per variant.
5. **Select by the primary metric.** Rank variants by the experiment's primary
   signal, not by a proxy. Honor the within-recipe caveat below.
6. **Record the kept point.** Append the `results.tsv` row (and registry entry,
   if the line has one), with metrics + artifact paths + the why. Per
   `AGENTS.md`, this lands in one change set.
7. **Report + decide.** Put a compact comparison table in chat (baseline,
   current best, this variant). Keep, revert, or queue the next lever.
8. **Prior vs reality is a finding.** If the swept optimum contradicts the
   prior on *your* task, that disagreement is a result worth
   recording, not an error to hide. The benchmark is the arbiter, not the prior.

### The within-recipe comparability caveat

Selection by validation loss / NLL is sound **only within a fixed (model,
dataset, recipe) cell**. Do not rank across model families by loss, and do not
compare metric values across a frozen-contract change (judge prompt, split,
metric definition). When the contract changes, prior scores are retired, not
re-baselined — `customer_service`'s v3→v9 judge change is the worked example.

## Priors

This skill is **training-paradigm-agnostic**: the asset contract, search loop,
and within-recipe caveat apply to SFT, RL (GRPO/OPSD), DPO, and data-synthesis
lines alike. What differs per paradigm is *which levers exist and where they
start* — that lives in `references/` as one prior table per topic, used to seed
step 3 of the loop. Each is a markdown file named `<topic>-priors-<source>.md`.

- `references/sft-priors-baseten.md` — SFT hyperparameter defaults (learning
  rate, batch, LoRA rank/α, epochs, optimizer, loss-as-predictor) from Baseten's
  *Post-Training Science for Supervised Fine-Tuning*, with each prior's
  uncertainty, its tested scope, and how it lines up against this repo's current
  recipes.
- `references/rl-priors-repo.md` — RL (GRPO / OPSD) defaults distilled from this
  repo's own checked lines (`dapo-aime`, `opsd-aime`) plus `$mint-api`: LR,
  rank band, group_size / groups_per_batch, train vs eval temperature, rollout
  length, and why the objective/reward axis dominates the scalar knobs. Note RL
  has no validation-NLL analogue — select by the held-out task metric, not loss.

A prior table can be **paper-sourced** (external study, e.g. the Baseten SFT
table) or **repo-grounded** (distilled from this repo's own checked lines, e.g.
the RL table). When a new paper or a matured in-repo line motivates a sweep, add
a `references/*-priors.md` rather than inlining numbers here, and record the
source (paper title or the experiments distilled) in the experiment's tracked
bookkeeping (`AGENTS.md` paper-citation rule).

## Quick checklist

- [ ] Eval baseline runs; frozen contract read before any sweep
- [ ] One lever per sweep; all else at the canonical recipe
- [ ] Matching prior table checked (`references/`) and used to seed the grid
- [ ] Selected by the primary metric, within-recipe comparability honored
- [ ] Kept point recorded in `results.tsv` (+ registry if the line has one) in one change set
- [ ] Chat comparison table posted; source recorded if prior-motivated
- [ ] Docs sync pass after closing an iteration series
