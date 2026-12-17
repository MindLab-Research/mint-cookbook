# recipes/

Graduated recipes: end-to-end reproductions that have been run on real MinT and report numbers anyone can
reproduce. Nothing here is packaged: the wheel ships `src/mint_cookbook/` only.

## The only bar: real-machine evidence

A directory moves here from `experiments/` when, and only when, its `README.md` carries the evidence of a
real MinT run, all in one place:

- the exact command, model, train config and eval config, and the commit it ran at;
- the metrics, wall-clock time and cost, next to a baseline on the same eval contract;
- the run's artifacts as written by `mint_cookbook.obs.run.RunWriter` (or where they are kept).

An offline run against `mint_cookbook.runtime.fake` proves the code runs. It is never graduation evidence.

## What graduation does not ask for

Graduating says nothing about code structure. A recipe owns its control flow and keeps it: the training
loop stays flat in the recipe's own files, and a recipe may carry control-flow abstractions as complex as
its method needs (an agentic RL recipe with its own async rollout producer, buffer, staleness policy and
sandbox harness is fine), without moving any of them into the package. Whether a piece of a recipe sinks
into `src/mint_cookbook/` is a separate question with a separate test, the Rule-of-Two in
`docs/architecture.md`.

## Rules

- One directory per recipe, with a `README.md`. It imports `mint_cookbook` and its own directory: never
  `experiments/`, `tests/` or another recipe.
- An offline smoke test under `tests/smoke/` keeps the recipe's flat loop running against the fake backend.
- No client data, credentials, endpoints or machine paths. The PII guard scans this directory.

## Recipes

None yet. List each one here as `recipes/<name>/` with a one-line description when it graduates.
