# Instance binding: vitabench-synth (delivery / ota / instore)

Worked instance of `multi-turn-synth` for the in-repo pipeline at
`experiments/vitabench/data/vitabench-synth/`. VitaBench is a multi-turn agent
benchmark with 3 domains; the agent-under-test talks to a GLM user-simulator and
is scored by a GLM evaluator. This pipeline synthesizes tasks, runs a teacher
eval, and harvests `reward=1` trajectories for SFT.

## Package layout (the stage chain → modules)

```
vitabench_synth/
  core/                         # domain-neutral runtime
    http_clients.py             # LLMClient (hard-reject) + GaodeClient (geocoder, cached)
    generation_runner.py        # run_generation(): shared serial/parallel runner (ota+instore)
    feasibility_runtime.py      # run_feasibility_checks() + summarize_feasibility() canonical contract
    phrasing_mix.py             # PhrasingAxis + sample_phrasing (expression diversity)
  domains/<delivery|ota|instore>/
    orchestrator.py             # run_<domain>_synthesis(): stages 0-7 + manifest
    synthesis/
      blueprint.py              # stage 1: sample the task's defining spec (sub_type/axes)
      service_db.py             # stage 3: build the Gaode-anchored environment (fact warehouse)
      task.py                   # stage 5/6: intent + required end-state + anti-leak guards (1500+ lines)
      postprocess.py            # deterministic cleanup (delivery)
      shop_generator.py         # instore: LLM shop catalog on real POIs
    quality/
      feasibility.py            # stage 7: per-domain feasibility rules
      profile.py                # shared profile enrichment (make_enriched_profile / enrich_profile)
  cli/run_synth.py              # CLI: dispatches by --domain to run_<domain>_from_args
build_sft_from_eval.py          # stage 10: harvest reward=1 traces → SFT JSONL
scripts/run_recipe_pipeline.sh  # gen → feasibility filter → teacher eval, end to end
scripts/eval_sft_checkpoint.sh  # eval a served SFT checkpoint on the official benchmark
scripts/smoke_e2e_<domain>.sh   # smoke each domain
```

Dispatch is **hard-coded by `--domain`** in `cli/run_synth.py` (there is no
domain registry — a `DomainSynthesizer` registry once existed but was dead and
was removed; do not reintroduce a "register + dispatch" abstraction unless it
actually has a reader).

## Seed → environment → task derivation

- **Seed = blueprint** (`synthesis/blueprint.py`): samples `sub_type` + injection
  axes + phrasing variant for one task. Deterministic sample seeded by task index.
- **Persona** = enriched user profile (`quality/profile.py::make_enriched_profile`):
  samples 8 seed fields from the official weighted distribution, then
  `enrich_profile` fills home/work address + coordinates + geo/spending profile
  via **Gaode (real POIs)**. This is the determinism layer — addresses and
  coordinates are geocoded facts, not LLM-invented.
- **Environment** = service DB (`synthesis/service_db.py`): stores/shops/flights/
  hotels anchored on real Gaode POIs around the user's home coordinates. This is
  the fact warehouse; the agent only sees it through tool returns.
- **Task** (`synthesis/task.py`): LLM generates the user instruction + rubrics;
  deterministic code expands `required_orders` and `expected_states` (the gold
  end-state). All build paths flow through `build_<domain>_task_with_phrasing` —
  **that is the chokepoint** for guards and sanitizers.

## Hard-reject LLM strategy

`core/http_clients.py::LLMClient` is **hard-reject only** — there is no
`allow_fallback`. Any LLM failure raises; the worker catches it and skips that
task, accumulating `errors[]` by exception type in the manifest. There is no
template fabrication anywhere. The per-domain synthesis error
(`OTABlueprintSynthesisError`, `InstoreBlueprintSynthesisError`,
`TaskSynthesisError`) is the signal that drops a task.

## Anti-leak guards (OTA, in `synthesis/task.py`)

Reasoning tasks must not name their own answer in the instruction. The pattern:

- `_assert_no_target_transport_leak(...)`: for reasoning task types
  (`compare_select` / `open_lookup` / `implicit_infer` / `cross_constraint`),
  resolves the new (non-cancelled) order's train/flight number from
  `environment.trains[id].train_number` / `flights[id].flight_number`, and rejects
  the task if that number appears in the instruction.
- `_assert_no_ticket_type_leak(...)`: rejects when an implicit-traveler task
  (`age_implicit` / `role_implicit` / `avoid_stranger`) names a ticket type
  (`成人票/老年票/儿童票/学生票/婴儿票`) in the instruction. `explicit_ticket_types`
  is excluded (it legitimately names them).

Both are wired in after `_expand_to_full_orders`, before `_build_expected_states`,
and tested in `synthesis/test_quality_guards.py`. The lesson: **scope the guard
by task type** (explicit tasks may name the answer; reasoning tasks may not), and
**reject, don't rewrite**.

## Payment-rubric self-consistency (OTA)

`_ensure_payment_rubric` guards a mixed-payment short-circuit: a task with some
paid + some explicitly-unpaid orders must still assert the paid ones are paid.
The trap was a marker list that let an "暂不支付" rubric satisfy the check and
leave paid orders unverified. Split paid-assert markers from unpaid markers and
special-case "已支付" presence. (Self-consistency is a generation-time gate, not
an eval-time repair.)

## Feasibility canonical contract

All three domains now emit a canonical per-task summary via
`core/feasibility_runtime.py::summarize_feasibility(per_task_failures)`:

```
{total, pass, fail, pass_rate, results: [{task_id, feasible, failures}]}
```

`pass_rate` is strictly per-task (fraction with zero failures), matching `fail`.
Domains keep their legacy keys as **extras** (OTA `feasibility_report`; instore
`rule_statistics` + a per-*check* `feasibility_pass_rate` that is intentionally a
different number from the per-task `pass_rate`). `scripts/run_recipe_pipeline.sh`
reads the one canonical `results` shape. Tests: `core/test_feasibility_summary.py`.

## Parallel worker isolation (a real bug, now fixed)

`core/generation_runner.py::run_generation` owns the serial/parallel control flow
for ota+instore. Under `concurrency > 1`:

- Each task gets its **own `LLMClient`** (per-task call budget). A single shared
  client with `max_calls=100` starves the run — each task makes several calls, so
  a flat run-level cap hard-rejects every task past ~10-15.
- Each worker gets its **own `GaodeClient` cache file** (`gaode_cache_worker_NNN.json`).
  GaodeClient mutates a shared dict and rewrites the cache file unlocked, so
  sharing one races the cache.
- rng is per-task seeded (`seed + index * 10007`) so threads never share global
  random state.

delivery is deliberately **not** folded into this shared runner — it layers
`pipeline_runtime` progress hooks + SIGUSR1 emergency flush + checkpoint append
that would turn the shared runner into a leaky abstraction.

## Teacher eval + SFT harvest

- `scripts/run_recipe_pipeline.sh`: generate → feasibility filter
  (`eval_input/feasible_tasks.json`) → optional teacher eval.
- `build_sft_from_eval.py`: harvest `reward=1` trajectories into SFT JSONL.
- **Trace hygiene**: keep "mistake-then-recover" reward=1 traces at a small
  percentage — don't filter to first-try-perfect. Healthy band ≈ 3–12%; alarm if
  > 25% (signals the teacher is sloppy or tasks are too easy).
- `scripts/eval_sft_checkpoint.sh`: eval a served checkpoint on the official
  delivery benchmark (temp=0; note sglang batch non-determinism makes concurrent
  temp=0 non-deterministic — serial is deterministic).

## Ground truth = the official benchmark

The official VitaBench tasks live under `reference/vitabench/`. Any "this is a
synthesis bug" claim is proven by divergence from the official set's shape
(rubric types, time phrasing, whether IDs are given in instructions, order-status
distribution). See the sibling skill `synth-eval-repair` for the attribution loop.

## Known traps carried forward

- **Synth/eval distribution gap**: the delivery synth SFT "world" is fabricated
  and disjoint from the eval store DB — no leakage, but also no transfer. Match
  the benchmark distribution, and be aware that a clean synth set can still fail
  to transfer if its world is disjoint from the eval world.
- **Smoke vs real gap**: smoke output has extra store keys, thinner menus, and
  over-strict rubrics vs real benchmark tasks — don't tune only on smoke.
- **Self-consistency bug class**: synth tasks can be internally contradictory
  (instruction vs gold rubric vs environment), tanking teacher reward for
  non-model reasons. Gate at generation time.

## Quick re-bind to another vitabench domain

1. Seed = `synthesis/blueprint.py` sub_type + axes. Coverage allocator = the
   sub_type/axis distribution you sample.
2. Environment = `synthesis/service_db.py`; ground truth is the Gaode-anchored
   entities + the gold `expected_states`.
3. Chokepoint = `build_<domain>_task_with_phrasing` in `synthesis/task.py`.
4. Anti-leak = which task types could name their own answer; resolve it from the
   environment and reject (see `_assert_no_*_leak`).
5. Feasibility = `quality/feasibility.py`, emit the canonical
   `summarize_feasibility` shape.
6. Parallel isolation = per-task LLMClient + per-worker Gaode cache.
