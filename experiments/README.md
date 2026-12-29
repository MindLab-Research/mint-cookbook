# experiments/

The incubator: research prototypes that have not been reproduced on real MinT yet. Code here may be rough
and may change without notice. It is linted, and never packaged: the wheel ships `src/mint_cookbook/` only.

## Control flow is free

An experiment writes its own loop, flat, from the building blocks in `src/mint_cookbook/`: sampling
schedule, staleness policy, buffers, mini-batching, when to publish and when to evaluate are all its own
code. Fork a file and change it; nothing in the package has to agree. `tests/smoke/test_sync_rl.py` is the
starting point: one flat RL step in about 40 lines.

## Two ways out, independent of each other

- **Graduating to `recipes/`** needs one thing: evidence from a real MinT run, reported as
  `recipes/README.md` asks. It does not need the code to be restructured, and offline runs do not count.
- **Sinking into `src/mint_cookbook/`** needs one thing: the Rule-of-Two. A piece of code moves into the
  package when a second real caller exists (or it encodes a MinT constraint measured on a real machine,
  with a matching check in `src/mint_cookbook/runtime/fake.py`), and it is a pure data type, a pure function
  or a single-call primitive. Cross-step control flow never sinks, however many experiments share it.

An experiment can do either without the other; see `docs/architecture.md`.

## Rules

- One directory per experiment, with a `README.md`. It imports `mint_cookbook`, its own directory and
  graduated recipes: never `tests/` or another experiment.
- No client data, credentials, endpoints or machine paths. The PII guard scans this directory.

## Experiments

- `experiments/single-turn-rl/`: single-prompt GRPO with a local score table.
- `experiments/cvdp-agentic-rl/`: GRPO on CVDP tasks, with EvalHub running `claude-code`.
