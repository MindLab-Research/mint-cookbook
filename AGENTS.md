# Agent Guide

`mint-cookbook` collects building blocks, data contracts, and paper/method
reproductions for training and RL on MinT.

`CLAUDE.md` is a symlink to this file. Keep it that way; edit only `AGENTS.md`.

## Red lines

These rules are absolute. If a task appears to require breaking one, stop and ask.

### Open-source line

- Public files are governed by an explicit allow-list and automated privacy/secret
  checks. Never publish, push to a public remote, or trigger a public release
  without explicit approval.
- Do not push directly to `main`, and do not create, move, delete, or push any
  `v*` tag or use `git push --tags` / `--follow-tags`.
- Never bypass pre-commit/CI checks or alter release boundary scripts unless the
  task explicitly asks for it.

### Client data and PII

- `customer_service` and any other real client data or PII must never enter this
  repository: not on any branch, not under any path, and never on the open-source
  line. This covers raw data, derived or materialized datasets, transcripts,
  recordings, analysis documents, and scripts that embed such data.
- Automated privacy guards are a backstop, not the rule; renaming or relocating
  prohibited content does not make it acceptable.

### Credentials

- Do not read, print, copy, or commit `.env` files or any other credentials, keys,
  or tokens.
- Runtime credentials come from process environment variables only
  (`MIND_RECURSIVE_API_KEY` and optional `MIND_RECURSIVE_BASE_URL`).

### Tracked files

- Keep personal machine paths, hostnames, sync setup, and local agent-tool
  configuration out of tracked files.

### Real MinT runs

- The whole test suite is offline. Do not send requests to a real MinT endpoint
  or incur training/sampling cost unless the task explicitly approves budget and
  asks for a real-machine run.

## Working in this repo

- Keep `README.md` (human-facing) and `AGENTS.md` (agent-facing) consistent when
  they describe the same surface; update both in one change set.
- Keep pull requests small and single-purpose.

## Layout and commands

| Path | Purpose |
| --- | --- |
| `src/mint_cookbook/` | the package: `runtime`, `render`, `rl`, `eval`, `obs`. The only thing in the wheel |
| `src/mint_cookbook/obs/viewer/` | `mint-obs`: the local read-only run viewer, and the package's only command |
| `render/` | `mint-render`: a standalone sub-package maintained independently with its own lock file. Not part of `mint-cookbook` |
| `recipes/` | graduated recipes, reproduced on real MinT (`recipes/README.md`) |
| `experiments/` | incubator, free-form control flow (`experiments/README.md`) |
| `tests/` | offline suite: `tests/unit/` mirrors the package, `tests/architecture/`, `tests/smoke/` |
| `docs/architecture.md` | layering, MinT constraints, data and observation contracts, review rules |

```sh
uv sync --extra dev    # mind-recursive and the dev tools, from PyPI
uv run ruff check .
uv run pytest          # offline: no credentials, no MinT endpoint
uv run mint-obs --demo # read-only run viewer on 127.0.0.1 (your runs: --runs-dir <dir>)
```

## Two things are called `render`

- **`render/` at the cookbook root is `mint-render`**, a standalone sub-package maintained independently
  from the toolkit: the model-family renderers (GLM5.2/5.3, DeepSeek-V4.1, Qwen3.5/3.8/4) and their
  contract tests (`render/CONTRACT.md`). It has its own `render/pyproject.toml`, lock file and tests,
  and is packaged and tested separately. Do not edit, reformat or lint anything under `render/` unless
  the task explicitly targets `mint-render`. It is not in the `mint-cookbook` wheel or sdist, the root
  `ruff` and `pytest` do not visit it, and `src/mint_cookbook/` never imports `render` or `mint_render`.
- **`src/mint_cookbook/render/` is the package module `mint_cookbook.render`**: the light `Renderer`
  protocol, `HFChatRenderer` and `SimpleTextRenderer`, with no heavy core dependency (`transformers` is
  the optional `hf` extra, imported lazily).
- In `pyproject.toml`, never exclude a bare `render` (ruff, pytest `norecursedirs`, hatch): it matches by
  directory name and would also drop `src/mint_cookbook/render/` and `tests/unit/render/`. The existing
  entries are anchored (`/render`, `render/src`, `render/tests`).

## Path A: a toolkit, not a framework

`src/mint_cookbook/` holds pure data types, pure functions and single-call primitives. It holds no
training loop, no producer, no buffer and no scheduler: a loop is flat code in the recipe or experiment
that owns it (`tests/smoke/test_sync_rl.py` is the model). Two questions decide where code lives, and
they are independent of each other:

- **Graduation axis (`experiments/` to `recipes/`).** The only criterion is evidence from a real MinT
  run, reported as `recipes/README.md` asks. It says nothing about code structure: a graduated recipe
  keeps all of its control flow, and may carry control-flow abstractions as complex as its method needs
  (an agentic RL recipe with its own async producer and buffer, for example). Never restructure a recipe,
  or move its loop into the package, in order to graduate it.
- **Sink axis (a recipe or experiment to `src/mint_cookbook/`).** The only criterion is the Rule-of-Two:
  a second real caller exists, or the code encodes a MinT constraint measured on a real machine and has a
  matching check in `src/mint_cookbook/runtime/fake.py`. What sinks is a pure type, a pure function or a
  single-call primitive. Cross-step control flow never sinks, however many recipes share it.

Do not let one axis decide the other: graduating a recipe is not a reason to sink its code, and code may
sink while its experiment is still incubating. Before adding to the package, check the five review rules
in `docs/architecture.md` (Rule-of-Two and no empty shells; no cross-step control flow in building
blocks; no hidden channels; observation is one way; every knob has one home).

Dependencies inside the package point one way: `runtime` and `render` import nothing from the
package, `rl` imports those two, `obs` imports `rl`, `eval` imports all four.
`tests/architecture/test_layering.py` enforces this table and `docs/architecture.md` repeats it.

## The viewer (`mint-obs`)

- `src/mint_cookbook/obs/viewer/` is a read-only leaf under `obs`. Nothing in the package imports it, and
  `obs/run.py`, `obs/trace.py`, `obs/metrics.py` and `obs/records.py` work without it.
- It never writes to a runs directory. `store.py`, `views.py`, `diagnostics.py` and `server.py` open files
  with mode `rb` only; `demo.py` writes its synthetic runs through `RunWriter`, and `export.py` refuses an
  output path inside the runs directory.
- It consumes the append-only text files `RunWriter` and `TraceRecorder` write. Do not add a binary side
  file, an in-place rewrite or a database for it: a new field is a new optional key in a JSONL row, written
  through `scrub`. The row schemas live in `obs/records.py` (`rollout_row`, `token_audit_row`).
- Standard library only on the Python side; plain HTML, CSS and JavaScript in `static/`, with no build
  step, no CDN, no font or image file. `tests/architecture/check_wheel.py` allows exactly
  `obs/viewer/static/*.{html,css,js}` as non-Python files in the wheel.
- Python computes every number (`views.py`, `diagnostics.py`); the page only draws. Every value from a
  run, numbers included (nothing checks a row's types), reaches the page as JSON and is inserted through
  `esc()` or a number formatter; a template that is plain text and not HTML is tagged `txt`. A row may be
  half-written: read its lists through `arr()`. `tests/unit/obs/viewer/js_templates.py` checks every
  `${...}` of `app.js` and fails on one it cannot prove safe: fix the template, do not relax the check.
- The served Content-Security-Policy allows no inline script, so the page uses delegated `data-act`
  handlers. The offline report runs one inline script, named in its policy by SHA-256 (`export.script_hash`):
  never add `'unsafe-inline'` to a `script-src`.
- It binds `127.0.0.1` by default. Keep the `Host` allow-list, the cross-site refusal and the security
  headers in `server.py`; a wildcard bind, in any spelling, requires `--allow-host`, and an empty `--host`
  is refused.

## The `mind-recursive` SDK

- `mind_recursive` is imported in exactly one file, `src/mint_cookbook/runtime/client.py`, and only
  inside functions. Everything else goes through that module's functions and plain data
  (`PlainDatum`, `SampledTokens`, `TrainStepOutput`, `PublishResult`).
- Use the SDK's native names: `ServiceClient`, `UserClient`, `create_lora_trainer_async`,
  `create_sampler_async`, `forward_backward_async`, `forward_async`, `optim_step_async`,
  `save_state_async`, `save_weights_only_async`, `save_weights_and_get_sampler_async`,
  `sample_stream_async`, `sample_async`, `aclose`. Do not add a compatibility layer for another SDK.
- Managed deployments (`DeploymentLifecycleManager`, `publish_deployment_weights`, `DeploymentSampler`)
  always offload blocking `UserClient` calls via `asyncio.to_thread`, persist each `deployment_id`
  immediately after `create` (before `wait("ready")`), and tear down via two-stage
  `stop -> wait(stopped) -> delete`. `POST /v1/completions` sends `logprobs=0`, `return_token_ids=True`,
  and `no_stop_trim=True`, never sends `sampling_logprobs_mode`, and refuses `topk_sample_logprobs > 0`
  (`score_centering` requires `/generate` or `/asample`).
- `src/mint_cookbook/runtime/fake.py` mirrors those names one to one, never imports the SDK, and refuses
  what MinT refuses. A MinT constraint found on a real machine lands as a fake check with a unit test.
- Credentials come from the process environment only: `MIND_RECURSIVE_API_KEY` and, optionally,
  `MIND_RECURSIVE_BASE_URL` (`EndpointConfig.from_env`). `MIND_RECURSIVE_API_KEY` is the platform login
  key, not the direct-MinT `MINT_API_KEY`: never read `MINT_API_KEY` / `MINT_BASE_URL` as credentials,
  not even as a fallback, because mixing the pairs sends a credential to the wrong endpoint. A missing
  `MIND_RECURSIVE_API_KEY` is a `MissingCredentialsError`. `obs/run.py` still redacts the values of both
  pairs from everything it writes.
- Constructing a `ServiceClient` opens a billable session: call `create_service_client` once per run
  and `close_service_client` at the end.
- Every non-streaming awaited SDK call goes through `call_async` with a hard deadline
  (`MintCallTimeoutError`), while streaming `sample_stream_async` enforces its deadline with
  `asyncio.timeout` + `contextlib.aclosing` so expiry cancels generation server-side. A trainer call
  that timed out is never resent automatically.
- `forward_backward_async` sends bounded sub-batches (at most 32768 tokens and 4 datums) strictly one
  after another. Never `asyncio.gather` trainer calls: MinT merges concurrent ones into one primitive.
- `optim_step_async` always sends all six `AdamParams` fields. Never rely on the SDK defaults.
- `publish_sampler_weights` saves once and retries only the warm-up sample. Never re-save in a retry
  loop, and never pass `name` or `ttl_seconds` to `save_weights_and_get_sampler_async`: it takes neither.
- Build `loss_fn_inputs` through `to_sdk_datum`: it sets the dtype of every tensor explicitly (`int64`
  token ids, `float32` everything else) instead of relying on the SDK's inference.
