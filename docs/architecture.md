# Architecture

`mint-cookbook` is a toolkit and a set of recipes. The package `src/mint_cookbook/` holds pure data
types, pure functions and single-call primitives over the `mind-recursive` SDK, with strong data and
observation contracts. It holds no training loop: a loop is flat code in the recipe or experiment that
owns it. `tests/smoke/test_sync_rl.py` is the executable manual, and `README.md` prints it.

## Tree

```text
.
├── pyproject.toml              # one package, `mint-cookbook`, one command, `mint-obs`; the wheel ships src/mint_cookbook/ only
├── README.md
├── AGENTS.md                   # rules and red lines (CLAUDE.md is a symlink to it)
├── docs/
│   └── architecture.md
├── src/
│   └── mint_cookbook/
│       ├── runtime/            # the only place that touches the SDK
│       │   ├── client.py       # endpoint, deadlines, sample / completions / deployments / train / save
│       │   ├── _packed.py      # PackedRows: compact [rows, k] tables for top-k heads
│       │   ├── protocols.py    # Sampler, WeightPublisher, PublishResult
│       │   └── fake.py         # offline backend: ServiceClient, UserClient, deployments, MinT constraints
│       ├── render/             # mint_cookbook.render: the light protocol; not the root render/
│       │   ├── protocol.py     # Renderer, ParsedResponse, split_thinking
│       │   └── chat.py         # HFChatRenderer, SimpleTextRenderer
│       ├── rl/
│       │   ├── types.py        # Outcome, Turn, Trajectory (0..N TITO segments), RolloutGroup
│       │   ├── rollout.py      # run_rollout, run_group (stateless)
│       │   └── algo/
│       │       ├── advantage.py    # compute_group_advantages
│       │       ├── minibatch.py    # split_minibatches, build_minibatch_datums, warmup_learning_rate
│       │       └── offpolicy.py    # OffPolicyConfig, build_rl_datums, sanitize_topk_head, RatioStats
│       ├── eval/
│       │   └── runner.py       # evaluate_tasks, EvalSummary
│       └── obs/
│           ├── run.py          # RunWriter: append-only text artifacts, scrubbing, console bridge
│           ├── trace.py        # Tracer, TraceRecorder, Chrome Trace export
│           ├── metrics.py      # Metric, rollout_corr/*, train_infer_mismatch/*, critic/*, val/*
│           ├── records.py      # rollout_row, token_audit_row: a Trajectory as one JSONL row
│           └── viewer/         # `mint-obs`: a read-only leaf, standard library only
│               ├── store.py        # RunStore: discovery, incremental tailing, path safety, redaction
│               ├── views.py        # build_snapshot: KPIs, step timeline, group matrix, metric series
│               ├── diagnostics.py  # diagnose: threshold rules over a run
│               ├── server.py       # ViewerServer: JSON API, Host and origin checks, security headers
│               ├── export.py       # single-file offline report, Perfetto trace file
│               ├── demo.py         # two synthetic runs written through RunWriter and TraceRecorder
│               ├── cli.py          # the `mint-obs` command
│               ├── __main__.py     # python -m mint_cookbook.obs.viewer
│               └── static/         # index.html, style.css, app.js: no build step, no remote resource
├── recipes/                    # graduated: reproduced on real MinT
│   └── README.md
├── experiments/                # incubator: free-form control flow
│   ├── README.md
│   └── single-turn-rl/         # single-prompt GRPO with a local score table
│       ├── README.md
│       ├── task.py
│       └── train.py
├── tests/
│   ├── architecture/           # layering, docs sync, packaging, PII guard
│   ├── smoke/                  # the flat sync RL loop, SFT, forward-only
│   └── unit/                   # mirrors src/mint_cookbook/
│       ├── runtime/
│       ├── render/
│       ├── rl/
│       ├── eval/
│       └── obs/
│           └── viewer/
└── render/                     # mint-render: standalone sub-package; decoupled from src/mint_cookbook/ and not in the wheel
```

Two things are called `render`. The root `render/` is `mint-render`, a standalone sub-package maintained
independently from the toolkit: model-family renderers (GLM5.2/5.3, DeepSeek-V4.1, Qwen3.5/3.8/4) and
their contract tests (`render/CONTRACT.md`), with its own `render/pyproject.toml`, lock file and
packaging boundary. It is decoupled from `src/mint_cookbook/`, never ships in the `mint-cookbook` wheel
or sdist, the root `ruff` and `pytest` do not visit it, and the package never imports `render` or
`mint_render`. `src/mint_cookbook/render/` is the package module `mint_cookbook.render`: the light
`Renderer` protocol, `HFChatRenderer` and `SimpleTextRenderer`, with no heavy core dependency.

## One-way layering

| Module | May import |
| --- | --- |
| `runtime` | nothing from the package |
| `render` | nothing from the package |
| `rl` | `runtime`, `render` |
| `obs` | `rl` |
| `eval` | `rl`, `runtime`, `render`, `obs` |

`tests/architecture/test_layering.py` holds the same table and scans every import. Further rules it
enforces:

- `mind_recursive` is imported in `src/mint_cookbook/runtime/client.py` only, and only inside functions.
  `numpy`, `transformers` and other heavy or optional packages are also imported lazily: importing
  `mint_cookbook` loads none of them.
- Only `runtime` drives a trainer. `rl`, `eval` and `obs` never call `forward_backward_async`,
  `optim_step_async`, `publish_sampler_weights` or a save: they cannot hold a training step.
- The package never imports `recipes/`, `experiments/` or `tests/`. A recipe imports the
  package and its own directory; an experiment may also import a graduated recipe.
- `rl` cannot import `obs`, so `mint_cookbook.rl.rollout` declares the one tracing method it calls as a
  local structural protocol. A unit test keeps it identical to `mint_cookbook.obs.trace.Tracer`.
- `src/mint_cookbook/obs/viewer/` is a leaf. Nothing in the package imports it, it imports the standard
  library and `obs`/`rl` only, and its read path (`store.py`, `views.py`, `diagnostics.py`, `server.py`)
  opens files with mode `rb` and names no write.

## The SDK boundary

`runtime/client.py` wraps `mind_recursive` with its native names and adds only what MinT needs to be
used safely. Callers pass plain data (`PlainDatum`, token lists, a sampling mapping) and get plain data
back (`SampledTokens`, `TrainStepOutput`, `PublishResult`); SDK objects (`ModelInput`, `Datum`,
`TensorData`, `SamplingParams`, `AdamParams`) are built inside the client. The fake backend duck-types
those objects and never imports the SDK, so a signature drift between the two fails a unit test
(`tests/unit/runtime/test_fake.py` compares every method with `inspect`).

`WeightPublisher` is `(trainer, policy_version) -> PublishResult`, and `publish_sampler_weights` with its
keyword arguments bound is one. A custom hot-swap backend is another function of that shape, passed by
the recipe; there are no free-form options and no mutable out-parameters.

## MinT constraints

Each row was measured on a real machine. The package handles it in one place, and `runtime/fake.py`
refuses the same mistake offline.

| Constraint | Handled by |
| --- | --- |
| The worker merges every `forward_backward` in flight into one primitive with no token budget (271,892 tokens ran out of memory). The SDK splits a batch into chunks and submits them concurrently | `forward_backward_async`: sub-batches of at most 32768 tokens and 4 datums, awaited one at a time |
| A request can be accepted and never answered; the SDK waits without a timeout | `call_async`: a hard deadline on every call, `MintCallTimeoutError`. Defaults: train 2400 s, warm-up 1200 s, sample 1200 s. A timed-out trainer call is not resent |
| `AdamParams` defaults (`beta2=0.999`) are not what a run wants to inherit silently | `optim_step_async` sends all six fields explicitly (`beta2=0.95` unless told otherwise) |
| `save_weights_and_get_sampler_async` takes no `name` and no `ttl_seconds`; a fresh sampler can answer "not ready" or hang | `publish_sampler_weights`: save once, outside the retry loop; retry only the warm-up, only on not-ready or a deadline; raise the last failure without sleeping. The export is the slow half (measured: 598 s of a 633 s publish), so `existing_weights_path=` deploys weights the caller has just saved under a name instead of exporting them again |
| An adapter that is still all zero cannot be exported or saved | `build_minibatch_datums` returns no datum when nothing has a gradient: skip the update |
| LoRA rank is 8, 16 or 32 | `create_trainer` passes `rank` through (32 if fresh, the checkpoint's own on a resume); the fake refuses others |
| The wire refuses non-finite floats | finite `pad_logprob`; `build_rl_datums` checks advantages and behaviour logprobs |
| A top-k row may not repeat a token id, and the SDK pads short rows with `(0, -99999.0)` | `sanitize_topk_head`: distinct unused ids for pads |
| Top-k logprobs are at most 0 and a row's probability mass at most 1 | `sanitize_topk_head` clamps rounding noise and raises on a positive logprob |
| `score_centering=1` needs `weights`, both top-k inputs, and one non-zero weight in the batch | `build_rl_datums` always sends `weights` and drops all-zero segments |
| Unknown `loss_fn_inputs` or `loss_fn_config` keys are refused; config values are numbers | `build_loss_fn_config` emits only the keys the chosen loss reads |
| Token ids are `int64`, everything else `float32`; the SDK infers the dtype of keys it does not know | `to_sdk_datum` sets every dtype and shape explicitly |
| Sampled logprobs include temperature but not top-k or top-p | `check_raw_sampling`: ratio losses need raw sampling, and unknown sampling parameters are refused |
| The log-ratio is clamped to +-20, and no `mis_*` / `sc_*` metric comes back | `RatioStats` and `mint_cookbook.obs.metrics` compute them from the trainer's logprobs |
| The stop token is part of the sampled sequence; `stop` and `stop_tokens` are exclusive | `sample_tokens_async` passes the mapping through as `SamplingParams` |
| Native token streaming (`sample_stream_async` on `/generate`) does zero SDK transport retries, shares a `max_connections=64` pool per `ServiceClient`, omits `prompt_cache_hit_tokens` (recorded as 0), and rewrites mid-stream `{"error": ...}` / `abort` frames without a category; closing the stream cancels generation server-side | `sample_tokens_async` defaults to `stream=True` with `contextlib.aclosing`, a hard `timeout_s` deadline, strict offset/finish/top-k validation, and `stream_retries=1` (`publish_sampler_weights` passes `stream_retries=0`); pass `stream=False` to fall back to `sample_async`. Keep concurrent rollouts <= 64 per `ServiceClient` |
| Managed deployments (`UserClient.deployments`) deploy `kind="sampler"` artifacts only (no pure base model, no in-place update), assign a `public_model_id` distinct from `deployment_id` once `ready`, bill independently of `ServiceClient`, and refuse `delete` while `ready`/`pending` | `DeploymentLifecycleManager` / `publish_deployment_weights`: offloads sync `UserClient` calls via `asyncio.to_thread`, fsyncs `pending_artifacts` before `create` and `deployment_id` right after in `active_deployments.json`, fails fast on `failed`/`unknown` (direct `delete`), marks pre-existing deployments `owned=False`, supports `mark_retiring`, and runs uninterruptible concurrent teardown (raising `DeploymentCleanupError` on failure); `cleanup_orphan_deployments` recovers crashed runs |
| `POST /v1/completions` on a managed deployment supports integer `prompt`, `return_token_ids=true`, `no_stop_trim=true`, `logprobs=0` (aligned `token_logprobs`, empty `top_logprobs`), multi-token SSE chunks with trailing `cached_tokens`, and zero Relay retries; it rejects `sampling_logprobs_mode` (HTTP 400) and emits text-keyed `top_logprobs` when `logprobs > 0` | `DeploymentSampler` (`trust_env=False`): sends `logprobs=0`, `return_token_ids=True`, `no_stop_trim=True`, refuses unknown keys and `topk_sample_logprobs > 0` (incompatible with `score_centering`), respects `Retry-After` and non-stream `timeout_s`, extracts `cached_tokens`, retries transient errors (plus warmup route-propagation 404s), and attaches `x-request-id` to 4xx failures |
| Save names are URL-safe and unique, and the `ephemeral` prefix is reserved | `save_training_state`, `save_weights_only` return the `mint://` path |
| Resuming a state and sampling saved weights both need the base model | `create_trainer(state_path=...)`, `create_sampler(model_path=...)` require `base_model` |
| With `MODEL_CATALOG_ENABLED=true` on the server, the Model Catalog resolves canonical names (including deployment suffixes such as `org/Model:512K`) to `fleet_model` for both trainers and samplers, refusing unlisted names with 404 (only Hugging Face tokenizers in `src/mint_cookbook/render/chat.py` strip the suffix) | `sampler_model_name` preserves the canonical name; when the catalog flag is off (or a custom name is needed), pass the stripped name explicitly via `sampler_base_model=`. `publish_sampler_weights(service_client=, sampler_base_model=, save_name=)` and `existing_weights_path=` remain supported |
| Constructing a `ServiceClient` opens a billable session | `create_service_client` once per run, `close_service_client` at the end |
| `MIND_RECURSIVE_API_KEY` is the platform login key, not the direct-MinT `MINT_API_KEY`: mixing them sends a credential to the wrong endpoint | `EndpointConfig.from_env` reads `MIND_RECURSIVE_API_KEY` / `MIND_RECURSIVE_BASE_URL` only and never the `MINT_*` pair; a missing key is `MissingCredentialsError` |
| SDK errors carry `status`, `retryable`, `category`, not one common shape | `is_transient_error`; an explicit `retryable=False` without a status, and everything it does not recognise, is fatal |

## Data contract

`mint_cookbook.rl.types` is the one shape for every kind of rollout.

- **`Outcome`** is strictly three-state. A `verdict` carries a finite reward; `no_verdict` and
  `infra_failure` carry none, and constructing one with a reward raises. A failure is never a reward of
  0: it is retried, counted, and left out of groups and rates.
- **`Trajectory`** is one episode: one outcome, one advantage, and 0..N token-in / token-out (TITO)
  segments. A segment is a contiguous token sequence the model actually saw. Within it a `Turn` stores
  only the tokens added in that turn; `Turn.starts_segment` marks a prompt that does not extend the
  previous tokens (compacted context, rewritten history, a template that dropped earlier reasoning).
  `Trajectory.from_calls` finds those breaks from the model calls; tokens on either side of a break are
  never joined. `iter_segments` yields each segment; `to_token_arrays` is for the single-segment case
  and raises otherwise.
- **Typed fields, not tags.** What training reads is a field: `Turn.stale_masked` (keep the tokens,
  train with weight 0), `Trajectory.sampling_params` (what the sampler was asked for; `None` means
  unknown and ratio losses refuse it). `Trajectory.tags` is for observation only; no function in `rl`
  reads it.
- **`RolloutGroup`** holds rollouts of one task with unique ids, checked on construction.
- **`build_rl_datums`** returns one `RLDatum` per segment, all sharing the episode's advantage, each
  labelled `(rollout_id, segment_idx)`. `build_minibatch_datums` applies the token reduction:
  `token_mean` divides by the supervised tokens of the whole episode across its segments,
  `batch_token_mean` by those of the whole mini-batch.
- **Rollouts are stateless.** `run_rollout` and `run_group` take the sampler and policy version to use
  and return everything that happened (`GroupResult.observed` holds every rollout, also when no group
  formed). Infrastructure failures are retried; any error that is not a recognised infrastructure
  failure (`AssertionError`, `KeyError`, `TypeError`, a refused request) is raised at once.
- **Evaluation** (`evaluate_tasks`) reuses `run_rollout`, returns `EvalResult(summary, trajectories)`,
  reports counts before rates, uses `None` for a rate with an empty denominator, and prints nothing
  unless asked.

## Observation contract

- `RunWriter` writes one run as plain text: `run.json` (config, summary, error, `pid`, hashed host
  fingerprint `host_id`, and as a context manager `status` and `ended_at`), and JSONL streams
  (`metrics.jsonl`, `eval.jsonl`, `rollouts.jsonl`, `checkpoints.jsonl`, and the optional
  `token_audit.jsonl`). Only `run.json` exists at start; a stream file appears with its first row.
- Streams are append-only. No row is rewritten, there are no binary side files, and an evaluation gets
  its own row instead of amending a metrics row. `tail -f` and `jq` are safe on a live run.
- `TraceRecorder` appends Chrome Trace Complete Events to `events.jsonl`; `export_chrome_trace` wraps
  them for a trace viewer. Emitters depend on the `Tracer` protocol.
- Everything written passes through `scrub`: credential-looking keys are blanked, and the configured
  endpoint and key are removed from free text.
- An optional `service_client` mirrors metrics, summaries and logs to the MinT console (`sc.metric`,
  `sc.summary`, `sc.log`, `sc.artifact`), best effort: a failing report is noted once and never raised.
- Metrics have one name each, slash-namespaced (`critic/rewards/mean`, `val/pass_at_1`), computed by pure
  functions in `mint_cookbook.obs.metrics`. `train_infer_mismatch/*` (trainer against sampler on the same
  weights) is kept apart from `rollout_corr/*` (drift after updates). A loop that logs `timing_s/rollout`,
  `timing_s/train`, `timing_s/publish` and `timing_s/step` gets a phased step timeline.
- `mint_cookbook.obs.records` turns a `Trajectory` into rows, and the caller logs them: `rollout_row` is
  one rollout with its outcome, tags and TITO segments (versions, token counts, truncation, where a prefix
  broke); `token_audit_row` is one segment token by token (weights, behaviour and trainer log-probabilities,
  ratios, tokens outside the MIS band, policy-version spans). Both are optional and pure.
- `mint-obs` (`src/mint_cookbook/obs/viewer/`) reads those files and writes nothing to a runs directory:
  `mint-obs --runs-dir <dir>` serves one run or a directory of runs, `mint-obs --demo` writes two synthetic
  runs to a temporary directory first, `--export-html` and `--export-perfetto` write a single-file report
  and a Chrome Trace file elsewhere. It tails files by byte offset in fixed-size blocks, ignores a
  half-written last line, and starts over when a file is truncated or replaced. It binds `127.0.0.1`,
  refuses a foreign `Host` or a cross-site request, sends a strict Content-Security-Policy (the offline
  report runs its one script by SHA-256 hash), and redacts credential-looking text again on display.
  Python computes every number; the page only draws, and escapes every value of a run it inserts.

## Two orthogonal axes

Where code lives is decided by two independent questions.

| Axis | Move | The only criterion |
| --- | --- | --- |
| Graduation | `experiments/` to `recipes/` | Evidence from a real MinT run, reported in the recipe's README |
| Sink | recipe or experiment to `src/mint_cookbook/` | Rule-of-Two, and the code is a pure type, a pure function or a single-call primitive |

Neither decides the other. A graduated recipe keeps all of its control flow and may carry control-flow
abstractions as complex as its method needs: an agentic RL recipe can own an async rollout producer, a
buffer, a staleness policy and a sandbox harness, forever, without any of it moving into the package. An
experiment's helper may sink while the experiment is still incubating. Cross-step control flow never
sinks, however many recipes share it: shared control flow is a recipe to fork, not a framework to
configure.

## Abstraction review: five rules

Every change to `src/mint_cookbook/` is reviewed against these.

1. **Rule-of-Two, and no empty shells.** A public abstraction needs two real callers, or one MinT
   constraint measured on a real machine with a matching rule in `runtime/fake.py`. No empty package, no
   protocol without an implementation in use, no field that nothing produces.
2. **Building blocks do not hold cross-step control flow.** The package offers pure data, pure functions
   and single-call or single-group primitives. The main loop is flat, in the recipe's own file; forking
   that file is how scheduling or the objective changes. A recipe with more than three `mode` branches
   in its loop is split into two recipes.
3. **No hidden channels.** Modules communicate through typed fields and explicit parameters. No
   free-form `tags` that decide a gradient, no `getattr` probing for attributes, no mutable out-parameter
   dictionaries, no callbacks attached after the fact: a function returns what happened.
4. **Observation is strictly one way.** Turning the writer off, or replacing it, changes no datum, no
   update count and no training semantics. Artifacts are append-only standard text files; any viewer is a
   read-only consumer downstream.
5. **Every knob has exactly one home.** A default is defined in the function or config block that reads
   it. A recipe does not re-declare the parameters of the layer below, and nothing carries an option it
   does not read.
