# AGENTS.md — gpqa_diamond_grpo

Experiment-local truth. Repo-wide policy lives in the repo root `AGENTS.md`;
this file records only what is specific to GPQA-Diamond GRPO.

## Benchmark anchor

| Item | Value |
| --- | --- |
| Benchmark | GPQA-Diamond, 198 rows (Chemistry 93 / Physics 86 / Biology 19) |
| Upstream | `idavidrein/gpqa` (Diamond subset), paper arXiv:2311.12022 |
| Porting source | `MindLab-Research/HLE-Hard-RL` PR #3 (`feat/gpqa-diamond-rl`) |
| Prompt + parser + scorer | byte-exact copy of OpenAI `simple-evals` |
| Primary metric | `METRIC gpqa_diamond_accuracy=...` (mean reward over trajectories) |
| Reward | deterministic exact match, 1.0 / 0.0, **no LLM judge** |

## Canonical commands

```bash
uv sync
uv run train.py --dry-run --eval-data data/eval/smoke.csv        # no credentials
uv run train.py --eval-only --eval-data data/eval/full.csv       # frozen baseline
uv run train.py --train-data data/train/full.csv --eval-data data/eval/full.csv
bash autoresearch.sh                                            # all three
uv run python -m unittest tests.test_train                      # 18 focused tests
```

## Train-on-test (the sharpest edge here)

`data/train/full.csv` and `data/eval/full.csv` are **the same 198 rows**, on
purpose. GPQA-Diamond ships no training split, and this experiment is an RL
self-improvement loop on a fixed problem set rather than supervised
memorization: the policy never receives the gold letter, only the option text,
and its reward comes from its own sampled answer being checked by regex.

Rules that follow from this:

- Do **not** "fix" the overlap by inventing a split. If a held-out number is
  ever needed, that is a different experiment with a different README claim.
- Read the reported accuracy as *"can the model learn these 198 questions"*,
  never as a generalization figure.
- Keep the two full splits byte-identical; `tests/test_train.py` pins it.

## Preflight: prove the forward pass before training

The port's sharpest silent failure is a *wrong* forward pass that still runs:
a missing FlashAttention entry on the worker `PYTHONPATH` once selected the
manual THD attention fallback (no causal mask), and the packed NLL went from
~1.07 to ~9.3 with no error at all. Two checks, both cheap:

1. **Environment (asserted live 2026-10-08 on the mlite workers):**
   `MINT_USE_TORCH_GDR=0` (fused FLA gated-delta-rule kernel, not the torch
   fallback), `MINT_ATTN_BACKEND=flash`, `MINT_CE_MODE=cce`, and an FA3 entry on
   `PYTHONPATH`. The composer log prints
   `[gdr] fla chunk_gated_delta_rule loaded from fla/ops/gated_delta_rule`
   once per rank and `[FLA Backend] common.chunk_bwd_dqkwg -> tilelang` during
   warmup — their absence is the signal, not a formality.
2. **Numbers:** a healthy forward on raw text scores a token-mean NLL of
   0.212 (default pair), 0.686 (`... France is` -> ` Paris.`), 0.185
   (40-token counting continuation). A broken (non-causal) forward is an
   order of magnitude away.

**Do not run this through the chat template.** With `--chat-template` the same
prompt scores 15.2, because the assistant turn's natural next token is the
model's thinking marker, not ` Paris` — the template, not the kernel, is being
measured. The default is raw text on purpose.

## Datum contract (learned the hard way, 2026-10-08)

The trainer validates every datum and fails loud; four rules bite in this order:

1. **Every `loss_fn_inputs` entry has `len == len(model_input)`.** An off-by-one
   answers `datum weight len 192 != input len 174`.
2. **`target_tokens` must be the inputs shifted by one** (`target[i] == input[i+1]`),
   not zero-filled over the prompt span. mlite packs THD and rejects the zeros
   idiom (`THD packing requires targets == input shifted by one`) even though
   those positions carry weight 0. `build_datums_for_group` uses `full[1:]`.
3. **mint accepts `weights`; the Tinker platform does not** for
   `importance_sampling` (`takes exactly ['advantages','logprobs','target_tokens']`).
   Dropping them is loss-neutral only because the prompt span carries
   advantage 0 — keep that invariant if you change the advantage layout.
4. **`resolve_api_result_async` must unwrap recursively.** The SDK answers with
   `AwaitableConcurrentFuture` wrappers; a single-level unwrap returns the
   future itself, whose `metrics` are empty — which reads as "the trainer
   returned nothing" instead of as an error.

## Runtime environment (dev-host bring-up notes, 2026-10-08)

Bring-up findings that are NOT in the cookbook, recorded so the next session
starts warm. Details and the bring-up script live outside this repo:

- The mint-server TOML needs `[dispatch]` + `[engine_gateway]`, and every
  Composer profile needs `[composer.engine_channel]`. Install both with
  `scripts/tools/configure_engine_gateway.py`; the old rendered TOMLs fail to
  load without them.
- CDC push is mandatory and needs PG provisioning: `wal_level=logical` plus
  `deploy/postgres/task-dispatch.sql` once per database, or the server exits
  with `CDC source is not provisioned`.
- The vLLM venv on that host had a **newer upstream vLLM** than the pinned fork
  wheel; its kernel warmup imports `set_autotune_process_group`, which the
  pinned flashinfer 0.6.14 does not provide. Restore the pinned wheel
  (`$MINT_BASE_DIR/libs/wheel/vllm-0.26.0-cp38-abi3-linux_x86_64.whl`,
  sha256 `9fc74fa9…`) and re-apply `[tool.mint.patches]`.
- The sampler is served in **BF16** here (`vllm/profiles/dev-bf16.toml`), not
  the repo default FP8: the trainer and the sampler must read the same
  checkpoint or the IS ratio carries a quantization gap.

## Tinker loss alignment (2026-10-08)

One fixed 2-datum batch through
`forward_backward(loss_fn="importance_sampling")` on both backends
(`Qwen/Qwen3.6-35B-A3B`, rank 8):

| quantity | mint mlite | Tinker platform | delta |
| --- | --- | --- | --- |
| `loss:sum` (batch) | -30.526360 | -30.523950 | **-2.4e-3 (rel 7.9e-5)** |
| datum[0] loss sum | -17.282518 | -17.140564 | -1.4e-1 (rel 8.3e-3) |
| datum[1] loss sum | -13.243843 | -13.383386 | +1.4e-1 (rel 1.0e-2) |
| `ratio:mean` | 0.847954 | (not reported) | — |

The aggregate — the quantity the loss is defined on — agrees to 7.9e-5
relative. The per-datum split differs by ~1% because each token's ratio is an
`exp()` of a logprob that differs in the last bf16 bits between backends; the
per-datum errors are opposite-signed and cancel in the sum. Per the project's
own noise floor ("0.1-level bitwise logprob differences are NOT bugs"), that is
alignment, not a defect.

## Runtime

### Measured on the H20-3e dev stack (2026-10-08)

One-step smoke (`--groups-per-batch 2 --group-size 2`, rank 32, rank-32 LoRA,
`importance_sampling`):

```
step=1 reward_mean=1.0 format_rate=1.0 loss_mean=0.0 ratio_mean=0.99990
       datums=4 trajectories=4 step_seconds=66.9
```

Read that carefully: `ratio_mean ≈ 1` is the health signal — the trainer's
policy reproduces the sampler's rollout policy, so the IS weights are unbiased.
`loss_mean == 0` is **not** a failure: both groups answered every member
correctly, so every in-group advantage was 0 (a flat group carries no signal).
GPQA-Diamond may simply be easy for this model, which is exactly what the
reward column of a longer run tells you.

### 10-step validation run (2026-10-08, `artifacts/runs/grpo-8x4-10step`)

8 groups × 4 samples, rank 32, rollouts capped at 32768 tokens (the 131072
port default makes steps impractical — see README), final eval on 64 questions
with the full 131072 per-request budget:

```
step  reward   format  loss:mean  ratio:mean  grad_norm  secs
 1    0.9688   1.000   +0.0239    0.99875     12958       211
 2    0.7812   0.969   +0.0418    0.99833     27426       466
 3    0.7500   1.000   +0.0058    0.99818     13296       234
 4    0.8125   1.000   +0.0137    0.99873     11349       306
 5    0.8125   0.969   -0.0550    0.99845     15626       567
 6    0.9375   1.000   +0.0072    0.99863      8517       443
 7    0.8125   0.969   -0.0315    0.99832     16076       527
 8    1.0000   1.000    0.0000    0.99928         0       271
 9    0.9375   1.000   -0.0153    0.99866     14390       455
10    0.6562   0.969   -0.0162    0.99905     13610       535
```

Final eval: `accuracy=0.875` (64 questions), `format_rate=1.0`.
Checkpoint: `tinker://…/weights/gpqa-diamond-grpo-step-000010`.

Reading the table: `ratio_mean` hugging 1.0 the whole run is the headline —
the IS weights stay unbiased across 10 optimizer steps. `loss:mean` is the
token-weighted mean of an advantage-weighted SUM, so ±0.05 is a normal
magnitude; `grad_norm` is the pre-clip global norm (grad_clip_norm=0, the
Tinker default) and is large because losses are token-level sums — read it for
*stability*, not size. Steps with all-correct groups (step 8) have zero
advantage and zero gradient by construction. Reward varies with the cyclic
8-row window, not with learning; 10 steps are not enough to see a trend.

- SDK: `import mint` (MinT). `/env`: `MINT_BASE_URL`, `MINT_API_KEY` from
  `../../.env.example` copied to `.env`.
- Model: `Qwen/Qwen3.6-35B-A3B` by default; any LoRA-trainable model works.
- Trainer side must advertise `importance_sampling` (mlite and fsdp2 do).
- Rollout needs per-token logprobs: `SampledSequence.logprobs`. If a sampler
  returns `None` there, `build_datums_for_group` **skips** those trajectories
  rather than fabricating zeros — a step with zero usable datums fails loud
  instead of calling `optim_step` on noise.

## GRPO specifics

| Piece | Decision |
| --- | --- |
| Advantage | in-group z-score: `(r - mean) / (std + 1e-6)` |
| Loss fn | `importance_sampling` (the datum's weights carry the signed advantage) |
| Datum layout | `model_input = (prompt + response)[:-1]`; `target_tokens` right-shifted; `logprobs`/`advantages`/`weights` zero-padded over the prompt span |
| Weight sync | after every step, `save_weights_and_get_sampling_client()` re-exports so the next rollout uses the updated policy |
| Option order | randomly permuted **once per group**, shared by every sample in it |
| Flat group | all-equal rewards ⇒ all-zero advantages ⇒ zero gradient. Expected, not a bug |

## Optimizer contract

`optim_step_async` sends `types.AdamParams(learning_rate=…)` and nothing else,
so the SDK defaults apply: `beta1=0.9 beta2=0.95 eps=1e-12 weight_decay=0.0
grad_clip_norm=0.0` (verified in the installed SDK's `OptimStepRequest`). Those
are Tinker's defaults — torch's `beta2=0.999 / eps=1e-8` would be a silent
divergence. `grad_clip_norm=0.0` means **no clipping**, so the reported
`grad_norm` is the PRE-clip global L2 norm.

That number is large (order 1e3-1e4 here) and that is expected, not alarming:
losses are token-level SUMS (LOSS-SUM), so a ~5k-token trajectory with
advantage ≈ ±1 sums to ~5k, and the gradient scales with it. Read `grad_norm`
for *stability across steps* (same order, no NaN/Inf), never as an absolute
health threshold.

## Data layout

```
data/
├── sources.yaml        # provenance, split rules, overlap policy
├── train/{full,smoke}.csv
└── eval/{full,smoke}.csv
```

## Artifacts

```
artifacts/runs/<mode>-<timestamp>/
├── run.json            # config + metrics + sampler_path/state_path
├── eval/metrics.json
├── train/metrics.jsonl     # one row per step
├── train/rollouts.jsonl    # per-group detail (step, rewards, advantages, previews)
└── train/checkpoints.jsonl # when --save-state-every-steps > 0
```

`latest/` is the interactive scratch default; formal runs pass an explicit
`--log-path`.
