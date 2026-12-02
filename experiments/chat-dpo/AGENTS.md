# chat-dpo Agent Notes

This experiment is a self-contained MinT chat-preference DPO line. It reproduces the tinker-cookbook DPO recipe on the `hhh`, `helpsteer3`, and `ultrafeedback` chat-quality preference datasets.
It is not an autoresearch line. Treat `autoresearch.sh` as the single canonical run wrapper for the current recipe, and keep `README.md` as the human-facing result record.

## Local Contract

- Canonical run entrypoint: `bash autoresearch.sh <hhh|helpsteer3|ultrafeedback>`
- Training data: `data/train/<family>/full.jsonl`
- Eval data: `data/eval/<family>/full.jsonl`
- Base model: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- Recipe knobs: `learning_rate=1e-5`, `dpo_beta=0.1`, `batch_size=256`, `num_epochs=1`, `max_steps=0`, `rank=32`, `max_length=8192`, `lr_schedule=linear`
- Cadence knobs: `save_every=20`, `eval_every=0`
- Runtime controls: `max_concurrent_requests=0`, `mint_timeout=600`, `drop_partial_batch`
- Wrapper logging: explicit `--log-path` override supported; wrapper writes `run.log` and prints `RUN_DIR`
- Checkpoint confirmation: rerun eval from a saved sampler with `uv run train.py --eval-only --eval-data data/eval/<family>/full.jsonl --base-model <sampler_path>`; `--load-checkpoint-path` is the fresh weight-only start, not the eval-confirmation path.

## Result Reporting

- Keep measured runs in `README.md` with train config, eval config, primary metrics, wall clock, and artifact path together.
- Maintain `Status: \`checked\`` in the result section only when the reported run is actually checked.
- If `README.md` and wrapper behavior diverge, update them together.

## Family Notes

- `hhh` overlaps between train/full and eval/full were audited and require explicit overlap handling.
- `helpsteer3` also has prompt overlap and should not be treated as a trivial concat of upstream splits.
- `ultrafeedback` is the cleanest family split-wise, but still uses the same wrapper contract for consistency.

## Guardrails

- Do not reintroduce `family_experiment.sh` or `tinker_recipe.sh`.
- Do not turn this into an autoresearch protocol; keep search policy out of this file.
- Keep `README.md` aligned with the wrapper and result status.
