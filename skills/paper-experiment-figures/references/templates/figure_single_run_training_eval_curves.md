# Figure: Single-Run Training and Eval Curves

Figure family: single-run dynamics
Visual form: curve

Use this as the normalized request shape before calling or adapting a single-run curves renderer such as `scripts/plot_training_eval_curves.py`.

Run spec:

- experiment:
- run_dir:
- label:

Figure choice:

- `auto`
- `train-loss`
- `eval-metric`
- `1x2-train-plus-eval`

Output:

- out_dir:
- basename:
- title:
- subtitle:
- style_preset:
- dpi:
- mark_checkpoints: true or false

Artifact check:

- `train/metrics.jsonl` exists:
- `eval/periodic.jsonl` exists:
- `train/checkpoints.jsonl` exists:

Command sketch:

```bash
python scripts/plot_training_eval_curves.py \
  --run-spec <experiment>:<run_dir> \
  --out-dir <out_dir> \
  --basename <basename>
```
