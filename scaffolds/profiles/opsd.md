# OPSD Profile

Online Policy Self-Distillation (OPSD) training layered on a stable eval baseline.

## Where this profile sits

- Extends `scaffolds/profiles/eval.md` (eval baseline must be stable first)
- Reuses SFT/GRPO shared training client helpers from `scaffolds/single_file_experiment/naming.md`
- Reference implementation: `experiments/opsd-aime`
- Loss function: `importance_sampling` (same as GRPO)

## Algorithm overview

OPSD trains a student model by distilling per-token advantages from a teacher model's logprobs:

1. Student generates a response to a training prompt
2. Teacher scores the full sequence (teacher prompt + student response) to produce per-token logprobs
3. Per-token advantages = `teacher_logprob - student_logprob`
4. Optional outcome-guided scaling: scale advantages for incorrect responses
5. Train with `importance_sampling` loss using the computed advantages

Unlike standard GRPO which uses group rollouts + external reward functions, OPSD uses a single student sample per prompt and derives advantages from logprob differences between teacher and student.

## Concepts

| Term | Meaning |
|------|---------|
| `student_model` | The model being trained; generates responses and receives gradient updates |
| `teacher_model` | Fixed or dynamic model that provides reference logprobs for advantage computation |
| `teacher_reason_first` | Teacher generates reasoning before scoring (improves logprob quality) |
| `advantage` | Per-token signal: `teacher_logprob - student_logprob`; positive = teacher prefers this token |
| `rollout_filter` | Optional filter on student responses before training (e.g., `correct_only`) |
| `advantage_neg_scale` | Scale factor for negative advantages (soft AOPD approximation; <1.0 dampens disagreement) |
| `incorrect_advantage_scale` | Scale factor for advantages on incorrect responses (outcome-guided) |

## CLI additions

OPSD-specific flags beyond the shared eval baseline:

```
--teacher-model           Teacher model name (defaults to --base-model)
--teacher-strategy        "fixed" or "dynamic" (default: fixed)
--teacher-reason-first    Teacher reasons before scoring (default: True)
--teacher-reason-max-tokens  Max tokens for teacher reasoning (default: 4096)
--train-steps             Number of training steps (default: 100)
--train-batch-size        Rows per step (default: 32)
--train-temperature       Student sampling temperature (default: 1.1)
--train-top-p             Student sampling top-p (default: 0.95)
--train-top-k             Student sampling top-k (default: 20)
--train-max-tokens        Max response tokens (default: 1024)
--rollout-filter-mode     "none" or "correct_only" (default: none)
--advantage-neg-scale     Scale for negative advantages (default: 1.0)
--incorrect-advantage-scale  Scale for incorrect response advantages (default: 1.0)
```

Shared flags reused from GRPO/SFT:
```
--rank, --learning-rate, --grad-clip
--eval-every, --save-every, --train-metrics-every, --train-print-every
--max-concurrent-requests, --load-checkpoint-path
```

## Functions to wire or customize

### Standard adapters (same names as all experiments)

```python
def normalize_eval_rows(eval_specs, *, eval_limit) -> list[dict[str, Any]]
def normalize_train_rows(path) -> list[dict[str, Any]]
def build_eval_messages(row) -> list[dict[str, str]]
def compute_eval_metrics(predictions, eval_config) -> dict[str, Any]
def run_dry_run(args, *, eval_rows, overlap) -> int
async def run_eval(...) -> tuple[list[dict], list[dict], dict[str, Any]]
async def run_train(...) -> dict[str, Any]
async def main_async(args) -> int
```

### OPSD-specific helpers

```python
async def build_opsd_datum(
    *,
    student_sampling_client: Any,
    teacher_sampling_client: Any,
    tokenizer: Any,
    row: dict[str, Any],
    args: argparse.Namespace,
    sample_seed: int,
) -> tuple[types.Datum, dict[str, Any]] | None
```

The OPSD row→datum adapter. Async because it requires sampling from both student and teacher. Returns `None` when the student produces no response tokens. This is the OPSD equivalent of GRPO's `build_grpo_datums_from_rollout_groups`.

```python
def build_student_messages(row) -> list[dict[str, str]]
```

Constructs the student prompt from a train/eval row. Typically `build_eval_messages` delegates to this.

```python
def build_teacher_messages(row) -> list[dict[str, str]]
```

Constructs the teacher prompt (includes reference solution for logprob scoring).

```python
def grade_math_answer(predicted, ground_truth) -> bool
```

OPSD's grading function — the equivalent of SFT's `grade_assistant_text` and GRPO's `reward_from_response`. Used for rollout filtering and metric computation.

```python
def aggregate_eval_metrics(per_dataset_metrics) -> dict[str, Any]
```

Cross-dataset metric aggregation (e.g., AIME-only averaging across AIME2024/2025/2026).

### Shared training infrastructure (reused from SFT/GRPO)

Same names and semantics as `naming.md`:
- `create_training_client`, `load_training_state_with_optimizer`, `save_training_state`
- `save_sampler_checkpoint`, `checkpoint_save_names`, `build_state_save_name`
- `get_last_resumable_checkpoint`, `validate_resume_contract`
- `should_record_train_metrics_row`, `should_print_train_step`

## Section placement

| Section | Contains |
|---------|----------|
| Constants/config | Prompts, regex, answer normalization rules |
| Infrastructure helpers | Standard shared helpers (same as other experiments) |
| Resume/checkpoint | `get_last_resumable_checkpoint`, `validate_resume_contract` |
| Math/answer parsing | `grade_math_answer`, `extract_boxed_answer`, `normalize_answer` |
| Prompt building | `build_student_messages`, `build_teacher_messages`, `build_eval_messages` |
| Eval metrics | `compute_eval_metrics`, `aggregate_eval_metrics` |
| Eval execution | `run_eval`, sampling helpers |
| Training | `build_opsd_datum`, `run_train` |
| Entrypoint | `main_async`, `main` |

## Resume support

Same directory-driven resume as GRPO:
- `get_last_resumable_checkpoint(log_path)` scans `train/checkpoints.jsonl`
- Checkpoint rows carry `completed_steps` and `next_step`
- `validate_resume_contract` rejects mismatched run-defining args
- `--load-checkpoint-path` starts a fresh run from saved weights only

## Append-only streams

```text
<run-dir>/
├── run.json
├── console.log
├── eval/
│   ├── examples.jsonl
│   ├── predictions.jsonl
│   ├── metrics.json
│   └── periodic.jsonl          # periodic eval during training
└── train/
    ├── metrics.jsonl           # per-step: loss, advantage stats, accuracy, timing
    ├── batches.jsonl           # per-step: prompt previews and batch metadata
    └── checkpoints.jsonl       # checkpoint registry with state_path + sampler_path
```

Streams are truncated on fresh starts and preserved on same-run resume (same behavior as GRPO).

## Differences from GRPO

| Aspect | GRPO | OPSD |
|--------|------|------|
| Samples per prompt | N (group rollout) | 1 (single student sample) |
| Advantage source | Group-normalized reward | Per-token teacher-student logprob difference |
| Reward function | External `reward_from_response` | Implicit in teacher logprobs |
| Datum construction | Synchronous batch | Async per-row (needs sampling clients) |
| Loss function | `importance_sampling` | `importance_sampling` (same) |
| Rollout logs | `train/rollouts.jsonl` + `train/failures.jsonl` | Not used (single sample, no group structure) |

## README result reporting

Follow the standard measured-run evidence bundle. OPSD-specific fields to include:

```
- Base model, teacher model, teacher strategy
- train_steps, train_batch_size, learning_rate, rank
- rollout_filter_mode, advantage_neg_scale, incorrect_advantage_scale
- Primary metric: full-AIME mean@N (N = eval_num_samples)
- Wall-clock timing and max_concurrent_requests
```
