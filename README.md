# mint-cookbook

Building blocks and data contracts for training and RL on MinT, and the recipes built from them.
`src/mint_cookbook/` is a toolkit over the `mind-recursive` SDK: pure data types, pure functions and
single-call primitives. It holds no training loop. A loop is the flat code below, owned by its recipe.

```sh
uv sync --extra dev                    # mind-recursive and the dev tools, from PyPI
uv run ruff check . && uv run pytest   # offline: no credentials, no MinT endpoint
uv run mint-obs --demo                 # read-only run viewer on 127.0.0.1 (your runs: --runs-dir <dir>)
```

## One synchronous RL step

Sample a group, score it, update once, publish, evaluate. `tests/smoke/test_sync_rl.py` runs these lines offline:

```python
from mint_cookbook.eval import evaluate_tasks
from mint_cookbook.render import SimpleTextRenderer
from mint_cookbook.rl import algo
from mint_cookbook.rl.rollout import run_group
from mint_cookbook.rl.types import Outcome, Trajectory
from mint_cookbook.runtime import (
    create_sampler,
    create_trainer,
    forward_backward_async,
    optim_step_async,
    publish_sampler_weights,
    sample_tokens_async,
)

SAMPLING = {"max_tokens": 4, "temperature": 1.0, "top_p": 1.0}  # raw sampling: ratio losses require it
renderer = SimpleTextRenderer()


class ToyRunner:
    """Task code: render a prompt, sample, grade. ``reward`` maps the sampled tokens to a score."""

    def __init__(self, reward):
        self.reward = reward

    async def run(self, task, sampler, policy_version, rollout_idx):
        prompt = renderer.render_prompt([{"role": "user", "content": task.payload["question"]}])
        sampled = await sample_tokens_async(sampler, prompt, SAMPLING)
        return Trajectory.single_turn(
            task.task_id, f"{task.task_id}/{rollout_idx}", prompt_ids=prompt, response_ids=sampled.tokens,
            logprobs=sampled.logprobs, outcome=Outcome.verdict(self.reward(sampled.tokens)),
            stop_reason=sampled.stop_reason, policy_version=policy_version, sampling_params=SAMPLING)


async def train_one_step(service_client, runner, task, *, model="fake-model", group_size=8):
    config = algo.OffPolicyConfig()  # importance sampling, no masking
    trainer = await create_trainer(service_client, model, rank=8)
    sampler, version, updates = await create_sampler(service_client, base_model=model), 0, 0
    group = (await run_group(runner, task, sampler, version, group_size)).group  # sample and score
    advantages = algo.compute_group_advantages(group) if group else None  # GRPO, one advantage per episode
    if advantages and not advantages.zero_variance:  # equal rewards carry no signal: no update
        datums = algo.build_minibatch_datums([(group, advantages)], config, token_reduction="batch_token_mean")
        await forward_backward_async(trainer, datums, config.loss_fn, algo.build_loss_fn_config(config))
        await optim_step_async(trainer, learning_rate=1e-4)
        published = await publish_sampler_weights(trainer, version + 1, warmup_prompt_ids=[1], ready_delay_s=0)
        sampler, version, updates = published.sampler, version + 1, updates + 1
    evaluation = await evaluate_tasks([task], runner, sampler, policy_version=version)
    return updates, evaluation

import asyncio
from mint_cookbook.rl.types import RolloutTask
from mint_cookbook.runtime import FakeServiceClient
task = RolloutTask("toy", {"question": "Pick a token."})
print(asyncio.run(train_one_step(FakeServiceClient(), ToyRunner(lambda tokens: float(tokens[0] % 2 == 0)), task)))
```

On real MinT, export `MIND_RECURSIVE_API_KEY` (and `MIND_RECURSIVE_BASE_URL` for a non-default origin) and pass `create_service_client()` instead of `FakeServiceClient()`. The direct-MinT `MINT_API_KEY` is never read. Trainers and samplers both take the canonical Model Catalog name (including deployment suffixes such as `org/Model:1M`), `sample_tokens_async` dispatches to `DeploymentSampler` (`POST /v1/completions` over managed deployments via `DeploymentLifecycleManager`) or `sample_stream_async` (`/generate`, 64-connection pool; `stream=False` falls back to `sample_async`), and a step that has just saved its weights publishes that save (`existing_weights_path`) instead of exporting again: see "MinT constraints" in `docs/architecture.md`.

## Layout

| Path | Purpose |
| --- | --- |
| `src/mint_cookbook/` | the package (`runtime`, `render`, `rl`, `eval`, `obs`); the only thing in the wheel. `src/mint_cookbook/render/` is its light renderer protocol with `HFChatRenderer` and `SimpleTextRenderer`: no heavy core dependency. `src/mint_cookbook/obs/viewer/` is `mint-obs`, a local dashboard (standard library only) that reads the run directories `RunWriter` writes and never writes to them |
| `render/` | `mint-render`, a standalone package maintained independently with its own `render/pyproject.toml` and lock file: model-family renderers (GLM5.2/5.3, DeepSeek-V4.1, Qwen3.5/3.8/4) and contract tests. Decoupled from `src/mint_cookbook/` and not shipped in the `mint-cookbook` wheel |
| `recipes/` | graduated recipes, reproduced on real MinT; rules in `recipes/README.md` |
| `experiments/` | incubator, free-form control flow; rules in `experiments/README.md` |
| `tests/` | offline suite: `tests/unit/`, `tests/architecture/`, `tests/smoke/` |
| `docs/architecture.md` | layering, MinT constraints, data and observation contracts, review rules |

## Rules

- Read `AGENTS.md` (`CLAUDE.md` links to it) before changing or publishing files.
- Real client data, PII, and credentials never enter this repository.
