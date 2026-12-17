"""The toolkit's executable manual: one synchronous RL step, flat, against the offline fake backend.

The block between the two markers is the example in ``README.md``, character for character
(``tests/architecture/test_docs_sync.py`` checks that, and runs the README's copy). Swap
``FakeServiceClient()`` for ``create_service_client()`` and the toy runner for a real task, and the same
lines talk to MinT.
"""

from __future__ import annotations

# --- README example: start ---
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
# --- README example: end ---


from mint_cookbook.rl.types import RolloutTask  # noqa: E402
from mint_cookbook.runtime import FakeServiceClient, PlainDatum, forward_async  # noqa: E402

TASK = RolloutTask("toy", {"question": "Pick a token."})


def even_first_token(tokens):
    return float(tokens[0] % 2 == 0)


async def test_one_sync_rl_step_updates_once_and_evaluates_the_new_policy():
    service_client = FakeServiceClient(seed=0)
    updates, evaluation = await train_one_step(service_client, ToyRunner(even_first_token), TASK)
    assert updates == 1
    assert service_client._trainers == 1 and len(service_client.reports) == 0
    summary = evaluation.summary
    assert (summary.policy_version, summary.num_total, summary.num_graded) == (1, 1, 1)
    assert evaluation.trajectories[0].turns[0].policy_version == 1  # the evaluation sampled the new snapshot
    assert summary.mean_reward in (0.0, 1.0) and summary.num_infra_failures == 0


async def test_a_zero_variance_group_makes_no_update_and_publishes_nothing():
    updates, evaluation = await train_one_step(FakeServiceClient(seed=0), ToyRunner(lambda tokens: 1.0), TASK)
    assert updates == 0
    assert evaluation.summary.policy_version == 0 and evaluation.summary.pass_at_1 == 1.0


async def test_training_moves_the_policy_toward_the_rewarded_tokens():
    """Not one step but six of the same lines: the reward the fake policy earns goes up."""
    service_client = FakeServiceClient(seed=0)
    runner, config = ToyRunner(even_first_token), algo.OffPolicyConfig()
    trainer = await create_trainer(service_client, "fake-model", rank=8)
    sampler = await create_sampler(service_client, base_model="fake-model")
    rewards = []
    for version in range(6):
        group = (await run_group(runner, TASK, sampler, version, 16, group_id=f"g{version}")).group
        advantages = algo.compute_group_advantages(group)
        rewards.append(advantages.reward_mean)
        if advantages.zero_variance:
            continue
        datums = algo.build_minibatch_datums([(group, advantages)], config)
        await forward_backward_async(trainer, datums, config.loss_fn, algo.build_loss_fn_config(config))
        await optim_step_async(trainer, learning_rate=1e-4)
        sampler = (await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0)).sampler
    assert rewards[-1] > rewards[0]


async def test_sft_cross_entropy_and_forward_only_use_the_same_primitives():
    """The base is not RL-shaped: a supervised datum trains through the same two calls."""
    trainer = await create_trainer(FakeServiceClient(), "fake-model", rank=8)
    prompt = renderer.render_prompt([{"role": "user", "content": "2+2="}])
    tokens = [*prompt, *renderer.encode("4"), *renderer.stop_token_ids]
    weights = [0.0] * (len(prompt) - 1) + [1.0] * (len(tokens) - len(prompt))  # supervise the answer only
    datum = PlainDatum(model_input=tokens[:-1], loss_fn_inputs={"target_tokens": tokens[1:], "weights": weights})
    before = await forward_async(trainer, [datum], "cross_entropy")
    for _ in range(3):
        await forward_backward_async(trainer, [datum], "cross_entropy")
        await optim_step_async(trainer, learning_rate=1e-4)
    after = await forward_async(trainer, [datum], "cross_entropy")
    assert after.loss_sum < before.loss_sum  # the supervised tokens became more likely
    assert trainer.optim_steps == 3 and len(trainer.fb_calls) == 3  # forward_async accumulated nothing
