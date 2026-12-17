"""rl.rollout: stateless ``run_rollout`` / ``run_group``; infra failures retried, bugs raised."""

from __future__ import annotations

import asyncio
import inspect

import pytest

from mint_cookbook.obs import trace as obs_trace
from mint_cookbook.render import RenderError
from mint_cookbook.rl import rollout
from mint_cookbook.rl.rollout import GroupResult, is_fatal_rollout_error, run_group, run_rollout
from mint_cookbook.rl.types import Outcome, OutcomeStatus, RolloutGroup, RolloutTask, Trajectory
from mint_cookbook.runtime.client import MintCallTimeoutError
from mint_cookbook.runtime.fake import FakeBadRequestError, FakeRequestFailedError

TASK = RolloutTask("task-1", {"question": "q"})


def graded(task, rollout_idx, reward=1.0, version=0) -> Trajectory:
    return Trajectory.single_turn(task.task_id, f"{task.task_id}/own-{rollout_idx}", prompt_ids=[1, 2],
                                  response_ids=[3], logprobs=[-0.1], outcome=Outcome.verdict(reward),
                                  policy_version=version, stop_reason="length")


class ScriptedRunner:
    """``script[rollout_idx]`` is a list of results, one per attempt: an exception to raise, an
    ``OutcomeStatus`` to return as a failed trajectory, or a reward."""

    def __init__(self, script):
        self.script, self.attempts = script, {}

    async def run(self, task, sampler, policy_version, rollout_idx):
        attempt = self.attempts.get(rollout_idx, 0)
        self.attempts[rollout_idx] = attempt + 1
        steps = self.script.get(rollout_idx, [1.0])
        step = steps[min(attempt, len(steps) - 1)]
        await asyncio.sleep(0)
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, OutcomeStatus):
            return Trajectory.failed(task.task_id, f"own-{rollout_idx}", "scripted", step)
        return graded(task, rollout_idx, step, policy_version)


class SpyTracer:
    def __init__(self):
        self.spans = []

    def complete(self, name, cat, start, end=None, *, tid=0, **args):
        self.spans.append((name, cat, tid, args))


# ===== Fatal vs transient =====


@pytest.mark.parametrize("exc", [AssertionError("bug"), KeyError("answer"), TypeError("bug"), ValueError("bad"),
                                 AttributeError("x"), IndexError("x"), RenderError("2 BOS"), RuntimeError("unknown"),
                                 FakeBadRequestError("400: prompt too long")])
def test_unknown_and_programming_errors_are_fatal(exc):
    assert is_fatal_rollout_error(exc)


@pytest.mark.parametrize("exc", [MintCallTimeoutError("deadline"), TimeoutError(), ConnectionResetError(),
                                 FakeRequestFailedError("worker died", category="server")])
def test_infrastructure_failures_are_not_fatal(exc):
    assert not is_fatal_rollout_error(exc)


# ===== run_rollout =====


async def test_a_graded_rollout_is_returned_after_one_attempt_with_the_runners_own_id():
    runner = ScriptedRunner({})
    trajectory = await run_rollout(runner, TASK, None, 4, 0)
    assert trajectory.is_verdict and trajectory.rollout_id == "task-1/own-0" and runner.attempts == {0: 1}
    assert trajectory.max_policy_version == 4
    stamped = await run_rollout(runner, TASK, None, 4, 1, rollout_id="mine")
    assert stamped.rollout_id == "mine"


async def test_a_transient_error_is_retried_and_then_succeeds():
    runner = ScriptedRunner({0: [MintCallTimeoutError("deadline"), FakeRequestFailedError("oom", category="server"),
                                 0.5]})
    trajectory = await run_rollout(runner, TASK, None, 0, 0)
    assert trajectory.reward == 0.5 and runner.attempts == {0: 3}


async def test_exhausted_retries_return_an_infra_failure_never_a_zero_reward():
    runner = ScriptedRunner({0: [MintCallTimeoutError("sample did not return")]})
    trajectory = await run_rollout(runner, TASK, None, 0, 0, max_infra_retries=1)
    assert runner.attempts == {0: 2}
    assert trajectory.outcome.status is OutcomeStatus.INFRA_FAILURE and trajectory.reward is None
    assert trajectory.rollout_id == "task-1/r000" and trajectory.turns == []
    assert "MintCallTimeoutError: sample did not return" in trajectory.outcome.detail


async def test_an_infra_failure_returned_by_the_runner_is_retried_too_and_no_verdict_is_not():
    returned = ScriptedRunner({0: [OutcomeStatus.INFRA_FAILURE, 1.0]})
    assert (await run_rollout(returned, TASK, None, 0, 0)).reward == 1.0 and returned.attempts == {0: 2}
    ungraded = ScriptedRunner({0: [OutcomeStatus.NO_VERDICT, 1.0]})
    trajectory = await run_rollout(ungraded, TASK, None, 0, 0)
    assert trajectory.outcome.status is OutcomeStatus.NO_VERDICT and ungraded.attempts == {0: 1}


@pytest.mark.parametrize("exc", [KeyError("answer"), AssertionError("bug"), TypeError("bug"),
                                 FakeBadRequestError("400: no")])
async def test_a_fatal_error_propagates_on_the_first_attempt(exc):
    runner = ScriptedRunner({0: [exc]})
    with pytest.raises(type(exc)):
        await run_rollout(runner, TASK, None, 0, 0)
    assert runner.attempts == {0: 1}


async def test_cancellation_passes_through():
    class Hangs:
        async def run(self, task, sampler, policy_version, rollout_idx):
            await asyncio.Event().wait()

    job = asyncio.ensure_future(run_rollout(Hangs(), TASK, None, 0, 0))
    await asyncio.sleep(0)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job


async def test_zero_retries_is_allowed_and_a_negative_budget_is_refused():
    runner = ScriptedRunner({0: [TimeoutError()]})
    assert not (await run_rollout(runner, TASK, None, 0, 0, max_infra_retries=0)).is_verdict
    assert runner.attempts == {0: 1}
    with pytest.raises(ValueError, match="max_infra_retries"):
        await run_rollout(runner, TASK, None, 0, 0, max_infra_retries=-1)


async def test_every_attempt_is_traced_with_its_outcome():
    tracer = SpyTracer()
    runner = ScriptedRunner({2: [TimeoutError("slow"), 0.25]})
    await run_rollout(runner, TASK, None, 7, 2, tracer=tracer, trace_lane="eval", trace_tid=5)
    assert [(name, cat, tid) for name, cat, tid, _ in tracer.spans] == [("rollout", "eval", 5)] * 2
    first, second = (args for *_, args in tracer.spans)
    assert (first["attempt"], first["outcome"], first["reward"], first["stop_reason"]) == (0, "infra_failure", None,
                                                                                         None)
    assert (second["attempt"], second["outcome"], second["reward"], second["stop_reason"]) == (1, "verdict", 0.25,
                                                                                             "length")
    assert (second["policy_version"], second["prompt_tokens"], second["output_tokens"]) == (7, 2, 1)


# ===== run_group =====


async def test_a_group_of_graded_rollouts_gets_unique_ids_under_the_group_id():
    result = await run_group(ScriptedRunner({i: [float(i)] for i in range(4)}), TASK, None, 3, 4)
    assert isinstance(result, GroupResult) and isinstance(result.group, RolloutGroup)
    assert result.group.group_id == "task-1@v3" and result.group.task_id == "task-1"
    assert [t.rollout_id for t in result.group.trajectories] == [f"task-1@v3/r{i:03d}" for i in range(4)]
    assert [t.reward for t in result.group.trajectories] == [0.0, 1.0, 2.0, 3.0]
    assert result.observed == result.group.trajectories and result.ungraded == [] and result.drop_reason is None
    named = await run_group(ScriptedRunner({}), TASK, None, 0, 2, group_id="batch7/g2")
    assert [t.rollout_id for t in named.group.trajectories] == ["batch7/g2/r000", "batch7/g2/r001"]


async def test_ungraded_rollouts_are_left_out_of_the_group_but_stay_observed():
    script = {0: [1.0], 1: [OutcomeStatus.NO_VERDICT], 2: [TimeoutError()], 3: [0.0]}
    result = await run_group(ScriptedRunner(script), TASK, None, 0, 4, max_infra_retries=0)
    assert [t.reward for t in result.group.trajectories] == [1.0, 0.0]
    assert [t.outcome.status.value for t in result.observed] == ["verdict", "no_verdict", "infra_failure", "verdict"]
    assert [t.rollout_id for t in result.ungraded] == ["task-1@v0/r001", "task-1@v0/r002"]
    assert result.drop_reason is None


async def test_too_few_graded_rollouts_drop_the_group_and_still_report_everything_observed():
    script = {0: [1.0], 1: [OutcomeStatus.NO_VERDICT], 2: [OutcomeStatus.NO_VERDICT]}
    result = await run_group(ScriptedRunner(script), TASK, None, 0, 3)
    assert result.group is None and result.drop_reason == "1 of 3 rollouts graded, 2 needed"
    assert len(result.observed) == 3 and result.observed[0].reward == 1.0  # the graded one is not lost
    assert len(result.ungraded) == 2


async def test_min_group_size_is_capped_at_the_group_size():
    result = await run_group(ScriptedRunner({}), TASK, None, 0, 1)
    assert result.group is not None and len(result.group.trajectories) == 1
    with pytest.raises(ValueError, match="positive"):
        await run_group(ScriptedRunner({}), TASK, None, 0, 0)


async def test_a_shared_semaphore_bounds_concurrency():
    in_flight, peak = 0, 0

    class Counting:
        async def run(self, task, sampler, policy_version, rollout_idx):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.001)
            in_flight -= 1
            return graded(task, rollout_idx)

    semaphore = asyncio.Semaphore(2)
    results = await asyncio.gather(run_group(Counting(), TASK, None, 0, 4, semaphore=semaphore, group_id="a"),
                                   run_group(Counting(), TASK, None, 0, 4, semaphore=semaphore, group_id="b"))
    assert peak == 2 and all(len(result.group.trajectories) == 4 for result in results)


async def test_a_fatal_error_cancels_the_rest_of_the_group_and_propagates():
    cancelled = []

    class OneBug:
        async def run(self, task, sampler, policy_version, rollout_idx):
            if rollout_idx == 0:
                await asyncio.sleep(0)
                raise KeyError("answer")
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(rollout_idx)
                raise

    with pytest.raises(KeyError):
        await run_group(OneBug(), TASK, None, 0, 3)
    assert sorted(cancelled) == [1, 2]


async def test_group_rollouts_are_traced_on_their_own_rows():
    tracer = SpyTracer()
    await run_group(ScriptedRunner({}), TASK, None, 0, 3, tracer=tracer)
    assert sorted(tid for _, _, tid, _ in tracer.spans) == [0, 1, 2]
    assert {cat for _, cat, _, _ in tracer.spans} == {"rollout"}


# ===== Structure =====


def test_the_local_tracer_protocol_is_the_same_method_as_the_obs_one():
    """``rl`` may not import ``obs``, so the protocol is declared twice; this keeps the two identical."""
    local = inspect.signature(rollout.Tracer.complete)
    assert local == inspect.signature(obs_trace.Tracer.complete)
    recorder = inspect.signature(obs_trace.TraceRecorder.complete)
    assert list(recorder.parameters) == list(local.parameters)
    assert all(recorder.parameters[name].kind == param.kind for name, param in local.parameters.items())


def test_rollout_collection_is_stateless():
    """Iron rule 2: no producer, buffer or version manager in the package; two functions and a result."""
    public = {name for name, member in vars(rollout).items()
              if inspect.isclass(member) and member.__module__ == rollout.__name__}
    assert public == {"Tracer", "GroupResult"}
    assert not any(word in inspect.getsource(rollout) for word in ("Producer", "Buffer", "VersionManager", "Queue"))
    for function in (run_rollout, run_group):  # results are returned, never pushed through a hook
        names = list(inspect.signature(function).parameters)
        assert not any(name.startswith("on_") or "callback" in name for name in names), names
