"""eval.runner: one rollout per task through ``run_rollout``; counts first, rates over what was graded."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect

import pytest

from mint_cookbook.eval import EvalResult, EvalSummary, evaluate_tasks, summarize
from mint_cookbook.eval import runner as eval_runner
from mint_cookbook.rl.types import Outcome, OutcomeStatus, RolloutTask, Trajectory
from mint_cookbook.runtime.client import MintCallTimeoutError


def rollout(reward, *, tokens=2, stop_reason="stop", thinking_closed=None, status=None) -> Trajectory:
    if status is not None:
        return Trajectory.failed("t", "r", "scripted", status)
    return Trajectory.single_turn("t", "r", prompt_ids=[1], response_ids=[5] * tokens, logprobs=[-0.1] * tokens,
                                  outcome=Outcome.verdict(reward), stop_reason=stop_reason,
                                  thinking_closed=thinking_closed)


class ScriptedRunner:
    """``script[task_id]``: one entry per attempt (a reward, an OutcomeStatus, or an exception to raise)."""

    def __init__(self, script):
        self.script, self.attempts, self.seen = script, {}, []

    async def run(self, task, sampler, policy_version, rollout_idx):
        attempt = self.attempts.get(task.task_id, 0)
        self.attempts[task.task_id] = attempt + 1
        self.seen.append((task.task_id, sampler, policy_version, rollout_idx))
        steps = self.script.get(task.task_id, [1.0])
        step = steps[min(attempt, len(steps) - 1)]
        await asyncio.sleep(0)
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, OutcomeStatus):
            return Trajectory.failed(task.task_id, "own", "scripted", step)
        return Trajectory.single_turn(task.task_id, "own", prompt_ids=[1], response_ids=[5, 6], logprobs=[-0.1, -0.2],
                                      outcome=Outcome.verdict(step), policy_version=policy_version)


TASKS = [RolloutTask(f"task-{i}") for i in range(4)]

# ===== summarize =====


def test_summary_fields_are_the_contract():
    assert [f.name for f in dataclasses.fields(EvalSummary)] == [
        "policy_version", "num_total", "num_graded", "num_no_verdict", "num_infra_failures", "mean_reward",
        "pass_at_1", "avg_output_tokens", "length_hit_rate", "num_thinking_reported", "thinking_closed_rate"]


def test_rates_are_over_graded_tasks_and_failures_are_counted_not_scored():
    summary = summarize([rollout(1.0, tokens=4), rollout(0.0, tokens=2, stop_reason="length"), rollout(0.5),
                         rollout(None, status=OutcomeStatus.NO_VERDICT),
                         rollout(None, status=OutcomeStatus.INFRA_FAILURE),
                         rollout(None, status=OutcomeStatus.INFRA_FAILURE)], policy_version=3)
    assert (summary.policy_version, summary.num_total, summary.num_graded) == (3, 6, 3)
    assert (summary.num_no_verdict, summary.num_infra_failures) == (1, 2)
    assert summary.mean_reward == pytest.approx(0.5) and summary.pass_at_1 == pytest.approx(1 / 3)
    assert summary.avg_output_tokens == pytest.approx(8 / 3) and summary.length_hit_rate == pytest.approx(1 / 3)


def test_an_empty_denominator_is_none_never_zero():
    nothing = summarize([rollout(None, status=OutcomeStatus.INFRA_FAILURE)])
    assert (nothing.num_total, nothing.num_graded, nothing.num_infra_failures) == (1, 0, 1)
    assert nothing.mean_reward is None and nothing.pass_at_1 is None and nothing.avg_output_tokens is None
    assert nothing.length_hit_rate is None and nothing.thinking_closed_rate is None
    empty = summarize([])
    assert empty.num_total == 0 and empty.mean_reward is None


def test_thinking_closed_rate_counts_only_tasks_that_reported_it():
    summary = summarize([rollout(1.0, thinking_closed=True), rollout(1.0, thinking_closed=False),
                         rollout(1.0, thinking_closed=True), rollout(1.0)])
    assert summary.num_thinking_reported == 3 and summary.thinking_closed_rate == pytest.approx(2 / 3)
    unreported = summarize([rollout(1.0), rollout(0.0)])
    assert unreported.num_thinking_reported == 0 and unreported.thinking_closed_rate is None


def test_pass_threshold_and_metric_lines():
    summary = summarize([rollout(0.6), rollout(0.4)], pass_threshold=0.5)
    assert summary.pass_at_1 == 0.5
    lines = summary.metric_lines()
    assert "METRIC eval_mean_reward=0.5000" in lines and "METRIC eval_num_total=2" in lines
    assert not any("thinking_closed_rate" in line for line in lines)  # None: no line, not a zero
    assert summary.metric_lines("heldout")[0].startswith("METRIC heldout_")
    assert summary.to_dict()["num_graded"] == 2


# ===== evaluate_tasks =====


async def test_evaluation_runs_every_task_once_in_task_order():
    runner = ScriptedRunner({"task-1": [0.0]})
    result = await evaluate_tasks(TASKS, runner, "sampler", policy_version=5)
    assert isinstance(result, EvalResult) and isinstance(result.summary, EvalSummary)
    assert [t.task_id for t in result.trajectories] == [task.task_id for task in TASKS]
    assert [t.rollout_id for t in result.trajectories] == [f"task-{i}/eval" for i in range(4)]
    assert sorted(runner.seen) == [(f"task-{i}", "sampler", 5, 0) for i in range(4)]
    assert result.summary.mean_reward == 0.75 and result.summary.policy_version == 5


async def test_evaluation_follows_the_training_rule_for_failures():
    runner = ScriptedRunner({"task-0": [MintCallTimeoutError("slow"), 1.0],  # retried, then graded
                             "task-1": [TimeoutError("down")],  # retries run out: an infra failure, not a 0
                             "task-2": [OutcomeStatus.NO_VERDICT]})
    result = await evaluate_tasks(TASKS, runner, None, max_infra_retries=1)
    summary = result.summary
    assert (summary.num_total, summary.num_graded, summary.num_no_verdict, summary.num_infra_failures) == (4, 2, 1, 1)
    assert summary.mean_reward == 1.0 and summary.pass_at_1 == 1.0
    assert runner.attempts == {"task-0": 2, "task-1": 2, "task-2": 1, "task-3": 1}


@pytest.mark.parametrize("exc", [KeyError("answer"), AssertionError("bug"), TypeError("bug")])
async def test_a_bug_in_task_code_is_raised_not_reported_as_a_score(exc):
    with pytest.raises(type(exc)):
        await evaluate_tasks(TASKS, ScriptedRunner({"task-2": [exc]}), None)


async def test_concurrency_is_bounded_and_slots_are_reused_as_trace_rows():
    in_flight, peak, spans = 0, 0, []

    class Counting:
        async def run(self, task, sampler, policy_version, rollout_idx):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.001)
            in_flight -= 1
            return rollout(1.0)

    class Spy:
        def complete(self, name, cat, start, end=None, *, tid=0, **args):
            spans.append((cat, tid))

    result = await evaluate_tasks([RolloutTask(f"t{i}") for i in range(9)], Counting(), None, max_concurrency=3,
                                  tracer=Spy())
    assert peak == 3 and result.summary.num_total == 9
    assert {cat for cat, _ in spans} == {"eval"} and {tid for _, tid in spans} == {0, 1, 2}
    with pytest.raises(ValueError, match="max_concurrency"):
        await evaluate_tasks(TASKS, Counting(), None, max_concurrency=0)


async def test_nothing_is_printed_unless_asked(capsys):
    await evaluate_tasks(TASKS, ScriptedRunner({}), None)
    assert capsys.readouterr().out == ""
    assert inspect.signature(evaluate_tasks).parameters["print_metrics"].default is False
    await evaluate_tasks(TASKS, ScriptedRunner({}), None, print_metrics=True, prefix="heldout")
    out = capsys.readouterr().out
    assert "METRIC heldout_mean_reward=1.0000" in out and "METRIC heldout_num_graded=4" in out


async def test_an_empty_task_list_is_an_empty_summary():
    result = await evaluate_tasks([], ScriptedRunner({}), None)
    assert result.trajectories == [] and result.summary.num_total == 0 and result.summary.mean_reward is None


def test_evaluation_reuses_run_rollout_and_takes_no_callback():
    source = inspect.getsource(eval_runner)
    assert "run_rollout(" in source and "is_fatal_rollout_error" not in source  # the rule lives in one place
    names = list(inspect.signature(evaluate_tasks).parameters)
    assert not any(name.startswith("on_") or "callback" in name for name in names)
