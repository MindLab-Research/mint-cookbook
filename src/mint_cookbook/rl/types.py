"""The RL data contract: ``Outcome`` / ``Turn`` / ``Trajectory`` / ``RolloutGroup``.

One shape for every kind of rollout. A single-turn task is a 1-turn ``Trajectory``; a black-box agent
episode is an N-turn one. One episode has one outcome and, in a group, one advantage, but it is **0..N
token-in / token-out (TITO) segments**, each a contiguous token sequence that trains as one datum::

    segment = turn.prompt_ids + turn.response_ids + next.prompt_ids + next.response_ids + ...

Inside a segment ``Turn.prompt_ids`` holds only the tokens *added* in that turn (the new observation
and generation prompt). A turn with ``starts_segment=True`` begins a new segment and carries its full
prompt: that is what happens when an agent compacts its context, rewrites history, or its chat template
strips earlier ``<think>`` blocks, so the new prompt no longer extends the previous tokens.
``Trajectory.from_calls`` finds those breaks from the model calls themselves; nothing is ever concatenated
across one.

Every field that training reads is a typed field here (``Turn.stale_masked``,
``Trajectory.sampling_params``). ``Trajectory.tags`` is free-form and for observation only: no function in
``rl`` reads it.
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import chain
from typing import Any, NamedTuple, Protocol, runtime_checkable

from ..runtime._packed import PackedRows


class OutcomeStatus(StrEnum):
    VERDICT = "verdict"  # the episode was graded; ``reward`` is meaningful (including 0)
    NO_VERDICT = "no_verdict"  # the episode ran but could not be graded; never treated as reward 0
    INFRA_FAILURE = "infra_failure"  # sampling / sandbox / transport failed; retried, never reward 0


@dataclass(frozen=True)
class Outcome:
    """How an episode ended. A verdict carries a finite reward; anything else carries none.

    The two cannot be mixed: a failure constructed with a reward, or a verdict without a finite one,
    raises here, so "the grader crashed" can never be read as "the answer was wrong".
    """

    status: OutcomeStatus
    reward: float | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", OutcomeStatus(self.status))
        if self.status is OutcomeStatus.VERDICT:
            reward = self.reward
            if isinstance(reward, bool) or not isinstance(reward, int | float) or not math.isfinite(reward):
                raise ValueError(f"a verdict needs a finite reward, got {reward!r}")
            object.__setattr__(self, "reward", float(reward))
        elif self.reward is not None:
            raise ValueError(f"{self.status.value} carries no reward (got {self.reward!r}): a failure is not a score")

    @classmethod
    def verdict(cls, reward: float, detail: str = "") -> Outcome:
        return cls(OutcomeStatus.VERDICT, reward, detail)

    @classmethod
    def no_verdict(cls, detail: str = "") -> Outcome:
        return cls(OutcomeStatus.NO_VERDICT, None, detail)

    @classmethod
    def infra_failure(cls, detail: str = "") -> Outcome:
        return cls(OutcomeStatus.INFRA_FAILURE, None, detail)


@dataclass
class TopKHead:
    """The sampler's top-k candidates, one ``[k]`` row per sampled token (needed for score centering).

    Stored as two ``[tokens, k]`` ``PackedRows``. Rectangular nested sequences are packed on construction;
    ragged rows are refused (pad them first: ``rl.algo.offpolicy.sanitize_topk_head`` does).
    """

    token_ids: PackedRows
    logprobs: PackedRows

    def __post_init__(self) -> None:
        self.token_ids = _pack(self.token_ids, "q")
        self.logprobs = _pack(self.logprobs, "d")
        ids, lps = self.token_ids, self.logprobs
        if (len(ids), ids.width) != (len(lps), lps.width):
            raise ValueError(f"top-k head: token_ids is [{len(ids)}, {ids.width}] but logprobs is "
                             f"[{len(lps)}, {lps.width}]")

    def __len__(self) -> int:
        return len(self.token_ids)


def _pack(rows: Any, typecode: str) -> PackedRows:
    if isinstance(rows, PackedRows):
        return rows
    width = len(rows[0]) if len(rows) else 0
    if any(len(row) != width for row in rows):
        raise ValueError("top-k head rows must all have the same width")
    return PackedRows(typecode, len(rows), width, array(typecode, chain.from_iterable(rows)))


@dataclass
class Turn:
    prompt_ids: list[int]  # tokens appended before this turn's generation; the full prompt when starts_segment
    response_ids: list[int]  # sampled tokens, including a trailing stop token when there is one
    logprobs: list[float]  # behaviour logprob of every response token
    stop_reason: str = "stop"  # "stop" | "length"
    policy_version: int = 0
    topk_head: TopKHead | None = None
    prompt_cache_hit_tokens: int = 0
    latency_s: float = 0.0
    thinking_closed: bool | None = None
    starts_segment: bool = False  # this turn's prompt does not extend the previous tokens: new TITO segment
    stale_masked: bool = False  # sampled by a policy too old to train on: keep the tokens, train with weight 0


@dataclass(frozen=True)
class ModelCall:
    """One model call as an agent harness saw it: the *complete* prompt and what was sampled from it."""

    prompt_ids: Sequence[int]
    response_ids: Sequence[int]
    logprobs: Sequence[float]
    policy_version: int = 0
    topk_head: TopKHead | None = None
    stop_reason: str = "stop"
    prompt_cache_hit_tokens: int = 0
    latency_s: float = 0.0


@dataclass(frozen=True)
class ActionSpan:
    """Tokens ``[start, end)`` of a segment are the response of ``trajectory.turns[turn]``."""

    turn: int
    version: int  # the policy version that sampled them
    start: int
    end: int
    stale_masked: bool = False


class TokenArrays(NamedTuple):
    """One TITO segment as aligned flat views."""

    full_tokens: list[int]
    action_mask: list[int]  # 1 where the policy generated the token, 0 for prompt / observation tokens
    behavior_logprobs: list[float]  # sampler logprob at action positions, 0.0 elsewhere
    spans: list[ActionSpan]  # one per turn of the segment, in order


@dataclass
class Trajectory:
    task_id: str
    rollout_id: str
    turns: list[Turn]
    outcome: Outcome
    # What the sampler was asked for (temperature, top_p, top_k, ...). Ratio losses check it
    # (``rl.algo.offpolicy.check_raw_sampling``); ``None`` means unknown, which those losses refuse.
    sampling_params: Mapping[str, Any] | None = None
    tags: dict[str, Any] = field(default_factory=dict)  # observation only; never read by rl code

    @classmethod
    def single_turn(cls, task_id: str, rollout_id: str, *, prompt_ids: Sequence[int], response_ids: Sequence[int],
                    logprobs: Sequence[float], outcome: Outcome, stop_reason: str = "stop", policy_version: int = 0,
                    topk_head: TopKHead | None = None, prompt_cache_hit_tokens: int = 0, latency_s: float = 0.0,
                    thinking_closed: bool | None = None, sampling_params: Mapping[str, Any] | None = None,
                    tags: Mapping[str, Any] | None = None) -> Trajectory:
        """The single-turn case: one prompt, one response. Same type, same training path as N turns."""
        turn = Turn(prompt_ids=list(prompt_ids), response_ids=list(response_ids), logprobs=list(logprobs),
                    stop_reason=stop_reason, policy_version=policy_version, topk_head=topk_head,
                    prompt_cache_hit_tokens=prompt_cache_hit_tokens, latency_s=latency_s,
                    thinking_closed=thinking_closed)
        return cls(task_id=task_id, rollout_id=rollout_id, turns=[turn], outcome=outcome,
                   sampling_params=sampling_params, tags=dict(tags or {}))

    @classmethod
    def from_calls(cls, calls: Sequence[ModelCall], *, rollout_id: str, task_id: str, outcome: Outcome,
                   sampling_params: Mapping[str, Any] | None = None,
                   tags: Mapping[str, Any] | None = None) -> Trajectory:
        """Build the trajectory of a black-box episode from its model calls, in time order.

        A call whose complete ``prompt_ids`` starts with everything the current segment holds so far
        (its prompts and responses) continues that segment: only the new tokens are stored. Any other
        call (compacted context, rewritten history, a template that dropped earlier reasoning) starts a
        new segment with its complete prompt. Tokens on either side of such a break are never joined:
        the model did not see them as one sequence, so training on them as one would be off-distribution.
        """
        turns: list[Turn] = []
        running: list[int] = []  # the current segment so far
        for index, call in enumerate(calls):
            prompt, response = [int(t) for t in call.prompt_ids], [int(t) for t in call.response_ids]
            if not prompt:
                raise ValueError(f"{rollout_id} call {index}: empty prompt")
            continues = bool(turns) and prompt[:len(running)] == running
            turns.append(Turn(
                prompt_ids=prompt[len(running):] if continues else prompt, response_ids=response,
                logprobs=[float(v) for v in call.logprobs], stop_reason=call.stop_reason,
                policy_version=call.policy_version, topk_head=call.topk_head,
                prompt_cache_hit_tokens=call.prompt_cache_hit_tokens, latency_s=call.latency_s,
                starts_segment=bool(turns) and not continues))
            running = prompt + response
        return cls(task_id=task_id, rollout_id=rollout_id, turns=turns, outcome=outcome,
                   sampling_params=sampling_params, tags=dict(tags or {}))

    @classmethod
    def failed(cls, task_id: str, rollout_id: str, detail: str,
               status: OutcomeStatus = OutcomeStatus.INFRA_FAILURE) -> Trajectory:
        """An episode with nothing to train on: no turns, no reward. A failure is not a zero."""
        return cls(task_id=task_id, rollout_id=rollout_id, turns=[], outcome=Outcome(status, None, detail))

    @property
    def reward(self) -> float | None:
        return self.outcome.reward

    @property
    def is_verdict(self) -> bool:
        return self.outcome.status is OutcomeStatus.VERDICT

    @property
    def min_policy_version(self) -> int:
        return min((turn.policy_version for turn in self.turns), default=0)

    @property
    def max_policy_version(self) -> int:
        return max((turn.policy_version for turn in self.turns), default=0)

    @property
    def num_action_tokens(self) -> int:
        return sum(len(turn.response_ids) for turn in self.turns)

    @property
    def num_prompt_tokens(self) -> int:
        """Prompt tokens as stored: each segment's opening prompt plus the tokens later turns appended."""
        return sum(len(turn.prompt_ids) for turn in self.turns)

    def iter_segments(self) -> list[TokenArrays]:
        """The trajectory's TITO segments, in order: one per run of turns up to the next
        ``starts_segment``. A single-turn or append-only episode gives exactly one; no turns give ``[]``."""
        segments: list[TokenArrays] = []
        for index, turn in enumerate(self.turns):
            if len(turn.logprobs) != len(turn.response_ids):
                raise ValueError(f"{self.rollout_id} turn {index}: {len(turn.logprobs)} logprobs for "
                                 f"{len(turn.response_ids)} response tokens")
            if index == 0 or turn.starts_segment:
                segments.append(TokenArrays([], [], [], []))
            full, mask, logprobs, spans = segments[-1]
            full += turn.prompt_ids
            mask += [0] * len(turn.prompt_ids)
            logprobs += [0.0] * len(turn.prompt_ids)
            start = len(full)
            full += turn.response_ids
            mask += [1] * len(turn.response_ids)
            logprobs += [float(v) for v in turn.logprobs]
            spans.append(ActionSpan(index, turn.policy_version, start, len(full), turn.stale_masked))
        return segments

    def to_token_arrays(self) -> TokenArrays:
        """The one segment of a single-segment trajectory. Raises when there are several (or none): the
        segments were not one token sequence, so there is no flat view to return. Use ``iter_segments``."""
        segments = self.iter_segments()
        if len(segments) != 1:
            raise ValueError(f"{self.rollout_id} has {len(segments)} TITO segments; to_token_arrays() needs "
                             "exactly one. Iterate iter_segments() instead of joining them.")
        return segments[0]


@dataclass
class RolloutGroup:
    """Rollouts of one task that are compared with each other (the GRPO group)."""

    group_id: str
    task_id: str
    trajectories: list[Trajectory]

    def __post_init__(self) -> None:
        strangers = sorted({t.task_id for t in self.trajectories} - {self.task_id})
        if strangers:
            raise ValueError(f"group {self.group_id} is for task {self.task_id!r} but holds rollouts of {strangers}: "
                             "rewards of different tasks are not comparable")
        ids = [t.rollout_id for t in self.trajectories]
        repeated = sorted({rollout_id for rollout_id in ids if ids.count(rollout_id) > 1})
        if repeated:
            raise ValueError(f"group {self.group_id} repeats rollout id(s) {repeated}")

    @property
    def min_policy_version(self) -> int:
        return min((t.min_policy_version for t in self.trajectories), default=0)

    @property
    def max_policy_version(self) -> int:
        return max((t.max_policy_version for t in self.trajectories), default=0)


@dataclass(frozen=True)
class RolloutTask:
    """One unit of work for a runner. ``payload`` is task-specific (problem text, answer, repo, ...)."""

    task_id: str
    payload: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class RolloutRunner(Protocol):
    """Turns a task into a trajectory. The only thing that differs between single-turn and agentic RL."""

    async def run(self, task: RolloutTask, sampler: Any, policy_version: int, rollout_idx: int) -> Trajectory: ...
