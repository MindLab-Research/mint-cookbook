"""Rows for ``rollouts.jsonl`` and ``token_audit.jsonl``: pure functions of a ``Trajectory``.

``RunWriter.log_rollout`` and ``RunWriter.log_token_audit`` take any mapping. These two functions give that
mapping one shape, the standard JSONL contract consumed by downstream tools and dashboards, so a recipe does
not invent its own:

- ``rollout_row``: one episode. Identifiers, the three-state outcome, sizes, and its TITO segments, each
  with its turns, policy versions, truncation and, from the second segment on, where its prompt stopped
  extending the previous tokens. Text and token ids are optional: they are what makes the file large.
- ``token_audit_row``: one TITO segment token by token, lined up with what the trainer was sent and what
  it answered. Every array has one entry per token of the segment, ``None`` where a value does not exist
  (a prompt token has no behaviour logprob; the first token is predicted by nothing).

Nothing here feeds back into training, and nothing here writes: the caller passes the row to the writer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..rl.algo.offpolicy import RatioStats
from ..rl.types import Trajectory

DECIMALS = 5  # logprobs and ratios: enough to see a mismatch, small enough on disk


def rollout_row(trajectory: Trajectory, *, step: int, group_id: str | None = None, advantage: float | None = None,
                scores: Mapping[str, float] | None = None, decode: Callable[[Sequence[int]], str] | None = None,
                include_token_ids: bool = False) -> dict[str, Any]:
    """One ``rollouts.jsonl`` row.

    ``group_id`` names the group the rollout was compared in (the task id when omitted). ``scores`` are
    graded sub-metrics next to the reward (``strict_score``, ...). ``decode`` adds ``prompt_text`` and
    ``response_text`` to every turn; ``include_token_ids`` adds ``prompt_ids`` and ``response_ids``.

    A failure keeps ``reward: None``: it is never written as 0.
    """
    turns = trajectory.turns
    arrays = trajectory.iter_segments()
    segments: list[dict[str, Any]] = []
    for index, segment in enumerate(arrays):
        members = [(span.turn, turns[span.turn]) for span in segment.spans]
        rows = []
        for turn_index, turn in members:
            row: dict[str, Any] = {
                "turn": turn_index, "policy_version": turn.policy_version, "stop_reason": turn.stop_reason,
                "thinking_closed": turn.thinking_closed, "stale_masked": turn.stale_masked,
                "prompt_tokens": len(turn.prompt_ids), "response_tokens": len(turn.response_ids),
            }
            if include_token_ids:
                row.update(prompt_ids=list(turn.prompt_ids), response_ids=list(turn.response_ids))
            if decode is not None:
                row.update(prompt_text=decode(turn.prompt_ids), response_text=decode(turn.response_ids))
            rows.append(row)
        prefix_break = None
        if index:  # the prompt that opened this segment did not extend the previous one: say where it left it
            previous, prompt = arrays[index - 1].full_tokens, members[0][1].prompt_ids
            shared = next((i for i, (a, b) in enumerate(zip(previous, prompt, strict=False)) if a != b),
                          min(len(previous), len(prompt)))
            prefix_break = {"shared_tokens": shared, "previous_tokens": len(previous), "prompt_tokens": len(prompt)}
        segments.append({
            "index": index, "num_tokens": len(segment.full_tokens),
            "prompt_tokens": sum(len(turn.prompt_ids) for _, turn in members),
            "response_tokens": sum(len(turn.response_ids) for _, turn in members),
            "policy_versions": sorted({turn.policy_version for _, turn in members}),
            "truncated": any(turn.stop_reason == "length" for _, turn in members),
            "stale_masked": any(turn.stale_masked for _, turn in members),
            "prefix_break": prefix_break, "turns": rows,
        })
    return {
        "step": step, "task_id": trajectory.task_id, "rollout_id": trajectory.rollout_id,
        "group_id": trajectory.task_id if group_id is None else group_id,
        "outcome": {"status": trajectory.outcome.status.value, "detail": trajectory.outcome.detail},
        "reward": trajectory.reward, "advantage": advantage, "scores": dict(scores or {}),
        "tags": dict(trajectory.tags),
        "num_turns": len(turns), "prompt_tokens": trajectory.num_prompt_tokens,
        "response_tokens": trajectory.num_action_tokens,
        "latency_s": round(sum(turn.latency_s for turn in turns), 4),
        "min_policy_version": trajectory.min_policy_version, "max_policy_version": trajectory.max_policy_version,
        "stop_reason": turns[-1].stop_reason if turns else None,
        "truncated": any(turn.stop_reason == "length" for turn in turns),
        "thinking_closed": turns[-1].thinking_closed if turns else None,
        "segments": segments,
    }


def _rounded(values: Sequence[float | None] | None) -> list[float | None] | None:
    return None if values is None else [value if value is None else round(value, DECIMALS) for value in values]


def token_audit_row(trajectory: Trajectory, segment_index: int, *, step: int,
                    weights: Sequence[float] | None = None, trainer_logprobs: Sequence[float] | None = None,
                    mask_low: float | None = None, mask_high: float | None = None,
                    token_text: Callable[[int], str] | None = None) -> dict[str, Any]:
    """One ``token_audit.jsonl`` row: TITO segment ``segment_index`` of ``trajectory``, token by token.

    ``weights`` and ``trainer_logprobs`` are datum-aligned, as ``rl.algo.build_rl_datums`` sends them and
    ``TrainStepOutput.logprobs`` returns them: one entry per *target*, so entry ``i`` belongs to token
    ``i + 1`` of the segment. Both are optional (a segment that was sampled but not trained on has neither).

    ``ratios`` is ``exp(clip(trainer - behaviour, +-20))`` on policy tokens, the ratio MinT's losses use,
    computed from the unrounded logprobs (``rl.algo.offpolicy.RatioStats``); the row then stores logprobs
    and ratios rounded to ``DECIMALS``.
    ``mis_masked`` marks a token the MIS band removes from the loss: its ratio is outside
    ``[mask_low, mask_high]`` and it was sent with a non-zero weight (a token that already has weight 0,
    a stale-masked one for example, is not counted twice). ``version_spans`` are the segment's action
    spans: tokens ``[start, end)`` were sampled by ``policy_version``. ``token_text`` maps one token id to
    its text.
    """
    segments = trajectory.iter_segments()
    if not 0 <= segment_index < len(segments):
        raise ValueError(f"{trajectory.rollout_id} has {len(segments)} TITO segment(s), no segment {segment_index}")
    segment = segments[segment_index]
    size = len(segment.full_tokens)
    for name, values in (("weights", weights), ("trainer_logprobs", trainer_logprobs)):
        if values is not None and len(values) != size - 1:
            raise ValueError(f"{trajectory.rollout_id} segment {segment_index}: {name} has {len(values)} entries "
                             f"for {size} tokens; it is datum-aligned and needs {size - 1}")
    # The ratio and the mask come from the logprobs as they are, in float64, through the same `RatioStats`
    # the off-policy metrics use; only what is written is rounded. Rounding the logprobs first could move
    # a ratio that sits on the edge of the band to the other side of it.
    band = RatioStats(mask_low, mask_high)
    behavior = [float(value) if action else None
                for value, action in zip(segment.behavior_logprobs, segment.action_mask, strict=True)]
    trainer = None if trainer_logprobs is None else [None, *(float(v) for v in trainer_logprobs)]
    ratios: list[float | None] | None = None
    masked: list[bool | None] | None = None
    if trainer is not None:
        ratios, masked = [], []
        sent = [None, *weights] if weights is not None else [1.0] * size
        for sampled, trained, weight in zip(behavior, trainer, sent, strict=True):
            if sampled is None or trained is None:
                ratios.append(None)
                masked.append(None)
                continue
            ratio, outside = band.observe(trained - sampled)
            ratios.append(round(ratio, DECIMALS))
            masked.append(bool(weight) and outside)
    return {
        "step": step, "task_id": trajectory.task_id, "rollout_id": trajectory.rollout_id,
        "segment_index": segment_index, "num_segments": len(segments),
        "token_ids": list(segment.full_tokens),
        "token_texts": None if token_text is None else [token_text(token) for token in segment.full_tokens],
        "action_mask": list(segment.action_mask),
        "weights": None if weights is None else [None, *(float(v) for v in weights)],
        "behavior_logprobs": _rounded(behavior), "trainer_logprobs": _rounded(trainer), "ratios": ratios,
        "mis_masked": masked,
        "version_spans": [{"turn": span.turn, "policy_version": span.version, "start": span.start, "end": span.end,
                           "stale_masked": span.stale_masked} for span in segment.spans],
        "mask_low": mask_low, "mask_high": mask_high,
    }
