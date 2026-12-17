"""Rule diagnostics: the signals worth a look before reading any curve. Pure functions of what a run logged.

| Rule | Fires for a step when |
| --- | --- |
| ``zero_variance`` | more than half of its comparable training groups have equal rewards |
| ``truncation`` | ``response_length/clip_ratio`` (else the share of truncated rollouts) > 0.30 |
| ``off_policy`` | ``rollout_corr/k3_kl`` > 0.05 or ``rollout_corr/rollout_is_eff_sample_size`` < 0.5 |
| ``mis_masked`` | ``rollout_corr/rollout_rs_masked_fraction`` > 0.10 |
| ``train_infer_mismatch`` | ``train_infer_mismatch/k3_kl`` > 0.01 (``error`` above 0.02) |
| ``infra_failure`` | more than 10% of its rollouts failed in the infrastructure |
| ``tito_break`` | more than 25% of its rollouts hold several TITO segments |
| ``thinking_unclosed`` | more than half of the rollouts that report it left their reasoning block open |
| ``publish_overhead`` | ``timing_s/publish`` is more than 35% of ``timing_s/step`` |

A value twice past its threshold raises the severity one level. Every finding names the steps it fired
on and, when there is one, the metric to open. ``drill`` says where to look next: the tab
(``trajectories`` / ``audit`` / ``timeline``), the step where the value was worst, and the filter to set.

``rollout_corr/k3_kl`` compares the trainer with whatever policy sampled the data, so it includes policy
lag. ``train_infer_mismatch/k3_kl`` is measured on the same weights: it is the floor that publishing more
often cannot lower, which is why it has a rule and a threshold of its own.

``zero_variance`` is advice about the gradient, so it reads training groups only: a group sampled for an
evaluation (tagged so, at step 0, or at a step the caller says did not train) is left out. The rules about
the rollouts themselves (truncation, open reasoning, infrastructure failures) read evaluations too.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

SEVERITIES = ("info", "warn", "error")
ZERO_VARIANCE_MAX = 0.5
CLIP_RATIO_MAX = 0.30
K3_KL_MAX = 0.05
ESS_MIN = 0.5
MIS_MASKED_MAX = 0.10
MISMATCH_K3_KL_MAX = 0.01  # `warn` above it, `error` above twice it
INFRA_FAILURE_MAX = 0.10
TITO_BREAK_MAX = 0.25
THINKING_OPEN_MAX = 0.5
PUBLISH_SHARE_MAX = 0.35
SEVERE = 2.0
STEPS_LISTED = 24
EVAL_TAG_KEYS = ("phase", "split", "stage")
EVAL_TAG_VALUES = frozenset({"eval", "val", "valid", "validation", "test", "heldout"})


def _value(row: Mapping[str, Any], name: str) -> float | None:
    value = row.get(name)
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def is_eval_rollout(row: Mapping[str, Any]) -> bool:
    """Whether an index row was sampled for an evaluation: its tags say so (``phase: eval``)."""
    tags = row.get("tags") if isinstance(row.get("tags"), dict) else {}
    return any(str(tags.get(key)).lower() in EVAL_TAG_VALUES for key in EVAL_TAG_KEYS)


def _finding(rule: str, base: str, hits: list[tuple[int, float]], threshold: float, title: str, detail: str,
             metric: str | None = None, *, below: bool = False, tab: str = "trajectories",
             **filters: Any) -> dict[str, Any]:
    """One finding. ``tab`` and ``filters`` become its ``drill``: the tab to open at the worst step, and
    the filter to set there."""
    worst = min(value for _, value in hits) if below else max(value for _, value in hits)
    severe = worst < threshold / SEVERE if below else worst > threshold * SEVERE
    steps = sorted({step for step, _ in hits})
    worst_step = min(step for step, value in hits if value == worst)
    return {"rule": rule, "severity": SEVERITIES[min(SEVERITIES.index(base) + severe, len(SEVERITIES) - 1)],
            "title": title, "detail": detail.format(value=worst, threshold=threshold, count=len(steps)),
            "first_step": steps[0], "steps": steps[:STEPS_LISTED], "num_steps": len(steps),
            "value": worst, "threshold": threshold, "metric": metric,
            "drill": {"tab": tab, "step": worst_step, "filter": filters}}


def diagnose(metrics: Mapping[int, Mapping[str, Any]], rollouts: Sequence[Mapping[str, Any]],
             groups: Sequence[Mapping[str, Any]], *, untrained: Collection[int] = ()) -> list[dict[str, Any]]:
    """Findings, most severe first, then by the first step they fired on.

    ``metrics`` maps a step to its metrics row; ``rollouts`` are index rows (``store.rollout_index_row``);
    ``groups`` are the group summaries of ``views.group_matrix``; ``untrained`` are the steps whose
    rollouts were an evaluation and not training data (every step of an evaluation-only run).
    """
    by_step: dict[int, list[Mapping[str, Any]]] = {}
    for row in rollouts:
        if row.get("step") is not None:
            by_step.setdefault(int(row["step"]), []).append(row)
    found: list[dict[str, Any]] = []

    def over(values: Mapping[int, float | None], threshold: float, *, below: bool = False) -> list[tuple[int, float]]:
        return [(step, value) for step, value in values.items()
                if value is not None and (value < threshold if below else value > threshold)]

    def share(test: Callable[[Mapping[str, Any]], bool | None]) -> dict[int, float | None]:
        """Per step, the share of rollouts for which ``test`` is true, among those where it is not ``None``."""
        shares: dict[int, float | None] = {}
        for step, rows in by_step.items():
            answers = [answer for answer in map(test, rows) if answer is not None]
            shares[step] = sum(answers) / len(answers) if answers else None
        return shares

    def metric(name: str) -> dict[int, float | None]:
        return {step: _value(row, name) for step, row in metrics.items()}

    evaluated = {(row.get("step"), row.get("group_id")) for row in rollouts if is_eval_rollout(row)}
    comparable: dict[int, list[bool]] = {}
    for group in groups:
        step = group.get("step")
        if group.get("zero_variance") is None or step is None or step <= 0 or int(step) in untrained:
            continue
        if (step, group.get("group_id")) not in evaluated:
            comparable.setdefault(int(step), []).append(bool(group["zero_variance"]))
    hits = over({step: sum(flags) / len(flags) for step, flags in comparable.items()}, ZERO_VARIANCE_MAX)
    if hits:
        found.append(_finding(
            "zero_variance", "warn", hits, ZERO_VARIANCE_MAX, "Zero-variance groups",
            "{value:.0%} of a step's groups had equal rewards (threshold {threshold:.0%}, {count} step(s)): they "
            "carry no gradient. Use harder or easier tasks, a larger group, or a denser reward.", group=True))

    clip = metric("response_length/clip_ratio")
    truncated = share(lambda row: bool(row.get("truncated")))
    hits = over({step: clip.get(step) if clip.get(step) is not None else truncated.get(step)
                 for step in {*clip, *truncated}}, CLIP_RATIO_MAX)
    if hits:
        found.append(_finding(
            "truncation", "warn", hits, CLIP_RATIO_MAX, "Length truncation",
            "{value:.0%} of a step's rollouts ran into max_tokens (threshold {threshold:.0%}, {count} step(s)): a "
            "cut answer is graded as wrong, so the reward measures the token budget.", "response_length/clip_ratio",
            flag="truncated"))

    k3 = over(metric("rollout_corr/k3_kl"), K3_KL_MAX)
    ess = over(metric("rollout_corr/rollout_is_eff_sample_size"), ESS_MIN, below=True)
    if k3:
        found.append(_finding(
            "off_policy", "warn", k3, K3_KL_MAX, "Off-policy drift (KL)",
            "rollout_corr/k3_kl reached {value:.3f} (threshold {threshold}, {count} step(s)): training and sampling "
            "policies have drifted apart. Lower the learning rate, publish more often, or check raw sampling.",
            "rollout_corr/k3_kl", tab="audit", mode="drift"))
    if ess:
        found.append(_finding(
            "off_policy", "warn", ess, ESS_MIN, "Off-policy drift (effective sample size)",
            "the effective sample size fell to {value:.2f} (threshold {threshold}, {count} step(s)): a few tokens "
            "carry most of the importance weight.", "rollout_corr/rollout_is_eff_sample_size", below=True,
            tab="audit", mode="ratio"))

    hits = over(metric("rollout_corr/rollout_rs_masked_fraction"), MIS_MASKED_MAX)
    if hits:
        found.append(_finding(
            "mis_masked", "warn", hits, MIS_MASKED_MAX, "MIS mask",
            "MIS masked {value:.1%} of the trained tokens (threshold {threshold:.0%}, {count} step(s)): the data is "
            "too stale for the band. Lower staleness, lower the learning rate, or widen the band.",
            "rollout_corr/rollout_rs_masked_fraction", tab="audit", mode="ratio"))

    hits = over(metric("train_infer_mismatch/k3_kl"), MISMATCH_K3_KL_MAX)
    if hits:
        found.append(_finding(
            "train_infer_mismatch", "warn", hits, MISMATCH_K3_KL_MAX, "Train-infer mismatch (same weights)",
            "train_infer_mismatch/k3_kl reached {value:.4f} (warn above {threshold}, error above twice that, "
            "{count} step(s)): the trainer and the sampler disagree on the same weights. This is not policy lag, "
            "so publishing more often does not lower it. Check the renderer, raw sampling and the logprob path.",
            "train_infer_mismatch/k3_kl", tab="audit", mode="drift"))

    hits = over(share(lambda row: row.get("status") == "infra_failure"), INFRA_FAILURE_MAX)
    if hits:
        found.append(_finding(
            "infra_failure", "warn", hits, INFRA_FAILURE_MAX, "Infrastructure failures",
            "{value:.0%} of a step's rollouts failed in the infrastructure (threshold {threshold:.0%}, {count} "
            "step(s)). They are not scored 0, but they cost sampling time and thin the groups.",
            status="infra_failure"))

    hits = over(share(lambda row: (row.get("num_segments") or 0) > 1), TITO_BREAK_MAX)
    if hits:
        found.append(_finding(
            "tito_break", "info", hits, TITO_BREAK_MAX, "TITO prefix breaks",
            "{value:.0%} of a step's rollouts hold several TITO segments (threshold {threshold:.0%}, {count} "
            "step(s)): a prompt stopped extending the previous tokens (compaction, rewritten history, a template "
            "that drops reasoning). Each segment trains as its own datum.", breaks=True))

    hits = over(share(lambda row: None if row.get("thinking_closed") is None else not row["thinking_closed"]),
                THINKING_OPEN_MAX)
    if hits:
        found.append(_finding(
            "thinking_unclosed", "warn", hits, THINKING_OPEN_MAX, "Unclosed reasoning",
            "{value:.0%} of a step's rollouts ended inside their reasoning block (threshold {threshold:.0%}, "
            "{count} step(s)). Raise max_tokens or lower the reasoning effort.", flag="think_open"))

    publish, total = metric("timing_s/publish"), metric("timing_s/step")
    hits = over({step: publish[step] / total[step] for step in publish
                 if publish[step] is not None and total.get(step)}, PUBLISH_SHARE_MAX)
    if hits:
        found.append(_finding(
            "publish_overhead", "info", hits, PUBLISH_SHARE_MAX, "Publish overhead",
            "publishing took {value:.0%} of a step (threshold {threshold:.0%}, {count} step(s)). Publish less "
            "often, or make steps larger.", "timing_s/publish", tab="timeline"))

    return sorted(found, key=lambda finding: (-SEVERITIES.index(finding["severity"]), finding["first_step"]))
