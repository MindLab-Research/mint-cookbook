"""Demo runs for ``mint-obs --demo``: two synthetic RL runs to compare, written with the real writers.

Nothing here talks to MinT, and nothing is a real task: the "model" is a seeded random number generator
answering toy arithmetic. What is real is the path the data takes. Episodes are ``Trajectory`` objects
(``single_turn`` and ``from_calls``, so the multi-segment ones break where a compacted prompt really stops
extending the previous tokens), advantages and datums come from ``rl.algo``, metrics from ``obs.metrics``,
rows from ``obs.records``, and everything reaches disk through ``RunWriter`` and ``TraceRecorder``. The
viewer therefore shows exactly what a recipe using the same calls would produce.

``demo-async-rl`` samples with stale policies (version lag, a MIS band, stale-masked turns) and
``demo-sync-rl`` publishes every step; both hold zero-variance groups, infrastructure failures, ungraded
episodes, truncated answers with an unclosed ``<think>`` block, checkpoints and evaluations scored per
split (``demo/eval_<split>_exact_match``). Every step also runs a same-weights probe: the trainer scores
the sampled tokens with the policy that sampled them, which gives ``train_infer_mismatch/*``, the floor
under ``rollout_corr/*`` that policy lag does not explain.

A ``DemoRun`` advances in half-steps (``sample``, then ``train``), so a run can be left with a step in
progress and continued while the viewer watches it.
"""

from __future__ import annotations

import contextlib
import random
import re
import time
from pathlib import Path
from typing import Any

from ...rl import algo
from ...rl.types import ModelCall, Outcome, RolloutGroup, Trajectory
from ..metrics import (
    compute_data_metrics,
    compute_offpolicy_metrics,
    compute_train_infer_mismatch,
    compute_val_metrics,
)
from ..records import rollout_row, token_audit_row
from ..run import RunWriter
from ..trace import TraceRecorder

DEMO_RUNS = {"demo-async-rl": "async", "demo-sync-rl": "sync"}
TOTAL_STEPS = 8
GROUP_SIZE = 6
GROUPS_PER_STEP = 4
SLOTS = 8  # concurrent rollouts: rows of the rollout lane
AUDITED_GROUPS = 2  # groups per step whose segments are written to token_audit.jsonl
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 64}
MIS_BAND = (0.5, 2.0)
PROBE_NOISE = 0.03  # nats: how far the trainer's log-probability sits from the sampler's on the same weights
EVAL_SPLITS = (("easy", 0.22), ("hard", -0.2), ("agentic", -0.04))  # (split, how far from the overall skill)
# (task id, question, answer, kind, how often the untrained policy gets it right)
TASKS = (
    ("add-17-25", "What is 17 + 25?", "42", "single", 0.35),
    ("mul-6-7", "What is 6 * 7?", "42", "single", 0.93),
    ("sub-90-37", "What is 90 - 37?", "53", "single", 0.30),
    ("prime-91", "Is 91 a prime number? Answer yes or no.", "no", "single", 0.02),
    ("tool-sum-list", "Use the calculator: what is 3 + 9 + 14?", "26", "agentic", 0.40),
    ("tool-convert", "Use the calculator: how many minutes are in 2.5 hours?", "150", "agentic", 0.45),
)
_PIECE = re.compile(r"<\|[a-z]+\|>|</?think>|\n|[^\S\n]+|\w+|[^\w\s]")


class _Vocabulary:
    """A toy tokenizer: every distinct piece of text gets the next id. ``decode(encode(text)) == text``."""

    def __init__(self) -> None:
        self.ids: dict[str, int] = {}
        self.pieces: list[str] = [""]  # id 0 is unused

    def encode(self, text: str) -> list[int]:
        tokens = []
        for piece in _PIECE.findall(text):
            if piece not in self.ids:
                self.ids[piece] = len(self.pieces)
                self.pieces.append(piece)
            tokens.append(self.ids[piece])
        return tokens

    def piece(self, token: int) -> str:
        return self.pieces[token]

    def decode(self, tokens: Any) -> str:
        return "".join(self.pieces[token] for token in tokens)


class DemoRun:
    """One demo run under ``directory``. ``advance()`` writes the next half-step and returns ``False``
    once the run has finished."""

    def __init__(self, directory: str | Path, mode: str, *, total_steps: int = TOTAL_STEPS, seed: int = 0):
        if mode not in ("async", "sync"):
            raise ValueError(f"mode must be async or sync, got {mode!r}")
        self.mode, self.total_steps = mode, total_steps
        self.rng = random.Random(f"{mode}-{seed}")
        self.probe_rng = random.Random(f"{mode}-{seed}-probe")  # its own stream: the episodes do not depend on it
        self.vocabulary = _Vocabulary()
        self.config = algo.OffPolicyConfig(mask_low=MIS_BAND[0], mask_high=MIS_BAND[1]) if mode == "async" \
            else algo.OffPolicyConfig()
        self._stack = contextlib.ExitStack()
        self.writer = self._stack.enter_context(RunWriter(directory))
        self.tracer = TraceRecorder.in_run_dir(directory)
        self._origin = time.monotonic()  # spans are placed on a simulated clock, in seconds after this
        self.clock = 0.0
        self.step = 0  # the last step fully written
        self.version = 0  # the newest published policy
        self.finished = False
        self._sampled: list[tuple[str, list[Trajectory]]] | None = None  # the step in progress
        self._step_start = self._train_start = 0.0
        self.writer.write_run(
            model="demo/toy-arithmetic-lm", rank=16, mode=mode, tags=["demo", mode, "grpo"],
            session_id=f"demo-session-{mode}", recipe="obs-viewer-demo", total_steps=total_steps,
            config={"group_size": GROUP_SIZE, "groups_per_step": GROUPS_PER_STEP, "learning_rate": 1e-4,
                    "loss_fn": self.config.loss_fn, "mask_low": self.config.mask_low,
                    "mask_high": self.config.mask_high, "publish_every": 2 if mode == "async" else 1,
                    "sampling": SAMPLING})
        self._evaluate(0)

    # ----- the clock and the timeline -----

    def _span(self, name: str, lane: str, start: float, end: float, *, tid: int = 0, **args: Any) -> None:
        self.tracer.complete(name, lane, self._origin + start, self._origin + end, tid=tid, **args)

    # ----- episodes -----

    def _logprobs(self, count: int) -> list[float]:
        return [-abs(self.rng.gauss(0.35, 0.4)) - 0.01 for _ in range(count)]

    def _call(self, prompt: str, response: str, version: int, stop_reason: str = "stop") -> ModelCall:
        prompt_ids, response_ids = self.vocabulary.encode(prompt), self.vocabulary.encode(response)
        return ModelCall(prompt_ids, response_ids, self._logprobs(len(response_ids)), policy_version=version,
                         stop_reason=stop_reason, latency_s=round(self.rng.uniform(0.6, 2.4), 3))

    def _episode(self, task: tuple, step: int, index: int, skill: float, faults: dict[str, float]) -> Trajectory:
        task_id, question, answer, kind, _ = task
        rollout_id = f"{task_id}/s{step}/{index}"
        lag = self.rng.choice((0, 0, 1, 2)) if self.mode == "async" else 0
        version = max(self.version - lag, 0)
        if self.rng.random() < faults["infra"]:
            return Trajectory.failed(task_id, rollout_id, "sampler deadline exceeded after 2 retries")
        correct = self.rng.random() < skill
        truncated = self.rng.random() < faults["truncated"]
        wrong = "yes" if answer == "no" else str(int(float(answer)) + self.rng.choice((-2, -1, 1, 10)))
        said = answer if correct else wrong
        user = f"<|user|>\n{question}\n<|assistant|>\n"
        if kind == "single":
            thought = f"<think>\n{question.rstrip('?.')}: work it out step by step, then state the result.\n"
            response = thought + "Carry the" if truncated else f"{thought}</think>\nThe answer is {said}.<|end|>"
            calls = [self._call(user, response, version, "length" if truncated else "stop")]
        else:
            system = "<|system|>\nYou can call calc(expression).\n"
            first = self._call(system + user, "<think>\nThe calculator is safer than mental arithmetic.\n</think>\n"
                               "calc(first part)<|end|>", version)
            grown = self.vocabulary.decode([*first.prompt_ids, *first.response_ids]) + \
                f"<|tool|>\n{said}\n<|assistant|>\n"
            # A publish that lands mid-episode: the later calls sample the newest policy, the first one did not.
            second = self._call(grown, "<think>\nCheck the intermediate result once more.\n</think>\n"
                                "calc(second part)<|end|>", self.version)
            # The harness compacts its context here: this prompt no longer extends the tokens so far.
            compacted = f"{system}<|user|>\n{question}\n<|summary|>\nTool results so far: {said}.\n<|assistant|>\n"
            final = "<think>\nThe summary says" if truncated else f"The answer is {said}.<|end|>"
            calls = [first, second, self._call(compacted, final, self.version, "length" if truncated else "stop")]
        if self.rng.random() < faults["ungraded"]:
            outcome = Outcome.no_verdict("grader could not parse a final answer")
        elif truncated:
            outcome = Outcome.verdict(0.0, "ran into max_tokens before answering")
        elif kind == "agentic" and not correct and self.rng.random() < 0.4:
            outcome = Outcome.verdict(0.5, "right tool calls, wrong final answer")
        else:
            outcome = Outcome.verdict(1.0 if correct else 0.0)
        trajectory = Trajectory.from_calls(calls, rollout_id=rollout_id, task_id=task_id, outcome=outcome,
                                           sampling_params=SAMPLING,
                                           tags={"kind": kind, "said": said, "version_lag": self.version - version})
        for turn in trajectory.turns:
            turn.thinking_closed = turn.stop_reason != "length"
            turn.stale_masked = self.version - turn.policy_version >= 2  # too old to train on: weight 0
        return trajectory

    # ----- half-steps -----

    def advance(self) -> bool:
        """Write the next half-step. Returns ``False`` when there is nothing left to write."""
        if self.finished:
            return False
        if self._sampled is None:
            self.sample()
        else:
            self.train()
            if self.step >= self.total_steps:
                self.finish()
        return not self.finished

    def sample(self) -> None:
        """First half of a step: sample and grade its groups, and log every rollout."""
        step = self.step + 1
        self._step_start = self.clock
        start = self._train_start if self.mode == "async" and step > 1 else self.clock  # async overlaps training
        faults = {"infra": 0.3 if (self.mode, step) == ("async", 3) else 0.04, "ungraded": 0.05,
                  "truncated": 0.5 if (self.mode, step) == ("sync", 5) else 0.07}
        free = [start] * SLOTS
        self._sampled = []
        singles = [task for task in TASKS if task[3] == "single"]
        agentic = [task for task in TASKS if task[3] == "agentic"]
        chosen = [agentic[step % len(agentic)],
                  *(singles[(step + k) % len(singles)] for k in range(GROUPS_PER_STEP - 1))]
        for task in chosen:
            skill = min(max(task[4] + 0.08 * (step - 1), 0.02), 0.98)
            observed = []
            for index in range(GROUP_SIZE):
                trajectory = self._episode(task, step, index, skill, faults)
                slot = min(range(SLOTS), key=free.__getitem__)
                took = sum(turn.latency_s for turn in trajectory.turns) or 0.4
                self._span(trajectory.rollout_id, "rollout", free[slot], free[slot] + took, tid=slot, step=step,
                           outcome=trajectory.outcome.status.value, policy_version=trajectory.max_policy_version)
                free[slot] += took
                observed.append(trajectory)
            self._sampled.append((task[0], observed))
        self.clock = max(max(free), self.clock + 0.3)
        for task_id, observed in self._sampled:
            graded = RolloutGroup(f"{task_id}@{step}", task_id, [t for t in observed if t.is_verdict])
            advantages = dict(zip((t.rollout_id for t in graded.trajectories),
                                  algo.compute_group_advantages(graded).advantages, strict=True))
            for trajectory in observed:
                strict = {"strict_score": float(trajectory.reward == 1.0)} if trajectory.is_verdict else {}
                self.writer.log_rollout(rollout_row(
                    trajectory, step=step, group_id=graded.group_id, advantage=advantages.get(trajectory.rollout_id),
                    scores=strict, decode=self.vocabulary.decode, include_token_ids=True))

    def train(self) -> None:
        """Second half: the update on what ``sample`` collected, then metrics, publish, checkpoint, eval."""
        if self._sampled is None:
            raise RuntimeError("train() follows sample()")
        step, rng = self.step + 1, self.rng
        self._train_start = self.clock
        observed_all, datums, answers, probes = [], [], [], []
        for position, (task_id, observed) in enumerate(self._sampled):
            observed_all += observed
            graded = RolloutGroup(f"{task_id}@{step}", task_id, [t for t in observed if t.is_verdict])
            advantages = algo.compute_group_advantages(graded)
            if advantages.zero_variance:  # equal rewards carry no signal: no datum
                continue
            for trajectory, advantage in zip(graded.trajectories, advantages.advantages, strict=True):
                for datum in algo.build_rl_datums(trajectory, advantage, self.config):
                    # The trainer's answer drifts from the behaviour log-probability with the age of the
                    # policy that sampled the token; on prompt tokens it is unrelated to anything sampled.
                    segment = trajectory.iter_segments()[datum.segment_idx]
                    lags: list[int | None] = [None] * len(segment.full_tokens)
                    for span in segment.spans:
                        lags[span.start:span.end] = [self.version - span.version] * (span.end - span.start)
                    weights = datum.loss_fn_inputs["weights"]
                    answer = [-abs(rng.gauss(2.5, 1.0)) if lag is None
                              else min(q + rng.gauss(0.0, 0.04 + 0.34 * lag) - 0.03 * lag, -1e-4)
                              for q, lag in zip(segment.behavior_logprobs[1:], lags[1:], strict=True)]
                    datums.append(datum)
                    answers.append(answer)
                    # The same-weights probe: no lag, so what is left is the trainer and the sampler disagreeing.
                    probes.append([-1.0 if lag is None else min(q + self.probe_rng.gauss(0.0, PROBE_NOISE), -1e-4)
                                   for q, lag in zip(segment.behavior_logprobs[1:], lags[1:], strict=True)])
                    if position < AUDITED_GROUPS:
                        self.writer.log_token_audit(token_audit_row(
                            trajectory, datum.segment_idx, step=step, weights=weights, trainer_logprobs=answer,
                            mask_low=self.config.mask_low, mask_high=self.config.mask_high,
                            token_text=self.vocabulary.piece))
        train_s = rng.uniform(2.0, 3.4)
        self._span("forward_backward", "trainer", self.clock, self.clock + train_s * 0.8, step=step,
                   datums=len(datums))
        self._span("optim_step", "trainer", self.clock + train_s * 0.8, self.clock + train_s, step=step)
        self.clock += train_s
        probe_s = self.probe_rng.uniform(0.3, 0.6)
        self._span("mismatch_probe", "trainer", self.clock, self.clock + probe_s, step=step, datums=len(datums))
        self.clock += probe_s
        timing = {"timing_s/rollout": self._train_start - self._step_start, "timing_s/train": train_s,
                  "timing_s/mismatch_probe": probe_s}
        if self.mode == "sync" or step % 2 == 0:
            publish_s = rng.uniform(1.2, 1.9)
            self.version += 1
            self._span(f"publish v{self.version}", "publish", self.clock, self.clock + publish_s, step=step,
                       policy_version=self.version)
            self.clock += publish_s
            timing["timing_s/publish"] = publish_s
            self.writer.log_checkpoint({"step": step, "kind": "sampler", "name": f"policy-v{self.version}",
                                        "path": f"mint://demo-{self.mode}/sampler_weights/policy-v{self.version}",
                                        "elapsed_s": round(publish_s, 3), "policy_version": self.version})
        if step % 4 == 0:
            save_s = rng.uniform(0.5, 0.9)
            self._span("save_state", "checkpoint", self.clock, self.clock + save_s, step=step)
            self.clock += save_s
            timing["timing_s/save"] = save_s
            self.writer.log_checkpoint({"step": step, "kind": "state", "name": f"state-step-{step:04d}",
                                        "path": f"mint://demo-{self.mode}/checkpoints/state-step-{step:04d}",
                                        "elapsed_s": round(save_s, 3), "policy_version": self.version})
        row: dict[str, Any] = {
            **compute_data_metrics(observed_all, datums),
            **compute_offpolicy_metrics(datums, answers, mask_low=self.config.mask_low,
                                        mask_high=self.config.mask_high),
            **compute_train_infer_mismatch(datums, probes, mask_low=self.config.mask_low,
                                           mask_high=self.config.mask_high),
            "demo/unclosed_think_rate": sum(not t.turns[-1].thinking_closed for t in observed_all if t.turns)
            / max(sum(bool(t.turns) for t in observed_all), 1),
            "actor/pg_loss": 0.9 * 0.82 ** step + rng.uniform(-0.03, 0.03),
            "actor/grad_norm": 1.6 * 0.9 ** step + rng.uniform(0.0, 0.2), "actor/lr": 1e-4,
            "policy_version": self.version,
        }
        if self.mode == "async":
            lags = [self.version - t.min_policy_version for t in observed_all if t.turns]
            row.update({"async/staleness_mean": sum(lags) / max(len(lags), 1),
                        "async/staleness_max": max(lags, default=0), "async/buffer_groups": float(rng.randint(2, 6))})
        if step % 2 == 0:
            eval_start = self.clock
            row.update(self._evaluate(step))
            timing["timing_s/eval"] = self.clock - eval_start
        timing["timing_s/step"] = self.clock - self._step_start
        self._span(f"step {step}", "step", self._step_start, self.clock, step=step)
        self.writer.log_metrics({**row, **timing}, step=step)
        self.step, self._sampled = step, None

    def _evaluate(self, step: int) -> dict[str, float]:
        """A held-out evaluation after ``step``: its own row in ``eval.jsonl``, and for the step's metrics
        row ``val/*`` and the score of every split (``demo/eval_<split>_exact_match``)."""
        total, failures, ungraded = 40, self.rng.choice((0, 0, 1)), self.rng.choice((0, 1, 2))
        graded = total - failures - ungraded
        skill = min(0.34 + (0.07 if self.mode == "sync" else 0.06) * step + self.rng.uniform(-0.03, 0.03), 0.97)
        passed = round(graded * skill)
        summary = {"policy_version": self.version, "num_total": total, "num_graded": graded,
                   "num_no_verdict": ungraded, "num_infra_failures": failures,
                   "mean_reward": (passed + 0.5 * self.rng.randint(0, 3)) / graded, "pass_at_1": passed / graded,
                   "avg_output_tokens": 31.0 - 0.6 * step, "length_hit_rate": self.rng.randint(0, 3) / graded,
                   "num_thinking_reported": graded, "thinking_closed_rate": 1.0 - self.rng.randint(0, 3) / graded}
        splits = {f"demo/eval_{name}_exact_match": min(max(skill + shift + self.probe_rng.uniform(-0.03, 0.03), 0.0),
                                                       1.0) for name, shift in EVAL_SPLITS}
        took = self.rng.uniform(1.0, 1.6)
        self._span(f"eval after step {step}", "eval", self.clock, self.clock + took, step=step or None,
                   policy_version=self.version)
        self.clock += took
        self.writer.log_eval({**summary, **splits}, step=step)
        return {**compute_val_metrics(summary), **splits}

    def finish(self) -> None:
        """Record the summary and the end of the run. Idempotent."""
        if self.finished:
            return
        self.finished = True
        self.writer.write_summary(final_step=self.step, final_policy_version=self.version)
        self._stack.close()


def write_demo_runs(root: str | Path, *, total_steps: int = TOTAL_STEPS, live: bool = False) -> dict[str, DemoRun]:
    """Write the demo runs as sub-directories of ``root`` and return them by name.

    Every run is written to its end, except, with ``live=True``, the asynchronous one: it stops in the
    middle of a step so that the caller can keep calling ``advance()`` while the viewer is open.
    """
    runs = {name: DemoRun(Path(root) / name, mode, total_steps=total_steps) for name, mode in DEMO_RUNS.items()}
    for run in runs.values():
        half_steps = total_steps + 1 if live and run.mode == "async" else None  # stop mid-step, half way through
        while (half_steps is None or half_steps > 0) and run.advance():
            half_steps = None if half_steps is None else half_steps - 1
    return runs
