"""Shared fixtures for the viewer tests: demo runs written once, and a run written by an adversary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mint_cookbook.obs.viewer.demo import write_demo_runs


@pytest.fixture(scope="session")
def demo_root(tmp_path_factory) -> Path:
    """Both demo runs, written to their end. Read-only for the tests that share it."""
    root = tmp_path_factory.mktemp("demo-runs")
    write_demo_runs(root)
    return root


def append(path: Path, *rows: dict) -> None:
    """Append complete JSONL rows the way ``RunWriter`` does."""
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def tree_state(root: Path) -> dict[str, tuple[int, int, bytes]]:
    """Every file under ``root`` with its size, modification time and content: equal before and after
    means nothing was written."""
    return {path.relative_to(root).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns, path.read_bytes())
            for path in sorted(root.rglob("*")) if path.is_file()}


def payload(where: str) -> str:
    """Markup that would run script if it reached the page unescaped, as element content or inside a quoted
    attribute. ``where`` names the field it was put in, so a test can tell which one got through."""
    return f"""<img src="data:," onerror="window.hit='{where}'">"""


def marker(where: str) -> str:
    """What ``payload(where)`` reads as once it is shown as text."""
    return f"window.hit='{where}'"


HOSTILE_RUN = "hostile"
HOSTILE_FIELDS = ("turn.turn", "seg.index", "policy_versions", "turn.policy_version", "stop_reason", "mask_low",
                  "mask_high", "version_spans", "num_segments", "token_texts", "rollout_id", "task_id", "tag",
                  "metric", "split", "kind", "checkpoint")
HALF_ROLLOUTS = (  # rows a recipe could log by mistake, or a writer could be cut off in: none may break the page
    {},
    {"step": 1, "rollout_id": "half/not-a-list", "segments": "nope", "tags": "x", "scores": [1]},
    {"step": 1, "rollout_id": "half/odd-items", "reward": 0.0,
     "segments": [None, 3, "x", {}, {"turns": "x", "policy_versions": 5, "prefix_break": "x"},
                  {"index": None, "turns": [None, 1, {}, {"turn": None}], "policy_versions": None}]},
    {"step": 1, "rollout_id": "half/mapping", "segments": {"a": 1}, "outcome": {"status": "infra_failure"}},
    {"step": "one", "rollout_id": ["a", "list"], "reward": "high", "outcome": 7, "num_turns": "many"},
)
HALF_AUDITS = (
    {"step": 2, "rollout_id": "audit/empty"},
    {"step": 2, "rollout_id": "audit/wrong-types", "segment_index": 0, "num_segments": None, "token_ids": "abc",
     "token_texts": 7, "version_spans": {"x": 1}, "weights": "heavy", "action_mask": None, "mis_masked": 1},
    {"step": 2, "rollout_id": "audit/short-arrays", "segment_index": 0, "token_ids": [1, 2, 3, 4],
     "action_mask": [0, 1], "weights": [None, "x"], "behavior_logprobs": [None, -0.5], "trainer_logprobs": [None],
     "ratios": [], "version_spans": [None, 5, {"start": 0}, {"start": 1, "end": 3}]},
)


def write_hostile_run(root: Path) -> Path:
    """One run under ``root`` in which every field the page draws holds ``payload(<field name>)`` (numbers
    included: nothing checks a row's types before it is written), next to half-structured rows.

    Rollout 0 carries the payloads and has a token-audit row for its segment 0; rollout 1's audit row has a
    payload for a ``segment_index``. Step 1 logs enough for every panel of the Overview and for findings
    with a jump (a same-weights mismatch, truncation), under names that hold payloads: a metric, an
    evaluation split, a checkpoint kind. The rows are written as raw JSONL, the way a broken recipe could."""
    run = root / HOSTILE_RUN
    run.mkdir(parents=True)
    hostile_id = payload("rollout_id")
    (run / "run.json").write_text(json.dumps({
        "model": payload("model"), "tags": [payload("run-tag")], "recipe": payload("recipe"),
        "total_steps": payload("total_steps"), "status": payload("status"),
        "config": {payload("key"): payload("value")},
    }), encoding="utf-8")
    append(run / "metrics.jsonl", {
        "step": 1, "loss": 0.5, payload("metric"): 1.0, "timing_s/step": 2.0, "timing_s/train": 0.5,
        "critic/rewards/mean": 0.5, "response_length/mean": 40.0, "response_length/clip_ratio": 0.9,
        "rollout_corr/k3_kl": 0.5, "rollout_corr/rollout_is_eff_sample_size": 0.1, "train_infer_mismatch/k3_kl": 0.5,
        f"task/eval_{payload('split')}_accuracy": 0.5, "task/eval_plain_accuracy": 0.25, "val/pass_at_1": 0.5},
           {"step": 2, "loss": payload("loss"), "train/reward_mean": None}, {"step": "two"}, {})
    append(run / "eval.jsonl", {"step": 1, "mean_reward": 0.5, payload("eval"): 1.0}, {"step": None, "pass@1": "x"})
    append(run / "checkpoints.jsonl", {"step": payload("checkpoint-step"), "name": payload("checkpoint"),
                                       "path": payload("path"), "seconds": payload("seconds")},
           {"step": 1, "kind": payload("kind"), "name": "k", "path": "mint://x/k", "elapsed_s": payload("elapsed")},
           {})
    append(run / "events.jsonl",
           {"ph": "X", "name": payload("span"), "cat": payload("cat"), "ts": 0, "dur": 1000, "pid": 1, "tid": 1,
            "args": {payload("arg"): payload("arg-value"), "step": 1}},
           {"ph": "M", "name": "process_name", "pid": 1, "tid": 0, "args": {"name": payload("lane")}},
           {"ph": "X", "name": "odd", "ts": "soon", "dur": None, "pid": "x", "tid": []}, {"ph": "X"})
    append(run / "rollouts.jsonl", {
        "step": 1, "rollout_id": hostile_id, "task_id": payload("task_id"), "group_id": payload("group_id"),
        "reward": 1.0, "advantage": 0.25, "scores": {payload("score"): 1.0},
        "tags": {payload("tag-key"): payload("tag")},
        "outcome": {"status": "verdict", "detail": payload("detail")}, "prompt_tokens": 3, "response_tokens": 2,
        "num_turns": payload("num_turns"), "min_policy_version": payload("min"), "max_policy_version": payload("max"),
        "segments": [{
            "index": payload("seg.index"), "policy_versions": [payload("policy_versions"), 2], "num_tokens": 5,
            "prompt_tokens": 3, "response_tokens": 2, "truncated": True, "stale_masked": True,
            "prefix_break": {"prompt_tokens": payload("break"), "shared_tokens": 1, "previous_tokens": 2},
            "turns": [{"turn": payload("turn.turn"), "policy_version": payload("turn.policy_version"),
                       "prompt_tokens": 3, "response_tokens": 2, "stop_reason": payload("stop_reason"),
                       "prompt_text": payload("prompt_text"), "thinking_closed": False, "stale_masked": True,
                       "response_text": f"<think>{payload('thinking')}</think>{payload('response_text')}"}],
        }],
    }, {"step": 1, "rollout_id": "audit/hostile-segment", "task_id": "t", "reward": 0.0,
        "segments": [{"index": 0, "turns": []}]},
        *HALF_ROLLOUTS, *({"step": row["step"], "rollout_id": row["rollout_id"], "reward": 0.0} for row in HALF_AUDITS))
    append(run / "token_audit.jsonl", {
        "step": 1, "rollout_id": hostile_id, "task_id": payload("task_id"), "segment_index": 0,
        "num_segments": payload("num_segments"), "token_ids": [11, 12, 13, 14, 15],
        "token_texts": [payload("token_texts"), "a", "\n", " ", "b"], "action_mask": [0, 0, 0, 1, 1],
        "weights": [None, 0.0, 0.0, 1.0, 0.5], "behavior_logprobs": [None, None, None, -0.5, -0.25],
        "trainer_logprobs": [None, -1.0, -1.0, -0.75, -2.0], "ratios": [None, None, None, 0.7788, 0.17377],
        "mis_masked": [None, None, None, False, True],
        "mask_low": payload("mask_low"), "mask_high": payload("mask_high"),
        "version_spans": [{"turn": payload("span-turn"), "policy_version": payload("version_spans"), "start": 3,
                           "end": 5, "stale_masked": True}],
    }, {"step": 1, "rollout_id": "audit/hostile-segment", "segment_index": payload("segment_index"),
        "token_ids": [1]}, *HALF_AUDITS)
    return run
