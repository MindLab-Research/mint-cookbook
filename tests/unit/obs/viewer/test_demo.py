"""obs.viewer.demo: two synthetic runs written through the real writers, covering what the viewer shows."""

from __future__ import annotations

import ast
import inspect
import json
from collections import defaultdict
from pathlib import Path

import pytest

from mint_cookbook.obs.metrics import TRAIN_INFER_MISMATCH_KEYS
from mint_cookbook.obs.run import STREAMS
from mint_cookbook.obs.viewer import demo as demo_module
from mint_cookbook.obs.viewer.demo import (
    DEMO_RUNS,
    EVAL_SPLITS,
    GROUP_SIZE,
    GROUPS_PER_STEP,
    MIS_BAND,
    DemoRun,
    write_demo_runs,
)
from mint_cookbook.obs.viewer.diagnostics import MISMATCH_K3_KL_MAX
from mint_cookbook.obs.viewer.store import RunStore
from mint_cookbook.obs.viewer.views import build_snapshot

FILES = ["checkpoints.jsonl", "eval.jsonl", "events.jsonl", "metrics.jsonl", "rollouts.jsonl", "run.json",
         "token_audit.jsonl"]


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def runs(demo_root) -> dict[str, Path]:
    return {name: demo_root / name for name in DEMO_RUNS}


# ===== What is written, and how =====


def test_the_demo_writes_two_comparable_runs_with_every_stream(runs):
    assert DEMO_RUNS == {"demo-async-rl": "async", "demo-sync-rl": "sync"}
    for name, run in runs.items():
        assert sorted(path.name for path in run.iterdir()) == FILES, name  # plain JSON and JSONL, nothing else
        meta = json.loads((run / "run.json").read_text())
        assert meta["status"] == "finished" and meta["mode"] == DEMO_RUNS[name] and meta["total_steps"] == 8
        assert meta["summary"]["final_step"] == 8 and meta["ended_at"] >= meta["started_at"]
        assert len(rows(run / "metrics.jsonl")) == 8
        assert len(rows(run / "rollouts.jsonl")) == 8 * GROUPS_PER_STEP * GROUP_SIZE
        assert [row["step"] for row in rows(run / "eval.jsonl")] == [0, 2, 4, 6, 8]
    assert set(STREAMS.values()) | {"run.json", "events.jsonl"} == set(FILES)


def test_the_demo_goes_through_the_real_writers_and_the_real_rl_functions():
    """A demo that wrote its files by hand would stop proving that the viewer reads what the toolkit writes."""
    tree = ast.parse(inspect.getsource(demo_module))
    imported = {(node.module, alias.name) for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                for alias in node.names}
    for expected in ((".." + "run", "RunWriter"), (".." + "trace", "TraceRecorder"), (".." + "records", "rollout_row"),
                     (".." + "records", "token_audit_row")):
        level, _, module = expected[0].rpartition(".")
        assert any(name == expected[1] and (found or "").endswith(module) for found, name in imported), expected
    source = inspect.getsource(demo_module)
    for used in ("Trajectory.from_calls", "algo.compute_group_advantages", "algo.build_rl_datums",
                 "compute_data_metrics", "compute_offpolicy_metrics", "compute_train_infer_mismatch",
                 "compute_val_metrics", "log_token_audit",
                 "log_checkpoint", "log_eval", "log_rollout", "log_metrics", "write_summary"):
        assert used in source, used
    for forbidden in ("open(", "write_text", "json.dump", "mind_recursive", "runtime.client", "create_service_client"):
        assert forbidden not in source, forbidden


def test_the_rollouts_are_deterministic(demo_root, tmp_path):
    again = write_demo_runs(tmp_path)
    assert list(again) == list(DEMO_RUNS) and all(run.finished for run in again.values())
    for name in DEMO_RUNS:
        for stream in ("rollouts.jsonl", "token_audit.jsonl", "eval.jsonl", "checkpoints.jsonl"):
            assert (tmp_path / name / stream).read_bytes() == (demo_root / name / stream).read_bytes(), (name, stream)


# ===== Coverage: every state the viewer has a display for =====


def test_the_metrics_carry_the_verl_names_and_the_step_timings(runs):
    for name, run in runs.items():
        metrics = rows(run / "metrics.jsonl")
        assert [row["step"] for row in metrics] == list(range(1, 9))
        keys = set().union(*metrics)
        for key in ("critic/rewards/mean", "critic/advantages/mean", "response_length/mean", "prompt_length/mean",
                    "response_length/clip_ratio", "response/aborted_ratio", "num_turns/mean", "rollout_corr/kl",
                    "rollout_corr/k3_kl", "rollout_corr/log_ppl_abs_diff", "rollout_corr/rollout_is_eff_sample_size",
                    "rollout_corr/rollout_rs_masked_fraction", "actor/pg_loss", "actor/grad_norm", "actor/lr",
                    "perf/total_num_tokens", "val/reward/mean", "val/pass_at_1", "timing_s/rollout", "timing_s/train",
                    "timing_s/publish", "timing_s/save", "timing_s/eval", "timing_s/step"):
            assert key in keys, (name, key)
        assert all("/" in key or key in ("step", "policy_version") for key in keys)
        for row in metrics:
            parts = row["timing_s/rollout"] + row["timing_s/train"]
            assert 0 < parts <= row["timing_s/step"] + 1e-6
    async_keys = set().union(*rows(runs["demo-async-rl"] / "metrics.jsonl"))
    sync_keys = set().union(*rows(runs["demo-sync-rl"] / "metrics.jsonl"))
    assert any(key.startswith("async/") for key in async_keys)
    assert not any(key.startswith("async/") for key in sync_keys)
    masked = [row["rollout_corr/rollout_rs_masked_fraction"] for row in rows(runs["demo-async-rl"] / "metrics.jsonl")]
    assert max(masked) > 0 and all(row["rollout_corr/rollout_rs_masked_fraction"] == 0
                                   for row in rows(runs["demo-sync-rl"] / "metrics.jsonl"))


def test_the_demo_logs_the_same_weights_mismatch_and_an_evaluation_per_split(runs, demo_root):
    """What the Overview's drift and eval-breakdown panels read, without a false alarm: the demo's sampler
    and trainer agree on the same weights, so its mismatch stays far under the rule's threshold."""
    split_names = {f"demo/eval_{name}_exact_match" for name, _ in EVAL_SPLITS}
    assert len(split_names) == 3
    for name, run in runs.items():
        metrics = rows(run / "metrics.jsonl")
        for key in TRAIN_INFER_MISMATCH_KEYS:
            assert all(f"train_infer_mismatch/{key}" in row for row in metrics), (name, key)
        assert all(0 < row["train_infer_mismatch/k3_kl"] < MISMATCH_K3_KL_MAX / 10 for row in metrics), name
        assert all(row["train_infer_mismatch/p95_abs_logp_diff"] <= row["train_infer_mismatch/max_abs_logp_diff"]
                   for row in metrics), name
        assert all(row["train_infer_mismatch/tokens"] > 0 and row["timing_s/mismatch_probe"] > 0 for row in metrics)
        assert all(0.0 <= row["demo/unclosed_think_rate"] <= 1.0 for row in metrics)
        evals = rows(run / "eval.jsonl")
        assert [row["step"] for row in evals] == [0, 2, 4, 6, 8]
        for row in evals:
            assert {key for key in row if key.startswith("demo/")} == split_names
            assert all(isinstance(row[key], float) and 0.0 <= row[key] <= 1.0 for key in split_names)
            easy, agentic, hard = (row[f"demo/eval_{split}_exact_match"] for split in ("easy", "agentic", "hard"))
            assert easy > agentic > hard
        by_step = {row["step"]: row for row in metrics}
        for row in evals[1:]:  # the same numbers ride on the step's metrics row; step 0 has no such row
            assert {key: by_step[row["step"]][key] for key in split_names} == {key: row[key] for key in split_names}
        assert evals[-1]["demo/eval_hard_exact_match"] > evals[0]["demo/eval_hard_exact_match"]
    lag = max(row["rollout_corr/k3_kl"] for row in rows(runs["demo-async-rl"] / "metrics.jsonl"))
    floor = max(row["train_infer_mismatch/k3_kl"] for row in rows(runs["demo-async-rl"] / "metrics.jsonl"))
    assert lag > 10 * floor  # policy lag shows in the rollout KL and not in the same-weights mismatch
    store = RunStore(demo_root)
    for name in DEMO_RUNS:
        findings = build_snapshot(store.records(name))["diagnostics"]
        assert "train_infer_mismatch" not in {finding["rule"] for finding in findings}
        # The only error either run raises is the asynchronous run's planted burst of infrastructure failures.
        assert {finding["rule"] for finding in findings if finding["severity"] == "error"} <= (
            {"infra_failure"} if name == "demo-async-rl" else set())
        assert all(finding["drill"]["tab"] == "trajectories" for finding in findings)


def test_the_rollouts_cover_all_three_outcomes_zero_variance_groups_and_truncation(runs):
    for name, run in runs.items():
        rollouts = rows(run / "rollouts.jsonl")
        statuses = defaultdict(int)
        for row in rollouts:
            statuses[row["outcome"]["status"]] += 1
        assert set(statuses) == {"verdict", "no_verdict", "infra_failure"} and statuses["verdict"] > 150, name
        assert all(row["reward"] is None for row in rollouts if row["outcome"]["status"] != "verdict")
        groups = defaultdict(list)
        for row in rollouts:
            groups[(row["step"], row["group_id"])].append(row)
        assert len(groups) == 8 * GROUPS_PER_STEP and {len(group) for group in groups.values()} == {GROUP_SIZE}
        graded = [[row["reward"] for row in group if row["reward"] is not None] for group in groups.values()]
        assert any(len(set(rewards)) == 1 and len(rewards) >= 2 for rewards in graded), "a zero-variance group"
        assert any(len(set(rewards)) > 1 for rewards in graded)
        assert len({row["rollout_id"] for row in rollouts}) == len(rollouts)
        truncated = [row for row in rollouts if row["truncated"]]
        assert truncated and all(row["stop_reason"] == "length" for row in truncated)
        assert any(row["thinking_closed"] is False for row in truncated)
        assert any(row["thinking_closed"] is True for row in rollouts)
        assert all({"task_id", "group_id", "tags", "scores", "advantage", "latency_s"} <= set(row) for row in rollouts)
    infra = [sum(row["outcome"]["status"] == "infra_failure" for row in rows(runs["demo-async-rl"] / "rollouts.jsonl")
                 if row["step"] == step) for step in range(1, 9)]
    assert infra[2] == max(infra) and infra[2] >= 4  # the fault spike the diagnostics pick up
    cut = [sum(row["truncated"] for row in rows(runs["demo-sync-rl"] / "rollouts.jsonl") if row["step"] == step)
           for step in range(1, 9)]
    assert cut[4] == max(cut) and cut[4] >= 8


def test_multi_segment_trajectories_record_where_the_prefix_broke(runs):
    for name, run in runs.items():
        rollouts = rows(run / "rollouts.jsonl")
        multi = [row for row in rollouts if len(row["segments"]) > 1]
        assert multi and len(multi) < len(rollouts), name
        for row in multi:
            first, second = row["segments"][0], row["segments"][1]
            assert first["index"] == 0 and first["prefix_break"] is None and second["index"] == 1
            broke = second["prefix_break"]
            assert 0 <= broke["shared_tokens"] < broke["previous_tokens"] and broke["prompt_tokens"] > 0
            assert row["num_turns"] == sum(len(segment["turns"]) for segment in row["segments"])
            assert sum(segment["response_tokens"] for segment in row["segments"]) == row["response_tokens"]
            for segment in row["segments"]:
                assert segment["num_tokens"] >= segment["prompt_tokens"] and segment["policy_versions"]
                for turn in segment["turns"]:
                    assert isinstance(turn["prompt_text"], str) and isinstance(turn["response_text"], str)
        assert any("<think>" in turn["response_text"] and "</think>" in turn["response_text"]
                   for row in rollouts for segment in row["segments"] for turn in segment["turns"])
        assert any("<think>" in turn["response_text"] and "</think>" not in turn["response_text"]
                   for row in rollouts for segment in row["segments"] for turn in segment["turns"])
    asynchronous = rows(runs["demo-async-rl"] / "rollouts.jsonl")
    assert any(row["min_policy_version"] != row["max_policy_version"] for row in asynchronous)
    assert any(segment["stale_masked"] for row in asynchronous for segment in row["segments"])
    assert not any(segment["stale_masked"] for row in rows(runs["demo-sync-rl"] / "rollouts.jsonl")
                   for segment in row["segments"])


def test_the_token_audit_rows_line_up_token_by_token(runs):
    for name, run in runs.items():
        audits = rows(run / "token_audit.jsonl")
        by_id = {row["rollout_id"]: row for row in rows(run / "rollouts.jsonl")}
        assert audits and len({row["rollout_id"] for row in audits}) < len(by_id), name  # only some groups are audited
        for audit in audits:
            n = len(audit["token_ids"])
            for column in ("token_texts", "action_mask", "weights", "behavior_logprobs", "trainer_logprobs", "ratios",
                           "mis_masked"):
                assert len(audit[column]) == n, (name, column)
            rollout = by_id[audit["rollout_id"]]
            assert audit["num_segments"] == len(rollout["segments"]) and audit["step"] == rollout["step"]
            assert rollout["segments"][audit["segment_index"]]["num_tokens"] == n
            assert all((logprob is not None) == bool(mask)
                       for logprob, mask in zip(audit["behavior_logprobs"], audit["action_mask"], strict=True))
            spans = audit["version_spans"]
            assert spans and all(0 <= span["start"] < span["end"] <= n for span in spans)
            assert all(audit["action_mask"][i] for span in spans for i in range(span["start"], span["end"]))
        assert any(row["segment_index"] == 1 for row in audits)
    asynchronous = rows(runs["demo-async-rl"] / "token_audit.jsonl")
    assert {(row["mask_low"], row["mask_high"]) for row in asynchronous} == {MIS_BAND}
    masked = [(ratio, weight) for row in asynchronous
              for ratio, weight, flag in zip(row["ratios"], row["weights"], row["mis_masked"], strict=True) if flag]
    assert masked and all(not MIS_BAND[0] <= ratio <= MIS_BAND[1] for ratio, _ in masked)
    mixed = [row for row in asynchronous if len({span["policy_version"] for span in row["version_spans"]}) > 1]
    assert mixed, "a publish that landed mid-episode: one segment sampled by two policy versions"
    stale = [(row, span) for row in asynchronous for span in row["version_spans"] if span["stale_masked"]]
    assert stale and all(row["weights"][i] == 0 for row, span in stale for i in range(span["start"], span["end"]))
    assert not any(flag for row in rows(runs["demo-sync-rl"] / "token_audit.jsonl") for flag in row["mis_masked"])


def test_checkpoints_keep_the_full_mint_path_and_the_timeline_has_every_lane(runs):
    for name, run in runs.items():
        checkpoints = rows(run / "checkpoints.jsonl")
        assert checkpoints and {row["kind"] for row in checkpoints} >= {"sampler", "state"}, name
        for row in checkpoints:
            assert row["path"].startswith("mint://") and row["name"] in row["path"]
            assert row["elapsed_s"] > 0 and row["policy_version"] >= 1 and 1 <= row["step"] <= 8
        events = rows(run / "events.jsonl")
        assert {event["cat"] for event in events} == {"step", "rollout", "trainer", "publish", "eval", "checkpoint"}
        assert all(event["ph"] == "X" and event["dur"] > 0 for event in events)
        assert len({event["tid"] for event in events if event["cat"] == "rollout"}) > 1  # concurrent rollouts
    publishes = [len([row for row in rows(run / "checkpoints.jsonl") if row["kind"] == "sampler"])
                 for run in runs.values()]
    assert publishes[0] < publishes[1]  # the asynchronous run publishes every other step


def test_the_viewer_reads_what_the_demo_wrote(demo_root):
    store = RunStore(demo_root)
    assert store.run_ids() == list(DEMO_RUNS)
    for name in DEMO_RUNS:
        snapshot = build_snapshot(store.records(name))
        assert snapshot["run"]["status"] == "finished" and snapshot["kpis"]["step"] == 8
        assert [step["status"] for step in snapshot["steps"]] == ["done"] * 8
        assert any(group["zero_variance"] for group in snapshot["groups"])
        assert sum(step["zero_variance_groups"] for step in snapshot["steps"]) >= 4
    rules = {name: {item["rule"] for item in build_snapshot(store.records(name))["diagnostics"]} for name in DEMO_RUNS}
    assert "infra_failure" in rules["demo-async-rl"] and "truncation" in rules["demo-sync-rl"]


# ===== Half-steps and the live run =====


def test_a_live_demo_leaves_the_asynchronous_run_in_the_middle_of_a_step(tmp_path):
    runs = write_demo_runs(tmp_path, total_steps=4, live=True)
    live, done = runs["demo-async-rl"], runs["demo-sync-rl"]
    assert done.finished and done.step == 4 and not live.finished
    store = RunStore(tmp_path)
    snapshot = build_snapshot(store.records("demo-async-rl"))
    assert snapshot["run"]["status"] == "running"
    assert "ended_at" not in json.loads((tmp_path / "demo-async-rl" / "run.json").read_text())
    assert len(rows(tmp_path / "demo-async-rl" / "metrics.jsonl")) == live.step == 2
    sampled = {row["step"] for row in rows(tmp_path / "demo-async-rl" / "rollouts.jsonl")}
    assert sampled == {1, 2, 3}  # step 3 is sampled and not yet trained
    assert snapshot["steps"][-1]["step"] == 3 and snapshot["steps"][-1]["status"] == "running"
    assert live.advance() is True and live.step == 3  # the second half of step 3
    seen = 0
    while live.advance():
        seen += 1
    assert seen == 1 and live.finished and live.step == 4 and live.advance() is False
    final = build_snapshot(store.records("demo-async-rl"))
    assert final["run"]["status"] == "finished" and [step["status"] for step in final["steps"]] == ["done"] * 4


def test_finish_is_idempotent_and_a_short_run_is_complete(tmp_path):
    run = DemoRun(tmp_path / "one", "sync", total_steps=1)
    assert run.advance() is True and run.step == 0  # sampled
    assert run.advance() is False and run.step == 1 and run.finished
    before = (tmp_path / "one" / "run.json").read_bytes()
    run.finish()
    run.finish()
    assert (tmp_path / "one" / "run.json").read_bytes() == before
    assert json.loads(before)["status"] == "finished"
    with pytest.raises(ValueError, match="async or sync"):
        DemoRun(tmp_path / "two", "offline")
    assert not (tmp_path / "two").exists()
