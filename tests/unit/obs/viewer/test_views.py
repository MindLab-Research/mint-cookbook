"""obs.viewer.views: status, KPIs, the step timeline, the candidate matrix, metric groups, the CSV, and the
Overview's six cards and six panels."""

from __future__ import annotations

import csv
import io
import json
import time
from collections import defaultdict

import pytest

from mint_cookbook.obs.run import RunWriter, local_host_id
from mint_cookbook.obs.trace import TraceRecorder
from mint_cookbook.obs.viewer import views
from mint_cookbook.obs.viewer.store import RunStore, rollout_index_row
from mint_cookbook.obs.viewer.views import (
    build_snapshot,
    checkpoint_summary,
    declared_eval_only,
    declared_training,
    ema,
    eval_splits,
    group_matrix,
    group_signal,
    is_eval_rollout,
    is_training_step,
    metric_groups,
    metric_series,
    metrics_csv,
    rows_by_step,
    run_status,
    run_summary,
    scalar_signal,
    signal_kind,
    step_timeline,
    training_steps,
    untrained_steps,
)

from .conftest import append, payload, write_hostile_run


def index(*rows: dict) -> list[dict]:
    return [rollout_index_row(i, row) for i, row in enumerate(rows)]


def scored(step: int, group: str, reward: float | None, status: str = "verdict") -> dict:
    return {"step": step, "task_id": group.split("@")[0], "group_id": group, "rollout_id": f"{group}/{reward}",
            "outcome": {"status": status}, "reward": reward}


# ===== Status and metadata =====


def test_status_is_what_the_writer_recorded_and_otherwise_follows_pid_or_silence(monkeypatch):
    now = 1_000_000.0
    here = "a1b2c3d4e5f60708"
    other = "ffffffffffffffff"
    assert views.STALE_AFTER_S == 1800.0
    assert views.ALIVE_PID_STALE_AFTER_S == 21600.0
    # Terminal status always wins, regardless of PID liveness or silence duration.
    assert run_status({"status": "finished", "pid": 42, "host_id": here}, now - 10_000, now,
                      host_id=here, pid_alive=lambda _pid: True) == "finished"
    assert run_status({"status": "finished", "pid": 42, "host_id": here}, now, now,
                      host_id=here, pid_alive=lambda _pid: False) == "finished"
    assert run_status({"status": "failed", "error": "x", "pid": 42, "host_id": here}, now, now,
                      host_id=here, pid_alive=lambda _pid: True) == "failed"
    assert run_status({"error": "KeyError: task", "pid": 42, "host_id": here}, now, now,
                      host_id=here, pid_alive=lambda _pid: True) == "failed"  # a writer from before `status`
    # (a) Same-host alive PID stays running across long silent steps (15 min -> running), up to the 6h cap.
    assert run_status({"pid": 42, "host_id": here}, now - 900, now,
                      host_id=here, pid_alive=lambda pid: pid == 42) == "running"
    assert run_status({"pid": 42, "host_id": here}, now - views.ALIVE_PID_STALE_AFTER_S, now,
                      host_id=here, pid_alive=lambda pid: pid == 42) == "running"
    # Past the 6h cap (e.g. 7h silent: PID reuse / PID 1 / zombie), even an existing PID degrades to stale.
    assert run_status({"pid": 42, "host_id": here}, now - 7 * 3600, now,
                      host_id=here, pid_alive=lambda pid: pid == 42) == "stale"
    assert run_status({"pid": 42, "host_id": here}, now - 300, now,
                      host_id=here, pid_alive=lambda pid: pid == 42, alive_stale_after_s=120.0) == "stale"
    assert run_status({"pid": 42, "host_id": here}, None, now,
                      host_id=here, pid_alive=lambda pid: pid == 42) == "stale"
    # (b) Same-host dead PID reports stopped immediately without waiting for the stale timeout.
    assert run_status({"pid": 42, "host_id": here}, now - 1, now,
                      host_id=here, pid_alive=lambda _pid: False) == "stopped"
    # When pid_alive returns None (e.g. non-POSIX platform), fall back to mtime / stale, never stopped.
    assert run_status({"pid": 42, "host_id": here}, now - 600, now,
                      host_id=here, pid_alive=lambda _pid: None) == "running"
    assert run_status({"pid": 42, "host_id": here}, now - views.STALE_AFTER_S - 1, now,
                      host_id=here, pid_alive=lambda _pid: None) == "stale"
    # (c) Missing PID or foreign host_id stays running within STALE_AFTER_S (e.g. 10 min silent).
    assert run_status({}, now - 600, now, host_id=here) == "running"
    assert run_status({"pid": 42, "host_id": other}, now - 600, now,
                      host_id=here, pid_alive=lambda _pid: False) == "running"
    # (d) Missing PID or foreign host_id becomes stale (not stopped) once past STALE_AFTER_S.
    assert run_status({}, now - views.STALE_AFTER_S - 1, now, host_id=here) == "stale"
    assert run_status({"pid": 42, "host_id": other}, now - views.STALE_AFTER_S - 1, now,
                      host_id=here, pid_alive=lambda _pid: True) == "stale"
    assert run_status({}, None, now, host_id=here) == "stale"
    assert run_status({"status": "weird"}, now - 5, now, host_id=here) == "running"
    # Invalid PIDs fall back safely to the silence window instead of crashing.
    for bad_pid in (0, -1, True, "42", None):
        assert run_status({"pid": bad_pid, "host_id": here}, now - 5, now, host_id=here) == "running"
        assert run_status({"pid": bad_pid, "host_id": here}, now - views.STALE_AFTER_S - 1, now,
                          host_id=here) == "stale"

    # Real _pid_alive behaviour on POSIX: PermissionError -> alive, ProcessLookupError / OverflowError -> dead.
    def raise_perm(_pid, _sig):
        raise PermissionError

    def raise_missing(_pid, _sig):
        raise ProcessLookupError

    def raise_overflow(_pid, _sig):
        raise OverflowError

    monkeypatch.setattr(views.os, "name", "posix")
    monkeypatch.setattr(views.os, "kill", raise_perm)
    assert run_status({"pid": 99, "host_id": here}, now - 900, now, host_id=here) == "running"
    monkeypatch.setattr(views.os, "kill", raise_missing)
    assert run_status({"pid": 99, "host_id": here}, now - 1, now, host_id=here) == "stopped"
    monkeypatch.setattr(views.os, "kill", raise_overflow)
    assert run_status({"pid": 10**30, "host_id": here}, now - 1, now, host_id=here) == "stopped"

    # Non-POSIX (Windows): os.kill MUST NEVER be called (signal 0 terminates on Windows); falls back to mtime/stale.
    def must_not_call_kill(_pid, _sig):
        raise AssertionError("os.kill must never be called when os.name != 'posix'")

    monkeypatch.setattr(views.os, "name", "nt")
    monkeypatch.setattr(views.os, "kill", must_not_call_kill)
    assert views._pid_alive(42) is None
    assert run_status({"pid": 42, "host_id": here}, now - 600, now, host_id=here) == "running"
    assert run_status({"pid": 42, "host_id": here}, now - views.STALE_AFTER_S - 1, now, host_id=here) == "stale"


def test_metadata_is_read_at_the_top_level_first_then_in_the_config(tmp_path):
    writer = RunWriter(tmp_path / "run")
    writer.write_run(model="top/model", mode="async", tags=["a", "b"], session_id="s-1",
                     config={"model": "config/model", "rank": 16, "total_steps": 20, "learning_rate": 1e-4})
    writer.log_metrics({"loss": 1.0}, step=3)
    records = RunStore(tmp_path).records("run")
    summary = run_summary(records, now=records.updated_at + 1, host_id=local_host_id(), pid_alive=lambda _pid: True)
    assert (summary["model"], summary["rank"], summary["mode"]) == ("top/model", 16, "async")
    assert summary["total_steps"] == 20
    assert (summary["tags"], summary["session_id"], summary["recipe"]) == (["a", "b"], "s-1", None)
    assert (summary["id"], summary["status"], summary["step"], summary["rollouts"]) == ("run", "running", 3, 0)
    assert summary["status_detail"] is None
    assert summary["started_at"] and summary["ended_at"] is None and summary["error"] is None
    assert "host_id" not in summary and "pid" not in summary


def test_rows_of_one_step_are_merged_and_rows_without_a_step_are_left_out():
    merged = rows_by_step([{"step": 2, "a": 1}, {"step": 1, "a": 0}, {"step": 2, "b": 5, "a": 9}, {"a": 7},
                           {"step": "x"}, {"step": True}])
    assert merged == {1: {"step": 1, "a": 0}, 2: {"step": 2, "a": 9, "b": 5}} and list(merged) == [1, 2]


# ===== The candidate matrix =====


def test_the_matrix_has_a_row_per_group_and_a_cell_per_rollout():
    rows = index(scored(1, "a@1", 1.0), scored(1, "a@1", 0.0), scored(1, "a@1", None, "no_verdict"),
                 scored(1, "a@1", None, "infra_failure"), scored(1, "b@1", 1.0), scored(1, "b@1", 1.0),
                 scored(2, "a@2", 0.5))
    first, second, third = group_matrix(rows)
    assert (first["step"], first["group_id"], first["task_id"]) == (1, "a@1", "a")
    assert first["cells"] == [[0, "+", 1.0], [1, "0", 0.0], [2, "?", None], [3, "x", None]]
    assert first["zero_variance"] is False and first["reward_mean"] == 0.5  # failures are not in the mean
    assert second["zero_variance"] is True and second["reward_mean"] == 1.0
    assert third["zero_variance"] is None  # one rollout: nothing to compare


def test_zero_variance_follows_the_package_rule():
    one_graded = group_matrix(index(scored(1, "g", 1.0), scored(1, "g", None, "infra_failure")))[0]
    assert one_graded["zero_variance"] is True  # every graded reward is equal, as in rl.algo.is_zero_variance
    none_graded = group_matrix(index(scored(1, "g", None, "no_verdict"), scored(1, "g", None, "infra_failure")))[0]
    assert none_graded["zero_variance"] is None and none_graded["reward_mean"] is None
    all_zero = group_matrix(index(scored(1, "g", 0.0), scored(1, "g", 0.0)))[0]
    assert all_zero["zero_variance"] is True and [cell[1] for cell in all_zero["cells"]] == ["0", "0"]


# ===== The step timeline =====


def test_the_timeline_splits_each_step_into_rollout_train_and_publish():
    metrics = rows_by_step([
        {"step": 1, "timing_s/rollout": 6.0, "timing_s/train": 3.0, "timing_s/publish": 1.0, "timing_s/save": 0.5,
         "timing_s/step": 12.0, "timing_s/eval": 1.5, "critic/rewards/mean": 0.4},
        {"step": 2, "timing_s/train": 2.0}])
    rows = index(scored(1, "a@1", 1.0), scored(1, "a@1", 1.0), scored(1, "b@1", 0.0), scored(1, "b@1", None,
                 "infra_failure"))
    first, second = step_timeline(metrics, rows, group_matrix(rows), [], "finished")
    assert first["phases"] == {"rollout": 6.0, "train": 3.0, "publish": 1.5}  # save counts with publish
    assert (first["total_s"], first["other_s"], first["extra"]) == (12.0, 1.5, {"timing_s/eval": 1.5})
    assert (first["status"], first["reward_mean"]) == ("done", 0.4)
    assert (first["groups"], first["zero_variance_groups"]) == (2, 2)
    assert first["cells"] == {"+": 2, "0": 1, "?": 0, "x": 1}
    assert second["phases"] == {"train": 2.0} and second["total_s"] == 2.0 and second["other_s"] == 0.0  # an SFT step
    assert second["cells"] == {"+": 0, "0": 0, "?": 0, "x": 0}


def test_a_step_without_timing_metrics_takes_its_phases_from_the_spans(tmp_path):
    recorder = TraceRecorder.in_run_dir(tmp_path / "run")
    origin = time.monotonic()
    recorder.complete("r0", "rollout", origin, origin + 4.0, tid=0, step=1)
    recorder.complete("r1", "rollout", origin + 1.0, origin + 6.0, tid=1, step=1)  # concurrent: extent, not sum
    recorder.complete("fb", "trainer", origin + 6.0, origin + 8.0, step=1)
    recorder.complete("publish", "publish", origin + 8.0, origin + 9.0, step=1)
    recorder.complete("save", "checkpoint", origin + 9.0, origin + 9.5, step=1)
    recorder.complete("no step", "rollout", origin, origin + 99.0)
    recorder.complete("other lane", "eval", origin, origin + 50.0, step=1)
    events = RunStore(tmp_path).records("run").events
    (entry,) = step_timeline({1: {"step": 1, "loss": 1.0}}, [], [], events, "finished")
    assert entry["phases"] == pytest.approx({"rollout": 6.0, "train": 2.0, "publish": 1.5}, abs=0.01)
    assert entry["total_s"] == pytest.approx(9.5, abs=0.01)
    timed = step_timeline({1: {"step": 1, "timing_s/train": 3.0}}, [], [], events, "finished")[0]
    assert timed["phases"] == {"train": 3.0}  # logged timings win over spans


def test_a_step_with_rollouts_but_no_metrics_row_is_in_progress_only_while_the_run_is():
    metrics = rows_by_step([{"step": 1, "timing_s/step": 5.0}])
    rows = index(scored(1, "a@1", 1.0), scored(2, "a@2", 1.0), scored(2, "a@2", 0.0))
    running = step_timeline(metrics, rows, group_matrix(rows), [], "running")
    assert [(entry["step"], entry["status"]) for entry in running] == [(1, "done"), (2, "running")]
    assert running[1]["cells"]["+"] == 1 and running[1]["groups"] == 1
    for status in ("finished", "failed", "stopped", "stale"):
        assert [entry["step"] for entry in step_timeline(metrics, rows, group_matrix(rows), [], status)] == [1]
    first = step_timeline({}, index(scored(1, "a@1", 1.0)), [], [], "running")
    assert [(entry["step"], entry["status"]) for entry in first] == [(1, "running")]  # the very first step
    stale = step_timeline(rows_by_step([{"step": 3}]), rows, [], [], "running")
    assert [entry["step"] for entry in stale] == [3]  # rollouts of older steps do not reopen them


# ===== Metrics =====


def test_series_hold_only_finite_numbers_and_evaluations_are_namespaced():
    series = metric_series(rows_by_step([{"step": 1, "loss": 2.0, "note": "text", "flag": True, "bad": None},
                                         {"step": 3, "loss": 1.0, "critic/rewards/mean": 0.5}]),
                           [{"step": 0, "pass_at_1": 0.25, "policy_version": 0}, {"step": 2, "pass_at_1": 0.5}])
    assert series == {"loss": [[1, 2.0], [3, 1.0]], "critic/rewards/mean": [[3, 0.5]],
                      "eval/pass_at_1": [[0, 0.25], [2, 0.5]], "eval/policy_version": [[0, 0]]}


def test_metric_groups_follow_verl_and_leave_room_for_sft_and_dpo():
    rl = metric_groups(["critic/rewards/mean", "val/pass_at_1", "eval/pass_at_1", "rollout_corr/kl",
                        "response_length/mean", "response_length_non_aborted/mean", "prompt_length/max",
                        "num_turns/mean", "response/aborted_ratio", "actor/pg_loss", "timing_s/step",
                        "perf/total_num_tokens", "async/staleness_mean", "policy_version",
                        "train_infer_mismatch/k3_kl", "train_infer_mismatch/tokens"])
    assert [group["title"] for group in rl] == ["Rewards & Eval", "Off-Policy", "Train-Infer Mismatch",
                                                "Length & Turns", "Actor / Timing / Async", "Training scalars"]
    assert rl[0]["names"] == ["critic/rewards/mean", "eval/pass_at_1", "val/pass_at_1"]
    assert rl[1]["names"] == ["rollout_corr/kl"]
    assert rl[2]["names"] == ["train_infer_mismatch/k3_kl", "train_infer_mismatch/tokens"]  # next to Off-Policy
    assert rl[4]["names"] == ["actor/pg_loss", "async/staleness_mean", "perf/total_num_tokens", "timing_s/step"]
    without = metric_groups(["critic/rewards/mean", "rollout_corr/kl", "actor/pg_loss"])  # a run that never measured it
    assert [group["title"] for group in without] == ["Rewards & Eval", "Off-Policy", "Actor / Timing / Async"]
    sft = metric_groups(["loss", "learning_rate", "grad_norm"])
    assert sft == [{"title": "Training scalars", "names": ["grad_norm", "learning_rate", "loss"]}]
    dpo = metric_groups(["dpo/reward_margin", "dpo/accuracy", "loss", "zeta/x", "timing_s/train"])
    assert [group["title"] for group in dpo] == ["Actor / Timing / Async", "Training scalars", "dpo", "zeta"]
    assert metric_groups([]) == []


def test_the_csv_has_a_row_per_step_and_a_column_per_series():
    text = metrics_csv([{"step": 2, "loss": 1.0, "critic/rewards/mean": 0.5, "note": "skipped"},
                        {"step": 1, "loss": 2.0}], [{"step": 2, "pass_at_1": 0.75}, {"step": 0, "pass_at_1": 0.25}])
    rows = list(csv.reader(io.StringIO(text)))
    assert rows == [["step", "critic/rewards/mean", "eval/pass_at_1", "loss"], ["0", "", "0.25", ""],
                    ["1", "", "", "2.0"], ["2", "0.5", "0.75", "1.0"]]
    assert metrics_csv([]) == "step\n"
    formula = metrics_csv([{"step": 1, "=HYPERLINK(\"x\")": 1.0, "+sum": 2.0, "@x": 3.0, "-y": 4.0}])
    header = next(csv.reader(io.StringIO(formula)))
    assert all(name.startswith("'") for name in header[1:])  # never run as a spreadsheet formula


# ===== KPIs and the snapshot =====


def test_the_demo_snapshot_is_strict_json_and_its_numbers_agree_with_the_files(demo_root):
    store = RunStore(demo_root)
    for run_id in store.run_ids():
        records = store.records(run_id)
        snapshot = build_snapshot(records)
        json.dumps(snapshot, allow_nan=False)
        kpis = snapshot["kpis"]
        assert kpis["step"] == kpis["total_steps"] == 8 and kpis["progress"] == 1.0
        assert kpis["rollouts"] == len(records.rollouts) == 8 * 4 * 6
        assert kpis["valid_rollouts"] + kpis["no_verdict"] + kpis["infra_failure"] == kpis["rollouts"]
        assert kpis["infra_failure"] > 0 and kpis["no_verdict"] > 0
        assert 0 < kpis["zero_variance_groups"] < kpis["groups"] <= 32
        assert kpis["zero_variance_share"] == kpis["zero_variance_groups"] / kpis["groups"]
        assert kpis["train_reward"] == records.metrics[-1]["critic/rewards/mean"] and kpis["train_reward_step"] == 8
        assert kpis["eval_pass_at_1"] == records.evals[-1]["pass_at_1"] and kpis["eval_step"] == 8
        assert kpis["generated_tokens"] == sum(row["response_tokens"] for row in records.rollouts)
        assert kpis["total_tokens"] == sum(row["perf/total_num_tokens"] for row in records.metrics)
        assert kpis["policy_version"] == max(row["policy_version"] for row in records.checkpoints)
        assert snapshot["run"]["status"] == "finished" and snapshot["version"].endswith("-finished")
        assert [entry["step"] for entry in snapshot["steps"]] == list(range(1, 9))
        expected_wait = "buffer_wait" if run_id == "demo-async-rl" else "rollout"
        assert all(set(entry["phases"]) >= {expected_wait, "train"} and entry["total_s"] > 0
                   for entry in snapshot["steps"])
        assert sum(sum(entry["cells"].values()) for entry in snapshot["steps"]) == kpis["rollouts"]
        assert len(snapshot["groups"]) == 32 and all(len(group["cells"]) == 6 for group in snapshot["groups"])
        assert snapshot["num_events"] == len(records.events) > 100
        assert [group["title"] for group in snapshot["metrics"]["groups"]][:5] == [
            "Rewards & Eval", "Off-Policy", "Train-Infer Mismatch", "Length & Turns", "Actor / Timing / Async"]
        assert snapshot["checkpoints"] == records.checkpoints and snapshot["diagnostics"]


def test_the_snapshot_version_changes_with_the_status_alone(tmp_path):
    writer = RunWriter(tmp_path / "run")
    writer.write_run(config={"rank": 8, "custom_tag": "keep-me", "host_id": "user-chosen"})
    writer.log_metrics({"loss": 1.0}, step=1)
    records = RunStore(tmp_path).records("run")
    here = records.run.get("host_id") or "local-host"
    live = build_snapshot(records, now=records.updated_at + 1, host_id=here, pid_alive=lambda _pid: True)
    dead = build_snapshot(records, now=records.updated_at + 1, host_id=here, pid_alive=lambda _pid: False)
    stale = build_snapshot(records, now=records.updated_at + views.STALE_AFTER_S + 1, host_id="other-host")
    assert (live["run"]["status"], dead["run"]["status"], stale["run"]["status"]) == ("running", "stopped", "stale")
    assert live["run"]["status_detail"] is None and dead["run"]["status_detail"] is None
    assert stale["run"]["status_detail"] == views._stale_note()
    assert len({live["version"], dead["version"], stale["version"]}) == 3  # polling with `since` sees every transition
    # Top-level pid/host_id never leak into run metadata; user-defined config keys are preserved untouched.
    assert "host_id" not in live["run"] and "pid" not in live["run"]
    assert live["config"] == {"rank": 8, "custom_tag": "keep-me", "host_id": "user-chosen"}
    if local_host_id() is not None:
        assert local_host_id() not in json.dumps(live)


def test_an_sft_run_and_an_empty_run_have_a_complete_snapshot(tmp_path):
    with RunWriter(tmp_path / "sft") as writer:
        writer.write_run(config={"model": "m", "total_steps": 4})
        for step in (1, 2):
            writer.log_metrics({"loss": 2.0 / step, "learning_rate": 1e-4, "timing_s/train": 1.5}, step=step)
        writer.log_checkpoint({"step": 2, "kind": "state", "name": "s2", "path": "mint://sft/checkpoints/s2"})
    RunWriter(tmp_path / "empty")
    store = RunStore(tmp_path)
    sft = build_snapshot(store.records("sft"))
    json.dumps(sft, allow_nan=False)
    kpis = sft["kpis"]
    assert (kpis["step"], kpis["total_steps"], kpis["progress"]) == (2, 4, 0.5)
    assert (kpis["rollouts"], kpis["groups"], kpis["zero_variance_share"]) == (0, 0, None)
    assert kpis["train_reward"] is None and kpis["eval_pass_at_1"] is None and kpis["generated_tokens"] is None
    assert kpis["policy_version"] is None and sft["groups"] == [] and sft["diagnostics"] == []
    assert sft["metrics"]["groups"] == [{"title": "Actor / Timing / Async", "names": ["timing_s/train"]},
                                        {"title": "Training scalars", "names": ["learning_rate", "loss"]}]
    assert [entry["phases"] for entry in sft["steps"]] == [{"train": 1.5}, {"train": 1.5}]
    assert sft["run"]["status"] == "finished" and sft["run"]["model"] == "m"
    assert sft["checkpoints"][0]["path"] == "mint://sft/checkpoints/s2"
    empty_records = store.records("empty")
    empty = build_snapshot(empty_records, now=empty_records.updated_at + 1,
                           host_id=empty_records.run.get("host_id") or "local", pid_alive=lambda _pid: True)
    assert empty["steps"] == [] and empty["kpis"]["step"] is None and empty["metrics"] == {"series": {}, "groups": []}
    assert empty["run"]["status"] == "running" and empty["num_events"] == 0


def test_a_run_logged_with_plain_rows_still_gets_kpis(tmp_path):
    """A recipe that hand-writes its rollout rows (no `outcome`, a `prompt_id`) is read by reward."""
    writer = RunWriter(tmp_path / "run")
    for index_, reward in enumerate((1.0, 1.0, 0.0, None)):
        writer.log_rollout({"step": 1, "prompt_id": "p-1", "rollout_id": f"p-1/{index_}", "reward": reward})
    writer.log_metrics({"policy_version": 4}, step=1)
    records = RunStore(tmp_path).records("run")
    snapshot = build_snapshot(records, now=records.updated_at + 1,
                              host_id=records.run.get("host_id") or "local", pid_alive=lambda _pid: True)
    assert (snapshot["kpis"]["valid_rollouts"], snapshot["kpis"]["no_verdict"]) == (3, 1)
    assert snapshot["kpis"]["policy_version"] == 4 and snapshot["kpis"]["generated_tokens"] is None
    (group,) = snapshot["groups"]
    assert group["task_id"] == "p-1" and [cell[1] for cell in group["cells"]] == ["+", "+", "0", "?"]
    assert group["zero_variance"] is False


# ===== The Overview: which steps trained, and smoothing =====

CARD_KEYS = {"key", "label", "metric", "value", "unit", "step", "delta", "delta_from", "badge", "level", "subs",
             "note"}
PANEL_KEYS = {"key", "title", "kind", "compare", "axes", "series", "refs", "tips", "badges", "note", "empty"}
SERIES_KEYS = {"key", "label", "metric", "axis", "unit", "color", "points", "smooth", "counts"}
UNITS = {"num", "pct", "secs", "tokens"}


def overview_of(root, name: str) -> dict:
    """The Overview payload of one run under ``root``, checked to be strict JSON."""
    payload = build_snapshot(RunStore(root).records(name))["overview"]
    json.dumps(payload, allow_nan=False)
    return payload


def panel(payload: dict, key: str) -> dict:
    return next(item for item in payload["panels"] if item["key"] == key)


def card(payload: dict, key: str) -> dict:
    return next(item for item in payload["kpis"] if item["key"] == key)


def line(payload: dict, key: str, series: str) -> dict:
    return next(item for item in panel(payload, key)["series"] if item["key"] == series)


def test_a_training_step_is_one_the_optimizer_took():
    assert not is_training_step(0, {"critic/rewards/mean": 0.4, "timing_s/train": 1.0})  # step 0 is the baseline
    assert is_training_step(1, {"critic/rewards/mean": 0.4})  # a minimal loop: a reward and nothing else
    assert is_training_step(1, {"loss": 2.0})
    assert not is_training_step(1, {"critic/rewards/mean": 0.4, "val/pass_at_1": 0.3})  # an evaluation's rollouts
    for signal in ("timing_s/train", "actor/pg_loss", "rollout_corr/k3_kl", "train_infer_mismatch/k3_kl"):
        assert is_training_step(2, {"val/pass_at_1": 0.3, signal: 1.0}), signal
    assert declared_eval_only({"mode": "eval"}) and declared_eval_only({"config": {"eval_only": True}})
    assert not declared_eval_only({}) and not declared_eval_only({"mode": "sync", "config": {"eval_only": "yes"}})
    assert not declared_eval_only({"config": "not a mapping"})
    metrics = {0: {"val/pass_at_1": 0.2}, 1: {"critic/rewards/mean": 0.4, "timing_s/train": 1.0},
               2: {"val/pass_at_1": 0.3, "critic/rewards/mean": 0.9}, 3: {"actor/lr": 1e-4}}
    assert training_steps({}, metrics) == [1, 3]
    assert training_steps({"mode": "eval"}, metrics) == []  # recorded as evaluation only: nothing trained


def test_the_moving_average_is_debiased_and_leaves_one_or_two_points_alone():
    assert ema([]) == [] and ema([[3, 0.5]]) == [[3, 0.5]]
    assert ema([[1, 0.0], [2, 1.0]]) == [[1, 0.0], [2, 1.0]]  # two points: smoothing would misstate both
    smooth = ema([[1, 0.0], [5, 1.0], [9, 1.0]], weight=0.5)
    assert [step for step, _ in smooth] == [1, 5, 9]
    assert [value for _, value in smooth] == pytest.approx([0.0, 2 / 3, 6 / 7])
    flat = ema([[step, 0.25] for step in range(1, 30)])
    assert [value for _, value in flat] == pytest.approx([0.25] * 29)  # no start-up bias towards zero
    noisy = [[step, step % 2] for step in range(1, 40)]
    spread = [value for _, value in ema(noisy)][10:]
    assert max(spread) - min(spread) < 1.0 and 0.0 < min(spread) < max(spread) < 1.0


# ===== The Overview: group signal =====


def test_a_group_is_classified_by_the_rewards_of_its_graded_rollouts():
    assert signal_kind([]) == "failed"  # nothing was graded: every rollout failed or got no verdict
    assert signal_kind([0.0, 0.0, 0.0]) == "all_wrong" and signal_kind([-1.0, -1.0]) == "all_wrong"
    assert signal_kind([1.0, 1.0]) == "all_right" and signal_kind([0.5, 0.5, 0.5]) == "all_right"
    assert signal_kind([0.0, 1.0]) == "has_signal" and signal_kind([0.2, 0.2, 0.7]) == "has_signal"
    assert signal_kind([1.0]) == "all_right" and signal_kind([0.0]) == "all_wrong"  # one rollout: no contrast
    # The thresholds are 1e-9: a difference or a mean below that is rounding, not signal.
    assert signal_kind([1.0, 1.0 + 1e-12]) == "all_right" and signal_kind([0.0, 1e-12]) == "all_wrong"
    assert signal_kind([0.0, 2e-9]) == "has_signal" and signal_kind([1e-10, 1e-10]) == "all_wrong"
    assert views.SIGNAL_EPS == 1e-9 and views.SIGNAL_KINDS == ("has_signal", "all_wrong", "all_right", "failed")


def tagged(step: int, group: str, reward: float | None, status: str = "verdict", **tags) -> dict:
    return {**scored(step, group, reward, status), "tags": tags, "segments": [{"turns": [{"response_text": "x"}]}]}


def test_group_signal_counts_training_groups_from_the_index_and_leaves_evaluations_out():
    rows = index(
        tagged(0, "base@0", 1.0), tagged(0, "base@0", 0.0),  # step 0: the baseline evaluation
        tagged(1, "mixed@1", 1.0), tagged(1, "mixed@1", 0.0), tagged(1, "mixed@1", None, "infra_failure"),
        tagged(1, "hard@1", 0.0, split="train"), tagged(1, "hard@1", 0.0, split="train"),
        tagged(1, "easy@1", 1.0), tagged(1, "easy@1", 1.0),
        tagged(1, "lost@1", None, "infra_failure"), tagged(1, "lost@1", None, "no_verdict"),
        tagged(1, "eval@1", 1.0, phase="eval"), tagged(1, "eval@1", 0.0, phase="eval"),  # tagged: not training
        tagged(1, "held@1", 1.0, split="test"), tagged(1, "held@1", 0.0, stage="Validation"),
        tagged(2, "probe@2", 1.0), tagged(2, "probe@2", 0.0),  # step 2 logged an evaluation, not a train step
        tagged(3, "next@3", 0.0), tagged(3, "next@3", 1.0), tagged(3, "next@3", 1.0),  # in flight: no metrics row
    )
    assert all("segments" not in row and "response_text" not in json.dumps(row) for row in rows)  # the light index
    assert [is_eval_rollout(row) for row in rows[11:15]] == [True] * 4 and not is_eval_rollout(rows[5])
    counted = group_signal(rows, trained=[1], logged=[0, 1, 2])
    assert counted == [
        {"step": 1, "groups": 4, "has_signal": 1, "all_wrong": 1, "all_right": 1, "failed": 1},
        {"step": 3, "groups": 1, "has_signal": 1, "all_wrong": 0, "all_right": 0, "failed": 0}]
    assert all(sum(entry[kind] for kind in views.SIGNAL_KINDS) == entry["groups"] for entry in counted)
    assert group_signal(rows[:2], trained=[], logged=[0]) == [] and group_signal([], [1], [1]) == []
    assert group_signal(index({"rollout_id": "no-step", "reward": 1.0}), [1], [1]) == []


def test_the_group_signal_panel_reads_the_rollouts_and_its_card_reports_the_last_step(tmp_path):
    with RunWriter(tmp_path / "run") as writer:
        for step, groups in ((1, {"a": (1.0, 0.0), "b": (0.0, 0.0), "c": (1.0, 1.0), "d": (0.0, 0.0)}),
                             (2, {"a": (1.0, 0.0), "b": (1.0, 0.0), "c": (1.0, 1.0)})):
            for group, rewards in groups.items():
                for at, reward in enumerate(rewards):
                    writer.log_rollout({"step": step, "group_id": f"{group}@{step}", "reward": reward,
                                        "rollout_id": f"{group}/{step}/{at}", "outcome": {"status": "verdict"}})
            writer.log_metrics({"critic/rewards/mean": 0.5, "timing_s/train": 1.0}, step=step)
        writer.log_rollout({"step": 2, "group_id": "eval@2", "rollout_id": "e", "reward": 0.0,
                            "tags": {"phase": "eval"}, "outcome": {"status": "verdict"}})
    payload = overview_of(tmp_path, "run")
    signal = panel(payload, "signal")
    assert (signal["kind"], signal["compare"], signal["empty"]) == ("stack", False, None)
    assert signal["note"] == "training groups only \u00b7 from rollouts.jsonl"
    assert [item["key"] for item in signal["series"]] == ["has_signal", "all_wrong", "all_right"]  # none failed
    assert line(payload, "signal", "has_signal")["points"] == [[1, 0.25], [2, pytest.approx(2 / 3)]]
    assert line(payload, "signal", "has_signal")["counts"] == [[1, 1], [2, 2]]
    assert line(payload, "signal", "all_wrong")["points"] == [[1, 0.5], [2, 0.0]]
    assert line(payload, "signal", "all_right")["counts"] == [[1, 1], [2, 1]]
    assert signal["tips"] == [{"label": "groups", "unit": "num", "points": [[1, 4], [2, 3]]}]
    signal_card = card(payload, "signal_groups")
    assert (signal_card["value"], signal_card["unit"], signal_card["step"]) == (pytest.approx(2 / 3), "pct", 2)
    assert signal_card["note"] == "3 groups" and signal_card["level"] is None
    assert [(sub["label"], sub["value"]) for sub in signal_card["subs"]] == [
        ("all wrong", 0.0), ("all right", pytest.approx(1 / 3))]


def test_without_rollouts_the_group_signal_falls_back_to_scalars_or_says_why_it_is_empty(tmp_path):
    series = {"task/zero_variance_groups": [[1, 3], [2, 20], [3, 1], [4, 2]], "task/groups": [[1, 8], [2, 8], [4, 0]],
              "eval/task/zero_variance_groups": [[1, 1]], "eval/task/groups": [[1, 4]]}
    name, steps = scalar_signal(series, trained=[1, 2, 4])
    assert name == "task/zero_variance_groups"
    assert steps == [{"step": 1, "groups": 8, "has_signal": 5, "zero_variance": 3},
                     {"step": 2, "groups": 8, "has_signal": 0, "zero_variance": 8}]  # clamped; no total, no bar
    assert scalar_signal({"task/groups": [[1, 8]]}, [1]) == (None, [])
    assert scalar_signal({"eval/task/zero_variance_groups": [[1, 1]], "eval/task/groups": [[1, 4]]}, [1]) == (None, [])
    with RunWriter(tmp_path / "scalars") as writer:
        writer.log_metrics({"task/zero_variance_groups": 6, "task/groups": 8, "timing_s/train": 1.0}, step=1)
    with RunWriter(tmp_path / "neither") as writer:
        writer.log_metrics({"critic/rewards/mean": 0.5, "timing_s/train": 1.0}, step=1)
    payload = overview_of(tmp_path, "scalars")
    signal = panel(payload, "signal")
    assert [item["key"] for item in signal["series"]] == ["has_signal", "zero_variance"]
    assert signal["note"] == "training groups only \u00b7 from task/zero_variance_groups"
    signal_card = card(payload, "signal_groups")
    assert (signal_card["value"], signal_card["level"]) == (0.25, "warn")  # three groups in four carry no gradient
    assert [(sub["label"], sub["value"]) for sub in signal_card["subs"]] == [("zero variance", 0.75)]
    payload = overview_of(tmp_path, "neither")
    signal = panel(payload, "signal")
    assert signal["series"] == [] and "no training rollouts" in signal["empty"] and signal["note"] is None
    signal_card = card(payload, "signal_groups")
    assert signal_card["value"] is None and signal_card["note"] == "no training groups"


# ===== The Overview: evaluation splits =====


def test_eval_splits_are_discovered_from_the_metric_names():
    series = {
        "math/eval_apex_2025_exact_match": [[0, 0.2], [2, 0.4]],
        "eval/math/eval_apex_2025_exact_match": [[0, 0.25]],  # the same quantity in eval.jsonl: it wins at step 0
        "math/eval_hmmt_exact_match": [[0, 0.5]],
        "math/eval_apex_2025_num_problems": [[0, 12]], "eval/eval_k": [[0, 4]], "math/eval_every": [[0, 2]],
        "eval/split/hard/pass_at_1": [[0, 0.1]],  # scored another way, by fewer splits
        "val/pass_at_1": [[0, 0.3]], "eval/pass_at_1": [[0, 0.3]], "critic/rewards/mean": [[1, 0.5]],
    }
    assert eval_splits(series) == ("exact_match", [("apex_2025", [[0, 0.25], [2, 0.4]]), ("hmmt", [[0, 0.5]])], 0)
    assert eval_splits({"eval/split/hard/accuracy": [[0, 0.1]], "eval/split/easy/accuracy": [[0, 0.9]],
                        "eval/split/easy/num_total": [[0, 40]]}) == (
        "accuracy", [("easy", [[0, 0.9]]), ("hard", [[0, 0.1]])], 0)
    assert eval_splits({"task/eval_heldout": [[1, 0.5]]}) == ("", [("heldout", [[1, 0.5]])], 0)  # no known ending
    many = {f"task/eval_s{at:02d}_accuracy": [[0, at / 10]] for at in range(views.MAX_SPLITS + 2)}
    score, splits, more = eval_splits(many)
    assert (score, len(splits), more) == ("accuracy", views.MAX_SPLITS, 2) and splits[0][0] == "s00"
    for not_a_split in ({}, {"val/pass_at_1": [[0, 0.3]]}, {"eval/eval_k": [[0, 4]]}, {"eval_alpha_accuracy": [[0, 1]]},
                        {"task/eval_alpha_num_graded": [[0, 40]]}, {"task/eval_seed": [[0, 7]]}):
        assert eval_splits(not_a_split) == ("", [], 0), not_a_split


def test_one_evaluation_is_drawn_as_bars_and_an_eval_only_run_has_no_training_curve(tmp_path):
    with RunWriter(tmp_path / "eval-only") as writer:
        writer.write_run(mode="eval", config={"eval_only": True})
        writer.log_metrics({"critic/rewards/mean": 0.5, "val/pass_at_1": 0.5, "val/reward/mean": 0.5,
                            "response_length/mean": 900.0, "response_length/clip_ratio": 0.4,
                            "task/eval_alpha_accuracy": 0.25, "task/eval_beta_accuracy": 0.75,
                            "timing_s/rollout": 30.0, "timing_s/step": 30.0}, step=0)
        writer.log_eval({"pass_at_1": 0.5, "mean_reward": 0.5, "eval_k": 2, "task/eval_alpha_accuracy": 0.25,
                         "task/eval_beta_accuracy": 0.75}, step=0)
        for at, reward in enumerate((1.0, 0.0, 1.0, 0.0)):
            writer.log_rollout({"step": 0, "group_id": f"eval-s0000-a{at // 2}", "rollout_id": f"e{at}",
                                "reward": reward, "tags": {"phase": "eval", "split": "alpha"},
                                "outcome": {"status": "verdict"}})
    payload = overview_of(tmp_path, "eval-only")
    assert payload["eval_only"] is True and payload["train_steps"] == [] and payload["steps"] == [0]
    train = card(payload, "train_reward")  # the reward of evaluated rollouts is not a train reward
    assert (train["value"], train["step"], train["delta"], train["badge"]) == (None, None, None, "eval-only")
    assert train["note"] == "no optimizer step: this run only evaluates"
    learning = panel(payload, "learning")
    assert [item["key"] for item in learning["series"]] == ["eval_score"] and learning["badges"] == ["eval-only"]
    assert learning["series"][0]["points"] == [[0, 0.5]] == learning["series"][0]["smooth"]
    breakdown = panel(payload, "eval_breakdown")
    assert (breakdown["kind"], breakdown["compare"]) == ("bars", True)
    assert [(item["label"], item["points"], item["unit"]) for item in breakdown["series"]] == [
        ("alpha", [[0, 0.25]], "pct"), ("beta", [[0, 0.75]], "pct")]
    assert breakdown["note"] == "accuracy by split \u00b7 one evaluation, at step 0"
    scored_card = card(payload, "eval_score")
    assert (scored_card["value"], scored_card["unit"], scored_card["step"]) == (0.5, "pct", 0)
    assert scored_card["delta"] is None  # one evaluation: nothing to compare it with
    assert [(sub["label"], sub["value"]) for sub in scored_card["subs"]] == [("alpha", 0.25), ("beta", 0.75)]
    assert panel(payload, "signal")["series"] == [] and panel(payload, "signal")["empty"]  # no training group
    assert panel(payload, "drift")["series"] == [] and "rollout_corr" in panel(payload, "drift")["empty"]
    assert card(payload, "response_length")["level"] == "warn" and card(payload, "step_time")["value"] == 30.0


def test_a_run_that_ended_having_only_evaluated_is_eval_only_and_a_live_baseline_is_not(tmp_path):
    with RunWriter(tmp_path / "ended") as writer:
        writer.log_metrics({"val/pass_at_1": 0.25, "critic/rewards/mean": 0.25}, step=0)
    RunWriter(tmp_path / "live").log_metrics({"val/pass_at_1": 0.25, "critic/rewards/mean": 0.25}, step=0)
    ended, live = overview_of(tmp_path, "ended"), overview_of(tmp_path, "live")
    assert ended["eval_only"] is True and card(ended, "train_reward")["badge"] == "eval-only"
    assert live["eval_only"] is False and card(live, "train_reward")["badge"] is None
    assert card(live, "train_reward")["value"] is None and card(live, "train_reward")["note"] == "no optimizer step yet"
    assert panel(live, "learning")["badges"] == [] and card(live, "eval_score")["value"] == 0.25


def test_without_per_split_metrics_the_breakdown_shows_the_overall_scores_and_is_empty_only_without_an_evaluation(
        tmp_path):
    with RunWriter(tmp_path / "overall") as writer:
        writer.log_metrics({"val/pass_at_1": 0.2, "val/pass_at_2": 0.3, "val/reward/mean": 0.2}, step=0)
        for step in (1, 2):
            writer.log_metrics({"critic/rewards/mean": 0.3 * step, "timing_s/train": 1.0, "val/pass_at_1": 0.2 * step,
                                "val/pass_at_2": 0.3 * step, "val/reward/mean": 0.2 * step}, step=step)
            writer.log_eval({"pass_at_1": 0.2 * step, "pass_at_4": 0.4 * step, "mean_reward": 0.2 * step}, step=step)
    with RunWriter(tmp_path / "rewards") as writer:
        writer.log_metrics({"task/eval_alpha_mean_reward": 3.5, "task/eval_beta_mean_reward": 0.5}, step=0)
        writer.log_metrics({"critic/rewards/mean": 2.0, "timing_s/train": 1.0}, step=1)
    with RunWriter(tmp_path / "never") as writer:
        writer.log_metrics({"critic/rewards/mean": 0.5, "timing_s/train": 1.0}, step=1)
    breakdown = panel(overview_of(tmp_path, "overall"), "eval_breakdown")
    assert breakdown["kind"] == "lines" and breakdown["note"] == "no per-split metric logged: overall evaluation scores"
    assert [(item["key"], item["label"]) for item in breakdown["series"]] == [
        ("pass_at_1", "pass@1"), ("pass_at_2", "pass@2"), ("pass_at_4", "pass@4"), ("eval_reward", "eval reward mean")]
    assert breakdown["series"][0]["points"] == [[0, 0.2], [1, 0.2], [2, 0.4]]
    assert breakdown["axes"]["left"] == {"label": "score", "unit": "pct", "min": 0.0, "max": 1.0}
    rewards = overview_of(tmp_path, "rewards")  # a split scored outside 0..1 is a number, not a share
    assert [item["unit"] for item in panel(rewards, "eval_breakdown")["series"]] == ["num", "num"]
    assert panel(rewards, "eval_breakdown")["axes"]["left"]["unit"] == "num"
    assert [(sub["label"], sub["unit"]) for sub in card(rewards, "eval_score")["subs"]] == [
        ("beta", "num"), ("alpha", "num")]
    never = overview_of(tmp_path, "never")
    breakdown = panel(never, "eval_breakdown")
    assert breakdown["series"] == [] and "eval.jsonl is empty" in breakdown["empty"]
    assert card(never, "eval_score")["value"] is None and card(never, "eval_score")["note"] == "no evaluation logged"
    assert len(never["panels"]) == 6 and all(item["empty"] or item["series"] for item in never["panels"])  # never blank


def test_the_eval_card_names_the_two_weakest_splits_and_the_strongest(tmp_path):
    with RunWriter(tmp_path / "run") as writer:
        writer.log_eval({"pass_at_1": 0.5, **{f"task/eval_{name}_accuracy": value for name, value in (
            ("a", 0.9), ("b", 0.1), ("c", 0.5), ("d", 0.3), ("e", 0.7))}}, step=0)
    subs = card(overview_of(tmp_path, "run"), "eval_score")["subs"]
    assert [(sub["label"], sub["value"]) for sub in subs] == [("b", 0.1), ("d", 0.3), ("a", 0.9)]


# ===== The Overview: the whole payload =====


def test_the_demo_overview_has_six_cards_and_six_panels_that_agree_with_the_files(demo_root):
    store = RunStore(demo_root)
    for run_id in store.run_ids():
        records = store.records(run_id)
        payload = overview_of(demo_root, run_id)
        is_async = run_id == "demo-async-rl"
        assert set(payload) == {
            "eval_only", "is_async", "train_steps", "steps", "kpis", "panels", "health", "checkpoints",
        }
        assert payload["is_async"] is is_async
        assert [item["key"] for item in payload["kpis"]] == list(views.CARDS) and len(views.CARDS) == 6
        expected_panels = list(views.PANELS) + (list(views.ASYNC_PANELS) if is_async else [])
        assert [item["key"] for item in payload["panels"]] == expected_panels
        assert all(set(item) == CARD_KEYS and item["unit"] in UNITS for item in payload["kpis"])
        assert all(set(item) - {"extraLines"} == PANEL_KEYS for item in payload["panels"])
        assert {item["kind"] for item in payload["panels"]} == {"lines", "stack"}
        for item in payload["panels"]:
            assert (item["series"] or item.get("extraLines")) and item["empty"] is None, item["key"]
            for drawn in (*item["series"], *item.get("extraLines", ())):
                assert set(drawn) == SERIES_KEYS and drawn["unit"] in UNITS
                assert drawn["axis"] in ("left", "right")
                steps = [step for step, _ in drawn["points"]]
                assert steps == sorted(set(steps)) and [step for step, _ in drawn["smooth"]] == steps
                assert isinstance(drawn["color"], int) and 0 <= drawn["color"] <= 8
        assert (payload["eval_only"], payload["train_steps"]) == (False, list(range(1, 9)))
        assert payload["steps"] == list(range(9))
        # 1. the learning curve: train reward on the optimizer steps, evaluation from the step 0 baseline on
        reward = line(payload, "learning", "train_reward")
        assert reward["points"] == [[row["step"], row["critic/rewards/mean"]] for row in records.metrics]
        assert reward["smooth"] == ema(reward["points"]) != reward["points"]
        score = line(payload, "learning", "eval_score")
        assert score["points"] == [[row["step"], row["pass_at_1"]] for row in records.evals]
        assert score["points"][0][0] == 0
        assert panel(payload, "learning")["compare"] is True and panel(payload, "learning")["axes"]["right"] is None
        train, scored_card = card(payload, "train_reward"), card(payload, "eval_score")
        assert (train["value"], train["step"], train["delta_from"]) == (reward["points"][-1][1], 8, 1)
        assert train["delta"] == pytest.approx(reward["points"][-1][1] - reward["points"][0][1])
        assert train["badge"] is None and scored_card["delta_from"] == 0
        assert (scored_card["value"], scored_card["unit"]) == (score["points"][-1][1], "pct")
        assert scored_card["delta"] == pytest.approx(score["points"][-1][1] - score["points"][0][1])
        assert {sub["label"]: sub["value"] for sub in scored_card["subs"]} == {
            name: records.evals[-1][f"demo/eval_{name}_exact_match"] for name in ("easy", "hard", "agentic")}
        # 2. length and truncation, with the turns of a multi-turn task
        length = panel(payload, "length")
        assert [item["key"] for item in length["series"]] == ["mean", "clip", "unclosed"]
        assert [item["axis"] for item in length["series"]] == ["left", "right", "right"]
        assert length["badges"][0].startswith("multi-turn")
        assert "turns / episode" in [tip["label"] for tip in length["tips"]]
        assert length["note"] == "unclosed think: demo/unclosed_think_rate"
        assert card(payload, "response_length")["value"] == records.metrics[-1]["response_length/mean"]
        assert [sub["label"] for sub in card(payload, "response_length")["subs"]] == ["clip", "unclosed think"]
        # 3. group signal, recounted here from the rollout rows
        expected = defaultdict(lambda: defaultdict(list))
        for row in records.rollouts:
            expected[row["step"]][row["group_id"]].extend([] if row["reward"] is None else [row["reward"]])
        for kind in views.SIGNAL_KINDS:
            counts = [[step, sum(signal_kind(graded) == kind for graded in groups.values())]
                      for step, groups in sorted(expected.items())]
            drawn = [item for item in panel(payload, "signal")["series"] if item["key"] == kind]
            assert (drawn[0]["counts"] == counts) if drawn else not any(count for _, count in counts), kind
        shares = defaultdict(float)
        for drawn in panel(payload, "signal")["series"]:
            for step, share in drawn["points"]:
                shares[step] += share
        assert list(shares) == list(range(1, 9)) and list(shares.values()) == pytest.approx([1.0] * 8)
        # 4. drift: the rollout KL (with policy lag) against the same-weights mismatch, and the ESS
        drift = panel(payload, "drift")
        assert [item["key"] for item in drift["series"]] == ["rollout_k3_kl", "mismatch_k3_kl", "ess"]
        assert [(ref["value"], ref["level"]) for ref in drift["refs"]] == [(0.01, "warn"), (0.02, "error")]
        assert line(payload, "drift", "mismatch_k3_kl")["points"] == [
            [row["step"], row["train_infer_mismatch/k3_kl"]] for row in records.metrics]
        assert line(payload, "drift", "ess")["axis"] == "right" and drift["compare"] is True
        assert {"MIS masked", "mismatch masked"} <= {tip["label"] for tip in drift["tips"]}
        assert card(payload, "drift")["value"] == records.metrics[-1]["rollout_corr/k3_kl"]
        assert [sub["label"] for sub in card(payload, "drift")["subs"]] == ["mismatch", "ESS"]
        # 5. the evaluation by split, found from the metric names
        breakdown = panel(payload, "eval_breakdown")
        assert (breakdown["kind"], breakdown["note"], breakdown["compare"]) == ("lines", "exact match by split", True)
        assert [item["label"] for item in breakdown["series"]] == ["agentic", "easy", "hard"]
        assert all([step for step, _ in item["points"]] == [0, 2, 4, 6, 8] for item in breakdown["series"])
        # 6. the phases of each step add up to the step
        timing = panel(payload, "timing")
        assert timing["kind"] == "stack" and timing["compare"] is False
        expected_wait = "buffer_wait" if is_async else "rollout"
        assert {item["key"] for item in timing["series"]} >= {expected_wait, "train", "publish", "eval", "probe"}
        for row in records.metrics:
            stacked = sum(value for item in timing["series"] for step, value in item["points"] if step == row["step"])
            assert stacked == pytest.approx(row["timing_s/step"])
        assert {tip["label"] for tip in timing["tips"]} >= {"step total", "prompt cache hit", "tokens"}
        clock = card(payload, "step_time")
        assert (clock["value"], clock["unit"], clock["step"]) == (records.metrics[-1]["timing_s/step"], "secs", 8)
        phase_subs = [sub["value"] for sub in clock["subs"] if sub["unit"] == "secs"]
        assert phase_subs == sorted(phase_subs, reverse=True)
        # the one-line health summary and the checkpoints
        assert [item["label"] for item in payload["health"]] == ["mismatch k3_kl", "ESS", "infra_fail"]
        assert payload["health"][0]["value"] == records.metrics[-1]["train_infer_mismatch/k3_kl"]
        assert payload["checkpoints"] == checkpoint_summary(records.checkpoints)
        states = [row for row in records.checkpoints if row["kind"] == "state"]
        assert payload["checkpoints"]["resume"]["path"] == states[-1]["path"]
        assert {item["kind"]: item["count"] for item in payload["checkpoints"]["kinds"]} == {
            kind: sum(row["kind"] == kind for row in records.checkpoints) for kind in ("state", "sampler")}


def test_an_sft_run_an_empty_run_and_a_single_step_have_a_complete_overview(tmp_path):
    with RunWriter(tmp_path / "sft") as writer:
        for step in (1, 2, 3):
            writer.log_metrics({"loss": 2.0 / step, "learning_rate": 1e-4, "timing_s/train": 1.5}, step=step)
    RunWriter(tmp_path / "empty")
    with RunWriter(tmp_path / "one") as writer:
        writer.log_metrics({"critic/rewards/mean": 0.4, "response_length/mean": 120.0, "rollout_corr/k3_kl": 0.004,
                            "num_turns/mean": 1.0, "timing_s/rollout": 3.0, "timing_s/train": 1.0,
                            "timing_s/step": 5.0}, step=1)
    sft = overview_of(tmp_path, "sft")
    assert (sft["eval_only"], sft["train_steps"]) == (False, [1, 2, 3])
    loss = line(sft, "learning", "train_reward")  # an SFT run plots its loss where an RL run plots its reward
    assert (loss["label"], loss["metric"], loss["points"]) == ("loss", "loss", [[1, 2.0], [2, 1.0], [3, 2.0 / 3]])
    assert card(sft, "train_reward")["label"] == "loss" and card(sft, "train_reward")["delta"] == pytest.approx(-4 / 3)
    assert [item["key"] for item in sft["panels"] if item["series"]] == ["learning", "timing"]
    assert all(item["empty"] for item in sft["panels"] if not item["series"])
    empty = overview_of(tmp_path, "empty")
    assert [item["key"] for item in empty["panels"]] == list(views.PANELS)
    assert all(item["series"] == [] and isinstance(item["empty"], str) and item["empty"] for item in empty["panels"])
    assert [item["key"] for item in empty["kpis"]] == list(views.CARDS)
    assert all(item["value"] is None and item["subs"] == [] and item["delta"] is None for item in empty["kpis"])
    assert (empty["eval_only"], empty["train_steps"], empty["steps"]) == (False, [], [])
    assert [item["value"] for item in empty["health"]] == [None, None, None]
    assert empty["checkpoints"] == {"kinds": [], "resume": None}
    one = overview_of(tmp_path, "one")
    assert one["steps"] == [1] and line(one, "learning", "train_reward")["smooth"] == [[1, 0.4]]
    assert card(one, "train_reward")["value"] == 0.4 and card(one, "train_reward")["delta"] is None  # one point
    assert panel(one, "length")["badges"] == []  # single-turn: no turns badge
    assert [(item["key"], item["points"]) for item in panel(one, "timing")["series"]] == [
        ("rollout", [[1, 3.0]]), ("train", [[1, 1.0]]), ("other", [[1, 1.0]])]  # what the phases do not explain
    assert panel(one, "drift")["note"].startswith("no train_infer_mismatch/* logged")


def test_the_cards_carry_the_level_of_the_rules_they_summarise(tmp_path):
    rows = {"calm": {"rollout_corr/k3_kl": 0.01, "train_infer_mismatch/k3_kl": 0.004,
                     "rollout_corr/rollout_is_eff_sample_size": 0.9, "response_length/clip_ratio": 0.1},
            "warn": {"rollout_corr/k3_kl": 0.01, "train_infer_mismatch/k3_kl": 0.0121,
                     "rollout_corr/rollout_is_eff_sample_size": 0.4, "response_length/clip_ratio": 0.35},
            "error": {"rollout_corr/k3_kl": 0.2, "train_infer_mismatch/k3_kl": 0.03,
                      "rollout_corr/rollout_is_eff_sample_size": 0.2, "response_length/clip_ratio": 0.7}}
    for name, row in rows.items():
        with RunWriter(tmp_path / name) as writer:
            writer.log_metrics({**row, "response_length/mean": 100.0, "timing_s/train": 1.0}, step=1)
    levels = {}
    for name in rows:
        payload = overview_of(tmp_path, name)
        drift = card(payload, "drift")
        levels[name] = (drift["level"], [sub["level"] for sub in drift["subs"]],
                        card(payload, "response_length")["level"], [item["level"] for item in payload["health"][:2]])
    assert levels["calm"] == (None, [None, None], None, [None, None])
    assert levels["warn"] == ("warn", ["warn", "warn"], "warn", ["warn", "warn"])
    assert levels["error"] == ("error", ["error", "error"], "error", ["error", "error"])


def test_checkpoints_are_summarised_by_kind_and_name_what_a_resume_would_load():
    summary = checkpoint_summary([
        {"step": 2, "kind": "sampler", "name": "p2", "path": "mint://run/sampler_weights/p2", "elapsed_s": 1.5},
        {"step": 2, "kind": "state", "name": "s2", "path": "mint://run/checkpoints/s2", "elapsed_s": 0.5},
        {"step": 4, "kind": "weights", "name": "w4", "path": "mint://run/weights/w4", "elapsed_s": 2.0},
        {"step": 4, "kind": "state", "name": "s4", "path": "mint://run/checkpoints/s4", "elapsed_s": 0.75},
        {"step": 6, "kind": "state", "name": "s6", "error": "TimeoutError", "elapsed_s": 30.0},  # nothing to load
        {"step": 6, "kind": "sampler", "name": "p6", "path": "mint://run/sampler_weights/p6", "elapsed_s": "soon"},
        {"step": 6, "kind": "probe"}, {"name": "kindless"}, {"kind": 7}])
    assert [item["kind"] for item in summary["kinds"]] == ["state", "weights", "sampler", "probe", "unknown"]
    by_kind = {item["kind"]: item for item in summary["kinds"]}
    assert by_kind["state"] == {"kind": "state", "count": 3, "failed": 1, "elapsed_s": 31.25, "last_step": 6}
    assert by_kind["sampler"] == {"kind": "sampler", "count": 2, "failed": 0, "elapsed_s": 1.5, "last_step": 6}
    assert (by_kind["unknown"]["count"], by_kind["unknown"]["last_step"]) == (2, None)
    assert summary["resume"] == {"kind": "state", "step": 4, "name": "s4", "path": "mint://run/checkpoints/s4"}
    assert checkpoint_summary([{"step": 1, "kind": "sampler", "path": "mint://x"}])["resume"] is None
    resumed = checkpoint_summary([{"step": 3, "kind": "resume", "name": "r3", "path": "mint://run/checkpoints/r3"}])
    assert resumed["resume"]["kind"] == "resume" and [item["kind"] for item in resumed["kinds"]] == ["resume"]


def test_a_hostile_or_half_written_run_still_has_a_complete_overview(tmp_path):
    """Names a run chose (a metric, a split, a checkpoint kind) reach the Overview as data, and rows of the
    wrong shape are left out of it: six cards and six panels either way."""
    run = write_hostile_run(tmp_path)
    append(run / "metrics.jsonl", {"step": 3, "task/eval_plain_accuracy": "high", "timing_s/train": "slow",
                                   "critic/rewards/mean": None, "rollout_corr/k3_kl": [0.1]})
    made = overview_of(tmp_path, run.name)
    assert [item["key"] for item in made["kpis"]] == list(views.CARDS)
    assert [item["key"] for item in made["panels"]] == list(views.PANELS)
    assert payload("split") in [item["label"] for item in panel(made, "eval_breakdown")["series"]]  # intact: data
    assert payload("kind") in [item["kind"] for item in made["checkpoints"]["kinds"]]
    assert all(item["series"] and item["empty"] is None for item in made["panels"])  # step 1 fills every panel
    # A row is a training step by the names it carries; a value of the wrong type is simply not a point.
    assert made["train_steps"] == [1, 2, 3] and line(made, "learning", "train_reward")["points"] == [[1, 0.5]]
    assert line(made, "drift", "rollout_k3_kl")["points"] == [[1, 0.5]]
    assert all(isinstance(value, int | float) for item in made["panels"] for drawn in item["series"]
               for point in drawn["points"] for value in point)


# ===== The Overview: what a review found =====


def test_a_run_that_meant_to_train_and_failed_after_its_baseline_is_not_eval_only(tmp_path):
    def crashed(name: str, **run) -> None:
        with pytest.raises(RuntimeError), RunWriter(tmp_path / name) as writer:
            writer.write_run(**run)
            writer.log_metrics({"val/pass_at_1": 0.25, "critic/rewards/mean": 0.25}, step=0)
            raise RuntimeError("the sampler went away before step 1")

    crashed("sync-failed", mode="sync")
    crashed("flag-failed", config={"eval_only": False})
    crashed("plain-failed")
    crashed("eval-failed", mode="eval", config={"eval_only": True})
    for name, run in (("sync-finished", {"mode": "async"}), ("plain-finished", {})):
        with RunWriter(tmp_path / name) as writer:
            writer.write_run(**run)
            writer.log_metrics({"val/pass_at_1": 0.25, "critic/rewards/mean": 0.25}, step=0)
    store = RunStore(tmp_path)
    marked = {}
    for name in store.run_ids():
        snapshot = build_snapshot(store.records(name))
        made = snapshot["overview"]
        marked[name] = (snapshot["run"]["status"], made["eval_only"], card(made, "train_reward")["badge"])
        assert card(made, "train_reward")["value"] is None  # step 0 is never a train reward, marked or not
    assert marked == {
        "sync-failed": ("failed", False, None), "flag-failed": ("failed", False, None),
        "plain-failed": ("failed", False, None),  # it did not finish: nothing says it only meant to evaluate
        "eval-failed": ("failed", True, "eval-only"),  # recorded as evaluation only, however it ended
        "sync-finished": ("finished", False, None),  # it meant to train
        "plain-finished": ("finished", True, "eval-only")}
    assert card(overview_of(tmp_path, "sync-failed"), "train_reward")["note"] == "no optimizer step yet"
    assert declared_training({"mode": "sync"}) and declared_training({"mode": "eval", "config": {"eval_only": False}})
    assert not any(declared_training(run) for run in ({}, {"mode": "eval"}, {"config": 3}))


def test_a_run_recorded_as_evaluation_only_has_no_training_group_even_untagged_and_unlogged(tmp_path):
    def write(name: str, **run) -> None:
        with RunWriter(tmp_path / name) as writer:
            writer.write_run(**run)
            writer.log_eval({"pass_at_1": 0.5}, step=1)
            for group in ("a", "b"):  # no tag, and no metrics row for step 1
                for at in range(4):
                    writer.log_rollout({"step": 1, "group_id": f"{group}@1", "rollout_id": f"{group}/{at}",
                                        "reward": 1.0, "truncated": True, "outcome": {"status": "verdict"}})

    write("evaluated", mode="eval")
    write("training")
    evaluated, training = overview_of(tmp_path, "evaluated"), overview_of(tmp_path, "training")
    assert panel(evaluated, "signal")["series"] == [] and "No training group" in panel(evaluated, "signal")["empty"]
    assert card(evaluated, "signal_groups")["value"] is None
    assert [item["key"] for item in panel(training, "signal")["series"]] == ["all_right"]  # still in flight: counted
    store = RunStore(tmp_path)
    found = {name: [item["rule"] for item in build_snapshot(store.records(name))["diagnostics"]]
             for name in ("evaluated", "training")}
    assert found == {"evaluated": ["truncation"], "training": ["truncation", "zero_variance"]}
    rows = store.records("evaluated").rollouts
    assert untrained_steps({"mode": "eval"}, {}, rows) == {1} and untrained_steps({}, {}, rows) == set()
    metrics = {0: {"val/pass_at_1": 0.2}, 1: {"timing_s/train": 1.0}, 2: {"val/pass_at_1": 0.3, "loss": 1.0}}
    assert untrained_steps({}, metrics, rows) == {0, 2}


def test_a_score_over_the_whole_evaluation_is_not_a_split_and_a_training_pass_rate_is_not_an_evaluation(tmp_path):
    for suffix in views.SCORE_SUFFIXES:
        assert eval_splits({f"math/eval_{suffix}": [[0, 0.5]], f"eval/math/eval_{suffix}": [[0, 0.5]]}) == ("", [], 0)
    assert eval_splits({"math/eval_exact_match": [[0, 0.4]], "math/eval_apex_exact_match": [[0, 0.2]],
                        "math/eval_hmmt_exact_match": [[0, 0.6]]}) == (
        "exact_match", [("apex", [[0, 0.2]]), ("hmmt", [[0, 0.6]])], 0)
    assert eval_splits({"math/eval_exact": [[0, 0.4]]}) == ("", [("exact", [[0, 0.4]])], 0)  # a name, not a score
    with RunWriter(tmp_path / "run") as writer:
        writer.log_metrics({"math/eval_exact_match": 0.4, "val/pass_at_1": 0.4}, step=0)
        writer.log_metrics({"critic/pass_at_1": 0.9, "train/pass_at_2": 0.8, "rollout/pass_at_3": 0.7,
                            "actor/pass_at_5": 0.6, "math/pass_at_2": 0.5, "val/pass_at_1": 0.45,
                            "timing_s/train": 1.0}, step=1)
        writer.log_eval({"pass_at_4": 0.55}, step=1)
    breakdown = panel(overview_of(tmp_path, "run"), "eval_breakdown")
    assert [(item["key"], item["points"]) for item in breakdown["series"]] == [
        ("pass_at_1", [[0, 0.4], [1, 0.45]]), ("pass_at_2", [[1, 0.5]]), ("pass_at_4", [[1, 0.55]])]
    assert breakdown["note"].startswith("no per-split metric logged")


def test_without_a_length_the_shares_of_the_length_panel_take_the_left_axis(tmp_path):
    with RunWriter(tmp_path / "shares") as writer:
        writer.log_metrics({"response_length/clip_ratio": 0.2, "val/thinking_closed_rate": 0.9}, step=0)
    with RunWriter(tmp_path / "closed") as writer:
        writer.log_metrics({"val/thinking_closed_rate": 0.75}, step=0)
    with RunWriter(tmp_path / "both") as writer:
        writer.log_metrics({"response_length/mean": 40.0, "response_length/clip_ratio": 0.2}, step=0)
    shares = panel(overview_of(tmp_path, "shares"), "length")
    assert [(item["key"], item["axis"], item["points"]) for item in shares["series"]] == [
        ("clip", "left", [[0, 0.2]]), ("unclosed", "left", [[0, pytest.approx(0.1)]])]
    assert shares["axes"] == {"left": {"label": "share of rollouts", "unit": "pct", "min": 0.0, "max": 1.0},
                              "right": None}
    closed = panel(overview_of(tmp_path, "closed"), "length")
    assert [(item["key"], item["axis"]) for item in closed["series"]] == [("unclosed", "left")]
    assert closed["axes"]["right"] is None and closed["axes"]["left"]["unit"] == "pct"
    both = panel(overview_of(tmp_path, "both"), "length")  # with a length, nothing moves
    assert [(item["key"], item["axis"]) for item in both["series"]] == [("mean", "left"), ("clip", "right")]
    assert both["axes"]["left"]["unit"] == "tokens" and both["axes"]["right"]["unit"] == "pct"


def test_the_learning_curve_note_matches_what_was_actually_logged(tmp_path):
    """Skipping the initial evaluation (or logging none at all) must not claim a step 0 baseline."""
    with RunWriter(tmp_path / "with-baseline") as writer:
        writer.log_eval({"pass_at_1": 0.25}, step=0)
        writer.log_metrics({"critic/rewards/mean": 0.5, "timing_s/train": 1.0}, step=1)
    with RunWriter(tmp_path / "skip-no-eval") as writer:
        writer.write_run(mode="sync", config={"skip_initial_eval": True})
        for step, reward in enumerate((0.5, 0.484375, 0.3875, 0.5375), 1):
            writer.log_metrics({"critic/rewards/mean": reward, "timing_s/train": 1.0}, step=step)
    with RunWriter(tmp_path / "skip-later-eval") as writer:
        writer.log_metrics({"critic/rewards/mean": 0.5, "timing_s/train": 1.0}, step=1)
        writer.log_eval({"pass_at_1": 0.6}, step=2)
    with RunWriter(tmp_path / "sft") as writer:
        writer.log_metrics({"loss": 1.5, "timing_s/train": 1.0}, step=1)
    with RunWriter(tmp_path / "eval-step0") as writer:
        writer.write_run(mode="eval", config={"eval_only": True})
        writer.log_eval({"pass_at_1": 0.4}, step=0)
    with RunWriter(tmp_path / "eval-step2") as writer:
        writer.write_run(mode="eval", config={"eval_only": True})
        writer.log_eval({"pass_at_1": 0.4}, step=2)
    RunWriter(tmp_path / "empty")

    assert panel(overview_of(tmp_path, "with-baseline"), "learning")["note"] == (
        "train reward: optimizer steps only \u00b7 eval: includes the step 0 baseline"
    )
    assert panel(overview_of(tmp_path, "skip-no-eval"), "learning")["note"] == (
        "train reward: optimizer steps only \u00b7 no evaluation logged"
    )
    assert panel(overview_of(tmp_path, "skip-later-eval"), "learning")["note"] == (
        "train reward: optimizer steps only \u00b7 eval: no step 0 baseline"
    )
    assert panel(overview_of(tmp_path, "sft"), "learning")["note"] == (
        "loss: optimizer steps only \u00b7 no evaluation logged"
    )
    assert panel(overview_of(tmp_path, "eval-step0"), "learning")["note"] == "eval: includes the step 0 baseline"
    assert panel(overview_of(tmp_path, "eval-step2"), "learning")["note"] == "eval: no step 0 baseline"
    assert panel(overview_of(tmp_path, "empty"), "learning")["note"] is None


def test_learning_curve_prefers_exact_match_rate_for_multi_attempt_eval_and_falls_back_to_pass_at_1(tmp_path):
    """Multi-attempt evaluations (``eval_k > 1`` or ``math/num_graded > num_total``) with
    ``math/exact_match_rate`` in ``eval.jsonl`` plot ``eval exact match (all)`` as the primary eval
    series while keeping ``eval pass@1`` in the tooltip/card note; single-attempt or missing
    ``math/exact_match_rate`` runs fall back to ``eval pass@1``."""
    # 1. Multi-attempt via eval_k=8 (with training math/exact_match_rate in metrics.jsonl that must not leak).
    with RunWriter(tmp_path / "multi-k") as writer:
        writer.write_run(mode="sync")
        writer.log_eval({
            "eval_k": 8, "num_total": 34, "num_attempts": 272, "math/num_graded": 272.0,
            "pass_at_1": 0.5882352941176471, "math/exact_match_rate": 0.7095588235294118,
        }, step=0)
        writer.log_metrics({
            "critic/rewards/mean": 0.54, "math/exact_match_rate": 0.54, "timing_s/train": 1.0,
        }, step=1)
        writer.log_eval({
            "eval_k": 8, "num_total": 34, "num_attempts": 272, "math/num_graded": 272.0,
            "pass_at_1": 0.7352941176470589, "math/exact_match_rate": 0.7095588235294118,
        }, step=5)

    # 2. Multi-attempt inferred from math/num_graded > num_total even without eval_k.
    with RunWriter(tmp_path / "multi-graded") as writer:
        writer.write_run(mode="sync")
        writer.log_eval({
            "num_total": 34, "math/num_graded": 136.0, "pass_at_1": 0.5, "math/exact_match_rate": 0.65,
        }, step=0)
        writer.log_metrics({"critic/rewards/mean": 0.6, "timing_s/train": 1.0}, step=1)

    # 3. Single-attempt (eval_k == 1): falls back to eval pass@1 even when math/exact_match_rate is logged.
    with RunWriter(tmp_path / "single-k") as writer:
        writer.write_run(mode="sync")
        writer.log_eval({
            "eval_k": 1, "num_total": 87, "num_attempts": 87, "math/num_graded": 87.0,
            "pass_at_1": 0.8, "math/exact_match_rate": 0.8,
        }, step=0)
        writer.log_metrics({"critic/rewards/mean": 0.6, "timing_s/train": 1.0}, step=1)

    # 4. Multi-attempt without math/exact_match_rate: falls back to eval pass@1.
    with RunWriter(tmp_path / "multi-no-em") as writer:
        writer.write_run(mode="sync")
        writer.log_eval({"eval_k": 8, "num_total": 34, "num_attempts": 272, "pass_at_1": 0.6}, step=0)
        writer.log_metrics({"critic/rewards/mean": 0.6, "timing_s/train": 1.0}, step=1)

    multi = overview_of(tmp_path, "multi-k")
    lp = panel(multi, "learning")
    ev_line = line(multi, "learning", "eval_score")
    assert ev_line["label"] == "eval exact match (all)"
    assert ev_line["metric"] == "eval/math/exact_match_rate"
    assert ev_line["points"] == [[0, pytest.approx(0.7095588235294118)], [5, pytest.approx(0.7095588235294118)]]
    assert lp["axes"]["left"]["label"] == "reward \u00b7 exact match"
    assert lp["note"] == (
        "train reward: optimizer steps only \u00b7 eval exact match (all): includes the step 0 baseline"
    )
    assert lp["tips"] == [{
        "label": "eval pass@1", "unit": "pct",
        "points": [[0, pytest.approx(0.5882352941176471)], [5, pytest.approx(0.7352941176470589)]],
    }]
    ev_card = card(multi, "eval_score")
    assert ev_card["value"] == pytest.approx(0.7095588235294118)
    assert ev_card["delta"] == pytest.approx(0.0) and ev_card["delta_from"] == 0 and ev_card["step"] == 5
    assert ev_card["metric"] == "eval/math/exact_match_rate"
    assert ev_card["note"] == "exact match (all) \u00b7 pass@1 73.5%"

    inferred = overview_of(tmp_path, "multi-graded")
    assert line(inferred, "learning", "eval_score")["label"] == "eval exact match (all)"
    assert line(inferred, "learning", "eval_score")["points"] == [[0, 0.65]]

    for name, expected_val in (("single-k", 0.8), ("multi-no-em", 0.6)):
        fb = overview_of(tmp_path, name)
        fb_line = line(fb, "learning", "eval_score")
        assert fb_line["label"] == "eval pass@1" and fb_line["points"] == [[0, expected_val]], name
        assert panel(fb, "learning")["tips"] == [] and card(fb, "eval_score")["note"] is None, name


# ===== Async detection, timing phases, cached historical derivation & 5-swimlane timeline =====


def test_is_async_run_distinguishes_sync_zeros_from_true_async():
    assert views.is_async_run({"mode": "async"}, []) is True
    assert views.is_async_run({"config": {"mode": "async"}}, []) is True
    assert views.is_async_run({"mode": "sync"}, [{"async/in_flight_groups": 12}]) is False
    assert views.is_async_run({"config": {"mode": "sync"}}, [{"async/in_flight_groups": 12}]) is False
    # Zero-valued async/* keys (logged by sync runs) must NEVER trigger async detection.
    zero_metrics = [{"step": 1, "async/in_flight_groups": 0, "async/completed_backlog": 0, "async/staleness_mean": 0.0}]
    assert views.is_async_run({}, zero_metrics) is False
    assert views.is_async_run({}, {1: zero_metrics[0]}) is False
    # Missing mode with positive async/in_flight_groups -> async.
    pos_metrics = [{"step": 1, "async/in_flight_groups": 4}]
    assert views.is_async_run({}, pos_metrics) is True
    assert views.is_async_run({}, {1: pos_metrics[0]}) is True


def test_drift_probe_folded_into_probe_and_async_timing_excludes_rollout_wall_and_double_count(tmp_path):
    # Sync run with both drift_probe and mismatch_probe folded into `probe`.
    with RunWriter(tmp_path / "sync-probe") as w:
        w.write_run(mode="sync")
        w.log_metrics({"timing_s/rollout": 10.0, "timing_s/train": 5.0, "timing_s/drift_probe": 2.0,
                       "timing_s/mismatch_probe": 1.0, "timing_s/step": 18.0}, step=1)
    sync_ov = overview_of(tmp_path, "sync-probe")
    assert sync_ov["is_async"] is False
    assert [p["key"] for p in sync_ov["panels"]] == list(views.PANELS)
    sync_timing = panel(sync_ov, "timing")
    assert [s["key"] for s in sync_timing["series"]] == ["rollout", "train", "probe"]
    assert line(sync_ov, "timing", "probe")["points"] == [[1, 3.0]]
    assert line(sync_ov, "timing", "probe")["label"] == "probe"

    # Async run: step 1 has legacy timing_s/rollout only; step 2 has BOTH timing_s/buffer_wait and timing_s/rollout
    # (must NOT double-count!), plus timing_s/rollout_wall (must NOT stack!) and timing_s/drift_probe.
    with RunWriter(tmp_path / "async-timing") as w:
        w.write_run(mode="async", config={"groups_per_step": 4, "sampling_steps_ahead": 2, "max_staleness": 8})
        w.log_metrics({
            "timing_s/rollout": 50.0, "timing_s/train": 40.0, "timing_s/drift_probe": 10.0,
            "timing_s/rollout_wall": 200.0, "timing_s/step": 100.0,
            "async/completed_backlog": 8.0, "async/in_flight_groups": 4.0,
        }, step=1)
        w.log_metrics({
            "timing_s/buffer_wait": 5.0, "timing_s/rollout": 5.0, "timing_s/train": 45.0,
            "timing_s/publish": 30.0, "timing_s/save": 20.0, "timing_s/rollout_wall": 350.0,
            "timing_s/step": 100.0, "async/completed_backlog": 10.0, "async/in_flight_groups": 6.0,
        }, step=2)

    snap = build_snapshot(RunStore(tmp_path).records("async-timing"))
    ov = snap["overview"]
    assert ov["is_async"] is True
    assert [p["key"] for p in ov["panels"]] == list(views.PANELS) + list(views.ASYNC_PANELS)
    tp = panel(ov, "timing")
    assert [s["key"] for s in tp["series"]] == ["buffer_wait", "train", "save", "publish", "probe"]
    assert line(ov, "timing", "buffer_wait")["points"] == [[1, 50.0], [2, 5.0]]  # no double count!
    assert line(ov, "timing", "probe")["points"] == [[1, 10.0]]
    assert "Trainer wall-clock" in (tp["note"] or "")
    assert any("slot dispatch\u2192done" in tip["label"] for tip in tp["tips"])
    # Step details keep rollout_wall in extra (not phases).
    assert snap["steps"][1]["phases"]["buffer_wait"] == 5.0
    assert snap["steps"][1]["extra"]["timing_s/rollout_wall"] == 350.0
    # KPI card has Wait ratio (5/100 = 5%) and Backlog (10/4 = 2.5 steps).
    st_card = card(ov, "step_time")
    subs_by_label = {sub["label"]: sub for sub in st_card["subs"]}
    assert subs_by_label["Wait ratio"]["value"] == pytest.approx(0.05) and subs_by_label["Wait ratio"]["unit"] == "pct"
    assert subs_by_label["Backlog"]["value"] == pytest.approx(2.5)
    assert "Wait ratio 5.0%" in st_card["note"] and "Backlog 2.5 steps" in st_card["note"]
    # Backlog panel cap reference line = (2 + 1) * 4 = 12.
    bl = panel(ov, "async_backlog")
    assert bl["refs"] == [{"axis": "left", "value": 12.0, "label": "cap 12 (2+1)\u00d74", "level": "warn"}]


def test_historical_async_derivation_accuracy_cache_hit_and_5_swimlane_timeline(tmp_path, monkeypatch):
    views.clear_async_cache()
    run_dir = tmp_path / "hist-async"
    with RunWriter(run_dir) as w:
        w.write_run(mode="async", config={
            "groups_per_step": 2, "sampling_steps_ahead": 2, "max_staleness": 6,
        })
        w.log_metrics({
            "critic/rewards/mean": 0.4, "timing_s/rollout": 20.0, "timing_s/train": 10.0,
            "timing_s/rollout_wall": 25.0, "timing_s/step": 30.0,
            "async/completed_backlog": 1.0, "async/in_flight_groups": 3.0,
            "async/trainer_version": 1, "async/staleness_mean": 0.0, "async/staleness_max": 0.0,
        }, step=1)
        w.log_metrics({
            "critic/rewards/mean": 0.6, "timing_s/rollout": 0.01, "timing_s/train": 10.0,
            "timing_s/publish": 5.0, "timing_s/drift_probe": 2.0,
            "timing_s/rollout_wall": 60.0, "timing_s/step": 17.01,
            "async/completed_backlog": 2.0, "async/in_flight_groups": 2.0,
            "async/trainer_version": 2, "async/staleness_mean": 1.0, "async/staleness_max": 1.0,
        }, step=2)
        # Step 1 consumes g1, g2 (v0); Step 2 consumes g3, g4 (v0, consumed at v_con=1 -> staleness 1).
        for rid, gid, step, ver in (
            ("g1/r000", "g1", 1, 0), ("g1/r001", "g1", 1, 0),
            ("g2/r000", "g2", 1, 0), ("g2/r001", "g2", 1, 0),
            ("g3/r000", "g3", 2, 0), ("g3/r001", "g3", 2, 0),
            ("g4/r000", "g4", 2, 0), ("g4/r001", "g4", 2, 0),
        ):
            w.log_rollout({
                "step": step, "rollout_id": rid, "group_id": gid, "task_id": f"task-{gid}",
                "reward": 1.0, "outcome": {"status": "verdict"},
                "min_policy_version": ver, "max_policy_version": ver, "latency_s": 8.0,
            })

    # Write events.jsonl: overlapping rollout spans on tid=0, trainer/publish/probe spans, and unconsumed g5.
    ev_path = run_dir / "events.jsonl"
    append(ev_path,
           {"name": "step 1", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 0, "dur": 30_000_000,
            "args": {"step": 1}},
           {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 0, "dur": 10_000_000,
            "args": {"rollout_id": "g1/r000", "slot": 1, "policy_version": 99}},  # dispatch version 99 != true v0!
           {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 1_000_000, "dur": 11_000_000,
            "args": {"rollout_id": "g1/r001", "slot": 1, "policy_version": 99}},
           {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 2_000_000, "dur": 18_000_000,
            "args": {"rollout_id": "g2/r000", "slot": 2, "policy_version": 0}},
           {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 2_000_000, "dur": 15_000_000,
            "args": {"rollout_id": "g2/r001", "slot": 2, "policy_version": 0}},
           {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 5_000_000, "dur": 15_000_000,
            "args": {"rollout_id": "g3/r000", "slot": 3, "policy_version": 0}},
           {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 6_000_000, "dur": 14_000_000,
            "args": {"rollout_id": "g3/r001", "slot": 3, "policy_version": 0}},
           {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 8_000_000, "dur": 17_000_000,
            "args": {"rollout_id": "g4/r000", "slot": 4, "policy_version": 0}},
           {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 8_000_000, "dur": 18_000_000,
            "args": {"rollout_id": "g4/r001", "slot": 4, "policy_version": 0}},
           # Unconsumed group g5 (no rollouts.jsonl row -> falls back to span dispatch version & open wait bar).
           {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 31_000_000, "dur": 10_000_000,
            "args": {"rollout_id": "g5/r000", "slot": 5, "policy_version": 2}},
           {"name": "forward_backward", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 20_000_000,
            "dur": 8_000_000, "args": {"step": 1}},
           {"name": "optim_step", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 28_000_000,
            "dur": 2_000_000, "args": {"step": 1}},
           {"name": "step 2", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 30_000_000,
            "dur": 17_010_000, "args": {"step": 2}},
           {"name": "forward_backward", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 30_010_000,
            "dur": 8_000_000, "args": {"step": 2}},
           {"name": "optim_step", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 38_010_000,
            "dur": 2_000_000, "args": {"step": 2}},
           {"name": "drift_probe", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 40_010_000,
            "dur": 2_000_000, "args": {"step": 2}},
           {"name": "publish v2", "cat": "publish", "ph": "X", "pid": 4, "tid": 0, "ts": 42_010_000,
            "dur": 5_000_000, "args": {"step": 2, "policy_version": 2}})

    calls = 0
    real_compute = views._compute_async_data

    def spy_compute(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_compute(*args, **kwargs)

    monkeypatch.setattr(views, "_compute_async_data", spy_compute)
    store = RunStore(tmp_path)
    rec = store.records("hist-async")
    snap1 = build_snapshot(rec)
    assert calls == 1
    # Second call with unchanged file stats MUST hit the derivation cache.
    snap2 = build_snapshot(store.records("hist-async"))
    assert calls == 1 and snap2["async_timeline"] == snap1["async_timeline"]

    # Check derived latency panel (dispatch_wait marked est. because no slot_dispatch instants).
    ov = snap1["overview"]
    lat = panel(ov, "async_latency")
    assert "est." in (lat["note"] or "")
    dw_line = line(ov, "async_latency", "dispatch_wait_max")
    assert "(est.)" in dw_line["label"]
    # Step 2: g3 gen=[5,20] (15s), wait=[20,30.01] (10.01s); g4 gen=[8,26] (18s), wait=[26,30.01] (4.01s).
    assert dict(line(ov, "async_latency", "group_gen_max")["points"])[2] == pytest.approx(18.0, abs=0.01)
    assert dict(line(ov, "async_latency", "buffer_wait_max")["points"])[2] == pytest.approx(10.01, abs=0.01)

    # Check derived 3-part staleness breakdown + staleness_max overlay + max_staleness ref line.
    st = panel(ov, "async_staleness")
    assert st["kind"] == "stack" and [item["key"] for item in st["extraLines"]] == ["staleness_max"]
    assert st["refs"] == [{"axis": "left", "value": 6.0, "label": "max_staleness 6", "level": "error"}]
    # Step 2: g3 & g4 finished before step 1 optim_step ended (28+2=30s) -> entire staleness=1 is buffer queue!
    assert dict(line(ov, "async_staleness", "staleness_queue")["points"])[2] == pytest.approx(1.0)
    assert dict(line(ov, "async_staleness", "staleness_publish")["points"])[2] == pytest.approx(0.0)
    assert dict(line(ov, "async_staleness", "staleness_gen")["points"])[2] == pytest.approx(0.0)

    # Check 5-swimlane async_timeline payload.
    tl = snap1["async_timeline"]
    assert tl["worker_count"] == 8  # all 8 rollouts overlap at t=8..10s
    assert [p["label"] for p in tl["publishes"]] == ["v2 live"]
    assert any(p["kind"] == "buffer_wait" and p["step"] == 1 for p in tl["trainer_phases"])
    assert any(p["kind"] == "probe" and p["name"] == "drift_probe" for p in tl["trainer_phases"])
    # g1/r000 joined true behavior v0 (vd=False) despite span dispatch version 99; g5 falls back (vd=True).
    r_g1 = next(s for s in tl["rollout_spans"] if s["rid"] == "g1/r000")
    r_g5 = next(s for s in tl["rollout_spans"] if s["rid"] == "g5/r000")
    assert (r_g1["v"], r_g1["vd"]) == (0, False)
    assert (r_g5["v"], r_g5["vd"]) == (2, True)
    # Group g5 is open-ended; Step 2 lifecycle window spans [5s (g3 start), 47.01s (step 2 end)] with 4 rollouts.
    g5 = next(g for g in tl["groups"] if g["gid"] == "g5")
    assert g5["open"] is True and g5["step"] is None
    w2 = tl["step_windows"]["2"]
    assert w2["lifecycle"] == [5_000_000, 47_010_000] and w2["rollout_count"] == 4
    assert tl["backlog"]["cap"] == 6.0 and len(tl["backlog"]["points"]) >= 4

    # Appending slot_dispatch instants for both steps busts the file-stat cache and switches dispatch_wait to exact.
    append(ev_path,
           {"name": "slot_dispatch", "cat": "async", "ph": "i", "s": "g", "pid": 0, "tid": 0,
            "ts": 0, "args": {"group_id": "g1"}},
           {"name": "slot_dispatch", "cat": "async", "ph": "i", "s": "g", "pid": 0, "tid": 0,
            "ts": 1_000_000, "args": {"group_id": "g3"}})
    snap3 = build_snapshot(store.records("hist-async"))
    assert calls == 2
    lat3 = panel(snap3["overview"], "async_latency")
    assert "est." not in (lat3["note"] or "")
    assert "(est.)" not in line(snap3["overview"], "async_latency", "dispatch_wait_max")["label"]
    # P2-4: cache is keyed by run_id -> 1 entry per run_id, never accumulating superseded snapshots.
    assert len(views._ASYNC_DERIVE_CACHE) == 1 and "hist-async" in views._ASYNC_DERIVE_CACHE


def test_p2_review_fixes_live_generating_group_probe_metric_key_and_resampled_slot_dispatch(tmp_path):
    """Regressions for P2-3 (live-edge partial group stays generating/running, not ready/waiting),
    P2-8 (probe series metric key is always a real logged key, never unlogged timing_s/probe),
    and cross-part slot_dispatch lookup for resampled groups via slot-N."""
    views.clear_async_cache()
    run_dir = tmp_path / "live-edge-async"
    with RunWriter(run_dir) as w:
        w.write_run(mode="async", config={"groups_per_step": 1, "group_size": 4})
        w.log_metrics({
            "timing_s/buffer_wait": 1.0, "timing_s/train": 5.0,
            "timing_s/mismatch_probe": 1.5, "timing_s/drift_probe": 2.5,
            "timing_s/rollout_wall": 30.0, "timing_s/step": 10.0,
            "async/completed_backlog": 0.0, "async/in_flight_groups": 1.0,
            "async/trainer_version": 1, "async/staleness_mean": 0.0, "async/staleness_max": 0.0,
        }, step=1)
        # Resampled group math-slot00001-r1 (slot_dispatch was emitted for -r0 with slot=1!).
        for r_idx in range(4):
            w.log_rollout({
                "step": 1, "rollout_id": f"math-slot00001-r1/r{r_idx:03d}",
                "group_id": "math-slot00001-r1", "task_id": "t1",
                "reward": 1.0 if r_idx % 2 == 0 else 0.0, "outcome": {"status": "verdict"},
                "min_policy_version": 0, "max_policy_version": 0,
            })

    ev_path = run_dir / "events.jsonl"
    append(
        ev_path,
        # slot_dispatch carries -r0 group_id AND slot=1; resampled group -r1 must resolve via slot-1!
        {"name": "slot_dispatch", "cat": "async", "ph": "i", "s": "g", "pid": 0, "tid": 0, "ts": 1_000_000,
         "args": {"group_id": "math-slot00001-r0", "slot": 1}},
        {"name": "step 1", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 0, "dur": 10_000_000,
         "args": {"step": 1}},
        {"name": "forward_backward", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 5_000_000,
         "dur": 4_000_000, "args": {"step": 1}},
        {"name": "optim_step", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 9_000_000,
         "dur": 1_000_000, "args": {"step": 1}},
        *[
            {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": r_idx,
             "ts": 3_000_000, "dur": 1_500_000,
             "args": {"rollout_id": f"math-slot00001-r1/r{r_idx:03d}", "slot": 1, "policy_version": 0}}
            for r_idx in range(4)
        ],
        # Live-edge partial group slot=2: only 2 of group_size=4 rollouts finished, no group_ready, unconsumed.
        {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 6_000_000, "dur": 1_000_000,
         "args": {"rollout_id": "math-slot00002-r0/r000", "slot": 2, "policy_version": 0}},
        {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 1, "ts": 6_200_000, "dur": 1_200_000,
         "args": {"rollout_id": "math-slot00002-r0/r001", "slot": 2, "policy_version": 0}},
    )

    store = RunStore(tmp_path)
    snap = build_snapshot(store.records("live-edge-async"))
    ov = snap["overview"]

    # P2-8: probe series uses a real logged metric key (never unlogged timing_s/probe).
    probe_line = line(ov, "timing", "probe")
    assert probe_line["points"] == [[1, 4.0]]
    assert probe_line["metric"] in snap["metrics"]["series"] and probe_line["metric"] != "timing_s/probe"

    # Cross-part note: resampled group math-slot00001-r1 resolved slot_dispatch via slot-1 (exact 2.0s, not est.).
    lat = panel(ov, "async_latency")
    assert "est." not in (lat["note"] or "")
    assert dict(line(ov, "async_latency", "dispatch_wait_max")["points"])[1] == pytest.approx(2.0)

    # P2-3: live-edge partial group stays generating=True, solid open gen bar, counted in running (NOT ready!).
    tl = snap["async_timeline"]
    g2 = next(g for g in tl["groups"] if g["gid"] == "math-slot00002-r0")
    assert g2["generating"] is True and g2["open"] is True and g2["gen_t1"] == g2["wait_t1"] == tl["t1"]
    last_ts, last_ready, last_running = tl["backlog"]["points"][-1]
    assert last_ready == 0 and last_running == 1 and last_ts >= 6_000_000

