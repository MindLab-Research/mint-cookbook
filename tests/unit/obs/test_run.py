"""obs.run: RunWriter writes append-only text files, scrubbed, and mirrors them to the console best effort."""

from __future__ import annotations

import gc
import inspect
import json
import os
import re
import socket
import sys
import threading

import pytest

from mint_cookbook.obs import run as run_module
from mint_cookbook.obs.run import (
    ERROR_CHARS,
    MAX_ARGV_ITEM_CHARS,
    MAX_ARGV_ITEMS,
    OutputExistsError,
    RunWriter,
    is_secret_key,
    local_host_id,
    metric_line,
    redact,
    redact_argv,
    redact_text,
    scrub,
)
from mint_cookbook.runtime.fake import FakeServiceClient


def rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def run_json(directory) -> dict:
    return json.loads((directory / "run.json").read_text())


# ===== Files =====


def test_a_new_writer_creates_run_json_and_nothing_else(tmp_path):
    RunWriter(tmp_path / "run")
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["run.json"]
    data = run_json(tmp_path / "run")
    expected_host = local_host_id()
    assert data["pid"] == os.getpid() and "started_at" in data
    if expected_host is not None:
        assert set(data) == {"started_at", "pid", "host_id"}
        assert data["host_id"] == expected_host and re.fullmatch(r"[0-9a-f]{16}", data["host_id"])
        hostname = socket.gethostname()
        if len(hostname) >= 4:
            assert hostname not in data["host_id"]
    else:
        assert set(data) == {"started_at", "pid"}


def test_local_host_id_combines_machine_identity_and_handles_edge_cases(tmp_path, monkeypatch):
    # Non-POSIX returns None, and RunWriter omits host_id cleanly when local_host_id() is None.
    with monkeypatch.context() as win:
        win.setattr(run_module.os, "name", "nt")
        assert local_host_id() is None
    with monkeypatch.context() as no_host:
        no_host.setattr(run_module, "local_host_id", lambda: None)
        RunWriter(tmp_path / "win")
    assert set(run_json(tmp_path / "win")) == {"started_at", "pid"}

    # POSIX macOS/BSD combines hostname + stable hardware node (ignoring random multicast fallback).
    monkeypatch.setattr(run_module.os, "name", "posix")
    monkeypatch.setattr(run_module.sys, "platform", "darwin")
    monkeypatch.setattr(run_module.socket, "gethostname", lambda: "box-a")
    monkeypatch.setattr(run_module.uuid, "getnode", lambda: 0x001122334455)
    mac_a = local_host_id()
    monkeypatch.setattr(run_module.uuid, "getnode", lambda: 0x001122334466)
    mac_b = local_host_id()
    assert mac_a is not None and mac_b is not None and mac_a != mac_b
    # Multicast bit set (random fallback) is ignored so two calls with the same hostname agree.
    monkeypatch.setattr(run_module.uuid, "getnode", lambda: (1 << 40) | 0x123456)
    rand_a = local_host_id()
    monkeypatch.setattr(run_module.uuid, "getnode", lambda: (1 << 40) | 0xabcdef)
    assert local_host_id() == rand_a and rand_a is not None and rand_a != mac_a
    # Empty hostname + random fallback -> no usable machine identifier -> None.
    monkeypatch.setattr(run_module.socket, "gethostname", lambda: "   ")
    assert local_host_id() is None

    # Surrogate characters in hostname never raise UnicodeEncodeError.
    monkeypatch.setattr(run_module.socket, "gethostname", lambda: "box-\udcff")
    surrogate_id = local_host_id()
    assert surrogate_id is not None and re.fullmatch(r"[0-9a-f]{16}", surrogate_id)

    # Linux combines /etc/machine-id + /proc/self/ns/pid st_ino + hostname.
    monkeypatch.setattr(run_module.sys, "platform", "linux")
    monkeypatch.setattr(run_module.socket, "gethostname", lambda: "ubuntu")
    machine_file = tmp_path / "machine-id"
    machine_file.write_text("deadbeef12345678\n", encoding="utf-8")
    real_read_text = run_module.Path.read_text

    def fake_read_text(self, *args, **kwargs):
        if str(self) == "/etc/machine-id":
            return machine_file.read_text(*args, **kwargs)
        return real_read_text(self, *args, **kwargs)

    class _Stat:
        def __init__(self, ino: int):
            self.st_ino = ino

    real_stat = run_module.os.stat
    ns_ino = [4026531836]

    def fake_stat(path, *args, **kwargs):
        if str(path) == "/proc/self/ns/pid":
            return _Stat(ns_ino[0])
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(run_module.Path, "read_text", fake_read_text)
    monkeypatch.setattr(run_module.os, "stat", fake_stat)
    ns1 = local_host_id()
    ns_ino[0] = 4026539999  # another PID namespace with the same hostname and machine-id
    ns2 = local_host_id()
    machine_file.write_text("cafebabe87654321\n", encoding="utf-8")
    ns3 = local_host_id()
    assert len({ns1, ns2, ns3}) == 3 and all(re.fullmatch(r"[0-9a-f]{16}", x or "") for x in (ns1, ns2, ns3))

    # If hostname, machine-id and pidns are all unavailable, returns None without raising.
    def fail_os(*_args, **_kwargs):
        raise OSError("unavailable")

    monkeypatch.setattr(run_module.socket, "gethostname", fail_os)
    monkeypatch.setattr(run_module.Path, "read_text", fail_os)
    monkeypatch.setattr(run_module.os, "stat", fail_os)
    assert local_host_id() is None


def test_a_stream_file_exists_only_once_something_was_logged_to_it(tmp_path):
    writer = RunWriter(tmp_path)
    writer.log_metrics({"loss": 1.5}, step=1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metrics.jsonl", "run.json"]
    writer.log_eval({"pass_at_1": 0.5}, step=1)
    writer.log_rollout({"rollout_id": "r", "reward": 1.0})
    writer.log_checkpoint({"name": "s1", "path": "mint://x/checkpoints/s1"})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoints.jsonl", "eval.jsonl", "metrics.jsonl",
                                                          "rollouts.jsonl", "run.json"]
    assert rows(tmp_path / "metrics.jsonl") == [{"step": 1, "loss": 1.5}]
    assert rows(tmp_path / "eval.jsonl") == [{"step": 1, "pass_at_1": 0.5}]


def test_rows_are_only_ever_appended(tmp_path):
    writer = RunWriter(tmp_path)
    writer.log_metrics({"loss": 2.0}, step=1)
    first = (tmp_path / "metrics.jsonl").read_bytes()
    writer.log_eval({"pass_at_1": 0.25}, step=1)  # an evaluation never amends the metrics row
    writer.log_metrics({"loss": 1.0}, step=2)
    after = (tmp_path / "metrics.jsonl").read_bytes()
    assert after.startswith(first) and len(rows(tmp_path / "metrics.jsonl")) == 2
    assert "pass_at_1" not in after.decode()


def test_no_in_place_edits_and_no_binary_side_files():
    source = inspect.getsource(run_module)
    for forbidden in ('"r+b"', "'r+b'", '"r+"', '"wb"', '"ab"', ".seek(", ".truncate(", ".bin"):
        assert forbidden not in source, forbidden
    assert all(name.endswith(".jsonl") for name in run_module.STREAMS.values())
    assert run_module.RUN_FILE == "run.json" and run_module.EVENTS_FILE == "events.jsonl"


def test_run_json_merges_fields_and_summaries(tmp_path):
    writer = RunWriter(tmp_path)
    writer.write_run(config={"model": "m", "learning_rate": 1e-4}, recipe="toy")
    writer.write_summary(best_pass_at_1=0.5)
    writer.write_summary(final_step=3)
    data = run_json(tmp_path)
    assert data["config"] == {"model": "m", "learning_rate": 1e-4} and data["recipe"] == "toy"
    assert data["summary"] == {"best_pass_at_1": 0.5, "final_step": 3}
    assert not (tmp_path / "run.json.tmp").exists()


def test_the_context_manager_records_the_error_and_lets_it_propagate(tmp_path):
    with pytest.raises(RuntimeError, match="step 3 failed"):
        with RunWriter(tmp_path) as writer:
            writer.log_metrics({"loss": 1.0}, step=1)
            raise RuntimeError("step 3 failed " + "x" * 1000)
    error = run_json(tmp_path)["error"]
    assert error.startswith("RuntimeError: step 3 failed") and len(error) <= len("RuntimeError: ") + 300
    with RunWriter(tmp_path / "ok"):
        pass
    assert "error" not in run_json(tmp_path / "ok")


def test_the_context_manager_records_how_the_run_ended(tmp_path):
    """A viewer tells a finished run from one that is still going by this, not by guessing."""
    with RunWriter(tmp_path / "ok") as writer:
        assert "status" not in run_json(tmp_path / "ok") and "ended_at" not in run_json(tmp_path / "ok")
        writer.write_summary(best=0.5)
    finished = run_json(tmp_path / "ok")
    assert finished["status"] == "finished" and finished["ended_at"] >= finished["started_at"]
    assert finished["summary"] == {"best": 0.5}
    with pytest.raises(KeyError):
        with RunWriter(tmp_path / "bad"):
            raise KeyError("task")
    failed = run_json(tmp_path / "bad")
    assert failed["status"] == "failed" and failed["error"].startswith("KeyError") and "ended_at" in failed
    assert "status" not in run_json(RunWriter(tmp_path / "plain").output_dir)  # no context manager: no claim


def test_the_token_audit_stream_is_optional_append_only_and_scrubbed(tmp_path, monkeypatch):
    monkeypatch.setenv("MINT_BASE_URL", "http://mint.internal.test")
    service = FakeServiceClient()
    writer = RunWriter(tmp_path, service_client=service)
    assert not (tmp_path / "token_audit.jsonl").exists()
    writer.log_token_audit({"rollout_id": "r", "segment_index": 0, "token_ids": [1, 2], "weights": [None, 1.0],
                            "note": "from http://mint.internal.test"})
    first = (tmp_path / "token_audit.jsonl").read_bytes()
    writer.log_token_audit({"rollout_id": "r", "segment_index": 1, "token_ids": [3]})
    assert (tmp_path / "token_audit.jsonl").read_bytes().startswith(first)
    logged = rows(tmp_path / "token_audit.jsonl")
    assert [row["segment_index"] for row in logged] == [0, 1] and logged[0]["token_ids"] == [1, 2]
    assert logged[0]["note"] == "from ***" and service.reports == []  # never sent to the console
    with pytest.raises(OutputExistsError):
        RunWriter(tmp_path)  # the stream is a run artifact like the others
    RunWriter(tmp_path, overwrite=True)
    assert not (tmp_path / "token_audit.jsonl").exists()


# ===== Overwrite guard =====


def test_an_existing_run_is_refused_unless_overwrite_is_set(tmp_path):
    writer = RunWriter(tmp_path)
    writer.log_metrics({"loss": 1.0}, step=1)
    with pytest.raises(OutputExistsError, match="overwrite=True"):
        RunWriter(tmp_path)
    assert len(rows(tmp_path / "metrics.jsonl")) == 1  # the refusal touched nothing
    (tmp_path / "notes.txt").write_text("mine")
    (tmp_path / "events.jsonl").write_text("{}\n")
    RunWriter(tmp_path, overwrite=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "run.json"]  # only run artifacts are removed


@pytest.mark.parametrize("leftover", ["metrics.jsonl", "events.jsonl", "run.json", "checkpoints.jsonl"])
def test_any_leftover_artifact_blocks_a_new_run(tmp_path, leftover):
    (tmp_path / leftover).write_text("")
    with pytest.raises(OutputExistsError):
        RunWriter(tmp_path)
    assert issubclass(OutputExistsError, FileExistsError)


# ===== Scrubbing =====


def test_scrub_blanks_credential_keys_and_keeps_ordinary_ones():
    scrubbed = scrub({"api_key": "sk-123", "API-KEY": "x", "nested": {"password": "p", "auth_token": "t"},
                      "max_tokens": 512, "token": "abc", "num_tokens": 9, "secret": "",
                      "items": [{"Authorization": "b"}]})
    assert scrubbed == {"api_key": "***", "API-KEY": "***", "nested": {"password": "***", "auth_token": "***"},
                        "max_tokens": 512, "token": "***", "num_tokens": 9, "secret": "",
                        "items": [{"Authorization": "***"}]}


def test_redact_removes_the_configured_endpoint_and_key_from_free_text(monkeypatch):
    monkeypatch.setenv("MIND_RECURSIVE_API_KEY", "sk-live-abcdef")
    monkeypatch.setenv("MIND_RECURSIVE_BASE_URL", "https://mint.internal.test:8443/")
    monkeypatch.setenv("MINT_BASE_URL", "http://legacy.test")
    text = redact("POST https://mint.internal.test:8443/v1 with sk-live-abcdef failed; host mint.internal.test; "
                  "also http://legacy.test/x")
    assert "sk-live-abcdef" not in text and "mint.internal.test" not in text and "legacy.test" not in text
    monkeypatch.delenv("MIND_RECURSIVE_API_KEY")
    assert redact("nothing to hide") == "nothing to hide"


def test_everything_written_is_scrubbed(tmp_path, monkeypatch):
    monkeypatch.setenv("MINT_API_KEY", "sk-live-abcdef")
    monkeypatch.setenv("MINT_BASE_URL", "http://mint.internal.test")
    writer = RunWriter(tmp_path)
    writer.write_run(config={"api_key": "sk-live-abcdef", "base_url": "http://mint.internal.test", "rank": 8})
    writer.log_checkpoint({"name": "s", "error": "PUT http://mint.internal.test/save refused sk-live-abcdef"})
    writer.log_rollout({"rollout_id": "r", "detail": "http://mint.internal.test timed out"})
    written = "".join(path.read_text() for path in tmp_path.iterdir())
    assert "sk-live-abcdef" not in written and "mint.internal.test" not in written
    assert run_json(tmp_path)["config"]["rank"] == 8


def test_metric_line_is_the_stdout_contract():
    assert metric_line("eval_pass_at_1", 0.5) == "METRIC eval_pass_at_1=0.5000"
    assert metric_line("eval_num_total", 12) == "METRIC eval_num_total=12"


# ===== The MinT console bridge =====


def test_a_service_client_mirrors_metrics_evals_summaries_and_logs(tmp_path):
    service = FakeServiceClient()
    writer = RunWriter(tmp_path, service_client=service)
    writer.log_metrics({"loss": 1.5, "note": "text", "flag": True, "bad": float("nan")}, step=2)
    writer.log_eval({"pass_at_1": 0.5, "num_total": 4}, step=2)
    writer.write_summary(best=0.5)
    writer.log("published policy v1", level="info", step=2)
    kinds = [kind for kind, _ in service.reports]
    assert kinds == ["metric", "metric", "summary", "log"]
    assert service.reports[0][1] == {"metrics": {"loss": 1.5}, "step": 2, "stage": "training", "total": None,
                                     "timings": None, "counters": None}  # only finite, non-boolean numbers
    assert service.reports[1][1]["metrics"] == {"eval/pass_at_1": 0.5, "eval/num_total": 4}
    assert service.reports[1][1]["stage"] == "evaling"
    assert service.reports[2][1] == {"best": 0.5} and service.reports[3][1]["message"] == "published policy v1"
    assert rows(tmp_path / "metrics.jsonl")[0]["note"] == "text"  # the file keeps the whole row


def test_sdk_saves_register_themselves_so_checkpoints_are_reported_only_on_request(tmp_path):
    service = FakeServiceClient()
    writer = RunWriter(tmp_path, service_client=service)
    writer.log_checkpoint({"name": "s1", "path": "mint://x/checkpoints/s1"})
    writer.log_checkpoint({"name": "s2", "error": "save failed"}, artifact_type="checkpoint")
    assert service.reports == []
    writer.log_checkpoint({"name": "s3", "path": "s3://bucket/s3"}, artifact_type="checkpoint")
    assert service.reports == [("artifact", {"uri": "s3://bucket/s3", "type": "checkpoint", "name": "s3",
                                             "metadata": None})]


def test_rows_without_numbers_are_not_sent(tmp_path):
    service = FakeServiceClient()
    writer = RunWriter(tmp_path, service_client=service)
    writer.log_metrics({"note": "nothing numeric"}, step=1)
    writer.log_rollout({"rollout_id": "r", "reward": 1.0})
    assert service.reports == []


def test_a_failing_console_never_breaks_the_run_and_is_noted_once(tmp_path, capsys):
    class BrokenClient:
        def metric(self, metrics, *, step, stage=None):
            raise ConnectionError("console down")

    writer = RunWriter(tmp_path, service_client=BrokenClient())
    writer.log_metrics({"loss": 1.0}, step=1)
    writer.log_metrics({"loss": 0.5}, step=2)
    writer.write_summary(best=0.5)  # this client has no ``summary`` at all: still not an error
    assert len(rows(tmp_path / "metrics.jsonl")) == 2 and run_json(tmp_path)["summary"] == {"best": 0.5}
    err = capsys.readouterr().err
    assert err.count("reporting to the MinT console failed") == 1 and "ConnectionError: console down" in err


def test_without_a_service_client_log_goes_to_stderr(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("MINT_BASE_URL", "http://mint.internal.test")
    RunWriter(tmp_path).log("retrying http://mint.internal.test/sample")
    captured = capsys.readouterr()
    assert captured.out == "" and "retrying ***/sample" in captured.err


def test_the_writer_returns_nothing_a_loop_could_branch_on(tmp_path):
    """Iron rule 4: observation is one way."""
    writer = RunWriter(tmp_path)
    assert writer.log_metrics({"loss": 1.0}, step=1) is None and writer.log_eval({"a": 1}, step=1) is None
    assert writer.log_rollout({}) is None and writer.log_checkpoint({}) is None
    assert writer.log_token_audit({}) is None
    assert writer.write_run() is None and writer.write_summary() is None and writer.log("x") is None
    public = sorted(name for name in vars(RunWriter) if not name.startswith("_"))
    assert public == ["log", "log_checkpoint", "log_eval", "log_metrics", "log_rollout", "log_token_audit",
                      "write_run", "write_summary"]


# ===== Redact text, argv & truncation ordering =====


def _userinfo_url(user: str, pw: str, host: str, path: str = "") -> str:
    return "https" + "://" + f"{user}:{pw}" + "@" + host + path


def test_redact_text_blanks_keys_site_env_and_url_userinfo(monkeypatch):
    monkeypatch.setenv("MIND_RECURSIVE_BASE_URL", "https://endpoint.test")
    bare_sk = "sk" + "-" + "AbCdEfGhIjKlMnOpQr"
    bare_ghp = "ghp" + "-" + "1234567890abcdef12"
    bearer = "Bearer" + " " + "xyz1234567890abcdefg"
    env_assign = "MIND_RECURSIVE_" + "API_KEY" + "=" + "plainsecretval"
    mint_assign = "MINT_" + "BASE_URL=http://legacy.test/v1"
    wandb_assign = "WANDB_" + "API_KEY" + "=" + "wandbsecretval"
    userinfo = _userinfo_url("alice", "s3cret", "api.test", "/v1")
    raw = (
        f"fail {bare_sk} {bare_ghp} {bearer} site=secret.test site=\"quoted.test\" "
        f"{env_assign} {mint_assign} {wandb_assign} {userinfo} https://endpoint.test/run"
    )
    cleaned = redact_text(raw)
    for forbidden in (bare_sk, bare_ghp, "xyz1234567890abcdefg", "secret.test", "quoted.test",
                      "plainsecretval", "legacy.test", "wandbsecretval", "alice:s3cret", "endpoint.test"):
        assert forbidden not in cleaned, (forbidden, cleaned)
    assert "site=***" in cleaned
    assert "https://***@api.test/v1" in cleaned


def test_exit_redacts_before_truncating_at_error_chars_boundary(tmp_path):
    prefix = "x" * (ERROR_CHARS - 9) + " "
    secret_tail = "site=boundary.secret.test/hidden"
    with pytest.raises(RuntimeError):
        with RunWriter(tmp_path):
            raise RuntimeError(prefix + secret_tail)
    error = run_json(tmp_path)["error"]
    assert "boundary" not in error and "secret.test" not in error
    assert error.endswith("site=***")


def test_log_and_report_consistently_redact_site_and_url_userinfo(tmp_path, capsys):
    relay_api = _userinfo_url("bob", "pw99", "relay.test", "/api")
    relay_x = _userinfo_url("bob", "pw99", "relay.test", "/x")
    relay_y = _userinfo_url("bob", "pw99", "relay.test", "/y")

    class FailingBridge:
        def metric(self, metrics, *, step, stage=None):
            raise RuntimeError(f"bridge failed site=internal.test {relay_api}")

        def log(self, message, *, level="info", step=None):
            self.last_log = message

    # Without service_client -> stderr
    RunWriter(tmp_path / "stderr").log(f"ping site=internal.test {relay_x}")
    err = capsys.readouterr().err
    assert "internal.test" not in err and "bob:pw99" not in err
    assert "site=***" in err and "https://***@relay.test/x" in err

    # With service_client -> log + bridge failure warning both redacted
    bridge = FailingBridge()
    writer = RunWriter(tmp_path / "bridge", service_client=bridge)
    writer.log(f"hello site=internal.test {relay_y}")
    assert "internal.test" not in bridge.last_log and "bob:pw99" not in bridge.last_log
    assert "site=***" in bridge.last_log and "https://***@relay.test/y" in bridge.last_log

    writer.log_metrics({"loss": 1.0}, step=1)
    bridge_err = capsys.readouterr().err
    assert "internal.test" not in bridge_err and "bob:pw99" not in bridge_err
    assert "site=***" in bridge_err and "https://***@relay.test/api" in bridge_err


def test_redact_argv_covers_all_four_forms_positive_secrets_negative_ml_flags_and_bounds():
    assert is_secret_key("token") is True
    assert scrub({"token": "abc", "custom_service_token": "xyz", "Authorization": "b"}) == {
        "token": "***",
        "custom_service_token": "***",
        "Authorization": "***",
    }
    assert redact_argv(["train.py", "--token", "plain-secret"]) == ["train.py", "--token", "***"]

    positive_flags = [
        "--token", "--api-key", "--service-token", "--custom-service-token", "--mint-token",
        "--auth-token", "--wandb-api-key", "--hf-token", "--bearer-token", "--password",
    ]
    negative_ml_flags = [
        ("--max-tokens", "4096"),
        ("--min-tokens", "16"),
        ("--fb-max-tokens", "8192"),
        ("--max-new-tokens", "1024"),
        ("--token-reduction", "token_mean"),
        ("--log-token-audit", None),
        ("--no-log-token-audit", None),
        ("--topk-sample-logprobs", "4"),
        ("--eos-token", "<|endoftext|>"),
        ("--bos-token", "<|begin|>"),
        ("--pad-token", "<|pad|>"),
        ("--stop-token", "151645"),
        ("--special-tokens", "true"),
        ("--prompt-tokens", "512"),
    ]
    for flag in positive_flags:
        norm = flag.lstrip("-").replace("-", "_")
        assert is_secret_key(norm), flag
        assert redact_argv(["train.py", f"{flag}=plain-val"]) == ["train.py", f"{flag}=***"]
        assert redact_argv(["train.py", flag, "plain-val"]) == ["train.py", flag, "***"]
        assert redact_argv(["train.py", flag, "--next-flag"]) == ["train.py", flag, "--next-flag"]

    ml_argv = ["train.py"]
    for flag, val in negative_ml_flags:
        norm = flag.lstrip("-").replace("-", "_")
        assert not is_secret_key(norm), flag
        if val is None:
            ml_argv.append(flag)
        else:
            ml_argv.extend([flag, val, f"{flag}={val}"])
    assert redact_argv(ml_argv) == ml_argv

    # Form C (KEY=val) and Form D (positional URL userinfo, site=, bare key)
    bare_key = "sk" + "-" + "abcdef1234567890"
    mixed = [
        "SERVICE_AUTH_" + "TOKEN=mysecret",
        "WANDB_" + "API_KEY=wsecret",
        "MIND_RECURSIVE_" + "BASE_URL=https://mint.test",
        "MINT_" + "BASE_URL=https://direct.test",
        "SAFE_VAR=hello",
        "train.py",
        _userinfo_url("user", "pass", "host.test", "/v1"),
        "site=internal.test",
        bare_key,
    ]
    cleaned = redact_argv(mixed)
    assert cleaned[:5] == [
        "SERVICE_AUTH_" + "TOKEN=***",
        "WANDB_" + "API_KEY=***",
        "MIND_RECURSIVE_" + "BASE_URL=***",
        "MINT_" + "BASE_URL=***",
        "SAFE_VAR=hello",
    ]
    assert cleaned[5:] == ["train.py", "https://***@host.test/v1", "site=***", "***"]

    # Bounds: <= 256 items and <= 2048 chars per item
    many = [f"arg-{i}" for i in range(MAX_ARGV_ITEMS + 20)]
    clipped_list = redact_argv(many)
    assert len(clipped_list) == MAX_ARGV_ITEMS and clipped_list[-1] == "<truncated>"

    huge = "a" * (MAX_ARGV_ITEM_CHARS + 500) + " site=tail.secret.test"
    clipped_item = redact_argv(["train.py", huge])[1]
    assert len(clipped_item) == MAX_ARGV_ITEM_CHARS and clipped_item.endswith("<truncated>")
    assert "tail.secret.test" not in clipped_item


def test_run_writer_intercepts_argv_in_init_and_write_run(tmp_path):
    RunWriter(tmp_path / "init_argv", argv=["train.py", "--api-key", "plain-secret", "--max-tokens", "2048"])
    assert run_json(tmp_path / "init_argv")["argv"] == ["train.py", "--api-key", "***", "--max-tokens", "2048"]

    writer2 = RunWriter(tmp_path / "write_argv")
    assert "argv" not in run_json(tmp_path / "write_argv")
    writer2.write_run(argv=["train.py", "--api-key", "plain-secret", "--service-token", "tok123"])
    assert run_json(tmp_path / "write_argv")["argv"] == [
        "train.py", "--api-key", "***", "--service-token", "***"
    ]


# ===== Multi-backend sinks, dual-subclass lifecycle & fault isolation =====


class _RecordingSink:
    def __init__(self, name: str = "rec"):
        self.name = name
        self.events: list[tuple[str, object]] = []

    def on_run(self, run_meta):
        self.events.append(("on_run", run_meta))

    def on_metrics(self, row, *, step, stage="training"):
        self.events.append(("on_metrics", (step, stage, row)))

    def on_eval(self, row, *, step, stage="evaling"):
        self.events.append(("on_eval", (step, stage, row)))

    def on_rollout(self, row):
        self.events.append(("on_rollout", row))

    def on_token_audit(self, row):
        self.events.append(("on_token_audit", row))

    def on_checkpoint(self, row, *, artifact_type=None):
        self.events.append(("on_checkpoint", (artifact_type, row)))

    def on_summary(self, scalars):
        self.events.append(("on_summary", scalars))

    def on_log(self, message, *, level="info", step=None):
        self.events.append(("on_log", (level, step, message)))

    def flush(self, timeout_s=5.0):
        self.events.append(("flush", timeout_s))

    def finish(self, *, status="finished", error=None):
        self.events.append(("finish", (status, error)))


def test_context_manager_and_bypassing_subclasses_finish_sinks_idempotently(tmp_path):
    # Normal context manager: Layer 1 (terminal status) + Layer 2 (finally) -> flush/finish called ONCE
    sink = _RecordingSink("ctx")
    with RunWriter(tmp_path / "ctx", sinks=[sink]) as writer:
        writer.log_metrics({"loss": 0.5}, step=1)
        writer.write_summary(best=0.9)
    assert [name for name, _ in sink.events].count("flush") == 1
    assert [name for name, _ in sink.events].count("finish") == 1
    assert ("finish", ("finished", None)) in sink.events

    # Subclass 1: skips super().__init__ (like _InPlaceRunWriter)
    class _InPlaceSubclass(RunWriter):
        def __init__(self, output_dir, sink_obj):
            self.output_dir = output_dir
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._service_client = None
            self._bridge_warned = False
            self._lock = threading.Lock()
            self._host_id = local_host_id()
            self._run = {"status": "finished"}
            self._sinks = (sink_obj,)
            self._sinks_finished = True
            self.write_run(status="running", resume_count=1)

    # Subclass 2: bypasses super().__exit__ (like _SanitizingRunWriter)
    class _BypassExitSubclass(_InPlaceSubclass):
        def __exit__(self, exc_type, exc, traceback):
            if exc is not None:
                self.write_run(status="failed", error=f"{type(exc).__name__}: {exc}", ended_at="2026-12-27T00:00:00Z")
            else:
                self.write_run(status="finished", ended_at="2026-12-27T00:00:00Z")

    sub_sink = _RecordingSink("sub")
    with pytest.raises(ValueError, match="boom"):
        with _BypassExitSubclass(tmp_path / "sub", sub_sink) as sub_writer:
            assert sub_writer._sinks_finished is False  # status="running" reset it
            sub_writer.log_metrics({"loss": 0.25}, step=2)
            raise ValueError("boom site=secret.test")
    assert [name for name, _ in sub_sink.events].count("flush") == 1
    assert [name for name, _ in sub_sink.events].count("finish") == 1
    finish_payload = next(val for name, val in sub_sink.events if name == "finish")
    assert finish_payload[0] == "failed" and "secret.test" not in finish_payload[1] and "site=***" in finish_payload[1]


def test_atexit_safety_net_is_weakref_and_only_registered_when_sinks_present(tmp_path, monkeypatch):
    registered = []
    unregistered = []
    monkeypatch.setattr(run_module.atexit, "register", lambda fn: registered.append(fn) or fn)
    monkeypatch.setattr(run_module.atexit, "unregister", lambda fn: unregistered.append(fn))

    # No sinks -> no atexit registration
    RunWriter(tmp_path / "no_sinks")
    assert registered == []

    # With sink -> registered once, unregistered on terminal finish, and does not keep writer alive
    sink = _RecordingSink("weak")
    writer = RunWriter(tmp_path / "with_sink", sinks=[sink])
    assert len(registered) == 1
    cb = registered[0]
    del writer
    gc.collect()
    cb()  # dead weakref -> no-op, does not raise
    assert [name for name, _ in sink.events].count("finish") == 0

    sink2 = _RecordingSink("atexit_run")
    writer2 = RunWriter(tmp_path / "atexit_run", sinks=[sink2])
    assert len(registered) == 2
    registered[1]()  # simulates process exit without context manager
    assert [name for name, _ in sink2.events].count("finish") == 1
    assert registered[1] in unregistered
    del writer2


def test_sink_fault_isolation_warns_once_redacted_and_never_breaks_local_or_sibling(tmp_path, capsys):
    class _BrokenSink:
        name = "broken"

        def on_run(self, run_meta):
            raise RuntimeError(f"broken site=internal.test {_userinfo_url('u', 'p', 'host.test', '/x')}")

        def on_metrics(self, row, *, step, stage="training"):
            raise RuntimeError("still broken")

        def flush(self, timeout_s=5.0):
            raise RuntimeError("flush broken")

        def finish(self, *, status="finished", error=None):
            raise RuntimeError("finish broken")

    healthy = _RecordingSink("healthy")
    with RunWriter(tmp_path, sinks=[_BrokenSink(), healthy]) as writer:
        writer.log_metrics({"loss": 1.2, "api_key": "secret-val"}, step=1)
        writer.log_eval({"acc": 0.8}, step=1)
    assert rows(tmp_path / "metrics.jsonl") == [{"step": 1, "loss": 1.2, "api_key": "***"}]
    metric_event = next(val for name, val in healthy.events if name == "on_metrics")
    assert metric_event[2]["api_key"] == "***"  # sinks receive scrubbed copies
    assert [name for name, _ in healthy.events].count("finish") == 1
    err = capsys.readouterr().err
    assert err.count("sink 'broken' failed") == 1
    assert "internal.test" not in err and "u:p@" not in err and "site=***" in err


def test_default_writer_has_no_implicit_remote_sinks_even_when_env_vars_set(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "wandb-test-placeholder")
    monkeypatch.setenv("OBS_BACKEND_URL", "http://localhost:9")
    monkeypatch.setenv("OBS_AUTH_TOKEN", "obs-test-placeholder")
    with RunWriter(tmp_path) as writer:
        assert writer._sinks == ()
        writer.log_metrics({"loss": 0.5}, step=1)
    assert "wandb" not in sys.modules and "tensorboard" not in sys.modules
    assert rows(tmp_path / "metrics.jsonl") == [{"step": 1, "loss": 0.5}]


def test_bare_in_place_subclass_without_sink_attributes_has_no_attribute_error(tmp_path):
    """Mirrors ``_InPlaceRunWriter``: skips ``super().__init__`` and never sets ``_sinks``/``_sink_warned``/
    ``_sinks_finished``."""

    class _BareInPlaceRunWriter(RunWriter):
        def __init__(self, output_dir):
            self.output_dir = output_dir
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._service_client = None
            self._bridge_warned = False
            self._lock = threading.Lock()
            self._host_id = local_host_id()
            self._run = {"status": "finished"}
            self.resume_count = 1

    writer = _BareInPlaceRunWriter(tmp_path / "bare")
    assert not hasattr(writer, "_sinks")
    assert not hasattr(writer, "_sink_warned")
    assert not hasattr(writer, "_sinks_finished")
    writer.write_run(status="running", resume_count=1, sinks=[])
    writer.log_metrics({"loss": 0.75}, step=1)
    writer.write_summary(best=0.8)
    writer.write_run(status="finished")
    assert rows(tmp_path / "bare" / "metrics.jsonl") == [{"step": 1, "loss": 0.75}]
    assert run_json(tmp_path / "bare")["status"] == "finished"


def test_finish_sinks_shares_total_timeout_budget_and_preserves_two_arg_finish_compat(tmp_path):
    import time as _time

    class _BudgetAwareSink:
        name = "budget"

        def __init__(self):
            self.flush_timeout: float | None = None
            self.finish_timeout: float | None = None

        def flush(self, timeout_s: float = 5.0):
            self.flush_timeout = timeout_s
            _time.sleep(0.12)

        def finish(self, *, status: str = "finished", error: str | None = None, timeout_s: float = 5.0):
            del status, error
            self.finish_timeout = timeout_s

    class _TwoArgSink:
        name = "two_arg"

        def __init__(self):
            self.finished_with = None

        def flush(self, timeout_s: float = 5.0):
            del timeout_s

        def finish(self, *, status: str = "finished", error: str | None = None):
            self.finished_with = (status, error)

    budget_sink = _BudgetAwareSink()
    two_arg = _TwoArgSink()
    writer = RunWriter(tmp_path / "budget", sinks=[budget_sink, two_arg])
    writer._finish_sinks(status="finished", timeout_s=0.25)
    assert budget_sink.flush_timeout is not None and budget_sink.flush_timeout <= 0.25
    assert budget_sink.finish_timeout is not None and budget_sink.finish_timeout < 0.20
    assert two_arg.finished_with == ("finished", None)
