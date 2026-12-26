"""obs.viewer.cli: the ``mint-obs`` command."""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from mint_cookbook.obs.run import RunWriter
from mint_cookbook.obs.viewer import cli
from mint_cookbook.obs.viewer.cli import build_parser, main
from mint_cookbook.obs.viewer.server import ViewerServer

from .conftest import tree_state

LOCAL = "127.0.0.1"


@pytest.fixture
def temporary_directories(monkeypatch):
    """Record every temporary directory the command creates, to check that it removes them."""
    made: list[Path] = []
    real = tempfile.TemporaryDirectory

    def recording(*args, **kwargs):
        directory = real(*args, **kwargs)
        made.append(Path(directory.name))
        return directory

    monkeypatch.setattr(cli.tempfile, "TemporaryDirectory", recording)
    return made


# ===== Arguments =====


def test_the_parser_defaults_to_a_local_server(tmp_path):
    args = build_parser().parse_args(["--runs-dir", str(tmp_path)])
    assert (args.host, args.port, args.no_open, args.verbose, args.demo) == ("127.0.0.1", 8765, False, False, False)
    assert (args.export_html, args.export_perfetto, args.run, args.allow_host) == (None, None, [], [])
    assert args.runs_dir == tmp_path
    args = build_parser().parse_args(["--demo", "--port", "0", "--no-open", "--run", "a", "--run", "b",
                                      "--allow-host", "viewer.internal.test", "--export-html", "r.html"])
    assert args.demo and args.port == 0 and args.no_open and args.run == ["a", "b"]
    assert args.allow_host == ["viewer.internal.test"] and args.export_html == Path("r.html")


@pytest.mark.parametrize("argv", [[], ["--runs-dir", "a", "--demo"], ["--demo", "--port", "x"], ["--nope"],
                                  ["--demo", "--export-html"]])
def test_bad_arguments_exit_with_usage(argv, capsys):
    with pytest.raises(SystemExit) as raised:
        main(argv)
    assert raised.value.code == 2 and "usage: mint-obs" in capsys.readouterr().err


def test_help_names_every_option(capsys):
    with pytest.raises(SystemExit) as raised:
        main(["--help"])
    out = capsys.readouterr().out
    assert raised.value.code == 0 and out.startswith("usage: mint-obs")
    for option in ("--runs-dir", "--demo", "--host", "--allow-host", "--port", "--no-open", "--verbose",
                   "--export-html", "--export-perfetto", "--run"):
        assert option in out, option
    assert "read-only" in out and "only ever read" in out


# ===== Exports =====


def test_export_html_and_perfetto_from_a_runs_directory(demo_root, tmp_path, capsys):
    before = tree_state(demo_root)
    report, trace = tmp_path / "report.html", tmp_path / "run.trace.json"
    assert main(["--runs-dir", str(demo_root), "--export-html", str(report), "--export-perfetto", str(trace),
                 "--run", "demo-sync-rl"]) == 0
    out = capsys.readouterr().out
    assert f"wrote {report} ({report.stat().st_size} bytes, 1 run(s))" in out
    assert f"wrote {trace} ({trace.stat().st_size} bytes)" in out
    html = report.read_text(encoding="utf-8")
    assert '"demo-sync-rl"' in html and "demo-async-rl" not in html
    assert json.loads(trace.read_text())["traceEvents"][0]["ph"] == "M"
    assert main(["--runs-dir", str(demo_root), "--export-html", str(tmp_path / "all.html")]) == 0
    assert "2 run(s)" in capsys.readouterr().out and "demo-async-rl" in (tmp_path / "all.html").read_text()
    assert tree_state(demo_root) == before


def test_one_run_directory_can_be_given_directly(demo_root, tmp_path, capsys):
    assert main(["--runs-dir", str(demo_root / "demo-async-rl"), "--export-perfetto", str(tmp_path / "t.json"),
                 "--run", "demo-async-rl"]) == 0
    assert len(json.loads((tmp_path / "t.json").read_text())["traceEvents"]) > 100
    capsys.readouterr()


def test_demo_exports_and_removes_its_temporary_directory(tmp_path, capsys, temporary_directories):
    report, trace = tmp_path / "demo.html", tmp_path / "demo.trace.json"
    assert main(["--demo", "--export-html", str(report), "--export-perfetto", str(trace),
                 "--run", "demo-async-rl"]) == 0
    assert len(temporary_directories) == 1 and not temporary_directories[0].exists()
    assert temporary_directories[0].name.startswith("mint-obs-demo-")
    html = report.read_text(encoding="utf-8")
    assert '"status":"finished"' in html and '"status":"running"' not in html  # exported runs are complete
    assert str(temporary_directories[0]) not in html and str(temporary_directories[0]) not in capsys.readouterr().out
    assert json.loads(trace.read_text())["traceEvents"]
    assert threading.active_count() == 1 or all(thread.name != "mint-obs-demo" for thread in threading.enumerate())


@pytest.mark.parametrize(("extra", "code", "message"), [
    (["--export-perfetto", "OUT"], 2, "needs exactly one --run; runs: demo-async-rl, demo-sync-rl"),
    (["--export-perfetto", "OUT", "--run", "demo-async-rl", "--run", "demo-sync-rl"], 2, "needs exactly one --run"),
    (["--export-perfetto", "OUT", "--run", "nope"], 2, "no such run; runs: demo-async-rl, demo-sync-rl"),
    (["--export-html", "OUT", "--run", "nope"], 2, "no such run"),
    (["--export-html", "OUT", "--run", "../demo-sync-rl"], 2, "no such run"),
    (["--run", "demo-sync-rl"], 2, "--run selects what to export"),
])
def test_export_mistakes_are_reported_and_write_nothing(demo_root, tmp_path, capsys, extra, code, message):
    out = tmp_path / "out.file"
    argv = ["--runs-dir", str(demo_root), *(str(out) if item == "OUT" else item for item in extra)]
    assert main(argv) == code
    captured = capsys.readouterr()
    assert message in captured.err and captured.out == "" and not out.exists()
    assert "Traceback" not in captured.err


def test_an_export_into_the_runs_directory_is_refused(demo_root, capsys):
    before = tree_state(demo_root)
    assert main(["--runs-dir", str(demo_root), "--export-html", str(demo_root / "report.html")]) == 2
    assert "inside the runs directory" in capsys.readouterr().err and tree_state(demo_root) == before


def test_a_missing_or_empty_runs_directory(tmp_path, capsys):
    assert main(["--runs-dir", str(tmp_path / "missing"), "--export-html", str(tmp_path / "r.html")]) == 2
    assert "not a directory" in capsys.readouterr().err
    file = tmp_path / "file.txt"
    file.write_text("x")
    assert main(["--runs-dir", str(file), "--no-open"]) == 2
    assert "not a directory" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["--runs-dir", str(empty), "--export-html", str(tmp_path / "r.html")]) == 1
    assert "no run found under empty/" in capsys.readouterr().err and not (tmp_path / "r.html").exists()
    assert not (tmp_path / "missing").exists() and list(empty.iterdir()) == []


# ===== Serving =====


def fetch(url: str, path: str) -> tuple[int, bytes]:
    host, port = url.removeprefix("http://").rstrip("/").rsplit(":", 1)
    connection = http.client.HTTPConnection(host, int(port), timeout=10)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def serve_once(monkeypatch, check):
    """Replace ``serve_forever`` with: start serving in a thread, run ``check(url)``, stop."""
    opened: list[str] = []
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url) or True)
    real = ViewerServer.serve_forever

    def serve_forever(self, poll_interval=0.5):
        thread = threading.Thread(target=real, args=(self, 0.01), daemon=True)
        thread.start()
        try:
            check(self.url)
        finally:
            self.shutdown()
            thread.join(timeout=10)

    monkeypatch.setattr(ViewerServer, "serve_forever", serve_forever)
    return opened


def test_serving_a_runs_directory_opens_the_browser_at_the_local_address(demo_root, monkeypatch, capsys):
    seen: dict[str, object] = {}

    def check(url):
        seen["runs"] = json.loads(fetch(url, "/api/runs")[1])
        seen["page"] = fetch(url, "/")[0]

    before = tree_state(demo_root)
    opened = serve_once(monkeypatch, check)
    assert main(["--runs-dir", str(demo_root), "--port", "0"]) == 0
    captured = capsys.readouterr()
    assert len(opened) == 1 and opened[0].startswith(f"http://{LOCAL}:") and opened[0] in captured.out
    assert "2 run(s), read-only" in captured.out and "warning" not in captured.err
    assert [run["id"] for run in seen["runs"]["runs"]] == ["demo-async-rl", "demo-sync-rl"] and seen["page"] == 200
    assert tree_state(demo_root) == before


def test_no_open_does_not_open_a_browser_and_an_empty_directory_still_serves(tmp_path, monkeypatch, capsys):
    seen: dict[str, object] = {}
    opened = serve_once(monkeypatch, lambda url: seen.update(runs=json.loads(fetch(url, "/api/runs")[1])))
    assert main(["--runs-dir", str(tmp_path), "--port", "0", "--no-open"]) == 0
    assert opened == [] and seen["runs"]["runs"] == [] and "0 run(s)" in capsys.readouterr().out
    with RunWriter(tmp_path / "later") as writer:  # a run that appears afterwards is found without a restart
        writer.log_metrics({"loss": 1.0}, step=1)
    opened = serve_once(monkeypatch, lambda url: seen.update(runs=json.loads(fetch(url, "/api/runs")[1])))
    assert main(["--runs-dir", str(tmp_path), "--port", "0", "--no-open"]) == 0
    assert [run["id"] for run in seen["runs"]["runs"]] == ["later"]
    capsys.readouterr()


def test_the_demo_serves_a_live_run_and_cleans_up(monkeypatch, capsys, temporary_directories):
    monkeypatch.setattr(cli, "DEMO_TICK_S", 0.01)
    seen: dict[str, object] = {}

    def check(url):
        seen["first"] = {run["id"]: run["status"] for run in json.loads(fetch(url, "/api/runs")[1])["runs"]}
        ticker = next(thread for thread in threading.enumerate() if thread.name == "mint-obs-demo")
        ticker.join(timeout=30)  # the live run writes its remaining half-steps
        seen["last"] = {run["id"]: run["status"] for run in json.loads(fetch(url, "/api/runs")[1])["runs"]}
        seen["step"] = json.loads(fetch(url, "/api/snapshot?run=demo-async-rl")[1])["kpis"]["step"]

    opened = serve_once(monkeypatch, check)
    assert main(["--demo", "--port", "0", "--no-open"]) == 0
    assert opened == [] and set(seen["first"]) == {"demo-async-rl", "demo-sync-rl"}
    assert seen["first"]["demo-sync-rl"] == "finished"
    assert seen["last"] == {"demo-async-rl": "finished", "demo-sync-rl": "finished"} and seen["step"] == 8
    assert len(temporary_directories) == 1 and not temporary_directories[0].exists()
    assert all(thread.name != "mint-obs-demo" for thread in threading.enumerate())
    capsys.readouterr()


def test_a_busy_port_is_an_error_message_not_a_traceback(demo_root, capsys):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        assert main(["--runs-dir", str(demo_root), "--port", str(port), "--no-open"]) == 1
    error = capsys.readouterr().err
    assert f"cannot listen on 127.0.0.1:{port}" in error and "--port" in error and "Traceback" not in error


def test_listening_beyond_loopback_is_explicit(demo_root, monkeypatch, capsys):
    for wildcard in ("0.0.0.0", "::", "::0", "0:0:0:0:0:0:0:0"):
        assert main(["--runs-dir", str(demo_root), "--host", wildcard, "--port", "0", "--no-open"]) == 2
        assert "--allow-host" in capsys.readouterr().err, wildcard
    assert main(["--runs-dir", str(demo_root), "--host", "", "--port", "0", "--no-open"]) == 2  # not "every interface"
    assert "--host needs an address" in capsys.readouterr().err
    seen: dict[str, object] = {}

    def check(url):
        port = int(url.rstrip("/").rsplit(":", 1)[1])
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        for host in (f"viewer.internal.test:{port}", f"evil.example:{port}"):
            connection.putrequest("GET", "/api/runs", skip_host=True)
            connection.putheader("Host", host)
            connection.endheaders()
            response = connection.getresponse()
            response.read()
            seen[host.split(":")[0]] = response.status
        connection.close()

    serve_once(monkeypatch, check)
    assert main(["--runs-dir", str(demo_root), "--host", "0.0.0.0", "--port", "0", "--no-open",
                 "--allow-host", "viewer.internal.test"]) == 0
    assert seen == {"viewer.internal.test": 200, "evil.example": 403}
    assert "warning: listening on 0.0.0.0" in capsys.readouterr().err


def test_ctrl_c_stops_the_server_quietly(demo_root, monkeypatch, capsys):
    def interrupted(self, poll_interval=0.5):
        raise KeyboardInterrupt

    monkeypatch.setattr(ViewerServer, "serve_forever", interrupted)
    assert main(["--runs-dir", str(demo_root), "--port", "0", "--no-open"]) == 0
    assert "Traceback" not in capsys.readouterr().err


def test_a_killed_demo_server_still_removes_its_temporary_directory(tmp_path):
    """`kill` (SIGTERM) must not leave the demo runs behind: the server stops as it does on Ctrl+C."""
    environment = {**os.environ, "TMPDIR": str(tmp_path), "TEMP": str(tmp_path), "TMP": str(tmp_path)}
    process = subprocess.Popen([sys.executable, "-m", "mint_cookbook.obs.viewer", "--demo", "--port", "0", "--no-open"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment)
    try:
        banner = process.stdout.readline()  # printed once the runs are written and the socket is bound
        assert "2 run(s), read-only" in banner, banner + process.stderr.read()
        (directory,) = list(tmp_path.glob("mint-obs-demo-*"))
        assert (directory / "demo-async-rl" / "run.json").is_file()
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=60) == 0
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=60)
    assert list(tmp_path.glob("mint-obs-demo-*")) == []


def test_the_sigterm_handler_is_restored_after_serving(demo_root, monkeypatch, capsys):
    before = signal.getsignal(signal.SIGTERM)
    seen: dict[str, object] = {}

    def record_ready(*args, **kwargs):
        if kwargs.get("flush"):
            seen["ready"] = signal.getsignal(signal.SIGTERM)
        print(*args, **kwargs)

    monkeypatch.setattr(cli, "print", record_ready, raising=False)
    serve_once(monkeypatch, lambda url: seen.update(handler=signal.getsignal(signal.SIGTERM)))
    assert main(["--runs-dir", str(demo_root), "--port", "0", "--no-open"]) == 0
    assert seen["ready"] is cli._terminate
    assert seen["handler"] is cli._terminate and signal.getsignal(signal.SIGTERM) == before
    with pytest.raises(KeyboardInterrupt):
        cli._terminate(signal.SIGTERM, None)
    capsys.readouterr()


# ===== Entry points =====


def test_python_dash_m_is_the_same_command(demo_root, tmp_path):
    done = subprocess.run([sys.executable, "-m", "mint_cookbook.obs.viewer", "--help"], capture_output=True,
                          text=True, timeout=60, check=False)
    assert done.returncode == 0 and done.stdout.startswith("usage: mint-obs") and done.stderr == ""
    out = tmp_path / "m.trace.json"
    done = subprocess.run([sys.executable, "-m", "mint_cookbook.obs.viewer", "--runs-dir", str(demo_root),
                           "--export-perfetto", str(out), "--run", "demo-sync-rl"], capture_output=True, text=True,
                          timeout=60, check=False)
    assert done.returncode == 0 and out.is_file() and done.stdout.startswith("wrote ")
    done = subprocess.run([sys.executable, "-m", "mint_cookbook.obs.viewer"], capture_output=True, text=True,
                          timeout=60, check=False)
    assert done.returncode == 2 and "one of the arguments --runs-dir --demo is required" in done.stderr


def test_the_command_needs_nothing_beyond_the_standard_library_and_the_package():
    """Importing the command must not import the SDK, an HTTP framework or a tensor library."""
    code = ("import sys; import mint_cookbook.obs.viewer.cli; "
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in "
            "{'mind_recursive', 'torch', 'numpy', 'transformers', 'flask', 'fastapi', 'aiohttp', 'jinja2', "
            "'sqlite3'}); "
            "print(bad)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and done.stdout.strip() == "[]", done.stdout + done.stderr
