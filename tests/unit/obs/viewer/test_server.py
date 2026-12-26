"""obs.viewer.server: the JSON API, and the checks that keep a local viewer local."""

from __future__ import annotations

import http.client
import inspect
import json
import re
import subprocess
import threading
from urllib.parse import quote

import pytest

from mint_cookbook.obs.run import RunWriter
from mint_cookbook.obs.trace import chrome_trace
from mint_cookbook.obs.viewer import server as server_module
from mint_cookbook.obs.viewer.server import (
    SECURITY_HEADERS,
    BadRequestError,
    ViewerServer,
    allowed_hosts,
    api,
    is_loopback,
    is_wildcard,
    static_text,
)
from mint_cookbook.obs.viewer.store import RunStore, UnknownRunError, UnsafePathError

from .conftest import (
    HALF_AUDITS,
    HALF_ROLLOUTS,
    HOSTILE_FIELDS,
    HOSTILE_RUN,
    marker,
    payload,
    tree_state,
    write_hostile_run,
)
from .js_templates import (
    ACTS,
    drawing_problems,
    hostile_states,
    overview_clicks,
    render_states,
    shown,
    unsafe_interpolations,
)

SCRIPT = "<script>alert(1)</script>"
LOCAL = "127.0.0.1"


@pytest.fixture(scope="module")
def served(demo_root):
    server = ViewerServer(RunStore(demo_root), port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=10)


def request(server: ViewerServer, path: str, *, method: str = "GET", headers: dict | None = None,
            host: str | None = "default"):
    """One request on a fresh connection. ``host=None`` sends no Host header at all."""
    port = server.server_address[1]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.putrequest(method, path, skip_host=True)
        if host is not None:
            connection.putheader("Host", f"127.0.0.1:{port}" if host == "default" else host)
        for name, value in (headers or {}).items():
            connection.putheader(name, value)
        connection.endheaders()
        response = connection.getresponse()
        return response.status, {name.lower(): value for name, value in response.getheaders()}, response.read()
    finally:
        connection.close()


def get_json(server: ViewerServer, path: str):
    status, headers, body = request(server, path)
    assert status == 200 and headers["content-type"] == "application/json; charset=utf-8", (status, body[:200])
    return json.loads(body)


# ===== Static files =====


def test_the_page_its_style_and_its_script_are_served_from_a_fixed_table(served):
    for path, kind, landmark in (("/", "text/html", b"<title>MinT Cookbook / Viewer</title>"),
                                 ("/index.html", "text/html", b'<script src="app.js" defer></script>'),
                                 ("/style.css", "text/css", b"prefers-color-scheme: dark"),
                                 ("/app.js", "text/javascript", b'"use strict"')):
        status, headers, body = request(served, path)
        assert status == 200 and headers["content-type"] == f"{kind}; charset=utf-8" and landmark in body
        assert int(headers["content-length"]) == len(body)
    assert static_text("index.html").encode() == request(served, "/")[2]


@pytest.mark.parametrize("path", [
    "/static/app.js", "/app.js/", "/../app.js", "/..%2f..%2fetc%2fpasswd", "/%2e%2e/%2e%2e/etc/passwd", "/run.json",
    "/demo-async-rl/run.json", "/api", "/api/", "/api/nope", "/api/runs/extra", "/favicon.ico"])
def test_nothing_else_is_reachable_by_path(served, path):
    status, headers, body = request(served, path)
    assert status == 404 and json.loads(body) == {"error": "not found"}
    assert headers["content-type"].startswith("application/json")


def test_the_page_carries_no_inline_script_and_no_remote_resource():
    """The served policy forbids inline scripts; the page must not need one."""
    page, script, style = static_text("index.html"), static_text("app.js"), static_text("style.css")
    assert page.count("<script") == 1 and '<script src="app.js" defer></script>' in page
    assert "onclick" not in page and "onload" not in page and "javascript:" not in page
    for text in (page, script, style):
        assert "http://" not in text and "https://" not in text and "//cdn" not in text
        assert "@import" not in text and "url(" not in text and "@font-face" not in text
    assert "eval(" not in script and "new Function" not in script and "document.write" not in script
    assert "system-ui" in style and "ui-monospace" in style and "tabular-nums" in style


# ===== Host, origin and method checks =====


def test_a_request_for_another_host_name_is_refused(served):
    """DNS rebinding: the attacker's page reaches this server under its own host name."""
    port = served.server_address[1]
    for host in ("evil.example", f"evil.example:{port}", "127.0.0.1", f"127.0.0.1:{port + 1}",
                 f"127.0.0.1.evil.example:{port}", "", None):
        for path in ("/", "/api/runs", "/app.js"):
            status, headers, body = request(served, path, host=host)
            assert status == 403 and b"Host header" in body, (host, path)
            assert headers["content-security-policy"] == SECURITY_HEADERS["Content-Security-Policy"]
    for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"LOCALHOST:{port}", f"[::1]:{port}"):
        assert request(served, "/api/runs", host=host)[0] == 200, host


def test_cross_site_requests_are_refused(served):
    port = served.server_address[1]
    assert request(served, "/api/runs", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
    assert request(served, "/", headers={"Sec-Fetch-Site": "Cross-Site"})[0] == 403
    for value in ("same-origin", "none", "same-site"):
        assert request(served, "/api/runs", headers={"Sec-Fetch-Site": value})[0] == 200
    for origin in ("http://evil.example", f"http://evil.example:{port}", "null", f"https://{LOCAL}:{port + 1}"):
        assert request(served, "/api/runs", headers={"Origin": origin})[0] == 403, origin
    for origin in (f"http://{LOCAL}:{port}", f"http://localhost:{port}"):
        assert request(served, "/api/runs", headers={"Origin": origin})[0] == 200, origin


def test_every_answer_carries_the_security_headers(served):
    assert "script-src" not in SECURITY_HEADERS["Content-Security-Policy"]  # scripts fall under default-src 'self'
    assert SECURITY_HEADERS["Content-Security-Policy"] == (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; "
        "object-src 'none'; base-uri 'none'")
    cases = [("/", "GET", 200), ("/api/runs", "GET", 200), ("/api/snapshot?run=nope", "GET", 404),
             ("/api/snapshot", "GET", 400), ("/nowhere", "GET", 404), ("/api/runs", "POST", 405),
             ("/api/csv?run=demo-sync-rl", "GET", 200)]
    for path, method, expected in cases:
        status, headers, _ = request(served, path, method=method)
        assert status == expected, (path, method, status)
        for name, value in SECURITY_HEADERS.items():
            assert headers[name.lower()] == value, (path, name)
    assert request(served, "/", host="evil.example")[1]["x-content-type-options"] == "nosniff"
    assert SECURITY_HEADERS["Cache-Control"] == "no-store" and SECURITY_HEADERS["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
def test_only_get_and_head_are_served(served, method):
    status, headers, body = request(served, "/api/runs", method=method)
    assert status == 405 and headers["allow"] == "GET, HEAD" and body == b""
    assert "access-control-allow-origin" not in headers  # no CORS: other origins cannot read an answer


def test_head_answers_like_get_without_a_body(served):
    status, headers, body = request(served, "/api/runs", method="HEAD")
    assert status == 200 and body == b"" and int(headers["content-length"]) > 0


def test_a_very_long_request_is_refused(served):
    assert request(served, "/api/snapshot?run=" + "a" * 3000)[0] == 414


# ===== The API =====


def test_the_run_list_and_the_snapshot(served):
    listing = get_json(served, "/api/runs")
    assert [run["id"] for run in listing["runs"]] == ["demo-async-rl", "demo-sync-rl"]
    assert {run["status"] for run in listing["runs"]} == {"finished"} and listing["generated_at"] > 0
    snapshot = get_json(served, "/api/snapshot?run=demo-async-rl")
    assert snapshot["run"]["id"] == "demo-async-rl" and snapshot["kpis"]["step"] == 8
    assert {"steps", "groups", "diagnostics", "checkpoints", "evals", "metrics", "files"} <= set(snapshot)
    unchanged = get_json(served, f"/api/snapshot?run=demo-async-rl&since={quote(snapshot['version'])}")
    assert unchanged["unchanged"] is True and unchanged["version"] == snapshot["version"] and "kpis" not in unchanged
    assert "kpis" in get_json(served, "/api/snapshot?run=demo-async-rl&since=stale")


def test_rollouts_one_rollout_and_its_token_audit(served):
    bare = get_json(served, "/api/rollouts?run=demo-sync-rl")
    assert len(bare["rollouts"]) == 192 and bare["rollouts"][5]["i"] == 5
    assert all(row["audit"] == [] and row["audit_summary"] is None for row in bare["rollouts"])
    index = get_json(served, "/api/rollouts?run=demo-sync-rl&include_audit=1")
    assert len(index["rollouts"]) == 192 and index["rollouts"][5]["i"] == 5
    audited = next(row for row in index["rollouts"] if len(row["audit"]) == 2)
    row = get_json(served, f"/api/rollout?run=demo-sync-rl&i={audited['i']}")
    assert row["i"] == audited["i"] and row["rollout_id"] == audited["rollout_id"] and len(row["segments"]) == 2
    assert row["segments"][1]["prefix_break"]["shared_tokens"] < row["segments"][1]["prefix_break"]["previous_tokens"]
    audit = get_json(served, f"/api/audit?run=demo-sync-rl&i={audited['i']}")
    assert audit["i"] == audited["i"] and [segment["segment_index"] for segment in audit["segments"]] == [0, 1]
    first = audit["segments"][0]
    assert len(first["token_ids"]) == len(first["token_texts"]) == len(first["weights"]) == len(first["ratios"])
    unaudited = next(row for row in index["rollouts"] if not row["audit"])
    assert get_json(served, f"/api/audit?run=demo-sync-rl&i={unaudited['i']}")["segments"] == []


def test_the_trace_and_the_csv(served, demo_root):
    trace = get_json(served, "/api/trace?run=demo-async-rl")
    assert trace == json.loads(json.dumps(
        chrome_trace(RunStore(demo_root).records("demo-async-rl").events, repack_overlaps=False, is_async=False)
    ))
    lanes = {event["args"]["name"] for event in trace["traceEvents"] if event["name"] == "process_name"}
    assert lanes == {"step", "rollout", "trainer", "publish", "eval", "checkpoint"}
    # Download mode repacks overlaps and emits reconciled buffer counters for async (0 for sync).
    dl_async = get_json(served, "/api/trace?run=demo-async-rl&download=1")
    assert any(e.get("ph") == "C" and e.get("name") == "buffer" for e in dl_async["traceEvents"])
    dl_sync = get_json(served, "/api/trace?run=demo-sync-rl&download=1")
    assert [e for e in dl_sync["traceEvents"] if e.get("ph") == "C"] == []
    status, headers, body = request(served, "/api/csv?run=demo-sync-rl")
    assert status == 200 and headers["content-type"] == "text/csv; charset=utf-8"
    lines = body.decode().splitlines()
    assert lines[0].startswith("step,actor/grad_norm,") and "rollout_corr/kl" in lines[0] and len(lines) == 1 + 9


@pytest.mark.parametrize(("query", "status"), [
    ("/api/snapshot", 400), ("/api/snapshot?run=", 400), ("/api/snapshot?run=..", 400),
    ("/api/snapshot?run=../demo-sync-rl", 400), ("/api/snapshot?run=demo-sync-rl/../demo-async-rl", 400),
    ("/api/snapshot?run=%2Fetc", 400), ("/api/snapshot?run=a%00b", 400), ("/api/snapshot?run=a%5Cb", 400),
    ("/api/rollouts?run=%2e%2e%2f%2e%2e", 400), ("/api/snapshot?run=nope", 404),
    ("/api/snapshot?run=demo-sync-rl/metrics.jsonl", 404), ("/api/trace?run=demo", 404),
    ("/api/rollout?run=demo-sync-rl", 400), ("/api/rollout?run=demo-sync-rl&i=abc", 400),
    ("/api/rollout?run=demo-sync-rl&i=1e3", 400), ("/api/rollout?run=demo-sync-rl&i=99999", 404),
    ("/api/rollout?run=demo-sync-rl&i=-1", 404), ("/api/audit?run=demo-sync-rl&i=", 400),
    ("/api/audit?run=..&i=0", 400)])
def test_bad_requests_get_a_plain_error_and_reveal_no_path(served, demo_root, query, status):
    got, headers, body = request(served, query)
    assert got == status and headers["content-type"].startswith("application/json")
    message = json.loads(body)["error"]
    assert str(demo_root) not in message and "Traceback" not in message and "<" not in message


def test_api_raises_typed_errors(demo_root):
    store = RunStore(demo_root)
    with pytest.raises(BadRequestError):
        api(store, "snapshot", {})
    with pytest.raises(BadRequestError):
        api(store, "rollout", {"run": "demo-sync-rl", "i": "x"})
    with pytest.raises(BadRequestError):
        api(store, "nope", {"run": "demo-sync-rl"})
    with pytest.raises(UnsafePathError):
        api(store, "rollouts", {"run": "../x"})
    with pytest.raises(UnknownRunError):
        api(store, "csv", {"run": "nope"})
    with pytest.raises(UnknownRunError):
        api(store, "rollout", {"run": "demo-sync-rl", "i": "100000"})
    assert isinstance(api(store, "csv", {"run": "demo-sync-rl"}), str)


def test_an_unreadable_run_is_a_500_without_details(served, monkeypatch):
    def broken(records, now=None):
        raise RuntimeError(f"secret detail about {records.run_id}")

    monkeypatch.setattr(server_module, "build_snapshot", broken)
    status, headers, body = request(served, "/api/snapshot?run=demo-sync-rl")
    assert status == 500 and json.loads(body) == {"error": "the run could not be read"}
    assert headers["x-content-type-options"] == "nosniff"
    assert request(served, "/api/runs")[0] == 200  # the server is still up


def test_serving_never_writes_to_the_runs_directory(served, demo_root):
    before = tree_state(demo_root)
    for path in ("/", "/api/runs", "/api/snapshot?run=demo-async-rl", "/api/rollouts?run=demo-async-rl",
                 "/api/rollout?run=demo-async-rl&i=0", "/api/audit?run=demo-async-rl&i=0",
                 "/api/trace?run=demo-async-rl", "/api/csv?run=demo-async-rl"):
        assert request(served, path)[0] == 200
    assert request(served, "/api/runs", method="POST")[0] == 405
    assert tree_state(demo_root) == before
    source = inspect.getsource(server_module)
    for forbidden in ("write_text", "write_bytes", '"w"', '"a"', "mkdir", "unlink", "os.remove", "shutil"):
        assert forbidden not in source, forbidden


# ===== Hostile content =====


def test_markup_in_a_run_is_only_ever_sent_as_json(tmp_path):
    """Run ids, tags, prompts and token texts are data: they reach the browser as JSON with `nosniff`, and
    the page inserts them through its escaping helper."""
    hostile = f'{SCRIPT}"><img src=x onerror=alert(1)>'
    run = tmp_path / "<b>run</b>"
    writer = RunWriter(run)
    writer.write_run(model=hostile, tags=[hostile], config={"note": hostile})
    writer.log_metrics({hostile: 1.0, "loss": 2.0}, step=1)
    writer.log_rollout({"step": 1, "rollout_id": hostile, "task_id": hostile, "reward": 1.0, "tags": {"k": hostile},
                        "outcome": {"status": "verdict", "detail": hostile},
                        "segments": [{"index": 0, "turns": [{"turn": 0, "response_text": hostile}]}]})
    writer.log_token_audit({"step": 1, "rollout_id": hostile, "segment_index": 0, "token_ids": [1],
                            "token_texts": [hostile]})
    writer.log_checkpoint({"step": 1, "path": f"mint://x/{hostile}"})
    server = ViewerServer(RunStore(tmp_path), port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        run_id = quote("<b>run</b>")
        for path in ("/api/runs", f"/api/snapshot?run={run_id}", f"/api/rollouts?run={run_id}",
                     f"/api/rollout?run={run_id}&i=0", f"/api/audit?run={run_id}&i=0", f"/api/csv?run={run_id}"):
            status, headers, body = request(server, path)
            assert status == 200 and headers["x-content-type-options"] == "nosniff", path
            assert headers["content-type"].split(";")[0] in ("application/json", "text/csv"), path
        assert SCRIPT.encode() not in request(server, "/")[2]  # the page itself never contains run data
        assert get_json(server, f"/api/rollout?run={run_id}&i=0")["rollout_id"] == hostile  # data, intact
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


ESC = 'const esc = (v) => String(v ?? "").replace(/[&<>"\'`]/g, (c) => `&#${c.charCodeAt(0)};`);'
NUM = """  const isNum = (v) => typeof v === "number" && Number.isFinite(v);
  function num(v, digits = 3) {
    if (!isNum(v)) return "\\u2013";
    if (Number.isInteger(v)) return v.toLocaleString("en-US");
    const a = Math.abs(v);
    if (a >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 1 });
    if (a !== 0 && a < 0.001) return v.toExponential(2);
    return String(Number(v.toPrecision(digits + (a >= 1 ? Math.floor(Math.log10(a)) : 0))));
  }
"""
# The interpolations the review found unescaped, as they were written then.
REPORTED = (
    "const f = (turn) => `<span>turn ${turn.turn}</span>`;",
    'const f = (key, seg, turn) => { node.innerHTML = `<details data-k="${key}:s${seg.index}:t${turn.turn}">`; };',
    'const f = (light, seg) => `<button data-i="${light.i}" data-seg="${seg.index}">Token audit</button>`;',
    'const f = (seg, n) => `Segment ${seg.index + 1}/${n} ${seg.policy_versions.map((v) => `v${v}`).join(", ")}`;',
    'const f = (row) => `MIS band [${row.mask_low ?? "0"}, ${row.mask_high ?? "x"}]`;',
    "const f = (versions) => versions.map((v) => `<span>policy v${v}</span>`).join(\"\");",
    'const f = (row) => `segment ${row.segment_index + 1}/${row.num_segments ?? "?"}`;',
    "const f = (cells) => `<table>${cells.map(([k, v]) => `<tr><td>${k}</td><td>${esc(v)}</td></tr>`)"
    '.join("")}</table>`;',
)
# Other ways for a run value to reach the page without `esc`: each must be reported too.
PLANTED = (
    "function f(row) { node.innerHTML = row.text; }",
    "function f(row) { const label = row.name; return `<b>${label}</b>`; }",
    'function f(row) { let out = ""; out ??= row.name; return `<b>${out}</b>`; }',
    'function f(row) { const parts = []; parts.push(row.name); return `${parts.join("")}`; }',
    'function f(row) { const parts = []; parts[0] = row.name; return `${parts.join("")}`; }',
    "const f = (v) => `${String(v)}`;",
    "const f = (v) => `${v || \"none\"}`;",
    "const show = (v) => v; const f = (v) => `${show(v)}`;",
    "const f = (x) => html`<b>${x}</b>`;",  # a tag other than `txt` could do anything
    "const f = (a) => { const key = txt`${a}`; node.innerHTML = `<i>${key}</i>`; };",  # plain text is not HTML
    "const esc = (v) => v; const g = (esc) => `${esc(1)}`;",  # the helper, shadowed
)
ACCEPTED = (
    "const f = (v) => `${esc(v.a)} ${num(v.b)} ${v.c - 1} ${v.d === 2} ${v.e.toFixed(1)} ${Math.round(v.f)}`;",
    'const f = (rows) => `<ul>${rows.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>`;',
    'function f(v) { const cls = v.ok ? "ok" : "bad"; '
    'return `<i class="${cls}">${v.n > 1 ? `${esc(v.n)} rows` : ""}</i>`; }',
    'function f(v) { const parts = []; parts.push(`<i>${esc(v)}</i>`); node.innerHTML = parts.join(""); }',
    "const f = (a) => { node.textContent = txt`step ${a}`; };",
    "const pill = (v) => `<i>${esc(v)}</i>`; const f = (v) => `${pill(v)}`;",
)


def test_every_interpolation_in_the_script_is_escaped_or_cannot_carry_markup():
    """The whole of ``app.js``, statically: no ``${...}`` and no ``innerHTML`` takes a run value as it is.

    ``unsafe_interpolations`` fails closed (see ``js_templates``): a new template that inserts a value
    without ``esc`` or a number formatter fails this test, wherever it is written."""
    script = static_text("app.js")
    assert script.count(ESC) == 1 and script.count(NUM) == 1  # the two helpers the check trusts by name
    assert script.count("const txt = (strings, ...values) =>") == 1
    assert unsafe_interpolations(script) == []
    assert script.count("${") > 400 and script.count(".innerHTML = ") >= 8  # it did look at the real page
    for sink in ("outerHTML", "insertAdjacentHTML", "document.write", "createContextualFragment", "DOMParser",
                 "srcdoc", "eval(", "new Function", "setAttribute(\"on", "javascript:"):
        assert sink not in script, sink


def test_the_overview_is_wired_by_delegated_actions_and_never_trusts_its_storage():
    """No inline handler: each button of the Overview names an action, and each action has one handler in the
    table the single click listener reads. ``localStorage`` (the theme, the pins) is only touched inside a
    ``try``: a report opened from a file may have none."""
    script, style = static_text("app.js"), static_text("style.css")
    assert re.findall(r'\["([a-z]+)", "[A-Za-z ]+"\]', script[script.index("const TABS = "):][:200]) == [
        "overview", "trajectories", "audit", "timeline"]
    for act in ACTS:
        assert f'data-act="{act}"' in script and re.search(rf"\n    {act}\(", script), act
    assert script.count("addEventListener(\"click\"") == 2 and "onclick" not in script and ".onclick" not in script
    uses = [found.start() for found in re.finditer(r"localStorage\.", script)]
    assert len(uses) == 6
    for at in uses:
        assert script.rfind("try {", 0, at) > script.rfind("} catch", 0, at), script[at - 80:at + 40]
    assert '<details class="explorer" data-k="explorer"${S.explorer ? " open" : ""}>' in script  # closed by default
    assert "explorer: false" in script and "S.explorer ? explorerBody(snap) : \"\"" in script
    for used in ("ovbar", "lockbox", "diag-ok", "cards", "card", "panels", "panel", "phead", "pempty", "pline",
                 "pdot", "pval", "pfill", "pref", "cross", "explorer", "pin", "resume"):
        assert f'class="{used}' in script and re.search(rf"\.{used}\b", style), used
    assert all(f".c{tone} " in style for tone in range(9))  # the nine series colours are classes


@pytest.mark.parametrize("source", REPORTED + PLANTED)
def test_the_static_check_reports_a_value_inserted_as_it_is(source):
    assert unsafe_interpolations(source), source


@pytest.mark.parametrize("source", ACCEPTED)
def test_the_static_check_accepts_escaped_values_numbers_and_fragments_built_from_them(source):
    assert unsafe_interpolations(source) == []


@pytest.mark.parametrize("escaped", [
    "<span>turn ${esc(turn.turn)}</span>", 'data-seg="${esc(seg.index)}"', "`v${esc(v)}`).join(\", \")",
    '${esc(row.mask_low ?? "0")}', '${esc(row.mask_high ?? "\\u221e")}', "policy v${esc(v)}</span>",
    '${esc(row.num_segments ?? "?")}', '<td class="k">${esc(k)}</td>',
])
def test_taking_one_escape_out_of_the_script_is_reported(escaped):
    """The fixes for the reported fields, each undone in turn: the check sees every one of them."""
    script = static_text("app.js")
    assert script.count(escaped) == 1, escaped
    undone = script.replace(escaped, escaped.replace("${esc(", "${(", 1))
    assert undone != script and unsafe_interpolations(undone)


def test_a_hostile_or_half_written_run_is_served_as_data_and_drawn_as_text(tmp_path):
    """Markup in every field the page draws, numbers included (``turn``, a segment's ``index``,
    ``policy_versions``, ``mask_low`` / ``mask_high``, ``version_spans``, ``num_segments``), next to rows
    with missing or misshapen fields. Every route answers 200 with the data intact, and the page, run on
    those answers, shows the payloads as text: no element, no attribute, no exception. The Overview is
    drawn with the names the run chose (a metric, an evaluation split, a checkpoint kind), every kind of
    button on it is pressed, and its metric search is typed into."""
    write_hostile_run(tmp_path)
    server = ViewerServer(RunStore(tmp_path), port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        run = {"run": HOSTILE_RUN}
        bundle = {route: {HOSTILE_RUN: get_json(server, f"/api/{route}?run={HOSTILE_RUN}")}
                  for route in ("snapshot", "trace")}
        bundle["rollouts"] = {HOSTILE_RUN: get_json(server, f"/api/rollouts?run={HOSTILE_RUN}&include_audit=1")}
        index = bundle["rollouts"][HOSTILE_RUN]["rollouts"]
        assert len(index) == 2 + len(HALF_ROLLOUTS) + len(HALF_AUDITS)
        for route in ("rollout", "audit"):  # every row, the half-written ones too: none is a 500
            bundle[route] = {HOSTILE_RUN: {str(row["i"]): get_json(
                server, f"/api/{route}?run={HOSTILE_RUN}&i={row['i']}") for row in index}}
        status, headers, _ = request(server, f"/api/csv?run={HOSTILE_RUN}")
        assert status == 200 and headers["content-type"].startswith("text/csv")
        bundle["runs"] = get_json(server, "/api/runs")
        script = request(server, "/app.js")[2].decode()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
    assert api(RunStore(tmp_path), "rollout", {**run, "i": "0"}) == bundle["rollout"][HOSTILE_RUN]["0"]
    segment = bundle["rollout"][HOSTILE_RUN]["0"]["segments"][0]  # data, intact: the page is what escapes it
    assert segment["index"] == payload("seg.index") and segment["turns"][0]["turn"] == payload("turn.turn")
    assert segment["policy_versions"][0] == payload("policy_versions")
    audit = bundle["audit"][HOSTILE_RUN]["0"]["segments"][0]
    assert (audit["mask_low"], audit["num_segments"]) == (payload("mask_low"), payload("num_segments"))
    assert audit["version_spans"][0]["policy_version"] == payload("version_spans")
    assert [row["audit"] for row in index[-len(HALF_AUDITS):]] == [[0]] * len(HALF_AUDITS)

    overview, drawer = f"#tab=overview&run={HOSTILE_RUN}", f"#tab=overview&run={HOSTILE_RUN}&explorer=1"
    stored = [payload("metric"), payload("pinned")]  # pinned on an earlier visit: one it logs, one it does not
    drawn = render_states(script, bundle, hostile_states(index, HOSTILE_RUN), tmp_path / "node",
                          clicks=overview_clicks(HOSTILE_RUN), typed=[(drawer, "eval_"), (drawer, payload("typed"))],
                          storage={"mint-obs-pins": json.dumps(stored)})
    if drawn is None:  # no Node on this machine: the static check above is what holds
        return
    assert drawing_problems(drawn) == []
    text = shown(drawn)
    assert [field for field in HOSTILE_FIELDS if marker(field) not in text] == []  # each one was really drawn
    front = shown(drawn, overview)  # the split in the eval panel and its card, the kind among the checkpoints
    assert all(marker(field) in front for field in ("split", "kind", "checkpoint", "metric", "pinned"))
    assert "Pinned metrics" in front and "not logged by this run" in front
    assert drawn["out"][overview]["page"].count('<section class="panel">') == 6
    assert marker("metric") in shown(drawn, drawer) and marker("split") in shown(drawn, f"{drawer} type eval_")
    assert marker("typed") in shown(drawn, f"{drawer} type {payload('typed')}")  # what was typed, shown as typed
    pressed = {state.split(" click ")[1].split()[0] for state in drawn["out"] if " click " in state}
    assert pressed == set(ACTS)  # a finding's jump, a step chip, a metric link, a panel, EMA, the lock's buttons, a pin
    jumps = [drawn["out"][state]["hash"] for state in drawn["out"] if " click drill " in state]
    assert len(jumps) >= 3 and all(re.match(r"#tab=(trajectories|audit|timeline)&", jump) for jump in jumps)
    pins = json.loads(drawn["storage"]["mint-obs-pins"])  # the clicks pinned and unpinned, and it was kept
    assert pins != stored and set(pins) <= {*bundle["snapshot"][HOSTILE_RUN]["metrics"]["series"], *stored}
    trajectory = shown(drawn, f"#tab=trajectories&run={HOSTILE_RUN}&i=0")
    assert all(marker(field) in trajectory for field in ("turn.turn", "seg.index", "policy_versions"))
    band = shown(drawn, f"#tab=audit&run={HOSTILE_RUN}&i=0&seg=0&mode=ratio")
    assert all(marker(field) in band for field in ("mask_low", "mask_high", "num_segments"))
    assert marker("version_spans") in shown(drawn, f"#tab=audit&run={HOSTILE_RUN}&i=0&seg=0&mode=version")
    for row in index[2:]:  # a half-written row still gets a page of its own
        assert "traj" in drawn["out"][f"#tab=trajectories&run={HOSTILE_RUN}&i={row['i']}"]["page"]


# ===== Addresses =====


def test_allowed_hosts_are_the_loopback_names_the_bound_address_and_what_was_asked_for():
    assert allowed_hosts("127.0.0.1", 8765) == {"127.0.0.1:8765", "localhost:8765", "[::1]:8765"}
    assert allowed_hosts("::1", 8080) == {"127.0.0.1:8080", "localhost:8080", "[::1]:8080"}
    assert "box.internal.test:9000" in allowed_hosts("box.internal.test", 9000)
    assert "[fd00::1]:9000" in allowed_hosts("fd00::1", 9000)
    wildcard = allowed_hosts("0.0.0.0", 9000, ("Viewer.Internal.Test",))
    assert "0.0.0.0:9000" not in wildcard and "viewer.internal.test:9000" in wildcard
    assert [is_loopback(host) for host in ("127.0.0.1", "localhost", "::1", "[::1]", "LocalHost")] == [True] * 5
    assert [is_loopback(host) for host in ("0.0.0.0", "::", "box.internal.test", "fd00::1")] == [False] * 4


WILDCARDS = ("0.0.0.0", "::", "[::]", "::0", "0::", "0:0:0:0:0:0:0:0", "[0:0:0:0:0:0:0:0]", "0000::0000",
             "::ffff:0.0.0.0", "::ffff:0:0")


def test_every_spelling_of_the_unspecified_address_is_a_wildcard():
    assert [host for host in WILDCARDS if not is_wildcard(host)] == []
    assert [host for host in ("127.0.0.1", "::1", "localhost", "box.internal.test", "fd00::1", "::2", "")
            if is_wildcard(host)] == []
    for host in WILDCARDS:  # and none of them becomes a name the server answers for
        assert allowed_hosts(host, 9000) == {"127.0.0.1:9000", "localhost:9000", "[::1]:9000"}, host


def test_on_port_80_the_host_and_origin_a_browser_sends_have_no_port(served):
    """A browser leaves the default port out: ``Host: localhost`` and ``Origin: http://localhost``."""
    assert allowed_hosts("127.0.0.1", 80) == {"127.0.0.1:80", "localhost:80", "[::1]:80", "127.0.0.1", "localhost",
                                              "[::1]"}
    assert "viewer.internal.test" in allowed_hosts("0.0.0.0", 80, ("Viewer.Internal.Test",))
    assert "127.0.0.1" not in allowed_hosts("127.0.0.1", 8080) and "localhost" not in allowed_hosts("::1", 443)
    port = served.server_address[1]
    assert request(served, "/api/runs", host=LOCAL)[0] == 403  # on any other port the port is required
    real = served.hosts
    served.hosts = allowed_hosts(LOCAL, 80)  # the same server, answering as if it had been started on port 80
    try:
        for host in (LOCAL, "localhost", "LocalHost", "[::1]", f"{LOCAL}:80", "localhost:80"):
            assert request(served, "/api/runs", host=host)[0] == 200, host
            assert request(served, "/", host=host, headers={"Origin": f"http://{host}"})[0] == 200, host
        for host in ("evil.example", f"{LOCAL}:{port}", f"{LOCAL}:8080", f"{LOCAL}.evil.example", "", None):
            assert request(served, "/api/runs", host=host)[0] == 403, host
        for origin in ("http://evil.example", f"http://{LOCAL}:8080", "null"):
            assert request(served, "/api/runs", host=LOCAL, headers={"Origin": origin})[0] == 403, origin
    finally:
        served.hosts = real


def test_the_default_address_is_loopback_and_a_wildcard_needs_an_explicit_host_name(demo_root):
    assert (server_module.DEFAULT_HOST, server_module.DEFAULT_PORT) == ("127.0.0.1", 8765)
    assert inspect.signature(ViewerServer).parameters["host"].default == "127.0.0.1"
    store = RunStore(demo_root)
    for host in WILDCARDS:
        with pytest.raises(ValueError, match="--allow-host"):
            ViewerServer(store, host, 0)
    for host in ("0", "0.0"):  # the resolver reads these as 0.0.0.0: refused by what the socket really bound
        with pytest.raises((ValueError, OSError)):
            ViewerServer(store, host, 0)
    for host in ("", " ", "[]"):  # the socket API reads an empty host as every interface
        with pytest.raises(ValueError, match="--host needs an address"):
            ViewerServer(store, host, 0)
        with pytest.raises(ValueError, match="--host needs an address"):
            ViewerServer(store, host, 0, allow_hosts=("viewer.internal.test",))
    with ViewerServer(store, "0.0.0.0", 0, allow_hosts=("viewer.internal.test",)) as server:
        port = server.server_address[1]
        assert f"viewer.internal.test:{port}" in server.hosts and f"127.0.0.1:{port}" in server.hosts
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            assert request(server, "/api/runs", host=f"viewer.internal.test:{port}")[0] == 200
            assert request(server, "/api/runs", host=f"0.0.0.0:{port}")[0] == 403
            assert request(server, "/api/runs", host=f"other.internal.test:{port}")[0] == 403
        finally:
            server.shutdown()
            thread.join(timeout=10)
    with ViewerServer(store, port=0) as local:
        assert local.url == f"http://{LOCAL}:{local.server_address[1]}/"


LIVE_DOM_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const [appPath, stagesPath] = process.argv.slice(2);
const stages = JSON.parse(fs.readFileSync(stagesPath, "utf8"));
let stageIndex = 0;

// Minimal tree DOM implementing innerHTML parsing, querySelector/All, contains, focus, scroll and details.open.
const VOID = new Set([
  "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
]);
const decode = (s) => s.replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)));
class El {
  constructor(tag, attrs = {}) {
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.dataset = {};
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this.style = {};
    this.hidden = false;
    this.open = false;
    this.checked = false;
    this.disabled = false;
    this.value = "";
    this.scrollTop = 0;
    this.scrollLeft = 0;
    this.scrollWidth = 200;
    this.selectionStart = 0;
    this.selectionEnd = 0;
    this.scrollIntoViewCalls = 0;
    for (const [k, v] of Object.entries(attrs)) this.setAttribute(k, v);
  }
  get id() { return this.attrs.id || ""; }
  set id(v) { this.attrs.id = String(v); }
  get className() { return this.attrs.class || ""; }
  set className(v) { this.attrs.class = String(v); }
  setAttribute(name, value) {
    const val = value === "" ? "" : String(value);
    this.attrs[name] = val;
    if (name.startsWith("data-")) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = val;
    }
    if (name === "open") this.open = true;
    if (name === "checked") this.checked = true;
    if (name === "disabled") this.disabled = true;
    if (name === "value") this.value = val;
    if (name === "hidden") this.hidden = true;
  }
  getAttribute(name) { return Object.hasOwn(this.attrs, name) ? this.attrs[name] : null; }
  get scrollHeight() {
    if (this.className.split(/\s+/).includes("tokens")) return Math.max(800, this.children.length * 100);
    return this.children.length * 44;
  }
  append(child) { child.parentNode = this; this.children.push(child); }
  insertBefore(child, ref) {
    child.parentNode = this;
    const at = ref ? this.children.indexOf(ref) : -1;
    if (at >= 0) this.children.splice(at, 0, child);
    else this.children.push(child);
  }
  contains(node) {
    for (let cur = node; cur; cur = cur.parentNode) if (cur === this) return true;
    return false;
  }
  get textContent() {
    return this._text + this.children.map((c) => c.textContent).join("");
  }
  set textContent(v) { this.children = []; this._text = String(v); }
  get innerHTML() {
    return this.children.map((c) => c.outerHTML).join("") || this._text;
  }
  get outerHTML() {
    const t = this.tagName.toLowerCase();
    const a = Object.entries(this.attrs).map(([k, v]) => v === "" ? ` ${k}` : ` ${k}="${v}"`).join("");
    if (VOID.has(t)) return `<${t}${a} />`;
    return `<${t}${a}>${this.innerHTML}</${t}>`;
  }
  set innerHTML(html) {
    this.children = [];
    this._text = "";
    const stack = [this];
    const re = /<\/([a-zA-Z0-9-]+)>|<([a-zA-Z0-9-]+)([^>]*?)(\/)?>|([^<]+)/g;
    let m;
    while ((m = re.exec(String(html))) !== null) {
      if (m[1]) {
        if (stack.length > 1) {
          const closed = stack.pop();
          if (closed.tagName === "SELECT") {
            const sel = closed.children.find((c) => Object.hasOwn(c.attrs, "selected")) || closed.children[0];
            if (sel) closed.value = sel.value;
          }
        }
      } else if (m[2]) {
        const tag = m[2].toLowerCase(), rawAttrs = m[3] || "", selfClose = Boolean(m[4]) || VOID.has(tag);
        const attrs = {};
        for (const am of rawAttrs.matchAll(/([a-zA-Z0-9_:-]+)(?:="([^"]*)")?/g)) {
          attrs[am[1]] = am[2] !== undefined ? decode(am[2]) : "";
        }
        const el = new El(tag, attrs);
        stack[stack.length - 1].append(el);
        if (!selfClose) stack.push(el);
      } else if (m[5]) {
        stack[stack.length - 1]._text += decode(m[5]);
      }
    }
    if (this.tagName === "SELECT") {
      const sel = this.children.find((c) => Object.hasOwn(c.attrs, "selected")) || this.children[0];
      if (sel) this.value = sel.value;
    }
  }
  matches(selector) {
    const sel = selector.trim();
    if (sel.includes(",")) return sel.split(",").some((s) => this.matches(s));
    const parts = sel.split(/\s+/);
    if (parts.length > 1) {
      if (!this.matches(parts[parts.length - 1])) return false;
      let ancestor = this.parentNode;
      for (let i = parts.length - 2; i >= 0; i -= 1) {
        while (ancestor && !ancestor.matches(parts[i])) ancestor = ancestor.parentNode;
        if (!ancestor) return false;
        ancestor = ancestor.parentNode;
      }
      return true;
    }
    let rem = sel;
    const tagM = rem.match(/^([a-zA-Z0-9-]+)/);
    if (tagM) { if (this.tagName !== tagM[1].toUpperCase()) return false; rem = rem.slice(tagM[0].length); }
    for (const idM of rem.matchAll(/#([a-zA-Z0-9_-]+)/g)) if (this.id !== idM[1]) return false;
    for (const clsM of rem.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
      if (!this.className.split(/\s+/).includes(clsM[1])) return false;
    }
    for (const attrM of rem.matchAll(/\[([a-zA-Z0-9_-]+)(?:=['"]([^'"]*)['"])?\]/g)) {
      if (!Object.hasOwn(this.attrs, attrM[1])) return false;
      if (attrM[2] !== undefined && this.attrs[attrM[1]] !== attrM[2]) return false;
    }
    return true;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (n) => { for (const c of n.children) { if (c.matches(selector)) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  closest(selector) {
    for (let cur = this; cur; cur = cur.parentNode) if (cur.matches(selector)) return cur;
    return null;
  }
  focus() { document.activeElement = this; }
  blur() { if (document.activeElement === this) document.activeElement = null; }
  setSelectionRange(a, b) { this.selectionStart = a; this.selectionEnd = b; }
  setSelectionRange(a, b) { this.selectionStart = a; this.selectionEnd = b; }
  scrollIntoView() { this.scrollIntoViewCalls += 1; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 460, height: 200 }; }
}

const topIds = [
  "run", "compare", "compare-label", "compare-list", "tabs", "auto", "refresh",
  "fresh", "theme", "alert", "page", "foot", "tip", "toast",
];
const topNodes = Object.fromEntries(topIds.map((id) => [id, new El(id === "run" ? "select" : "div", { id })]));
topNodes.auto.setAttribute("data-act", "auto");
topNodes.auto.setAttribute("data-act", "auto");
const listeners = { document: {}, window: {} };
let intervalFn = null;
let selectionState = { isCollapsed: true, text: "" };
const fetchCalls = [];

const document = {
  readyState: "complete", hidden: false, activeElement: null,
  documentElement: { dataset: {} }, body: new El("body"),
  getElementById(id) {
    if (topNodes[id]) return topNodes[id];
    return topNodes.page.querySelector(`#${id}`);
  },
  querySelector(sel) { return topNodes.page.querySelector(sel); },
  querySelectorAll(sel) { return topNodes.page.querySelectorAll(sel); },
  addEventListener(type, fn) { (listeners.document[type] ||= []).push(fn); },
  createElement(tag) { return new El(tag); },
};
const location = { search: "", hash: "#tab=trajectories&run=live-run" };
const window = {
  innerWidth: 1400, innerHeight: 900, scrollX: 0, scrollY: 0,
  scrollTo(x, y) { window.scrollX = x; window.scrollY = y; },
  getSelection() { return { isCollapsed: selectionState.isCollapsed, toString: () => selectionState.text }; },
  addEventListener(type, fn) { (listeners.window[type] ||= []).push(fn); },
};
async function fetchStub(url) {
  const u = new URL(url, "http://viewer.example");
  const route = u.pathname.replace(/^\/api\//, "");
  const stage = stages[stageIndex];
  fetchCalls.push({ stage: stageIndex, route, query: u.search });
  let payload;
  if (route === "runs") payload = stage.runs;
  else {
    const runId = u.searchParams.get("run");
    if (route === "snapshot") {
      const snap = stage.snapshot[runId];
      payload = u.searchParams.get("since") === snap.version ? { unchanged: true, version: snap.version } : snap;
    } else if (route === "rollouts") payload = stage.rollouts[runId];
    else if (route === "rollout") payload = stage.rollout[runId][u.searchParams.get("i")];
    else if (route === "audit") payload = stage.audit[runId][u.searchParams.get("i")];
    else if (route === "trace") payload = stage.trace[runId];
    else throw new Error("unexpected route: " + route);
  }
  return { ok: true, status: 200, json: async () => payload, text: async () => String(payload) };
}
const sandbox = {
  document, window, location, fetch: fetchStub,
  history: { replaceState(_s, _t, url) { location.hash = String(url); } },
  localStorage: { getItem() { return null; }, setItem() {} },
  setInterval(fn) { intervalFn = fn; }, setTimeout() {}, clearTimeout() {},
  URLSearchParams, console, navigator: {}, URL, Blob: function () {},
};
vm.createContext(sandbox);
const errors = [];
process.on("unhandledRejection", (e) => errors.push(String((e && e.stack) || e)));
const settle = async () => { for (let i = 0; i < 40; i += 1) await new Promise((r) => setImmediate(r)); };
const fire = async (target, type, extra = {}) => {
  for (const fn of listeners.document[type] || []) fn({ target, preventDefault() {}, ...extra });
  await settle();
};
const tickRefresh = async (ticks = 5) => {
  for (let i = 0; i < ticks; i += 1) intervalFn();
  await settle();
};
const assert = (cond, msg) => { if (!cond) throw new Error("ASSERT FAILED: " + msg); };

(async () => {
  vm.runInContext(fs.readFileSync(appPath, "utf8"), sandbox, { filename: "app.js" });
  await settle();

  // 1. Trajectories reading state: step 1 rollout i=1 loaded, <details> opened, scrolled down, step select focused.
  assert(location.hash.includes("i=1"), "initial selection should pin rollout i=1: " + location.hash);
  const articleBefore = topNodes.page.querySelector("article.traj");
  const thinkBefore = topNodes.page.querySelector("details.think");
  assert(articleBefore && thinkBefore, "trajectory detail and think fold must render");
  thinkBefore.open = true;
  await fire(thinkBefore, "toggle");
  const stepSelectBefore = topNodes.page.querySelector('[data-f="step"]');
  const allStepsOptBefore = stepSelectBefore.children[0];
  stepSelectBefore.focus();
  const tlist = topNodes.page.querySelector('[data-scroll="tlist"]');
  tlist.scrollTop = 120;
  const tlistHeightBefore = tlist.scrollHeight;
  window.scrollY = 450;
  const scrollCallsBefore = topNodes.page.querySelectorAll(".trow").reduce((n, el) => n + el.scrollIntoViewCalls, 0);

  // Background auto-refresh brings steps 2 and 3 (stage 1) while stepSelect holds focus.
  stageIndex = 1;
  await tickRefresh(5);
  assert(location.hash.includes("i=1"), "auto-refresh must keep step 1 rollout i=1 pinned: " + location.hash);
  const articleAfter = topNodes.page.querySelector("article.traj");
  const thinkAfter = topNodes.page.querySelector("details.think");
  assert(articleAfter === articleBefore, "detail <article> DOM node must not be recreated on auto-refresh");
  assert(thinkAfter === thinkBefore && thinkAfter.open === true, "<details> node identity and open state must hold");
  const expectedScroll = 120 + (tlist.scrollHeight - tlistHeightBefore);
  assert(tlist.scrollHeight > tlistHeightBefore && tlist.scrollTop === expectedScroll && window.scrollY === 450,
    `scroll must compensate prepended rows: tlist=${tlist.scrollTop} expected=${expectedScroll} win=${window.scrollY}`);
  const scrollCallsAfter = topNodes.page.querySelectorAll(".trow").reduce((n, el) => n + el.scrollIntoViewCalls, 0);
  assert(scrollCallsAfter === 0 && scrollCallsBefore >= 0, "auto-refresh must not call scrollIntoView on list rows");
  assert(document.activeElement === stepSelectBefore && stepSelectBefore.children[0] === allStepsOptBefore,
    "focused step <select> must append new options in place without rebuilding existing options");
  const stepOptions = stepSelectBefore.children.map((o) => o.value);
  assert(stepOptions.includes("2") && stepOptions.includes("3") && stepSelectBefore.value === "",
    "focused step filter options must include new steps and keep selection: " + stepOptions);
  assert(topNodes.page.querySelector('[data-part="t-count"]').textContent === "6 of 6", "count must update in place");
  stepSelectBefore.blur();

  // 2. Token Audit reading state: step 1 audited rollout i=0 pinned across step 4 arrival while picker holds focus.
  location.hash = "#tab=audit&run=live-run&i=0";
  for (const fn of listeners.window.hashchange || []) fn();
  await settle();
  const tokensBefore = topNodes.page.querySelector(".tokens");
  assert(tokensBefore, "token audit body must render");
  const auditSelectBefore = topNodes.page.querySelector("#audit-rollout");
  const origAuditOpt = auditSelectBefore.children[0];
  auditSelectBefore.focus();
  stageIndex = 2;
  await tickRefresh(5);
  assert(location.hash.includes("i=0"), "token audit selection must stay pinned on i=0: " + location.hash);
  assert(topNodes.page.querySelector(".tokens") === tokensBefore, "token audit .tokens DOM node must not be recreated");
  assert(document.activeElement === auditSelectBefore && auditSelectBefore.children.includes(origAuditOpt),
    "focused audit <select> must insert new options in place without wiping existing options");
  const auditOptions = auditSelectBefore.children.map((o) => o.value);
  assert(auditOptions.length === 2 && auditOptions[1] === "0" && auditSelectBefore.value === "0",
    "focused audit picker must prepend new audited rollout and keep selection: " + auditOptions);
  auditSelectBefore.blur();

  // 3. Active text selection defers auto-refresh DOM updates until selection clears (and scrollTop=0 stays at 0).
  location.hash = "#tab=trajectories&run=live-run&i=1";
  for (const fn of listeners.window.hashchange || []) fn();
  await settle();
  const tlistTop = topNodes.page.querySelector('[data-scroll="tlist"]');
  tlistTop.scrollTop = 0;
  selectionState = { isCollapsed: false, text: "long reasoning snippet" };
  stageIndex = 3;
  await tickRefresh(5);
  const deferredCount = topNodes.page.querySelector('[data-part="t-count"]').textContent;
  assert(deferredCount === "8 of 8", "DOM update must defer while selecting: " + deferredCount);
  assert(topNodes.fresh.textContent.includes("selecting"),
    "freshness label should indicate deferred selection: " + topNodes.fresh.textContent);
  selectionState = { isCollapsed: true, text: "" };
  await fire(document, "selectionchange");
  assert(topNodes.page.querySelector('[data-part="t-count"]').textContent === "10 of 10",
    "deferred update must flush once selection clears");
  assert(tlistTop.scrollTop === 0, "list pinned at top (scrollTop=0) stays at 0 when new rows arrive");

  // 4. Pause / Resume auto-refresh toggle in top bar and Overview runHead.
  location.hash = "#tab=overview&run=live-run&explorer=1";
  for (const fn of listeners.window.hashchange || []) fn();
  await settle();
  assert(topNodes.auto.dataset.state === "live" && topNodes.auto.textContent.includes("Live"), "top bar starts Live");
  const headToggle = topNodes.page.querySelector(".auto-toggle");
  assert(headToggle && headToggle.textContent === "Live", "running Overview shows Live toggle badge next to status");
  // Collapse a metric group ("Rewards & Eval") and focus #metric-filter with query "reward", scroll down.
  const firstGroup = topNodes.page.querySelector("details.group");
  firstGroup.open = false;
  await fire(firstGroup, "toggle");
  const filterInput = topNodes.page.querySelector("#metric-filter");
  filterInput.value = "reward";
  filterInput.focus();
  filterInput.setSelectionRange(6, 6);
  await fire(filterInput, "input");
  window.scrollY = 320;
  // Pause via top-bar button, advance stage 4, tick 10 times -> zero fetches while paused.
  await fire(topNodes.auto, "click");
  assert(topNodes.auto.dataset.state === "paused" && topNodes.auto.textContent === "Paused", "top bar shows Paused");
  assert(topNodes.page.querySelector(".auto-toggle").textContent === "Paused", "Overview toggle badge syncs to Paused");
  stageIndex = 4;
  const callsWhilePausedBefore = fetchCalls.length;
  await tickRefresh(10);
  assert(fetchCalls.length === callsWhilePausedBefore, "no fetch should run while auto-refresh is paused");
  // Resume -> immediately fetches stage 4 and preserves Overview explorer/group/filter focus/scroll.
  await fire(topNodes.auto, "click");
  assert(topNodes.auto.dataset.state === "live" && fetchCalls.length > callsWhilePausedBefore,
    "resume fetches immediately");
  assert(topNodes.page.querySelector("details.explorer").open === true, "explorer stays open after refresh");
  assert(topNodes.page.querySelector("details.group").open === false, "collapsed metric group stays collapsed");
  const filterAfter = topNodes.page.querySelector("#metric-filter");
  const filterKept = filterAfter && filterAfter.value === "reward"
    && document.activeElement === filterAfter && filterAfter.selectionStart === 6;
  assert(filterKept, "metric-filter keeps value, focus, and cursor after auto-refresh");
  assert(window.scrollY === 320, "Overview window scroll stays put after auto-refresh");

  // 5. Cross-run <details> isolation + neutral "Auto · 5s" label for finished runs.
  topNodes.run.value = "done-run";
  await fire(topNodes.run, "change");
  assert(topNodes.auto.dataset.state === "auto" && topNodes.auto.textContent.includes("Auto"),
    "finished run shows neutral Auto label: " + topNodes.auto.dataset.state + " / " + topNodes.auto.textContent);
  assert(!topNodes.page.querySelector(".auto-toggle"), "finished run Overview has no live auto-toggle badge");
  assert(topNodes.page.querySelector("details.group").open === true,
    "switching runs must not leak collapsed metric group state from previous run");
  await fire(topNodes.auto, "click");
  assert(topNodes.auto.dataset.state === "paused" && topNodes.auto.textContent === "Paused", "finished run pauses");
  await fire(topNodes.auto, "click");
  assert(topNodes.auto.dataset.state === "auto" && topNodes.auto.textContent.includes("Auto"),
    "resuming finished run restores neutral Auto state");
  location.hash = "#tab=trajectories&run=done-run&i=1";
  for (const fn of listeners.window.hashchange || []) fn();
  await settle();
  const doneThink = topNodes.page.querySelector("details.think");
  assert(doneThink && doneThink.open === false,
    "switching runs must not leak opened <think> fold state from live-run into done-run");
  assert(errors.length === 0, "unexpected errors: " + errors.join("; "));
  console.log("LIVE_DOM_OK");
})().catch((err) => { console.error(err.stack || err); process.exit(1); });
"""


def test_auto_refresh_preserves_reading_state_in_trajectories_audit_and_overview(tmp_path):
    """Live auto-refresh never interrupts trajectory/audit reading: selection stays pinned,
    unchanged detail DOM nodes keep object identity (===), folds and scroll stay put,
    active text selections defer repaints, and Live/Paused reliably pauses and resumes."""
    from mint_cookbook.obs.viewer.export import export_html

    from .js_templates import NODE

    if NODE is None:
        return
    runs = tmp_path / "runs"
    writer = RunWriter(runs / "live-run")
    writer.write_run(mode="sync", model="demo/model", config={"total_steps": 10})
    with RunWriter(runs / "done-run") as done_writer:
        done_writer.write_run(mode="sync", model="demo/model", config={"total_steps": 1})
        done_writer.log_metrics({"critic/rewards/mean": 0.6, "loss": 0.5, "timing_s/train": 1.0}, step=1)
        for slot in range(2):
            done_writer.log_rollout({
                "step": 1, "group_id": "g@1", "task_id": "t1", "rollout_id": f"d1-r{slot}",
                "reward": float(slot), "outcome": {"status": "verdict"},
                "segments": [{"index": 0, "turns": [{
                    "turn": 0, "prompt_tokens": 10, "response_tokens": 20,
                    "prompt_text": "done prompt", "response_text": "<think>done reason</think>done ans",
                }]}],
            })
    store = RunStore(runs)

    def add_step(step: int, *, audited: bool = False) -> None:
        writer.log_metrics(
            {"critic/rewards/mean": 0.4 + 0.05 * step, "loss": 1.0 / step, "timing_s/train": 1.0}, step=step,
        )
        for slot in range(2):
            rid = f"s{step}-r{slot}"
            turn = {
                "turn": 0, "prompt_tokens": 10, "response_tokens": 20,
                "prompt_text": f"prompt step {step}",
                "response_text": f"<think>reasoning {step}</think>answer {step}",
            }
            writer.log_rollout({
                "step": step, "group_id": f"g@{step}", "task_id": f"t{step}", "rollout_id": rid,
                "reward": float(slot), "outcome": {"status": "verdict"},
                "segments": [{"index": 0, "turns": [turn]}],
            })
        if audited:
            writer.log_token_audit({
                "step": step, "rollout_id": f"s{step}-r0", "segment_index": 0, "num_segments": 1,
                "token_ids": [1, 2, 3], "token_texts": ["hi", " ", "world"], "action_mask": [0, 1, 1],
                "weights": [0.0, 1.0, 1.0], "behavior_logprobs": [None, -0.5, -0.4],
                "trainer_logprobs": [None, -0.5, -0.4], "ratios": [None, 1.0, 1.0],
            })

    def capture_stage() -> dict:
        run_ids = ("live-run", "done-run")
        indices = {rid: api(store, "rollouts", {"run": rid, "include_audit": "1"}) for rid in run_ids}
        return {
            "runs": api(store, "runs", {}),
            "snapshot": {rid: api(store, "snapshot", {"run": rid}) for rid in run_ids},
            "rollouts": indices,
            "rollout": {
                rid: {
                    str(r["i"]): api(store, "rollout", {"run": rid, "i": str(r["i"])})
                    for r in indices[rid]["rollouts"]
                }
                for rid in run_ids
            },
            "audit": {
                rid: {
                    str(r["i"]): api(store, "audit", {"run": rid, "i": str(r["i"])})
                    for r in indices[rid]["rollouts"] if r["audit"]
                }
                for rid in run_ids
            },
            "trace": {rid: api(store, "trace", {"run": rid}) for rid in run_ids},
        }

    stages = []
    add_step(1, audited=True)
    stages.append(capture_stage())  # stage 0: step 1 (2 rollouts, 1 audited)
    add_step(2)
    add_step(3)
    stages.append(capture_stage())  # stage 1: steps 1..3 (6 rollouts)
    add_step(4, audited=True)
    stages.append(capture_stage())  # stage 2: steps 1..4 (8 rollouts, 2 audited)
    add_step(5)
    stages.append(capture_stage())  # stage 3: steps 1..5 (10 rollouts)
    add_step(6)
    stages.append(capture_stage())  # stage 4: steps 1..6 (12 rollouts)

    scratch = tmp_path / "node-live"
    scratch.mkdir()
    app_js = scratch / "app.js"
    stages_json = scratch / "stages.json"
    harness_js = scratch / "live_harness.js"
    app_js.write_text(static_text("app.js"), encoding="utf-8")
    stages_json.write_text(json.dumps(stages), encoding="utf-8")
    harness_js.write_text(LIVE_DOM_HARNESS, encoding="utf-8")
    done = subprocess.run([NODE, str(harness_js), str(app_js), str(stages_json)],
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and "LIVE_DOM_OK" in done.stdout, done.stdout + done.stderr

    # Offline static HTML export stays clean: no live-only auto-toggle markup and no inline on*= handlers.
    exported = export_html(store, tmp_path / "report.html").read_text(encoding="utf-8")
    body_before_script = exported.split("<body", 1)[1].split("<script", 1)[0]
    assert "sha256-" in exported and "auto-toggle" in static_text("style.css")
    assert "auto-toggle" not in body_before_script
    assert re.search(r"\bon[a-z]+\s*=", body_before_script, re.IGNORECASE) is None


def test_rollouts_api_filters_by_step_and_audited_and_sorts_before_limit(tmp_path):
    """``/api/rollouts`` supports ``step``, ``audited``, ``sort`` and ``limit``, filtering and sorting
    across the whole run before truncating so old steps are never dropped past 500 rollouts, while
    remaining backward-compatible when called without query options."""
    run = tmp_path / "many"
    run.mkdir()
    rollouts_path, audit_path = run / "rollouts.jsonl", run / "token_audit.jsonl"
    rollout_lines, audit_lines = [], []
    for step in range(1, 63):  # 620 rollouts across 62 steps (> 500)
        for slot in range(10):
            rid = f"m-s{step:02d}-r{slot}"
            rollout_lines.append(json.dumps({"step": step, "rollout_id": rid, "reward": float(slot % 2)}))
            if slot < 9:  # 558 audited rollouts (> 500)
                if step == 4 and slot == 1:
                    delta, mis, tok = -13.63628, [False, True, True, True], "."
                elif step == 7 and slot == 0:
                    delta, mis, tok = 5.0, [False, True, False, False], " "
                else:
                    delta, mis, tok = -0.05, [False, False, False, False], "ok"
                audit_lines.append(json.dumps({
                    "step": step, "rollout_id": rid, "segment_index": 0, "num_segments": 1,
                    "token_ids": [1, 2, 3, 4], "token_texts": ["p", "a", "b", tok],
                    "action_mask": [0, 1, 1, 1], "behavior_logprobs": [None, -1.0, -1.0, -1.5],
                    "trainer_logprobs": [None, -1.0, -1.0, -1.5 + delta],
                    "mis_masked": [None, *mis[1:]],
                }))
    rollouts_path.write_text("\n".join(rollout_lines) + "\n", encoding="utf-8")
    audit_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    server = ViewerServer(RunStore(tmp_path), port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        full = get_json(server, "/api/rollouts?run=many")
        assert len(full["rollouts"]) == 620 and full["rollouts"][0]["i"] == 0 and "total" not in full

        ranked = get_json(server, "/api/rollouts?run=many&audited=1&sort=max_abs_diff")
        assert ranked["total"] == 558 and len(ranked["rollouts"]) == 500
        assert ranked["steps"] == list(range(1, 63))
        assert ranked["rollouts"][0]["rollout_id"] == "m-s04-r1"
        assert ranked["rollouts"][0]["audit_summary"]["spike_pos"] == 3
        assert ranked["rollouts"][0]["audit_summary"]["spike_token"] == "."
        assert ranked["rollouts"][0]["audit_summary"]["max_abs_diff"] == pytest.approx(13.63628)

        step4 = get_json(server, "/api/rollouts?run=many&step=4&audited=1&sort=max_abs_diff")
        assert step4["total"] == 9 and len(step4["rollouts"]) == 9 and step4["steps"] == list(range(1, 63))
        assert all(row["step"] == 4 for row in step4["rollouts"])
        assert step4["rollouts"][0]["rollout_id"] == "m-s04-r1"

        by_k3 = get_json(server, "/api/rollouts?run=many&audited=1&sort=k3_kl&limit=5")
        assert len(by_k3["rollouts"]) == 5 and by_k3["rollouts"][0]["rollout_id"] == "m-s07-r0"

        by_mis = get_json(server, "/api/rollouts?run=many&audited=1&sort=mis_masked&limit=3")
        assert by_mis["rollouts"][0]["rollout_id"] == "m-s04-r1"

        by_recent = get_json(server, "/api/rollouts?run=many&audited=1&sort=recent&limit=2")
        assert [row["step"] for row in by_recent["rollouts"]] == [62, 62]

        # P2-1: deep-link include_i keeps an early rollout even when it falls outside top-500.
        pinned = get_json(server, "/api/rollouts?run=many&audited=1&sort=max_abs_diff&limit=5&include_i=0")
        assert pinned["total"] == 558 and len(pinned["rollouts"]) == 6 and pinned["rollouts"][-1]["i"] == 0

        for bad in ("/api/rollouts?run=many&step=abc", "/api/rollouts?run=many&audited=2",
                    "/api/rollouts?run=many&sort=bogus", "/api/rollouts?run=many&limit=-1",
                    "/api/rollouts?run=many&include_i=nope"):
            assert request(server, bad)[0] == 400, bad

        # P2-6: Python computes mismatch stats (no LOG_RATIO_CLAMP / k3 formula duplicated in app.js).
        script = static_text("app.js")
        assert "LOG_RATIO_CLAMP" not in script and "Mean K3 KL" in script
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_huge_integer_in_audit_returns_200_never_500(tmp_path):
    """P2-2: JSON integers like ``10**400`` never cause an OverflowError 500 on /api/rollouts or /api/audit."""
    run = tmp_path / "huge"
    run.mkdir()
    huge = 10**400
    (run / "rollouts.jsonl").write_text(json.dumps({"step": 1, "rollout_id": "h/0", "reward": huge}) + "\n")
    (run / "token_audit.jsonl").write_text(json.dumps({
        "step": 1, "rollout_id": "h/0", "segment_index": 0, "num_segments": 1,
        "token_ids": [1, 2, 3], "token_texts": ["p", "big", "ok"],
        "action_mask": [0, huge, 1], "weights": [None, huge, 1.0],
        "behavior_logprobs": [None, huge, -0.5], "trainer_logprobs": [None, -1.0, -1.5],
    }) + "\n")
    server = ViewerServer(RunStore(tmp_path), port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        res = get_json(server, "/api/rollouts?run=huge&audited=1&sort=max_abs_diff")
        assert res["rollouts"][0]["audit_summary"]["active_tokens"] == 1
        audit = get_json(server, "/api/audit?run=huge&i=0")
        assert audit["segments"][0]["stats"]["active"] == 1
        assert audit["segments"][0]["stats"]["top_abs_pos"] == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


MISMATCH_DOM_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const [appPath, stagesPath, mode] = process.argv.slice(2);
const data = JSON.parse(fs.readFileSync(stagesPath, "utf8"));
let stageIndex = 0;

const VOID = new Set([
  "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
]);
const decode = (s) => s.replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)));
class El {
  constructor(tag, attrs = {}) {
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.dataset = {};
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this.style = {};
    this.hidden = false;
    this.open = false;
    this.checked = false;
    this.disabled = false;
    this.value = "";
    this.scrollTop = 0;
    this.scrollLeft = 0;
    this.scrollWidth = 200;
    this.scrollIntoViewCalls = 0;
    this.lastScrollArg = null;
    for (const [k, v] of Object.entries(attrs)) this.setAttribute(k, v);
  }
  get id() { return this.attrs.id || ""; }
  set id(v) { this.attrs.id = String(v); }
  get className() { return this.attrs.class || ""; }
  set className(v) { this.attrs.class = String(v); }
  setAttribute(name, value) {
    const val = value === "" ? "" : String(value);
    this.attrs[name] = val;
    if (name.startsWith("data-")) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = val;
    }
    if (name === "open") this.open = true;
    if (name === "checked") this.checked = true;
    if (name === "disabled") this.disabled = true;
    if (name === "value") this.value = val;
    if (name === "hidden") this.hidden = true;
  }
  getAttribute(name) { return Object.hasOwn(this.attrs, name) ? this.attrs[name] : null; }
  get scrollHeight() {
    if (this.className.split(/\s+/).includes("tokens")) return Math.max(800, this.children.length * 100);
    return this.children.length * 44;
  }
  append(child) { child.parentNode = this; this.children.push(child); }
  insertBefore(child, ref) {
    child.parentNode = this;
    const at = ref ? this.children.indexOf(ref) : -1;
    if (at >= 0) this.children.splice(at, 0, child);
    else this.children.push(child);
  }
  contains(node) {
    for (let cur = node; cur; cur = cur.parentNode) if (cur === this) return true;
    return false;
  }
  get textContent() {
    return this._text + this.children.map((c) => c.textContent).join("");
  }
  set textContent(v) { this.children = []; this._text = String(v); }
  get innerHTML() { return this.children.map((c) => c.outerHTML).join("") || this._text; }
  get outerHTML() {
    const t = this.tagName.toLowerCase();
    const a = Object.entries(this.attrs).map(([k, v]) => v === "" ? ` ${k}` : ` ${k}="${v}"`).join("");
    if (VOID.has(t)) return `<${t}${a} />`;
    return `<${t}${a}>${this.innerHTML}</${t}>`;
  }
  set innerHTML(html) {
    this.children = [];
    this._text = "";
    const stack = [this];
    const re = /<\/([a-zA-Z0-9-]+)>|<([a-zA-Z0-9-]+)([^>]*?)(\/)?>|([^<]+)/g;
    let m;
    while ((m = re.exec(String(html))) !== null) {
      if (m[1]) {
        if (stack.length > 1) {
          const closed = stack.pop();
          if (closed.tagName === "SELECT") {
            const sel = closed.children.find((c) => Object.hasOwn(c.attrs, "selected")) || closed.children[0];
            if (sel) closed.value = sel.value;
          }
        }
      } else if (m[2]) {
        const tag = m[2].toLowerCase(), rawAttrs = m[3] || "", selfClose = Boolean(m[4]) || VOID.has(tag);
        const attrs = {};
        for (const am of rawAttrs.matchAll(/([a-zA-Z0-9_:-]+)(?:="([^"]*)")?/g)) {
          attrs[am[1]] = am[2] !== undefined ? decode(am[2]) : "";
        }
        const el = new El(tag, attrs);
        stack[stack.length - 1].append(el);
        if (!selfClose) stack.push(el);
      } else if (m[5]) {
        stack[stack.length - 1]._text += decode(m[5]);
      }
    }
    if (this.tagName === "SELECT") {
      const sel = this.children.find((c) => Object.hasOwn(c.attrs, "selected")) || this.children[0];
      if (sel) this.value = sel.value;
    }
  }
  matches(selector) {
    const sel = selector.trim();
    if (sel.includes(",")) return sel.split(",").some((s) => this.matches(s));
    const parts = sel.split(/\s+/);
    if (parts.length > 1) {
      if (!this.matches(parts[parts.length - 1])) return false;
      let ancestor = this.parentNode;
      for (let i = parts.length - 2; i >= 0; i -= 1) {
        while (ancestor && !ancestor.matches(parts[i])) ancestor = ancestor.parentNode;
        if (!ancestor) return false;
        ancestor = ancestor.parentNode;
      }
      return true;
    }
    let rem = sel;
    const tagM = rem.match(/^([a-zA-Z0-9-]+)/);
    if (tagM) { if (this.tagName !== tagM[1].toUpperCase()) return false; rem = rem.slice(tagM[0].length); }
    for (const idM of rem.matchAll(/#([a-zA-Z0-9_-]+)/g)) if (this.id !== idM[1]) return false;
    for (const clsM of rem.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
      if (!this.className.split(/\s+/).includes(clsM[1])) return false;
    }
    for (const attrM of rem.matchAll(/\[([a-zA-Z0-9_-]+)(?:=['"]([^'"]*)['"])?\]/g)) {
      if (!Object.hasOwn(this.attrs, attrM[1])) return false;
      if (attrM[2] !== undefined && this.attrs[attrM[1]] !== attrM[2]) return false;
    }
    return true;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (n) => { for (const c of n.children) { if (c.matches(selector)) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  closest(selector) {
    for (let cur = this; cur; cur = cur.parentNode) if (cur.matches(selector)) return cur;
    return null;
  }
  focus() { document.activeElement = this; }
  blur() { if (document.activeElement === this) document.activeElement = null; }
  setSelectionRange(a, b) { this.selectionStart = a; this.selectionEnd = b; }
  scrollIntoView(arg) { this.scrollIntoViewCalls += 1; this.lastScrollArg = arg; }
  getBoundingClientRect() {
    if (this.dataset.chart) return { left: 0, top: 0, width: 320, height: 150 };
    if (this.className.split(/\s+/).includes("tokens")) return { left: 0, top: 200, width: 700, height: 300 };
    if (this.dataset.t != null) {
      const idx = Number(this.dataset.t) || 0;
      const pTop = this.parentNode ? (this.parentNode.scrollTop || 0) : 0;
      return { left: 0, top: 200 + idx * 100 - pTop, width: 40, height: 24 };
    }
    return { left: 0, top: 0, width: 460, height: 200 };
  }
}

const topIds = [
  "run", "compare", "compare-label", "compare-list", "tabs", "auto", "refresh",
  "fresh", "theme", "alert", "page", "foot", "tip", "toast",
];
const topNodes = Object.fromEntries(topIds.map((id) => [id, new El(id === "run" ? "select" : "div", { id })]));
topNodes.auto.setAttribute("data-act", "auto");
if (mode === "offline") {
  const b = new El("script", { id: "bundle" });
  b.textContent = JSON.stringify(data);
  topNodes.bundle = b;
}
const listeners = { document: {}, window: {} };
let intervalFn = null;
const document = {
  readyState: "complete", hidden: false, activeElement: null,
  documentElement: { dataset: {} }, body: new El("body"),
  getElementById(id) { return topNodes[id] || topNodes.page.querySelector(`#${id}`); },
  querySelector(sel) { return topNodes.page.querySelector(sel); },
  querySelectorAll(sel) { return topNodes.page.querySelectorAll(sel); },
  addEventListener(type, fn) { (listeners.document[type] ||= []).push(fn); },
  createElement(tag) { return new El(tag); },
};
const location = { search: "", hash: "#tab=overview&run=spike-run" };
const window = {
  innerWidth: 1400, innerHeight: 900, scrollX: 0, scrollY: 0,
  scrollTo(x, y) { window.scrollX = x; window.scrollY = y; },
  getSelection() { return { isCollapsed: true, toString: () => "" }; },
  addEventListener(type, fn) { (listeners.window[type] ||= []).push(fn); },
};
async function fetchStub(url) {
  const u = new URL(url, "http://viewer.example");
  const route = u.pathname.replace(/^\/api\//, "");
  const stage = data[stageIndex];
  let payload;
  if (route === "runs") payload = stage.runs;
  else {
    const runId = u.searchParams.get("run");
    if (route === "snapshot") {
      const snap = stage.snapshot[runId];
      payload = u.searchParams.get("since") === snap.version ? { unchanged: true, version: snap.version } : snap;
    } else if (route === "rollouts") {
      const qStep = u.searchParams.get("step") || "";
      const qAud = u.searchParams.get("audited") || "";
      const qSort = u.searchParams.get("sort") || "";
      payload = stage.rolloutQueries[`${qStep}|${qAud}|${qSort}`] || stage.rollouts[runId];
    } else if (route === "rollout") payload = stage.rollout[runId][u.searchParams.get("i")];
    else if (route === "audit") payload = stage.audit[runId][u.searchParams.get("i")];
    else if (route === "trace") payload = stage.trace[runId];
    else throw new Error("unexpected route: " + route);
  }
  return { ok: true, status: 200, json: async () => payload, text: async () => String(payload) };
}
const sandbox = {
  document, window, location,
  fetch: mode === "offline" ? () => { throw new Error("offline must never fetch"); } : fetchStub,
  history: { replaceState(_s, _t, url) { location.hash = String(url); } },
  localStorage: { getItem() { return null; }, setItem() {} },
  setInterval(fn) { intervalFn = fn; }, setTimeout() {}, clearTimeout() {},
  URLSearchParams, console, navigator: {}, URL, Blob: function () {},
};
vm.createContext(sandbox);
const errors = [];
process.on("unhandledRejection", (e) => errors.push(String((e && e.stack) || e)));
const settle = async () => { for (let i = 0; i < 40; i += 1) await new Promise((r) => setImmediate(r)); };
const fire = async (target, type, extra = {}) => {
  for (const fn of listeners.document[type] || []) fn({ target, preventDefault() {}, ...extra });
  await settle();
};
const tickRefresh = async (ticks = 5) => { for (let i = 0; i < ticks; i += 1) intervalFn(); await settle(); };
const assert = (cond, msg) => { if (!cond) throw new Error("ASSERT FAILED: " + msg); };

(async () => {
  vm.runInContext(fs.readFileSync(appPath, "utf8"), sandbox, { filename: "app.js" });
  await settle();

  // 1. Overview drift panel: no .plock, has data-drill="audit", click Step 2 drills to worst rollout & spike token.
  assert(!topNodes.page.innerHTML.includes("plock"), "Overview must not render .plock");
  assert(!topNodes.page.innerHTML.includes('data-act="lock"'), "Overview must not emit data-act=lock");
  const driftSvg = topNodes.page.querySelector('svg[data-panel="drift"]');
  assert(driftSvg && driftSvg.dataset.drill === "audit", "drift panel must expose data-drill=audit");
  // Stage 0 steps=[1, 2]; x0=0.5, x1=2.5, PL=48, PR=48 -> step 2 maps to x = 48 + (1.5/2)*(460-96) = 321.
  await fire(driftSvg, "click", { clientX: 321, clientY: 60 });
  assert(location.hash.includes("tab=audit") && location.hash.includes("step=2"),
    "drift click must open Token Audit at step 2: " + location.hash);
  assert(topNodes.page.querySelector("#audit-step").value === "2", "Step filter must be set to 2");
  assert(topNodes.page.querySelector("#audit-sort").value === "max_abs_diff", "Sort must default to max_abs_diff");
  const picker = topNodes.page.querySelector("#audit-rollout");
  const firstLabel = picker.children[0].textContent;
  assert(firstLabel.includes("s2") && firstLabel.includes("s02-worst") && firstLabel.includes("@4"),
    "picker label must include anomaly summary: " + firstLabel);
  // Worst spike for s02-worst is in segment 1 at pos 4 (token ".", delta -13.63628).
  assert(location.hash.includes("seg=1") && location.hash.includes("pos=4"),
    "drill-down must select spike segment 1 and pos 4: " + location.hash);
  const peakSpan = topNodes.page.querySelector('.tokens [data-t="4"]');
  const tokensBox = topNodes.page.querySelector(".tokens");
  assert(peakSpan && peakSpan.className.includes("tk-focus") && peakSpan.className.includes("drift-high")
    && peakSpan.className.includes("drift-peak"), "peak token '.' must be focused and tiered: " + peakSpan?.className);
  assert(peakSpan.scrollIntoViewCalls === 0 && tokensBox.scrollTop > 0 && window.scrollY === 0,
    "drill-down must center spike token inside .tokens without scrolling window: scrollTop=" + tokensBox.scrollTop);
  const inspText = topNodes.page.querySelector('[data-part="a-inspector"]').textContent;
  assert(inspText.includes('"."') && inspText.includes("pos 4") && inspText.includes("-13.636")
    && inspText.includes("MIS masked yes"), "inspector must show full spike details: " + inspText);

  // 2. Visible whitespace & single punctuation in Top Outliers + drift tiering + K3 KL sort toggle + click jump.
  const outliersHtml = topNodes.page.querySelector("details.outliers").innerHTML;
  assert(outliersHtml.includes("\u2423") && outliersHtml.includes("\u21b5") && outliersHtml.includes("\u21e5")
    && outliersHtml.includes("\u2205") && outliersHtml.includes("id=104") && outliersHtml.includes("ctx-hit"),
    "Top Outliers must show visible symbols for space/newline/tab/empty, token_id, and context highlight");
  const midSpan = topNodes.page.querySelector('.tokens [data-t="2"]');
  assert(midSpan && midSpan.className.includes("drift-mid") && midSpan.className.includes("tk-vis"),
    "abnormal whitespace token must get drift-mid and tk-vis: " + midSpan?.className);
  // Toggle Top Outliers sort to K3 KL -> positive delta (+4.5 at pos 5) outranks negative delta (-13.636 at pos 4).
  const k3Btn = topNodes.page.querySelector('button[data-osort="k3"]');
  await fire(k3Btn, "click");
  const firstOutlier = topNodes.page.querySelector(".outlier-row");
  assert(firstOutlier.dataset.pos === "5",
    "K3 KL sort must put positive-delta spike pos=5 first, got " + firstOutlier.dataset.pos);
  // Click outlier row for whitespace token at pos 2 (" ").
  const wsRow = topNodes.page.querySelector('.outlier-row[data-pos="2"]');
  await fire(wsRow, "click");
  const wsSpan = topNodes.page.querySelector('.tokens [data-t="2"]');
  assert(wsSpan.className.includes("tk-focus") && wsSpan.scrollIntoViewCalls === 0 && window.scrollY === 0,
    "clicking outlier row must focus & center whitespace token inside .tokens without moving window");
  // Mouse leave must NOT clear Selected Token Inspector.
  for (const fn of listeners.document.mouseleave || []) fn({});
  assert(topNodes.page.querySelector('[data-part="a-inspector"]').textContent.includes('" "'),
    "Selected Token Inspector must persist after mouseleave");

  // 3. Token filter chips (|Δ| >= 3) filter Top Outliers, auto-focus first match, + Prev/Next spike navigation.
  const abs3Chip = topNodes.page.querySelector('button[data-af="abs3"]');
  await fire(abs3Chip, "click");
  const dimSpan = topNodes.page.querySelector('.tokens [data-t="1"]');
  const matchSpan = topNodes.page.querySelector('.tokens [data-t="4"]');
  assert(dimSpan.className.includes("tk-dim") && matchSpan.className.includes("tk-match"),
    "abs3 filter must dim normal tokens and highlight >=3 nat tokens");
  assert(topNodes.page.querySelectorAll(".outlier-row").length === 2,
    "abs3 filter must filter Top Outliers to matching rows");
  assert(matchSpan.className.includes("tk-focus"),
    "abs3 filter must auto-focus first matching spike (pos 4) when prior focus (pos 2) is excluded");
  const nextBtn = topNodes.page.querySelector('button[data-dir="next"]');
  await fire(nextBtn, "click");
  assert(topNodes.page.querySelector('.tokens [data-t="5"]').className.includes("tk-focus"),
    "Next spike from pos 4 under abs3 must jump to pos 5");
  const prevBtn = topNodes.page.querySelector('button[data-dir="prev"]');
  await fire(prevBtn, "click");
  assert(topNodes.page.querySelector('.tokens [data-t="4"]').className.includes("tk-focus"),
    "Prev spike from pos 5 moves back to pos 4");
  await fire(prevBtn, "click");
  assert(topNodes.page.querySelector('.tokens [data-t="5"]').className.includes("tk-focus"),
    "Prev spike from first abs3 match wraps to pos 5");

  if (mode === "live") {
    // 4. 5s patchAudit auto-refresh preserves filter, sort, collapsed outliers, focused token, inspector and scroll.
    const outliersEl = topNodes.page.querySelector("details.outliers");
    outliersEl.open = false;
    await fire(outliersEl, "toggle");
    const tokensBefore = topNodes.page.querySelector(".tokens");
    const focusedBefore = topNodes.page.querySelector('.tokens [data-t="5"]');
    const scrollCallsBefore = focusedBefore.scrollIntoViewCalls;
    window.scrollY = 380;
    stageIndex = 1;
    await tickRefresh(5);
    assert(topNodes.page.querySelector(".tokens") === tokensBefore,
      "5s auto-refresh must not recreate .tokens DOM node");
    assert(topNodes.page.querySelector("#audit-step").value === "2", "Step filter preserved across auto-refresh");
    assert(topNodes.page.querySelector("#audit-sort").value === "max_abs_diff", "Sort preserved across auto-refresh");
    assert(topNodes.page.querySelector('button[data-af="abs3"]').getAttribute("aria-pressed") === "true",
      "Filter chip preserved across auto-refresh");
    assert(topNodes.page.querySelector("details.outliers").open === false,
      "Collapsed Top Outliers fold preserved across auto-refresh");
    assert(topNodes.page.querySelector('.tokens [data-t="5"]').className.includes("tk-focus"),
      "Focused token preserved across auto-refresh");
    assert(focusedBefore.scrollIntoViewCalls === scrollCallsBefore,
      "5s auto-refresh must NEVER trigger scrollIntoView");
    assert(window.scrollY === 380, "Window scroll position preserved across auto-refresh");
    assert(topNodes.page.querySelector('[data-part="a-inspector"]').textContent.includes("pos 5"),
      "Selected Token Inspector preserved across auto-refresh");

    // 5. All metrics chart click drill-down + top train_infer_mismatch diagnostic bar drill-down.
    location.hash = "#tab=overview&run=spike-run&explorer=1";
    for (const fn of listeners.window.hashchange || []) fn();
    await settle();
    const mismatchChart = topNodes.page.querySelector('svg[data-chart="train_infer_mismatch/max_abs_logp_diff"]');
    assert(mismatchChart && mismatchChart.dataset.drill === "audit", "mismatch chart must expose data-drill=audit");
    // In stage 1 steps are [1, 2, 3], x0 = 1, x1 = 3, L = 44, R = 10 -> step 2 is at x = 44 + 0.5*(320-54) = 177.
    await fire(mismatchChart, "click", { clientX: 177, clientY: 60 });
    assert(location.hash.includes("tab=audit") && location.hash.includes("step=2") && location.hash.includes("pos=4"),
      "mismatch chart click must drill to step 2 worst token pos 4: " + location.hash);

    location.hash = "#tab=overview&run=spike-run";
    for (const fn of listeners.window.hashchange || []) fn();
    await settle();
    const diagBtn = topNodes.page.querySelector('button[data-act="drill"]');
    assert(diagBtn, "Overview must render train_infer_mismatch diagnostic drill button");
    await fire(diagBtn, "click");
    assert(location.hash.includes("tab=audit") && location.hash.includes("pos=4"),
      "diagnostic bar drill must open Token Audit and focus worst spike token: " + location.hash);
  }

  assert(errors.length === 0, "unexpected errors: " + errors.join("; "));
  console.log("MISMATCH_DOM_OK:" + mode);
})().catch((err) => { console.error(err.stack || err); process.exit(1); });
"""


def test_mismatch_locator_drilldown_outliers_visibility_and_auto_refresh_in_dom(tmp_path):
    """Real Node DOM regression covering: Overview drift panel click drill-down, All metrics mismatch chart
    click drill-down, diagnostic bar drill-down, Top Outliers sorting/jump, whitespace & single-punctuation
    visibility, drift visual tiering, filter chips & Prev/Next spike, 5s patchAudit auto-refresh preservation,
    and strict SHA-256 CSP offline ``--export-html``."""
    from mint_cookbook.obs.viewer.export import export_html

    from .js_templates import NODE

    if NODE is None:
        return
    runs = tmp_path / "runs"
    writer = RunWriter(runs / "spike-run")
    writer.write_run(mode="sync", model="demo/model", config={"total_steps": 5})

    def log_step(step: int, *, spike_delta: float, k3_metric: float) -> None:
        writer.log_metrics({
            "critic/rewards/mean": 0.4 + 0.1 * step,
            "rollout_corr/k3_kl": k3_metric,
            "train_infer_mismatch/k3_kl": k3_metric,
            "train_infer_mismatch/max_abs_logp_diff": abs(spike_delta),
            "rollout_corr/rollout_is_eff_sample_size": 0.9,
            "timing_s/train": 1.0, "timing_s/step": 5.0,
        }, step=step)
        # Mild rollout
        writer.log_rollout({
            "step": step, "group_id": f"g@{step}", "task_id": f"t{step}", "rollout_id": f"s{step:02d}-mild",
            "reward": 1.0, "outcome": {"status": "verdict"}, "segments": [{"index": 0, "turns": []}],
        })
        writer.log_token_audit({
            "step": step, "rollout_id": f"s{step:02d}-mild", "segment_index": 0, "num_segments": 1,
            "token_ids": [1, 2, 3], "token_texts": ["hi", " ", "ok"], "action_mask": [0, 1, 1],
            "weights": [None, 1.0, 1.0], "behavior_logprobs": [None, -0.5, -0.4],
            "trainer_logprobs": [None, -0.51, -0.42], "ratios": [None, 0.99, 0.98],
            "mis_masked": [None, False, False],
        })
        # Worst rollout (2 segments: seg 1 holds the extreme '.' spike plus whitespace/newline/tab/empty tokens)
        writer.log_rollout({
            "step": step, "group_id": f"g@{step}", "task_id": f"t{step}", "rollout_id": f"s{step:02d}-worst",
            "reward": 0.0, "outcome": {"status": "verdict"},
            "segments": [{"index": 0, "turns": []}, {"index": 1, "turns": []}],
        })
        writer.log_token_audit({
            "step": step, "rollout_id": f"s{step:02d}-worst", "segment_index": 0, "num_segments": 2,
            "token_ids": [10, 11], "token_texts": ["prompt", "small"], "action_mask": [0, 1],
            "weights": [None, 1.0], "behavior_logprobs": [None, -0.5], "trainer_logprobs": [None, -0.6],
            "ratios": [None, 0.9048], "mis_masked": [None, False],
        })
        writer.log_token_audit({
            "step": step, "rollout_id": f"s{step:02d}-worst", "segment_index": 1, "num_segments": 2,
            "token_ids": [100, 101, 102, 103, 104, 105, 106, 107],
            "token_texts": ["ctx", "normal", " ", "\t", ".", "\n", "", "tail"],
            "action_mask": [0, 1, 1, 1, 1, 1, 1, 1],
            "weights": [None, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "behavior_logprobs": [None, -0.5, -1.0, -1.0, -1.81487, -5.0, -1.0, -0.2],
            "trainer_logprobs": [None, -0.55, -2.5, -2.2, -1.81487 + spike_delta, -0.5, -2.1, -0.21],
            "ratios": [None, 0.951, 0.223, 0.301, 0.000001, 90.017, 0.333, 0.99],
            "mis_masked": [None, False, True, False, True, True, False, False],
            "mask_low": 0.5, "mask_high": 2.0,
            "version_spans": [{"turn": 0, "policy_version": step, "start": 1, "end": 8, "stale_masked": False}],
        })

    store = RunStore(runs)

    def capture() -> dict:
        rid = "spike-run"
        idx = api(store, "rollouts", {"run": rid, "include_audit": "1"})
        queries = {}
        for step_opt in ("", "1", "2", "3"):
            for sort_opt in ("max_abs_diff", "k3_kl", "mis_masked", "recent"):
                params = {"run": rid, "audited": "1", "sort": sort_opt}
                if step_opt:
                    params["step"] = step_opt
                queries[f"{step_opt}|1|{sort_opt}"] = api(store, "rollouts", params)
        return {
            "runs": api(store, "runs", {}),
            "snapshot": {rid: api(store, "snapshot", {"run": rid})},
            "rollouts": {rid: idx},
            "rolloutQueries": queries,
            "rollout": {
                rid: {str(r["i"]): api(store, "rollout", {"run": rid, "i": str(r["i"])}) for r in idx["rollouts"]},
            },
            "audit": {rid: {str(r["i"]): api(store, "audit", {"run": rid, "i": str(r["i"])})
                            for r in idx["rollouts"] if r["audit"]}},
            "trace": {rid: api(store, "trace", {"run": rid})},
        }

    log_step(1, spike_delta=-0.8, k3_metric=0.002)
    log_step(2, spike_delta=-13.63628, k3_metric=0.045)
    stage0 = capture()
    # Export offline HTML at stage 0 and verify strict SHA-256 CSP + offline interactive locator.
    report_path = export_html(store, tmp_path / "offline-report.html")
    report_html = report_path.read_text(encoding="utf-8")
    csp_match = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)" />', report_html)
    assert csp_match and "sha256-" in csp_match.group(1)
    assert "'unsafe-inline'" not in csp_match.group(1).split("script-src")[1].split(";")[0]
    bundle_json = re.search(r'<script id="bundle" type="application/json">(.*?)</script>', report_html, re.DOTALL)
    inline_js = re.search(r"<script>(.*?)</script>", report_html, re.DOTALL)
    assert bundle_json and inline_js

    log_step(3, spike_delta=-1.2, k3_metric=0.004)
    stage1 = capture()

    scratch = tmp_path / "node-mismatch"
    scratch.mkdir()
    harness = scratch / "harness.js"
    harness.write_text(MISMATCH_DOM_HARNESS, encoding="utf-8")

    # Run live-mode DOM regression (stages 0 -> 1 with 5s auto-refresh)
    app_js = scratch / "app.js"
    app_js.write_text(static_text("app.js"), encoding="utf-8")
    live_data = scratch / "live.json"
    live_data.write_text(json.dumps([stage0, stage1]), encoding="utf-8")
    done_live = subprocess.run([NODE, str(harness), str(app_js), str(live_data), "live"],
                               capture_output=True, text=True, timeout=60, check=False)
    assert done_live.returncode == 0 and "MISMATCH_DOM_OK:live" in done_live.stdout, done_live.stdout + done_live.stderr

    # Run offline exported HTML script + bundle DOM regression
    offline_js = scratch / "offline_app.js"
    offline_js.write_text(inline_js.group(1), encoding="utf-8")
    offline_bundle = scratch / "offline_bundle.json"
    offline_bundle.write_text(bundle_json.group(1), encoding="utf-8")
    done_offline = subprocess.run([NODE, str(harness), str(offline_js), str(offline_bundle), "offline"],
                                  capture_output=True, text=True, timeout=60, check=False)
    assert done_offline.returncode == 0 and "MISMATCH_DOM_OK:offline" in done_offline.stdout, (
        done_offline.stdout + done_offline.stderr
    )


EDGE_DOM_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const [appPath, dataPath] = process.argv.slice(2);
const data = JSON.parse(fs.readFileSync(dataPath, "utf8"));

const VOID = new Set([
  "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
]);
const decode = (s) => s.replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)));
class El {
  constructor(tag, attrs = {}) {
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.dataset = {};
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this.style = {};
    this.hidden = false;
    this.open = false;
    this.checked = false;
    this.disabled = false;
    this.value = "";
    this.scrollIntoViewCalls = 0;
    for (const [k, v] of Object.entries(attrs)) this.setAttribute(k, v);
  }
  get id() { return this.attrs.id || ""; }
  set id(v) { this.attrs.id = String(v); }
  get className() { return this.attrs.class || ""; }
  set className(v) { this.attrs.class = String(v); }
  setAttribute(name, value) {
    const val = value === "" ? "" : String(value);
    this.attrs[name] = val;
    if (name.startsWith("data-")) {
      this.dataset[name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = val;
    }
    if (name === "open") this.open = true;
    if (name === "checked") this.checked = true;
    if (name === "disabled") this.disabled = true;
    if (name === "value") this.value = val;
    if (name === "hidden") this.hidden = true;
  }
  getAttribute(name) { return Object.hasOwn(this.attrs, name) ? this.attrs[name] : null; }
  append(child) { child.parentNode = this; this.children.push(child); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  set textContent(v) { this.children = []; this._text = String(v); }
  get innerHTML() { return this.children.map((c) => c.outerHTML).join("") || this._text; }
  get outerHTML() {
    const t = this.tagName.toLowerCase();
    const a = Object.entries(this.attrs).map(([k, v]) => v === "" ? ` ${k}` : ` ${k}="${v}"`).join("");
    return VOID.has(t) ? `<${t}${a} />` : `<${t}${a}>${this.innerHTML}</${t}>`;
  }
  set innerHTML(html) {
    this.children = [];
    this._text = "";
    const stack = [this];
    const re = /<\/([a-zA-Z0-9-]+)>|<([a-zA-Z0-9-]+)([^>]*?)(\/)?>|([^<]+)/g;
    let m;
    while ((m = re.exec(String(html))) !== null) {
      if (m[1]) {
        if (stack.length > 1) {
          const closed = stack.pop();
          if (closed.tagName === "SELECT") {
            const sel = closed.children.find((c) => Object.hasOwn(c.attrs, "selected")) || closed.children[0];
            if (sel) closed.value = sel.value;
          }
        }
      } else if (m[2]) {
        const tag = m[2].toLowerCase(), rawAttrs = m[3] || "", selfClose = Boolean(m[4]) || VOID.has(tag);
        const attrs = {};
        for (const am of rawAttrs.matchAll(/([a-zA-Z0-9_:-]+)(?:="([^"]*)")?/g)) {
          attrs[am[1]] = am[2] !== undefined ? decode(am[2]) : "";
        }
        const el = new El(tag, attrs);
        stack[stack.length - 1].append(el);
        if (!selfClose) stack.push(el);
      } else if (m[5]) {
        stack[stack.length - 1]._text += decode(m[5]);
      }
    }
    if (this.tagName === "SELECT") {
      const sel = this.children.find((c) => Object.hasOwn(c.attrs, "selected")) || this.children[0];
      if (sel) this.value = sel.value;
    }
  }
  matches(selector) {
    const sel = selector.trim();
    if (sel.includes(",")) return sel.split(",").some((s) => this.matches(s));
    const parts = sel.split(/\s+/);
    if (parts.length > 1) {
      if (!this.matches(parts[parts.length - 1])) return false;
      let anc = this.parentNode;
      for (let i = parts.length - 2; i >= 0; i -= 1) {
        while (anc && !anc.matches(parts[i])) anc = anc.parentNode;
        if (!anc) return false;
        anc = anc.parentNode;
      }
      return true;
    }
    let rem = sel;
    const tagM = rem.match(/^([a-zA-Z0-9-]+)/);
    if (tagM) { if (this.tagName !== tagM[1].toUpperCase()) return false; rem = rem.slice(tagM[0].length); }
    for (const idM of rem.matchAll(/#([a-zA-Z0-9_-]+)/g)) if (this.id !== idM[1]) return false;
    for (const clsM of rem.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
      if (!this.className.split(/\s+/).includes(clsM[1])) return false;
    }
    for (const attrM of rem.matchAll(/\[([a-zA-Z0-9_-]+)(?:=['"]([^'"]*)['"])?\]/g)) {
      if (!Object.hasOwn(this.attrs, attrM[1])) return false;
      if (attrM[2] !== undefined && this.attrs[attrM[1]] !== attrM[2]) return false;
    }
    return true;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (n) => { for (const c of n.children) { if (c.matches(selector)) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  closest(selector) {
    for (let cur = this; cur; cur = cur.parentNode) if (cur.matches(selector)) return cur;
    return null;
  }
  scrollIntoView() { this.scrollIntoViewCalls += 1; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 460, height: 200 }; }
}

const topIds = [
  "run", "compare", "compare-label", "compare-list", "tabs", "auto", "refresh",
  "fresh", "theme", "alert", "page", "foot", "tip", "toast",
];
const topNodes = Object.fromEntries(topIds.map((id) => [id, new El(id === "run" ? "select" : "div", { id })]));
topNodes.auto.setAttribute("data-act", "auto");
const listeners = { document: {}, window: {} };
const document = {
  readyState: "complete", hidden: false, activeElement: null,
  documentElement: { dataset: {} }, body: new El("body"),
  getElementById(id) { return topNodes[id] || topNodes.page.querySelector(`#${id}`); },
  querySelector(sel) { return topNodes.page.querySelector(sel); },
  querySelectorAll(sel) { return topNodes.page.querySelectorAll(sel); },
  addEventListener(type, fn) { (listeners.document[type] ||= []).push(fn); },
  createElement(tag) { return new El(tag); },
};
const location = { search: "", hash: "#tab=overview&run=no-audit" };
const window = {
  innerWidth: 1400, innerHeight: 900, scrollX: 0, scrollY: 0, scrollTo() {},
  getSelection() { return { isCollapsed: true, toString: () => "" }; },
  addEventListener(type, fn) { (listeners.window[type] ||= []).push(fn); },
};
const seenQueries = [];
async function fetchStub(url) {
  const u = new URL(url, "http://viewer.example");
  const route = u.pathname.replace(/^\/api\//, "");
  let payload;
  if (route === "runs") payload = data.runs;
  else {
    const runId = u.searchParams.get("run");
    if (route === "snapshot") payload = data.snapshot[runId];
    else if (route === "rollouts") {
      const qStep = u.searchParams.get("step") || "";
      const qAud = u.searchParams.get("audited") || "";
      const qSort = u.searchParams.get("sort") || "";
      const qInc = u.searchParams.get("include_i") || "";
      const key = `${runId}|${qStep}|${qAud}|${qSort}|${qInc}`;
      seenQueries.push(key);
      payload = data.rolloutQueries[key] || data.rollouts[runId];
    } else if (route === "audit") payload = data.audit[runId][u.searchParams.get("i")];
    else throw new Error("unexpected route: " + route);
  }
  return { ok: true, status: 200, json: async () => payload, text: async () => String(payload) };
}
const sandbox = {
  document, window, location, fetch: fetchStub,
  history: { replaceState(_s, _t, url) { location.hash = String(url); } },
  localStorage: { getItem() { return null; }, setItem() {} },
  setInterval() {}, setTimeout() {}, clearTimeout() {},
  URLSearchParams, console, navigator: {}, URL, Blob: function () {},
};
vm.createContext(sandbox);
const errors = [];
process.on("unhandledRejection", (e) => errors.push(String((e && e.stack) || e)));
const settle = async () => { for (let i = 0; i < 40; i += 1) await new Promise((r) => setImmediate(r)); };
const fire = async (target, type) => {
  for (const fn of listeners.document[type] || []) fn({ target, preventDefault() {} });
  await settle();
};
const assert = (cond, msg) => { if (!cond) throw new Error("ASSERT FAILED: " + msg); };

(async () => {
  vm.runInContext(fs.readFileSync(appPath, "utf8"), sandbox, { filename: "app.js" });
  await settle();

  // 1. P2-5: No-audit run Overview must NOT show misleading click hint or data-drill="audit".
  const ovHtml = topNodes.page.innerHTML;
  assert(!ovHtml.includes("Click point to inspect worst token"), "no-audit run must omit click drill hint");
  assert(!ovHtml.includes('data-drill="audit"'), "no-audit run must omit data-drill=audit");
  assert(ovHtml.includes("No token-level audit data in this run"), "no-audit run drift panel explains no audit data");

  // 2. P1-2: 3-segment rollout (abs spike in seg=2 pos=3, k3 spike in seg=1 pos=2) auto-switches seg on dropdown
  //    select and sort change, and displays 1-based segment number (`seg 3` / `seg 2`) in dropdown label.
  location.hash = "#tab=audit&run=multi-seg";
  for (const fn of listeners.window.hashchange || []) fn();
  await settle();
  const picker = topNodes.page.querySelector("#audit-rollout");
  assert(picker.children.length === 2, "expected 2 audited rollouts");
  // Manually pick the mild rollout first, then pick the 3-segment rollout from dropdown.
  const multiOpt = picker.children.find((o) => o.textContent.includes("seg 3"));
  const mildOpt = picker.children.find((o) => o.textContent.includes("mild"));
  assert(multiOpt && mildOpt, "dropdown label must include 'seg 3': " + picker.children.map((o) => o.textContent));
  picker.value = mildOpt.value;
  await fire(picker, "change");
  assert(location.hash.includes(`i=${mildOpt.value}`) && location.hash.includes("seg=0"), "mild rollout selected");
  picker.value = multiOpt.value;
  await fire(picker, "change");
  assert(location.hash.includes(`i=${multiOpt.value}`) && location.hash.includes("seg=2")
    && location.hash.includes("pos=3"), "manual select must switch to seg 2 pos 3: " + location.hash);
  assert(topNodes.page.querySelector('.tokens [data-t="3"]').className.includes("tk-focus"),
    "seg 2 pos 3 must be focused");

  // Switch Sort to Mean K3 KL -> auto-selects k3_spike_seg=1, k3_spike_pos=2, and label shows `seg 2`.
  const sortSel = topNodes.page.querySelector("#audit-sort");
  sortSel.value = "k3_kl";
  await fire(sortSel, "change");
  assert(location.hash.includes("seg=1") && location.hash.includes("pos=2"),
    "K3 sort must switch to k3_spike_seg=1 pos=2: " + location.hash);
  const k3Label = topNodes.page.querySelector("#audit-rollout").children[0].textContent;
  assert(k3Label.includes("seg 2") && k3Label.includes("@2"), "K3 sort label must show seg 2 @2: " + k3Label);

  // 3. P2-1: Deep link #tab=audit&run=big-run&i=5&seg=0&mode=drift on >500-audit run keeps i=5 via include_i=5.
  location.hash = "#tab=audit&run=big-run&i=5&seg=0&mode=drift";
  for (const fn of listeners.window.hashchange || []) fn();
  await settle();
  assert(seenQueries.some((q) => q.startsWith("big-run||1|") && q.endsWith("|5")),
    "deep link must request include_i=5: " + seenQueries.join(", "));
  assert(location.hash.includes("i=5") && location.hash.includes("seg=0"),
    "deep link i=5 must not be overwritten by audited[0]: " + location.hash);
  assert(topNodes.page.querySelector("#audit-rollout").value === "5", "picker value must stay 5");

  assert(errors.length === 0, "unexpected errors: " + errors.join("; "));
  console.log("EDGE_DOM_OK");
})().catch((err) => { console.error(err.stack || err); process.exit(1); });
"""


def test_review_regressions_multiseg_deeplink_and_no_audit_in_dom(tmp_path):
    """Real Node DOM regression for P1-2 (3-segment dropdown/sort seg switching + seg label),
    P2-1 (>500-audit deep link i=5 preserved via include_i), and P2-5 (no-audit run Overview hint)."""
    from .js_templates import NODE

    if NODE is None:
        return
    runs = tmp_path / "runs"

    # Run 1: no-audit run with drift metrics
    with RunWriter(runs / "no-audit") as w:
        w.write_run(mode="sync", model="m")
        w.log_metrics({
            "critic/rewards/mean": 0.5, "rollout_corr/k3_kl": 0.02,
            "train_infer_mismatch/k3_kl": 0.02, "timing_s/train": 1.0,
        }, step=1)

    # Run 2: 3-segment rollout (seg 0 mild, seg 1 k3 spike delta=+5.0 pos=2, seg 2 abs spike delta=-13.636 pos=3)
    with RunWriter(runs / "multi-seg") as w:
        w.write_run(mode="sync", model="m")
        w.log_metrics({"critic/rewards/mean": 0.5, "train_infer_mismatch/k3_kl": 0.05, "timing_s/train": 1.0}, step=1)
        w.log_rollout({"step": 1, "rollout_id": "mild/0", "reward": 1.0, "segments": [{"index": 0}]})
        w.log_token_audit({
            "step": 1, "rollout_id": "mild/0", "segment_index": 0, "num_segments": 1,
            "token_ids": [1, 2], "token_texts": ["p", "a"], "action_mask": [0, 1], "weights": [None, 1.0],
            "behavior_logprobs": [None, -0.5], "trainer_logprobs": [None, -0.51],
        })
        w.log_rollout({
            "step": 1, "rollout_id": "tri/0", "reward": 0.0,
            "segments": [{"index": 0}, {"index": 1}, {"index": 2}],
        })
        w.log_token_audit({
            "step": 1, "rollout_id": "tri/0", "segment_index": 0, "num_segments": 3,
            "token_ids": [1, 2], "token_texts": ["p", "ok"], "action_mask": [0, 1], "weights": [None, 1.0],
            "behavior_logprobs": [None, -0.5], "trainer_logprobs": [None, -0.51],
        })
        w.log_token_audit({
            "step": 1, "rollout_id": "tri/0", "segment_index": 1, "num_segments": 3,
            "token_ids": [1, 2, 3], "token_texts": ["p", "x", "+"], "action_mask": [0, 1, 1],
            "weights": [None, 1.0, 1.0], "behavior_logprobs": [None, -0.5, -5.5],
            "trainer_logprobs": [None, -0.5, -0.5],  # delta = +5.0 -> huge k3 ≈ 142.4
        })
        w.log_token_audit({
            "step": 1, "rollout_id": "tri/0", "segment_index": 2, "num_segments": 3,
            "token_ids": [1, 2, 3, 4], "token_texts": ["p", "a", "b", "."], "action_mask": [0, 1, 1, 1],
            "weights": [None, 1.0, 1.0, 1.0], "behavior_logprobs": [None, -0.5, -0.5, -1.81487],
            "trainer_logprobs": [None, -0.5, -0.5, -15.45115],  # delta = -13.63628 -> max |Δ|
        })

    # Run 3: 520 audited rollouts so i=5 falls outside default limit=500 unless include_i=5 is sent.
    big = runs / "big-run"
    big.mkdir()
    (big / "run.json").write_text(json.dumps({"mode": "sync", "model": "m"}) + "\n")
    (big / "metrics.jsonl").write_text(json.dumps({"step": 1, "timing_s/train": 1.0}) + "\n")
    big_r, big_a = [], []
    for idx in range(520):
        rid = f"big/r{idx:03d}"
        big_r.append(json.dumps({"step": 1, "rollout_id": rid, "reward": 1.0, "segments": [{"index": 0}]}))
        delta = -0.001 if idx == 5 else (-0.1 - 0.001 * idx)
        big_a.append(json.dumps({
            "step": 1, "rollout_id": rid, "segment_index": 0, "num_segments": 1,
            "token_ids": [1, 2], "token_texts": ["p", f"t{idx}"], "action_mask": [0, 1], "weights": [None, 1.0],
            "behavior_logprobs": [None, -1.0], "trainer_logprobs": [None, -1.0 + delta],
        }))
    (big / "rollouts.jsonl").write_text("\n".join(big_r) + "\n")
    (big / "token_audit.jsonl").write_text("\n".join(big_a) + "\n")

    store = RunStore(runs)
    run_ids = ("no-audit", "multi-seg", "big-run")
    queries = {}
    for rid in ("multi-seg", "big-run"):
        for sort_opt in ("max_abs_diff", "k3_kl"):
            for inc in ("", "5"):
                params = {"run": rid, "audited": "1", "sort": sort_opt}
                if inc:
                    params["include_i"] = inc
                queries[f"{rid}||1|{sort_opt}|{inc}"] = api(store, "rollouts", params)
    payload = {
        "runs": api(store, "runs", {}),
        "snapshot": {rid: api(store, "snapshot", {"run": rid}) for rid in run_ids},
        "rollouts": {rid: api(store, "rollouts", {"run": rid, "include_audit": "1"}) for rid in run_ids},
        "rolloutQueries": queries,
        "audit": {
            "multi-seg": {str(i): api(store, "audit", {"run": "multi-seg", "i": str(i)}) for i in (0, 1)},
            "big-run": {"5": api(store, "audit", {"run": "big-run", "i": "5"})},
        },
    }
    scratch = tmp_path / "node-edge"
    scratch.mkdir()
    app_js = scratch / "app.js"
    data_json = scratch / "data.json"
    harness = scratch / "edge.js"
    app_js.write_text(static_text("app.js"), encoding="utf-8")
    data_json.write_text(json.dumps(payload), encoding="utf-8")
    harness.write_text(EDGE_DOM_HARNESS, encoding="utf-8")
    done = subprocess.run([NODE, str(harness), str(app_js), str(data_json)],
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and "EDGE_DOM_OK" in done.stdout, done.stdout + done.stderr


QA_WORKBENCH_DOM_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const [appPath, dataPath] = process.argv.slice(2);
const data = JSON.parse(fs.readFileSync(dataPath, "utf8"));

const VOID = new Set([
  "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
]);
const decode = (s) => s.replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)));
class El {
  constructor(tag, attrs = {}) {
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.dataset = {};
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this.style = {};
    this.hidden = false;
    this.open = false;
    this.checked = false;
    this.disabled = false;
    this.value = "";
    this.scrollTop = 0;
    this.scrollLeft = 0;
    this.scrollWidth = 300;
    this.scrollIntoViewCalls = 0;
    this.lastScrollArg = null;
    this.offsetWidth = 20;
    for (const [k, v] of Object.entries(attrs)) this.setAttribute(k, v);
  }
  get id() { return this.attrs.id || ""; }
  set id(v) { this.attrs.id = String(v); }
  get className() { return this.attrs.class || ""; }
  set className(v) { this.attrs.class = String(v); }
  get type() { return this.attrs.type || ""; }
  setAttribute(name, value) {
    const val = value === "" ? "" : String(value);
    this.attrs[name] = val;
    if (name.startsWith("data-")) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = val;
    }
    if (name === "open") this.open = true;
    if (name === "checked") this.checked = true;
    if (name === "disabled") this.disabled = true;
    if (name === "value") this.value = val;
    if (name === "hidden") this.hidden = true;
  }
  getAttribute(name) { return Object.hasOwn(this.attrs, name) ? this.attrs[name] : null; }
  get scrollHeight() {
    if (this.className.split(/\s+/).includes("tokens")) return Math.max(800, this.children.length * 100);
    return this.children.length * 44;
  }
  append(child) { child.parentNode = this; this.children.push(child); }
  insertBefore(child, ref) {
    child.parentNode = this;
    const at = ref ? this.children.indexOf(ref) : -1;
    if (at >= 0) this.children.splice(at, 0, child);
    else this.children.push(child);
  }
  contains(node) {
    for (let cur = node; cur; cur = cur.parentNode) if (cur === this) return true;
    return false;
  }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  set textContent(v) { this.children = []; this._text = String(v); }
  get innerHTML() { return this.children.map((c) => c.outerHTML).join("") || this._text; }
  get outerHTML() {
    const t = this.tagName.toLowerCase();
    const a = Object.entries(this.attrs).map(([k, v]) => v === "" ? ` ${k}` : ` ${k}="${v}"`).join("");
    if (VOID.has(t)) return `<${t}${a} />`;
    return `<${t}${a}>${this.innerHTML}</${t}>`;
  }
  set innerHTML(html) {
    this.children = [];
    this._text = "";
    const stack = [this];
    const re = /<\/([a-zA-Z0-9-]+)>|<([a-zA-Z0-9-]+)([^>]*?)(\/)?>|([^<]+)/g;
    let m;
    while ((m = re.exec(String(html))) !== null) {
      if (m[1]) {
        if (stack.length > 1) {
          const closed = stack.pop();
          if (closed.tagName === "SELECT") {
            const sel = closed.children.find((c) => Object.hasOwn(c.attrs, "selected")) || closed.children[0];
            if (sel) closed.value = sel.value;
          }
        }
      } else if (m[2]) {
        const tag = m[2].toLowerCase(), rawAttrs = m[3] || "", selfClose = Boolean(m[4]) || VOID.has(tag);
        const attrs = {};
        for (const am of rawAttrs.matchAll(/([a-zA-Z0-9_:-]+)(?:="([^"]*)")?/g)) {
          attrs[am[1]] = am[2] !== undefined ? decode(am[2]) : "";
        }
        const el = new El(tag, attrs);
        stack[stack.length - 1].append(el);
        if (!selfClose) stack.push(el);
      } else if (m[5]) {
        stack[stack.length - 1]._text += decode(m[5]);
      }
    }
    if (this.tagName === "SELECT") {
      const sel = this.children.find((c) => Object.hasOwn(c.attrs, "selected")) || this.children[0];
      if (sel) this.value = sel.value;
    }
  }
  matches(selector) {
    const sel = selector.trim();
    if (sel.includes(",")) return sel.split(",").some((s) => this.matches(s));
    const parts = sel.split(/\s+/);
    if (parts.length > 1) {
      if (!this.matches(parts[parts.length - 1])) return false;
      let anc = this.parentNode;
      for (let i = parts.length - 2; i >= 0; i -= 1) {
        while (anc && !anc.matches(parts[i])) anc = anc.parentNode;
        if (!anc) return false;
        anc = anc.parentNode;
      }
      return true;
    }
    let rem = sel;
    const tagM = rem.match(/^([a-zA-Z0-9-]+)/);
    if (tagM) { if (this.tagName !== tagM[1].toUpperCase()) return false; rem = rem.slice(tagM[0].length); }
    for (const idM of rem.matchAll(/#([a-zA-Z0-9_-]+)/g)) if (this.id !== idM[1]) return false;
    for (const clsM of rem.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
      if (!this.className.split(/\s+/).includes(clsM[1])) return false;
    }
    for (const attrM of rem.matchAll(/\[([a-zA-Z0-9_-]+)(?:=['"]([^'"]*)['"])?\]/g)) {
      if (!Object.hasOwn(this.attrs, attrM[1])) return false;
      if (attrM[2] !== undefined && this.attrs[attrM[1]] !== attrM[2]) return false;
    }
    return true;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (n) => { for (const c of n.children) { if (c.matches(selector)) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  closest(selector) {
    for (let cur = this; cur; cur = cur.parentNode) if (cur.matches(selector)) return cur;
    return null;
  }
  focus() { document.activeElement = this; }
  blur() { if (document.activeElement === this) document.activeElement = null; }
  setSelectionRange(a, b) { this.selectionStart = a; this.selectionEnd = b; }
  scrollIntoView(arg) { this.scrollIntoViewCalls += 1; this.lastScrollArg = arg; }
  getBoundingClientRect() {
    const cls = this.className.split(/\s+/);
    if (this.dataset.chart) return { left: 0, top: 0, width: 320, height: 150 };
    if (cls.includes("audit-sticky")) return { left: 0, top: 103, width: 1148, height: 144 };
    if (this.dataset.part === "a-inspector") return { left: 0, top: 260, width: 500, height: 112 };
    if (cls.includes("audit-stats")) return { left: 0, top: 260, width: 620, height: 24 };
    if (cls.includes("legend")) return { left: 0, top: 292, width: 620, height: 22 };
    if (cls.includes("tokens")) return { left: 0, top: 320, width: 620, height: 300 };
    if (cls.includes("tlist")) return { left: 0, top: 200, width: 360, height: 300 };
    if (cls.includes("step-axis")) return { left: 0, top: 200, width: 400, height: 60 };
    if (cls.includes("step-segment")) {
      const stepNum = Number(this.dataset.step) || 0;
      const pLeft = this.parentNode ? (this.parentNode.scrollLeft || 0) : 0;
      return { left: stepNum * 220 - pLeft, top: 200, width: 100, height: 50 };
    }
    if (this.dataset.t != null) {
      const idx = Number(this.dataset.t) || 0;
      const pTop = this.parentNode ? (this.parentNode.scrollTop || 0) : 0;
      return { left: 0, top: 320 + idx * 100 - pTop, width: 40, height: 24 };
    }
    return { left: 0, top: 200, width: 460, height: 200 };
  }
}

const topIds = [
  "run", "compare", "compare-label", "compare-list", "tabs", "auto", "refresh",
  "fresh", "theme", "alert", "page", "foot", "tip", "toast",
];
const topNodes = Object.fromEntries(topIds.map((id) => [id, new El(id === "run" ? "select" : "div", { id })]));
topNodes.auto.setAttribute("data-act", "auto");
const cssVars = {};
const listeners = { document: {}, window: {} };
const document = {
  readyState: "complete", hidden: false, activeElement: null,
  documentElement: { dataset: {}, style: { setProperty(k, v) { cssVars[k] = v; } } },
  body: new El("body"),
  getElementById(id) { return topNodes[id] || topNodes.page.querySelector(`#${id}`); },
  querySelector(sel) {
    if (sel === "header") return { getBoundingClientRect() { return { left: 0, top: 0, width: 1212, height: 103 }; } };
    return topNodes.page.querySelector(sel);
  },
  querySelectorAll(sel) { return topNodes.page.querySelectorAll(sel); },
  addEventListener(type, fn) { (listeners.document[type] ||= []).push(fn); },
  createElement(tag) { return new El(tag); },
};
const location = { search: "", hash: "#tab=overview&run=qa-run" };
const window = {
  innerWidth: 1212, innerHeight: 869, scrollX: 0, scrollY: 0,
  scrollTo(x, y) { window.scrollX = x; window.scrollY = y; },
  getSelection() { return { isCollapsed: true, toString: () => "" }; },
  addEventListener(type, fn) { (listeners.window[type] ||= []).push(fn); },
};
let holdNextRollouts = false;
let releaseHeldRollouts = null;
async function fetchStub(url) {
  const u = new URL(url, "http://viewer.example");
  const route = u.pathname.replace(/^\/api\//, "");
  if (route === "rollouts" && holdNextRollouts) {
    holdNextRollouts = false;
    await new Promise((resolve) => { releaseHeldRollouts = resolve; });
  }
  let payload;
  if (route === "runs") payload = data.runs;
  else {
    const runId = u.searchParams.get("run");
    if (route === "snapshot") payload = data.snapshot[runId];
    else if (route === "rollouts") {
      const qStep = u.searchParams.get("step") || "";
      const qAud = u.searchParams.get("audited") || "";
      const qSort = u.searchParams.get("sort") || "";
      payload = data.rolloutQueries[`${qStep}|${qAud}|${qSort}`] || data.rollouts[runId];
    } else if (route === "rollout") payload = data.rollout[runId][u.searchParams.get("i")];
    else if (route === "audit") payload = data.audit[runId][u.searchParams.get("i")];
    else if (route === "trace") payload = data.trace[runId];
    else throw new Error("unexpected route: " + route);
  }
  return { ok: true, status: 200, json: async () => payload, text: async () => String(payload) };
}
const sandbox = {
  document, window, location, fetch: fetchStub,
  history: { replaceState(_s, _t, url) { location.hash = String(url); } },
  localStorage: { getItem() { return null; }, setItem() {} },
  setInterval() {}, setTimeout() {}, clearTimeout() {},
  requestAnimationFrame(fn) { fn(); },
  URLSearchParams, console, navigator: {}, URL, Blob: function () {},
};
vm.createContext(sandbox);
const errors = [];
process.on("unhandledRejection", (e) => errors.push(String((e && e.stack) || e)));
const settle = async () => { for (let i = 0; i < 40; i += 1) await new Promise((r) => setImmediate(r)); };
const fire = async (target, type, extra = {}) => {
  let prevented = false;
  for (const fn of listeners.document[type] || []) {
    fn({ target, preventDefault() { prevented = true; }, ...extra });
  }
  await settle();
  return prevented;
};
const press = async (key, extra = {}) => fire(document.activeElement || document.body, "keydown", { key, ...extra });
const assert = (cond, msg) => { if (!cond) throw new Error("ASSERT FAILED: " + msg); };

(async () => {
  vm.runInContext(fs.readFileSync(appPath, "utf8"), sandbox, { filename: "app.js" });
  await settle();

  // 1. P0-2: Pause auto-refresh, click Trajectories while rollouts fetch is held, click Token Audit while busy ->
  //    queued refresh must run and render Token Audit (never stuck on "Reading the rollouts...").
  await fire(topNodes.auto, "click");
  holdNextRollouts = true;
  const trajTab = topNodes.tabs.querySelector('a[data-tab="trajectories"]');
  const auditTab = topNodes.tabs.querySelector('a[data-tab="audit"]');
  for (const fn of listeners.document.click || []) fn({ target: trajTab, preventDefault() {} });
  await new Promise((r) => setImmediate(r));
  for (const fn of listeners.document.click || []) fn({ target: auditTab, preventDefault() {} });
  assert(typeof releaseHeldRollouts === "function", "rollouts fetch should be in flight");
  releaseHeldRollouts();
  await settle();
  assert(location.hash.includes("tab=audit"), "queued tab click must switch to audit: " + location.hash);
  assert(topNodes.page.querySelector('[data-view="audit"]') !== null,
    "Token Audit must render instead of sticking on Reading the rollouts: " + topNodes.page.innerHTML.slice(0, 120));

  // 2. P0-1 + P1-2 + R2-2: Dynamic --audit-top & max-height CSS vars measured for 1212x869 viewport;
  //    direct click on .tokens [data-t] does NOT scroll .tokens or window, and hides #tip;
  //    clicking already-active segment does NOT clear focused token.
  const auditTopPx = parseInt(cssVars["--audit-top"], 10);
  const tokensHPx = parseInt(cssVars["--audit-tokens-h"], 10);
  const outliersHPx = parseInt(cssVars["--audit-outliers-h"], 10);
  assert(auditTopPx === 103 + 144 + 8,
    "R2-2: --audit-top must reflect measured header+sticky height: " + cssVars["--audit-top"]);
  assert(tokensHPx > 220 && auditTopPx + 18 + 24 + 22 + tokensHPx < window.innerHeight,
    "R2-2: .tokens max-height must fit inside 869px viewport: " + cssVars["--audit-tokens-h"]);
  assert(outliersHPx > 180 && auditTopPx + 18 + 112 + outliersHPx < window.innerHeight,
    "R2-2: .outliers-scroll max-height must fit inside 869px viewport: " + cssVars["--audit-outliers-h"]);
  const tokensBox = topNodes.page.querySelector(".tokens");
  tokensBox.scrollTop = 260;
  window.scrollY = 0;
  topNodes.tip.hidden = false;
  const tok1 = topNodes.page.querySelector('.tokens [data-t="1"]');
  await fire(tok1, "click");
  assert(tokensBox.scrollTop === 260 && window.scrollY === 0 && tok1.scrollIntoViewCalls === 0,
    "direct token click must not jump scrollTop or window: scrollTop=" + tokensBox.scrollTop);
  assert(topNodes.tip.hidden === true, "clicking token must hide #tip");
  assert(topNodes.page.querySelector('[data-part="a-inspector"]').textContent.includes("pos 1"),
    "inspector must show clicked token pos 1");
  const activeSegBtn = topNodes.page.querySelector('button[data-act="seg"][aria-pressed="true"]');
  await fire(activeSegBtn, "click");
  assert(location.hash.includes("pos=1"), "clicking already-active segment must keep focused token: " + location.hash);

  // 3. Token Audit keyboard navigation: ArrowRight/ArrowLeft spikes (container-only scroll), [ / ] segments,
  //    m mode, f filter chip, s outlier sort, ArrowDown rollout, Esc clear focus, ? help modal & Esc close.
  await press("ArrowRight");
  assert(window.scrollY === 0, "ArrowRight spike nav must not scroll window");
  assert(topNodes.page.querySelector('[data-part="a-inspector"]').textContent.includes("pos 2"),
    "ArrowRight from pos 1 must jump to next spike pos 2");
  await press("ArrowLeft");
  assert(topNodes.page.querySelector('[data-part="a-inspector"]').textContent.includes("pos 1"),
    "ArrowLeft from pos 2 must jump back to pos 1");
  await press("]");
  assert(location.hash.includes("seg=0"), "] must switch to other audited segment: " + location.hash);
  await press("[");
  assert(location.hash.includes("seg=1"), "[ must switch back to seg 1: " + location.hash);
  await press("m");
  assert(location.hash.includes("mode=drift"), "m must cycle mode from weight to drift: " + location.hash);
  await press("f");
  assert(topNodes.page.querySelector('button[data-af="abs1"]').getAttribute("aria-pressed") === "true",
    "f must cycle filter chip to abs1");
  await press("s");
  assert(topNodes.page.querySelector('button[data-osort="k3"]').getAttribute("aria-pressed") === "true",
    "s must toggle outlier sort to k3");
  await press("ArrowDown");
  assert(topNodes.page.querySelector("#audit-rollout").value !== String(data.worstIdx),
    "ArrowDown must move to next audit rollout");
  await press("Escape");
  assert(!location.hash.includes("pos="), "Escape in Token Audit must clear focused token: " + location.hash);

  // Help modal (?) + conflict guard while open + Esc closes it.
  await press("?");
  const modal = topNodes.page.querySelector("#help-modal");
  assert(modal && modal.hidden === false, "? must open #help-modal");
  await press("1");
  assert(location.hash.includes("tab=audit"), "global 1 must be ignored while help modal is open");
  await press("Escape");
  assert(modal.hidden === true, "Escape must close #help-modal");

  // 4. P1-3 + R2-6 + P2: Press 1 (Overview), KPI titles carry title attrs, drift card drills to Token Audit;
  //    press 1 + / (opens explorer & focuses #metric-filter) + click k3_kl mini chart -> auditSort=k3_kl.
  await press("1");
  assert(location.hash.includes("tab=overview"), "1 must switch to Overview");
  const kpiLabels = topNodes.page.querySelectorAll(".card .clabel");
  assert(kpiLabels.length >= 6 && kpiLabels.every((el) => Boolean(el.getAttribute("title"))
    && Boolean(el.children[0]?.getAttribute("title"))),
    "R2-6: every KPI card label must carry a title attribute");
  const driftCard = topNodes.page.querySelector('.card.clickable[data-act="drillcard"]');
  assert(driftCard !== null, "KL/Mismatch KPI card must be clickable when run has audit");
  await fire(driftCard, "click");
  assert(location.hash.includes("tab=audit") && location.hash.includes("pos=4"),
    "clicking drift KPI card must drill to worst spike token: " + location.hash);

  await press("1");
  await press("e");
  assert(topNodes.page.querySelector('button[data-act="ema"]').getAttribute("aria-pressed") === "true",
    "e on Overview must toggle EMA");
  await press("/");
  assert(document.activeElement && document.activeElement.id === "metric-filter",
    "/ on Overview must open explorer and focus #metric-filter");
  await press("Escape");
  assert(document.activeElement === null, "Escape inside #metric-filter must blur it");
  const k3Mini = topNodes.page.querySelector('svg[data-chart="train_infer_mismatch/k3_kl"]');
  assert(k3Mini && k3Mini.dataset.drill === "audit", "k3_kl mini chart must have data-drill=audit");
  await fire(k3Mini, "click", { clientX: 250, clientY: 60 });
  assert(topNodes.page.querySelector("#audit-sort").value === "k3_kl",
    "drilling from k3_kl mini chart must set sort to k3_kl");

  // 5. P1-7 / P1-9 + Trajectories keyboard nav + input conflict guard + Token audit -> auto-focuses spike.
  await press("2");
  assert(location.hash.includes("tab=trajectories"), "2 must switch to Trajectories");
  const rowsBefore = topNodes.page.querySelectorAll(".trow");
  assert(rowsBefore.length >= 2, "expected >= 2 trajectory rows");
  rowsBefore[0].focus();
  await press("ArrowDown");
  const rowsAfter = topNodes.page.querySelectorAll(".trow");
  assert(rowsAfter[0] === rowsBefore[0] && rowsAfter[1] === rowsBefore[1],
    "switching trajectory must toggle aria-current in place without rebuilding .tlist DOM");
  assert(rowsAfter[1].getAttribute("aria-current") === "true" && document.activeElement === rowsBefore[0],
    "aria-current must move to row 1 while preserving focus");

  // Input conflict guard on task search box.
  await press("/");
  const taskInput = topNodes.page.querySelector('input[data-f="task"]');
  assert(document.activeElement === taskInput, "/ on Trajectories must focus task search box");
  const selBeforeInput = rowsAfter.find((r) => r.getAttribute("aria-current") === "true").dataset.i;
  await press("1");
  await press("j");
  await press("ArrowDown");
  assert(location.hash.includes("tab=trajectories")
    && topNodes.page.querySelector('.trow[aria-current="true"]').dataset.i === selBeforeInput,
    "shortcuts must be ignored while typing in text input");
  // R2-5: Filtering / typing in Trajectories keeps S.sel when still matching, and falls back when excluded.
  taskInput.value = "qa-s2";
  taskInput.selectionStart = 5;
  await fire(taskInput, "input");
  assert(topNodes.page.querySelector('.trow[aria-current="true"]').dataset.i === selBeforeInput,
    "R2-5: matching search filter must keep currently selected rollout");
  taskInput.value = "qa-s1-mild";
  taskInput.selectionStart = 10;
  await fire(taskInput, "input");
  assert(topNodes.page.querySelector('.trow[aria-current="true"]').dataset.i !== selBeforeInput,
    "R2-5: excluding search filter must select a matching rollout");
  taskInput.value = "";
  taskInput.selectionStart = 0;
  await fire(taskInput, "input");
  await press("Escape");
  assert(document.activeElement === null, "Escape must blur task search input");

  // Press 'a' on an audited rollout -> opens Token Audit and populates Inspector immediately (no blank inspector).
  await press("a");
  assert(location.hash.includes("tab=audit"), "a on Trajectories must open Token Audit");
  assert(!topNodes.page.querySelector('[data-part="a-inspector"]').textContent.includes("Click any outlier row"),
    "opening Token Audit from Trajectories must auto-focus spike and populate Inspector");

  // 6. R2-1: Timeline (4) ArrowLeft / l centers .step-segment via .step-axis.scrollLeft ONLY (no scrollIntoView).
  await press("4");
  assert(location.hash.includes("tab=timeline"), "4 must switch to Timeline");
  const axisEl = topNodes.page.querySelector(".step-axis");
  axisEl.scrollWidth = 1000;
  await press("ArrowLeft");
  const curSeg = topNodes.page.querySelector('.step-axis .step-segment[aria-current="true"]');
  assert(curSeg && curSeg.scrollIntoViewCalls === 0 && window.scrollX === 0,
    "R2-1: Timeline centering must never call scrollIntoView or move window.scrollX");
  assert(topNodes.page.querySelector(".step-axis").scrollLeft >= 0,
    "R2-1: Timeline centering adjusts .step-axis.scrollLeft directly");

  // 7. R2-4: Timeline locked at step 1 does NOT pollute Token Audit's astep filter or reload state.
  assert(location.hash.includes("step=1"), "Timeline locked at step 1: " + location.hash);
  await press("3");
  assert(location.hash.includes("tab=audit") && !location.hash.includes("&step=1"),
    "R2-4: Token Audit URL uses astep instead of Timeline step: " + location.hash);
  const stepSel = topNodes.page.querySelector("#audit-step");
  stepSel.value = "2";
  await fire(stepSel, "change");
  assert(location.hash.includes("astep=2") && !location.hash.includes("&step="),
    "R2-4: setting Token Audit step writes astep=2: " + location.hash);
  // Reloading a mismatched deep link (astep=2 with step-1 rollout i=0) must NOT show step-1 rollout under Step 2.
  location.hash = "#tab=audit&run=qa-run&astep=2&i=0&seg=0";
  for (const fn of listeners.window.hashchange || []) fn();
  await settle();
  assert(topNodes.page.querySelector("#audit-rollout").value !== "0",
    "R2-4: mismatched rollout from another step must not display under astep=2");

  // 8. R2-3: Reloading deep-link #tab=audit&...&pos=4 automatically centers pos 4 inside .tokens.
  location.hash = `#tab=audit&run=qa-run&astep=2&i=${data.worstIdx}&seg=1&mode=drift&pos=4`;
  for (const fn of listeners.window.hashchange || []) fn();
  await settle();
  const reloadedTokens = topNodes.page.querySelector(".tokens");
  assert(reloadedTokens && reloadedTokens.scrollTop > 0 && window.scrollY === 0,
    "R2-3: deep-link reload with pos=4 must center token inside .tokens: scrollTop=" + reloadedTokens?.scrollTop);

  // Follow latest ('l') on Timeline keeps window.scrollX === 0.
  await press("4");
  await press("l");
  assert(!location.hash.includes("step=") && window.scrollX === 0,
    "R2-1: l on Timeline must follow latest with window.scrollX=0: " + location.hash);

  assert(errors.length === 0, "unexpected errors: " + errors.join("; "));
  console.log("QA_WORKBENCH_DOM_OK");
})().catch((err) => { console.error(err.stack || err); process.exit(1); });
"""


def test_qa_workbench_busy_queue_container_scroll_tlist_and_keyboard_in_dom(tmp_path):
    """Real Node DOM regression for QA fixes: P0-2 busy refresh queueing, P0-1/P1-2 container-only scroll
    and direct token click, P1-3 clickable drift KPI card & k3_kl mini chart drill, P1-6 timeline centering,
    P1-9 in-place .tlist aria-current toggle preserving focus, and full keyboard navigation + input guards."""
    from .js_templates import NODE

    if NODE is None:
        return
    runs = tmp_path / "runs"
    with RunWriter(runs / "qa-run") as w:
        w.write_run(mode="sync", model="demo/model", config={"total_steps": 3})
        for step, delta in ((1, -0.5), (2, -13.63628)):
            w.log_metrics({
                "critic/rewards/mean": 0.4 + 0.2 * step,
                "rollout_corr/k3_kl": 0.002 if step == 1 else 0.05,
                "train_infer_mismatch/k3_kl": 0.002 if step == 1 else 0.05,
                "train_infer_mismatch/max_abs_logp_diff": abs(delta),
                "rollout_corr/rollout_is_eff_sample_size": 0.9,
                "timing_s/train": 1.0, "timing_s/step": 4.0,
            }, step=step)
            w.log_rollout({
                "step": step, "group_id": f"g@{step}", "task_id": f"t{step}", "rollout_id": f"qa-s{step}-mild",
                "reward": 1.0, "outcome": {"status": "verdict"}, "segments": [{"index": 0, "turns": []}],
            })
            w.log_token_audit({
                "step": step, "rollout_id": f"qa-s{step}-mild", "segment_index": 0, "num_segments": 1,
                "token_ids": [1, 2], "token_texts": ["p", "ok"], "action_mask": [0, 1], "weights": [None, 1.0],
                "behavior_logprobs": [None, -0.5], "trainer_logprobs": [None, -0.51],
                "ratios": [None, 0.99], "mis_masked": [None, False],
            })
            w.log_rollout({
                "step": step, "group_id": f"g@{step}", "task_id": f"t{step}", "rollout_id": f"qa-s{step}-worst",
                "reward": 0.0, "outcome": {"status": "verdict"},
                "segments": [{"index": 0, "turns": []}, {"index": 1, "turns": []}],
            })
            w.log_token_audit({
                "step": step, "rollout_id": f"qa-s{step}-worst", "segment_index": 0, "num_segments": 2,
                "token_ids": [10, 11], "token_texts": ["p", "seg0"], "action_mask": [0, 1], "weights": [None, 1.0],
                "behavior_logprobs": [None, -0.5], "trainer_logprobs": [None, -0.7],
                "ratios": [None, 0.82], "mis_masked": [None, False],
            })
            w.log_token_audit({
                "step": step, "rollout_id": f"qa-s{step}-worst", "segment_index": 1, "num_segments": 2,
                "token_ids": [100, 101, 102, 103, 104, 105],
                "token_texts": ["ctx", "norm", " ", "mid", ".", "end"],
                "action_mask": [0, 1, 1, 1, 1, 1], "weights": [None, 1.0, 1.0, 1.0, 1.0, 1.0],
                "behavior_logprobs": [None, -0.5, -1.0, -1.0, -1.8, -0.5],
                "trainer_logprobs": [None, -0.55, -2.5, -1.2, -1.8 + delta, -0.52],
                "ratios": [None, 0.95, 0.22, 0.82, 0.00001, 0.98],
                "mis_masked": [None, False, True, False, True, False],
            })

    store = RunStore(runs)
    rid = "qa-run"
    idx = api(store, "rollouts", {"run": rid})
    queries = {}
    for step_opt in ("", "1", "2"):
        for sort_opt in ("max_abs_diff", "k3_kl", "mis_masked", "recent"):
            params = {"run": rid, "audited": "1", "sort": sort_opt}
            if step_opt:
                params["step"] = step_opt
            queries[f"{step_opt}|1|{sort_opt}"] = api(store, "rollouts", params)
    worst_idx = queries["|1|max_abs_diff"]["rollouts"][0]["i"]
    payload = {
        "worstIdx": worst_idx,
        "runs": api(store, "runs", {}),
        "snapshot": {rid: api(store, "snapshot", {"run": rid})},
        "rollouts": {rid: idx},
        "rolloutQueries": queries,
        "rollout": {rid: {str(r["i"]): api(store, "rollout", {"run": rid, "i": str(r["i"])}) for r in idx["rollouts"]}},
        "audit": {rid: {str(r["i"]): api(store, "audit", {"run": rid, "i": str(r["i"])}) for r in idx["rollouts"]}},
        "trace": {rid: api(store, "trace", {"run": rid})},
    }
    scratch = tmp_path / "node-qa"
    scratch.mkdir()
    app_js = scratch / "app.js"
    data_json = scratch / "data.json"
    harness = scratch / "qa.js"
    app_js.write_text(static_text("app.js"), encoding="utf-8")
    data_json.write_text(json.dumps(payload), encoding="utf-8")
    harness.write_text(QA_WORKBENCH_DOM_HARNESS, encoding="utf-8")
    done = subprocess.run([NODE, str(harness), str(app_js), str(data_json)],
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and "QA_WORKBENCH_DOM_OK" in done.stdout, done.stdout + done.stderr
    # Static CSS guards for R2-1 (.matrix overflow-x: auto + .cells flex-wrap: wrap) and R2-2 (overscroll-behavior).
    css = static_text("style.css")
    assert ".matrix {" in css and "overflow-x: auto" in css.split(".matrix {")[1].split("}")[0]
    assert ".cells {" in css and "flex-wrap: wrap" in css.split(".cells {")[1].split("}")[0]
    assert "overscroll-behavior: contain" in css.split(".tokens {")[1].split("}")[0]
    assert "overscroll-behavior: contain" in css.split(".outliers-scroll {")[1].split("}")[0]


def test_lazy_api_routes_skip_token_audit_until_audit_is_requested(tmp_path, monkeypatch):
    """Cold ``/api/runs``, ``/api/snapshot``, bare ``/api/rollouts?run=``, ``/api/rollouts?limit=N``
    and ``/api/rollout`` never open ``token_audit.jsonl``; requesting ``/api/rollouts?audited=1&sort=...``
    or ``/api/audit`` lazily indexes only the selected run without bumping ``snapshot.version``; and
    non-audit ``/api/rollouts`` stays consistent (``audit == []``) before and after lazy indexing."""
    from mint_cookbook.obs.viewer import store as store_module

    runs = tmp_path / "runs"
    for rid, spike in (("run-a", -9.5), ("run-b", -4.0)):
        with RunWriter(runs / rid) as w:
            w.write_run(mode="sync", model="m")
            w.log_metrics({
                "critic/rewards/mean": 0.5, "math/num_graded": 2,
                "train_infer_mismatch/k3_kl": 0.05, "timing_s/train": 1.0,
            }, step=1)
            w.log_eval({"pass_at_1": 0.5, "num_total": 2, "num_attempts": 2}, step=0)
            for slot, delta in enumerate((-0.05, spike)):
                w.log_rollout({
                    "step": 1, "rollout_id": f"{rid}/r{slot}", "reward": float(slot),
                    "segments": [{"index": 0, "turns": [{"response_text": f"ans {slot}"}]}],
                })
                w.log_token_audit({
                    "step": 1, "rollout_id": f"{rid}/r{slot}", "segment_index": 0, "num_segments": 1,
                    "token_ids": [1, 2, 3], "token_texts": ["p", "a", "!"],
                    "action_mask": [0, 1, 1], "weights": [None, 1.0, 1.0],
                    "behavior_logprobs": [None, -0.5, -1.0],
                    "trainer_logprobs": [None, -0.5, -1.0 + delta],
                })

    opened: list[tuple[str, str]] = []
    real_open = store_module.Path.open

    def spy_open(path, *args, **kwargs):
        if path.parent.parent == runs:
            opened.append((path.parent.name, path.name))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(store_module.Path, "open", spy_open)
    store = RunStore(runs)

    # 1. /api/runs: exact rollout count via binary newline scan, never opens token_audit.jsonl.
    listing = api(store, "runs", {})
    assert [r["id"] for r in listing["runs"]] == ["run-a", "run-b"]
    assert all(isinstance(r["rollouts"], int) and r["rollouts"] == 2 for r in listing["runs"])
    assert not any(fname == "token_audit.jsonl" for _, fname in opened), opened

    # 2. Bare /api/rollouts?run=run-a (Trajectories tab): loads rollouts only, never opens token_audit.jsonl.
    opened.clear()
    bare_before = api(store, "rollouts", {"run": "run-a"})
    assert len(bare_before["rollouts"]) == 2
    assert all(r["audit"] == [] and r["audit_summary"] is None for r in bare_before["rollouts"])
    assert not any(fname == "token_audit.jsonl" for _, fname in opened), opened
    assert not any(rid == "run-b" for rid, _ in opened), opened

    # 3. /api/snapshot: never opens token_audit.jsonl, yet reports token_audit bytes > 0.
    opened.clear()
    snap = api(store, "snapshot", {"run": "run-a"})
    assert snap["kpis"]["rollouts"] == 2
    assert snap["files"]["token_audit"]["bytes"] > 0 and snap["files"]["token_audit"]["rows"] == 0
    assert not any(fname == "token_audit.jsonl" for _, fname in opened), opened

    # 4. /api/rollouts?limit=1 (recent, not audited=1) and /api/rollout: still never open token_audit.jsonl.
    opened.clear()
    recent = api(store, "rollouts", {"run": "run-a", "limit": "1"})
    assert len(recent["rollouts"]) == 1 and recent["total"] == 2 and recent["rollouts"][0]["audit"] == []
    assert api(store, "rollout", {"run": "run-a", "i": "1"})["rollout_id"] == "run-a/r1"
    assert not any(fname == "token_audit.jsonl" for _, fname in opened), opened

    # 5. /api/rollouts?audited=1&sort=max_abs_diff lazily indexes ONLY run-a/token_audit.jsonl.
    opened.clear()
    ranked = api(store, "rollouts", {"run": "run-a", "audited": "1", "sort": "max_abs_diff"})
    assert ranked["total"] == 2 and ranked["rollouts"][0]["rollout_id"] == "run-a/r1"
    assert ranked["rollouts"][0]["audit_summary"]["spike_pos"] == 2
    assert ranked["rollouts"][0]["audit_summary"]["max_abs_diff"] == pytest.approx(9.5)
    assert ("run-a", "token_audit.jsonl") in opened
    assert not any(rid == "run-b" for rid, _ in opened), opened

    # Snapshot version stays unchanged after pure lazy indexing (no redundant 8MB client refetch).
    assert api(store, "snapshot", {"run": "run-a", "since": snap["version"]})["unchanged"] is True

    # P2-c: Non-audit /api/rollouts stays consistent (audit == []) even after token_audit is indexed.
    bare_after = api(store, "rollouts", {"run": "run-a"})
    assert all(r["audit"] == [] and r["audit_summary"] is None for r in bare_after["rollouts"])
    recent_after = api(store, "rollouts", {"run": "run-a", "limit": "2"})
    assert all(r["audit"] == [] and r["audit_summary"] is None for r in recent_after["rollouts"])

    # 6. /api/audit returns per-segment stats and outliers for the worst rollout.
    audit_payload = api(store, "audit", {"run": "run-a", "i": str(ranked["rollouts"][0]["i"])})
    assert len(audit_payload["segments"]) == 1
    assert audit_payload["segments"][0]["stats"]["top_abs_pos"] == 2

    # 7. Overview DOM with lazy unindexed snapshot (rows=0, bytes>0) still enables click-to-audit drill-down,
    #    and .pnote carries a title attribute with full text (P2-d).
    from .js_templates import NODE

    if NODE is not None:
        lazy_bundle = {
            "runs": listing,
            "snapshot": {"run-a": snap},
            "rollouts": {"run-a": ranked},
            "rollout": {"run-a": {}},
            "audit": {"run-a": {str(ranked["rollouts"][0]["i"]): audit_payload}},
            "trace": {"run-a": {"traceEvents": []}},
            "csv": {"run-a": "step\n"},
            "exported_at": 1_700_000_000,
        }
        drawn = render_states(static_text("app.js"), lazy_bundle, ["#tab=overview&run=run-a"], tmp_path / "node-lazy")
        assert drawn is not None and drawing_problems(drawn) == []
        ov_html = drawn["out"]["#tab=overview&run=run-a"]["page"]
        assert "Click point to inspect worst token in Token Audit" in ov_html
        assert 'data-drill="audit"' in ov_html
        assert 'data-act="drillcard"' in ov_html
        assert '<div class="pnote" title="' in ov_html


def test_mixed_eval_metric_compare_never_mislabels_exact_match_as_pass_at_1_in_dom(tmp_path):
    """P1-2 & P2-d: Comparing a ``k=1`` run (``eval pass@1``) with a ``k=8`` run (``eval exact match (all)``)
    must keep their real metric labels distinct in both the panel legend and hover tooltip, while
    same-metric Compare (``k=1`` vs ``k=1``) still overlays under the shared label."""
    from .js_templates import NODE

    if NODE is None:
        return
    runs = tmp_path / "runs"
    with RunWriter(runs / "run-k1-a") as w:
        w.write_run(mode="sync", model="m")
        w.log_eval({"eval_k": 1, "num_total": 87, "math/num_graded": 87.0,
                    "pass_at_1": 0.80, "math/exact_match_rate": 0.80}, step=0)
        w.log_metrics({"critic/rewards/mean": 0.5, "timing_s/train": 1.0}, step=1)
    with RunWriter(runs / "run-k1-b") as w:
        w.write_run(mode="sync", model="m")
        w.log_eval({"eval_k": 1, "num_total": 87, "math/num_graded": 87.0,
                    "pass_at_1": 0.75, "math/exact_match_rate": 0.75}, step=0)
        w.log_metrics({"critic/rewards/mean": 0.45, "timing_s/train": 1.0}, step=1)
    with RunWriter(runs / "run-k8") as w:
        w.write_run(mode="sync", model="m")
        w.log_eval({"eval_k": 8, "num_total": 34, "num_attempts": 272, "math/num_graded": 272.0,
                    "pass_at_1": 0.5882352941176471, "math/exact_match_rate": 0.7095588235294118}, step=0)
        w.log_metrics({"critic/rewards/mean": 0.54, "timing_s/train": 1.0}, step=1)

    store = RunStore(runs)
    rids = ("run-k1-a", "run-k1-b", "run-k8")
    bundle = {
        "runs": api(store, "runs", {}),
        "snapshot": {rid: api(store, "snapshot", {"run": rid}) for rid in rids},
        "rollouts": {rid: api(store, "rollouts", {"run": rid}) for rid in rids},
        "rollout": {rid: {} for rid in rids},
        "audit": {rid: {} for rid in rids},
        "trace": {rid: {"traceEvents": []} for rid in rids},
        "csv": {rid: "step\n" for rid in rids},
        "exported_at": 1_700_000_000,
    }
    mixed = "#tab=overview&run=run-k1-a&cmp=run-k8"
    same = "#tab=overview&run=run-k1-a&cmp=run-k1-b"
    drawn = render_states(static_text("app.js"), bundle, [mixed, same], tmp_path / "node-cmp")
    assert drawn is not None and drawing_problems(drawn) == []

    # Mixed compare: legend carries both labels, tooltip puts run-k8 under eval exact match (all), not eval pass@1.
    mixed_page = drawn["out"][mixed]["page"]
    assert "eval pass@1" in mixed_page and "eval exact match (all)" in mixed_page
    assert '<div class="pnote" title="' in mixed_page
    learning_tip = next(t for t in drawn["out"][mixed]["tips"] if "Learning curve" in t and "run-k8" in t)
    assert "eval exact match (all)" in learning_tip
    # run-k8 must appear AFTER "eval exact match (all)", never nested under "eval pass@1" before it.
    assert (learning_tip.index("eval pass@1")
            < learning_tip.index("eval exact match (all)")
            < learning_tip.index("run-k8"))
    assert "71%" in learning_tip

    # Same-metric compare: run-k1-b pairs under shared eval pass@1 with no extra label.
    same_page = drawn["out"][same]["page"]
    assert "eval pass@1" in same_page and "eval exact match (all)" not in same_page
    same_tip = next(t for t in drawn["out"][same]["tips"] if "Learning curve" in t and "run-k1-b" in t)
    assert "eval pass@1" in same_tip and "75%" in same_tip


ZOOM_AND_OVERLAY_DOM_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const [appPath, dataPath] = process.argv.slice(2);
const data = JSON.parse(fs.readFileSync(dataPath, "utf8"));
let stageIndex = 0;

const VOID = new Set([
  "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
]);
const decode = (s) => s.replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)));
class El {
  constructor(tag, attrs = {}) {
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.dataset = {};
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this.style = {};
    this.hidden = false;
    this.open = false;
    this.checked = false;
    this.disabled = false;
    this.value = "";
    this.scrollTop = 0;
    this.scrollLeft = 0;
    this.scrollWidth = 1000;
    this.selectionStart = 0;
    this.selectionEnd = 0;
    for (const [k, v] of Object.entries(attrs)) this.setAttribute(k, v);
  }
  get id() { return this.attrs.id || ""; }
  set id(v) { this.attrs.id = String(v); }
  get isConnected() {
    for (let cur = this; cur; cur = cur.parentNode) if (cur === body) return true;
    return false;
  }
  get className() { return this.attrs.class || ""; }
  set className(v) { this.attrs.class = String(v); }
  get type() { return this.attrs.type || ""; }
  setAttribute(name, value) {
    const val = value === "" ? "" : String(value);
    this.attrs[name] = val;
    if (name.startsWith("data-")) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = val;
    }
    if (name === "open") this.open = true;
    if (name === "checked") this.checked = true;
    if (name === "disabled") this.disabled = true;
    if (name === "value") this.value = val;
    if (name === "hidden") this.hidden = true;
  }
  getAttribute(name) { return Object.hasOwn(this.attrs, name) ? this.attrs[name] : null; }
  append(child) { child.parentNode = this; this.children.push(child); }
  insertBefore(child, ref) {
    child.parentNode = this;
    const at = ref ? this.children.indexOf(ref) : -1;
    if (at >= 0) this.children.splice(at, 0, child);
    else this.children.push(child);
  }
  contains(node) {
    for (let cur = node; cur; cur = cur.parentNode) if (cur === this) return true;
    return false;
  }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  set textContent(v) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    this._text = String(v);
  }
  get innerHTML() { return this.children.map((c) => c.outerHTML).join("") || this._text; }
  get outerHTML() {
    const t = this.tagName.toLowerCase();
    const a = Object.entries(this.attrs).map(([k, v]) => v === "" ? ` ${k}` : ` ${k}="${v}"`).join("");
    if (VOID.has(t)) return `<${t}${a} />`;
    return `<${t}${a}>${this.innerHTML}</${t}>`;
  }
  set innerHTML(html) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    this._text = "";
    const stack = [this];
    const re = /<\/([a-zA-Z0-9-]+)>|<([a-zA-Z0-9-]+)([^>]*?)(\/)?>|([^<]+)/g;
    let m;
    while ((m = re.exec(String(html))) !== null) {
      if (m[1]) {
        if (stack.length > 1) {
          const closed = stack.pop();
          if (closed.tagName === "SELECT") {
            const sel = closed.children.find((c) => Object.hasOwn(c.attrs, "selected")) || closed.children[0];
            if (sel) closed.value = sel.value;
          }
        }
      } else if (m[2]) {
        const tag = m[2].toLowerCase(), rawAttrs = m[3] || "", selfClose = Boolean(m[4]) || VOID.has(tag);
        const attrs = {};
        for (const am of rawAttrs.matchAll(/([a-zA-Z0-9_:-]+)(?:="([^"]*)")?/g)) {
          attrs[am[1]] = am[2] !== undefined ? decode(am[2]) : "";
        }
        const el = new El(tag, attrs);
        stack[stack.length - 1].append(el);
        if (!selfClose) stack.push(el);
      } else if (m[5]) {
        stack[stack.length - 1]._text += decode(m[5]);
      }
    }
    if (this.tagName === "SELECT") {
      const sel = this.children.find((c) => Object.hasOwn(c.attrs, "selected")) || this.children[0];
      if (sel) this.value = sel.value;
    }
  }
  matches(selector) {
    const sel = selector.trim();
    if (sel.includes(",")) return sel.split(",").some((s) => this.matches(s));
    const parts = sel.split(/\s+/);
    if (parts.length > 1) {
      if (!this.matches(parts[parts.length - 1])) return false;
      let anc = this.parentNode;
      for (let i = parts.length - 2; i >= 0; i -= 1) {
        while (anc && !anc.matches(parts[i])) anc = anc.parentNode;
        if (!anc) return false;
        anc = anc.parentNode;
      }
      return true;
    }
    let rem = sel;
    const tagM = rem.match(/^([a-zA-Z0-9-]+)/);
    if (tagM) { if (this.tagName !== tagM[1].toUpperCase()) return false; rem = rem.slice(tagM[0].length); }
    for (const idM of rem.matchAll(/#([a-zA-Z0-9_-]+)/g)) if (this.id !== idM[1]) return false;
    for (const clsM of rem.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
      if (!this.className.split(/\s+/).includes(clsM[1])) return false;
    }
    for (const attrM of rem.matchAll(/\[([a-zA-Z0-9_-]+)(?:=['"]([^'"]*)['"])?\]/g)) {
      if (!Object.hasOwn(this.attrs, attrM[1])) return false;
      if (attrM[2] !== undefined && this.attrs[attrM[1]] !== attrM[2]) return false;
    }
    return true;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (n) => { for (const c of n.children) { if (c.matches(selector)) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  closest(selector) {
    for (let cur = this; cur; cur = cur.parentNode) if (cur.matches(selector)) return cur;
    return null;
  }
  focus() { document.activeElement = this; }
  blur() { if (document.activeElement === this) document.activeElement = null; }
  setSelectionRange(a, b) { this.selectionStart = a; this.selectionEnd = b; }
  getBoundingClientRect() {
    if (this.dataset.zoom === "1") return { left: 0, top: 0, width: 960, height: 460 };
    if (this.dataset.chart) return { left: 0, top: 0, width: 320, height: 150 };
    return { left: 0, top: 0, width: 460, height: 200 };
  }
}

const body = new El("body");
const topIds = [
  "run", "compare", "compare-label", "compare-list", "tabs", "auto", "refresh",
  "fresh", "theme", "alert", "page", "foot", "tip", "toast",
];
const topNodes = Object.fromEntries(topIds.map((id) => [id, new El(id === "run" ? "select" : "div", { id })]));
for (const el of Object.values(topNodes)) body.append(el);
topNodes.auto.setAttribute("data-act", "auto");
const listeners = { document: {}, window: {} };
let intervalFn = null;
const storage = {};

const document = {
  readyState: "complete", hidden: false, activeElement: null,
  documentElement: { dataset: {}, style: { setProperty() {} } },
  body,
  getElementById(id) { return topNodes[id] || body.querySelector(`#${id}`); },
  querySelector(sel) { return body.querySelector(sel); },
  querySelectorAll(sel) { return body.querySelectorAll(sel); },
  addEventListener(type, fn) { (listeners.document[type] ||= []).push(fn); },
  createElement(tag) { return new El(tag); },
};
const location = { search: "", hash: data.initialHash };
const window = {
  innerWidth: 1400, innerHeight: 900, scrollX: 0, scrollY: 0,
  scrollTo(x, y) { window.scrollX = x; window.scrollY = y; },
  getSelection() { return { isCollapsed: true, toString: () => "" }; },
  addEventListener(type, fn) { (listeners.window[type] ||= []).push(fn); },
};
async function fetchStub(url) {
  const u = new URL(url, "http://viewer.example");
  const route = u.pathname.replace(/^\/api\//, "");
  const st = data.stages[stageIndex];
  let payload;
  if (route === "runs") payload = st.runs;
  else {
    const runId = u.searchParams.get("run");
    if (route === "snapshot") {
      const snap = st.snapshot[runId];
      payload = u.searchParams.get("since") === snap.version ? { unchanged: true, version: snap.version } : snap;
    } else if (route === "rollouts") payload = st.rollouts[runId];
    else if (route === "rollout") payload = st.rollout[runId][u.searchParams.get("i")];
    else if (route === "audit") payload = st.audit[runId][u.searchParams.get("i")];
    else if (route === "trace") payload = st.trace[runId];
    else throw new Error("unexpected route: " + route);
  }
  return { ok: true, status: 200, json: async () => payload, text: async () => String(payload) };
}
const sandbox = {
  document, window, location, fetch: fetchStub,
  history: { replaceState(_s, _t, url) { location.hash = String(url); } },
  localStorage: {
    getItem(k) { return Object.hasOwn(storage, k) ? storage[k] : null; },
    setItem(k, v) { storage[k] = String(v); },
  },
  setInterval(fn) { intervalFn = fn; }, setTimeout() {}, clearTimeout() {},
  requestAnimationFrame(fn) { fn(); },
  URLSearchParams, console, navigator: {}, URL, Blob: function () {},
};
vm.createContext(sandbox);
const errors = [];
process.on("unhandledRejection", (e) => errors.push(String((e && e.stack) || e)));
const settle = async () => { for (let i = 0; i < 40; i += 1) await new Promise((r) => setImmediate(r)); };
const fire = async (target, type, extra = {}) => {
  for (const fn of listeners.document[type] || []) fn({ target, preventDefault() {}, ...extra });
  await settle();
};
const press = async (key, extra = {}) => fire(document.activeElement || document.body, "keydown", { key, ...extra });
const autoTick = async () => { for (let i = 0; i < 5; i += 1) intervalFn(); await settle(); };
const assert = (cond, msg) => { if (!cond) throw new Error("ASSERT FAILED: " + msg); };

(async () => {
  vm.runInContext(fs.readFileSync(appPath, "utf8"), sandbox, { filename: "app.js" });
  await settle();

  if (data.mode === "zoom") {
    // 1. All 6 Overview panels have zoom-btn; non-drillable SVGs have data-zoomable="1"; drift keeps data-drill.
    const panelBtns = topNodes.page.querySelectorAll('.panel button.zoom-btn[data-act="zoom"][data-zkind="panel"]');
    assert(panelBtns.length === 6, "expected 6 panel zoom buttons, got " + panelBtns.length);
    const learningSvg = topNodes.page.querySelector('svg[data-panel="learning"]');
    const driftSvg = topNodes.page.querySelector('svg[data-panel="drift"]');
    assert(learningSvg.dataset.zoomable === "1", "learning SVG must be data-zoomable=1");
    assert(driftSvg.dataset.drill === "audit" && driftSvg.dataset.zoomable === undefined,
      "drift SVG must keep data-drill=audit and not data-zoomable=1");

    // 2. Single-click non-drillable SVG opens #zoom-modal mounted directly on document.body (OUTSIDE #page) at 960x460.
    await fire(learningSvg, "click", { clientX: 200, clientY: 100 });
    const modal = document.getElementById("zoom-modal");
    assert(modal && modal.parentNode === document.body && !topNodes.page.contains(modal),
      "#zoom-modal must mount on document.body outside #page");
    assert(modal.hidden === false, "#zoom-modal must be visible");
    const zoomSvg = modal.querySelector('svg[data-panel="learning"]');
    assert(zoomSvg && zoomSvg.getAttribute("viewBox") === "0 0 960 460",
      "zoomed panel SVG must render at 960x460: " + zoomSvg?.getAttribute("viewBox"));
    assert(modal.querySelector('button[data-act="ema"]') !== null, "lines panel modal must expose EMA toggle");

    // 3. Clickable legend pills toggle series visibility and all-hidden renders empty-state message.
    const zlegs = modal.querySelectorAll('button.zleg[data-act="zseries"]');
    assert(zlegs.length >= 2, "learning panel must have >= 2 legend pills");
    const pathsBefore = modal.querySelectorAll("svg path.pline").length;
    await fire(zlegs[0], "click");
    assert(modal.querySelectorAll('button.zleg[aria-pressed="false"]').length === 1,
      "first legend pill must toggle aria-pressed=false");
    assert(modal.querySelectorAll("svg path.pline").length < pathsBefore,
      "hiding a series must remove its path");
    for (const pill of modal.querySelectorAll('button.zleg[aria-pressed="true"]')) await fire(pill, "click");
    assert(modal.querySelector("svg").textContent.includes("All series hidden"),
      "hiding all series must show empty-state message inside SVG");
    // Re-show second series, keep first hidden.
    await fire(modal.querySelectorAll("button.zleg")[1], "click");
    assert(modal.querySelectorAll('button.zleg[aria-pressed="false"]').length === 1,
      "first series stays hidden while second is shown");

    // 4. Hover inside #zoom-modal draws crosshair + tooltip; 5s fromAuto refresh updates inner body in place,
    //    keeps outer .zoom-card identity, keeps hidden set, and restores crosshair without closing modal.
    const cardBefore = modal.querySelector(".zoom-card");
    const modalSvgBefore = modal.querySelector('svg[data-panel="learning"]');
    await fire(modalSvgBefore, "mousemove", { clientX: 480, clientY: 200 });
    assert(topNodes.tip.hidden === false && topNodes.tip.innerHTML.includes("Learning curve"),
      "hovering zoomed SVG must populate #tip");
    assert(modalSvgBefore.querySelector(".hover").innerHTML.includes('class="cross"'),
      "hovering zoomed SVG must draw crosshair");

    stageIndex = 1;
    await autoTick();
    assert(modal.hidden === false, "5s fromAuto refresh must NOT close #zoom-modal");
    assert(modal.querySelector(".zoom-card") === cardBefore,
      "5s fromAuto refresh must keep outer .zoom-card DOM node intact (zero flicker)");
    assert(modal.querySelectorAll('button.zleg[aria-pressed="false"]').length === 1,
      "5s fromAuto refresh must preserve S.zoom.hidden toggles");
    assert(modal.querySelector('svg[data-panel="learning"] .hover').innerHTML.includes('class="cross"'),
      "5s fromAuto refresh must preserve active hover crosshair");
    assert(modal.querySelector('svg[data-panel="learning"]').textContent.includes("4"),
      "5s fromAuto refresh must reflect newly logged step 4");

    // 5. Clicking inside .zoom-card does not close; clicking backdrop closes modal and restores focus to live opener
    //    even after page.innerHTML was rebuilt during 5s fromAuto refresh (P1-2).
    const oldLearningBtn = topNodes.page.querySelector('button.zoom-btn[data-zkey="learning"]');
    await fire(modal.querySelector(".zoom-head"), "click");
    assert(modal.hidden === false, "clicking inside .zoom-card must not close modal");
    await fire(modal, "click");
    assert(modal.hidden === true, "clicking .zoom-backdrop must close modal");
    assert(document.activeElement === oldLearningBtn && topNodes.page.contains(document.activeElement),
      "closing modal after 5s refresh must focus newly rendered opener button");

    // 6. Help + Zoom Esc stack order, Tab/Shift+Tab focus trap (P2-7), and opener restore after EMA rebuild (P1-2).
    const openerBtn = topNodes.page.querySelector('button.zoom-btn[data-zkey="learning"]');
    openerBtn.focus();
    await fire(openerBtn, "click");
    assert(modal.hidden === false, "zoom-btn click must open #zoom-modal");
    // Tab / Shift+Tab focus trap stays strictly inside #zoom-modal.
    const modalFocusables = modal.querySelectorAll("button");
    assert(modalFocusables.length >= 3, "expected >= 3 focusable buttons inside learning zoom modal");
    modalFocusables[modalFocusables.length - 1].focus();
    await press("Tab");
    assert(document.activeElement === modalFocusables[0],
      "Tab on last modal button must wrap to first modal button");
    await press("Shift+Tab".includes("Shift") ? "Tab" : "Tab", { shiftKey: true });
    assert(document.activeElement === modalFocusables[modalFocusables.length - 1],
      "Shift+Tab on first modal button must wrap to last modal button");
    // Toggle EMA inside modal -> rebuilds #page (detaching openerBtn), then Esc closes -> focuses NEW openerBtn!
    const emaInModal = modal.querySelector('button[data-act="ema"]');
    emaInModal.focus();
    await fire(emaInModal, "click");
    assert(modal.hidden === false && modal.contains(document.activeElement)
      && document.activeElement.dataset.act === "ema",
      "EMA toggle inside modal must keep focus on EMA button");
    await press("?");
    const helpModal = topNodes.page.querySelector("#help-modal");
    assert(helpModal && helpModal.hidden === false && helpModal.textContent.includes("\u2922"),
      "? must open #help-modal documenting zoom");
    await press("Escape");
    assert(helpModal.hidden === true && modal.hidden === false,
      "first Esc must close #help-modal while keeping #zoom-modal open");
    await press("Escape");
    assert(modal.hidden === true && document.activeElement !== document.body
      && document.activeElement !== openerBtn && topNodes.page.contains(document.activeElement)
      && document.activeElement.dataset.zkey === "learning",
      "second Esc after EMA rebuild must focus newly rendered learning zoom-btn, not detached node or BODY");

    // 7. P1-1: Real browser sequence click -> click -> dblclick on drift SVG drills to Token Audit and NEVER
    //    opens #zoom-modal on top of Token Audit; top-right zoom-btn opens zoom; clicking zoomed drift SVG drills.
    const driftNow = topNodes.page.querySelector('svg[data-panel="drift"]');
    await fire(driftNow, "click", { clientX: 250, clientY: 100 });
    await fire(driftNow, "click", { clientX: 250, clientY: 100 });
    await fire(driftNow, "dblclick", { clientX: 250, clientY: 100 });
    assert(location.hash.includes("tab=audit") && modal.hidden === true,
      "click->click->dblclick on drift SVG must land on Token Audit with #zoom-modal closed");
    await press("1");
    const driftZoomBtn = topNodes.page.querySelector('button.zoom-btn[data-zkind="panel"][data-zkey="drift"]');
    await fire(driftZoomBtn, "click");
    assert(modal.hidden === false && modal.querySelector('svg[data-panel="drift"][data-drill="audit"]') !== null,
      "drift zoom-btn must open zoom modal");
    const zoomedDrift = modal.querySelector('svg[data-panel="drift"][data-drill="audit"]');
    await fire(zoomedDrift, "click", { clientX: 480, clientY: 200 });
    assert(location.hash.includes("tab=audit") && modal.hidden === true,
      "clicking zoomed drift SVG must drill to Token Audit and close modal");

    // 8. Mini-charts (Explorer + Pinned): zoom-btn, 960x440 render, mismatch click->click->dblclick & modal drill.
    await press("1");
    await press("/");
    await press("Escape");
    const rewardPin = topNodes.page.querySelector('button.pin[data-metric="critic/rewards/mean"]');
    await fire(rewardPin, "click");
    const rewardZoomBtns = topNodes.page.querySelectorAll(
      'button.zoom-btn[data-zkind="chart"][data-zkey="critic/rewards/mean"]'
    );
    assert(rewardZoomBtns.length === 2, "pinned + explorer must each render zoom-btn for critic/rewards/mean");
    const rewardSvg = topNodes.page.querySelector('svg[data-chart="critic/rewards/mean"]');
    assert(rewardSvg.dataset.zoomable === "1", "non-drillable mini-chart must have data-zoomable=1");
    await fire(rewardSvg, "click", { clientX: 160, clientY: 80 });
    const zoomedReward = modal.querySelector('svg[data-chart="critic/rewards/mean"]');
    assert(modal.hidden === false && zoomedReward.getAttribute("viewBox") === "0 0 960 440",
      "mini-chart zoom must render at 960x440");
    await fire(modal.querySelector('button.zoom-close'), "click");
    assert(modal.hidden === true, "close button must close mini-chart modal");

    const k3Svg = topNodes.page.querySelector('svg[data-chart="train_infer_mismatch/k3_kl"]');
    assert(k3Svg.dataset.drill === "audit" && k3Svg.dataset.zoomable === undefined,
      "mismatch mini-chart must keep data-drill=audit");
    await fire(k3Svg, "click", { clientX: 160, clientY: 80 });
    await fire(k3Svg, "click", { clientX: 160, clientY: 80 });
    await fire(k3Svg, "dblclick", { clientX: 160, clientY: 80 });
    assert(location.hash.includes("tab=audit") && modal.hidden === true,
      "click->click->dblclick on mismatch mini-chart must drill to Token Audit with #zoom-modal closed");
    await press("1");
    const k3ZoomBtn = topNodes.page.querySelector(
      'button.zoom-btn[data-zkind="chart"][data-zkey="train_infer_mismatch/k3_kl"]'
    );
    await fire(k3ZoomBtn, "click");
    const zoomedK3 = modal.querySelector('svg[data-chart="train_infer_mismatch/k3_kl"][data-drill="audit"]');
    assert(modal.hidden === false && zoomedK3 !== null,
      "mismatch mini-chart zoom-btn must open zoom modal");
    await fire(zoomedK3, "click", { clientX: 480, clientY: 200 });
    assert(location.hash.includes("tab=audit") && modal.hidden === true,
      "clicking zoomed mismatch mini-chart must drill to Token Audit and close modal");

    // 9. Timeline Gantt zoom (P2-3 & P2-7): full-viewport data-zkind="gantt", 1x/2x/4x scale buttons,
    //    disambiguated Whole run focus, 9 ticks, g-bar tooltip, scale + scroll kept on 5s refresh.
    await press("4");
    const ganttBtn = topNodes.page.querySelector('button.zoom-btn[data-zkind="gantt"]');
    assert(ganttBtn !== null, "Timeline Spans header must render zoom-btn[data-zkind=gantt]");
    await fire(ganttBtn, "click");
    assert(modal.hidden === false && modal.querySelector('.zoom-card[data-zkind="gantt"]') !== null,
      "clicking Gantt zoom-btn must open full-viewport data-zkind=gantt modal");
    const gScrollEl = modal.querySelector(".zoom-gantt-scroll");
    assert(gScrollEl !== null && modal.querySelectorAll(".zoom-gantt-inner .g-axis .ticks span").length === 9,
      "zoomed Gantt must render scrollable container with 9 time ticks");
    assert(modal.querySelector(".zoom-gantt-inner").getAttribute("style") === "min-width:100%",
      "default Gantt scale must be 1x (min-width:100%)");
    // P2-7: Clicking Whole run inside Gantt modal keeps focus on Whole run (not Step N).
    const wholeBtn = modal.querySelector('button[data-act="gantt"][data-gantt="run"]');
    wholeBtn.focus();
    await fire(wholeBtn, "click");
    assert(document.activeElement && document.activeElement.dataset.gantt === "run",
      "clicking Whole run in Gantt modal must restore focus to Whole run, not Step N");
    // P2-3: 1x / 2x / 4x buttons scale .zoom-gantt-inner width and keep focus on clicked scale button.
    const x2Btn = modal.querySelector('button[data-act="gzoom"][data-gzoom="2"]');
    x2Btn.focus();
    await fire(x2Btn, "click");
    assert(modal.querySelector(".zoom-gantt-inner").getAttribute("style") === "min-width:200%"
      && document.activeElement.dataset.gzoom === "2",
      "clicking 2x must set min-width:200% and keep focus on 2x button");
    const x4Btn = modal.querySelector('button[data-act="gzoom"][data-gzoom="4"]');
    x4Btn.focus();
    await fire(x4Btn, "click");
    assert(modal.querySelector(".zoom-gantt-inner").getAttribute("style") === "min-width:400%",
      "clicking 4x must set min-width:400%");
    const gBar = modal.querySelector(".zoom-gantt-inner i.g-bar");
    assert(gBar && gBar.dataset.tip, "zoomed Gantt bars must carry data-tip");
    await fire(gBar, "mousemove", { clientX: 300, clientY: 250 });
    assert(topNodes.tip.hidden === false && topNodes.tip.innerHTML.length > 0,
      "hovering zoomed Gantt bar must show #tip");
    const gScrollNow = modal.querySelector(".zoom-gantt-scroll");
    gScrollNow.scrollLeft = 180;
    gScrollNow.scrollTop = 45;
    const gCardBefore = modal.querySelector(".zoom-card");
    stageIndex = 2;
    await autoTick();
    assert(modal.hidden === false && modal.querySelector(".zoom-card") === gCardBefore,
      "5s refresh in Gantt zoom must update in place without recreating card");
    const gScrollAfter = modal.querySelector(".zoom-gantt-scroll");
    assert(gScrollAfter.scrollLeft === 180 && gScrollAfter.scrollTop === 45,
      "5s refresh in Gantt zoom must preserve scroll: " + gScrollAfter.scrollLeft + "," + gScrollAfter.scrollTop);
    assert(modal.querySelector(".zoom-gantt-inner").getAttribute("style") === "min-width:400%",
      "5s refresh in Gantt zoom must preserve 4x horizontal zoom");
    await press("Escape");
    assert(modal.hidden === true && topNodes.page.contains(document.activeElement)
      && document.activeElement.dataset.zkind === "gantt",
      "Esc after Gantt 5s refresh must close modal and focus newly rendered Gantt zoom-btn");
    // Re-open and verify tab switch closes modal automatically.
    await fire(topNodes.page.querySelector('button.zoom-btn[data-zkind="gantt"]'), "click");
    assert(modal.hidden === false, "Gantt zoom re-opened");
    await fire(topNodes.tabs.querySelector('a[data-tab="overview"]'), "click");
    assert(modal.hidden === true && location.hash.includes("tab=overview"),
      "tab switch must automatically close zoom modal");
  } else if (data.mode === "overlay") {
    // 1. Top #compare-list lists ALL 11 other runs (no truncation) in priority order:
    //    checked -> running -> updated_at/started_at desc -> alphabetical.
    const cmpMenuIds = topNodes["compare-list"].querySelectorAll("input[data-cmp]").map((el) => el.dataset.cmp);
    assert(cmpMenuIds.length === 11, "#compare-list must list all 11 other runs, got " + cmpMenuIds.length);
    assert(cmpMenuIds[0] === "famous32-live" && cmpMenuIds[1] === "z-running-older",
      "running runs must sort ahead of finished runs: " + cmpMenuIds.slice(0, 4).join(","));
    assert(cmpMenuIds[2] === "famous32-recent-1" && cmpMenuIds[3] === "famous32-recent-2",
      "recent finished runs must sort by updated_at/started_at desc: " + cmpMenuIds.slice(0, 6).join(","));

    // 2. Collapsed .cmpset shows top 6 priority runs + interactive "+5 more" button (not static text).
    const collapsedIds = topNodes.page.querySelectorAll(".cmpset input[data-cmp]").map((el) => el.dataset.cmp);
    assert(collapsedIds.length === 6, "collapsed .cmpset must show 6 runs, got " + collapsedIds.length);
    assert(collapsedIds[0] === "famous32-live" && collapsedIds.includes("famous32-recent-1"),
      "collapsed preview must surface running & newest runs first: " + collapsedIds.join(","));
    assert(!topNodes.page.querySelector(".cmpset").textContent.includes("in Compare"),
      "static '+N in Compare' text must be replaced by toggle button");
    const moreBtn = topNodes.page.querySelector('button.cmp-more[data-act="toggle-cmpset"]');
    assert(moreBtn && moreBtn.getAttribute("aria-expanded") === "false" && moreBtn.textContent === "+5 more",
      "collapsed button must be +5 more with aria-expanded=false: " + moreBtn?.outerHTML);

    // 3. Clicking "+5 more" expands ALL 11 runs in place, restores focus to Show less (P2-5), and shows #cmp-filter.
    await fire(moreBtn, "click");
    const expandedBtn = topNodes.page.querySelector('button.cmp-more[data-act="toggle-cmpset"]');
    assert(expandedBtn && expandedBtn.getAttribute("aria-expanded") === "true"
      && expandedBtn.textContent === "Show less",
      "expanded button must show 'Show less' with aria-expanded=true");
    assert(document.activeElement === expandedBtn,
      "clicking +N more must restore focus to newly rendered Show less button");
    assert(topNodes.page.querySelectorAll(".cmpset input[data-cmp]").length === 11,
      "expanded .cmpset must show all 11 runs");
    const filterInput = topNodes.page.querySelector("#cmp-filter");
    assert(filterInput !== null, "expanded .cmpset with >8 runs must render #cmp-filter");

    // 4. Checking an old run promotes it to #0 (checked > running > recent).
    const oldBox = topNodes.page.querySelector('.cmpset input[data-cmp="async-50step-a"]');
    oldBox.checked = true;
    await fire(oldBox, "change");
    const afterCheckIds = topNodes.page.querySelectorAll(".cmpset input[data-cmp]").map((el) => el.dataset.cmp);
    assert(afterCheckIds[0] === "async-50step-a" && afterCheckIds[1] === "famous32-live"
      && afterCheckIds[2] === "z-running-older",
      "checked run must sort first ahead of running: " + afterCheckIds.slice(0, 4).join(","));

    // 5. Typing in #cmp-filter filters list and preserves focus + selection across typing AND 5s fromAuto refresh.
    //    Stage 1 also swaps updated_at of the two running runs (P2-4): order MUST NOT jitter!
    const fi = topNodes.page.querySelector("#cmp-filter");
    fi.focus();
    fi.value = "famous32";
    fi.selectionStart = 8;
    fi.selectionEnd = 8;
    await fire(fi, "input");
    const filteredIds = topNodes.page.querySelectorAll(".cmpset input[data-cmp]").map((el) => el.dataset.cmp);
    assert(filteredIds.length === 4 && filteredIds.every((id) => id.includes("famous32")),
      "filter 'famous32' must show 4 matching runs: " + filteredIds.join(","));
    assert(document.activeElement && document.activeElement.id === "cmp-filter"
      && document.activeElement.selectionStart === 8,
      "typing in #cmp-filter must preserve focus and cursor position");

    stageIndex = 1;
    await autoTick();
    assert(topNodes.page.querySelector('button.cmp-more').getAttribute("aria-expanded") === "true",
      "5s fromAuto refresh must keep .cmpset expanded");
    assert(topNodes.page.querySelector("#cmp-filter").value === "famous32",
      "5s fromAuto refresh must preserve S.cmpQuery");
    assert(document.activeElement && document.activeElement.id === "cmp-filter"
      && document.activeElement.selectionStart === 8 && document.activeElement.selectionEnd === 8,
      "5s fromAuto refresh must keep #cmp-filter focus and cursor");
    // P2-4: Swapped updated_at on running runs must NOT change running order in #compare-list or .cmpset!
    const cmpMenuAfterSwap = topNodes["compare-list"].querySelectorAll("input[data-cmp]").map((el) => el.dataset.cmp);
    assert(cmpMenuAfterSwap[0] === "async-50step-a" && cmpMenuAfterSwap[1] === "famous32-live"
      && cmpMenuAfterSwap[2] === "z-running-older",
      "swapping updated_at on running runs must keep started_at desc order: " + cmpMenuAfterSwap.slice(0, 4).join(","));

    // 6. Non-matching query shows empty hint, and clicking "Show less" collapses, clears filter, and restores focus.
    const fi2 = topNodes.page.querySelector("#cmp-filter");
    fi2.value = "no-such-exp";
    fi2.selectionStart = 11;
    fi2.selectionEnd = 11;
    await fire(fi2, "input");
    assert(topNodes.page.querySelector(".cmpset").textContent.includes("No runs match"),
      "unmatched query must show 'No runs match'");
    await fire(topNodes.page.querySelector('button.cmp-more[data-act="toggle-cmpset"]'), "click");
    const collapsedAgainBtn = topNodes.page.querySelector('button.cmp-more[data-act="toggle-cmpset"]');
    assert(collapsedAgainBtn.getAttribute("aria-expanded") === "false",
      "clicking Show less must collapse .cmpset");
    assert(document.activeElement === collapsedAgainBtn,
      "clicking Show less must restore focus to newly rendered +N more button");
    assert(topNodes.page.querySelector("#cmp-filter") === null,
      "collapsing .cmpset must hide #cmp-filter");
    const finalCollapsedIds = topNodes.page.querySelectorAll(".cmpset input[data-cmp]").map((el) => el.dataset.cmp);
    assert(finalCollapsedIds.length === 6 && finalCollapsedIds[0] === "async-50step-a"
      && finalCollapsedIds[1] === "famous32-live" && finalCollapsedIds[2] === "z-running-older",
      "collapsed .cmpset keeps checked + stable running order: " + finalCollapsedIds.join(","));
  } else if (data.mode === "ema") {
    const pathVariation = (dAttr) => {
      const ys = [...String(dAttr || "").matchAll(/,(-?[0-9.]+)/g)].map((m) => Number(m[1]));
      let total = 0;
      for (let i = 1; i < ys.length; i += 1) total += Math.abs(ys[i] - ys[i - 1]);
      return { n: ys.length, total };
    };
    const mainLinePath = (container, sel) => {
      const paths = container.querySelectorAll(sel).filter((p) => !p.className.split(/\s+/).includes("faint"));
      return paths[0]?.getAttribute("d") || "";
    };

    // 1. Initial state: EMA off, slider default 0.60, readout dimmed.
    await press("/");
    await press("Escape");
    const ovSlider = topNodes.page.querySelector('input[data-role="ema-smooth"]');
    assert(ovSlider && ovSlider.value === "0.60", "default slider value must be 0.60: " + ovSlider?.value);
    assert(topNodes.page.querySelector('[data-part="ema-val"]').textContent === "0.60",
      "default readout must be 0.60");
    assert(topNodes.page.querySelector('button[data-act="ema"]').getAttribute("aria-pressed") === "false",
      "EMA starts off");
    const rawPanelVar = pathVariation(mainLinePath(topNodes.page, 'svg[data-panel="learning"] path.pline')).total;
    const rawChartVar = pathVariation(
      mainLinePath(topNodes.page, 'svg[data-chart="critic/rewards/mean"] path.line')
    ).total;
    assert(rawPanelVar > 50 && rawChartVar > 50, "oscillating test data must have large variation");

    // 2. Dragging slider while EMA is off enables EMA when val > 0 and keeps the exact slider DOM node attached.
    ovSlider.focus();
    ovSlider.value = "0.60";
    await fire(ovSlider, "input");
    assert(ovSlider.isConnected === true && document.activeElement === ovSlider,
      "input event on Overview slider must keep exact slider node connected and focused");
    assert(topNodes.page.querySelector('input[data-role="ema-smooth"]') === ovSlider,
      "Overview slider DOM node must not be replaced during drag");
    assert(topNodes.page.querySelector('button[data-act="ema"]').getAttribute("aria-pressed") === "true",
      "dragging slider to >0 while EMA off must enable EMA");
    assert(topNodes.page.querySelectorAll('svg[data-panel="learning"] path.pline.faint').length === 1,
      "EMA enabled must draw faint raw line on panel");
    assert(topNodes.page.querySelectorAll('svg[data-chart="critic/rewards/mean"] path.line.faint').length === 1,
      "EMA enabled must draw faint raw line on explorer mini-chart");
    const midPanelVar = pathVariation(mainLinePath(topNodes.page, 'svg[data-panel="learning"] path.pline')).total;
    const midChartVar = pathVariation(
      mainLinePath(topNodes.page, 'svg[data-chart="critic/rewards/mean"] path.line')
    ).total;

    // Drag to 0.95 -> stronger smoothing, still same DOM node!
    ovSlider.value = "0.95";
    await fire(ovSlider, "input");
    assert(ovSlider.isConnected === true && document.activeElement === ovSlider,
      "second drag tick must keep slider connected and focused");
    assert(topNodes.page.querySelector('[data-part="ema-val"]').textContent === "0.95",
      "readout must update to 0.95");
    const heavyPanelVar = pathVariation(mainLinePath(topNodes.page, 'svg[data-panel="learning"] path.pline')).total;
    const heavyChartVar = pathVariation(
      mainLinePath(topNodes.page, 'svg[data-chart="critic/rewards/mean"] path.line')
    ).total;
    assert(rawPanelVar > midPanelVar && midPanelVar > heavyPanelVar,
      `panel smoothing must be monotonic: ${rawPanelVar} > ${midPanelVar} > ${heavyPanelVar}`);
    assert(rawChartVar > midChartVar && midChartVar > heavyChartVar,
      `chart() smoothing must be monotonic: ${rawChartVar} > ${midChartVar} > ${heavyChartVar}`);
    assert(JSON.parse(storage["mint-obs-ema"]).weight === 0.95 && JSON.parse(storage["mint-obs-ema"]).on === true,
      "EMA state must persist to localStorage");

    // Drag to 0.00 -> matches raw with no faint trace, still same DOM node!
    ovSlider.value = "0.00";
    await fire(ovSlider, "input");
    assert(ovSlider.isConnected === true && document.activeElement === ovSlider,
      "dragging to 0.00 must keep slider connected");
    assert(topNodes.page.querySelectorAll('svg[data-panel="learning"] path.pline.faint').length === 0,
      "w=0 must not draw faint raw trace");
    const zeroPanelVar = pathVariation(mainLinePath(topNodes.page, 'svg[data-panel="learning"] path.pline')).total;
    assert(Math.abs(zeroPanelVar - rawPanelVar) < 1e-6, "w=0 must match raw curve");

    // 3. Open #zoom-modal on panel -> drag modal slider, check monotonic smoothing & Overview sync & 5s refresh.
    ovSlider.value = "0.60";
    await fire(ovSlider, "input");
    await fire(topNodes.page.querySelector('button.zoom-btn[data-zkey="learning"]'), "click");
    const modal = document.getElementById("zoom-modal");
    const mSlider = modal.querySelector('input[data-role="ema-smooth"]');
    assert(mSlider && mSlider.value === "0.60", "panel zoom modal must show synced EMA slider");
    const modalMidVar = pathVariation(mainLinePath(modal, 'svg[data-panel="learning"] path.pline')).total;
    mSlider.focus();
    mSlider.value = "0.95";
    await fire(mSlider, "input");
    assert(mSlider.isConnected === true && document.activeElement === mSlider,
      "dragging modal slider must keep modal slider connected and focused");
    assert(ovSlider.value === "0.95" && topNodes.page.querySelector('[data-part="ema-val"]').textContent === "0.95",
      "dragging modal slider must sync Overview slider and readout");
    const modalHeavyVar = pathVariation(mainLinePath(modal, 'svg[data-panel="learning"] path.pline')).total;
    assert(modalMidVar > modalHeavyVar,
      `modal panel smoothing must decrease variation: ${modalMidVar} > ${modalHeavyVar}`);

    // 5s fromAuto refresh while modal slider is focused keeps exact slider node + 0.95 synced across both!
    stageIndex = 1;
    await autoTick();
    assert(mSlider.isConnected === true && document.activeElement === mSlider,
      "5s fromAuto refresh must not detach focused modal EMA slider");
    assert(modal.querySelector('[data-part="ema-val"]').textContent === "0.95"
      && topNodes.page.querySelector('input[data-role="ema-smooth"]').value === "0.95",
      "5s fromAuto refresh must preserve 0.95 and sync Overview & modal sliders");
    assert(modal.querySelector('svg[data-panel="learning"]').textContent.includes("7"),
      "5s fromAuto refresh must render newly logged step 7 in zoomed panel");
    await press("Escape");
    assert(modal.hidden === true, "Escape while modal range slider focused must close #zoom-modal");

    // 4. Open #zoom-modal on data-zkind="chart" -> exposes EMA slider and smooths monotonically.
    await fire(topNodes.page.querySelector('button.zoom-btn[data-zkind="chart"][data-zkey="critic/rewards/mean"]'),
      "click");
    const cSlider = modal.querySelector('input[data-role="ema-smooth"]');
    assert(cSlider && cSlider.value === "0.95", "chart zoom modal must show synced EMA slider at 0.95");
    const cHeavy = pathVariation(mainLinePath(modal, 'svg[data-chart="critic/rewards/mean"] path.line')).total;
    cSlider.focus();
    cSlider.value = "0.60";
    await fire(cSlider, "input");
    assert(cSlider.isConnected === true && document.activeElement === cSlider,
      "dragging chart modal slider must keep node attached");
    const cMid = pathVariation(mainLinePath(modal, 'svg[data-chart="critic/rewards/mean"] path.line')).total;
    cSlider.value = "0.00";
    await fire(cSlider, "input");
    const cRaw = pathVariation(mainLinePath(modal, 'svg[data-chart="critic/rewards/mean"] path.line')).total;
    assert(cRaw > cMid && cMid > cHeavy,
      `chart zoom modal smoothing must be monotonic: ${cRaw} > ${cMid} > ${cHeavy}`);
  }

  assert(errors.length === 0, "unexpected errors: " + errors.join("; "));
  console.log("ZOOM_OVERLAY_DOM_OK");
})().catch((err) => { console.error(err.stack || err); process.exit(1); });
"""


def test_chart_zoom_lightbox_panels_charts_gantt_and_live_refresh_in_dom(tmp_path):
    """Real Node DOM test for click-to-zoom lightbox across all 6 Overview panels, Pinned & Explorer
    mini-charts, and Timeline Gantt spans: high-DPI viewBox rendering, series legend toggles + all-hidden
    empty state, hover crosshair/tooltip, 5s fromAuto in-place refresh without flicker or scroll loss,
    zero-conflict drillable SVG single-click vs dblclick/modal drill, and Help/Zoom Esc stack + focus restore."""
    from mint_cookbook.obs.trace import TraceRecorder

    from .js_templates import NODE

    if NODE is None:
        return

    def build_stage(root, num_steps: int, extra_span: bool = False):
        run_dir = root / "zoom-run"
        with RunWriter(run_dir) as w:
            w.write_run(mode="sync", model="demo/model", config={"total_steps": 10})
            w.log_eval({"pass_at_1": 0.4, "task/eval_a_accuracy": 0.3, "task/eval_b_accuracy": 0.5}, step=0)
            for step in range(1, num_steps + 1):
                w.log_metrics({
                    "critic/rewards/mean": 0.3 + 0.1 * step,
                    "val/pass_at_1": 0.35 + 0.08 * step,
                    "task/eval_a_accuracy": 0.3 + 0.05 * step,
                    "task/eval_b_accuracy": 0.45 + 0.06 * step,
                    "response_length/mean": 200.0 + 20 * step,
                    "response_length/clip_ratio": 0.05,
                    "rollout_corr/k3_kl": 0.01 * step,
                    "train_infer_mismatch/k3_kl": 0.02 * step,
                    "train_infer_mismatch/max_abs_logp_diff": 2.0 * step,
                    "rollout_corr/rollout_is_eff_sample_size": 0.92,
                    "timing_s/rollout": 3.0, "timing_s/train": 1.5, "timing_s/publish": 0.5, "timing_s/step": 5.0,
                }, step=step)
                for slot in (0, 1):
                    rid = f"r-{step}-{slot}"
                    w.log_rollout({
                        "step": step, "group_id": f"g@{step}", "task_id": f"t{step}", "rollout_id": rid,
                        "reward": float(slot), "outcome": {"status": "verdict"},
                        "segments": [{"index": 0, "turns": []}],
                    })
                    w.log_token_audit({
                        "step": step, "rollout_id": rid, "segment_index": 0, "num_segments": 1,
                        "token_ids": [1, 2, 3], "token_texts": ["p", "a", "!"],
                        "action_mask": [0, 1, 1], "weights": [None, 1.0, 1.0],
                        "behavior_logprobs": [None, -0.5, -1.0],
                        "trainer_logprobs": [None, -0.52, -1.0 - 2.0 * step],
                        "ratios": [None, 0.98, 0.1], "mis_masked": [None, False, True],
                    })
        tr = TraceRecorder.in_run_dir(run_dir)
        tr.complete("step", "step", 0.0, 5.0, step=1)
        tr.complete("rollout", "rollout", 0.0, 3.0, step=1, slot=0)
        tr.complete("train", "trainer", 3.0, 4.5, step=1)
        if extra_span:
            tr.complete("publish", "publish", 4.5, 5.2, step=1)
        store = RunStore(root)
        rid = "zoom-run"
        idx = api(store, "rollouts", {"run": rid, "audited": "1", "sort": "max_abs_diff"})
        return {
            "runs": api(store, "runs", {}),
            "snapshot": {rid: api(store, "snapshot", {"run": rid})},
            "rollouts": {rid: idx},
            "rollout": {rid: {str(r["i"]): api(store, "rollout", {"run": rid, "i": str(r["i"])})
                              for r in idx["rollouts"]}},
            "audit": {rid: {str(r["i"]): api(store, "audit", {"run": rid, "i": str(r["i"])})
                            for r in idx["rollouts"]}},
            "trace": {rid: api(store, "trace", {"run": rid})},
        }

    stages = [
        build_stage(tmp_path / "s0", 3, extra_span=False),
        build_stage(tmp_path / "s1", 4, extra_span=False),
        build_stage(tmp_path / "s2", 4, extra_span=True),
    ]
    scratch = tmp_path / "node-zoom"
    scratch.mkdir()
    (scratch / "app.js").write_text(static_text("app.js"), encoding="utf-8")
    (scratch / "data.json").write_text(json.dumps({
        "mode": "zoom", "initialHash": "#tab=overview&run=zoom-run", "stages": stages,
    }), encoding="utf-8")
    (scratch / "run.js").write_text(ZOOM_AND_OVERLAY_DOM_HARNESS, encoding="utf-8")
    done = subprocess.run([NODE, str(scratch / "run.js"), str(scratch / "app.js"), str(scratch / "data.json")],
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and "ZOOM_OVERLAY_DOM_OK" in done.stdout, done.stdout + done.stderr

    css = static_text("style.css")
    assert "z-index: 60" in css.split("#tip {")[1].split("}")[0]
    assert "z-index: 45" in css.split(".zoom-backdrop {")[1].split("}")[0]
    assert "z-index: 50" in css.split(".help-backdrop {")[1].split("}")[0]
    assert 'svg[data-zoomable="1"] { cursor: zoom-in; }' in css
    assert "position: relative" in css.split(".phead {")[1].split("}")[0]
    assert "padding-right: 28px" in css.split(".phead {")[1].split("}")[0]
    assert ".phead .zoom-btn { position: absolute; top: 0; right: 0; }" in css
    assert '.zoom-card[data-zkind="gantt"] {' in css
    gantt_card_css = css.split('.zoom-card[data-zkind="gantt"] {')[1].split("}")[0]
    assert "width: calc(100vw - 32px)" in gantt_card_css and "max-width: none" in gantt_card_css
    assert "height: calc(100vh - 32px)" in gantt_card_css
    assert "transform: scale" not in css


def test_overview_overlay_cmpset_expand_priority_sort_filter_and_refresh_in_dom(tmp_path):
    """Real Node DOM test for Overview Overlay (.cmpset) expand/collapse (+N more / Show less),
    priority sorting (checked -> running -> updated_at/started_at desc -> alphabetical), top #compare-list
    completeness, inline search filter (#cmp-filter) when >8 runs, and state/focus retention across 5s refresh."""
    import os

    from .js_templates import NODE

    if NODE is None:
        return

    def build_overlay_stage(root, step_count: int, swap_running_updated: bool = False):
        # 12 runs total: 1 active + 11 candidates (2 running, 3 newer finished, 6 older alphabetically-first).
        z_run_ts = 1_900_000_900.0 if swap_running_updated else 1_900_000_100.0
        f_run_ts = 1_900_000_100.0 if swap_running_updated else 1_900_000_500.0
        specs = [
            ("active-run", "finished", 2_000_000_900.0, "2026-12-25T20:00:00Z"),
            ("async-50step-a", "finished", 1_700_000_100.0, "2026-01-01T01:00:00Z"),
            ("async-50step-b", "finished", 1_700_000_200.0, "2026-01-01T02:00:00Z"),
            ("async-50step-c", "finished", 1_700_000_300.0, "2026-01-01T03:00:00Z"),
            ("dapo-old-1", "finished", 1_700_000_400.0, "2026-01-01T04:00:00Z"),
            ("dapo-old-2", "finished", 1_700_000_500.0, "2026-01-01T05:00:00Z"),
            ("dapo-old-3", "finished", 1_700_000_600.0, "2026-01-01T06:00:00Z"),
            ("famous32-recent-3", "finished", 1_800_000_100.0, "2026-12-20T01:00:00Z"),
            ("famous32-recent-2", "finished", 1_800_000_200.0, "2026-12-20T02:00:00Z"),
            ("famous32-recent-1", "finished", 1_800_000_300.0, "2026-12-20T03:00:00Z"),
            ("z-running-older", "running", z_run_ts, "2026-12-24T01:00:00Z"),
            ("famous32-live", "running", f_run_ts, "2026-12-25T10:00:00Z"),
        ]
        for rid, _status, ts, started in specs:
            rdir = root / rid
            with RunWriter(rdir) as w:
                w.write_run(mode="sync", model="m", started_at=started)
                for s in range(1, step_count + 1):
                    w.log_metrics({"critic/rewards/mean": 0.4 + 0.05 * s, "timing_s/train": 1.0}, step=s)
            for child in rdir.iterdir():
                os.utime(child, (ts, ts))
        store = RunStore(root)
        runs_payload = api(store, "runs", {})
        # Pin exact statuses and timestamps so running runs don't depend on wall clock.
        spec_map = {rid: (status, ts, started) for rid, status, ts, started in specs}
        for r in runs_payload["runs"]:
            st_val, ts_val, started_val = spec_map[r["id"]]
            r["status"] = st_val
            r["updated_at"] = ts_val
            r["started_at"] = started_val
        snaps = {}
        for rid, _, _, _ in specs:
            sn = api(store, "snapshot", {"run": rid})
            sn["version"] = f"{sn['version']}-s{step_count}"
            snaps[rid] = sn
        return {
            "runs": runs_payload,
            "snapshot": snaps,
            "rollouts": {rid: {"rollouts": [], "steps": []} for rid, _, _, _ in specs},
            "rollout": {rid: {} for rid, _, _, _ in specs},
            "audit": {rid: {} for rid, _, _, _ in specs},
            "trace": {rid: {"traceEvents": []} for rid, _, _, _ in specs},
        }

    stages = [
        build_overlay_stage(tmp_path / "ov0", 2, swap_running_updated=False),
        build_overlay_stage(tmp_path / "ov1", 3, swap_running_updated=True),
    ]
    scratch = tmp_path / "node-overlay"
    scratch.mkdir()
    (scratch / "app.js").write_text(static_text("app.js"), encoding="utf-8")
    (scratch / "data.json").write_text(json.dumps({
        "mode": "overlay", "initialHash": "#tab=overview&run=active-run", "stages": stages,
    }), encoding="utf-8")
    (scratch / "run.js").write_text(ZOOM_AND_OVERLAY_DOM_HARNESS, encoding="utf-8")
    done = subprocess.run([NODE, str(scratch / "run.js"), str(scratch / "app.js"), str(scratch / "data.json")],
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and "ZOOM_OVERLAY_DOM_OK" in done.stdout, done.stdout + done.stderr


def test_async_panels_zoom_modal_and_5_swimlane_auto_refresh_in_dom(tmp_path):
    """Real Node DOM test verifying async Overview panels in #zoom-modal (staleness stack + staleness_max
    overlay legend toggle, hover crosshair, Tab focus trap) and async 5-swimlane Timeline in #zoom-modal
    (1x/2x/4x scale, scope switch, Expand all N workers persisted across 5s fromAuto refresh)."""
    from .js_templates import NODE

    if NODE is None:
        return

    def build_async_stage(root, num_steps: int):
        rdir = root / "async-dom"
        with RunWriter(rdir) as w:
            w.write_run(mode="async", model="demo/async", config={
                "groups_per_step": 4, "sampling_steps_ahead": 2, "max_staleness": 8,
            })
            w.log_eval({"pass_at_1": 0.4}, step=0)
            for step in range(1, num_steps + 1):
                w.log_metrics({
                    "critic/rewards/mean": 0.3 + 0.1 * step, "val/pass_at_1": 0.4 + 0.05 * step,
                    "response_length/mean": 250.0, "rollout_corr/k3_kl": 0.004,
                    "timing_s/buffer_wait": 10.0 if step == 1 else 0.01, "timing_s/train": 15.0,
                    "timing_s/publish": 5.0, "timing_s/rollout_wall": 40.0,
                    "timing_s/step": 30.0 if step == 1 else 20.01,
                    "async/completed_backlog": 6.0, "async/in_flight_groups": 7.0,
                    "async/trainer_version": step, "async/staleness_mean": float(step - 1),
                    "async/staleness_max": float(step + 1),
                }, step=step)
            for g_idx in range(7):
                step_v = 1 if g_idx < 4 else 2
                gid = f"slot-{g_idx:03d}"
                for r_idx in range(4):
                    w.log_rollout({
                        "step": step_v, "rollout_id": f"{gid}/r{r_idx:03d}", "group_id": gid,
                        "task_id": f"t-{g_idx}", "reward": 1.0 if r_idx % 2 == 0 else 0.0,
                        "outcome": {"status": "verdict"}, "min_policy_version": 0, "max_policy_version": 0,
                    })
        ev_rows = []
        for s in range(1, num_steps + 1):
            base = (s - 1) * 40_000_000
            ev_rows.extend([
                {"name": f"step {s}", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": base,
                 "dur": 25_000_000, "args": {"step": s}},
                {"name": "forward_backward", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0,
                 "ts": base + 5_000_000, "dur": 12_000_000, "args": {"step": s}},
                {"name": "optim_step", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0,
                 "ts": base + 17_000_000, "dur": 3_000_000, "args": {"step": s}},
                {"name": f"publish v{s}", "cat": "publish", "ph": "X", "pid": 4, "tid": 0,
                 "ts": base + 20_000_000, "dur": 5_000_000, "args": {"step": s, "policy_version": s}},
            ])
        for g_idx in range(7):
            gid = f"slot-{g_idx:03d}"
            for r_idx in range(4):
                ev_rows.append({
                    "name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": r_idx,
                    "ts": 500_000 + g_idx * 100_000, "dur": 8_000_000,
                    "args": {"rollout_id": f"{gid}/r{r_idx:03d}", "slot": g_idx, "policy_version": 0},
                })
        (rdir / "events.jsonl").write_text("\n".join(json.dumps(r) for r in ev_rows) + "\n", encoding="utf-8")
        store = RunStore(root)
        rid = "async-dom"
        return {
            "runs": api(store, "runs", {}),
            "snapshot": {rid: api(store, "snapshot", {"run": rid})},
            "rollouts": {rid: api(store, "rollouts", {"run": rid})},
            "rollout": {rid: {}}, "audit": {rid: {}},
            "trace": {rid: api(store, "trace", {"run": rid})},
        }

    stages = [build_async_stage(tmp_path / "a0", 2), build_async_stage(tmp_path / "a1", 3)]
    scratch = tmp_path / "node-async-dom"
    scratch.mkdir()
    (scratch / "app.js").write_text(static_text("app.js"), encoding="utf-8")
    (scratch / "data.json").write_text(json.dumps({"stages": stages}), encoding="utf-8")
    harness = r"""
const fs = require("fs"), vm = require("vm"), assert = require("assert");
const appSource = fs.readFileSync(process.argv[2], "utf8");
const data = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
let stageIdx = 0;

// Minimal DOM stub matching ZOOM_AND_OVERLAY_DOM_HARNESS semantics
class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {}; this.dataset = {};
    this.style = {}; this._innerHTML = ""; this._text = ""; this.hidden = false; this.disabled = false;
    this.scrollLeft = 0; this.scrollTop = 0; this.parentNode = null; this.id = ""; this.className = "";
  }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) { this._innerHTML = String(v ?? ""); this.children = []; parseChildren(this._innerHTML, this); }
  get textContent() { return this._text || this._innerHTML.replace(/<[^>]+>/g, ""); }
  set textContent(v) { this._text = String(v ?? ""); this._innerHTML = ""; this.children = []; }
  setAttribute(k, v) {
    v = String(v).replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)));
    this.attrs[k] = v;
    if (k === "id") this.id = v;
    else if (k === "class") this.className = v;
    else if (k.startsWith("data-")) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = v;
    }
  }
  getAttribute(k) { return k === "id" ? this.id : k === "class" ? this.className : (this.attrs[k] ?? null); }
  append(el) { el.parentNode = this; this.children.push(el); }
  focus() { doc.activeElement = this; }
  blur() { if (doc.activeElement === this) doc.activeElement = doc.body; }
  contains(other) { let p = other; while (p) { if (p === this) return true; p = p.parentNode; } return false; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 960, height: 460 }; }
  matches(sel) {
    for (const part of sel.split(",").map((s) => s.trim())) {
      if (matchSimple(this, part)) return true;
    }
    return false;
  }
  closest(sel) { let p = this; while (p) { if (p.matches && p.matches(sel)) return p; p = p.parentNode; } return null; }
  querySelectorAll(sel) {
    const out = [];
    const walk = (n) => {
      for (const c of n.children) { if (c.matches(sel)) out.push(c); walk(c); }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}
function matchSimple(el, sel) {
  let rem = sel;
  const tagM = rem.match(/^([a-zA-Z0-9_-]+)/);
  if (tagM) { if (el.tagName !== tagM[1].toUpperCase()) return false; rem = rem.slice(tagM[0].length); }
  for (const m of rem.matchAll(/#([a-zA-Z0-9_-]+)/g)) { if (el.id !== m[1]) return false; }
  for (const m of rem.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
    if (!String(el.className).split(/\s+/).includes(m[1])) return false;
  }
  for (const m of rem.matchAll(/\[([a-zA-Z0-9_-]+)(?:="([^"]*)")?\]/g)) {
    const val = el.getAttribute(m[1]);
    if (m[2] !== undefined ? val !== m[2] : val == null) return false;
  }
  return true;
}
function parseChildren(html, parent) {
  const stack = [parent];
  const re = /<(\/?)([a-zA-Z][a-zA-Z0-9-]*)([^>]*?)(\/?)>/g;
  let m;
  while ((m = re.exec(html))) {
    const [, closing, tag, attrStr, selfClose] = m;
    const t = tag.toLowerCase();
    if (closing) { if (stack.length > 1) stack.pop(); continue; }
    const el = new El(t);
    for (const a of attrStr.matchAll(/([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g)) {
      el.setAttribute(a[1], a[2] ?? "");
    }
    const cur = stack[stack.length - 1];
    el.parentNode = cur; cur.children.push(el);
    if (!selfClose && !["input", "br", "hr", "img", "meta", "link"].includes(t)) stack.push(el);
  }
  return parent.children;
}

const listeners = new Map();
const doc = {
  readyState: "complete", hidden: false,
  documentElement: Object.assign(new El("html"), { dataset: {}, style: { setProperty() {} } }),
  body: new El("body"),
  activeElement: null,
  createElement: (t) => new El(t),
  getElementById: (id) => doc.body.querySelector(`#${id}`),
  querySelector: (s) => doc.body.querySelector(s),
  querySelectorAll: (s) => doc.body.querySelectorAll(s),
  addEventListener: (ev, fn) => { if (!listeners.has(ev)) listeners.set(ev, []); listeners.get(ev).push(fn); },
};
doc.activeElement = doc.body;
for (const id of [
  "run", "compare", "compare-label", "compare-list", "tabs", "auto",
  "refresh", "fresh", "theme", "alert", "page", "foot", "tip", "toast",
]) {
  const el = new El(id === "compare" ? "details" : "div");
  el.setAttribute("id", id);
  doc.body.append(el);
}
let tickFn = null;
const fetchedRoutes = [];
const ctx = {
  document: doc,
  window: {
    innerWidth: 1280, innerHeight: 900, scrollX: 0, scrollY: 0,
    scrollTo() {}, addEventListener() {}, getSelection: () => null,
  },
  location: { search: "", hash: "#tab=overview&run=async-dom" },
  history: { replaceState(_a, _b, h) { ctx.location.hash = h; } },
  localStorage: { getItem: () => null, setItem() {} },
  URLSearchParams, setTimeout, clearTimeout,
  setInterval(fn) { tickFn = fn; return 1; },
  fetch: async (url) => {
    const u = new URL("http://localhost" + url);
    const route = u.pathname.replace("/api/", "");
    fetchedRoutes.push(url);
    const run = u.searchParams.get("run");
    const st = data.stages[stageIdx];
    const body = route === "runs" ? st.runs : st[route][run];
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(body)), text: async () => "" };
  },
  console,
};
ctx.globalThis = ctx;
vm.runInNewContext(appSource, ctx);

const emit = (type, payload) => {
  for (const fn of listeners.get(type) || []) fn({ preventDefault() {}, ...payload });
};
const flush = () => new Promise((r) => setTimeout(r, 30));

(async () => {
  await flush();
  // 1. Open zoom modal on async_staleness panel; verify legend toggle & Tab focus trap.
  const staleBtn = doc.body.querySelector('button.zoom-btn[data-zkind="panel"][data-zkey="async_staleness"]');
  assert(staleBtn, "async_staleness zoom button missing");
  emit("click", { target: staleBtn });
  const modal = doc.getElementById("zoom-modal");
  assert(modal && !modal.hidden, "zoom modal did not open");
  assert(modal.innerHTML.includes("staleness max") && modal.innerHTML.includes("max_staleness 8"),
    "staleness overlay missing");
  // EMA slider is available in #zoom-modal for async_staleness overlay too!
  assert(modal.querySelector('input[data-role="ema-smooth"]'), "EMA slider missing in async_staleness zoom modal");
  // Toggle staleness_max legend chip off -> pline disappears, bars remain.
  const legBtns = modal.querySelectorAll('button.zleg[data-act="zseries"]');
  const maxBtn = legBtns.find((b) => String(b.dataset.zseries).includes("staleness_max"));
  assert(maxBtn, "staleness_max legend toggle missing");
  emit("click", { target: maxBtn });
  const bodyEl = modal.querySelector('[data-part="zoom-body"]');
  assert(!bodyEl.innerHTML.includes('class="pline c8"'), "staleness_max line should hide on toggle");
  // Hover crosshair on zoomed async_staleness panel.
  const zSvg = modal.querySelector('svg[data-panel="async_staleness"]');
  emit("mousemove", { target: zSvg, clientX: 500, clientY: 200 });
  assert(zSvg.querySelector(".hover").innerHTML.includes('class="cross"'), "crosshair missing in zoomed async panel");
  // Tab focus trap keeps focus inside modal.
  emit("keydown", { key: "Tab", target: doc.activeElement });
  assert(modal.contains(doc.activeElement), "Tab focus escaped zoom modal");
  emit("keydown", { key: "Escape", target: doc.activeElement });
  assert(modal.hidden, "Escape did not close zoom modal");

  // 2. Switch to Timeline tab -> Step 2 async 5-swimlane view -> Expand workers -> Zoom 2x -> 5s refresh.
  const tlTab = doc.body.querySelector('a[data-act="tab"][data-tab="timeline"]');
  emit("click", { target: tlTab });
  await flush();
  assert(doc.getElementById("page").innerHTML.includes("Expand all 28 workers"), "compact 28-worker toggle missing");
  const expBtn = doc.body.querySelector('button[data-act="toggle-workers"]');
  emit("click", { target: expBtn });
  assert(doc.getElementById("page").innerHTML.includes("Collapse workers"), "workers did not expand");

  // Open Gantt zoom modal, switch to 2x, set scroll, trigger 5s auto-refresh to stage 1.
  const gBtn = doc.body.querySelector('button.zoom-btn[data-zkind="gantt"]');
  assert(gBtn, "gantt zoom button missing");
  emit("click", { target: gBtn });
  assert(!modal.hidden && modal.innerHTML.includes('data-zkind="gantt"'), "gantt zoom modal failed");
  const x2Btn = modal.querySelector('button[data-act="gzoom"][data-gzoom="2"]');
  emit("click", { target: x2Btn });
  const zBody = () => modal.querySelector('[data-part="zoom-body"]').innerHTML;
  assert(zBody().includes("min-width:200%"), "2x horizontal zoom failed");
  const scroller = modal.querySelector(".zoom-gantt-scroll");
  scroller.scrollLeft = 180;
  stageIdx = 1;
  for (let i = 0; i < 5; i += 1) tickFn();
  await flush();
  assert(!modal.hidden, "auto-refresh closed gantt zoom modal");
  assert(zBody().includes("min-width:200%"), "auto-refresh lost 2x zoom");
  assert(modal.querySelector(".zoom-gantt-scroll").scrollLeft === 180, "auto-refresh lost gantt scroll");
  assert(doc.getElementById("page").innerHTML.includes("Collapse workers"), "auto-refresh lost expanded workers state");
  // P2-8: async Timeline never auto-fetched /api/trace during tab switch or 5s auto-refresh!
  assert(!fetchedRoutes.some((u) => u.startsWith("/api/trace")), "async timeline must not auto-fetch /api/trace");
  console.log("ASYNC_ZOOM_TIMELINE_DOM_OK");
})().catch((e) => { console.error(e); process.exit(1); });
"""
    (scratch / "run.js").write_text(harness, encoding="utf-8")
    done = subprocess.run([NODE, str(scratch / "run.js"), str(scratch / "app.js"), str(scratch / "data.json")],
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and "ASYNC_ZOOM_TIMELINE_DOM_OK" in done.stdout, done.stdout + done.stderr


def test_ema_smoothing_slider_monotonic_drag_stability_chart_zoom_and_refresh_in_dom(tmp_path):
    """Real Node DOM test for adjustable EMA smoothing weight w in [0, 0.99]: monotonic smoothing across
    0 / 0.60 / 0.95 in Overview panels, Explorer mini-charts, and #zoom-modal (panel & chart);
    in-place input updates with zero slider DOM detachment; auto-enabling EMA when dragging from off;
    localStorage persistence; and 5s fromAuto refresh preservation & Overview/modal slider sync."""
    from .js_templates import NODE

    if NODE is None:
        return

    def build_ema_stage(root, num_steps: int):
        rdir = root / "ema-run"
        with RunWriter(rdir) as w:
            w.write_run(mode="sync", model="m", config={"total_steps": 10})
            for s in range(1, num_steps + 1):
                val = 0.9 if s % 2 == 0 else 0.1
                w.log_metrics({
                    "critic/rewards/mean": val,
                    "response_length/mean": 100.0 + 200.0 * val,
                    "timing_s/train": 1.0,
                }, step=s)
        store = RunStore(root)
        rid = "ema-run"
        snap = api(store, "snapshot", {"run": rid})
        snap["version"] = f"{snap['version']}-s{num_steps}"
        return {
            "runs": api(store, "runs", {}),
            "snapshot": {rid: snap},
            "rollouts": {rid: {"rollouts": [], "steps": []}},
            "rollout": {rid: {}},
            "audit": {rid: {}},
            "trace": {rid: {"traceEvents": []}},
        }

    stages = [build_ema_stage(tmp_path / "e0", 6), build_ema_stage(tmp_path / "e1", 7)]
    scratch = tmp_path / "node-ema"
    scratch.mkdir()
    (scratch / "app.js").write_text(static_text("app.js"), encoding="utf-8")
    (scratch / "data.json").write_text(json.dumps({
        "mode": "ema", "initialHash": "#tab=overview&run=ema-run", "stages": stages,
    }), encoding="utf-8")
    (scratch / "run.js").write_text(ZOOM_AND_OVERLAY_DOM_HARNESS, encoding="utf-8")
    done = subprocess.run([NODE, str(scratch / "run.js"), str(scratch / "app.js"), str(scratch / "data.json")],
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and "ZOOM_OVERLAY_DOM_OK" in done.stdout, done.stdout + done.stderr



