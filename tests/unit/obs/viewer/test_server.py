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
    index = get_json(served, "/api/rollouts?run=demo-sync-rl")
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
    assert trace == json.loads(json.dumps(chrome_trace(RunStore(demo_root).records("demo-async-rl").events)))
    lanes = {event["args"]["name"] for event in trace["traceEvents"] if event["name"] == "process_name"}
    assert lanes == {"step", "rollout", "trainer", "publish", "eval", "checkpoint"}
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
    assert len(uses) == 4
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
                  for route in ("snapshot", "rollouts", "trace")}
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
  get scrollHeight() { return this.children.length * 44; }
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
    return this.children.length ? this.children.map((c) => c.textContent).join("") : this._text;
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
        if (stack.length > 1) stack.pop();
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
        indices = {rid: api(store, "rollouts", {"run": rid}) for rid in run_ids}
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
