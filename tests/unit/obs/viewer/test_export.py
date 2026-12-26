"""obs.viewer.export: the single-file offline report and the Perfetto file."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re

import pytest

from mint_cookbook.obs.run import RunWriter, local_host_id
from mint_cookbook.obs.trace import TraceRecorder
from mint_cookbook.obs.viewer import export as export_module
from mint_cookbook.obs.viewer import views as views_module
from mint_cookbook.obs.viewer.export import (
    AUDIT_LIMIT,
    OFFLINE_POLICY,
    ROLLOUT_LIMIT,
    build_bundle,
    export_html,
    export_perfetto,
    inline_json,
    offline_policy,
    render_html,
    script_hash,
)
from mint_cookbook.obs.viewer.server import api, static_text
from mint_cookbook.obs.viewer.store import RunStore, UnknownRunError, UnsafePathError

from .conftest import HOSTILE_FIELDS, HOSTILE_RUN, marker, payload, tree_state, write_hostile_run
from .js_templates import drawing_problems, hostile_states, render_states, shown

LINE_SEPARATOR, PARAGRAPH_SEPARATOR = chr(0x2028), chr(0x2029)
HOSTILE = f'</script><script>alert(1)</script><!-- {LINE_SEPARATOR}{PARAGRAPH_SEPARATOR} & "quoted" \\ </style>'
BUNDLE = re.compile(r'<script id="bundle" type="application/json">(.*?)</script>', re.DOTALL)
POLICY = re.compile(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)" />')
INLINE_SCRIPT = re.compile(rb"<script>(.*?)</script>", re.DOTALL)  # the one script the report runs


def bundle_of(html: str) -> dict:
    found = BUNDLE.findall(html)
    assert len(found) == 1
    return json.loads(found[0])


# ===== inline_json =====


def test_inline_json_cannot_close_its_script_block_and_round_trips():
    payload = {"text": HOSTILE, "nested": [HOSTILE, {"<k>": "]]>"}], "n": 1.5, "none": None, "unicode": "策略 π"}
    text = inline_json(payload)
    for forbidden in ("<", ">", "&", LINE_SEPARATOR, PARAGRAPH_SEPARATOR):
        assert forbidden not in text
    assert "\\u003c/script\\u003e" in text and "\\u2028" in text and "\\u2029" in text and "\\u0026" in text
    assert json.loads(text) == payload
    assert "策略 π" in text  # only the dangerous characters are escaped


def test_inline_json_refuses_what_json_cannot_say():
    with pytest.raises(ValueError):
        inline_json({"x": float("nan")})
    assert json.loads(inline_json({"path": export_module.Path("a") / "b"})) == {"path": "a/b"}


# ===== The bundle =====


def test_the_bundle_holds_the_api_answers_keyed_by_route_and_run(demo_root):
    store = RunStore(demo_root)
    bundle = build_bundle(store)
    assert set(bundle) == {"runs", "snapshot", "rollouts", "rollout", "audit", "trace", "csv", "limits", "exported_at"}
    assert [run["id"] for run in bundle["runs"]["runs"]] == ["demo-async-rl", "demo-sync-rl"]
    for route in ("snapshot", "rollouts", "rollout", "audit", "trace", "csv", "limits"):
        assert sorted(bundle[route]) == ["demo-async-rl", "demo-sync-rl"], route
    params = {"run": "demo-sync-rl"}
    for route in ("trace", "csv"):
        assert bundle[route]["demo-sync-rl"] == api(store, route, params)
    assert bundle["rollouts"]["demo-sync-rl"] == api(store, "rollouts", {**params, "include_audit": "1"})
    assert {run["id"]: run["rollouts"] for run in bundle["runs"]["runs"]} == {
        "demo-async-rl": 192, "demo-sync-rl": 192,
    }
    snapshot = dict(bundle["snapshot"]["demo-sync-rl"])
    live = dict(api(store, "snapshot", params))
    assert snapshot.pop("generated_at") <= live.pop("generated_at") and snapshot == live
    assert bundle["rollout"]["demo-sync-rl"]["7"] == api(store, "rollout", {**params, "i": "7"})
    audited = [row["i"] for row in bundle["rollouts"]["demo-sync-rl"]["rollouts"] if row["audit"]]
    assert sorted(bundle["audit"]["demo-sync-rl"], key=int) == [str(i) for i in audited[-AUDIT_LIMIT:]]
    assert bundle["limits"]["demo-sync-rl"] == {"rollouts": 192, "rollouts_bundled": 192, "audited": len(audited),
                                                "audited_bundled": min(len(audited), AUDIT_LIMIT)}
    assert (ROLLOUT_LIMIT, AUDIT_LIMIT) == (400, 80)


def test_the_bundle_keeps_the_most_recent_rows_within_its_limits(demo_root):
    bundle = build_bundle(RunStore(demo_root), ["demo-async-rl"], rollout_limit=24, audit_limit=3)  # one step
    assert list(bundle["snapshot"]) == ["demo-async-rl"]
    assert [run["id"] for run in bundle["runs"]["runs"]] == ["demo-async-rl"]
    assert sorted(bundle["rollout"]["demo-async-rl"], key=int) == [str(i) for i in range(168, 192)]
    audits = bundle["audit"]["demo-async-rl"]
    all_audited = {str(row["i"]) for row in bundle["rollouts"]["demo-async-rl"]["rollouts"] if row["audit"]}
    assert 0 < len(audits) <= 3 and set(audits) <= all_audited
    limits = bundle["limits"]["demo-async-rl"]
    assert (limits["rollouts"], limits["rollouts_bundled"]) == (192, 24)
    assert limits["audited"] > limits["audited_bundled"] == len(audits)
    assert len(bundle["rollouts"]["demo-async-rl"]["rollouts"]) == 192  # the light index is always complete
    empty = build_bundle(RunStore(demo_root), ["demo-async-rl"], rollout_limit=0, audit_limit=0)
    assert empty["rollout"]["demo-async-rl"] == {} and empty["audit"]["demo-async-rl"] == {}


def test_the_bundle_refuses_unknown_and_unsafe_runs_before_building_anything(demo_root):
    store = RunStore(demo_root)
    with pytest.raises(UnknownRunError):
        build_bundle(store, ["demo-async-rl", "nope"])
    with pytest.raises(UnsafePathError):
        build_bundle(store, ["../demo-async-rl"])
    assert list(build_bundle(store, ["demo-sync-rl", "demo-sync-rl"], rollout_limit=0)["snapshot"]) == ["demo-sync-rl"]


# ===== The report page =====


def test_the_report_is_one_file_with_nothing_to_fetch(demo_root, tmp_path):
    out = export_html(RunStore(demo_root), tmp_path / "nested" / "report.html")
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>") or html.startswith("<!DOCTYPE html>")
    assert html.count("<script") == 2 and html.count("</script>") == 2 and html.count("<style>") == 1
    assert "default-src 'none'" in OFFLINE_POLICY and "connect-src" not in OFFLINE_POLICY  # no network at all
    assert POLICY.findall(html) == [offline_policy("\n" + static_text("app.js") + "\n")]
    assert "<!-- offline-policy -->" not in html and '<link rel="stylesheet"' not in html
    assert "src=" not in html.split("<script")[0]
    assert not re.search(r'<(?:script|link|img|iframe)[^>]*\s(?:src|href)=', html)
    assert static_text("app.js") in html and static_text("style.css") in html
    bundle = bundle_of(html)
    assert sorted(bundle["snapshot"]) == ["demo-async-rl", "demo-sync-rl"]
    assert bundle["snapshot"]["demo-async-rl"]["kpis"]["step"] == 8
    assert "mint://demo-async/sampler_weights/policy-v1" in html
    host_id = local_host_id()
    if host_id is not None:
        assert host_id not in html
    assert "host_id" not in json.dumps(bundle["runs"])
    assert "host_id" not in json.dumps(bundle["snapshot"])


def test_the_report_runs_only_the_script_whose_hash_its_policy_names(demo_root, tmp_path):
    """No ``'unsafe-inline'`` for scripts: the policy names the SHA-256 of the inlined script, computed here
    from the bytes of the file between ``<script>`` and ``</script>``, as a browser does."""
    raw = export_html(RunStore(demo_root), tmp_path / "report.html").read_bytes()
    policy = POLICY.findall(raw.decode("utf-8"))
    assert len(policy) == 1
    sources = dict(part.strip().split(" ", 1) for part in policy[0].split(";"))
    bodies = INLINE_SCRIPT.findall(raw)
    assert len(bodies) == 1 and b"\r" not in bodies[0]
    digest = base64.b64encode(hashlib.sha256(bodies[0]).digest()).decode("ascii")
    assert sources["script-src"] == f"'sha256-{digest}'"  # that hash and nothing else
    assert "unsafe-inline" not in sources["script-src"] and "unsafe-eval" not in policy[0]
    assert policy[0].count("sha256-") == 1 and sources["default-src"] == "'none'"
    assert sources["style-src"] == "'unsafe-inline'"  # the page styles marks with `style` attributes
    assert bodies[0].decode("utf-8") == "\n" + static_text("app.js") + "\n"
    # The hash is a function of the script alone: another export, of other runs, carries the same one.
    again = export_html(RunStore(demo_root), tmp_path / "one.html", ["demo-sync-rl"]).read_text(encoding="utf-8")
    assert POLICY.findall(again) == policy and BUNDLE.findall(again) != BUNDLE.findall(raw.decode("utf-8"))


def test_script_hash_is_the_csp_hash_source_of_the_text():
    assert script_hash("") == "sha256-47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU="
    assert script_hash("alert(1)") != script_hash("alert(1) ")  # one byte more is another script
    text = "const \u00e9t\u00e9 = '\u2603';\n"
    assert script_hash(text) == "sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode()
    assert offline_policy(text) == OFFLINE_POLICY.replace("{script}", script_hash(text))
    assert "'unsafe-inline'" not in OFFLINE_POLICY.split("script-src")[1].split(";")[0]


def test_a_script_checked_out_with_other_line_endings_is_hashed_as_the_browser_reads_it(monkeypatch):
    """A browser turns CR LF and CR into LF before it hashes a script: the report inlines and hashes LF."""
    real = export_module.static_text
    monkeypatch.setattr(export_module, "static_text",
                        lambda name: real(name).replace("\n", "\r\n") if name == "app.js" else real(name))
    html = render_html({"runs": {"runs": []}})
    body = INLINE_SCRIPT.findall(html.encode("utf-8"))[0]
    assert b"\r" not in body and body.decode("utf-8") == "\n" + real("app.js") + "\n"
    assert POLICY.findall(html) == [offline_policy(body.decode("utf-8"))]


def test_the_page_reads_the_bundle_through_the_same_code_path_as_the_live_api():
    script = static_text("app.js")
    assert 'const BUNDLE = bundleNode ? JSON.parse(bundleNode.textContent) : null;' in script
    for route in ("runs", "snapshot", "rollouts", "rollout", "audit", "trace", "csv"):
        assert f'"{route}"' in script, route
    assert static_text("index.html").count("<!-- offline-policy -->") == 1


def test_run_selection_narrows_the_report(demo_root, tmp_path):
    out = export_html(RunStore(demo_root), tmp_path / "one.html", ["demo-sync-rl"])
    bundle = bundle_of(out.read_text(encoding="utf-8"))
    assert list(bundle["snapshot"]) == ["demo-sync-rl"] and "demo-async-rl" not in json.dumps(bundle["runs"])
    with pytest.raises(UnknownRunError):
        export_html(RunStore(demo_root), tmp_path / "none.html", ["nope"])
    assert not (tmp_path / "none.html").exists()


def test_hostile_run_content_cannot_break_out_of_the_report(tmp_path):
    runs, name = tmp_path / "runs", "<img src=x onerror=alert(1)>"
    with RunWriter(runs / name) as writer:
        writer.write_run(model=HOSTILE, tags=[HOSTILE], config={HOSTILE: HOSTILE})
        writer.log_metrics({"loss": 1.0, HOSTILE: 2.0}, step=1)
        writer.log_rollout({"step": 1, "rollout_id": HOSTILE, "task_id": HOSTILE, "group_id": HOSTILE, "reward": 0.0,
                            "tags": {HOSTILE: HOSTILE}, "outcome": {"status": "verdict", "detail": HOSTILE},
                            "segments": [{"index": 0, "turns": [
                                {"turn": 0, "prompt_text": HOSTILE,
                                 "response_text": f"<think>{HOSTILE}</think>{HOSTILE}"}]}]})
        writer.log_token_audit({"step": 1, "rollout_id": HOSTILE, "segment_index": 0, "token_ids": [1, 2],
                                "token_texts": [HOSTILE, "</script>"]})
        writer.log_checkpoint({"step": 1, "name": HOSTILE, "path": f"mint://x/{HOSTILE}"})
        writer.log_eval({"mean_reward": 0.5, HOSTILE: 1.0}, step=1)
    tracer = TraceRecorder.in_run_dir(runs / name)
    tracer.complete(HOSTILE, "step", 10.0, 11.0, note=HOSTILE)
    html = export_html(RunStore(runs), tmp_path / "report.html").read_text(encoding="utf-8")
    assert html.count("<script") == 2 and html.count("</script>") == 2 and html.count("</style>") == 1
    assert "alert(1)</script>" not in html and "<img src=x" not in html and "<!-- " not in BUNDLE.findall(html)[0]
    assert LINE_SEPARATOR not in html and PARAGRAPH_SEPARATOR not in html
    bundle = bundle_of(html)  # and the data is intact, to be escaped by the page when it is drawn
    assert bundle["runs"]["runs"][0]["id"] == name
    assert bundle["rollout"][name]["0"]["rollout_id"] == HOSTILE
    assert bundle["audit"][name]["0"]["segments"][0]["token_texts"] == [HOSTILE, "</script>"]
    assert bundle["snapshot"][name]["checkpoints"][0]["path"] == f"mint://x/{HOSTILE}"


def test_a_hostile_or_half_written_run_is_drawn_as_text_by_the_report(tmp_path):
    """The report of a run whose every drawn field holds markup, next to half-written rows: the script cut
    out of the file, run on the bundle cut out of the file, shows the payloads as text and never throws."""
    runs = tmp_path / "runs"
    write_hostile_run(runs)
    raw = export_html(RunStore(runs), tmp_path / "report.html").read_bytes()
    html = raw.decode("utf-8")
    assert html.count("<script") == 2 and html.count("</script>") == 2 and "<img" not in html
    assert not re.search(r"<[a-z][^>]*\son[a-z]+\s*=", html.replace(static_text("app.js"), ""))
    bundle = bundle_of(html)
    index = bundle["rollouts"][HOSTILE_RUN]["rollouts"]
    assert sorted(bundle["rollout"][HOSTILE_RUN]) == sorted(str(row["i"]) for row in index)  # the odd rows too
    segment = bundle["rollout"][HOSTILE_RUN]["0"]["segments"][0]
    assert segment["turns"][0]["turn"] == payload("turn.turn") and segment["index"] == payload("seg.index")
    audit = bundle["audit"][HOSTILE_RUN]["0"]["segments"][0]
    assert audit["mask_high"] == payload("mask_high") and audit["num_segments"] == payload("num_segments")
    script = INLINE_SCRIPT.findall(raw)[0].decode("utf-8")
    drawn = render_states(script, bundle, hostile_states(index, HOSTILE_RUN), tmp_path / "node")
    if drawn is None:  # no Node on this machine: test_server's static check of app.js is what holds
        return
    assert drawing_problems(drawn) == []
    text = shown(drawn)
    assert [field for field in HOSTILE_FIELDS if marker(field) not in text] == []


# ===== The Overview, as the report draws it =====

PANELS = ("learning", "length", "signal", "drift", "eval_breakdown", "timing")
ASYNC_PANELS = ("async_latency", "async_backlog", "async_staleness")
PANEL = re.compile(r'<section class="panel">(.*?)</section>', re.DOTALL)
BROKEN_NUMBER = re.compile(r"NaN|undefined|Infinity|\[object")


def cut(report: bytes) -> tuple[str, dict]:
    """The script and the bundle of a report, cut out of the file the way a browser reads it."""
    return INLINE_SCRIPT.findall(report)[0].decode("utf-8"), bundle_of(report.decode("utf-8"))


def panels_of(page: str) -> dict[str, str]:
    """The markup of each panel of an Overview page, by the key of the chart it holds."""
    boxes = {}
    for box in PANEL.findall(page):
        key = re.search(r'data-panel="([a-z_]+)"', box)
        boxes[key.group(1) if key else f"empty-{len(boxes)}"] = box
    return boxes


def test_the_report_draws_the_overview_six_cards_six_panels_and_a_collapsed_explorer(demo_root, tmp_path):
    """The offline report, with no server behind it: the first screen is six cards and six SVG panels, the
    raw metrics wait in a closed drawer, and every control of the Overview works on the bundle alone."""
    script, bundle = cut(export_html(RunStore(demo_root), tmp_path / "report.html").read_bytes())
    run, other = "demo-async-rl", "demo-sync-rl"
    plain = f"#tab=overview&run={run}"
    drawer, locked, alias = f"{plain}&explorer=1", f"{plain}&step=3", f"#tab=metrics&run={run}"
    overlaid = f"{plain}&cmp={other}&ema=1"
    drawn = render_states(
        script, bundle, [plain, drawer, locked, overlaid, alias, f"#tab=timeline&run={run}&step=3"],
        tmp_path / "node",
        clicks=[*((locked, act) for act in ("ema", "goto", "latest", "drill", "step")), (drawer, "pin")],
        typed=[(drawer, "mismatch"), (drawer, "OFF-POLICY"), (drawer, "no such metric")])
    if drawn is None:  # no Node on this machine: the static check of app.js still holds
        return
    assert drawing_problems(drawn) == []
    assert [state for state, parts in drawn["out"].items()
            if any(BROKEN_NUMBER.search(text) for text in (parts["page"], *parts["tips"]))] == []
    # The first screen: async run has 6 base + 3 async panels (9 total), sync run keeps exact 6 panels.
    page = drawn["out"][plain]["page"]
    expected_async = list(PANELS) + list(ASYNC_PANELS)
    assert list(panels_of(page)) == expected_async
    assert page.count("<svg ") == len(expected_async) + page.count('class="dash"')
    assert len(re.findall(r'<div class="card[ "]', page)) == 6 and page.count('class="pempty"') == 0
    for label in ("Train Reward", "Eval Score", "Resp Len / Clip", "Signal Groups", "KL / Mismatch / ESS",
                  "Step Wall Time"):
        assert f"<span>{label}</span>" in page, label
    assert page.index('class="cards"') < page.index('class="panels"') < page.index('class="explorer"')
    assert '<details class="explorer" data-k="explorer">' in page and "data-chart=" not in page  # closed: not drawn
    assert "Pinned metrics" not in page and "Checkpoints" in page and "resume from" in page
    tabs = drawn["out"][plain]["tabs"]
    assert re.findall(r'data-tab="([a-z]+)"', tabs) == ["overview", "trajectories", "audit", "timeline"]
    assert "Step time by phase" in page and "Spans" in drawn["out"][f"#tab=timeline&run={run}&step=3"]["page"]
    # A pointer over one panel: a tooltip for that step, and a crosshair on every panel that has a step axis.
    tips = drawn["out"][plain]["tips"]
    assert any("Learning curve" in tip and "train reward" in tip for tip in tips)
    assert any("Policy drift" in tip and "MIS masked" in tip for tip in tips)  # the extras ride in the tooltip
    assert any("prompt cache hit" in tip for tip in tips)
    assert sum('class="cross"' in tip for tip in tips) >= 6 * 5
    # The drawer: every raw metric, each with a pin, found by its name or by its group's name.
    snapshot = bundle["snapshot"][run]["metrics"]
    opened = drawn["out"][drawer]["page"]
    assert '<details class="explorer" data-k="explorer" open>' in opened
    assert opened.count("data-chart=") == opened.count('data-act="pin"') == len(snapshot["series"]) > 90
    assert drawn["out"][alias]["page"] == opened  # the address of the old Metrics tab opens the drawer
    found = {text: set(re.findall(r'data-chart="([^"]*)"', drawn["out"][f"{drawer} type {text}"]["page"]))
             for text in ("mismatch", "OFF-POLICY", "no such metric")}
    by_name = {name for name in snapshot["series"] if "mismatch" in name}
    assert found["mismatch"] == by_name | set(snapshot["groups"][2]["names"]) and len(by_name) == 9
    assert snapshot["groups"][1]["title"] == "Off-Policy"
    assert found["OFF-POLICY"] == set(snapshot["groups"][1]["names"]) and found["no such metric"] == set()
    # A focused step offers the three jumps without drawing a persistent vertical line across the panels.
    held = drawn["out"][locked]["page"]
    assert 'class="plock' not in held and 'class="plock' not in page
    assert re.findall(r'data-act="goto" data-tab="([a-z]+)" data-step="3"', held) == [
        "trajectories", "audit", "timeline"]
    # Another run is laid over the four panels that compare, dashed; EMA keeps the raw line, faint.
    over = panels_of(drawn["out"][overlaid]["page"])
    compared = {"learning", "length", "drift", "eval_breakdown"}
    assert {key for key, box in over.items() if "pline cmp" in box} == compared
    assert all("stroke-dasharray" in over[key] for key in compared)
    assert "pline faint" in over["learning"] and "pline faint" not in page
    assert 'data-act="ema" aria-pressed="true"' in drawn["out"][overlaid]["page"]
    # The clicks, by the address each one leaves.
    after = {state.split(" click ")[1]: parts["hash"] for state, parts in drawn["out"].items() if " click " in state}
    assert "ema=1" in after["ema 0"] and "step=" not in after["latest 0"]
    assert [after[f"goto {at}"].split("&")[0] for at in range(3)] == [
        "#tab=trajectories", "#tab=audit", "#tab=timeline"]
    assert all("step=3" in after[f"goto {at}"] for at in range(3))
    drill = bundle["snapshot"][run]["diagnostics"][0]["drill"]
    assert after["drill 0"].startswith(f"#tab={drill['tab']}&") and f"step={drill['step']}" in after["drill 0"]
    assert "Pinned metrics" in drawn["out"][f"{drawer} click pin 0"]["page"]
    assert set(json.loads(drawn["storage"]["mint-obs-pins"])) <= set(snapshot["series"])


def test_pins_hold_for_the_page_when_storage_is_refused_and_come_back_when_it_is_not(demo_root, tmp_path):
    """A report opened from a file may have no ``localStorage``: pinning still works until the page closes."""
    script, bundle = cut(export_html(RunStore(demo_root), tmp_path / "report.html", ["demo-sync-rl"]).read_bytes())
    plain = "#tab=overview&run=demo-sync-rl"
    drawer = f"{plain}&explorer=1"
    refused = render_states(script, bundle, [plain], tmp_path / "refused", clicks=[(drawer, "pin")],
                            storage_denied=True)
    if refused is None:
        return
    assert drawing_problems(refused) == [] and refused["storage"] == {}
    assert "Pinned metrics" not in refused["out"][plain]["page"]
    assert "Pinned metrics" in refused["out"][f"{drawer} click pin 0"]["page"]
    kept = render_states(script, bundle, [plain], tmp_path / "kept", storage={
        "mint-obs-pins": json.dumps(["critic/rewards/mean", "gone/metric", 7, None, {"a": 1}])})
    page = kept["out"][plain]["page"]
    assert drawing_problems(kept) == [] and "Pinned metrics" in page
    assert page.count("data-chart=") == 1 and 'data-chart="critic/rewards/mean"' in page
    assert "gone/metric" in page and "not logged by this run" in page  # still listed, so it can be unpinned
    assert page.count('data-act="pin"') == 2 and page.count('aria-pressed="true"') == 2
    for garbage in ("{not json", '"a string"', "null", '{"a": 1}'):
        odd = render_states(script, bundle, [plain], tmp_path / "odd", storage={"mint-obs-pins": garbage})
        assert drawing_problems(odd) == [] and "Pinned metrics" not in odd["out"][plain]["page"], garbage


def test_the_overview_draws_a_run_with_no_step_one_step_many_steps_or_only_an_evaluation(tmp_path):
    runs = tmp_path / "runs"
    RunWriter(runs / "empty").write_run(model="m", total_steps=4)
    with RunWriter(runs / "one") as writer:
        writer.log_metrics({"critic/rewards/mean": 0.4, "response_length/mean": 120.0,
                            "response_length/clip_ratio": 0.1, "rollout_corr/k3_kl": 0.004,
                            "rollout_corr/rollout_is_eff_sample_size": 0.93,
                            "timing_s/rollout": 3.0, "timing_s/train": 1.0, "timing_s/step": 4.5}, step=1)
        for at, reward in enumerate((1.0, 0.0, 0.0, 0.0)):
            writer.log_rollout({"step": 1, "group_id": f"g{at // 2}", "rollout_id": f"r{at}", "reward": reward,
                                "outcome": {"status": "verdict"}})
    with RunWriter(runs / "long") as writer:
        writer.log_metrics({"val/pass_at_1": 0.2, "task/eval_a_accuracy": 0.3, "task/eval_b_accuracy": 0.1}, step=0)
        for step in range(1, 131):
            row = {"critic/rewards/mean": step / 130, "response_length/mean": 300.0 - step, "num_turns/mean": 2.5,
                   "response_length/clip_ratio": 0.2, "rollout_corr/k3_kl": 0.008, "train_infer_mismatch/k3_kl": 0.002,
                   "timing_s/rollout": 600.0, "timing_s/train": 90.0, "timing_s/step": 700.0,
                   "task/zero_variance_groups": step % 5, "task/groups": 16}
            if step % 10 == 0:
                row.update({"val/pass_at_1": step / 200, "task/eval_a_accuracy": step / 150,
                            "task/eval_b_accuracy": step / 400})
            writer.log_metrics(row, step=step)
    with RunWriter(runs / "evaluated") as writer:
        writer.write_run(mode="eval", config={"eval_only": True})
        writer.log_metrics({"critic/rewards/mean": 0.5, "val/pass_at_1": 0.5, "response_length/mean": 900.0,
                            "task/eval_a_accuracy": 0.25, "task/eval_b_accuracy": 0.75}, step=0)
    script, bundle = cut(export_html(RunStore(runs), tmp_path / "report.html").read_bytes())
    states = {name: f"#tab=overview&run={name}" for name in ("empty", "one", "long", "evaluated")}
    mixed = "#tab=overview&run=long&cmp=one&cmp=evaluated&cmp=empty&ema=1&step=65"
    drawn = render_states(script, bundle, [*states.values(), mixed, "#tab=overview&run=evaluated&cmp=long"],
                          tmp_path / "node")
    if drawn is None:
        return
    assert drawing_problems(drawn) == []
    assert [state for state, parts in drawn["out"].items()
            if any(BROKEN_NUMBER.search(text) for text in (parts["page"], *parts["tips"]))] == []
    pages = {name: drawn["out"][state]["page"] for name, state in states.items()}
    assert all(len(re.findall(r'<div class="card[ "]', page)) == 6 and page.count('<section class="panel">') == 6
               for page in pages.values())  # six cards and six boxes, whatever was logged
    # No step: every panel says what is missing, and nothing is plotted.
    assert pages["empty"].count('class="pempty"') == 6 and "data-panel=" not in pages["empty"]
    assert "No train reward and no evaluation score was logged." in pages["empty"]
    # One step: a dot with its value next to it, not a line and not an empty canvas.
    one = panels_of(pages["one"])
    assert set(one) >= {"learning", "length", "signal", "drift", "timing"} and "pline" not in one["learning"]
    assert one["learning"].count('class="pdot') == 1 and '<text class="pval"' in one["learning"]
    assert ">0.4</text>" in one["learning"] and ">120</text>" in one["length"] and "pfill" in one["signal"]
    # Many steps: lines without a mark per point, and a thinned step axis.
    long = panels_of(pages["long"])
    assert list(long) == list(PANELS) and all("pmark" not in long[key] for key in ("length", "drift"))
    for key, box in long.items():
        ticks = re.findall(r'<text class="paxis"[^>]*text-anchor="middle">(\d+)</text>', box)
        assert 2 <= len(ticks) <= 9 and len(set(ticks)) == len(ticks), (key, ticks)
    assert ">10m</text>" in long["timing"]  # seconds are read in minutes once they are that long
    assert "multi-turn" in long["length"] and "task/zero_variance_groups" in long["signal"]
    # Only an evaluation: marked as such, bars for the splits, and no training curve.
    evaluated = panels_of(pages["evaluated"])
    assert pages["evaluated"].count("eval-only") == 2
    assert "no optimizer step: this run only evaluates" in pages["evaluated"]
    assert 'data-panel="eval_breakdown" data-step="0"' in evaluated["eval_breakdown"]
    assert evaluated["eval_breakdown"].count('class="pfill') == 2 and "pline" not in evaluated["learning"]
    # Runs of every shape laid over one another.
    assert 'class="plock' not in drawn["out"][mixed]["page"] and "pring" in drawn["out"][mixed]["page"]


def test_a_pin_or_a_run_named_like_an_object_property_finds_nothing_inherited(tmp_path):
    """``constructor`` and its kind are on every object: a stored pin or a run id spelled like one must be
    looked up among what the run logged and nowhere else, or the chart code is handed a function."""
    runs = tmp_path / "runs"
    inherited = ["constructor", "hasOwnProperty", "toString", "isPrototypeOf", "valueOf", "__proto__"]
    for name in ("constructor", "toString", "plain"):
        with RunWriter(runs / name) as writer:
            for step in (1, 2, 3):
                writer.log_metrics({"critic/rewards/mean": step / 4, "timing_s/train": 1.0, "loss": 1.0 / step},
                                   step=step)
    script, bundle = cut(export_html(RunStore(runs), tmp_path / "report.html").read_bytes())
    assert sorted(bundle["snapshot"]) == ["constructor", "plain", "toString"]
    states = [f"#tab=overview&run={run}&explorer=1&cmp={other}&cmp=valueOf"
              for run, other in (("plain", "constructor"), ("constructor", "toString"), ("toString", "plain"))]
    states += [f"#tab={tab}&run=constructor" for tab in ("trajectories", "audit", "timeline")]
    stored = json.dumps([*inherited, "loss", "loss", "constructor"])
    drawn = render_states(script, bundle, states, tmp_path / "node", clicks=[(states[0], "pin")],
                          storage={"mint-obs-pins": stored})
    if drawn is None:
        return
    assert drawing_problems(drawn) == []
    for state in states[:3]:
        page = drawn["out"][state]["page"]
        assert "Pinned metrics" in page and page.count("not logged by this run") == len(inherited)
        pinned = page[page.index("Pinned metrics"):page.index('class="explorer"')]
        assert re.findall(r'data-chart="([^"]*)"', pinned) == ["loss"]  # the one real metric, once: no duplicate
        assert pinned.count('data-act="pin"') == len(inherited) + 1
        assert len(panels_of(page)) == 6 and "pline cmp" in panels_of(page)["learning"]  # the overlay drew too
    assert json.loads(drawn["storage"]["mint-obs-pins"]) != json.loads(stored)  # a click rewrote the list
    assert all(isinstance(name, str) for name in json.loads(drawn["storage"]["mint-obs-pins"]))


def heights(box: str) -> list[float]:
    """Every y coordinate a panel plots a value at: its dots and the corners of its lines."""
    found = [float(y) for y in re.findall(r'<circle class="p(?:dot|ring|mark)[^>]* cy="(-?[0-9.]+)"', box)]
    for path in re.findall(r'<path class="pline[^>]* d="([^"]*)"', box):
        found += [float(y) for y in re.findall(r",(-?[0-9.]+)", path)]
    return found


def left_ticks(box: str) -> list[str]:
    return re.findall(r'<text class="paxis"[^>]*text-anchor="end">([^<]*)</text>', box)


def test_an_overlaid_line_is_scaled_on_the_axis_it_is_drawn_on(tmp_path):
    """A training run whose reward is not on 0..1 keeps its evaluation on a right axis; a run that only
    evaluated has the same series on its left axis. Laid over one another, in either order, each line is
    scaled and drawn on one and the same axis: the one this run's panel gives that series."""
    runs = tmp_path / "runs"
    with RunWriter(runs / "trained") as writer:
        writer.log_metrics({"val/reward/mean": 200.0}, step=0)
        for step in (1, 2, 3, 4):
            row = {"critic/rewards/mean": 1.0 + 2 * step, "timing_s/train": 1.0}
            writer.log_metrics({**row, "val/reward/mean": 200.0 + 50 * step} if step % 2 == 0 else row, step=step)
    with RunWriter(runs / "evaluated") as writer:
        writer.write_run(mode="eval", config={"eval_only": True})
        writer.log_metrics({"val/reward/mean": 300.0}, step=0)
    script, bundle = cut(export_html(RunStore(runs), tmp_path / "report.html").read_bytes())
    learning = {name: next(panel for panel in bundle["snapshot"][name]["overview"]["panels"]
                           if panel["key"] == "learning") for name in ("trained", "evaluated")}
    assert [(line["key"], line["axis"]) for line in learning["trained"]["series"]] == [
        ("train_reward", "left"), ("eval_score", "right")]
    assert [(line["key"], line["axis"]) for line in learning["evaluated"]["series"]] == [("eval_score", "left")]
    alone, over = "#tab=overview&run=trained", "#tab=overview&run=trained&cmp=evaluated"
    under = "#tab=overview&run=evaluated&cmp=trained"
    drawn = render_states(script, bundle, [alone, over, under, f"{over}&ema=1", f"{under}&ema=1"], tmp_path / "node")
    if drawn is None:
        return
    assert drawing_problems(drawn) == []
    boxes = {state: panels_of(parts["page"])["learning"] for state, parts in drawn["out"].items()}
    # Over the training run: the other run's 300 is an evaluation score, so it belongs to the right axis
    # and leaves the reward axis (3..9) as it was.
    assert left_ticks(boxes[over]) == left_ticks(boxes[alone]) and "pring" in boxes[over]
    assert max(float(tick) for tick in left_ticks(boxes[over])) < 20
    # Over the run that only evaluated: there is one axis, and it has to reach the other run's 400.
    assert 'class="pline cmp' in boxes[under] and max(float(tick) for tick in left_ticks(boxes[under])) >= 300
    for state, box in boxes.items():  # nothing is plotted outside the plot area in either direction
        assert heights(box) and all(14.0 <= y <= 176.0 for y in heights(box)), (state, heights(box))


def test_an_overlaid_run_without_a_smoothed_line_is_drawn_raw_and_the_crosshair_leaves_with_the_pointer(
        demo_root, tmp_path):
    script, bundle = cut(export_html(RunStore(demo_root), tmp_path / "report.html").read_bytes())
    for panel in bundle["snapshot"]["demo-sync-rl"]["overview"]["panels"]:
        for at, line in enumerate(panel["series"]):  # an older or a half-written payload
            line["smooth"] = [None, "x", [1]][at % 3] if at % 2 else line.pop("smooth") and None
    state = "#tab=overview&run=demo-async-rl&cmp=demo-sync-rl&ema=1"
    drawn = render_states(script, bundle, [state], tmp_path / "node")
    if drawn is None:
        return
    assert drawing_problems(drawn) == []
    boxes = panels_of(drawn["out"][state]["page"])
    for key in ("learning", "length", "drift", "eval_breakdown"):
        mine = len(re.findall(r'<path class="pline c[0-9]', boxes[key]))
        assert len(re.findall(r'<path class="pline cmp', boxes[key])) == mine > 0, key  # every line has its twin
    assert any('class="cross"' in tip for tip in drawn["out"][state]["tips"])  # it was there while hovering
    assert drawn["out"][state]["left"] == [""] * 9  # all 9 panels cleared once the pointer has left the page


def test_stale_run_badge_and_tooltip_render_cleanly_in_the_report(tmp_path):
    runs = tmp_path / "runs"
    (runs / "silent").mkdir(parents=True)
    # Legacy run without pid/host_id whose files are older than STALE_AFTER_S -> stale.
    run_file = runs / "silent" / "run.json"
    run_file.write_text(json.dumps({"started_at": "2026-01-01T00:00:00Z", "model": "m"}) + "\n", encoding="utf-8")
    old = 1_000_000.0
    os.utime(run_file, (old, old))
    script, bundle = cut(export_html(RunStore(runs), tmp_path / "report.html").read_bytes())
    assert bundle["runs"]["runs"][0]["status"] == "stale"
    assert bundle["runs"]["runs"][0]["status_detail"] == views_module._stale_note()
    assert bundle["snapshot"]["silent"]["run"]["status"] == "stale"
    assert bundle["snapshot"]["silent"]["run"]["status_detail"] == views_module._stale_note()
    assert ".badge.stale" in static_text("style.css")
    assert "30+ min" not in static_text("app.js")  # threshold comes from Python, never hardcoded in JS
    state = "#tab=overview&run=silent"
    drawn = render_states(script, bundle, [state], tmp_path / "node")
    if drawn is None:
        return
    assert drawing_problems(drawn) == []
    assert '<span class="badge stale" data-tip=' in drawn["out"][state]["page"]
    assert any(views_module._stale_note() in tip for tip in drawn["out"][state]["tips"])


def test_learning_curve_grid_encloses_points_without_persistent_lock_line(tmp_path):
    """Regression for --skip-initial-eval with step=1 in URL and an interrupted step 5:
    the Y grid spans [14.0, 176.0] so points stay inside the grid, no persistent .plock vertical line
    or click-to-lock action is drawn on Overview panels, and the note omits the step 0 baseline."""
    runs = tmp_path / "runs"
    with RunWriter(runs / "sync-skip") as writer:
        writer.write_run(mode="sync", config={"total_steps": 50, "skip_initial_eval": True})
        for step, reward in enumerate((0.5, 0.484375, 0.3875, 0.5375), 1):
            writer.log_metrics({
                "critic/rewards/mean": reward, "response_length/mean": 4500.0 + step * 1000.0,
                "response_length/clip_ratio": 0.0 if step < 4 else 0.0875,
                "rollout_corr/k3_kl": 0.011, "train_infer_mismatch/k3_kl": 0.012,
                "rollout_corr/rollout_is_eff_sample_size": 0.98,
                "timing_s/rollout": 350.0, "timing_s/train": 80.0, "timing_s/publish": 50.0, "timing_s/step": 480.0,
            }, step=step)
        for step in range(1, 6):  # step 5 logged rollouts and checkpoints before aborting prior to metrics.jsonl
            for group in range(2):
                for at, reward in enumerate((1.0, 0.0 if group == 0 else 1.0)):
                    writer.log_rollout({"step": step, "group_id": f"g{group}@{step}",
                                        "rollout_id": f"r-{step}-{group}-{at}", "reward": reward,
                                        "outcome": {"status": "verdict"}})
        writer.log_checkpoint({"step": 5, "kind": "state", "name": "state-step0005",
                               "path": "mint://run/checkpoints/state-step0005"})
    with RunWriter(runs / "neg-reward") as writer:
        writer.log_eval({"pass_at_1": 0.5}, step=0)
        for step, reward in enumerate((-0.25, 0.5), 1):
            writer.log_metrics({"critic/rewards/mean": reward, "timing_s/train": 1.0}, step=step)

    style = static_text("style.css")
    assert ".plock" not in style

    script, bundle = cut(export_html(RunStore(runs), tmp_path / "report.html").read_bytes())
    locked = "#tab=overview&run=sync-skip&step=1"
    neg_over = "#tab=overview&run=neg-reward&cmp=sync-skip"
    drawn = render_states(script, bundle, [locked, "#tab=overview&run=sync-skip", neg_over], tmp_path / "node")
    if drawn is None:
        return
    assert drawing_problems(drawn) == []
    boxes = panels_of(drawn["out"][locked]["page"])
    box = boxes["learning"]
    grid_ys = [float(y) for y in re.findall(r'<line class="pgrid"[^>]* y1="(-?[0-9.]+)"', box)]
    assert min(grid_ys) == 14.0 and max(grid_ys) == 176.0  # grid frames the exact plot area [PT, PH - PB]
    assert left_ticks(box) == ["0.35", "0.4", "0.45", "0.5", "0.55"]
    assert all(14.0 <= y <= 176.0 for y in heights(box))
    # No persistent lock line or click-to-lock handler is emitted on Overview charts; hover crosshair still works.
    assert "plock" not in drawn["out"][locked]["page"] and 'data-act="lock"' not in drawn["out"][locked]["page"]
    assert any('class="cross"' in tip for tip in drawn["out"][locked]["tips"])
    assert "train reward: optimizer steps only · no evaluation logged" in box
    assert "step 0 baseline" not in box
    # Negative rewards never escape below the bottom axis line.
    neg_box = panels_of(drawn["out"][neg_over]["page"])["learning"]
    assert heights(neg_box) and all(14.0 <= y <= 176.0 for y in heights(neg_box))


def test_y_scale_handles_zero_crossings_near_constants_seconds_units_and_tiny_ticks(tmp_path):
    """Node rendering regression for yScale and tickLabels edge cases:
    zero-crossing ticks snap to exact '0', near-constant series never collapse to NaN,
    seconds axes keep one uniform unit, and tiny sub-1e-3 ticks never repeat labels."""
    runs = tmp_path / "runs"
    cases = {
        "zero-cross-a": [-0.25, 0.05],
        "zero-cross-b": [-0.55, 0.15],
        "near-const-1": [1.0, 1.000000000003],
        "near-const-1e6": [1e6, 1e6 + 2e-6],
        "near-const-float": [4.716207981110667, 4.716207981108566, 4.716207981105527],
        "tiny-2p5": [1e-4, 2e-4],
    }
    for name, rewards in cases.items():
        with RunWriter(runs / name) as writer:
            for step, reward in enumerate(rewards, 1):
                writer.log_metrics({"critic/rewards/mean": reward, "timing_s/train": 1.0}, step=step)
    for name, total_s in (("secs-115", 115.0), ("secs-240", 240.0), ("secs-6500", 6500.0)):
        with RunWriter(runs / name) as writer:
            writer.log_metrics({"timing_s/rollout": total_s, "timing_s/step": total_s}, step=1)

    script, bundle = cut(export_html(RunStore(runs), tmp_path / "report.html").read_bytes())
    states = {name: f"#tab=overview&run={name}" for name in (*cases, "secs-115", "secs-240", "secs-6500")}
    drawn = render_states(script, bundle, list(states.values()), tmp_path / "node")
    if drawn is None:
        return
    assert drawing_problems(drawn) == []
    assert [state for state, parts in drawn["out"].items()
            if any(BROKEN_NUMBER.search(text) for text in (parts["page"], *parts["tips"]))] == []

    # P1-1: cross-zero ticks snap exact zero with no floating-point residual like 6e-17 / 1e-16.
    for name in ("zero-cross-a", "zero-cross-b"):
        box = panels_of(drawn["out"][states[name]]["page"])["learning"]
        ticks = left_ticks(box)
        assert "0" in ticks and all("e-1" not in t for t in ticks), (name, ticks)
        assert heights(box) and all(14.0 <= y <= 176.0 for y in heights(box))

    # P1-2: near-constant series expand cleanly with finite, in-bounds coordinates and distinct labels.
    for name in ("near-const-1", "near-const-1e6", "near-const-float"):
        box = panels_of(drawn["out"][states[name]]["page"])["learning"]
        ticks = left_ticks(box)
        assert len(ticks) >= 2 and len(set(ticks)) == len(ticks), (name, ticks)
        assert heights(box) and all(14.0 <= y <= 176.0 for y in heights(box))

    # P2-1: seconds axes keep one uniform unit across every tick (never mixing s/m or m/h).
    for name, expected_unit in (("secs-115", "m"), ("secs-240", "m"), ("secs-6500", "h")):
        box = panels_of(drawn["out"][states[name]]["page"])["timing"]
        ticks = left_ticks(box)
        assert len(ticks) >= 2 and {t[-1] for t in ticks} == {expected_unit}, (name, ticks)

    # P2-2: sub-1e-3 ticks with 2.5 subdivision promote precision to eliminate duplicate labels.
    tiny_box = panels_of(drawn["out"][states["tiny-2p5"]]["page"])["learning"]
    tiny_ticks = left_ticks(tiny_box)
    assert len(tiny_ticks) >= 3 and len(set(tiny_ticks)) == len(tiny_ticks), tiny_ticks


def test_export_html_bundles_early_step_spikes_beyond_audit_limit_and_drills_offline(tmp_path):
    """P1-3: With > AUDIT_LIMIT (80) audited rollouts across 30 steps and the worst spike in early Step 3,
    ``export_html`` bundles per-step worst spikes union global top spikes union recent audits, preserves
    strict SHA-256 CSP, labels unbundled entries ``(not in export)``, and drills offline into Step 3's spike."""
    runs = tmp_path / "runs"
    with RunWriter(runs / "early-spike") as writer:
        writer.write_run(mode="sync", model="demo/model", config={"total_steps": 30})
        for step in range(1, 31):
            is_bad_step = step == 3
            writer.log_metrics({
                "critic/rewards/mean": 0.4 + 0.01 * step,
                "rollout_corr/k3_kl": 0.08 if is_bad_step else 0.002,
                "train_infer_mismatch/k3_kl": 0.08 if is_bad_step else 0.002,
                "train_infer_mismatch/max_abs_logp_diff": 13.63628 if is_bad_step else 0.05,
                "rollout_corr/rollout_is_eff_sample_size": 0.9,
                "timing_s/train": 1.0, "timing_s/step": 4.0,
            }, step=step)
            for slot in range(5):  # 150 audited rollouts (> AUDIT_LIMIT = 80)
                rid = f"s{step:02d}-r{slot}"
                writer.log_rollout({
                    "step": step, "group_id": f"g@{step}", "task_id": f"t{step}", "rollout_id": rid,
                    "reward": float(slot % 2), "outcome": {"status": "verdict"},
                    "segments": [{"index": 0, "turns": []}],
                })
                delta = -13.63628 if (step == 3 and slot == 2) else (-0.02 - 0.005 * slot)
                writer.log_token_audit({
                    "step": step, "rollout_id": rid, "segment_index": 0, "num_segments": 1,
                    "token_ids": [10, 11, 12, 13], "token_texts": ["prompt", "ans", ".", "end"],
                    "action_mask": [0, 1, 1, 1], "weights": [None, 1.0, 1.0, 1.0],
                    "behavior_logprobs": [None, -0.5, -1.81487, -0.2],
                    "trainer_logprobs": [None, -0.51, -1.81487 + delta, -0.21],
                    "ratios": [None, 0.99, 0.000001 if abs(delta) > 10 else 0.98, 0.99],
                    "mis_masked": [None, False, abs(delta) > 10, False],
                })

    raw = export_html(RunStore(runs), tmp_path / "early-spike.html").read_bytes()
    html = raw.decode("utf-8")
    policy = POLICY.findall(html)
    assert len(policy) == 1 and "sha256-" in policy[0]
    assert "'unsafe-inline'" not in policy[0].split("script-src")[1].split(";")[0]
    script, bundle = cut(raw)
    rollouts = bundle["rollouts"]["early-spike"]["rollouts"]
    worst_row = next(r for r in rollouts if r["rollout_id"] == "s03-r2")
    bundled_audits = bundle["audit"]["early-spike"]
    assert len(bundled_audits) == AUDIT_LIMIT
    assert str(worst_row["i"]) in bundled_audits
    assert bundled_audits[str(worst_row["i"])]["segments"][0]["stats"]["top_abs_pos"] == 2
    assert bundle["limits"]["early-spike"]["audited"] == 150
    assert bundle["limits"]["early-spike"]["audited_bundled"] == AUDIT_LIMIT

    # Offline Token Audit on Step 3 opens s03-r2 cleanly and marks unbundled rollouts `(not in export)`.
    step3_audit = "#tab=audit&run=early-spike&step=3&mode=drift"
    drawn = render_states(script, bundle, [step3_audit, "#tab=overview&run=early-spike"], tmp_path / "node")
    if drawn is None:
        return
    assert drawing_problems(drawn) == []
    audit_page = drawn["out"][step3_audit]["page"]
    assert "not included in this export" not in audit_page
    assert "s03-r2" in audit_page and "(not in export)" in audit_page
    assert "tk-focus" in audit_page and "Selected Token" in audit_page and "-13.636" in audit_page


def test_render_html_refuses_assets_it_cannot_inline(monkeypatch):
    real = export_module.static_text
    monkeypatch.setattr(export_module, "static_text",
                        lambda name: real(name) + "\n// </script>" if name == "app.js" else real(name))
    with pytest.raises(RuntimeError, match="closing tag"):
        render_html({})
    monkeypatch.setattr(export_module, "static_text", lambda name: real(name).replace(
        "<!-- offline-policy -->", "") if name == "index.html" else real(name))
    with pytest.raises(RuntimeError, match="exactly once"):
        render_html({})


# ===== Perfetto =====


def test_the_perfetto_file_is_the_run_timeline_as_a_chrome_trace(demo_root, tmp_path):
    store = RunStore(demo_root)
    out = export_perfetto(store, tmp_path / "deep" / "run.trace.json", "demo-async-rl")
    trace = json.loads(out.read_text(encoding="utf-8"))
    assert trace == json.loads(json.dumps(api(store, "trace", {"run": "demo-async-rl", "download": "1"})))
    assert trace["displayTimeUnit"] == "ms"
    events = trace["traceEvents"]
    metadata = [event for event in events if event["ph"] == "M"]
    spans = [event for event in events if event["ph"] == "X"]
    assert events[:len(metadata)] == metadata and len(spans) == len(store.records("demo-async-rl").events)
    assert all(span["dur"] > 0 and span["ts"] >= 0 for span in spans)
    assert {event["args"]["name"] for event in metadata if event["name"] == "process_name"} >= {
        "step", "rollout", "trainer", "publish", "eval", "checkpoint"}
    # Sync run Perfetto export emits zero derived "C" buffer events (P2-1).
    sync_out = export_perfetto(store, tmp_path / "deep" / "sync.trace.json", "demo-sync-rl")
    sync_trace = json.loads(sync_out.read_text(encoding="utf-8"))
    assert [e for e in sync_trace["traceEvents"] if e.get("ph") == "C"] == []
    with pytest.raises(UnknownRunError):
        export_perfetto(store, tmp_path / "x.trace.json", "nope")
    assert not (tmp_path / "x.trace.json").exists()


def test_a_run_without_a_timeline_exports_an_empty_trace(tmp_path):
    with RunWriter(tmp_path / "runs" / "sft") as writer:
        writer.log_metrics({"loss": 1.0}, step=1)
    out = export_perfetto(RunStore(tmp_path / "runs"), tmp_path / "sft.trace.json", "sft")
    assert json.loads(out.read_text())["traceEvents"] == []


# ===== Read-only =====


def test_exports_never_write_into_the_runs_directory(demo_root, tmp_path):
    store, before = RunStore(demo_root), tree_state(demo_root)
    for target in (demo_root / "report.html", demo_root / "demo-async-rl" / "report.html",
                   demo_root / "new" / "deep" / "report.html", demo_root / "demo-sync-rl" / ".." / "r.html"):
        with pytest.raises(ValueError, match="inside the runs directory"):
            export_html(store, target)
        with pytest.raises(ValueError, match="inside the runs directory"):
            export_perfetto(store, target, "demo-async-rl")
    link = tmp_path / "link"
    link.symlink_to(demo_root, target_is_directory=True)
    with pytest.raises(ValueError, match="inside the runs directory"):
        export_html(store, link / "report.html")
    export_html(store, tmp_path / "ok.html")
    export_perfetto(store, tmp_path / "ok.trace.json", "demo-sync-rl")
    assert tree_state(demo_root) == before and not (demo_root / "new").exists()


def test_offline_export_chart_zoom_and_overlay_expand_preserve_csp_and_work_offline(demo_root, tmp_path):
    """Offline single-file report preserves strict SHA-256 CSP, renders zoom triggers on all 6 panels,
    mini-charts and Timeline Gantt, and supports offline click-to-zoom and Overlay +N expansion."""
    raw = export_html(RunStore(demo_root), tmp_path / "zoom-report.html").read_bytes()
    html = raw.decode("utf-8")
    policy = POLICY.findall(html)
    assert len(policy) == 1
    bodies = INLINE_SCRIPT.findall(raw)
    assert len(bodies) == 1
    digest = base64.b64encode(hashlib.sha256(bodies[0]).digest()).decode("ascii")
    assert f"script-src 'sha256-{digest}'" in policy[0]
    assert "'unsafe-inline'" not in policy[0].split("script-src")[1].split(";")[0]

    script, bundle = cut(raw)
    run, sync_run = "demo-async-rl", "demo-sync-rl"
    plain, sync_plain, drawer, timeline, ema_heavy = (
        f"#tab=overview&run={run}",
        f"#tab=overview&run={sync_run}",
        f"#tab=overview&run={run}&explorer=1",
        f"#tab=timeline&run={run}&step=3",
        f"#tab=overview&run={run}&explorer=1&ema=1&emaw=0.90",
    )
    drawn = render_states(
        script,
        bundle,
        [plain, sync_plain, drawer, timeline, ema_heavy],
        tmp_path / "node-zoom-export",
        clicks=[(plain, "zoom"), (timeline, "zoom")],
    )
    if drawn is None:
        return
    assert drawing_problems(drawn) == []
    ov_page = drawn["out"][plain]["page"]
    assert ov_page.count('data-act="zoom" data-zkind="panel"') == 9
    assert ov_page.count('data-zoomable="1"') == 8  # drift keeps data-drill="audit"
    assert 'data-role="ema-smooth"' in ov_page and 'class="ema-val"' in ov_page
    sync_page = drawn["out"][sync_plain]["page"]
    assert sync_page.count('data-act="zoom" data-zkind="panel"') == 6
    assert sync_page.count('data-zoomable="1"') == 5
    ema_page = drawn["out"][ema_heavy]["page"]
    assert 'value="0.90"' in ema_page and ">0.90</span>" in ema_page and "line faint" in ema_page
    assert drawn["out"][drawer]["page"].count('data-act="zoom" data-zkind="chart"') > 90
    assert 'data-act="zoom" data-zkind="gantt"' in drawn["out"][timeline]["page"]

    # Also verify >6 runs in an offline export renders clickable +N more toggle cleanly under CSP.
    runs = tmp_path / "many-runs"
    for i in range(9):
        with RunWriter(runs / f"exp-{i:02d}") as w:
            w.log_metrics({"critic/rewards/mean": 0.1 * (i + 1), "timing_s/train": 1.0}, step=1)
    many_raw = export_html(RunStore(runs), tmp_path / "many.html").read_bytes()
    assert POLICY.findall(many_raw.decode("utf-8")) == policy  # script CSP hash is invariant
    many_script, many_bundle = cut(many_raw)
    many_state = "#tab=overview&run=exp-08"
    many_drawn = render_states(many_script, many_bundle, [many_state], tmp_path / "node-many",
                               clicks=[(many_state, "toggle-cmpset")])
    assert drawing_problems(many_drawn) == []
    assert 'data-act="toggle-cmpset" aria-expanded="false">+2 more</button>' in many_drawn["out"][many_state]["page"]
    assert ('data-act="toggle-cmpset" aria-expanded="true">Show less</button>'
            in many_drawn["out"][f"{many_state} click toggle-cmpset 0"]["page"])


def test_async_5_swimlane_timeline_compact_workers_and_late_step_rendering_in_report(tmp_path):
    """Offline report + Node rendering test for:
    - Async Overview 9 panels (including async_staleness stack + staleness_max overlay + max_staleness ref line)
    - Async 5-swimlane Timeline with >24 packed workers defaulting to compact concurrency + density band
      and clickable 'Expand all 28 workers' toggle
    - Step N Consumed lifecycle window covering Step N's consumed rollouts (not 0-overlap!)
    - Late-step (>3000 spans) Timeline rendering cleanly without blind head truncation."""
    runs = tmp_path / "runs"
    async_dir = runs / "wide-async"
    with RunWriter(async_dir) as w:
        w.write_run(mode="async", config={
            "groups_per_step": 4, "sampling_steps_ahead": 2, "max_staleness": 8,
        })
        w.log_eval({"pass_at_1": 0.4}, step=0)
        for step in (1, 2):
            w.log_metrics({
                "critic/rewards/mean": 0.4 + 0.1 * step,
                "val/pass_at_1": 0.4 + 0.1 * step,
                "response_length/mean": 200.0,
                "rollout_corr/k3_kl": 0.005,
                "timing_s/buffer_wait": 10.0 if step == 1 else 0.01,
                "timing_s/train": 15.0, "timing_s/publish": 5.0, "timing_s/rollout_wall": 45.0,
                "timing_s/step": 30.0 if step == 1 else 20.01,
                "async/completed_backlog": 6.0, "async/in_flight_groups": 7.0,
                "async/trainer_version": step, "async/staleness_mean": float(step - 1),
                "async/staleness_max": float(step),
            }, step=step)
        # 7 groups x 4 rollouts = 28 concurrent overlapping rollouts (> 24 compact threshold).
        for g_idx in range(7):
            step_v = 1 if g_idx < 4 else 2
            gid = f"math-slot{g_idx:05d}-r0"
            for r_idx in range(4):
                w.log_rollout({
                    "step": step_v, "rollout_id": f"{gid}/r{r_idx:03d}", "group_id": gid,
                    "task_id": f"t-{g_idx}", "reward": 1.0 if r_idx % 2 == 0 else 0.0,
                    "outcome": {"status": "verdict"}, "min_policy_version": 0, "max_policy_version": 0,
                })

    ev_rows = [
        {"name": "step 1", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 0, "dur": 30_000_000,
         "args": {"step": 1}},
        {"name": "forward_backward", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 10_000_000,
         "dur": 12_000_000, "args": {"step": 1}},
        {"name": "optim_step", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 22_000_000,
         "dur": 3_000_000, "args": {"step": 1}},
        {"name": "publish v1", "cat": "publish", "ph": "X", "pid": 4, "tid": 0, "ts": 25_000_000,
         "dur": 5_000_000, "args": {"step": 1, "policy_version": 1}},
        {"name": "step 2", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 50_000_000,
         "dur": 20_000_000, "args": {"step": 2}},
        {"name": "forward_backward", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 50_010_000,
         "dur": 12_000_000, "args": {"step": 2}},
        {"name": "optim_step", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 62_010_000,
         "dur": 3_000_000, "args": {"step": 2}},
        {"name": "publish v2", "cat": "publish", "ph": "X", "pid": 4, "tid": 0, "ts": 65_010_000,
         "dur": 4_990_000, "args": {"step": 2, "policy_version": 2}},
    ]
    for g_idx in range(7):
        gid = f"math-slot{g_idx:05d}-r0"
        for r_idx in range(4):
            # All 28 rollouts overlap at t=1..9s (well before step 2's wall-clock [50s, 70s]!).
            ev_rows.append({
                "name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": r_idx,
                "ts": 500_000 + g_idx * 100_000, "dur": 9_000_000,
                "args": {"rollout_id": f"{gid}/r{r_idx:03d}", "slot": g_idx, "policy_version": 0},
            })
    (async_dir / "events.jsonl").write_text("\n".join(json.dumps(r) for r in ev_rows) + "\n", encoding="utf-8")

    # Sync run with 65 steps x 50 rollout spans = 3250 rollout spans (> GANTT_LIMIT = 3000) to verify Step 65 renders!
    many_dir = runs / "late-step"
    with RunWriter(many_dir) as w:
        w.write_run(mode="sync")
        many_ev = []
        for s in range(1, 66):
            w.log_metrics({"timing_s/rollout": 1.0, "timing_s/train": 1.0, "timing_s/step": 2.0}, step=s)
            base = (s - 1) * 2_000_000
            many_ev.append({"name": f"step {s}", "cat": "step", "ph": "X", "pid": 1, "tid": 0,
                            "ts": base, "dur": 2_000_000, "args": {"step": s}})
            for k in range(50):
                many_ev.append({"name": f"r-{s}-{k}", "cat": "rollout", "ph": "X", "pid": 2, "tid": k % 4,
                                "ts": base + k * 10_000, "dur": 5_000, "args": {"step": s}})
        (many_dir / "events.jsonl").write_text("\n".join(json.dumps(r) for r in many_ev) + "\n", encoding="utf-8")

    raw = export_html(RunStore(runs), tmp_path / "async-timeline.html").read_bytes()
    script, bundle = cut(raw)
    ov_st = "#tab=overview&run=wide-async"
    tl_st = "#tab=timeline&run=wide-async&step=2"
    late_st = "#tab=timeline&run=late-step&step=65"
    drawn = render_states(
        script, bundle, [ov_st, tl_st, late_st], tmp_path / "node-async-tl",
        clicks=[(tl_st, "toggle-workers"), (tl_st, "agantt"), (tl_st, "zoom")],
    )
    if drawn is None:
        return
    assert drawing_problems(drawn) == []

    # 1. Overview async panels (including async_staleness stack + overlay line + ref line).
    ov_page = drawn["out"][ov_st]["page"]
    ov_panels = panels_of(ov_page)
    assert list(ov_panels) == list(PANELS) + list(ASYNC_PANELS)
    assert "pfill" in ov_panels["async_staleness"] and "pline" in ov_panels["async_staleness"]
    assert "max_staleness 8" in ov_panels["async_staleness"]
    assert "Wait ratio" in ov_page and "Backlog" in ov_page

    # 2. Async 5-swimlane Timeline on Step 2: default Consumed lifecycle window covers Step 2's 12 rollouts!
    tl_page = drawn["out"][tl_st]["page"]
    for lane in ("trainer", "publish", "rollout", "groups", "backlog"):
        assert f'data-swimlane="{lane}"' in tl_page, lane
    assert "Step 2 consumed 12 rollout(s)" in tl_page
    assert 'data-agantt="lifecycle" aria-pressed="true"' in tl_page
    assert "v1 live" in tl_page and "v2 live" in tl_page
    assert "gl-gen" in tl_page and "gl-wait" in tl_page and "\u2192 S2" in tl_page
    assert "at-bl-ready" in tl_page and "at-bl-run" in tl_page and "at-cap" in tl_page
    # > 24 workers defaults to compact concurrency curve + density band + Expand button.
    assert "at-density-track" in tl_page and "Expand all 28 workers" in tl_page
    # P1-1: time-weighted compact peak never exceeds worker_count (28).
    assert "peak 28 / 28" in tl_page
    # P2-6: non-absolute inline swatch class .sw-bad for failed legend (never .g-bar bad).
    assert '<i class="sw-bad"></i>failed' in tl_page and '<i class="g-bar bad"></i>failed' not in tl_page
    expanded_page = drawn["out"][f"{tl_st} click toggle-workers 0"]["page"]
    assert "Collapse workers" in expanded_page and "worker 0" in expanded_page and "worker 27" in expanded_page

    # 3. Late-step (Step 65 out of >3250 spans) renders cleanly without 3000-event head truncation.
    late_page = drawn["out"][late_st]["page"]
    assert "r-65-49" in late_page and "step 65" in late_page


def test_p1_p2_ui_regressions_time_weighted_peak_window_legend_eval_sampling_and_ema(tmp_path):
    """Offline report + Node DOM regressions for:
    - P1-1: sequential non-overlapping spans inside a bucket keep compact peak <= worker_count
    - P2-3: live-edge generating group renders solid open bar with 'generating' tag and NO hatched wait bar
    - P2-5: eval-heavy sync run (>3000 eval spans) keeps late step 65 in Whole run mode
    - P2-7: Rollout Producer Pool version legend shows only versions in the current window
    - EMA slider works on async Overview panels (async_latency, async_backlog, async_staleness overlay)."""
    runs = tmp_path / "runs"
    async_dir = runs / "async-p1"
    with RunWriter(async_dir) as w:
        w.write_run(mode="async", config={"groups_per_step": 1, "group_size": 28, "max_staleness": 16})
        w.log_eval({"pass_at_1": 0.4}, step=0)
        for s in (1, 2, 3):
            w.log_metrics({
                "critic/rewards/mean": 0.2 + 0.25 * (s % 2), "val/pass_at_1": 0.4 + 0.1 * s,
                "response_length/mean": 200.0, "rollout_corr/k3_kl": 0.005,
                "timing_s/buffer_wait": 1.0, "timing_s/train": 5.0, "timing_s/step": 6.0,
                "async/completed_backlog": float(2 + 4 * (s % 2)), "async/in_flight_groups": 3.0,
                "async/trainer_version": s, "async/staleness_mean": float(s),
                "async/staleness_max": float(2 + 5 * (s % 2)),
            }, step=s)
        # Step 1 uses v1, Step 2 uses v2, Step 3 uses v9 (so Step 1 window only has v1, not v9!).
        for s, ver in ((1, 1), (2, 2), (3, 9)):
            gid = f"g{s}"
            for r_idx in range(28):
                w.log_rollout({
                    "step": s, "rollout_id": f"{gid}/r{r_idx:03d}", "group_id": gid, "task_id": f"t{s}",
                    "reward": 1.0 if r_idx % 2 == 0 else 0.0, "outcome": {"status": "verdict"},
                    "min_policy_version": ver, "max_policy_version": ver,
                })
    ev_rows = []
    # 3 non-overlapping waves of 28 concurrent rollouts:
    # Wave 1 (v1) + Wave 2 (v2) sit inside Step 1's window [0, 10s] (56 spans, true peak 28, NO v9!).
    # Wave 3 (v9) runs later at [12s, 14s] for Step 3 [16s, 20s].
    wave_starts = {1: 0, 2: 3_000_000, 3: 12_000_000}
    step_starts = {1: 6_000_000, 2: 11_000_000, 3: 16_000_000}
    for s, ver in ((1, 1), (2, 2), (3, 9)):
        wave_t0 = wave_starts[s]
        st0 = step_starts[s]
        ev_rows.append({"name": f"step {s}", "cat": "step", "ph": "X", "pid": 1, "tid": 0,
                        "ts": st0, "dur": 4_000_000, "args": {"step": s}})
        ev_rows.append({"name": "forward_backward", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0,
                        "ts": st0 + 500_000, "dur": 2_500_000, "args": {"step": s}})
        ev_rows.append({"name": "optim_step", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0,
                        "ts": st0 + 3_000_000, "dur": 1_000_000, "args": {"step": s}})
        for r_idx in range(28):
            ev_rows.append({
                "name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": r_idx % 16,
                "ts": wave_t0, "dur": 2_000_000,
                "args": {"rollout_id": f"g{s}/r{r_idx:03d}", "slot": s, "policy_version": ver},
            })
    # Live-edge generating group g4: only 3 of group_size=28 finished.
    for r_idx in range(3):
        ev_rows.append({
            "name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": r_idx,
            "ts": 25_000_000, "dur": 1_000_000,
            "args": {"rollout_id": f"g4/r{r_idx:03d}", "slot": 4, "policy_version": 9},
        })
    (async_dir / "events.jsonl").write_text("\n".join(json.dumps(r) for r in ev_rows) + "\n", encoding="utf-8")

    # Eval-heavy sync run (>3000 eval spans across 65 steps) to verify P2-5 preserves step 65 in Whole run!
    eval_heavy = runs / "eval-heavy"
    with RunWriter(eval_heavy) as w:
        w.write_run(mode="sync")
        e_rows = []
        for s in range(1, 66):
            w.log_metrics({"timing_s/rollout": 1.0, "timing_s/train": 1.0, "timing_s/step": 2.0}, step=s)
            base = (s - 1) * 2_000_000
            e_rows.append({"name": f"step {s}", "cat": "step", "ph": "X", "pid": 1, "tid": 0,
                           "ts": base, "dur": 2_000_000, "args": {"step": s}})
            for k in range(55):  # 65 * 55 = 3575 eval spans (> 3000 GANTT_LIMIT!)
                e_rows.append({"name": f"ev-{s}-{k}", "cat": "eval", "ph": "X", "pid": 5, "tid": k % 4,
                               "ts": base + k * 5_000, "dur": 4_000, "args": {"step": s}})
        (eval_heavy / "events.jsonl").write_text("\n".join(json.dumps(r) for r in e_rows) + "\n", encoding="utf-8")

    raw = export_html(RunStore(runs), tmp_path / "p1-p2-reg.html").read_bytes()
    script, bundle = cut(raw)
    st_ema = "#tab=overview&run=async-p1&ema=1&emaw=0.85"
    st_tl1 = "#tab=timeline&run=async-p1&step=1"
    st_tl3 = "#tab=timeline&run=async-p1&step=3"
    st_eval = "#tab=timeline&run=eval-heavy&step=65"
    drawn = render_states(
        script, bundle, [st_ema, st_tl1, st_tl3, st_eval], tmp_path / "node-p1-p2",
        clicks=[(st_tl3, "agantt"), (st_eval, "gantt")],
    )
    if drawn is None:
        return
    assert drawing_problems(drawn) == []

    # EMA slider applies faint raw + smoothed lines to async_latency, async_backlog, AND async_staleness overlay.
    ema_panels = panels_of(drawn["out"][st_ema]["page"])
    for key in ("async_latency", "async_backlog", "async_staleness"):
        assert "pline faint" in ema_panels[key], key

    # P1-1, P2-6 & P2-7: Step 1 lifecycle window has peak 28 / 28 (NOT 56 / 28!), inline sw-bad swatch,
    # and version legend contains v1 (not v9, which only runs after Step 1).
    tl1_page = drawn["out"][st_tl1]["page"]
    assert "peak 28 / 28" in tl1_page
    roll_head = tl1_page.split('data-swimlane="rollout"')[1].split("at-compact-row")[0]
    assert ">v1<" in roll_head and ">v9<" not in roll_head
    assert 'class="sw-bad"' in roll_head and 'class="g-bar bad"' not in roll_head

    # Whole run (3rd agantt button is index 2): peak STILL <= 28 / 28, v9 now appears, and live-edge g4 is generating!
    whole_page = drawn["out"][f"{st_tl3} click agantt 2"]["page"]
    assert "peak 28 / 28" in whole_page
    assert ">v9<" in whole_page.split('data-swimlane="rollout"')[1].split("at-compact-row")[0]
    assert "gl-gen stale-open open" in whole_page and ">generating<" in whole_page

    # P2-5: Eval-heavy Whole run (2nd gantt button is index 1) preserves step 65!
    eval_whole = drawn["out"][f"{st_eval} click gantt 1"]["page"]
    assert "step 65" in eval_whole

