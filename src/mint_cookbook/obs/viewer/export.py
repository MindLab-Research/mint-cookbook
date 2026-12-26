"""Offline exports: a single-file HTML report and a Perfetto trace.

``export_html`` writes one file that opens by double click, with no server and no network: the same page
and script the server sends, inlined, plus a JSON bundle holding the answers the script would have asked
the API for. The script reads the bundle instead of fetching, so the report and the live viewer cannot
drift apart. A ``Content-Security-Policy`` in the page forbids every connection and runs one script only:
the inlined one, named by the SHA-256 of its text (``script_hash``). There is no ``'unsafe-inline'`` for
scripts, so markup that reached the page some other way could not run anything.

The bundle is data inside a ``<script type="application/json">`` block. ``inline_json`` escapes ``<``,
``>``, ``&`` and the two Unicode line separators, so no prompt, tag or token text can close the block or
start markup. The run directory is never written to: outputs go where the caller says.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from .server import api, static_text
from .store import RunStore

ROLLOUT_LIMIT = 400  # full rollout rows bundled per run: the most recent ones
AUDIT_LIMIT = 80  # audited rollouts bundled per run
OFFLINE_POLICY = ("default-src 'none'; style-src 'unsafe-inline'; script-src '{script}'; img-src data:; "
                  "base-uri 'none'; form-action 'none'")  # `{script}`: the hash of the one inline script
# U+2028 and U+2029 end a line in JavaScript source; they are spelled by code point so that no editor
# or tool can turn them into the invisible characters themselves.
_ESCAPES = {"<": "\\u003c", ">": "\\u003e", "&": "\\u0026", chr(0x2028): "\\u2028", chr(0x2029): "\\u2029"}
_STYLE_LINK = '<link rel="stylesheet" href="style.css" />'
_SCRIPT_LINK = '<script src="app.js" defer></script>'
_POLICY_SLOT = "<!-- offline-policy -->"


def inline_json(payload: Any) -> str:
    """``payload`` as JSON that is safe inside an HTML ``<script>`` block and still parses to the same value."""
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=str)
    for char, escape in _ESCAPES.items():
        text = text.replace(char, escape)
    return text


def script_hash(text: str) -> str:
    """The CSP hash source of an inline script whose text is ``text``: ``sha256-`` and the Base64 of the
    SHA-256 of its UTF-8 bytes. It is a function of the text alone, so the same script gives the same hash."""
    return "sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii")


def offline_policy(script_text: str) -> str:
    """The report's ``Content-Security-Policy``: no connection, and no script but the one with this text."""
    return OFFLINE_POLICY.format(script=script_hash(script_text))


def _select_audited(index: list[dict[str, Any]], audit_limit: int) -> list[dict[str, Any]]:
    """Choose up to ``audit_limit`` audited rollouts for an offline bundle: per-step worst spike
    (by ``max_abs_diff``) union global top spikes union most recent, so early-step spikes remain
    inspectable in offline reports while bounding report size."""
    if audit_limit <= 0:
        return []
    audited = [row for row in index if row.get("audit")]
    if len(audited) <= audit_limit:
        return audited

    def score(row: dict[str, Any]) -> tuple[int, float, float, int]:
        summary = row.get("audit_summary")
        if isinstance(summary, dict) and summary.get("max_abs_diff") is not None:
            k3 = summary.get("k3_kl")
            return (1, float(summary["max_abs_diff"]), float(k3) if k3 is not None else -1.0, int(row["i"]))
        return (0, 0.0, 0.0, int(row["i"]))

    by_step: dict[Any, dict[str, Any]] = {}
    for row in audited:
        step = row.get("step")
        if step not in by_step or score(row) > score(by_step[step]):
            by_step[step] = row
    per_step = sorted(by_step.values(), key=score, reverse=True)
    top_global = sorted(audited, key=score, reverse=True)[: max(audit_limit // 4, 1)]
    recent = list(reversed(audited))

    chosen: dict[int, dict[str, Any]] = {}
    for bucket in (per_step, top_global, recent):
        for row in bucket:
            if len(chosen) >= audit_limit:
                break
            chosen.setdefault(int(row["i"]), row)
        if len(chosen) >= audit_limit:
            break
    return [chosen[idx] for idx in sorted(chosen)]


def build_bundle(store: RunStore, run_ids: list[str] | None = None, *, rollout_limit: int = ROLLOUT_LIMIT,
                 audit_limit: int = AUDIT_LIMIT) -> dict[str, Any]:
    """The API answers for ``run_ids`` (every run when ``None``), keyed by route and then by run id.

    Rollout rows and token audits are large, so only the most recent ``rollout_limit`` full rollouts and
    up to ``audit_limit`` audited rollouts (per-step worst spikes union global top spikes union most
    recent) of each run are bundled; ``limits`` records what was left out.
    """
    known = store.run_ids()
    chosen = known if run_ids is None else list(dict.fromkeys(run_ids))
    for run_id in chosen:  # raises on an unsafe or unknown id before anything is written
        store.records(run_id)
    listing = api(store, "runs", {})
    bundle: dict[str, Any] = {
        "runs": {**listing, "runs": [run for run in listing["runs"] if run["id"] in chosen]},
        "snapshot": {}, "rollouts": {}, "rollout": {}, "audit": {}, "trace": {}, "csv": {}, "limits": {},
        "exported_at": time.time(),
    }
    for run_id in chosen:
        params = {"run": run_id}
        for route in ("snapshot", "trace", "csv"):
            bundle[route][run_id] = api(store, route, params)
        bundle["rollouts"][run_id] = api(store, "rollouts", {**params, "include_audit": "1"})
        index = bundle["rollouts"][run_id]["rollouts"]
        kept = index[-rollout_limit:] if rollout_limit else []
        audited = _select_audited(index, audit_limit)
        bundle["rollout"][run_id] = {str(row["i"]): api(store, "rollout", {**params, "i": str(row["i"])})
                                     for row in kept}
        bundle["audit"][run_id] = {str(row["i"]): api(store, "audit", {**params, "i": str(row["i"])})
                                   for row in audited}
        bundle["limits"][run_id] = {"rollouts": len(index), "rollouts_bundled": len(kept),
                                    "audited": sum(1 for row in index if row["audit"]),
                                    "audited_bundled": len(audited)}
    return bundle


def render_html(bundle: dict[str, Any]) -> str:
    """The report page: ``index.html`` with the style, the script and ``bundle`` inlined."""
    page, style, script = static_text("index.html"), static_text("style.css"), static_text("app.js")
    # A browser reads CR LF and CR as LF before it hashes a script: the hashed text uses LF only.
    script = "\n" + script.replace("\r\n", "\n").replace("\r", "\n") + "\n"
    for slot in (_STYLE_LINK, _SCRIPT_LINK, _POLICY_SLOT):
        if page.count(slot) != 1:
            raise RuntimeError(f"index.html must contain {slot!r} exactly once")
    if "</style" in style.lower() or "</script" in script.lower():
        raise RuntimeError("the packaged style or script cannot be inlined: it contains a closing tag")
    policy = offline_policy(script)
    page = page.replace(_POLICY_SLOT, f'<meta http-equiv="Content-Security-Policy" content="{policy}" />')
    page = page.replace(_STYLE_LINK, f"<style>\n{style}\n</style>")
    data = f'<script id="bundle" type="application/json">{inline_json(bundle)}</script>'
    return page.replace(_SCRIPT_LINK, f"{data}\n<script>{script}</script>")


def _output(store: RunStore, out_path: str | Path) -> Path:
    out = Path(out_path)
    if out.resolve().is_relative_to(store.root):
        raise ValueError(f"refusing to write {out} inside the runs directory: the viewer never writes there")
    return out


def export_html(store: RunStore, out_path: str | Path, run_ids: list[str] | None = None) -> Path:
    """Write the offline report for ``run_ids`` (every run when ``None``) and return its path."""
    out = _output(store, out_path)
    html = render_html(build_bundle(store, run_ids))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8", newline="\n")  # byte for byte what was hashed, on every platform
    return out


def export_perfetto(store: RunStore, out_path: str | Path, run_id: str) -> Path:
    """Write one run's timeline as a Chrome Trace JSON file (open it at ``ui.perfetto.dev``)."""
    out = _output(store, out_path)
    trace = api(store, "trace", {"run": run_id, "download": "1"})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return out
