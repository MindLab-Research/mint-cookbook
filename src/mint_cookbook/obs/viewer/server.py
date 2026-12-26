"""The viewer's HTTP server: standard library only, read-only, local by default.

``GET`` and ``HEAD`` only. Three static files (looked up in a fixed table, never by joining a request
path) and a small JSON API over ``store.RunStore``:

| Route | Answer |
| --- | --- |
| ``/api/runs`` | the run list |
| ``/api/snapshot?run=ID[&since=VERSION]`` | ``views.build_snapshot``, or ``{"unchanged": true}`` at the same version |
| ``/api/rollouts?run=ID[&step=N&audited=1&sort=...&limit=N&include_i=N]`` | the rollout index (filter/sort/slice) |
| ``/api/rollout?run=ID&i=N`` | one full rollout row |
| ``/api/audit?run=ID&i=N`` | that rollout's token audit rows |
| ``/api/trace?run=ID`` | the timeline as a Chrome Trace / Perfetto object |
| ``/api/csv?run=ID`` | step-level metrics as CSV text |

Safety, checked on every request before anything is read:

- the ``Host`` header must name an address this server was started for (``127.0.0.1``, ``localhost`` and
  ``[::1]`` with the port, plus the ``--host`` value and any ``--allow-host``; on port 80 also without
  the port, as browsers send it): a DNS-rebinding page arrives with its own host name and gets 403;
- ``Sec-Fetch-Site: cross-site`` and a foreign ``Origin`` get 403: another site cannot read a run;
- every answer carries a ``Content-Security-Policy`` without inline or remote scripts, ``nosniff`` and
  ``no-store``.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ..trace import chrome_trace
from .store import (
    DEFAULT_ROLLOUT_LIMIT,
    ROLLOUT_SORTS,
    SNAPSHOT_STREAMS,
    RunStore,
    UnknownRunError,
    UnsafePathError,
    audit_segment_stats,
    query_rollouts,
)
from .views import build_snapshot, is_async_run, metrics_csv, reconciled_buffer_counters, rows_by_step, run_summary

DEFAULT_HOST, DEFAULT_PORT = "127.0.0.1", 8765
LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")
STATIC = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
          "/style.css": ("style.css", "text/css"), "/app.js": ("app.js", "text/javascript")}
ROUTES = ("runs", "snapshot", "rollouts", "rollout", "audit", "trace", "csv")
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                               "frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
}
MAX_QUERY_CHARS = 2048
HTTP_PORT = 80  # the port a browser leaves out of `Host` and `Origin`


class BadRequestError(ValueError):
    """A request the API does not understand: answered with 400."""


def static_text(name: str) -> str:
    """One of the packaged front-end files (``index.html``, ``style.css``, ``app.js``)."""
    return resources.files(__package__).joinpath("static", name).read_text(encoding="utf-8")


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def is_wildcard(host: str) -> bool:
    """Whether ``host`` is the unspecified address in any spelling (``0.0.0.0``, ``::``, ``::0``,
    ``0:0:0:0:0:0:0:0``, ``::ffff:0.0.0.0``): listening on it listens on every interface."""
    try:
        address = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    mapped = address.ipv4_mapped if address.version == 6 else None
    return address.is_unspecified or (mapped is not None and mapped.is_unspecified)


def allowed_hosts(host: str, port: int, extra: tuple[str, ...] = ()) -> frozenset[str]:
    """Every ``Host`` header value this server answers: lower case, with the port. On port 80 the bare
    name is allowed too: a browser leaves the default port out of ``Host`` and ``Origin``."""
    names = [*LOOPBACK_NAMES, *extra]
    try:
        address = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        names.append(host)  # a host name
    else:
        if not is_wildcard(host):  # a wildcard address is not a name a browser can use
            names.append(f"[{address}]" if address.version == 6 else str(address))
    names = [name.lower() for name in names if name]
    return frozenset([f"{name}:{port}" for name in names] + (names if port == HTTP_PORT else []))


def dump(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=str).encode()


def api(store: RunStore, route: str, params: dict[str, str]) -> Any:
    """The payload of one API route. Text for ``csv``, JSON-ready data for everything else.

    Raises ``BadRequestError``, ``store.UnsafePathError`` or ``store.UnknownRunError``.
    """
    if route == "runs":
        return {"runs": [run_summary(records) for records in store.list_records()],
                "generated_at": time.time()}
    run_id = params.get("run")
    if run_id is None:
        raise BadRequestError("the `run` parameter is required")
    if route in ("rollout", "audit"):
        try:
            index = int(params.get("i", ""))
        except ValueError:
            raise BadRequestError("`i` is the rollout's row number") from None
        if route == "audit":
            segments = [{**row, "stats": audit_segment_stats(row)} for row in store.token_audit(run_id, index)]
            return {"i": index, "segments": segments}
        row = store.rollout(run_id, index)
        if row is None:
            raise UnknownRunError(f"rollout {index}")
        return row
    if route == "snapshot":
        records = store.records(run_id, streams=SNAPSHOT_STREAMS)
        snapshot = build_snapshot(records)
        if params.get("since") == snapshot["version"]:
            return {"unchanged": True, "version": snapshot["version"], "generated_at": time.time()}
        return {**snapshot, "generated_at": time.time()}
    if route == "rollouts":
        include_audit_raw = params.get("include_audit", "").strip().lower()
        if include_audit_raw in ("", "0", "false"):
            include_audit = False
        elif include_audit_raw in ("1", "true"):
            include_audit = True
        else:
            raise BadRequestError("`include_audit` must be 0 or 1")
        if not any(key in params for key in ("step", "audited", "sort", "limit", "include_i")):
            streams = ("rollouts", "token_audit") if include_audit else ("rollouts",)
            records = store.records(run_id, streams=streams)
            return {"version": records.version, "rollouts": records.rollouts}
        step_raw = params.get("step", "").strip()
        step_val: int | None = None
        if step_raw:
            try:
                step_val = int(step_raw)
            except ValueError:
                raise BadRequestError("`step` must be an integer") from None
        audited_raw = params.get("audited", "").strip().lower()
        if audited_raw in ("", "0", "false"):
            audited_only = False
        elif audited_raw in ("1", "true"):
            audited_only = True
        else:
            raise BadRequestError("`audited` must be 0 or 1")
        sort_by = params.get("sort", "").strip() or "recent"
        if sort_by not in ROLLOUT_SORTS:
            raise BadRequestError(f"`sort` must be one of {', '.join(ROLLOUT_SORTS)}")
        limit_raw = params.get("limit", "").strip()
        limit_val = DEFAULT_ROLLOUT_LIMIT
        if limit_raw:
            try:
                limit_val = int(limit_raw)
            except ValueError:
                raise BadRequestError("`limit` must be a non-negative integer") from None
            if limit_val < 0:
                raise BadRequestError("`limit` must be a non-negative integer")
        include_raw = params.get("include_i", "").strip()
        include_i: int | None = None
        if include_raw:
            try:
                include_i = int(include_raw)
            except ValueError:
                raise BadRequestError("`include_i` must be an integer") from None
        need_audit = audited_only or sort_by != "recent" or include_audit
        records = store.records(run_id, streams=("rollouts", "token_audit") if need_audit else ("rollouts",))
        rows, total, steps = query_rollouts(
            records.rollouts, step=step_val, audited=audited_only, sort=sort_by, limit=limit_val, include_i=include_i,
        )
        return {"version": records.version, "rollouts": rows, "total": total, "steps": steps}
    if route == "trace":
        download_raw = params.get("download", "").strip().lower()
        if download_raw in ("", "0", "false"):
            download = False
        elif download_raw in ("1", "true"):
            download = True
        else:
            raise BadRequestError("`download` must be 0 or 1")
        if not download:
            records = store.records(run_id, streams=("events",))
            return chrome_trace(records.events, repack_overlaps=False, is_async=False)
        records = store.records(run_id, streams=("metrics", "events", "rollouts"))
        metrics = rows_by_step(records.metrics)
        run_is_async = is_async_run(records.run, metrics)
        counters = reconciled_buffer_counters(records) if run_is_async else None
        return chrome_trace(
            records.events,
            repack_overlaps=True,
            buffer_counters=counters,
            is_async=run_is_async,
        )
    if route == "csv":
        records = store.records(run_id, streams=("metrics", "eval"))
        return metrics_csv(records.metrics, records.evals)
    raise BadRequestError("unknown route")


class ViewerHandler(BaseHTTPRequestHandler):
    server_version = "mint-obs"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    server: ViewerServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - the base class's signature
        if self.server.verbose:
            super().log_message(format, *args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._send(status, dump({"error": message}), "application/json")

    def _refused(self) -> str | None:
        """Why this request is not answered, or ``None``."""
        if (self.headers.get("Host") or "").lower() not in self.server.hosts:
            return "this server does not answer for that Host header"
        if (self.headers.get("Sec-Fetch-Site") or "").lower() == "cross-site":
            return "cross-site requests are refused"
        origin = self.headers.get("Origin")
        if origin and origin != "null" and urlsplit(origin).netloc.lower() not in self.server.hosts:
            return "requests from another origin are refused"
        if origin == "null":
            return "requests from an opaque origin are refused"
        return None

    def do_GET(self) -> None:  # noqa: N802 - the base class's naming
        refusal = self._refused()
        if refusal:
            return self._error(HTTPStatus.FORBIDDEN, refusal)
        if len(self.path) > MAX_QUERY_CHARS:
            return self._error(HTTPStatus.REQUEST_URI_TOO_LONG, "request too long")
        url = urlsplit(self.path)
        if url.path in STATIC:
            name, content_type = STATIC[url.path]
            return self._send(HTTPStatus.OK, static_text(name).encode(), content_type)
        route = url.path.removeprefix("/api/")
        if not url.path.startswith("/api/") or route not in ROUTES:
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        params = {key: values[-1] for key, values in parse_qs(url.query, keep_blank_values=True).items()}
        try:
            payload = api(self.server.store, route, params)
        except (BadRequestError, UnsafePathError) as error:
            return self._error(HTTPStatus.BAD_REQUEST, str(error))
        except UnknownRunError:
            return self._error(HTTPStatus.NOT_FOUND, "no such run or rollout")
        except Exception as error:  # a broken artifact must not take the viewer down
            self.log_error("request failed: %s: %s", type(error).__name__, error)
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "the run could not be read")
        if isinstance(payload, str):
            return self._send(HTTPStatus.OK, payload.encode(), "text/csv")
        return self._send(HTTPStatus.OK, dump(payload), "application/json")

    do_HEAD = do_GET  # noqa: N815

    def _method_not_allowed(self) -> None:
        self.close_connection = True  # a body may follow that is never read
        self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
        self.send_header("Allow", "GET, HEAD")
        self.send_header("Content-Length", "0")
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _method_not_allowed  # noqa: N815


class ViewerServer(ThreadingHTTPServer):
    """A threaded server bound to one address, answering only for ``hosts``."""

    daemon_threads = True

    def __init__(self, store: RunStore, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, *,
                 allow_hosts: tuple[str, ...] = (), verbose: bool = False):
        wildcard = "binding every interface needs the host name browsers will use: pass --allow-host"
        if not host.strip("[]").strip():  # the socket API reads an empty host as every interface
            raise ValueError(f"--host needs an address or a host name (default {DEFAULT_HOST})")
        if is_wildcard(host) and not allow_hosts:
            raise ValueError(wildcard)
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self.store, self.verbose = store, verbose
        super().__init__((host.strip("[]"), port), ViewerHandler)
        if is_wildcard(str(self.server_address[0])) and not allow_hosts:  # a spelling only the resolver knows
            self.server_close()
            raise ValueError(wildcard)
        self.hosts = allowed_hosts(host, self.server_address[1], allow_hosts)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{f'[{host}]' if ':' in str(host) else host}:{port}/"
