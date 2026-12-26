"""``mint-obs``: serve the read-only viewer over a runs directory, or export from it.

    mint-obs --runs-dir runs/                       # serve on 127.0.0.1:8765 and open a browser
    mint-obs --demo                                 # the same, over two synthetic runs in a temporary directory
    mint-obs --runs-dir runs/ --export-html report.html [--run NAME ...]
    mint-obs --runs-dir runs/ --export-perfetto run.trace.json --run NAME

The runs directory is only ever read. ``--demo`` writes its runs to a temporary directory and removes it
on exit (Ctrl+C or ``kill``); with an export option it writes them, exports and exits.
"""

from __future__ import annotations

import argparse
import signal
import sys
import tempfile
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from .demo import write_demo_runs
from .export import export_html, export_perfetto
from .server import DEFAULT_HOST, DEFAULT_PORT, ViewerServer, is_loopback
from .store import RunStore, UnknownRunError, UnsafePathError

DEMO_TICK_S = 3.0  # how often the live demo run writes its next half-step


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mint-obs", description="Local read-only viewer for mint-cookbook run directories.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs-dir", type=Path, metavar="DIR",
                        help="one run directory, or a directory of run directories (only ever read)")
    source.add_argument("--demo", action="store_true",
                        help="write two synthetic runs to a temporary directory and view them")
    parser.add_argument("--host", default=DEFAULT_HOST,
                        help=f"address to listen on (default {DEFAULT_HOST}; anything else is reachable by others)")
    parser.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                        help="an extra host name browsers may use for this server (repeatable)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT}; 0 picks one)")
    parser.add_argument("--no-open", action="store_true", help="do not open a browser")
    parser.add_argument("--verbose", action="store_true", help="log every request")
    parser.add_argument("--export-html", type=Path, metavar="FILE",
                        help="write a single-file offline report and exit")
    parser.add_argument("--export-perfetto", type=Path, metavar="FILE",
                        help="write one run's timeline as a Chrome Trace / Perfetto JSON file and exit")
    parser.add_argument("--run", action="append", default=[], metavar="NAME",
                        help="the run to export (repeatable for --export-html; default: every run)")
    return parser


def _export(store: RunStore, args: argparse.Namespace) -> int:
    known = store.run_ids()
    if not known:
        print(f"mint-obs: no run found under {store.root.name}/", file=sys.stderr)
        return 1
    if args.export_perfetto is not None and len(args.run) != 1:
        print("mint-obs: --export-perfetto needs exactly one --run; runs: " + ", ".join(known), file=sys.stderr)
        return 2
    try:
        if args.export_html is not None:
            out = export_html(store, args.export_html, args.run or None)
            print(f"wrote {out} ({out.stat().st_size} bytes, {len(args.run or known)} run(s))")
        if args.export_perfetto is not None:
            out = export_perfetto(store, args.export_perfetto, args.run[0])
            print(f"wrote {out} ({out.stat().st_size} bytes)")
    except (UnknownRunError, UnsafePathError):
        print("mint-obs: no such run; runs: " + ", ".join(known), file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"mint-obs: {error}", file=sys.stderr)
        return 2
    return 0


def _terminate(signum: int, frame: object) -> None:
    """``kill`` ends the server the way Ctrl+C does, so that a demo's temporary directory is removed."""
    raise KeyboardInterrupt


def _serve(store: RunStore, args: argparse.Namespace, stop: threading.Event) -> int:
    try:
        server = ViewerServer(store, args.host, args.port, allow_hosts=tuple(args.allow_host), verbose=args.verbose)
    except ValueError as error:
        print(f"mint-obs: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"mint-obs: cannot listen on {args.host}:{args.port} ({error.strerror or error}); "
              "pick another --port, or 0 for a free one", file=sys.stderr)
        return 1
    with server:
        if not is_loopback(args.host):
            print(f"warning: listening on {args.host}: anyone who can reach this machine can read these runs",
                  file=sys.stderr)
        in_main_thread = threading.current_thread() is threading.main_thread()  # signals are delivered there only
        previous = signal.signal(signal.SIGTERM, _terminate) if in_main_thread else None
        try:
            print(f"mint-obs: {len(store.run_ids())} run(s), read-only, at {server.url} (Ctrl+C to stop)", flush=True)
            if not args.no_open:
                webbrowser.open(server.url)
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            print(file=sys.stderr)
        finally:
            stop.set()
            if in_main_thread:
                signal.signal(signal.SIGTERM, previous)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    exporting = args.export_html is not None or args.export_perfetto is not None
    if args.run and not exporting:
        print("mint-obs: --run selects what to export; the viewer lists every run", file=sys.stderr)
        return 2
    stop = threading.Event()
    ticker: threading.Thread | None = None
    with tempfile.TemporaryDirectory(prefix="mint-obs-demo-") if args.demo else _Kept(args.runs_dir) as directory:
        if args.demo:
            runs = write_demo_runs(directory, live=not exporting)

            def keep_writing() -> None:  # the live run: one half-step per tick until it finishes
                while not stop.wait(DEMO_TICK_S) and any([run.advance() for run in runs.values()]):
                    pass

            if not exporting:
                ticker = threading.Thread(target=keep_writing, name="mint-obs-demo", daemon=True)
                ticker.start()
        try:
            store = RunStore(directory)
        except NotADirectoryError:
            print(f"mint-obs: not a directory: {directory}", file=sys.stderr)
            return 2
        try:
            return _export(store, args) if exporting else _serve(store, args, stop)
        finally:
            stop.set()
            if ticker is not None:  # let it finish its write before the temporary directory goes away
                ticker.join(timeout=30)


class _Kept:
    """A context manager for a directory that is the user's: entering returns it, leaving does nothing."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, *exc: object) -> None:
        return None
