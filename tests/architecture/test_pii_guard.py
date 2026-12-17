"""Guard: no machine paths, endpoints, credentials or client-only data in the package, recipes, experiments,
tests or docs.

Forbidden strings are assembled from pieces so that this file passes its own scan.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCANNED = ["src", "recipes", "experiments", "tests", "docs", "README.md", "pyproject.toml"]
# `AGENTS.md` names the client-only experiment in order to forbid it, so that one rule is not applied to
# it. Every other rule is.
NAMES_THE_FORBIDDEN = ["AGENTS.md"]
# The client-only experiment must never appear in any path of the checkout, even renamed with a dash or suffix.
CLIENT_ONLY_NAME = re.compile("customer" + "[_-]?" + "service", re.IGNORECASE)
# Not part of the checkout: git's own store, and the installed environment.
NOT_WALKED = {".git", ".venv"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".json", ".jsonl", ".txt", ".cfg", ".ini", ".sh", "",
                 ".html", ".css", ".js"}  # the viewer's static files ship in the wheel
# Hosts that can never resolve to a real service (reserved names) are fine in tests and docs.
SAFE_HOST = re.compile(r"(^|\.)(test|invalid|example|localhost)$|^example\.(com|org|net)$|^localhost$")
# Public hosts the docs and the lock file legitimately name.
PUBLIC_HOSTS = {"pypi.org", "files.pythonhosted.org", "ui.perfetto.dev"}
SAFE_ADDRESSES = {"127.0.0.1", "0.0.0.0"}

SLASH = "/"
CLIENT_ONLY_RULE = "client-only experiment"
RULES: dict[str, re.Pattern[str]] = {
    "personal machine path": re.compile("|".join(SLASH + name + SLASH for name in ("Users", "Volumes", "home"))),
    CLIENT_ONLY_RULE: re.compile("customer" + "[_-]" + "service", re.IGNORECASE),
    "API key": re.compile(r"\b(sk|tml|ghp|gho|xox[abp])" + r"-[A-Za-z0-9]{16,}"),
    "cloud access key": re.compile(r"\bAKIA" + r"[0-9A-Z]{16}\b"),
    "private key": re.compile("-----" + "BEGIN [A-Z ]*PRIVATE KEY"),
    "bearer token": re.compile(r"Bearer" + r"\s+[A-Za-z0-9._\-]{20,}"),
    "credential assignment": re.compile(r"(API_KEY|SECRET|PASSWORD|TOKEN)" + r"\s*=\s*[\"']?[A-Za-z0-9_\-]{12,}"),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]+@" + r"[A-Za-z0-9-]+\.[A-Za-z]{2,}\b"),
}
URL = re.compile(r"https?:" + r"//([A-Za-z0-9.\-]+)")
IPV4 = re.compile(r"(?<![\w.])(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?![\w.])")
ENV_FILE_LOADING = re.compile(r"load_dotenv|dotenv_values|mint\.env|open\([^)]*\.env\b")


def scanned_files(entries: list[str] = SCANNED) -> list[Path]:
    files: list[Path] = []
    for entry in entries:
        path = REPO_ROOT / entry
        candidates = [path] if path.is_file() else sorted(path.rglob("*")) if path.is_dir() else []
        files += [p for p in candidates if p.is_file() and "__pycache__" not in p.parts and p.suffix in TEXT_SUFFIXES]
    return files


def findings(text: str, *, skip: tuple[str, ...] = ()) -> list[str]:
    hits = [f"{label}: {match.group(0)[:40]}" for label, rule in RULES.items() if label not in skip
            for match in rule.finditer(text)]
    hits += [f"real-looking URL: {m.group(0)}" for m in URL.finditer(text)
             if not SAFE_HOST.search(m.group(1).lower()) and m.group(1).lower() not in PUBLIC_HOSTS]
    hits += [f"network address: {m.group(1)}" for m in IPV4.finditer(text) if m.group(1) not in SAFE_ADDRESSES]
    return hits


def client_only_paths(root: Path) -> list[str]:
    """Every directory or file under ``root`` whose name carries the client-only experiment's name."""
    hits = []
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not (Path(current) == root and d in NOT_WALKED)]
        hits += [(Path(current) / name).relative_to(root).as_posix()
                 for name in [*dirs, *files] if CLIENT_ONLY_NAME.search(name)]
    return sorted(hits)


def test_client_only_scanner_finds_planted_paths(tmp_path):
    name = "customer" + "_service"
    (tmp_path / "experiments" / name / "data").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / ("Customer" + "-Service-notes.md")).write_text("x", "utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "service.py").write_text("x", "utf-8")
    assert client_only_paths(tmp_path) == [f"docs/Customer-{'Service'}-notes.md", f"experiments/{name}"]


def test_no_client_only_path_anywhere_in_the_checkout():
    """Hard rule: walk every tracked, untracked and ignored path."""
    assert (REPO_ROOT / "src").is_dir() and (REPO_ROOT / "tests").is_dir(), "the walk starts at the wrong root"
    on_disk = client_only_paths(REPO_ROOT)
    assert not on_disk, f"client-only paths must not exist on this line: {on_disk}"


def test_no_client_only_path_in_the_git_index():
    """A path staged or tracked but missing on disk would still be committed and pushed."""
    try:
        result = subprocess.run(["git", "ls-files", "-z", "--cached", "--others"], cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"git is needed to list the tracked paths: {error}") from error
    if result.returncode != 0:  # an unpacked sdist or export has no index; the walk above still ran
        return
    tracked = [path for path in result.stdout.split("\0") if CLIENT_ONLY_NAME.search(path)]
    assert not tracked, f"client-only paths in the git index: {tracked}"


def test_scanner_catches_each_kind_of_leak():
    samples = {
        "personal machine path": SLASH + "Users" + SLASH + "someone/project",
        CLIENT_ONLY_RULE: "experiments/customer" + "_service/data",
        "API key": "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0",
        "private key": "-----" + "BEGIN RSA PRIVATE KEY-----",
        "bearer token": "Authorization: Bearer" + " abcdefghijklmnopqrstuvwxyz012345",
        "credential assignment": "MINT_API_KEY" + "=abcd1234efgh5678",
        "email address": "someone" + "@" + "corp.com",
        "real-looking URL": "https:" + "//api.internal.corp.io/v1",
        "network address": "10.20.30" + ".40",
    }
    for label, sample in samples.items():
        assert any(hit.startswith(label) for hit in findings(sample)), f"scanner missed a {label}"
    assert findings(samples[CLIENT_ONLY_RULE], skip=(CLIENT_ONLY_RULE,)) == []


def test_scanner_allows_placeholders_and_reserved_hosts():
    harmless = [
        "export MIND_RECURSIVE_API_KEY=<your-key>", "http:" + "//mint.test", "version 0.1.8 and 0.1.0.dev0",
        "api_key='sk-test-key'", "uses: actions/checkout@v4", "bind 127.0.0.1", "max_tokens=8192",
        "https:" + "//pypi.org/simple", "open ui.perfetto.dev", "mint:" + "//fake/model/checkpoints/step-1",
    ]
    for text in harmless:
        assert findings(text) == [], f"false positive on: {text}"


def test_guard_scans_the_whole_live_tree():
    names = {p.relative_to(REPO_ROOT).as_posix() for p in scanned_files()}
    for required in ("src/mint_cookbook/runtime/client.py", "src/mint_cookbook/runtime/fake.py",
                     "src/mint_cookbook/obs/run.py", "recipes/README.md", "experiments/README.md",
                     "docs/architecture.md", "README.md", "pyproject.toml",
                     "tests/smoke/test_sync_rl.py", "tests/architecture/test_pii_guard.py",
                     "src/mint_cookbook/obs/viewer/static/index.html", "src/mint_cookbook/obs/viewer/static/style.css",
                     "src/mint_cookbook/obs/viewer/static/app.js", "src/mint_cookbook/obs/viewer/demo.py"):
        assert required in names
    assert not [name for name in names if name.startswith("legacy/")], "no legacy tree exists in v2"


def test_no_machine_paths_endpoints_credentials_or_client_data():
    problems = [
        f"{path.relative_to(REPO_ROOT).as_posix()}: {hit}"
        for path in scanned_files()
        for hit in findings(path.read_text("utf-8"))
    ]
    problems += [
        f"{path.relative_to(REPO_ROOT).as_posix()}: {hit}"
        for path in scanned_files(NAMES_THE_FORBIDDEN)
        for hit in findings(path.read_text("utf-8"), skip=(CLIENT_ONLY_RULE,))
    ]
    assert not problems, "\n".join(problems)


def test_the_lock_file_names_no_private_index_or_machine_path():
    lock = (REPO_ROOT / "uv.lock").read_text("utf-8")
    hosts = {match.group(1).lower() for match in URL.finditer(lock)}
    assert hosts <= PUBLIC_HOSTS, f"uv.lock names hosts outside the public index: {sorted(hosts - PUBLIC_HOSTS)}"
    assert not RULES["personal machine path"].search(lock) and not RULES["email address"].search(lock)


def test_package_recipes_and_experiments_never_load_env_files():
    """Credentials come from the process environment only; nothing here reads a `.env` file."""
    offenders = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in scanned_files()
        if path.suffix == ".py" and path.parts[len(REPO_ROOT.parts)] in ("src", "recipes", "experiments")
        and ENV_FILE_LOADING.search(path.read_text("utf-8"))
    ]
    assert not offenders, f"these files read env files: {offenders}"


def _is_env_path(path: str) -> bool:
    return any(part.startswith(".env") or part.endswith(".env") for part in Path(path.lower()).parts)


def test_env_path_guard_blocks_all_dot_env_variants():
    for blocked in (".env", ".env.example", ".env.local", ".envrc", ".env-local", ".env_prod",
                    "sub/config.env", "templates/.env.example.template"):
        assert _is_env_path(blocked), f"missed env path: {blocked}"
    for allowed in ("src/mint_cookbook/runtime/client.py", "tests/unit/test_env_helpers.py", "README.md"):
        assert not _is_env_path(allowed), f"false positive on: {allowed}"


def test_no_env_file_is_tracked_or_left_in_the_tree():
    try:
        result = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"git is needed to list the tracked paths: {error}") from error
    if result.returncode != 0:
        return
    env_files = [path for path in result.stdout.split("\0") if path and _is_env_path(path)]
    assert not env_files, f"env files must not be committed: {env_files}"
