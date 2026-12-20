"""Docs sync: every path the docs name exists, the documented tree covers the package, and the README's
example is the smoke test's code and runs."""

from __future__ import annotations

import contextlib
import io
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURE_DOC = REPO_ROOT / "docs" / "architecture.md"
README = REPO_ROOT / "README.md"
AGENTS = REPO_ROOT / "AGENTS.md"
RECIPES_README = REPO_ROOT / "recipes" / "README.md"
EXPERIMENTS_README = REPO_ROOT / "experiments" / "README.md"
PUBLIC_MANIFEST = REPO_ROOT.parent / ".github" / "scripts" / "cookbook-public-files.txt"
SMOKE_TEST = REPO_ROOT / "tests" / "smoke" / "test_sync_rl.py"
CHECKED_DOCS = [README, ARCHITECTURE_DOC, RECIPES_README, EXPERIMENTS_README, AGENTS]
MAX_LINES = {README: 90, ARCHITECTURE_DOC: 250, RECIPES_README: 40, EXPERIMENTS_README: 40}
# Backticked text is checked as a path when it starts in one of these tracked top-level directories.
TRACKED_ROOTS = {"src", "recipes", "experiments", "tests", "docs", "render"}
ROOT_FILES = {"pyproject.toml", "README.md", "AGENTS.md", ".gitignore", "uv.lock"}
# The top level is settled: these entries, plus ignored caches and environments, and nothing else.
ROOT_ENTRIES = {".gitignore", "AGENTS.md", "CLAUDE.md", "README.md", "docs", "experiments",
                "pyproject.toml", "recipes", "render", "src", "tests", "uv.lock"}
# Top-level trees that are retired and must not come back.
RETIRED_ROOTS = ("examples", "scaffolds", "skills", "requirements", "scripts", "legacy")
# The client-only experiment is named in the rules only to say it must not exist; never check it as a path.
CLIENT_ONLY = "customer" + "_service"
EXAMPLE_START, EXAMPLE_END = "# --- README example: start ---\n", "# --- README example: end ---"
# Status reports belong in pull requests, not in the entry-point docs.
PROGRESS_WORDING = re.compile(r"refactor status|work in progress|\bWIP\b|\bTODO\b|PR #\d+|coming soon|not yet "
                              r"implemented", re.IGNORECASE)


def parse_tree(text: str) -> list[str]:
    """Paths from the first ```text tree block: one per line, directories ending in ``/``."""
    block = text.split("```text\n", 1)[1].split("```", 1)[0]
    paths, stack = [], []
    for line in block.splitlines():
        match = re.match(r"^((?:│   |    )*)[├└]── (\S+)", line)
        if not match:
            continue
        depth, name = len(match.group(1)) // 4, match.group(2)
        del stack[depth:]
        stack.append(name.rstrip("/"))
        paths.append("/".join(stack) + ("/" if name.endswith("/") else ""))
    return paths


def path_references(text: str) -> set[str]:
    """Backticked repo paths in prose, skipping placeholders, globs, commands and run outputs."""
    refs = set()
    for token in re.findall(r"`([^`\n]+)`", text):
        if any(ch in token for ch in " <>*$|=") or token.startswith(("-", "~", "http")):
            continue
        if CLIENT_ONLY in token:
            continue
        if token in ROOT_FILES or ("/" in token and token.split("/")[0] in TRACKED_ROOTS):
            refs.add(token)
    return refs


def _in_git_worktree(root: Path = REPO_ROOT) -> bool:
    try:
        result = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=root,
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and result.stdout.strip() == "true"


def ignored_by_git(refs: list[str], *, cwd: Path = REPO_ROOT) -> set[str]:
    """The ``refs`` that ``.gitignore`` covers: generated artifacts (downloaded data), absent from a clean clone."""
    if not refs:
        return set()
    try:
        result = subprocess.run(["git", "check-ignore", "--", *refs], cwd=cwd, capture_output=True, text=True,
                                timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return set(result.stdout.splitlines()) if result.returncode == 0 else set()


def public_manifest_paths(manifest: Path = PUBLIC_MANIFEST) -> set[str] | None:
    """Paths allowlisted for the standalone public export, or ``None`` when running outside the monorepo."""
    if not manifest.is_file():
        return None
    return {line.split("\t", 1)[1] for line in manifest.read_text("utf-8").splitlines() if "\t" in line}


def unexported_task_dirs(root: Path, public_paths: set[str] | None, *, repo_root: Path = REPO_ROOT) -> set[str]:
    """Subdirectories under ``recipes/`` or ``experiments/`` that have no file in the public allowlist."""
    if public_paths is None or not root.is_dir():
        return set()
    root_name = root.relative_to(repo_root).as_posix()
    return {
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and entry.name != "__pycache__"
        and not any(path.startswith(f"{root_name}/{entry.name}/") for path in public_paths)
    }


def module_references(text: str) -> set[str]:
    return set(re.findall(r"\bmint_cookbook(?:\.\w+)+", text))


def python_blocks(text: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


def smoke_example() -> str:
    """The marked region of the smoke test: the code the README promises to print."""
    return SMOKE_TEST.read_text("utf-8").split(EXAMPLE_START, 1)[1].split(EXAMPLE_END, 1)[0]


def test_tree_parser_handles_nesting():
    sample = "```text\n.\n├── a/\n│   ├── b.py    # note\n│   └── c/\n│       └── d.py\n└── e.md\n```"
    assert parse_tree(sample) == ["a/", "a/b.py", "a/c/", "a/c/d.py", "e.md"]


def test_reference_parser_skips_placeholders_and_commands():
    text = "`src/x.py` `experiments/<name>/` `uv run pytest` `--dry-run` `runs/toy` `tests/unit/` `README.md`"
    assert path_references(text) == {"src/x.py", "tests/unit/", "README.md"}
    text = f"`recipes/README.md` `experiments/proto/train.py` `examples/x.py` `experiments/{CLIENT_ONLY}/`"
    assert path_references(text) == {"recipes/README.md", "experiments/proto/train.py"}


def test_a_missing_path_is_excused_only_when_git_ignores_it(tmp_path):
    """Downloaded data (ignored `*.jsonl`) need not exist in a clean checkout; a tracked kind of path must."""
    data, code = "experiments/proto/data/eval.jsonl", "experiments/proto/no_such_module.py"
    cwd = REPO_ROOT
    if not _in_git_worktree():  # an unpacked export has no .git directory; test the same .gitignore in tmp_path
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, timeout=60)
        shutil.copy2(REPO_ROOT / ".gitignore", tmp_path / ".gitignore")
        cwd = tmp_path
    assert ignored_by_git([data, code], cwd=cwd) == {data}
    assert ignored_by_git([], cwd=cwd) == set()


def test_unexported_task_dirs_identifies_only_private_incubators(tmp_path):
    """In a standalone export (no public manifest) every task directory is checked; in a monorepo, a task
    directory with no allowlisted file stays out of the public tree docs until it enters the allowlist."""
    for rel in ("experiments/public_exp", "experiments/private_exp", "recipes/public_rec", "recipes/private_rec"):
        (tmp_path / rel).mkdir(parents=True)
    manifest = tmp_path / "cookbook-public-files.txt"
    assert public_manifest_paths(manifest) is None
    assert unexported_task_dirs(tmp_path / "experiments", None, repo_root=tmp_path) == set()
    manifest.write_text("100644\texperiments/public_exp/README.md\n100644\trecipes/public_rec/train.py\n", "utf-8")
    allowed = public_manifest_paths(manifest)
    assert allowed == {"experiments/public_exp/README.md", "recipes/public_rec/train.py"}
    assert unexported_task_dirs(tmp_path / "experiments", allowed, repo_root=tmp_path) == {"private_exp"}
    assert unexported_task_dirs(tmp_path / "recipes", allowed, repo_root=tmp_path) == {"private_rec"}


# ===== The documented tree =====


def test_every_path_in_the_architecture_tree_exists():
    paths = parse_tree(ARCHITECTURE_DOC.read_text("utf-8"))
    assert len(paths) > 30, "the directory tree in docs/architecture.md was not parsed"
    missing = [p for p in paths if not ((REPO_ROOT / p).is_dir() if p.endswith("/") else (REPO_ROOT / p).is_file())]
    assert not missing, f"docs/architecture.md lists paths that do not exist: {missing}"


def test_architecture_tree_covers_the_package_recipes_experiments_and_tests():
    """Adding a module, a recipe or experiment file, or a test directory without documenting it fails here."""
    documented = set(parse_tree(ARCHITECTURE_DOC.read_text("utf-8")))
    public_paths = public_manifest_paths()
    private_dirs = {root.name: unexported_task_dirs(root, public_paths)
                    for root in (REPO_ROOT / "recipes", REPO_ROOT / "experiments")}
    expected = {"recipes/", "experiments/"}
    for root in (REPO_ROOT / "src", REPO_ROOT / "recipes", REPO_ROOT / "experiments"):
        for path in root.rglob("*"):
            if "__pycache__" in path.parts or path.name == "__init__.py" or path.suffix == ".pyc":
                continue
            rel = path.relative_to(REPO_ROOT)
            if len(rel.parts) >= 2 and rel.parts[1] in private_dirs.get(rel.parts[0], set()):
                continue
            if path.is_dir() or path.suffix in {".py", ".md"}:
                expected.add(rel.as_posix() + ("/" if path.is_dir() else ""))
    for kind in ("unit", "architecture", "smoke"):
        expected.add(f"tests/{kind}/")
    expected |= {f"tests/unit/{p.name}/" for p in (REPO_ROOT / "tests" / "unit").iterdir()
                 if p.is_dir() and p.name != "__pycache__"}
    expected -= ignored_by_git(sorted(expected))  # downloaded data and run outputs are not part of the tree
    assert not expected - documented, f"add to the tree in docs/architecture.md: {sorted(expected - documented)}"


def test_unit_tests_mirror_the_package():
    """Every module with code has a `test_<module>.py` in the matching `tests/unit/` directory. A
    `__main__.py` only calls its package's entry point, which is tested where it is defined."""
    package, unit = REPO_ROOT / "src" / "mint_cookbook", REPO_ROOT / "tests" / "unit"
    missing = []
    for module in package.rglob("*.py"):
        if "__pycache__" in module.parts or module.name in ("__init__.py", "__main__.py"):
            continue
        test = unit / module.relative_to(package).parent / f"test_{module.stem.lstrip('_')}.py"
        if not test.is_file():
            missing.append(test.relative_to(REPO_ROOT).as_posix())
    assert not missing, f"no unit test file for a package module: {missing}"
    orphans = []
    for test in unit.rglob("test_*.py"):
        directory, stem = package / test.relative_to(unit).parent, test.stem.removeprefix("test_")
        if not any((directory / f"{prefix}{stem}.py").is_file() for prefix in ("", "_")):
            orphans.append(test.relative_to(REPO_ROOT).as_posix())
    assert not orphans, f"unit tests without a module of the same name: {orphans}"


# ===== Prose references =====


@pytest.mark.parametrize("doc", CHECKED_DOCS, ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_paths_named_in_docs_exist(doc):
    missing = sorted(ref for ref in path_references(doc.read_text("utf-8")) if not (REPO_ROOT / ref).exists())
    missing = sorted(set(missing) - ignored_by_git(missing))  # a data file a script downloads is not in a clone
    assert not missing, f"{doc.name} names paths that do not exist: {missing}"


@pytest.mark.parametrize("doc", CHECKED_DOCS, ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_modules_named_in_docs_exist(doc):
    missing = []
    for ref in module_references(doc.read_text("utf-8")):
        parts = ref.split(".")[1:]
        base = REPO_ROOT / "src" / "mint_cookbook"
        # The last component may be an attribute, so a reference resolves if any prefix is a module.
        if not any((base.joinpath(*parts[:n]).is_dir() or base.joinpath(*parts[:n]).with_suffix(".py").is_file())
                   for n in range(len(parts), max(len(parts) - 2, 0), -1)):
            missing.append(ref)
    assert not missing, f"{doc.name} names modules that do not exist: {sorted(missing)}"


# ===== Entry-point docs =====


@pytest.mark.parametrize("doc", MAX_LINES, ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_entry_point_docs_stay_short(doc):
    lines = len(doc.read_text("utf-8").splitlines())
    assert lines <= MAX_LINES[doc], f"{doc.name} has {lines} lines, the limit is {MAX_LINES[doc]}"


@pytest.mark.parametrize("doc", [README, ARCHITECTURE_DOC, RECIPES_README, EXPERIMENTS_README],
                         ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_docs_describe_the_repository_not_its_progress(doc):
    found = PROGRESS_WORDING.findall(doc.read_text("utf-8"))
    assert not found, f"{doc.name} reports progress ({found}); describe what is there"


def test_readme_names_the_final_tree_and_points_at_the_architecture_doc():
    text = README.read_text("utf-8")
    for needle in ("uv sync --extra dev", "uv run pytest", "MIND_RECURSIVE_API_KEY", "MIND_RECURSIVE_BASE_URL",
                   "docs/architecture.md", "tests/smoke/test_sync_rl.py", "src/mint_cookbook/", "recipes/README.md",
                   "experiments/README.md", "AGENTS.md"):
        assert needle in text, f"README.md no longer mentions {needle}"


@pytest.mark.parametrize("doc", [README, ARCHITECTURE_DOC, AGENTS], ids=lambda p: p.name)
def test_docs_name_the_direct_mint_variables_only_to_say_they_are_not_read(doc):
    """`MINT_API_KEY` / `MINT_BASE_URL` belong to a direct MinT endpoint. Offering them as a substitute for
    the `MIND_RECURSIVE_*` pair would send a credential to the wrong endpoint, so every paragraph, list
    item or table row that names them must also say `not` or `never`."""
    blocks = re.split(r"\n\s*\n|\n(?=- |\| )", doc.read_text("utf-8"))
    naming = [block for block in blocks if re.search(r"MINT_API_KEY|MINT_BASE_URL|`MINT_\*`", block)]
    assert naming, f"{doc.name} should state that the direct-MinT pair is not read"
    offered = [block for block in naming if not re.search(r"\b(not|never)\b", block)]
    assert not offered, f"{doc.name} names the direct-MinT pair without ruling it out: {offered}"


def test_the_readme_example_is_the_smoke_test_code_character_for_character():
    blocks = python_blocks(README.read_text("utf-8"))
    assert len(blocks) == 1, "README.md carries exactly one Python example"
    example = smoke_example()
    assert 35 <= len(example.splitlines()) <= 50, "the example is one flat RL step in about 40 lines"
    assert blocks[0].startswith(example), (
        "the README example drifted from tests/smoke/test_sync_rl.py: copy the region between the two markers")


def test_the_readme_example_runs_offline_as_printed():
    """Execute the README's own text. It trains one step against the fake backend and prints the result."""
    (block,) = python_blocks(README.read_text("utf-8"))
    assert "FakeServiceClient()" in block and "asyncio.run(" in block
    namespace: dict = {"__name__": "readme_example"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(block, "README.md", "exec"), namespace)
    updates, evaluation = namespace["asyncio"].run(namespace["train_one_step"](
        namespace["FakeServiceClient"](), namespace["ToyRunner"](lambda tokens: float(tokens[0] % 2 == 0)),
        namespace["task"]))
    assert updates == 1 and evaluation.summary.policy_version == 1 and evaluation.summary.num_graded == 1
    assert printed.getvalue().startswith("(1, EvalResult(summary=EvalSummary(policy_version=1")


def test_tree_readmes_list_what_they_hold_and_state_their_one_criterion():
    public_paths = public_manifest_paths()
    for readme in (RECIPES_README, EXPERIMENTS_README):
        root, text = readme.parent, readme.read_text("utf-8")
        private = unexported_task_dirs(root, public_paths)
        missing_readme = [name for name in sorted(private) if not (root / name / "README.md").is_file()]
        assert not missing_readme, f"{root.name}/ unexported directories missing README.md: {missing_readme}"
        held = sorted(p.name for p in root.iterdir()
                      if p.is_dir() and p.name != "__pycache__" and p.name not in private)
        unlisted = [name for name in held if f"`{root.name}/{name}/`" not in text]
        assert not unlisted, f"{root.name}/README.md does not list: {unlisted}"
        assert "docs/architecture.md" in text and "src/mint_cookbook/" in text
    graduated, incubator = RECIPES_README.read_text("utf-8"), EXPERIMENTS_README.read_text("utf-8")
    assert "real MinT" in graduated and "control flow" in graduated and "Rule-of-Two" in graduated
    assert "Rule-of-Two" in incubator and "recipes/README.md" in incubator and "real MinT" in incubator


def test_architecture_doc_and_agents_state_the_two_axes_and_the_five_rules():
    architecture, agents = ARCHITECTURE_DOC.read_text("utf-8"), AGENTS.read_text("utf-8")
    for heading in ("## Tree", "## One-way layering", "## The SDK boundary", "## MinT constraints",
                    "## Data contract", "## Observation contract", "## Two orthogonal axes",
                    "## Abstraction review: five rules"):
        assert heading in architecture, f"docs/architecture.md lost the section {heading!r}"
    rules = re.findall(r"^(\d)\. \*\*", architecture.split("## Abstraction review: five rules", 1)[1], flags=re.M)
    assert rules == ["1", "2", "3", "4", "5"]
    for text in (architecture, agents):
        assert "Rule-of-Two" in text and "Graduation" in text and "Sink" in text and "mind_recursive" in text
    for red_line in ("### Open-source line", "### Client data and PII", "### Credentials", "### Tracked files",
                     "### Real MinT runs", "allow-list", CLIENT_ONLY):
        assert red_line in agents, f"AGENTS.md lost a red line: {red_line}"


# ===== The root stays clean =====


def test_the_top_level_is_the_settled_tree_and_nothing_else():
    assert not [name for name in RETIRED_ROOTS if (REPO_ROOT / name).exists()], "retired trees must not come back"
    try:
        result = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"git is needed to list the tracked paths: {error}") from error
    if result.returncode == 0:  # an unpacked sdist or export has no index
        entries = {path.split("/")[0] for path in result.stdout.split("\0") if path and (REPO_ROOT / path).exists()}
        assert entries == ROOT_ENTRIES, f"unexpected top-level entries: {sorted(entries ^ ROOT_ENTRIES)}"
    stray = sorted(p.name for p in (REPO_ROOT / "tests").iterdir()
                   if p.name not in {"unit", "architecture", "smoke", "__pycache__", "conftest.py", "__init__.py"})
    assert not stray, f"tests/ holds only unit/, architecture/ and smoke/: {stray}"


def test_claude_md_is_a_symlink_to_agents_md():
    link = REPO_ROOT / "CLAUDE.md"
    if _in_git_worktree() or link.is_symlink():
        assert link.is_symlink() and link.readlink() == Path("AGENTS.md") and link.resolve() == AGENTS.resolve()
    else:  # raw blob export without a git checkout materializes the symlink target as plain text
        assert link.is_file() and link.read_text("utf-8") == "AGENTS.md"


@pytest.mark.parametrize("doc", [README, ARCHITECTURE_DOC], ids=lambda p: p.name)
def test_docs_do_not_point_at_retired_root_trees(doc):
    stale = sorted(ref for ref in re.findall(r"`([^`\n]+)`", doc.read_text("utf-8"))
                   if ref.split("/")[0] in RETIRED_ROOTS and "/" in ref)
    assert not stale, f"{doc.name} still names retired root paths: {stale}"
