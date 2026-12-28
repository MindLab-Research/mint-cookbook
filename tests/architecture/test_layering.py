"""Layering: dependencies point one way, enforced by an AST scan.

    recipes/, experiments/  ->  mint_cookbook.eval  ->  mint_cookbook.obs  ->  mint_cookbook.rl
                                                    ->  mint_cookbook.{runtime, render}

The package is a toolkit: nothing in it holds a training step. Only ``runtime`` drives a trainer.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "mint_cookbook"
PACKAGE_DIR = REPO_ROOT / "src" / PACKAGE
RECIPES_DIR = REPO_ROOT / "recipes"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
# The task layer: code outside the wheel that builds its own flat control flow from the package.
TASK_ROOTS = {"recipes": RECIPES_DIR, "experiments": EXPERIMENTS_DIR}
TESTS_DIR = REPO_ROOT / "tests"
ARCHITECTURE_DOC = REPO_ROOT / "docs" / "architecture.md"

# Which `mint_cookbook` modules each module may import. `docs/architecture.md` carries the same table.
ALLOWED: dict[str, set[str]] = {
    "runtime": set(),
    "render": set(),
    "rl": {"runtime", "render"},
    "obs": {"rl"},
    "eval": {"rl", "runtime", "render", "obs"},
}
# The archived v1 tree: `legacy/` itself, the `mint_recipes` package parked in it, and the v1 root
# directories that have no successor. No new code imports any of them.
LEGACY = {"legacy", "mint_recipes", "scaffolds", "skills"}
# The standalone `mint-render` project at the repository root (`render/`, kept as it is on `main`). It
# has its own `pyproject.toml` and heavy dependencies (`tinker`, `torch`, `pillow`), so the package never
# imports it. `mint_cookbook.render` (`src/mint_cookbook/render/`) is a different thing: a package module.
STANDALONE_RENDER_DIR = REPO_ROOT / "render"
STANDALONE_RENDER = {"render", "mint_render"}
# Top-level names the package must never import: code outside the wheel, and the archive.
OUTSIDE_PACKAGE = {"recipes", "experiments", "tests"} | STANDALONE_RENDER | LEGACY
# Importing by string or by path would slip past the AST scan of `import` statements.
LEGACY_BY_STRING = re.compile(r"""(import_module|__import__)\(\s*f?["'](legacy|mint_recipes)\b"""
                              r"""|sys\.path[^\n]*["']legacy\b""")
SDK_MODULES = {"mind_recursive"}
SDK_HOME = "runtime/client.py"
# SDKs this package was never written against. A compatibility layer for one would be a second boundary.
FOREIGN_SDKS = {"tinker", "mint"}
# Never imported while a module loads: either optional (extras) or simply slow.
LAZY_ONLY = SDK_MODULES | {"torch", "transformers", "numpy", "wandb", "tensorboard", "tensorboardX", "datasets",
                           "httpx"}
# The primitives that advance or persist a trainer. A module that calls one can hold a training step,
# so only `runtime` (where they are defined) may name them.
TRAINER_PRIMITIVES = {
    "forward_backward_async", "optim_step_async", "publish_sampler_weights", "save_training_state",
    "save_weights_only", "save_state_async", "save_weights_only_async", "save_weights_and_get_sampler_async",
    "create_trainer", "create_lora_trainer_async", "create_lora_trainer_from_state_async",
}
TRAINER_HOME = "runtime"


def python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def imported_modules(source: str, module_parts: tuple[str, ...], *, load_time_only: bool = False) -> list[str]:
    """Absolute dotted names imported by ``source``.

    ``module_parts`` is the importing module's package path (``("mint_cookbook", "rl", "algo")``),
    used to resolve relative imports. With ``load_time_only`` imports inside functions are skipped.
    ``from a import b`` yields both ``a`` and ``a.b``: ``b`` may be a submodule (``from mint_cookbook
    import eval``), and a rule that only saw ``a`` would miss it.
    """
    found: list[str] = []

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if load_time_only and isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
                continue
            if isinstance(child, ast.Import):
                found.extend(alias.name for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                base = list(module_parts[: len(module_parts) - (child.level - 1)]) if child.level else []
                prefix = ".".join(base + (child.module.split(".") if child.module else []))
                if child.module:
                    found.append(prefix)
                found.extend(f"{prefix}.{alias.name}" for alias in child.names if alias.name != "*")
            visit(child)

    visit(ast.parse(source))
    return found


def package_parts(path: Path) -> tuple[str, ...]:
    return (PACKAGE, *path.relative_to(PACKAGE_DIR).parent.parts)


def domain_of(path: Path) -> str | None:
    parts = path.relative_to(PACKAGE_DIR).parts
    return parts[0] if len(parts) > 1 else None


def layering_violations(path: Path, source: str) -> list[str]:
    domain, rel = domain_of(path), path.relative_to(PACKAGE_DIR).as_posix()
    problems, reported = [], []
    for name in imported_modules(source, package_parts(path)):
        if any(name.startswith(f"{seen}.") for seen in reported):
            continue  # `from a import b`: `a` is already reported, do not repeat it for `a.b`
        head, _, rest = name.partition(".")
        if head in OUTSIDE_PACKAGE:
            problems.append(f"{rel} imports `{name}`, which lives outside the package")
            reported.append(name)
        target = rest.split(".")[0] if head == PACKAGE and rest else None
        if domain and target in ALLOWED and target != domain and target not in ALLOWED[domain]:
            problems.append(f"{rel} ({domain}) imports `{name}`; {domain} may only import {sorted(ALLOWED[domain])}")
            reported.append(name)
    return problems


def names_used(source: str) -> set[str]:
    """Every identifier and attribute name the code refers to (not strings, not comments)."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.alias):
            names.add(node.name.rsplit(".", 1)[-1])
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            names.add(node.name)
    return names


# ===== The scanner itself =====


def test_scanner_resolves_relative_imports_and_skips_function_bodies():
    source = "import os\nfrom ..types import X\nfrom ...runtime.client import y\nfrom . import advantage\n" \
             "def f():\n    import mind_recursive\n"
    parts = (PACKAGE, "rl", "algo")
    assert imported_modules(source, parts) == [
        "os", "mint_cookbook.rl.types", "mint_cookbook.rl.types.X", "mint_cookbook.runtime.client",
        "mint_cookbook.runtime.client.y", "mint_cookbook.rl.algo.advantage", "mind_recursive"]
    assert "mind_recursive" not in imported_modules(source, parts, load_time_only=True)
    assert imported_modules("from .types import *\n", (PACKAGE, "rl")) == ["mint_cookbook.rl.types"]  # no `.*`


def test_scanner_reports_a_planted_violation():
    path = PACKAGE_DIR / "runtime" / "planted.py"
    problems = layering_violations(path, "from ..eval.runner import evaluate_tasks\nimport experiments.proto\n")
    assert len(problems) == 2 and "runtime" in problems[0] and "outside the package" in problems[1]
    assert layering_violations(PACKAGE_DIR / "eval" / "planted.py", "from ..rl.types import Trajectory\n") == []
    assert len(layering_violations(PACKAGE_DIR / "rl" / "planted.py", "from ..obs.trace import Tracer\n")) == 1


def test_scanner_catches_a_submodule_imported_by_name_from_its_package():
    """`from mint_cookbook import eval` names the forbidden module only in the imported names."""
    path = PACKAGE_DIR / "runtime" / "planted.py"
    for source in ("from mint_cookbook import eval\n", "from .. import eval\n",
                   "import mint_cookbook.eval.runner\n", "from mint_cookbook import rl as helpers\n"):
        problems = layering_violations(path, source)
        assert len(problems) == 1 and "runtime may only import" in problems[0], (source, problems)
    assert "mint_cookbook.eval" in imported_modules("from mint_cookbook import eval\n", (PACKAGE, "runtime"))
    allowed = "from mint_cookbook import runtime, render\n"
    assert layering_violations(PACKAGE_DIR / "rl" / "planted.py", allowed) == []


def test_scanner_stops_the_package_importing_the_trees_around_it():
    """Not even the top of the package may reach up into `recipes/`, `experiments/`, `tests/`, `legacy/` or
    the standalone `render/` project."""
    for domain in ("runtime", "eval", "render"):
        path = PACKAGE_DIR / domain / "planted.py"
        for head in ("recipes", "experiments", "tests", "legacy", "mint_recipes", "render", "mint_render"):
            for source in (f"import {head}.x\n", f"from {head} import x\n", f"def f():\n    import {head}\n"):
                problems = layering_violations(path, source)
                assert len(problems) == 1 and "outside the package" in problems[0], (domain, source, problems)


def test_name_scanner_sees_calls_attributes_and_imports_but_not_text():
    source = ('"""mentions optim_step_async in prose"""\nfrom ..runtime.client import create_trainer as make\n'
              "async def f(trainer):\n    await trainer.save_state_async('x')  # forward_backward_async\n")
    assert names_used(source) & TRAINER_PRIMITIVES == {"create_trainer", "save_state_async"}


# ===== The package =====


def test_every_package_directory_has_a_layering_rule():
    domains = {p.name for p in PACKAGE_DIR.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert domains == set(ALLOWED), "add the new module to ALLOWED and to the table in docs/architecture.md"


def test_allowed_imports_form_no_cycle():
    seen: set[str] = set()
    while len(seen) < len(ALLOWED):
        ready = {name for name, deps in ALLOWED.items() if name not in seen and deps <= seen}
        assert ready, f"import cycle among {sorted(set(ALLOWED) - seen)}"
        seen |= ready


def test_package_follows_the_one_way_dependency_rules():
    problems = [p for path in python_files(PACKAGE_DIR) for p in layering_violations(path, path.read_text("utf-8"))]
    assert not problems, "\n".join(problems)


def test_the_package_root_imports_nothing():
    """`import mint_cookbook` is free: the root `__init__` pulls in no submodule."""
    names = imported_modules((PACKAGE_DIR / "__init__.py").read_text("utf-8"), (PACKAGE,))
    assert not [name for name in names if name.split(".")[0] != "__future__"], names


def test_sdk_is_imported_in_one_file_only():
    offenders = [
        path.relative_to(PACKAGE_DIR).as_posix()
        for path in python_files(PACKAGE_DIR)
        if path.relative_to(PACKAGE_DIR).as_posix() != SDK_HOME
        and any(name.split(".")[0] in SDK_MODULES for name in imported_modules(path.read_text("utf-8"),
                                                                               package_parts(path)))
    ]
    assert not offenders, f"only {SDK_HOME} may import the SDK: {offenders}"
    home = imported_modules((PACKAGE_DIR / SDK_HOME).read_text("utf-8"), package_parts(PACKAGE_DIR / SDK_HOME))
    assert any(name.split(".")[0] in SDK_MODULES for name in home), f"{SDK_HOME} no longer imports the SDK"


def test_no_other_sdk_is_imported_anywhere():
    offenders = [
        f"{path.relative_to(REPO_ROOT).as_posix()}: {name}"
        for root in (PACKAGE_DIR, RECIPES_DIR, EXPERIMENTS_DIR, TESTS_DIR)
        for path in python_files(root)
        for name in imported_modules(path.read_text("utf-8"), ())
        if name.split(".")[0] in FOREIGN_SDKS
    ]
    assert not offenders, f"this repository is written against mind_recursive only: {offenders}"


def test_heavy_and_optional_packages_are_imported_lazily():
    offenders = [
        f"{path.relative_to(PACKAGE_DIR).as_posix()}: {name}"
        for path in python_files(PACKAGE_DIR)
        for name in imported_modules(path.read_text("utf-8"), package_parts(path), load_time_only=True)
        if name.split(".")[0] in LAZY_ONLY
    ]
    assert not offenders, f"import these inside the function that needs them: {offenders}"


def test_only_runtime_drives_a_trainer():
    """Building blocks hold no cross-step control flow: outside `runtime`, nothing names a primitive
    that advances, publishes or saves a trainer, so nothing there can contain a training step."""
    offenders = {
        path.relative_to(PACKAGE_DIR).as_posix(): sorted(used)
        for path in python_files(PACKAGE_DIR)
        if domain_of(path) not in (None, TRAINER_HOME)
        and (used := names_used(path.read_text("utf-8")) & TRAINER_PRIMITIVES)
    }
    assert not offenders, f"a training step belongs in a recipe, not in the package: {offenders}"
    defined = names_used((PACKAGE_DIR / TRAINER_HOME / "client.py").read_text("utf-8"))
    assert TRAINER_PRIMITIVES <= defined | names_used((PACKAGE_DIR / TRAINER_HOME / "fake.py").read_text("utf-8"))


def test_no_viewer_directory_in_package():
    """Dashboards live outside this package; `obs/` stays a lightweight writer."""
    assert not (PACKAGE_DIR / "obs" / "viewer").exists()


# ===== The standalone `render/` project =====


def test_the_standalone_render_project_sits_at_the_root_next_to_the_package():
    """Two things are called `render`: the `mint-render` project at the root, and `mint_cookbook.render`."""
    assert (STANDALONE_RENDER_DIR / "pyproject.toml").is_file()
    assert (STANDALONE_RENDER_DIR / "src" / "mint_render" / "__init__.py").is_file()
    assert 'name = "mint-render"' in (STANDALONE_RENDER_DIR / "pyproject.toml").read_text("utf-8")
    assert (PACKAGE_DIR / "render" / "__init__.py").is_file() and not (PACKAGE_DIR / "mint_render").exists()
    assert not (PACKAGE_DIR.parent / "mint_render").exists(), "mint_render lives in render/src/, not in src/"


def test_the_package_never_imports_the_standalone_render_project():
    """Not at load time and not inside a function: the core stays free of `tinker`, `torch` and `pillow`.
    A relative `from ..render import X` resolves to `mint_cookbook.render` and is not concerned."""
    offenders = [
        f"{path.relative_to(PACKAGE_DIR).as_posix()}: {name}"
        for path in python_files(PACKAGE_DIR)
        for name in imported_modules(path.read_text("utf-8"), package_parts(path))
        if name.split(".")[0] in STANDALONE_RENDER
    ]
    assert not offenders, f"src/mint_cookbook/ must not import render/ (mint_render): {offenders}"
    rl = PACKAGE_DIR / "rl" / "planted.py"
    assert layering_violations(rl, "from ..render import Renderer\nfrom mint_cookbook.render import chat\n") == []
    assert len(layering_violations(rl, "import mint_render\n")) == 1
    assert len(layering_violations(rl, "def f():\n    from render.src.mint_render import registry\n")) == 1


# ===== Recipes and experiments =====


def task_layer_violations(root_name: str, root: Path, repo_root: Path = REPO_ROOT) -> list[str]:
    """A recipe or experiment imports the package and its own directory: never tests, the archive, another
    task directory, or (for a recipe) the incubator. An experiment may build on a graduated recipe."""
    problems = []
    for path in python_files(root):
        rel = path.relative_to(repo_root)
        own = ".".join(rel.parent.parts[:2])  # `experiments.<name>`
        for name in imported_modules(path.read_text("utf-8"), rel.parent.parts):
            head = name.split(".")[0]
            sibling = head == root_name and name != root_name and not (name + ".").startswith(own + ".")
            upward = root_name == "recipes" and head == "experiments"
            if head in LEGACY | {"tests"} or sibling or upward:
                problems.append(f"{rel.as_posix()} imports `{name}`")
    return problems


def test_task_layer_scanner_reports_planted_imports(tmp_path):
    planted = {
        "recipes/a/train.py": "from mint_cookbook.rl.rollout import run_group\nfrom .dataset import x\n"
                              "from recipes.a import grading\n",
        "recipes/a/bad.py": "import legacy.experiments.x\nfrom tests.unit import y\nfrom recipes.b import z\n"
                            "import experiments.proto\n",
        "experiments/p/train.py": "from mint_cookbook.runtime import client\nfrom recipes.a.grading import g\n",
        "experiments/p/bad.py": "from experiments.q import x\nimport mint_recipes\n",
    }
    for name, source in planted.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(source, "utf-8")
    found = [p for name in TASK_ROOTS for p in task_layer_violations(name, tmp_path / name, tmp_path)]
    assert found == [
        "recipes/a/bad.py imports `legacy.experiments.x`", "recipes/a/bad.py imports `tests.unit`",
        "recipes/a/bad.py imports `tests.unit.y`", "recipes/a/bad.py imports `recipes.b`",
        "recipes/a/bad.py imports `recipes.b.z`", "recipes/a/bad.py imports `experiments.proto`",
        "experiments/p/bad.py imports `experiments.q`", "experiments/p/bad.py imports `experiments.q.x`",
        "experiments/p/bad.py imports `mint_recipes`"]


def test_recipes_and_experiments_stay_self_contained():
    assert RECIPES_DIR.is_dir() and EXPERIMENTS_DIR.is_dir()
    problems = [p for name, root in TASK_ROOTS.items() for p in task_layer_violations(name, root)]
    assert not problems, "\n".join(problems)


def task_directories(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name != "__pycache__")


def test_every_recipe_and_experiment_has_a_readme():
    """Either tree may be empty. What sits in one is a directory with a README; how it structures its
    control flow is its own business, so nothing else is asked of it here."""
    for root_name, root in TASK_ROOTS.items():
        assert (root / "README.md").is_file(), f"{root_name}/README.md is missing"
        stray = sorted(p.name for p in root.iterdir() if p.is_file() and p.name != "README.md")
        assert not stray, f"{root_name}/ holds one directory per entry, not loose files: {stray}"
        missing = [f"{root_name}/{d.name}" for d in task_directories(root) if not (d / "README.md").is_file()]
        assert not missing, f"no README.md in: {missing}"


def test_a_directory_is_not_in_both_trees():
    """Graduating moves a directory from `experiments/` to `recipes/`; it never lives in both."""
    both = {p.name for p in task_directories(RECIPES_DIR)} & {p.name for p in task_directories(EXPERIMENTS_DIR)}
    assert not both, f"in recipes/ and experiments/ at once: {sorted(both)}"


# ===== The legacy archive =====


def legacy_imports(root: Path, repo_root: Path = REPO_ROOT) -> list[str]:
    problems = []
    for path in python_files(root):
        source, rel = path.read_text("utf-8"), path.relative_to(repo_root)
        parts = rel.parent.parts[1:] if rel.parts[0] == "src" else rel.parent.parts
        heads = {name.split(".")[0] for name in imported_modules(source, parts)}
        problems += [f"{rel.as_posix()} imports `{head}`" for head in sorted(heads & LEGACY)]
        if path != Path(__file__).resolve() and LEGACY_BY_STRING.search(source):
            problems.append(f"{rel.as_posix()} loads the legacy tree by string or by sys.path")
    return problems


def test_legacy_scanner_reports_planted_imports(tmp_path):
    planted = {
        "a.py": "import legacy.experiments.x\n", "b.py": "from legacy import recipes\n",
        "c.py": "def f():\n    from mint_recipes.sft import plan\n", "d.py": "import importlib\n"
        "importlib.import_module('legacy.scripts.x')\n", "e.py": "import sys\nsys.path.insert(0, 'legacy/recipes')\n",
        "ok.py": "from mint_cookbook.rl import rollout\nPATH = 'legacy/experiments/x.jsonl'\n",
    }
    for tree in ("recipes", "experiments"):
        root = tmp_path / tree
        root.mkdir()
        for name, source in planted.items():
            (root / name).write_text(source, "utf-8")
        assert [p.split(" ")[0] for p in legacy_imports(root, tmp_path)] == [f"{tree}/{n}.py" for n in "abcde"]


def test_nothing_imports_the_legacy_tree():
    """`src/`, `recipes/`, `experiments/` and `tests/` never import `legacy` or `mint_recipes`, in any form."""
    roots = (PACKAGE_DIR.parent, RECIPES_DIR, EXPERIMENTS_DIR, TESTS_DIR)
    assert not [root for root in (PACKAGE_DIR, RECIPES_DIR, EXPERIMENTS_DIR) if (root / "legacy").exists()]
    problems = [p for root in roots for p in legacy_imports(root)]
    assert not problems, "\n".join(problems)


# ===== Docs =====


def test_architecture_doc_states_the_same_rules():
    """The `May import` table in docs/architecture.md must equal ALLOWED."""
    documented: dict[str, set[str]] = {}
    for line in ARCHITECTURE_DOC.read_text("utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        modules = re.findall(r"^`(\w+)`$", cells[0]) if len(cells) == 2 else []
        if not modules or not set(modules) <= set(ALLOWED):
            continue
        documented.update({module: set(re.findall(r"`(\w+)`", cells[1])) for module in modules})
    assert documented == ALLOWED
