"""Packaging: one src-layout package, a light core install, and nothing but the package in the artifacts."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = REPO_ROOT / "src" / "mint_cookbook"
PYPROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
# Core dependencies allowed without discussion: the MinT SDK. Anything else belongs in an extra.
CORE_ALLOWED = {"mind-recursive"}
HEAVY = {"torch", "transformers", "wandb", "hydra-core", "datasets", "mcp", "openai", "numpy"}
# Top-level trees that sit next to the package and are excluded from the sdist by name.
# `/render` is the standalone `mint-render` project, anchored to the root so that it does not match
# `src/mint_cookbook/render/`.
SDIST_EXCLUDED = {"recipes", "experiments", "tests", "legacy", "/render"}
CI_WORKFLOW = REPO_ROOT.parent / ".github" / "workflows" / "cookbook-ci.yml"
CHECK_WHEEL = Path(__file__).with_name("check_wheel.py")
# The viewer's static files: the only directory in the package without an `__init__.py`.
ASSET_DIR = PACKAGE_DIR / "obs" / "viewer" / "static"
ASSETS = ["app.js", "index.html", "style.css"]

_spec = importlib.util.spec_from_file_location("check_wheel", CHECK_WHEEL)
check_wheel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_wheel)


def requirement_name(requirement: str) -> str:
    return re.split(r"[\s<>=!~\[;]", requirement.strip(), maxsplit=1)[0].lower()


# ===== pyproject.toml =====


def test_build_uses_hatchling_with_the_src_layout():
    assert PYPROJECT["build-system"]["build-backend"] == "hatchling.build"
    assert PYPROJECT["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/mint_cookbook"]
    assert PYPROJECT["project"]["name"] == "mint-cookbook"
    assert PYPROJECT["project"]["requires-python"].startswith(">=3.11")


def test_sdist_is_pinned_to_the_package():
    included = PYPROJECT["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]
    assert "src/mint_cookbook" in included
    assert not [entry for entry in included if entry.split("/")[0] in check_wheel.NEVER_SHIPPED]
    excluded = set(PYPROJECT["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"])
    assert SDIST_EXCLUDED <= excluded
    assert "render" not in excluded, "a bare `render` would also drop src/mint_cookbook/render/ from the sdist"
    assert not [entry for entry in included if entry.split("/")[0] == "render" or "mint_render" in entry]


def test_core_install_is_the_mint_sdk_and_nothing_else():
    core = {requirement_name(r) for r in PYPROJECT["project"]["dependencies"]}
    assert core == CORE_ALLOWED, f"move {sorted(core - CORE_ALLOWED)} into an extra, or extend CORE_ALLOWED on purpose"
    assert not core & HEAVY


def test_optional_stacks_live_in_extras():
    extras = PYPROJECT["project"]["optional-dependencies"]
    assert {"hf", "dev"} <= set(extras)
    assert {"pytest", "pytest-asyncio", "ruff", "build", "hatchling"} <= {requirement_name(r) for r in extras["dev"]}
    assert "transformers" in {requirement_name(r) for r in extras["hf"]}
    assert not [name for name, requirements in extras.items() if not requirements], "no empty extras"


def test_the_package_declares_one_command_the_read_only_viewer():
    """Recipes are run as scripts from their own directories. The one entry point is the viewer, which
    only reads run directories."""
    assert PYPROJECT["project"]["scripts"] == {"mint-obs": "mint_cookbook.obs.viewer.cli:main"}
    assert "gui-scripts" not in PYPROJECT["project"] and "entry-points" not in PYPROJECT["project"]
    assert (ASSET_DIR.parent / "cli.py").is_file() and (ASSET_DIR.parent / "__main__.py").is_file()


def test_root_pytest_collects_tests_and_never_legacy():
    """A bare `pytest` at the root finds the whole suite: `tests/` holds nothing but the new tree."""
    options = PYPROJECT["tool"]["pytest"]["ini_options"]
    assert options["testpaths"] == ["tests"], "the standalone render/ project runs its own tests"
    assert "legacy" in options["norecursedirs"]
    assert "render" not in options["norecursedirs"], "matched by name: it would skip tests/unit/render/ too"
    assert (REPO_ROOT / "render" / "tests").is_dir() and (REPO_ROOT / "tests" / "unit" / "render").is_dir()
    assert {p.name for p in (REPO_ROOT / "tests").iterdir() if p.is_dir() and not p.name.startswith((".", "__"))} == {
        "unit", "architecture", "smoke"}


def test_ruff_checks_the_new_layout_and_never_legacy():
    ruff = PYPROJECT["tool"]["ruff"]
    assert {pattern.split("/")[0] for pattern in ruff["include"]} == {"src", "recipes", "experiments", "tests"}
    assert {"legacy", "render/src", "render/tests"} <= set(ruff["extend-exclude"])
    assert "render" not in ruff["extend-exclude"], "matched by name: it would skip src/mint_cookbook/render/ too"


def test_ci_lints_tests_builds_and_checks_the_wheel_offline():
    if not CI_WORKFLOW.is_file():
        pytest.skip("monorepo CI workflow not present in standalone snapshot")
    text = CI_WORKFLOW.read_text("utf-8")
    code = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    joined = "\n".join(code)
    for needle in (
        "'3.11'",
        "'3.12'",
        "uv lock --offline --check",
        "uv sync --extra dev --frozen",
        "node --version",
        "uv run --frozen ruff check .",
        "uv run --frozen pytest",
        "python -m build --no-isolation",
        "tests/architecture/check_wheel.py",
        "mint-obs --demo --export-html",
    ):
        assert needle in joined, f"cookbook-ci.yml missing required step or setting: {needle!r}"
    for trigger in ("mint-cookbook/**", ".github/workflows/cookbook-ci.yml"):
        assert sum(f"- '{trigger}'" in line for line in code) == 2, f"{trigger} must trigger CI on PRs and pushes"
    assert not [line for line in code if "legacy" in line], "CI neither triggers on nor runs anything in legacy/"
    assert not [line for line in code if "secrets." in line or "_API_KEY" in line], "CI needs no credentials"
    assert "contents: read" in text and "tags:" not in text and "release" not in joined.lower()


def test_no_second_packaging_config():
    """One config, no hand-written package list to forget to update."""
    assert not [name for name in ("setup.py", "setup.cfg", "MANIFEST.in") if (REPO_ROOT / name).exists()]
    assert "setuptools" not in PYPROJECT.get("tool", {})


def test_every_package_directory_is_importable():
    missing = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in [PACKAGE_DIR, *PACKAGE_DIR.rglob("*")]
        if path.is_dir() and path.name != "__pycache__" and path != ASSET_DIR and not (path / "__init__.py").is_file()
    ]
    assert not missing, f"missing __init__.py (the sub-package would not ship): {missing}"


def test_the_only_files_that_are_not_python_are_the_viewer_page_style_and_script():
    """No font, image, database or data file in the package: three text files, read with `importlib.resources`."""
    others = sorted(path.relative_to(PACKAGE_DIR).as_posix() for path in PACKAGE_DIR.rglob("*")
                    if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".py")
    assert others == [f"obs/viewer/static/{name}" for name in ASSETS]
    assert sorted(path.name for path in ASSET_DIR.iterdir()) == ASSETS, "no __init__.py: this directory holds no code"
    for name in ASSETS:
        text = (ASSET_DIR / name).read_bytes().decode("utf-8")  # text, and valid UTF-8
        assert text.strip() and "\x00" not in text and "base64," not in text and "@font-face" not in text


def test_the_lock_file_resolves_from_the_public_index_only():
    lock = (REPO_ROOT / "uv.lock").read_text("utf-8")
    registries = set(re.findall(r'registry = "([^"]+)"', lock))
    assert registries == {"https://" + "pypi.org/simple"}, f"unexpected package index in uv.lock: {registries}"
    assert 'name = "mind-recursive"' in lock and "git+" not in lock and 'path = "' not in lock


# ===== The artifact checker =====


def test_checker_accepts_a_clean_wheel_and_reports_each_kind_of_leak():
    clean = ["mint_cookbook/__init__.py", "mint_cookbook/rl/types.py", "mint_cookbook-0.1.0.dist-info/METADATA"]
    assert check_wheel.wheel_problems(clean) == []
    client_only = "customer" + "_service"
    for extra, needle in (("recipes/a/train.py", "unexpected file"),
                          ("mint_cookbook/tests/x.py", "outside the package"),
                          ("mint_cookbook/x.pyc", "compiled file"), ("mint_cookbook/data.bin", "non-Python file"),
                          (f"mint_cookbook/{client_only}.py", "outside the package")):
        problems = check_wheel.wheel_problems([*clean, extra])
        assert any(needle in problem for problem in problems), (extra, problems)
    assert check_wheel.wheel_problems(clean[1:]) == ["the wheel does not contain mint_cookbook/__init__.py"]
    assert check_wheel.sdist_problems(["src/mint_cookbook/__init__.py", "pyproject.toml", "PKG-INFO"]) == []
    assert len(check_wheel.sdist_problems(["src/mint_cookbook/__init__.py", "legacy/README.md"])) == 2
    assert check_wheel.sdist_problems([]) == ["the sdist is empty"]
    # The viewer's three text files ship; nothing else that is not Python does, wherever it sits.
    static = [f"mint_cookbook/obs/viewer/static/{name}" for name in ASSETS]
    assert check_wheel.wheel_problems([*clean, *static]) == []
    for extra in ("mint_cookbook/obs/viewer/static/font.woff2", "mint_cookbook/obs/viewer/static/logo.png",
                  "mint_cookbook/obs/viewer/static/logo.svg", "mint_cookbook/obs/viewer/static/data.json",
                  "mint_cookbook/obs/viewer/static/vendor/lib.js", "mint_cookbook/obs/viewer/static/app.js.map",
                  "mint_cookbook/obs/viewer/blocks.bin", "mint_cookbook/obs/viewer/runs.sqlite",
                  "mint_cookbook/obs/static/app.js", "mint_cookbook/rl/page.html"):
        assert any("non-Python file" in problem for problem in check_wheel.wheel_problems([*clean, extra])), extra
    # The standalone `render/` project never ships; the package's own `render` module always does.
    own = ["mint_cookbook/render/__init__.py", "mint_cookbook/render/chat.py"]
    assert check_wheel.wheel_problems([*clean, *own]) == [] and check_wheel.leaked([*clean, *own]) == []
    assert check_wheel.sdist_problems(["src/mint_cookbook/render/chat.py", "pyproject.toml"]) == []
    for extra in ("render/src/mint_render/__init__.py", "render/README.md", "mint_render/registry.py",
                  "mint_cookbook/mint_render/registry.py", "mint_render-0.1.0.dist-info/METADATA"):
        assert any("outside the package" in problem for problem in check_wheel.wheel_problems([*clean, extra])), extra
    for extra in ("render/pyproject.toml", "render/src/mint_render/base.py", "src/mint_render/base.py",
                  "src/render/tests/test_glm52.py"):
        problems = check_wheel.sdist_problems(["src/mint_cookbook/__init__.py", extra])
        assert any("outside the package" in problem for problem in problems), extra


# ===== Built artifacts =====


@pytest.fixture(scope="module")
def dist(tmp_path_factory) -> Path:
    """Build the wheel and the sdist with the in-environment backend (no build isolation, no network)."""
    out = tmp_path_factory.mktemp("dist")
    result = subprocess.run([sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-t", "sdist", "-d", str(out)],
                            cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    return out


@pytest.fixture(scope="module")
def artifacts(dist) -> dict[str, list[str]]:
    wheel, sdist = next(dist.glob("*.whl")), next(dist.glob("*.tar.gz"))
    return {"wheel": check_wheel.wheel_names(wheel), "sdist": check_wheel.sdist_names(sdist)}


def test_wheel_contains_the_package_and_nothing_else(artifacts):
    assert check_wheel.wheel_problems(artifacts["wheel"]) == []


def test_sdist_contains_only_the_package_and_its_metadata(artifacts):
    assert check_wheel.sdist_problems(artifacts["sdist"]) == []


def test_neither_artifact_contains_anything_outside_the_package(artifacts):
    """No `recipes/`, `experiments/`, `tests/`, `legacy/` or root `render/` file, and nothing named after the
    client-only data."""
    for kind, names in artifacts.items():
        assert names, f"the {kind} is empty"
        assert not check_wheel.leaked(names), f"files from outside the package in the {kind}"
        assert not check_wheel.standalone_render(names), f"the standalone render/ project is in the {kind}"
        assert not [name for name in names if "mint_render" in name or name.startswith("render/")]


def test_both_artifacts_keep_the_packages_own_render_module(artifacts):
    """Excluding the root `render/` must not take `src/mint_cookbook/render/` with it."""
    modules = {path.name for path in (PACKAGE_DIR / "render").glob("*.py")}
    assert {"__init__.py", "protocol.py", "chat.py"} <= modules
    assert {f"mint_cookbook/render/{name}" for name in modules} <= set(artifacts["wheel"])
    assert {f"src/mint_cookbook/render/{name}" for name in modules} <= set(artifacts["sdist"])


def test_wheel_contains_every_module(artifacts):
    expected = {
        "mint_cookbook/" + path.relative_to(PACKAGE_DIR).as_posix()
        for path in PACKAGE_DIR.rglob("*.py") if "__pycache__" not in path.parts
    }
    assert expected <= set(artifacts["wheel"]), f"not shipped: {sorted(expected - set(artifacts['wheel']))}"
    assert {"mint_cookbook/runtime/client.py", "mint_cookbook/runtime/protocols.py"} <= expected


def test_both_artifacts_carry_the_viewer_static_files_and_the_wheel_its_command(dist, artifacts):
    assert {f"mint_cookbook/obs/viewer/static/{name}" for name in ASSETS} <= set(artifacts["wheel"])
    assert {f"src/mint_cookbook/obs/viewer/static/{name}" for name in ASSETS} <= set(artifacts["sdist"])
    not_python = sorted(name for name in artifacts["wheel"] if name.startswith("mint_cookbook/")
                        and not name.endswith(".py"))
    assert not_python == [f"mint_cookbook/obs/viewer/static/{name}" for name in ASSETS]
    with zipfile.ZipFile(next(dist.glob("*.whl"))) as archive:
        entry_points = archive.read(next(n for n in archive.namelist() if n.endswith("entry_points.txt"))).decode()
        for name in ASSETS:  # byte for byte what the checkout holds
            assert archive.read(f"mint_cookbook/obs/viewer/static/{name}") == (ASSET_DIR / name).read_bytes()
    assert entry_points.split() == ["[console_scripts]", "mint-obs", "=", "mint_cookbook.obs.viewer.cli:main"]


def test_the_checker_script_passes_on_the_built_artifacts(dist):
    result = subprocess.run([sys.executable, str(CHECK_WHEEL), str(dist)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("ok: mint_cookbook-")


def test_installed_wheel_imports_away_from_the_checkout_and_declares_the_sdk(dist, tmp_path):
    """Unpack the wheel (what an installer does for a pure-Python wheel) and import it from there."""
    site = tmp_path / "site-packages"
    with zipfile.ZipFile(next(dist.glob("*.whl"))) as archive:
        archive.extractall(site)
        metadata = archive.read(next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))).decode()
    installed = sorted(p.name for p in site.iterdir())
    assert len(installed) == 2 and installed[0] == "mint_cookbook" and installed[1].endswith(".dist-info")
    requires = [line.split(":", 1)[1].strip() for line in metadata.splitlines() if line.startswith("Requires-Dist:")]
    assert [r for r in requires if "extra ==" not in r] == ["mind-recursive>=0.1.7"]
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(site)!r})\n"
        "import mint_cookbook\n"
        "from mint_cookbook.runtime import FakeServiceClient\n"
        "from mint_cookbook.rl.algo import build_rl_datums\n"
        "from mint_cookbook.eval import evaluate_tasks\n"
        "from mint_cookbook.obs import RunWriter\n"
        "from mint_cookbook.obs.viewer.server import static_text\n"
        "assert all(static_text(name) for name in ('index.html', 'style.css', 'app.js'))\n"
        "assert 'mind_recursive' not in sys.modules\n"
        "print(mint_cookbook.__file__)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).resolve().is_relative_to(site.resolve()), "the checkout was imported"
