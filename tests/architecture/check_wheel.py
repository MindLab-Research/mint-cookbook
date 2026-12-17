"""Check built artifacts: ``python tests/architecture/check_wheel.py <dist dir>``.

The wheel holds ``mint_cookbook/`` and its metadata; the sdist holds ``src/mint_cookbook/`` and its
metadata. Nothing from ``recipes/``, ``experiments/``, ``tests/`` or ``legacy/`` ships in either, and
neither does the standalone ``render/`` project (``mint-render``) at the repository root. The only files
in the wheel that are not Python are the viewer's page, style and script (``PACKAGE_ASSETS``).
CI runs this on the output of ``python -m build``; ``test_packaging.py`` runs the same functions.
"""

from __future__ import annotations

import configparser
import re
import sys
import tarfile
import zipfile
from pathlib import Path

# Trees that must never ship. The client-only name is split so this file does not contain it.
NEVER_SHIPPED = ("legacy", "recipes", "experiments", "tests", "docs", "examples", "scaffolds", "skills", "requirements",
                 "scripts", "mint_recipes", "customer" + "_service")
# The standalone `mint-render` project: a root-level `render/` tree, or its `mint_render` package under
# any path. `mint_cookbook/render/` is the package's own module and does ship, so `render` cannot simply
# join NEVER_SHIPPED (which matches a name at any depth).
STANDALONE_RENDER_ROOT, STANDALONE_RENDER_PACKAGE = "render", "mint_render"
WHEEL_METADATA = re.compile(r"mint_cookbook-[^/]+\.dist-info/")
SDIST_FILES = {"README.md", "pyproject.toml", "PKG-INFO", ".gitignore"}
# The static files of `mint-obs`: text only, in one directory. No font, no image, no data file.
PACKAGE_ASSETS = re.compile(r"mint_cookbook/obs/viewer/static/[A-Za-z0-9_.-]+\.(html|css|js)")
REQUIRED_STATIC = (
    "mint_cookbook/obs/viewer/static/app.js",
    "mint_cookbook/obs/viewer/static/index.html",
    "mint_cookbook/obs/viewer/static/style.css",
)
EXPECTED_SCRIPT = ("mint-obs", "mint_cookbook.obs.viewer.cli:main")


def wheel_names(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as archive:
        return archive.namelist()


def sdist_names(sdist: Path) -> list[str]:
    """Paths inside the sdist, without its ``<name>-<version>/`` top directory."""
    with tarfile.open(sdist) as archive:
        return [name.split("/", 1)[1] for name in archive.getnames() if "/" in name]


def standalone_render(names: list[str]) -> list[str]:
    """Names from the root-level ``render/`` project: under ``render/``, or anything named ``mint_render``."""
    return [name for name in names if name.split("/")[0] == STANDALONE_RENDER_ROOT
            or any(part.startswith(STANDALONE_RENDER_PACKAGE) for part in name.split("/"))]


def leaked(names: list[str]) -> list[str]:
    """Names with a path component, or a client-only name, that must never ship."""
    inner = [name.removeprefix("src/") for name in names]
    render = set(standalone_render(inner))
    return [name for name in inner if any(part in NEVER_SHIPPED for part in name.split("/"))
            or NEVER_SHIPPED[-1] in name.lower() or name in render]


def wheel_problems(names: list[str]) -> list[str]:
    problems = [f"unexpected file in the wheel: {name}" for name in names
                if not (name.startswith("mint_cookbook/") or WHEEL_METADATA.match(name))]
    problems += [f"file from outside the package in the wheel: {name}" for name in leaked(names)]
    problems += [f"compiled file in the wheel: {name}" for name in names if name.endswith(".pyc")]
    problems += [f"non-Python file in the wheel: {name}" for name in names
                 if name.startswith("mint_cookbook/") and not name.endswith((".py", ".pyc"))
                 and not PACKAGE_ASSETS.fullmatch(name)]
    if not any(name == "mint_cookbook/__init__.py" for name in names):
        problems.append("the wheel does not contain mint_cookbook/__init__.py")
    return problems


def wheel_archive_problems(wheel: Path) -> list[str]:
    """Verify required viewer static assets and the ``mint-obs`` console script entry point."""
    problems: list[str] = []
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        name_set = set(names)
        missing_static = [asset for asset in REQUIRED_STATIC if asset not in name_set]
        if missing_static:
            problems.append(f"missing viewer static assets in the wheel: {missing_static}")
        entry_files = [n for n in names if WHEEL_METADATA.match(n) and n.endswith("/entry_points.txt")]
        if len(entry_files) != 1:
            problems.append(f"expected one entry_points.txt in the wheel, found {entry_files}")
        else:
            cp = configparser.ConfigParser()
            cp.read_string(archive.read(entry_files[0]).decode("utf-8"))
            cmd, target = EXPECTED_SCRIPT
            if not cp.has_option("console_scripts", cmd):
                problems.append(f"missing console_scripts entry {cmd!r} in {entry_files[0]}")
            elif cp.get("console_scripts", cmd) != target:
                problems.append(f"unexpected {cmd!r} entry point: {cp.get('console_scripts', cmd)!r}")
    return problems


def sdist_problems(names: list[str]) -> list[str]:
    problems = [f"unexpected file in the sdist: {name}" for name in names
                if not (name.startswith("src/mint_cookbook/") or name in SDIST_FILES)]
    problems += [f"file from outside the package in the sdist: {name}" for name in leaked(names)]
    if not names:
        problems.append("the sdist is empty")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    dist = Path(argv[1])
    wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1:
        print(f"expected exactly one wheel in {dist}, found {len(wheels)}", file=sys.stderr)
        return 1
    names = wheel_names(wheels[0])
    problems = wheel_problems(names) + wheel_archive_problems(wheels[0])
    for sdist in sdists:
        snames = sdist_names(sdist)
        problems += sdist_problems(snames)
        missing_sdist = [f"src/{asset}" for asset in REQUIRED_STATIC if f"src/{asset}" not in set(snames)]
        if missing_sdist:
            problems.append(f"missing viewer static assets in the sdist: {missing_sdist}")
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print(f"ok: {wheels[0].name} ({len(names)} files)"
              + "".join(f", {sdist.name}" for sdist in sdists))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
