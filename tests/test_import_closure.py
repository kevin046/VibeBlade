"""Import-closure guard — keeps ``import vibeblade`` working on a clean clone.

Why this exists: at bcf1f70, tracked modules imported three files that were
never committed (``kv_int8.py``, ``prefix_cache.py``, ``openai_compat/``).
Everything worked on the author's machine because the files existed on disk,
while every clean clone — CI, Docker, ``pip install`` — died with
``ModuleNotFoundError`` at import.

Two independent checks:

1. ``import vibeblade`` (plus the CLI entry module and every tracked module)
   succeeds in a fresh interpreter.
2. Every intra-package import written in a git-TRACKED file resolves to a
   git-TRACKED file (AST walk). A module that exists on disk but is untracked
   is exactly the "works on my machine" failure, so it is reported.
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG = "vibeblade"
# Compiled extensions are build outputs (*.so / *.pyd are gitignored), never tracked.
NATIVE_EXT = re.compile(r"^vibeblade\._vibeblade_[a-z_]+$")


def _git_tracked(rel_path: str) -> set[str]:
    if not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout — tracked-file check needs the repository")
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--", rel_path],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.skip("git not usable in this environment")
    return {p for p in proc.stdout.split("\0") if p}


def _candidates(dotted: list[str]) -> list[str]:
    """Relative paths a dotted module name can live at."""
    base = "/".join(dotted)
    return [base + ".py", base + "/__init__.py"]


def _guarded_imports(tree: ast.AST) -> set[int]:
    """AST node ids of imports sitting inside a try/except ImportError-style block."""
    guarded = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        broad = False
        for handler in node.handlers:
            if handler.type is None:
                broad = True
                continue
            names = [n.id for n in ast.walk(handler.type) if isinstance(n, ast.Name)]
            if any(n in ("ImportError", "ModuleNotFoundError", "Exception") for n in names):
                broad = True
        if broad:
            for sub in node.body:
                for inner in ast.walk(sub):
                    guarded.add(id(inner))
    return guarded


def _intra_package_refs(file_rel: str, node: ast.AST) -> list[tuple[list[str], str]]:
    """(dotted parts, kind) for every reference into the package made by one import node.

    kind is 'module' for ``import a.b`` / ``from a.b import ...`` (the module
    itself must exist) and 'name' for ``from a.b import x`` (x may be a
    submodule or a plain attribute such as a class).
    """
    refs: list[tuple[list[str], str]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            parts = alias.name.split(".")
            if parts[0] == PKG:
                refs.append((parts, "module"))
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0:
            base = node.module.split(".") if node.module else []
            if base[:1] != [PKG]:
                return refs
        else:
            # parts[:-1] is the package dir both for plain modules and __init__.py
            here = Path(file_rel).parts[:-1]
            if node.level - 1 > len(here):
                return refs
            base = list(here[: len(here) - (node.level - 1)])
            if node.module:
                base += node.module.split(".")
        refs.append((base, "module"))
        refs += [(base + [a.name], "name") for a in node.names if a.name != "*"]
    return refs


def _iter_tracked_package_files(tracked: set[str]) -> list[str]:
    return sorted(p for p in tracked if p.endswith(".py"))


def test_no_tracked_file_imports_an_untracked_module():
    """A tracked file may only import modules that are tracked too."""
    tracked = _git_tracked(PKG)
    problems = []

    for file_rel in _iter_tracked_package_files(tracked):
        source = (REPO_ROOT / file_rel).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=file_rel)
        for node in ast.walk(tree):
            for dotted, kind in _intra_package_refs(file_rel, node):
                on_disk = [c for c in _candidates(dotted) if (REPO_ROOT / c).exists()]
                for path in on_disk:
                    if path not in tracked:
                        problems.append(
                            f"{file_rel}:{node.lineno} imports '{'.'.join(dotted)}' "
                            f"but '{path}' is NOT tracked by git — commit it "
                            f"(or drop the import)."
                        )
                if kind == "module" and not on_disk:
                    missing = ".".join(dotted)
                    if NATIVE_EXT.match(missing) or id(node) in _guarded_imports(tree):
                        continue  # compiled extension / optional import
                    problems.append(
                        f"{file_rel}:{node.lineno} imports '{missing}' which does not exist."
                    )

        # String references such as importlib.import_module("vibeblade.x")
        for lineno, line in enumerate(source.splitlines(), 1):
            for match in re.finditer(r"""["'](vibeblade(?:\.[A-Za-z_]\w*)+)["']""", line):
                dotted = match.group(1).split(".")
                if len(dotted) < 2:
                    continue
                for path in [c for c in _candidates(dotted) if (REPO_ROOT / c).exists()]:
                    if path not in tracked:
                        problems.append(
                            f"{file_rel}:{lineno} references '{match.group(1)}' "
                            f"but '{path}' is NOT tracked by git — commit it."
                        )

    assert not problems, "\n".join(sorted(set(problems)))


def test_every_tracked_module_imports_in_fresh_interpreter():
    """Import the package, the CLI entry module and each tracked module in a new process."""
    tracked = _git_tracked(PKG)
    modules = [p[:-3].replace("/", ".") for p in _iter_tracked_package_files(tracked)]
    modules = [m[:-9] if m.endswith(".__init__") else m for m in modules]

    script = "\n".join(
        [
            "import importlib, sys, traceback",
            "modules = sys.argv[1:]",
            "for name in modules:",
            "    try:",
            "        importlib.import_module(name)",
            "    except BaseException as exc:  # noqa: BLE001 - report everything",
            "        missing = getattr(exc, 'name', None)",
            "        if isinstance(exc, ModuleNotFoundError) and (",
            "            (missing or '').startswith('vibeblade._vibeblade_')",
            "            or not (missing or '').startswith('vibeblade')",
            "        ):",
            "            print(f'SKIP {name}: needs {missing}')",
            "            continue",
            "        print(f'FAIL {name}: {type(exc).__name__}: {exc}')",
            "        traceback.print_exc()",
            "print('DONE')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, *modules],
        cwd=str(REPO_ROOT / "tests"),  # neutral cwd: the repo root is not on sys.path
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"probe crashed:\n{proc.stderr}\n{proc.stdout}"
    failures = [line for line in proc.stdout.splitlines() if line.startswith("FAIL ")]
    assert "DONE" in proc.stdout, proc.stdout + proc.stderr
    assert not failures, "modules failed to import:\n" + "\n".join(failures) + "\n" + proc.stderr


def test_cli_entry_point_runs():
    """The installed ``vibeblade`` console script starts (it died at import on bcf1f70)."""
    import shutil

    executable = shutil.which("vibeblade")
    if executable is None:
        pytest.skip("vibeblade console script not on PATH (package not installed)")
    proc = subprocess.run(
        [executable, "--help"], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, f"vibeblade --help failed:\n{proc.stderr}"
