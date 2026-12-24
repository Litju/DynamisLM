"""List the test modules related to this branch, for quick local feedback before a push.

A module is related when the branch changes it, or when it names a changed file or imports a
changed module directly. This is a text match, not proof of coverage. Hosted ``ci`` still runs every
module and is the merge gate.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from scripts.test_shards import modules

ROOT = Path(__file__).resolve().parents[1]

TEST_ROOTS = ("tests", "projects/action/tests")
# Policy and partition contracts are cheap and apply to every change.
ALWAYS = ("test_ci_determinism.py", "test_mission_policy.py", "test_repository_policy.py")


def changed_paths(root: Path = ROOT) -> list[str]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, text=True
        ).stdout

    base = git("merge-base", "origin/main", "HEAD").strip()
    # Without rename detection a moved file also reports its old path.
    return git("diff", "--name-only", "--no-renames", "-z", base, "HEAD").split("\0")[:-1]


def _pattern(path: str) -> str:
    """Match a file name, or for a Python module also its import forms."""
    file = Path(path)
    if file.suffix != ".py":
        return rf"(?<![\w-]){re.escape(file.name)}(?![\w-])"
    module = file.parent if file.name == "__init__.py" else file.with_suffix("")
    name, package = re.escape(module.name), re.escape(module.parent.name)
    forms = [rf"(?<![\w-]){re.escape(file.name)}\b"] if file.name != "__init__.py" else []
    if package and package != "src":
        forms += [rf"\b{package}\.{name}\b", rf"\b{package} import \(?[\w\s,]*\b{name}\b"]
    if package in {"", "src"} or file.parent.as_posix() in TEST_ROOTS:
        # Pytest puts the test roots and ``src`` on the import path.
        forms.append(rf"(?m:^\s*(?:import|from) {name}\b)")
    return "|".join(forms)


def related(changed: list[str], root: Path = ROOT) -> list[str]:
    search = re.compile("|".join(sorted({_pattern(path) for path in changed})))
    selected = []
    for name in modules(root):
        path = next(p for r in TEST_ROOTS if (p := root / r / name).is_file())
        relative = path.relative_to(root).as_posix()
        if (
            name in ALWAYS
            or relative in changed
            or (changed and search.search(path.read_text(encoding="utf-8")))
        ):
            selected.append(relative)
    return selected


if __name__ == "__main__":
    print("\n".join(related(changed_paths())))
