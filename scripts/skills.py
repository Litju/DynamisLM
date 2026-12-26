"""Check the project skills and make them visible to agent clients in this worktree.

check     validate the canonical files in skills/
list      print each skill, its digest and when to use it
show      print one skill, for a client without skill discovery
doctor    report missing, stale, broken or foreign copies; changes nothing
install   link skills/ into .claude/skills and .codex/skills of this worktree

``skills/`` is the only source. Installed entries are ignored by Git, and nothing outside the
worktree is ever written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "dynamislm-"
# Clients that need an entry per skill in their own directory.
LINKED = {"claude": ".claude/skills", "codex": ".codex/skills"}
# Clients that follow one tracked pointer to skills/.
POINTER = ".agents/skills.json"
MANIFEST = ".dynamislm-copies.json"
# Places outside the worktree where an old copy could shadow the project's skill. Read only.
GLOBAL = (
    ".claude/skills",
    ".codex/skills",
    ".agents/skills",
    ".gemini/skills",
    ".gemini/config/skills",
)
SECTIONS = ("## Authority", "## Procedure", "## Verify", "## If it fails", "## Example")
RETIRED = re.compile(
    r"\bin P1A\b|\bbootstrap (?:unit|host)\b|prohibited until RES-71|Luna/Codex", re.IGNORECASE
)
PASSING = frozenset({"OK", "NOT_INSTALLED"})


class SkillError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Finding:
    state: str
    where: str
    action: str


def digest(directory: Path) -> str:
    total = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raw = b"link " + os.readlink(path).encode()
        elif path.is_file():
            raw = path.read_bytes()
        else:
            continue
        total.update(path.relative_to(directory).as_posix().encode() + b"\0")
        total.update(hashlib.sha256(raw).digest())
    return total.hexdigest()


def names(root: Path) -> list[str]:
    return sorted(p.parent.name for p in (root / "skills").glob("*/SKILL.md"))


def frontmatter(text: str) -> dict[str, str]:
    match = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    if not match:
        raise SkillError("no frontmatter")
    return dict(line.split(": ", 1) for line in match[1].splitlines() if ": " in line)


def _module_exists(module: str, root: Path) -> bool:
    path = root.joinpath(*module.split("."))
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def check(root: Path = ROOT) -> list[str]:
    """Problems in the canonical files. An instruction that cannot be followed is a problem."""
    found = []
    readme = (root / "skills/README.md").read_text(encoding="utf-8")
    listed = re.findall(rf"^\|[^|]+\| `({PREFIX}[a-z-]+)` \|$", readme, re.MULTILINE)
    if sorted(listed) != names(root):
        found.append(f"README table differs from skills/: {sorted(set(listed) ^ set(names(root)))}")
    for name in names(root):
        path = root / "skills" / name / "SKILL.md"
        text = path.read_text(encoding="utf-8")
        try:
            head = frontmatter(text)
        except SkillError as error:
            found.append(f"{name}: {error}")
            continue
        if head.get("name") != name:
            found.append(f"{name}: frontmatter name is {head.get('name')!r}")
        description = head.get("description", "")
        if "Use " not in description or not 80 <= len(description) <= 500:
            found.append(f"{name}: the description must say when to use the skill, in 80-500 chars")
        found += [f"{name}: lacks {s!r}" for s in SECTIONS if s not in text and s != "## Authority"]
        if "## Authority" not in text:
            found.append(f"{name}: lacks '## Authority'")
        if RETIRED.search(text):
            found.append(f"{name}: refers to a retired project phase")
        for target in re.findall(r"\]\((?!https?:)([^)#]+)", text):
            if not (path.parent / target).resolve().exists():
                found.append(f"{name}: dead link {target}")
        for target in re.findall(
            r"(?<![\w/.])((?:tests|scripts|projects|src|docs|\.repo-policy)/[\w./-]*\w)", text
        ):
            if not (root / target).exists():
                found.append(f"{name}: {target} does not exist")
        for module in re.findall(r"python -m ([\w.]+)", text):
            if not _module_exists(module, root):
                found.append(f"{name}: module {module} does not exist")
        for module in re.findall(r"\b(projects\.[a-z]\w*\.[a-z]\w*)", text):
            if not _module_exists(module, root):
                found.append(f"{name}: module {module} does not exist")
    return found


def _manifest(folder: Path) -> dict[str, str]:
    try:
        copies = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return copies if isinstance(copies, dict) else {}


def _state(entry: Path, name: str, root: Path) -> Finding:
    where = entry.relative_to(root).as_posix()
    source = root / "skills" / name
    if entry.is_symlink():
        if not entry.exists():
            return Finding("BROKEN_LINK", where, "run install")
        if entry.resolve() != source.resolve():
            return Finding("FOREIGN_LINK", f"{where} -> {entry.resolve()}", "run install")
        return Finding("OK", where, "")
    if not entry.exists():
        return Finding("MISSING", where, "run install")
    recorded = _manifest(entry.parent).get(name)
    current = digest(entry) if entry.is_dir() else ""
    if current == digest(source):
        return Finding("OK", where, "")
    if recorded == current:
        return Finding("STALE_COPY", where, "run install --copy")
    return Finding("MODIFIED_COPY", where, "move your edits to skills/, then remove this copy")


def doctor(root: Path = ROOT, home: Path | None = None) -> list[Finding]:
    """Everything that decides which skill text a client would load here. Reads only."""
    home = home or Path.home()
    current = names(root)
    found = []
    try:
        entries = json.loads((root / POINTER).read_text(encoding="utf-8"))["entries"]
        pointed = [e["path"] for e in entries] == ["skills"]
    except (OSError, ValueError, KeyError, TypeError):
        pointed = False
    found.append(
        Finding("OK", POINTER, "")
        if pointed
        else Finding("BAD_POINTER", POINTER, "restore it from Git")
    )
    for relative in LINKED.values():
        folder = root / relative
        present = sorted(p.name for p in folder.glob(f"{PREFIX}*")) if folder.is_dir() else []
        if not present:
            found.append(Finding("NOT_INSTALLED", relative, "run install"))
            continue
        found += [_state(folder / name, name, root) for name in current]
        found += [
            Finding("RETIRED", f"{relative}/{name}", "remove it; skills/ has no such skill")
            for name in present
            if name not in current
        ]
    # A second set in .agents/skills would win over the pointer.
    shadows = [(root / ".agents/skills", ".agents/skills")]
    shadows += [(home / relative, f"~/{relative}") for relative in GLOBAL]
    for folder, label in shadows:
        for entry in sorted(folder.glob(f"{PREFIX}*")) if folder.is_dir() else []:
            source = root / "skills" / entry.name
            same = source.is_dir() and entry.is_dir() and digest(entry) == digest(source)
            found.append(
                Finding(
                    "SHADOW_CURRENT" if same else "SHADOW_STALE",
                    f"{label}/{entry.name}",
                    "remove it by hand if you no longer need it; the project's copy is in skills/",
                )
            )
    return found


def _ours(entry: Path, name: str) -> bool:
    """Whether install created this entry: a link to a skill of this name, or an unedited copy."""
    if entry.is_symlink():
        target = Path(os.readlink(entry))
        return target.parts[-2:] == ("skills", name)
    return entry.is_dir() and _manifest(entry.parent).get(name) == digest(entry)


def install(root: Path = ROOT, clients: list[str] | None = None, *, copy: bool = False) -> int:
    """Create or refresh this worktree's entries. Refuses before changing anything."""
    folders = [root / LINKED[client] for client in (clients or sorted(LINKED))]
    current = names(root)
    for folder in folders:
        probe = folder
        while probe != root:
            if probe.is_symlink():
                raise SkillError(f"{probe} is a link; install writes only inside this worktree")
            probe = probe.parent
        if (folder / MANIFEST).is_symlink():
            raise SkillError(f"{folder / MANIFEST} is a link; install writes only here")
        for name in current:
            entry = folder / name
            if (entry.is_symlink() or entry.exists()) and not _ours(entry, name):
                raise SkillError(f"{entry.relative_to(root)} was not made by install; left alone")
    changed = 0
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        copies = _manifest(folder)
        for name in current:
            entry, source = folder / name, root / "skills" / name
            wanted = entry.is_symlink() != copy and _state(entry, name, root).state == "OK"
            if wanted:
                continue
            if entry.is_symlink():
                entry.unlink()
            elif entry.exists():
                shutil.rmtree(entry)  # An unedited copy that install made.
            copies.pop(name, None)
            if copy:
                shutil.copytree(source, entry)
                copies[name] = digest(entry)
            else:
                entry.symlink_to(os.path.relpath(source, folder), target_is_directory=True)
            changed += 1
        if copies:
            (folder / MANIFEST).write_text(json.dumps(copies, indent=1, sort_keys=True) + "\n")
        else:
            (folder / MANIFEST).unlink(missing_ok=True)
    return changed


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "list", "doctor"):
        commands.add_parser(name)
    commands.add_parser("show").add_argument("name")
    setup = commands.add_parser("install")
    setup.add_argument("--client", action="append", choices=sorted(LINKED))
    setup.add_argument("--copy", action="store_true", help="copy where links are not possible")
    args = parser.parse_args(argv)
    if args.command == "show":
        if args.name not in names(root):
            print(f"unknown skill {args.name}; try list", file=sys.stderr)
            return 2
        print((root / "skills" / args.name / "SKILL.md").read_text(encoding="utf-8"))
        return 0
    if args.command == "list":
        for name in names(root):
            path = root / "skills" / name
            head = frontmatter((path / "SKILL.md").read_text(encoding="utf-8"))
            print(f"{name}  {digest(path)[:12]}\n    {head['description']}")
        return 0
    if args.command == "install":
        try:
            changed = install(root, args.client, copy=args.copy)
        except SkillError as error:
            print(f"SKILLS=REFUSED {error}", file=sys.stderr)
            return 2
        print(f"SKILLS=INSTALLED changed={changed}")
        return 0
    if args.command == "check":
        problems = check(root)
        print("\n".join(problems) if problems else f"SKILLS=PASS count={len(names(root))}")
        return 1 if problems else 0
    findings = doctor(root)
    for finding in findings:
        print(
            f"{finding.state:14} {finding.where}" + (f"  ({finding.action})" * bool(finding.action))
        )
    return 0 if all(f.state in PASSING for f in findings) else 1


if __name__ == "__main__":
    raise SystemExit(main())
