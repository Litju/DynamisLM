"""RES-1048: the skill source, its discovery in each worktree, and detection of stale copies."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from scripts import skills

ROOT = Path(__file__).resolve().parents[1]
NINE = {
    "authority-boundary",
    "comparability",
    "eval",
    "evidence-decision",
    "measurement-model",
    "provenance",
    "refusal-claims",
    "scientific-constitution",
    "seal",
}
FIVE = {
    "research-design",
    "supervision",
    "model-training",
    "experiment-execution",
    "research-audit",
}


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A synthetic worktree with two skills and the tracked pointer."""
    return make(tmp_path / "one")


def make(root: Path, body: str = "Body.") -> Path:
    rows = []
    for name in ("dynamislm-alpha", "dynamislm-beta"):
        (root / "skills" / name).mkdir(parents=True)
        (root / "skills" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: SYNTHETIC skill. Use it only in tests, "
            f"and never for any real project work at all.\n---\n\n# T\n\n{body}\n\n"
            + "\n\n".join(skills.SECTIONS)
            + "\n"
        )
        rows.append(f"| x | `{name}` |")
    (root / "skills/README.md").write_text("\n".join(rows) + "\n")
    (root / ".agents").mkdir()
    shutil.copy(ROOT / skills.POINTER, root / skills.POINTER)
    return root


def states(root: Path, home: Path) -> dict[str, str]:
    return {f.where.split(" ->")[0]: f.state for f in skills.doctor(root, home)}


def test_the_project_has_its_fourteen_valid_skills() -> None:
    assert set(skills.names(ROOT)) == {f"dynamislm-{n}" for n in NINE | FIVE}
    assert skills.check(ROOT) == []


def test_no_skill_or_contract_cites_retired_authority_as_current() -> None:
    texts = [p.read_text() for p in (ROOT / "skills").rglob("*.md")]
    texts.append((ROOT / "AGENTS.md").read_text())
    for text in texts:
        assert not skills.RETIRED.search(text)
        assert not re.search(r"\]\([^)]*(?:CONSTITUTION_V1|P1_EXECUTION_CONTRACT)\.md\)", text)
    for target in re.findall(r"\]\((?!https?:)([^)#]+)\)", texts[-1]):
        assert (ROOT / target).exists(), target


def test_the_tracked_pointer_and_no_installed_copy_is_in_git() -> None:
    assert json.loads((ROOT / skills.POINTER).read_text()) == {"entries": [{"path": "skills"}]}
    for folder in skills.LINKED.values():
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", f"{folder}/dynamislm-eval"], cwd=ROOT, check=False
        )
        assert ignored.returncode == 0, folder


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("Body.", "Do not train in P1A.", "retired project phase"),
        ("Body.", "[x](../../docs/GONE.md)", "dead link"),
        ("Body.", "Run tests/test_gone.py now", "does not exist"),
        ("Body.", "uv run python -m projects.gone", "module projects.gone"),
        ("name: dynamislm-alpha", "name: other", "frontmatter name"),
        ("Use it only in tests", "It is for tests", "say when to use"),
        ("## If it fails", "", "lacks '## If it fails'"),
    ],
)
def test_check_finds_an_instruction_that_cannot_be_followed(
    tree: Path, old: str, new: str, problem: str
) -> None:
    assert skills.check(tree) == []
    path = tree / "skills/dynamislm-alpha/SKILL.md"
    path.write_text(path.read_text().replace(old, new))
    (found,) = skills.check(tree)
    assert found.startswith("dynamislm-alpha") and problem in found


def test_an_unlisted_skill_is_reported(tree: Path) -> None:
    (tree / "skills/README.md").write_text("| x | `dynamislm-alpha` |\n")
    assert "dynamislm-beta" in skills.check(tree)[0]


def test_links_follow_the_source_and_belong_to_their_own_worktree(
    tree: Path, tmp_path: Path
) -> None:
    home = tmp_path / "home"
    assert states(tree, home)[".claude/skills"] == "NOT_INSTALLED"
    assert skills.install(tree) == 4 and skills.install(tree) == 0
    entry = tree / ".claude/skills/dynamislm-alpha"
    assert entry.is_symlink() and not entry.readlink().is_absolute()
    assert set(states(tree, home).values()) == {"OK"}
    # An edit to the source is live at once, so a link cannot be stale.
    (tree / "skills/dynamislm-alpha/SKILL.md").write_text("changed")
    assert (entry / "SKILL.md").read_text() == "changed"

    # A link into another branch's worktree would load that branch's text.
    other = make(tmp_path / "two", body="Another branch.")
    skills.install(other)
    foreign = other / ".codex/skills/dynamislm-alpha"
    foreign.unlink()
    foreign.symlink_to(tree / "skills/dynamislm-alpha")
    assert states(other, home)[".codex/skills/dynamislm-alpha"] == "FOREIGN_LINK"
    assert skills.install(other) == 1
    assert "Another branch." in (foreign / "SKILL.md").read_text()

    # A deleted skill leaves a broken link that install does not hide.
    shutil.rmtree(tree / "skills/dynamislm-beta")
    assert states(tree, home)[".claude/skills/dynamislm-beta"] == "RETIRED"


def test_a_stale_copy_is_detected_and_refreshed_and_an_edited_one_is_kept(
    tree: Path, tmp_path: Path
) -> None:
    home = tmp_path / "home"
    assert skills.install(tree, ["codex"], copy=True) == 2
    assert skills.install(tree, ["codex"], copy=True) == 0
    where = ".codex/skills/dynamislm-alpha"
    source = tree / "skills/dynamislm-alpha/SKILL.md"
    source.write_text(source.read_text() + "New rule.\n")
    assert states(tree, home)[where] == "STALE_COPY"
    assert skills.main(["doctor"], tree) == 1
    assert skills.install(tree, ["codex"], copy=True) == 1
    assert states(tree, home)[where] == "OK"

    copy = tree / where / "SKILL.md"
    copy.write_text("local edit")
    assert states(tree, home)[where] == "MODIFIED_COPY"
    for use_copy in (True, False):
        with pytest.raises(skills.SkillError, match="left alone"):
            skills.install(tree, ["codex"], copy=use_copy)
    assert copy.read_text() == "local edit"


def test_install_never_replaces_foreign_content_or_leaves_the_worktree(
    tree: Path, tmp_path: Path
) -> None:
    unrelated = tree / ".claude/skills/my-own/SKILL.md"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("mine")
    skills.install(tree, ["claude"])
    assert unrelated.read_text() == "mine"

    clash = tree / ".codex/skills/dynamislm-beta"
    clash.mkdir(parents=True)
    (clash / "SKILL.md").write_text("made by hand")
    with pytest.raises(skills.SkillError, match="not made by install"):
        skills.install(tree, ["codex"])
    # It refuses before it changes anything.
    assert [p.name for p in clash.parent.iterdir()] == ["dynamislm-beta"]

    outside = tmp_path / "global"
    outside.mkdir()
    linked = make(tmp_path / "three")
    (linked / ".claude").symlink_to(outside, target_is_directory=True)
    with pytest.raises(skills.SkillError, match="only inside this worktree"):
        skills.install(linked, ["claude"])
    assert list(outside.iterdir()) == []


def test_a_linked_manifest_cannot_redirect_a_write(tree: Path, tmp_path: Path) -> None:
    skills.install(tree, ["codex"], copy=True)
    outside = tmp_path / "outside.json"
    outside.write_text("keep")
    manifest = tree / ".codex/skills" / skills.MANIFEST
    manifest.unlink()
    manifest.symlink_to(outside)
    with pytest.raises(skills.SkillError, match="is a link"):
        skills.install(tree, ["codex"], copy=True)
    assert outside.read_text() == "keep"


def test_doctor_reports_global_shadows_without_touching_them(tree: Path, tmp_path: Path) -> None:
    home = tmp_path / "home"
    old = home / ".codex/skills/dynamislm-alpha"
    old.mkdir(parents=True)
    (old / "SKILL.md").write_text("old rules")
    shutil.copytree(tree / "skills/dynamislm-beta", home / ".agents/skills/dynamislm-beta")
    before = sorted(p.stat().st_mtime_ns for p in tmp_path.rglob("*"))
    found = states(tree, home)
    assert found["~/.codex/skills/dynamislm-alpha"] == "SHADOW_STALE"
    assert found["~/.agents/skills/dynamislm-beta"] == "SHADOW_CURRENT"
    assert sorted(p.stat().st_mtime_ns for p in tmp_path.rglob("*")) == before
    (tree / skills.POINTER).write_text('{"entries": [{"path": "elsewhere"}]}')
    assert states(tree, home)[skills.POINTER] == "BAD_POINTER"


def test_the_loader_prints_one_skill(capsys: pytest.CaptureFixture[str]) -> None:
    assert skills.main(["show", "dynamislm-eval"]) == 0
    assert "# Evaluation" in capsys.readouterr().out
    assert skills.main(["show", "dynamislm-nothing"]) == 2
