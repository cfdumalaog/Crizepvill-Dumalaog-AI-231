from pathlib import Path

import pytest

from voice_codex.workspace import WorkspaceScope


def test_workspace_scope_lists_reads_and_rejects_escape(tmp_path: Path) -> None:
    project = tmp_path / "project"
    source = project / "src"
    source.mkdir(parents=True)
    (source / "main.py").write_text("print('hello')\n", encoding="utf-8")
    (project / "secrets.txt").write_text("do not show", encoding="utf-8")

    scope = WorkspaceScope(project)
    snapshot = scope.snapshot()

    assert snapshot["active_path"] == "."
    assert any(item["path"] == "src" for item in snapshot["entries"])
    assert all(item["name"] != "secrets.txt" for item in snapshot["entries"])
    assert scope.read_text("src/main.py")["content"] == "print('hello')\n"

    with pytest.raises(ValueError, match="inside the project folder"):
        scope.resolve_inside_base("..")
    with pytest.raises(ValueError, match="protected"):
        scope.read_text("secrets.txt")


def test_workspace_scope_can_select_a_child_folder(tmp_path: Path) -> None:
    project = tmp_path / "project"
    child = project / "research"
    child.mkdir(parents=True)

    scope = WorkspaceScope(project)
    selected = scope.set_root("research")

    assert selected["active_path"] == "research"
    assert selected["active_root"] == str(child.resolve())
