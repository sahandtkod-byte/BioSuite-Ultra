"""Sandbox confinement: traversal, symlinks, absolute paths and size limits."""
import os
import sys
from pathlib import Path

import pytest

from biosuite.agent import sandbox
from biosuite.agent.errors import AgentError


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOSUITE_AGENT_SANDBOX", str(tmp_path))
    return tmp_path


def error_code(excinfo):
    assert excinfo.value.code == "PATH_NOT_ALLOWED"
    return excinfo.value


def test_input_path_inside_the_sandbox_resolves(root):
    target = root / "data" / "seq.fa"
    target.parent.mkdir()
    target.write_text(">x\nATCG\n", encoding="utf-8")
    resolved = sandbox.resolve_input_path("data/seq.fa", "filepath")
    assert resolved == target.resolve()


def test_parent_traversal_is_refused(root):
    with pytest.raises(AgentError) as excinfo:
        sandbox.resolve_input_path("../outside.fa", "filepath")
    error_code(excinfo)


def test_absolute_paths_are_refused(root):
    with pytest.raises(AgentError):
        sandbox.resolve_input_path("/etc/passwd", "filepath")
    with pytest.raises(AgentError):
        sandbox.resolve_input_path("C:\\Windows\\win.ini", "filepath")
    with pytest.raises(AgentError):
        sandbox.resolve_input_path("~/.ssh/id_rsa", "filepath")


def test_control_characters_are_refused(root):
    with pytest.raises(AgentError):
        sandbox.resolve_input_path("seq\x00.fa", "filepath")


def test_empty_and_non_string_paths_are_refused(root):
    with pytest.raises(AgentError):
        sandbox.resolve_input_path("", "filepath")
    with pytest.raises(AgentError):
        sandbox.resolve_input_path(123, "filepath")


def test_sandbox_root_itself_is_not_a_file(root):
    with pytest.raises(AgentError):
        sandbox.resolve_input_path(".", "filepath")


def test_missing_file_and_directory_are_refused(root):
    with pytest.raises(AgentError):
        sandbox.resolve_input_path("missing.fa", "filepath")
    (root / "sub").mkdir()
    with pytest.raises(AgentError):
        sandbox.resolve_input_path("sub", "filepath")


def test_symlink_escaping_the_sandbox_is_refused(root, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    try:
        os.symlink(outside, root / "link.txt")
    except OSError:                      # pragma: no cover - platform dependent
        pytest.skip("symlinks unavailable")
    with pytest.raises(AgentError):
        sandbox.resolve_input_path("link.txt", "filepath")


def test_oversized_input_is_refused(root, monkeypatch):
    target = root / "big.fa"
    target.write_bytes(b"A" * 10)
    monkeypatch.setattr(sandbox, "MAX_INPUT_BYTES", 5)
    with pytest.raises(AgentError) as excinfo:
        sandbox.resolve_input_path("big.fa", "filepath")
    assert "larger than" in excinfo.value.message


def test_output_paths_are_created_inside_the_sandbox(root):
    file_path = sandbox.resolve_output_path("out/report.tsv", "output_file",
                                            directory=False)
    assert file_path == (root / "out" / "report.tsv").resolve()
    assert file_path.parent.is_dir()
    directory = sandbox.resolve_output_path("db", "output_dir", directory=True)
    assert directory.is_dir()


def test_output_paths_cannot_escape(root):
    with pytest.raises(AgentError):
        sandbox.resolve_output_path("../escape.tsv", "output_file", directory=False)


def test_input_paths_support_directories(root):
    (root / "index").mkdir()
    (root / "file.fa").write_text(">x\nATCG\n", encoding="utf-8")
    resolved = sandbox.resolve_input_path("index", "index_dir", directory=True)
    assert resolved == (root / "index").resolve()
    with pytest.raises(AgentError) as excinfo:
        sandbox.resolve_input_path("file.fa", "index_dir", directory=True)
    assert "not a directory" in error_code(excinfo).message
    with pytest.raises(AgentError) as excinfo:
        sandbox.resolve_input_path("index", "filepath", directory=False)
    error_code(excinfo)


def test_input_paths_can_auto_detect_for_database_names(root):
    (root / "index").mkdir()
    (root / "db.fa").write_text(">x\nATCG\n", encoding="utf-8")
    assert sandbox.resolve_input_path(
        "index", "database", directory=None) == (root / "index").resolve()
    assert sandbox.resolve_input_path(
        "db.fa", "database", directory=None) == (root / "db.fa").resolve()
    with pytest.raises(AgentError) as excinfo:
        sandbox.resolve_input_path("missing", "database", directory=None)
    assert "does not exist" in error_code(excinfo).message


def test_output_collisions_are_structured_refusals(root):
    (root / "occupied").write_text("x", encoding="utf-8")
    with pytest.raises(AgentError) as excinfo:
        sandbox.resolve_output_path("occupied", "output_dir", directory=True)
    error_code(excinfo)
    (root / "adir").mkdir()
    with pytest.raises(AgentError) as excinfo:
        sandbox.resolve_output_path("adir", "output_file", directory=False)
    assert "names a directory" in error_code(excinfo).message
    (root / "blocked").write_text("x", encoding="utf-8")
    with pytest.raises(AgentError) as excinfo:
        sandbox.resolve_output_path("blocked/child.txt", "output_file",
                                    directory=False)
    error_code(excinfo)


def test_auto_input_mode_enforces_the_file_size_limit(root, monkeypatch):
    (root / "big.fa").write_bytes(b"x" * 64)
    monkeypatch.setattr(sandbox, "MAX_INPUT_BYTES", 32)
    with pytest.raises(AgentError) as excinfo:
        sandbox.resolve_input_path("big.fa", "database", directory=None)
    assert "larger than" in error_code(excinfo).message


def test_sandbox_root_is_created_with_owner_only_permissions(tmp_path, monkeypatch):
    target = tmp_path / "fresh"
    monkeypatch.setenv("BIOSUITE_AGENT_SANDBOX", str(target))
    created = sandbox.sandbox_root()
    assert created == target.resolve()
    if sys.platform != "win32":
        assert (created.stat().st_mode & 0o777) == 0o700
