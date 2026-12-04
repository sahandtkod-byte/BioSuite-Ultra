"""``python -m biosuite`` behaves like the ``biosuite`` console script.

The module entry point did not exist before v7.0.0: every ``python -m biosuite``
invocation died with ``No module named biosuite.__main__``.  These tests run the
real thing in a subprocess, because the point is the interpreter's module
resolution, not a function call.
"""
import os
import subprocess
import sys
import pathlib

import pytest

TREE = pathlib.Path(__file__).resolve().parents[1]


def run_module(*argv, stdin=None):
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [sys.executable, "-m", "biosuite", *argv],
        cwd=TREE, env=env, input=stdin, capture_output=True, text=True, timeout=180)


def test_version_is_the_package_version():
    import biosuite

    result = run_module("--version")

    assert result.returncode == 0, result.stderr
    assert biosuite.__version__ in result.stdout
    assert "Traceback" not in result.stderr


def test_a_command_runs_through_the_module():
    result = run_module("gc", "ATCGATCG")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "50.0"


def test_a_missing_argument_prints_usage_and_exits_two():
    result = run_module("gc")

    assert result.returncode == 2
    assert "Usage: biosuite gc" in result.stdout
    assert "Traceback" not in result.stderr


def test_a_sequence_is_read_from_stdin_through_the_module():
    result = run_module("gc", "-", stdin="ATCGATCG\n")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "50.0"


def test_the_module_exposes_main():
    from biosuite.__main__ import main

    assert callable(main)


@pytest.mark.parametrize("module", ["biosuite.__main__"])
def test_the_manifest_is_unchanged_by_the_new_module(module):
    import hashlib

    manifest = TREE / "biosuite" / "capabilities" / "capabilities.json"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()

    assert digest == "b5b5b9b0cef5fbc7f356aff39ac9629ebc2cf94b6ef139a31e993d5a34107e80"

def test_the_module_guard_runs_the_cli(monkeypatch):
    """``python -m biosuite`` reaches the ``__main__`` guard, not just main()."""
    import runpy

    monkeypatch.setattr(sys, "argv", ["biosuite", "--version"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("biosuite.__main__", run_name="__main__")

    assert exit_info.value.code == 0
