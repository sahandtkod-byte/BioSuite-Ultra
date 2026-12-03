"""Every fenced ``python`` block in README.md runs as written.

The README is the first thing a new user executes.  Two of its blocks used to
reference a file or a variable that existed only on the reader's machine
(``counts.csv``, ``plasmid_sequence``), so copy-paste failed.  Each block is now
self-contained and executed here in a subprocess, in a scratch directory, with a
non-interactive matplotlib backend.
"""
import os
import pathlib
import re
import subprocess
import sys

import pytest

README = pathlib.Path(__file__).resolve().parents[1] / "README.md"
BLOCK = re.compile(r"```python\n(.*?)```", re.S)

BLOCKS = BLOCK.findall(README.read_text(encoding="utf-8"))


def test_the_readme_has_python_blocks():
    assert len(BLOCKS) >= 5


@pytest.mark.parametrize("index", range(len(BLOCKS)))
def test_readme_python_block_executes(index, tmp_path):
    source = BLOCKS[index]
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180)

    assert result.returncode == 0, f"block {index} failed:\n{source}\n{result.stderr}"
    assert "Traceback" not in result.stderr


def test_no_block_depends_on_a_local_file():
    for index, source in enumerate(BLOCKS):
        assert "read_csv(" not in source or "pd.DataFrame" in source, (
            f"README block {index} reads a file the reader does not have")
