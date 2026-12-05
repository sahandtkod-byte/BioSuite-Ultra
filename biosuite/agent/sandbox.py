"""Filesystem confinement for agent-invoked capabilities (stdlib only).

An agent may pass a *relative* path inside one sandbox directory.  Absolute
paths, ``..`` traversal, symlinks that escape the root, control characters and
oversized inputs are refused with ``PATH_NOT_ALLOWED`` before any core code
runs.  Nothing here uses a shell, ``eval`` or string interpolation.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from .errors import AgentError

__all__ = ["DEFAULT_MAX_INPUT_BYTES", "MAX_INPUT_BYTES", "resolve_input_path",
           "resolve_output_path", "sandbox_root"]

DEFAULT_MAX_INPUT_BYTES = 50 * 1024 * 1024
MAX_INPUT_BYTES = int(os.environ.get("BIOSUITE_AGENT_MAX_INPUT_BYTES",
                                     DEFAULT_MAX_INPUT_BYTES))
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_DRIVE = re.compile(r"\A[A-Za-z]:")


def sandbox_root() -> Path:
    """Return the sandbox directory, creating it with 0700 permissions."""
    root = Path(os.environ.get("BIOSUITE_AGENT_SANDBOX",
                               Path.cwd() / ".biosuite" / "agent-sandbox"))
    root = root.expanduser()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return root.resolve()


def _refuse(parameter: str, reason: str) -> AgentError:
    return AgentError(
        "PATH_NOT_ALLOWED",
        f"path argument {parameter!r} is refused: {reason}",
        {"parameter": parameter},
    )


def _candidate(value: str, parameter: str) -> Path:
    if not isinstance(value, str):
        raise _refuse(parameter, "expected a string path")
    if not value or not value.strip():
        raise _refuse(parameter, "empty path")
    if _CONTROL.search(value):
        raise _refuse(parameter, "control characters are not allowed")
    if _DRIVE.match(value) or value.startswith("\\\\"):
        raise _refuse(parameter, "absolute paths are not allowed")
    if value.startswith(("/", "\\", "~")):
        raise _refuse(parameter, "absolute paths are not allowed")
    return Path(value)


def _confined(value: str, parameter: str, root: Optional[Path]) -> Path:
    base = (root or sandbox_root()).resolve()
    candidate = _candidate(value, parameter)
    resolved = (base / candidate).resolve()
    try:
        resolved.relative_to(base)
    except ValueError:
        raise _refuse(parameter, "path escapes the sandbox") from None
    if resolved == base:
        raise _refuse(parameter, "path must name an entry inside the sandbox")
    return resolved


def resolve_input_path(value: str, parameter: str,
                       root: Optional[Path] = None,
                       directory: Optional[bool] = False) -> Path:
    """Resolve a caller-supplied input path inside the sandbox.

    The target must already exist and be confined.  ``directory=True`` requires
    a directory, ``False`` a regular file within ``MAX_INPUT_BYTES``, and
    ``None`` accepts either (used for engine database names that are path-like).
    """
    resolved = _confined(value, parameter, root)
    if directory is None:
        if not resolved.exists():
            raise _refuse(parameter, "path does not exist in the sandbox")
        if resolved.is_file() and resolved.stat().st_size > MAX_INPUT_BYTES:
            raise _refuse(parameter, f"file larger than {MAX_INPUT_BYTES} bytes")
        return resolved
    if not resolved.exists():
        raise _refuse(parameter, "file does not exist in the sandbox")
    if directory:
        if not resolved.is_dir():
            raise _refuse(parameter, "not a directory")
        return resolved
    if not resolved.is_file():
        raise _refuse(parameter, "not a regular file")
    if resolved.stat().st_size > MAX_INPUT_BYTES:
        raise _refuse(parameter, f"file larger than {MAX_INPUT_BYTES} bytes")
    return resolved


def resolve_output_path(value: str, parameter: str, *, directory: bool,
                        root: Optional[Path] = None) -> Path:
    """Resolve a caller-supplied output path inside the sandbox.

    Parent directories inside the sandbox are created; nothing outside it is
    ever touched.
    """
    resolved = _confined(value, parameter, root)
    if directory:
        try:
            resolved.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as exc:
            raise _refuse(parameter, "cannot create the output directory: "
                          f"{exc.strerror or exc}") from None
        return resolved
    if resolved.exists() and resolved.is_dir():
        raise _refuse(parameter, "output path names a directory")
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError as exc:
        raise _refuse(parameter, "cannot create the output directory: "
                      f"{exc.strerror or exc}") from None
    return resolved
