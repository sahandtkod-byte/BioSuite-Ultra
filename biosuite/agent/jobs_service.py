"""Job executor wiring for the local MCP/CLI gateway (stdlib only here)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

__all__ = ["open_job_executor"]


def open_job_executor(root: Optional[Path] = None):
    """Open the agent job store, or return ``None`` when this data dir is busy.

    The MCP server keeps its own SQLite file so it never competes with a
    running API server for the same lease.  A second MCP server on the same
    data directory cannot own the store; job tools then answer with a
    structured ``JOB_NOT_FOUND`` "no job service configured" error instead of
    crashing the server.

    A base install (``pip install biosuite-ultra`` without the ``[api]`` extra)
    has no FastAPI stack.  Importing the executor package then raises
    ``SystemExit`` from the API dependency guard; catch it here so discovery
    and synchronous calls keep working and the job tools refuse cleanly.
    """
    try:
        from ..api.job_executor import JobExecutor
    except (ImportError, SystemExit) as exc:
        print(f"biosuite mcp: job service unavailable ({exc}); "
              "job_* tools will refuse", file=sys.stderr)
        return None

    base = (root or Path(os.environ.get("BIOSUITE_DATA_DIR", "."))).resolve()
    path = base / ".biosuite-jobs" / "mcp-jobs.sqlite3"
    try:
        return JobExecutor(path)
    except (OSError, RuntimeError) as exc:
        print(f"biosuite mcp: job service unavailable ({exc}); "
              "job_* tools will refuse", file=sys.stderr)
        return None
