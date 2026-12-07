"""``python -m biosuite.mcp`` serves the agent gateway over MCP stdio.

This module is a thin alias so both spellings work:

    python -m biosuite.mcp
    python -m biosuite.agent
    biosuite mcp

stdout carries JSON-RPC messages only; diagnostics go to stderr.
"""
from __future__ import annotations

import sys

from biosuite.agent.mcp_server import main

__all__ = ["main"]

if __name__ == "__main__":
    sys.exit(main())
