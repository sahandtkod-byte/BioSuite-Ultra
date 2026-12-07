"""Scriptable agent commands: ``biosuite mcp``, ``tools`` and ``invoke``.

These three subcommands live outside ``COMMAND_REGISTRY`` on purpose: the
registry is the v7.0.1 human command set (22 entries, pinned by tests) and the
gateway commands take structured JSON arguments rather than positional
sequence operands.
"""
from __future__ import annotations

import json
import sys
from typing import List

from biosuite.agent.errors import AgentError
from biosuite.agent.gateway import Gateway
from biosuite.agent.invoker import describe_capability, search_capabilities

__all__ = ["AGENT_COMMANDS", "dispatch_agent_command"]

AGENT_COMMANDS = ("mcp", "tools", "invoke")


def _print_error(exc: AgentError) -> int:
    print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
    return 1


def _cmd_tools(argv: List[str]) -> int:
    if argv and argv[0] == "describe":
        if len(argv) != 2:
            print("Usage: biosuite tools describe <capability_id>", file=sys.stderr)
            return 2
        try:
            print(json.dumps(describe_capability(argv[1]), indent=2))
        except AgentError as exc:
            return _print_error(exc)
        return 0
    query = " ".join(argv)
    found = search_capabilities(query, limit=50)
    for row in found["capabilities"]:
        print(f"{row['capability_id']:<42} {row['invocation']:<12} "
              f"{row['safety_class']:<16} {row['title']}")
    print(f"\n{found['total_matches']} match(es); {found['returned']} shown.",
          file=sys.stderr)
    return 0


def _cmd_invoke(argv: List[str]) -> int:
    if not argv:
        print('Usage: biosuite invoke <capability_id> '
              '[\'{"argument": "value"}\' | -]', file=sys.stderr)
        return 2
    arguments = {}
    if len(argv) > 1:
        raw = sys.stdin.read() if argv[1] == "-" else argv[1]
        try:
            arguments = json.loads(raw)
        except json.JSONDecodeError as exc:
            print(f"Error: arguments are not valid JSON: {exc}", file=sys.stderr)
            return 2
        if not isinstance(arguments, dict):
            print("Error: arguments must be a JSON object", file=sys.stderr)
            return 2
    try:
        outcome = Gateway().invoke(argv[0], arguments)
    except AgentError as exc:
        return _print_error(exc)
    print(json.dumps(outcome, indent=2))
    return 0


def _cmd_mcp(_argv: List[str]) -> int:
    from biosuite.agent.mcp_server import main as mcp_main

    return mcp_main([])


def dispatch_agent_command(command: str, argv: List[str]) -> int:
    """Run one gateway subcommand and return a process exit code."""
    handlers = {"mcp": _cmd_mcp, "tools": _cmd_tools, "invoke": _cmd_invoke}
    return handlers[command](list(argv))
