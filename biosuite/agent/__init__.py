"""BioSuite Ultra agent gateway: discovery, safe invocation and MCP.

The gateway is the machine interface for external agents.  It ships no model and
no prompts: it exposes the reviewed capability catalog with exact JSON
Schemas, validates every argument locally, confines file paths to one sandbox
and reports failures with stable codes.

Public entry points::

    from biosuite.agent import Gateway, invoke_capability, search_capabilities

    biosuite mcp                 # MCP server over stdio
    python -m biosuite.agent     # same server, module form
"""
from __future__ import annotations

from .errors import AgentError
from .gateway import Gateway
from .invoker import (describe_capability, gateway_health, invoke_capability,
                      iter_descriptors, search_capabilities)

__all__ = [
    "AgentError",
    "Gateway",
    "describe_capability",
    "gateway_health",
    "invoke_capability",
    "iter_descriptors",
    "search_capabilities",
]
