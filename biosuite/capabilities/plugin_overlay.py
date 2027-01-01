"""Agent descriptors for capabilities registered by the headless plugin registry.

The reviewed static catalog (341 entries, pinned manifest hash) stays the
contract for ``build_manifest()``, ``/api/v1/capabilities`` and the packaged
agent sidecar.  Plugin capabilities -- including the built-in offline ML
plugin -- are exposed to the agent layer as an additive overlay: discovery,
``describe_capability`` and ``invoke_capability`` see them, while every static
count and hash stays unchanged.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

__all__ = [
    "PLUGIN_SAFETY_MAP",
    "invoke_plugin_capability",
    "plugin_capability_count",
    "plugin_descriptor",
    "plugin_descriptors",
    "plugin_ids",
]

PLUGIN_SAFETY_MAP = {
    "read_only": "read_only",
    "file_output": "file_output",
    "network": "network_optional",
    "unsafe": "unsafe",
}
_TIMEOUT_SECONDS = 30
_MAX_RESULT_BYTES = 1_048_576
_ERROR_CODES = {
    "CAPABILITY_NOT_FOUND": "UNKNOWN_CAPABILITY",
    "INVALID_ARGUMENTS": "INVALID_ARGUMENTS",
    "MANIFEST_INVALID": "INVALID_ARGUMENTS",
    "CAPABILITY_FAILED": "EXECUTION_ERROR",
    "CAPABILITY_CRASHED": "EXECUTION_ERROR",
    "CAPABILITY_TIMEOUT": "TIMEOUT",
    "PLUGIN_LOAD_FAILED": "EXECUTION_ERROR",
}


def _registry():
    from ..plugins import get_plugin_registry
    return get_plugin_registry()


def _to_agent_descriptor(descriptor, plugin_row: Dict[str, Any]) -> Dict[str, Any]:
    schema = descriptor.input_schema or {}
    required = schema.get("required", [])
    return {
        "capability_id": descriptor.id,
        "title": descriptor.title,
        "summary": descriptor.summary,
        "module": f"plugin/{descriptor.plugin}",
        "function": descriptor.local_id,
        "safety_class": PLUGIN_SAFETY_MAP[descriptor.safety_class],
        "invocation": "sync",
        "input_schema": descriptor.input_schema,
        "output_schema": descriptor.output_schema,
        "requires_tools": [],
        "requires_packages": list(plugin_row["dependencies"]),
        "timeout_seconds": _TIMEOUT_SECONDS,
        "max_result_bytes": _MAX_RESULT_BYTES,
        "engine_gate": False,
        "path_parameters": [],
        "path_modes": {},
        "required_inputs": list(required) if isinstance(required, list) else [],
        "omitted_parameters": [],
        "uses_network": bool(plugin_row["permissions"].get("network", False)),
        "fallback": None,
        "unsupported_reason": None,
        "examples": [],
        "plugin": descriptor.plugin,
        "plugin_version": descriptor.plugin_version,
    }


def plugin_descriptors() -> List[dict]:
    """Return one agent-shaped descriptor per registered plugin capability."""
    registry = _registry()
    rows = {row["name"]: row for row in registry.list_plugins()}
    return [_to_agent_descriptor(descriptor, rows[descriptor.plugin])
            for descriptor in registry.list_capabilities()]


def plugin_ids() -> List[str]:
    """Return the capability ids contributed by plugins, sorted by id."""
    return [row["capability_id"] for row in plugin_descriptors()]


def plugin_capability_count() -> int:
    """Number of capabilities contributed by plugins."""
    return len(plugin_descriptors())


def plugin_descriptor(capability_id: str) -> dict:
    """Return one plugin descriptor or raise ``KeyError``."""
    for row in plugin_descriptors():
        if row["capability_id"] == capability_id:
            return row
    raise KeyError(capability_id)


def _agent_error(code: str, message: str, details: Any = None):
    from ..agent.errors import AgentError
    return AgentError(code, message, details)


def invoke_plugin_capability(capability_id: str,
                             arguments: Optional[Dict[str, Any]] = None,
                             *, timeout: Optional[float] = None) -> Dict[str, Any]:
    """Run one plugin capability with the same outcome shape as the catalog path."""
    try:
        descriptor = plugin_descriptor(capability_id)
    except KeyError:
        raise _agent_error(
            "UNKNOWN_CAPABILITY",
            f"no capability is catalogued as {capability_id!r}",
            {"capability_id": capability_id}) from None
    if timeout is not None and (
            not isinstance(timeout, (int, float)) or isinstance(timeout, bool)
            or timeout <= 0):
        raise _agent_error("INVALID_ARGUMENTS", "timeout must be a positive number")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise _agent_error("INVALID_ARGUMENTS", "arguments must be an object")
    from ..plugins import PluginError
    started = time.monotonic()
    try:
        result = _registry().invoke(capability_id, arguments)
    except PluginError as exc:
        code = _ERROR_CODES.get(exc.code, "EXECUTION_ERROR")
        raise _agent_error(code, exc.message, exc.details) from exc
    try:
        encoded = json.dumps(result, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise _agent_error(
            "RESULT_NOT_SERIALIZABLE",
            f"capability {capability_id!r} returned a non-JSON result: {exc}") from exc
    limit = descriptor["max_result_bytes"]
    if len(encoded) > limit:
        raise _agent_error(
            "RESULT_TOO_LARGE", f"result exceeds {limit} bytes",
            {"bytes": len(encoded), "limit": limit})
    return {
        "capability_id": capability_id,
        "result": result,
        "lossless": True,
        "safety_class": descriptor["safety_class"],
        "engine": "plugin",
        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 3),
    }
