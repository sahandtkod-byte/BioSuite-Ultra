"""Safe, schema-validated invocation of catalogued capabilities (stdlib only).

This module is the single execution path shared by the MCP server, the REST
gateway and the agent job executor.  It never imports ``biosuite.core`` until
every check has passed, never builds a shell command, and never retries a call
on the caller's behalf (a science call is not assumed idempotent).
"""
from __future__ import annotations

import importlib
import inspect
import json
import os
import re
import shutil
import threading
import time
import typing
from typing import Any, Dict, List, Optional, Tuple

from biosuite import __version__ as BIOSUITE_VERSION
from biosuite.capabilities import agent_schemas, plugin_overlay
from biosuite.capabilities.catalog import CATALOG_VERSION

from .codec import (HANDLE_KEY, HandleStore, OpaqueObject, decode, encode,
                    type_name)
from .errors import AgentError, argument_errors
from .sandbox import resolve_input_path, resolve_output_path, sandbox_root
from .validation import SchemaError, validate

__all__ = [
    "MAX_ARGUMENT_BYTES", "MAX_SEARCH_LIMIT", "NETWORK_ENV",
    "describe_capability", "gateway_health", "invoke_capability",
    "iter_descriptors", "project_json", "search_capabilities",
    "validate_job_submission",
]

MAX_ARGUMENT_BYTES = 1024 * 1024
MAX_SEARCH_LIMIT = 50
NETWORK_ENV = "BIOSUITE_AGENT_ALLOW_NETWORK"

JsonValue = Any


def _looks_like_path(value: str) -> bool:
    """True when a conditional parameter names a path rather than a bare name."""
    return ("/" in value or "\\" in value or value.startswith(".")
            or value.startswith("~")
            or re.match(r"[A-Za-z]:", value) is not None)

#: Live result objects handed between calls in this process.  Handles are
#: random ids; the store is bounded so a long-lived server cannot leak memory.
HANDLES = HandleStore(32)


def _decode_arguments(function, prepared: Dict[str, Any]) -> Dict[str, Any]:
    """Decode JSON arguments into the annotated Python values the core wants."""
    try:
        hints = typing.get_type_hints(function)
    except (NameError, TypeError):
        hints = {}
    decoded: Dict[str, Any] = {}
    for name, value in prepared.items():
        annotation = hints.get(name, inspect.Parameter.empty)
        try:
            decoded[name] = decode(value, annotation, HANDLES)
        except KeyError as exc:
            raise AgentError(
                "HANDLE_NOT_FOUND",
                f"no live object is stored for handle {exc.args[0]!r}",
                {"parameter": name}) from None
        except TypeError as exc:
            raise AgentError("INVALID_ARGUMENTS",
                             f"argument {name!r}: {exc}") from None
    return decoded


def _descriptor(capability_id: str) -> Dict[str, Any]:
    try:
        return agent_schemas.descriptor(capability_id)
    except KeyError:
        try:
            return plugin_overlay.plugin_descriptor(capability_id)
        except KeyError:
            raise AgentError(
                "UNKNOWN_CAPABILITY",
                f"no capability is catalogued as {capability_id!r}",
                {"capability_id": capability_id}) from None


def describe_capability(capability_id: str) -> Dict[str, Any]:
    """Return the full agent descriptor for one catalog id."""
    return _descriptor(capability_id)


def iter_descriptors() -> List[Dict[str, Any]]:
    """Return the static catalog descriptors followed by plugin descriptors."""
    return agent_schemas.descriptors() + plugin_overlay.plugin_descriptors()


def search_capabilities(query: str = "", *, limit: int = 20,
                        category: Optional[str] = None,
                        offset: int = 0) -> Dict[str, Any]:
    """Substring search over id, title, summary and module.

    Matching is case-insensitive and deterministic (catalog order, then id).
    An empty query lists the catalog from ``offset``.
    """
    if not isinstance(query, str):
        raise AgentError("INVALID_ARGUMENTS", "query must be a string")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise AgentError("INVALID_ARGUMENTS", "limit must be a positive integer")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise AgentError("INVALID_ARGUMENTS",
                         "offset must be a non-negative integer")
    limit = min(limit, MAX_SEARCH_LIMIT)
    needle = query.strip().lower()
    tokens = [token for token in re.split(r"\s+", needle) if token]
    matches: List[Dict[str, Any]] = []
    for row in iter_descriptors():
        if category and row["module"].split("/")[0].lower() != category.strip().lower():
            continue
        haystack = " ".join((row["capability_id"], row["title"], row["summary"],
                             row["module"], row["function"])).lower()
        if tokens and not all(token in haystack for token in tokens):
            continue
        matches.append({
            "capability_id": row["capability_id"],
            "title": row["title"],
            "summary": row["summary"],
            "module": row["module"],
            "safety_class": row["safety_class"],
            "invocation": row["invocation"],
        })
    page = matches[offset:offset + limit]
    return {"query": query, "category": category, "total_matches": len(matches),
            "returned": len(page), "limit": limit, "offset": offset,
            "capabilities": page}


def _jsonable(value: Any, depth: int = 0) -> JsonValue:
    """Project a core return value onto JSON; raise ``OpaqueObject``."""
    return encode(value)


def project_json(value: Any) -> JsonValue:
    """Public wrapper: JSON projection with a structured error."""
    try:
        return _jsonable(value)
    except OpaqueObject as exc:
        raise AgentError(
            "RESULT_NOT_SERIALIZABLE",
            f"result of type {type(exc.value).__name__} has no JSON form") from None


def _check_payload(arguments: Any) -> Dict[str, Any]:
    if not isinstance(arguments, dict):
        raise AgentError("INVALID_ARGUMENTS", "arguments must be a JSON object")
    try:
        encoded = json.dumps(arguments, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AgentError("INVALID_ARGUMENTS",
                         f"arguments are not JSON data: {exc}") from None
    if len(encoded) > MAX_ARGUMENT_BYTES:
        raise AgentError(
            "PAYLOAD_TOO_LARGE",
            f"arguments exceed {MAX_ARGUMENT_BYTES} bytes",
            {"bytes": len(encoded)})
    return arguments


def _missing_engines(descriptor: Dict[str, Any]) -> List[str]:
    missing = [tool for tool in descriptor["requires_tools"]
               if shutil.which(tool) is None]
    for package in descriptor["requires_packages"]:
        try:
            importlib.import_module(package)
        except ImportError:
            missing.append(package)
    return missing


def _prepare_arguments(descriptor: Dict[str, Any], arguments: Dict[str, Any],
                       root) -> Dict[str, Any]:
    prepared = dict(arguments)
    modes = descriptor.get("path_modes")
    if modes is None:
        # Older descriptors carried only the names; treat them as inputs.
        modes = {name: "input_file"
                 for name in descriptor.get("path_parameters", [])}
    for name, mode in modes.items():
        if name not in prepared:
            continue
        value = prepared[name]
        if not isinstance(value, str):
            continue
        if mode == "output_dir":
            prepared[name] = str(resolve_output_path(
                value, name, directory=True, root=root))
        elif mode == "output_file":
            prepared[name] = str(resolve_output_path(
                value, name, directory=False, root=root))
        elif mode == "input_conditional":
            if _looks_like_path(value):
                prepared[name] = str(resolve_input_path(
                    value, name, root=root, directory=None))
        elif mode == "input_dir":
            prepared[name] = str(resolve_input_path(
                value, name, root=root, directory=True))
        else:
            prepared[name] = str(resolve_input_path(value, name, root=root))
    return prepared


def _run_with_timeout(function, kwargs: Dict[str, Any],
                      timeout: float) -> Any:
    outcome: Dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = function(**kwargs)
        except BaseException as exc:
            outcome["error"] = exc

    worker = threading.Thread(target=target, name="biosuite-agent-invoke",
                              daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise AgentError(
            "TIMEOUT",
            f"capability did not finish within {timeout:g} seconds",
            {"timeout_seconds": timeout})
    error = outcome.get("error")
    if error is not None:
        message = f"{type(error).__name__}: {error}"[:500]
        raise AgentError("EXECUTION_ERROR", message,
                         {"exception": type(error).__name__})
    return outcome.get("value")


def _check_callable(descriptor: Dict[str, Any], capability_id: str) -> None:
    """Safety, network and engine gates shared by sync and job invocation."""
    if descriptor["safety_class"] == "unsafe":
        raise AgentError(
            "SAFETY_REFUSED",
            descriptor["unsupported_reason"] or "capability is classified unsafe",
            {"capability_id": capability_id, "safety_class": "unsafe"})
    if descriptor["invocation"] == "unsupported":
        raise AgentError(
            "CAPABILITY_UNSUPPORTED",
            descriptor["unsupported_reason"] or "no safe JSON invocation exists",
            {"capability_id": capability_id})
    if descriptor["uses_network"] and os.environ.get(NETWORK_ENV) != "1":
        raise AgentError(
            "NETWORK_DISABLED",
            f"this capability contacts a public database; set {NETWORK_ENV}=1 "
            "to allow it",
            {"capability_id": capability_id, "env": NETWORK_ENV})
    if descriptor["engine_gate"]:
        missing = _missing_engines(descriptor)
        if missing:
            raise AgentError(
                "ENGINE_UNAVAILABLE",
                "required local engine is not installed",
                {"capability_id": capability_id, "missing": missing,
                 "fallback": descriptor["fallback"]})


def _validate_against(descriptor: Dict[str, Any], arguments: Optional[Dict[str, Any]],
                      capability_id: str) -> Dict[str, Any]:
    payload = _check_payload(arguments if arguments is not None else {})
    try:
        violations = validate(payload, descriptor["input_schema"])
    except SchemaError as exc:
        raise AgentError("INTERNAL", f"descriptor schema is invalid: {exc}") from None
    if violations:
        raise argument_errors(violations)
    return payload


def validate_job_submission(capability_id: str,
                            arguments: Optional[Dict[str, Any]] = None
                            ) -> Dict[str, Any]:
    """Check a job submission before it is enqueued; return the arguments."""
    descriptor = _descriptor(capability_id)
    _check_callable(descriptor, capability_id)
    if descriptor["invocation"] != "sync+job":
        raise AgentError(
            "CAPABILITY_UNSUPPORTED",
            "this capability is offered as a synchronous call only",
            {"capability_id": capability_id, "invocation": descriptor["invocation"]})
    return _validate_against(descriptor, arguments, capability_id)


def invoke_capability(capability_id: str, arguments: Optional[Dict[str, Any]] = None,
                      *, timeout: Optional[float] = None,
                      root=None) -> Dict[str, Any]:
    """Validate and run one capability; return a structured outcome.

    Raises :class:`AgentError` for every refusal and for execution failures.
    The returned dict has ``capability_id``, ``result``, ``elapsed_ms``,
    ``safety_class`` and ``engine``.
    """
    descriptor = _descriptor(capability_id)
    if descriptor.get("plugin"):
        if timeout is not None and (
                not isinstance(timeout, (int, float)) or isinstance(timeout, bool)
                or timeout <= 0):
            raise AgentError("INVALID_ARGUMENTS", "timeout must be a positive number")
        return plugin_overlay.invoke_plugin_capability(
            capability_id, arguments, timeout=timeout)
    _check_callable(descriptor, capability_id)
    payload = _validate_against(descriptor, arguments, capability_id)
    if timeout is None:
        timeout = float(descriptor["timeout_seconds"])
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
        raise AgentError("INVALID_ARGUMENTS", "timeout must be a positive number")

    prepared = _prepare_arguments(descriptor, payload, root)
    module = importlib.import_module(
        "biosuite.core." + descriptor["module"].replace("/", "."))
    function = getattr(module, descriptor["function"])
    decoded = _decode_arguments(function, prepared)
    started = time.monotonic()
    raw = _run_with_timeout(function, decoded, float(timeout))
    try:
        result = _jsonable(raw)
        lossless = True
    except OpaqueObject as opaque:
        handle = HANDLES.put(opaque.value)
        result = {
            HANDLE_KEY: handle,
            "$type": type_name(opaque.value),
            "repr": repr(opaque.value)[:500],
            "lossy": True,
        }
        lossless = False
    encoded = json.dumps(result, allow_nan=False).encode("utf-8")
    limit = descriptor["max_result_bytes"]
    if len(encoded) > limit:
        raise AgentError(
            "RESULT_TOO_LARGE",
            f"result exceeds {limit} bytes",
            {"bytes": len(encoded), "limit": limit})
    return {
        "capability_id": capability_id,
        "result": result,
        "lossless": lossless,
        "safety_class": descriptor["safety_class"],
        "engine": "external" if descriptor["requires_tools"] else "builtin",
        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 3),
    }


def gateway_health() -> Dict[str, Any]:
    """Describe the gateway, catalog and schema versions for health checks."""
    return {
        "status": "ok",
        "version": BIOSUITE_VERSION,
        "catalog_version": CATALOG_VERSION,
        "agent_schema_version": agent_schemas.AGENT_SCHEMA_VERSION,
        "json_schema_dialect": agent_schemas.JSON_SCHEMA_DIALECT,
        "catalog_total": len(agent_schemas.load_descriptors()["capabilities"]),
        "plugin_total": plugin_overlay.plugin_capability_count(),
        "plugin_capabilities": plugin_overlay.plugin_ids(),
        "sandbox": str(sandbox_root()),
        "network_allowed": os.environ.get(NETWORK_ENV) == "1",
        "job_capabilities": sorted(
            row["capability_id"] for row in agent_schemas.descriptors()
            if row["invocation"] == "sync+job"),
    }


def capability_count() -> Tuple[int, int]:
    """Return ``(total, invocable)`` descriptor counts, including plugins."""
    rows = iter_descriptors()
    return len(rows), sum(1 for row in rows if row["invocation"] != "unsupported")
