"""MCP server over stdio for BioSuite Ultra (JSON-RPC 2.0, stdlib only).

The transport is newline-delimited JSON-RPC 2.0 on stdin/stdout, the stdio
transport defined by the Model Context Protocol.  Diagnostics go to stderr
only: stdout carries protocol messages and nothing else.

Supported protocol revisions: 2025-06-18, 2025-03-26, 2024-11-05.  The server
answers with the revision the client asked for when it is one of these, and
with the newest otherwise.

Surfaces:

* tools/list, tools/call
* resources/list, resources/read
* capability discovery (search/describe) and a schema-validated generic invoke
* job submit/status/result/cancel
* a health resource

Optional local authentication: when ``BIOSUITE_AGENT_TOKEN`` is set, the
``initialize`` request must carry the same value in ``params.token``; a
mistyped or too-short token is a startup failure (fail closed).  Without the
variable the server is local and anonymous, exactly like the CLI.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
from typing import Any, Dict, List, Optional

from biosuite import __version__ as BIOSUITE_VERSION
from biosuite.capabilities import agent_schemas
from biosuite.capabilities.catalog import list_capabilities
from biosuite.capabilities.manifest import build_manifest
from biosuite.capabilities.mcp import MCP_INPUT_SCHEMAS, mcp_tools

from .errors import (AgentError, JSONRPC_APPLICATION_ERROR,
                     JSONRPC_INVALID_REQUEST, JSONRPC_METHOD_NOT_FOUND,
                     JSONRPC_PARSE_ERROR)
from .gateway import Gateway
from .invoker import gateway_health
from .validation import validate

__all__ = ["McpServer", "SUPPORTED_PROTOCOL_VERSIONS", "TOKEN_ENV", "main",
           "tool_definitions"]

SERVER_NAME = "biosuite-ultra"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]
TOKEN_ENV = "BIOSUITE_AGENT_TOKEN"
MIN_TOKEN_LENGTH = 16

GATEWAY_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "search_capabilities",
        "description": "Search the BioSuite capability catalog by text or module.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                "category": {"type": "string"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "describe_capability",
        "description": "Return the full agent descriptor (JSON Schema, safety class, "
                       "examples) for one capability id.",
        "inputSchema": {
            "type": "object",
            "properties": {"capability_id": {"type": "string"}},
            "required": ["capability_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "invoke_capability",
        "description": "Validate arguments against the capability's input schema and "
                       "run it. Returns the structured result or a structured error.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "capability_id": {"type": "string"},
                "arguments": {"type": "object"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["capability_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "job_submit",
        "description": "Submit a long-running capability as an asynchronous job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "capability_id": {"type": "string"},
                "arguments": {"type": "object"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["capability_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "job_status",
        "description": "Return the state of a submitted job.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "job_result",
        "description": "Return the stored result of a succeeded job, or its state.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "job_cancel",
        "description": "Cancel a queued or running job owned by this caller.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "gateway_health",
        "description": "Gateway, catalog and schema versions, sandbox path and "
                       "job-capable capabilities.",
        "inputSchema": {"type": "object", "properties": {},
                        "additionalProperties": False},
    },
]

_CURATED_IDS = frozenset(tool["name"] for tool in mcp_tools(list_capabilities()))


def _outcome_schema(result_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Wrap a capability's return schema in the invoke outcome envelope.

    MCP requires ``outputSchema`` to describe the object sent as
    ``structuredContent``, which is the whole outcome (``capability_id``,
    ``result``, ``elapsed_ms``, ``safety_class``, ``engine``), not the bare
    return value, so the return schema belongs under ``properties.result``.
    """
    return {
        "$schema": agent_schemas.JSON_SCHEMA_DIALECT,
        "type": "object",
        "properties": {
            "capability_id": {"type": "string"},
            "result": result_schema,
            "elapsed_ms": {"type": "number"},
            "safety_class": {"type": "string"},
            "engine": {"type": ["string", "null"]},
        },
        "required": ["capability_id", "result", "elapsed_ms", "safety_class"],
    }


def tool_definitions() -> List[Dict[str, Any]]:
    """Every tool the server lists: the curated catalog subset + the gateway."""
    tools = mcp_tools(list_capabilities())
    for tool in tools:
        tool.pop("outputSchema", None)
        tool["outputSchema"] = _outcome_schema(
            agent_schemas.descriptor(tool["name"])["output_schema"])
    return tools + [dict(tool) for tool in GATEWAY_TOOLS]


def _jsonrpc_error(message_id: Any, code: int, message: str,
                   data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": message_id, "error": error}


def _text_result(payload: Any, *, is_error: bool = False) -> Dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
        "structuredContent": payload,
        "isError": is_error,
    }


class McpServer:
    """Protocol-level MCP server; transport-free so it is testable in-process."""

    def __init__(self, gateway: Optional[Gateway] = None, *,
                 owner: str = "local-stdio") -> None:
        self.gateway = gateway or Gateway()
        self.owner = owner
        self.initialized = False
        self.protocol_version: Optional[str] = None
        self.client_info: Dict[str, Any] = {}

    # ── dispatch ─────────────────────────────────────────────────────────────

    def handle(self, message: Any) -> Optional[Dict[str, Any]]:
        """Handle one decoded JSON-RPC message; ``None`` for notifications."""
        if not isinstance(message, dict):
            return _jsonrpc_error(None, JSONRPC_INVALID_REQUEST,
                                  "each message must be a JSON object")
        method = message.get("method")
        message_id = message.get("id")
        if not isinstance(method, str):
            return _jsonrpc_error(message_id, JSONRPC_INVALID_REQUEST,
                                  "missing method")
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _jsonrpc_error(message_id, JSONRPC_INVALID_REQUEST,
                                  "params must be an object")
        if "id" not in message:
            return None
        try:
            result = self._dispatch(method, params)
        except AgentError as exc:
            return _jsonrpc_error(message_id, JSONRPC_APPLICATION_ERROR,
                                  exc.message,
                                  {"code_id": exc.code, "details": exc.details})
        except _ProtocolError as exc:
            return _jsonrpc_error(message_id, exc.code, exc.message, exc.data)
        return {"jsonrpc": "2.0", "id": message_id, "result": result}

    def _dispatch(self, method: str, params: Dict[str, Any]) -> Any:
        handlers = {
            "initialize": self._initialize,
            "ping": lambda _params: {},
            "tools/list": lambda _params: {"tools": tool_definitions()},
            "tools/call": self._tools_call,
            "resources/list": lambda _params: {"resources": self._resources()},
            "resources/read": self._resources_read,
        }
        handler = handlers.get(method)
        if handler is None:
            raise _ProtocolError(JSONRPC_METHOD_NOT_FOUND,
                                 f"unknown method {method!r}")
        return handler(params)

    # ── lifecycle ────────────────────────────────────────────────────────────

    def _initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        expected = os.environ.get(TOKEN_ENV)
        if expected:
            supplied = params.get("token")
            if not isinstance(supplied, str) or supplied != expected:
                raise _ProtocolError(JSONRPC_APPLICATION_ERROR,
                                     "local token required",
                                     {"code_id": "UNAUTHORIZED"})
        requested = params.get("protocolVersion")
        version = (requested if requested in SUPPORTED_PROTOCOL_VERSIONS
                   else DEFAULT_PROTOCOL_VERSION)
        self.protocol_version = version
        self.client_info = params.get("clientInfo") or {}
        self.initialized = True
        return {
            "protocolVersion": version,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
            },
            "serverInfo": {"name": SERVER_NAME, "version": BIOSUITE_VERSION},
        }

    # ── tools ────────────────────────────────────────────────────────────────

    def _tools_call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(name, str) or not name:
            raise _ProtocolError(-32602, "tools/call requires a tool name")
        if not isinstance(arguments, dict):
            raise _ProtocolError(-32602, "arguments must be an object")
        try:
            if name in _CURATED_IDS:
                return _text_result(self._curated(name, arguments))
            handler = self._gateway_handlers().get(name)
            if handler is None:
                raise _ProtocolError(-32602, f"unknown tool {name!r}",
                                     {"code_id": "UNKNOWN_TOOL"})
            return _text_result(handler(arguments))
        except AgentError as exc:
            return _text_result(exc.to_dict(), is_error=True)
        except _ProtocolError:
            raise

    def _curated(self, capability_id: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        schema = MCP_INPUT_SCHEMAS[capability_id]
        violations = validate(arguments, schema)
        if violations:
            raise AgentError("INVALID_ARGUMENTS",
                             "arguments do not satisfy the curated tool schema",
                             {"violations": violations})
        return self.gateway.invoke(capability_id, arguments)

    def _gateway_handlers(self):
        def search(arguments):
            return self.gateway.search(arguments.get("query", ""),
                                       limit=arguments.get("limit", 20),
                                       category=arguments.get("category"))

        def describe(arguments):
            return self.gateway.describe(_required(arguments, "capability_id"))

        def invoke(arguments):
            return self.gateway.invoke(
                _required(arguments, "capability_id"),
                _object(arguments.get("arguments")),
                arguments.get("idempotency_key"))

        def submit(arguments):
            return self.gateway.submit_job(
                self.owner,
                _required(arguments, "capability_id"),
                _object(arguments.get("arguments")),
                arguments.get("idempotency_key"))

        def status(arguments):
            return self.gateway.job(self.owner, _required(arguments, "job_id"))

        def result(arguments):
            return self.gateway.job_result(self.owner, _required(arguments, "job_id"))

        def cancel(arguments):
            return self.gateway.cancel_job(self.owner, _required(arguments, "job_id"))

        return {
            "search_capabilities": search,
            "describe_capability": describe,
            "invoke_capability": invoke,
            "job_submit": submit,
            "job_status": status,
            "job_result": result,
            "job_cancel": cancel,
            "gateway_health": lambda _arguments: gateway_health(),
        }

    # ── resources ────────────────────────────────────────────────────────────

    def _resources(self) -> List[Dict[str, Any]]:
        return [
            {"uri": "biosuite://catalog/manifest", "name": "Capability manifest",
             "mimeType": "application/json",
             "description": "The deterministic 341-entry capability manifest."},
            {"uri": "biosuite://agent/descriptors", "name": "Agent descriptors",
             "mimeType": "application/json",
             "description": "Schema version, counts and safety-class summary."},
            {"uri": "biosuite://health", "name": "Gateway health",
             "mimeType": "application/json",
             "description": "Versions, sandbox path and job-capable capabilities."},
        ]

    def _resources_read(self, params: Dict[str, Any]) -> Dict[str, Any]:
        uri = params.get("uri")
        if uri == "biosuite://catalog/manifest":
            payload: Any = build_manifest()
        elif uri == "biosuite://agent/descriptors":
            rows = agent_schemas.descriptors()
            counts: Dict[str, int] = {}
            for row in rows:
                counts[row["safety_class"]] = counts.get(row["safety_class"], 0) + 1
            payload = {
                "schema_version": agent_schemas.AGENT_SCHEMA_VERSION,
                "json_schema_dialect": agent_schemas.JSON_SCHEMA_DIALECT,
                "catalog_total": len(rows),
                "invocable": sum(1 for row in rows
                                 if row["invocation"] != "unsupported"),
                "safety_classes": counts,
            }
        elif uri == "biosuite://health":
            payload = gateway_health()
        else:
            raise _ProtocolError(-32602, f"unknown resource {uri!r}",
                                 {"code_id": "UNKNOWN_RESOURCE"})
        return {"contents": [{"uri": uri, "mimeType": "application/json",
                              "text": json.dumps(payload, sort_keys=True)}]}

    # ── transport ────────────────────────────────────────────────────────────

    def serve(self, stdin=None, stdout=None, stderr=None) -> int:
        """Serve newline-delimited JSON-RPC until stdin closes."""
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        stderr = stderr or sys.stderr
        with contextlib.redirect_stdout(stderr):
            for line in stdin:
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    response: Optional[Dict[str, Any]] = _jsonrpc_error(
                        None, JSONRPC_PARSE_ERROR, "invalid JSON")
                else:
                    try:
                        response = self.handle(message)
                    except Exception as exc:
                        print(f"mcp internal error: {type(exc).__name__}: {exc}",
                              file=stderr)
                        response = _jsonrpc_error(
                            message.get("id") if isinstance(message, dict) else None,
                            -32603, "internal error")
                if response is not None:
                    stdout.write(json.dumps(response, sort_keys=True) + "\n")
                    stdout.flush()
        return 0


class _ProtocolError(Exception):
    def __init__(self, code: int, message: str,
                 data: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def _object(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise AgentError("INVALID_ARGUMENTS", "arguments must be a JSON object")
    return value


def _required(arguments: Dict[str, Any], name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str) or not value:
        raise AgentError("INVALID_ARGUMENTS", f"{name} must be a non-empty string")
    return value


def _validate_token_configuration() -> None:
    token = os.environ.get(TOKEN_ENV)
    if token is not None and len(token) < MIN_TOKEN_LENGTH:
        raise SystemExit(
            f"{TOKEN_ENV} must be at least {MIN_TOKEN_LENGTH} characters; "
            "refusing to start with a weak local token")


def main(argv: Optional[List[str]] = None) -> int:
    """Console entry point: ``python -m biosuite.mcp`` or ``biosuite mcp``."""
    _validate_token_configuration()
    from .jobs_service import open_job_executor

    executor_holder: Dict[str, Any] = {}

    def factory():
        # Opened on first job call so discovery works even when another
        # process holds the job store.
        if "executor" not in executor_holder:
            executor_holder["executor"] = open_job_executor()
        return executor_holder["executor"]

    server = McpServer(Gateway(executor_factory=factory))
    try:
        return server.serve()
    finally:
        executor = executor_holder.get("executor")
        if executor is not None:
            executor.close()
