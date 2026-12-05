"""Stable structured errors for the agent gateway (stdlib only).

Every failure surfaced over MCP, REST or the CLI uses one of the codes below.
Codes are part of the public contract: they never change meaning, and a new
failure mode gets a new code rather than a reworded message.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

__all__ = ["AgentError", "STATUS_BY_CODE", "argument_errors", "error_document"]

# code -> HTTP status used by the REST surface.  The MCP surface reports the
# same code inside ``error.data.code_id``; protocol-level JSON-RPC codes
# (-32700, -32600, -32601, -32602) are used only when the request itself could
# not be dispatched.
STATUS_BY_CODE: Dict[str, int] = {
    "PARSE_ERROR": 400,
    "INVALID_REQUEST": 400,
    "METHOD_NOT_FOUND": 404,
    "UNKNOWN_CAPABILITY": 404,
    "INVALID_ARGUMENTS": 422,
    "CAPABILITY_UNSUPPORTED": 409,
    "SAFETY_REFUSED": 403,
    "PATH_NOT_ALLOWED": 403,
    "NETWORK_DISABLED": 403,
    "ENGINE_UNAVAILABLE": 503,
    "TIMEOUT": 504,
    "PAYLOAD_TOO_LARGE": 413,
    "RESULT_TOO_LARGE": 413,
    "RESULT_NOT_SERIALIZABLE": 500,
    "EXECUTION_ERROR": 500,
    "UNAUTHORIZED": 401,
    "FORBIDDEN": 403,
    "AUTH_NOT_CONFIGURED": 503,
    "JOB_NOT_FOUND": 404,
    "HANDLE_NOT_FOUND": 404,
    "JOB_NOT_CANCELLABLE": 409,
    "IDEMPOTENCY_CONFLICT": 409,
    "QUEUE_FULL": 429,
    "RATE_LIMITED": 429,
    "INTERNAL": 500,
}

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_APPLICATION_ERROR = -32000


class AgentError(Exception):
    """A failure with a stable machine code.

    ``details`` is always JSON-serialisable and never carries a traceback or a
    filesystem path outside the sandbox.
    """

    def __init__(self, code: str, message: str,
                 details: Optional[Any] = None) -> None:
        if code not in STATUS_BY_CODE:
            raise ValueError(f"unknown agent error code: {code!r}")
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    @property
    def status(self) -> int:
        """HTTP status bound to this code."""
        return STATUS_BY_CODE[self.code]

    def to_dict(self) -> Dict[str, Any]:
        """Return ``{"error": {"code", "message", "details"}}``."""
        return error_document(self.code, self.message, self.details)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


def error_document(code: str, message: str,
                   details: Optional[Any] = None) -> Dict[str, Any]:
    """Build the shared error document used by REST, MCP and the CLI."""
    if code not in STATUS_BY_CODE:
        raise ValueError(f"unknown agent error code: {code!r}")
    document: Dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        document["details"] = details
    return {"error": document}


def argument_errors(errors: List[Dict[str, str]]) -> AgentError:
    """Wrap JSON Schema validation failures as ``INVALID_ARGUMENTS``."""
    return AgentError(
        "INVALID_ARGUMENTS",
        "arguments do not satisfy the capability's input schema",
        {"violations": errors},
    )
