"""Structured errors for the headless plugin registry (stdlib only).

Every failure raised by the plugin layer carries a stable machine code and
JSON-serialisable details, mirroring the error envelope used by the agent
gateway so a CLI, GUI or REST caller can render the same document.
"""
from __future__ import annotations

from typing import Any, Optional

__all__ = [
    "CAPABILITY_CRASHED",
    "CAPABILITY_FAILED",
    "CAPABILITY_NOT_FOUND",
    "CAPABILITY_TIMEOUT",
    "INVALID_ARGUMENTS",
    "MANIFEST_INVALID",
    "PLUGIN_LOAD_FAILED",
    "STATUS_BY_CODE",
    "PluginError",
    "error_document",
]

MANIFEST_INVALID = "MANIFEST_INVALID"
PLUGIN_LOAD_FAILED = "PLUGIN_LOAD_FAILED"
CAPABILITY_NOT_FOUND = "CAPABILITY_NOT_FOUND"
INVALID_ARGUMENTS = "INVALID_ARGUMENTS"
CAPABILITY_FAILED = "CAPABILITY_FAILED"
CAPABILITY_TIMEOUT = "CAPABILITY_TIMEOUT"
CAPABILITY_CRASHED = "CAPABILITY_CRASHED"

STATUS_BY_CODE = {
    MANIFEST_INVALID: 400,
    PLUGIN_LOAD_FAILED: 500,
    CAPABILITY_NOT_FOUND: 404,
    INVALID_ARGUMENTS: 422,
    CAPABILITY_FAILED: 500,
    CAPABILITY_TIMEOUT: 504,
    CAPABILITY_CRASHED: 500,
}


def error_document(code: str, message: str, details: Optional[Any] = None) -> dict:
    """Build the shared ``{"error": {"code", "message", "details"}}`` envelope."""
    document: dict = {"code": code, "message": message}
    if details is not None:
        document["details"] = details
    return {"error": document}


class PluginError(Exception):
    """A plugin-layer failure with a stable code and JSON-ready details."""

    def __init__(self, code: str, message: str, details: Optional[Any] = None) -> None:
        if code not in STATUS_BY_CODE:
            raise ValueError(f"unknown plugin error code: {code!r}")
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    @property
    def status(self) -> int:
        """HTTP-style status bound to this code."""
        return STATUS_BY_CODE[self.code]

    def to_dict(self) -> dict:
        """Return the shared ``{"error": {"code", "message", "details"}}`` envelope."""
        return error_document(self.code, self.message, self.details)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"
