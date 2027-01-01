"""One error rendering path for the plugin layer, shared by CLI and GUI.

Every failure is rendered as the same JSON document the agent gateway and
``PluginError.to_dict()`` use::

    {"error": {"code": "...", "message": "...", "details": {...}}}

so a user sees the same structure whether they run ``biosuite ml predict`` in
a terminal or click Run in the desktop GUI.  Argument errors raised by local
parsing (``ValueError``/``TypeError``) become ``INVALID_ARGUMENTS``; anything
unexpected becomes ``CAPABILITY_FAILED``.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from .errors import CAPABILITY_FAILED, INVALID_ARGUMENTS, PluginError, error_document

__all__ = ["error_from_exception", "format_error", "format_error_document"]


def error_from_exception(exc: BaseException) -> dict:
    """Map *exc* to the shared error envelope."""
    if isinstance(exc, PluginError):
        return exc.to_dict()
    if isinstance(exc, (TypeError, ValueError, KeyError)):
        return error_document(INVALID_ARGUMENTS, str(exc))
    return error_document(CAPABILITY_FAILED, str(exc))


def format_error(exc: BaseException) -> str:
    """Render *exc* as the indented JSON error envelope used by CLI and GUI."""
    return json.dumps(error_from_exception(exc), indent=2)


def format_error_document(code: str, message: str,
                          details: Optional[Any] = None) -> str:
    """Render a specific error code/message as the same JSON envelope."""
    return json.dumps(error_document(code, message, details), indent=2)
