"""Idempotency keys for agent writes and job submissions (stdlib only).

A key is scoped to ``(capability_id, arguments)``: replaying the same key with
the same arguments returns the first outcome, and replaying it with different
arguments is refused with ``IDEMPOTENCY_CONFLICT``.  Concurrent duplicates wait
for the in-flight call instead of running the science twice.

The cache is in-process and bounded; it is not a durable ledger, and the docs
say so.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any, Dict, Optional

from .errors import AgentError

__all__ = ["IdempotencyCache"]

MAX_KEY_LENGTH = 200
_ENTRY_TTL = 3600.0
_MAX_ENTRIES = 256


class _Entry:
    __slots__ = ("fingerprint", "done", "value", "stored", "aborted")

    def __init__(self, fingerprint: str) -> None:
        self.fingerprint = fingerprint
        self.done = threading.Event()
        self.value: Optional[Any] = None
        self.stored = time.time()
        self.aborted = False


class IdempotencyCache:
    """Bounded, thread-safe idempotency cache."""

    def __init__(self, *, ttl: float = _ENTRY_TTL, max_entries: int = _MAX_ENTRIES) -> None:
        self.ttl = ttl
        self.max_entries = max_entries
        self._entries: Dict[str, _Entry] = {}
        self._lock = threading.Lock()

    @staticmethod
    def fingerprint(capability_id: str, arguments: Dict[str, Any]) -> str:
        """Canonical hash of the capability and its arguments."""
        try:
            payload = json.dumps(
                {"capability_id": capability_id, "arguments": arguments},
                sort_keys=True, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise AgentError(
                "INVALID_ARGUMENTS",
                f"arguments are not JSON data: {exc}") from None
        return hashlib.sha256(payload).hexdigest()

    def _check_key(self, key: str) -> str:
        if not isinstance(key, str) or not key.strip():
            raise AgentError("INVALID_ARGUMENTS", "idempotency_key must be a non-empty string")
        if len(key) > MAX_KEY_LENGTH:
            raise AgentError("INVALID_ARGUMENTS",
                             f"idempotency_key longer than {MAX_KEY_LENGTH} characters")
        return key

    def _expire(self) -> None:
        cutoff = time.time() - self.ttl
        for key in [key for key, entry in self._entries.items()
                    if entry.done.is_set() and entry.stored <= cutoff]:
            del self._entries[key]
        while len(self._entries) > self.max_entries:
            finished = [key for key, entry in self._entries.items() if entry.done.is_set()]
            if not finished:
                break
            del self._entries[finished[0]]

    def begin(self, key: str, capability_id: str,
              arguments: Dict[str, Any]) -> tuple:
        """Return ``(fingerprint, cached_value)``.

        ``cached_value`` is ``None`` when this caller owns the work; otherwise it
        is the stored outcome of an earlier or concurrent identical call.
        """
        key = self._check_key(key)
        fingerprint = self.fingerprint(capability_id, arguments)
        with self._lock:
            self._expire()
            entry = self._entries.get(key)
            if entry is None:
                self._entries[key] = _Entry(fingerprint)
                self._expire()
                return fingerprint, None
            if entry.fingerprint != fingerprint:
                raise AgentError(
                    "IDEMPOTENCY_CONFLICT",
                    "this idempotency_key was already used with different arguments",
                    {"idempotency_key": key})
        entry.done.wait(self.ttl)
        if not entry.done.is_set():
            raise AgentError("TIMEOUT",
                             "an identical in-flight call did not finish in time")
        if entry.aborted:
            raise AgentError(
                "EXECUTION_ERROR",
                "the original call for this idempotency_key failed; retry the "
                "same key to run it again",
                {"idempotency_key": key})
        return fingerprint, entry.value

    def finish(self, key: str, value: Any) -> None:
        """Publish the outcome of the call that owned *key*."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            entry.value = value
            entry.stored = time.time()
            entry.done.set()

    def abort(self, key: str) -> None:
        """Forget a failed reservation so the caller can retry the same key.

        An identical call already waiting on this key is woken immediately;
        without the signal it would block until the entry TTL (one hour).
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and not entry.done.is_set():
                entry.aborted = True
                del self._entries[key]
                entry.done.set()

    def clear(self) -> None:
        """Drop every entry (used by tests)."""
        with self._lock:
            self._entries.clear()
