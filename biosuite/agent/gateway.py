"""The shared agent gateway service used by MCP, REST and the CLI.

One object owns the idempotency cache and (optionally) a job executor, so the
same capability, the same validation and the same safety rules answer on every
transport.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from .errors import AgentError
from .idempotency import IdempotencyCache
from .invoker import (describe_capability, invoke_capability, search_capabilities,
                      validate_job_submission)

__all__ = ["Gateway"]


class Gateway:
    """Validated invocation, discovery and job access for external agents."""

    def __init__(self, executor=None, *, cache: Optional[IdempotencyCache] = None,
                 executor_factory=None) -> None:
        self.executor = executor
        self.executor_factory = executor_factory
        self.cache = cache or IdempotencyCache()

    # ── discovery ────────────────────────────────────────────────────────────

    def search(self, query: str = "", *, limit: int = 20,
               category: Optional[str] = None,
               offset: int = 0) -> Dict[str, Any]:
        return search_capabilities(query, limit=limit, category=category,
                                   offset=offset)

    def describe(self, capability_id: str) -> Dict[str, Any]:
        return describe_capability(capability_id)

    # ── invocation ───────────────────────────────────────────────────────────

    def invoke(self, capability_id: str, arguments: Optional[Dict[str, Any]] = None,
               idempotency_key: Optional[str] = None) -> Dict[str, Any]:
        """Run a capability, optionally replaying an earlier keyed outcome."""
        arguments = arguments or {}
        if idempotency_key is None:
            return invoke_capability(capability_id, arguments)
        _, cached = self.cache.begin(idempotency_key, capability_id, arguments)
        if cached is not None:
            replay = dict(cached)
            replay["replayed"] = True
            return replay
        try:
            outcome = invoke_capability(capability_id, arguments)
        except AgentError:
            self.cache.abort(idempotency_key)
            raise
        self.cache.finish(idempotency_key, outcome)
        return outcome

    # ── jobs ─────────────────────────────────────────────────────────────────

    def _executor(self):
        if self.executor is None and self.executor_factory is not None:
            self.executor = self.executor_factory()
        if self.executor is None:
            raise AgentError("JOB_NOT_FOUND",
                             "this gateway has no job service configured")
        return self.executor

    def submit_job(self, owner: str, capability_id: str,
                   arguments: Optional[Dict[str, Any]] = None,
                   idempotency_key: Optional[str] = None) -> Dict[str, Any]:
        arguments = validate_job_submission(capability_id, arguments)
        executor = self._executor()
        if idempotency_key is not None:
            _, cached = self.cache.begin(idempotency_key, "job:" + capability_id,
                                         arguments)
            if cached is not None:
                replay = dict(cached)
                replay["replayed"] = True
                return replay
        try:
            job_id = executor.submit_agent(owner, capability_id, arguments)
        except AgentError:
            if idempotency_key is not None:
                self.cache.abort(idempotency_key)
            raise
        except ValueError as exc:
            if idempotency_key is not None:
                self.cache.abort(idempotency_key)
            raise AgentError("CAPABILITY_UNSUPPORTED", str(exc),
                             {"capability_id": capability_id}) from None
        except Exception as exc:  # QueueFullError and store failures
            if idempotency_key is not None:
                self.cache.abort(idempotency_key)
            raise AgentError("QUEUE_FULL", str(exc)[:200]) from None
        job = self.job(owner, job_id)
        if idempotency_key is not None:
            self.cache.finish(idempotency_key, job)
        return job

    def _record(self, owner: str, job_id: str, *,
                administrator: bool = False) -> Dict[str, Any]:
        executor = self._executor()
        store = executor.store
        store.cleanup()
        job = store.get(job_id)
        if job is None or (job["owner"] != owner and not administrator):
            raise AgentError("JOB_NOT_FOUND", f"no job {job_id!r} for this caller")
        return job

    def job(self, owner: str, job_id: str, *,
            administrator: bool = False) -> Dict[str, Any]:
        """Return the public job record."""
        job = self._record(owner, job_id, administrator=administrator)
        return {name: job[name] for name in
                ("id", "capability_id", "state", "created", "updated", "error")}

    def job_result(self, owner: str, job_id: str, *,
                   administrator: bool = False) -> Dict[str, Any]:
        """Return the stored result of a succeeded job, or a state record."""
        job = self._record(owner, job_id, administrator=administrator)
        document = self.job(owner, job_id, administrator=administrator)
        if job["state"] == "succeeded" and job["result"] is not None:
            document["result"] = json.loads(job["result"])
        else:
            document["result"] = None
        return document

    def cancel_job(self, owner: str, job_id: str, *,
                   administrator: bool = False) -> Dict[str, Any]:
        """Cancel a job owned by the caller; terminal jobs are not cancellable."""
        job = self._record(owner, job_id, administrator=administrator)
        if job["state"] in ("succeeded", "failed", "cancelled"):
            raise AgentError(
                "JOB_NOT_CANCELLABLE",
                f"job is already {job['state']}",
                {"job_id": job_id, "state": job["state"]})
        self._executor().cancel(job_id)
        return self.job(owner, job_id)
