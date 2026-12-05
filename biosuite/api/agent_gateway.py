"""REST parity for the agent gateway, mounted at ``/agent/v1``.

The legacy ``/api/v1`` surface stays exactly as v7.0.1 shipped it (45
operations, pinned by ``tests/api/test_legacy_contracts.py``).  The gateway is a
new, separately versioned prefix that shares the application's API-key
dependency, scoped-key enforcement, request-id middleware, rate limiter and
error conventions.

Endpoints
---------
``GET  /agent/v1/tools``                 paginated discovery
``GET  /agent/v1/tools/{capability_id}`` full descriptor
``GET  /agent/v1/health``                versions, sandbox, job capabilities
``POST /agent/v1/invoke``                schema-validated generic invocation
``POST /agent/v1/jobs``                  submit a descriptor-approved job
``GET  /agent/v1/jobs/{job_id}``         job state
``GET  /agent/v1/jobs/{job_id}/result``  stored result
``POST /agent/v1/jobs/{job_id}/cancel``  cancel a queued/running job
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from biosuite.agent.errors import AgentError
from biosuite.agent.gateway import Gateway
from biosuite.agent.invoker import describe_capability, gateway_health
from biosuite.core.provenance import get_global_tracker

from . import jobs as jobs_module

router = APIRouter(prefix="/agent/v1", tags=["agent"])

MAX_LIMIT = 50


class InvokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capability_id: str
    arguments: dict = {}
    idempotency_key: Optional[str] = None


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capability_id: str
    arguments: dict = {}
    idempotency_key: Optional[str] = None


def _gateway(request: Request) -> Gateway:
    gateway = getattr(request.app.state, "agent_gateway", None)
    if gateway is None:
        gateway = Gateway(executor_factory=lambda: jobs_module.service(request))
        request.app.state.agent_gateway = gateway
    return gateway


def _error(exc: AgentError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content=exc.to_dict(),
                        headers={"X-BioSuite-Error-Envelope": "1"})


def _request_id(request: Request) -> Optional[str]:
    return getattr(request.state, "request_id", None)


def _record_invoke(outcome: Dict[str, Any], request: Request) -> None:
    """Best-effort provenance for a synchronous agent invocation."""
    capability_id = outcome["capability_id"]
    module, _, function = capability_id.partition(".")
    try:
        get_global_tracker().record(
            module=module,
            function=function or capability_id,
            params={},
            result_summary="agent gateway invoke",
            execution_time_ms=int(outcome.get("elapsed_ms", 0)),
            engine=outcome.get("engine", "builtin"),
            capability_id=capability_id,
            request_id=_request_id(request),
        )
    except Exception:
        pass


def _parse_cursor(cursor: Optional[str]) -> int:
    if cursor in (None, ""):
        return 0
    try:
        offset = int(cursor)
    except (TypeError, ValueError):
        raise HTTPException(400, "cursor must be an integer offset") from None
    if offset < 0:
        raise HTTPException(400, "cursor must be a non-negative offset")
    return offset


@router.get("/tools")
def list_tools(request: Request, q: str = "", category: Optional[str] = None,
               limit: int = 20, cursor: Optional[str] = None):
    if limit < 1 or limit > MAX_LIMIT:
        return _error(AgentError("INVALID_ARGUMENTS",
                                 f"limit must be between 1 and {MAX_LIMIT}"))
    offset = _parse_cursor(cursor)
    found = _gateway(request).search(q, limit=limit, category=category,
                                     offset=offset)
    items = found["capabilities"]
    next_offset = offset + len(items)
    return {
        "items": items,
        "total": found["total_matches"],
        "limit": limit,
        "next_cursor": (str(next_offset)
                        if next_offset < found["total_matches"] else None),
    }


@router.get("/tools/{capability_id}")
def get_tool(capability_id: str):
    try:
        return describe_capability(capability_id)
    except AgentError as exc:
        return _error(exc)


@router.get("/health")
def health():
    return gateway_health()


@router.post("/invoke")
def invoke(request: Request, body: InvokeRequest):
    gateway = _gateway(request)
    key = body.idempotency_key or request.headers.get("Idempotency-Key")
    try:
        outcome = gateway.invoke(body.capability_id, body.arguments, key)
    except AgentError as exc:
        return _error(exc)
    _record_invoke(outcome, request)
    return outcome


@router.post("/jobs", status_code=202)
def submit_job(request: Request, body: JobRequest):
    owner, _administrator = jobs_module.identity(request)
    gateway = _gateway(request)
    key = body.idempotency_key or request.headers.get("Idempotency-Key")
    try:
        job = gateway.submit_job(owner, body.capability_id, body.arguments, key)
    except AgentError as exc:
        return _error(exc)
    return job


@router.get("/jobs/{job_id}")
def job_status(request: Request, job_id: str):
    owner, administrator = jobs_module.identity(request)
    try:
        return _gateway(request).job(owner, job_id, administrator=administrator)
    except AgentError as exc:
        return _error(exc)


@router.get("/jobs/{job_id}/result")
def job_result(request: Request, job_id: str):
    owner, administrator = jobs_module.identity(request)
    try:
        return _gateway(request).job_result(owner, job_id,
                                            administrator=administrator)
    except AgentError as exc:
        return _error(exc)


@router.post("/jobs/{job_id}/cancel")
def job_cancel(request: Request, job_id: str):
    owner, administrator = jobs_module.identity(request)
    try:
        return _gateway(request).cancel_job(owner, job_id,
                                            administrator=administrator)
    except AgentError as exc:
        return _error(exc)
