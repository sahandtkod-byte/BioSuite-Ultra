"""REST parity for the gateway: discovery, invoke, jobs, auth and scopes."""
import threading
import time

import pytest
from fastapi.testclient import TestClient

from biosuite.api import app, auth, limiter


@pytest.fixture()
def client(tmp_path, monkeypatch):
    original = auth.SCOPED_KEYS
    monkeypatch.setenv("BIOSUITE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BIOSUITE_AGENT_SANDBOX", str(tmp_path / "sandbox"))
    monkeypatch.setenv("BIOSUITE_SCOPED_KEYS",
                       "owner-a:execute;owner-b:execute;reader:read;admin:admin")
    monkeypatch.setattr(auth, "API_KEY", "master-agent-key")
    auth.reload_scoped_keys()
    limiter.reset()
    with TestClient(app, raise_server_exceptions=False) as instance:
        yield instance
    auth.SCOPED_KEYS = original


def headers(key="owner-a"):
    return {"X-API-Key": key}


# ── discovery ───────────────────────────────────────────────────────────────

def test_tools_endpoint_paginates(client):
    first = client.get("/agent/v1/tools", headers=headers(), params={"limit": 5})
    assert first.status_code == 200
    body = first.json()
    assert len(body["items"]) == 5
    assert body["total"] == 341
    assert body["next_cursor"] == "5"
    second = client.get("/agent/v1/tools", headers=headers(),
                        params={"limit": 5, "cursor": body["next_cursor"]})
    assert second.json()["items"][0]["capability_id"] != body["items"][0]["capability_id"]
    deep = client.get("/agent/v1/tools", headers=headers(),
                      params={"limit": 50, "cursor": "50"})
    assert len(deep.json()["items"]) == 50
    assert deep.json()["next_cursor"] == "100"
    first_ids = {row["capability_id"] for row in client.get(
        "/agent/v1/tools", headers=headers(), params={"limit": 50}).json()["items"]}
    deep_ids = {row["capability_id"] for row in deep.json()["items"]}
    assert not first_ids & deep_ids
    last = client.get("/agent/v1/tools", headers=headers(),
                      params={"limit": 50, "cursor": "340"})
    assert len(last.json()["items"]) == 1
    assert last.json()["next_cursor"] is None
    assert last.json()["total"] == 341


def test_tools_endpoint_filters_and_validates(client):
    found = client.get("/agent/v1/tools", headers=headers(), params={"q": "gc"})
    assert any(row["capability_id"] == "sequence.gc_content"
               for row in found.json()["items"])
    bad_limit = client.get("/agent/v1/tools", headers=headers(), params={"limit": 0})
    assert bad_limit.status_code == 422
    assert bad_limit.json()["error"]["code"] == "INVALID_ARGUMENTS"
    bad_cursor = client.get("/agent/v1/tools", headers=headers(), params={"cursor": "x"})
    assert bad_cursor.status_code == 400
    assert client.get("/agent/v1/tools", headers=headers(),
                      params={"cursor": "-1"}).status_code == 400


def test_describe_endpoint(client):
    response = client.get("/agent/v1/tools/sequence.gc_content", headers=headers())
    assert response.status_code == 200
    assert response.json()["input_schema"]["required"] == ["seq"]
    missing = client.get("/agent/v1/tools/no.such", headers=headers())
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "UNKNOWN_CAPABILITY"


def test_health_endpoint(client):
    body = client.get("/agent/v1/health", headers=headers()).json()
    assert body["status"] == "ok"
    assert body["catalog_total"] == 341


# ── invocation ──────────────────────────────────────────────────────────────

def test_invoke_returns_the_result_and_a_request_id(client):
    response = client.post("/agent/v1/invoke", headers=headers(), json={
        "capability_id": "sequence.gc_content", "arguments": {"seq": "ATCG-"}})
    assert response.status_code == 200
    assert response.json()["result"] == 50.0
    assert response.headers["X-Request-ID"]


def test_invoke_errors_use_the_structured_envelope(client):
    invalid = client.post("/agent/v1/invoke", headers=headers(), json={
        "capability_id": "sequence.gc_content", "arguments": {"nope": 1}})
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "INVALID_ARGUMENTS"
    assert invalid.headers["X-BioSuite-Error-Envelope"] == "1"
    unknown = client.post("/agent/v1/invoke", headers=headers(), json={
        "capability_id": "no.such", "arguments": {}})
    assert unknown.status_code == 404
    unsafe = client.post("/agent/v1/invoke", headers=headers(), json={
        "capability_id": "utils.save_config", "arguments": {}})
    assert unsafe.status_code == 403
    unsupported = client.post("/agent/v1/invoke", headers=headers(), json={
        "capability_id": "validators.validate_sequence", "arguments": {}})
    assert unsupported.status_code == 409


def test_invoke_rejects_unknown_body_fields(client):
    response = client.post("/agent/v1/invoke", headers=headers(), json={
        "capability_id": "sequence.gc_content", "arguments": {"seq": "A"},
        "shell": "rm -rf /"})
    assert response.status_code == 422


def test_path_parameters_are_confined_to_the_sandbox(client, tmp_path):
    escape = client.post("/agent/v1/invoke", headers=headers(), json={
        "capability_id": "trimming.analyze_fastq_quality",
        "arguments": {"filepath": "../../etc/passwd"}})
    assert escape.status_code == 403
    assert escape.json()["error"]["code"] == "PATH_NOT_ALLOWED"
    absolute = client.post("/agent/v1/invoke", headers=headers(), json={
        "capability_id": "trimming.analyze_fastq_quality",
        "arguments": {"filepath": "/etc/passwd"}})
    assert absolute.status_code == 403
    inside = tmp_path / "sandbox" / "reads.fastq"
    inside.parent.mkdir(parents=True, exist_ok=True)
    inside.write_text("@r1\nACGT\n+\nIIII\n", encoding="utf-8")
    accepted = client.post("/agent/v1/invoke", headers=headers(), json={
        "capability_id": "trimming.analyze_fastq_quality",
        "arguments": {"filepath": "reads.fastq"}})
    assert accepted.status_code == 200, accepted.text


def test_idempotency_header_replays(client):
    body = {"capability_id": "sequence.gc_content", "arguments": {"seq": "ATCG"}}
    first = client.post("/agent/v1/invoke", headers={**headers(), "Idempotency-Key": "a1"},
                        json=body)
    second = client.post("/agent/v1/invoke", headers={**headers(), "Idempotency-Key": "a1"},
                         json=body)
    assert first.json()["result"] == second.json()["result"]
    assert second.json()["replayed"] is True
    conflict = client.post("/agent/v1/invoke",
                           headers={**headers(), "Idempotency-Key": "a1"},
                           json={"capability_id": "sequence.gc_content",
                                 "arguments": {"seq": "GGGG"}})
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"


# ── jobs ────────────────────────────────────────────────────────────────────

def wait_for(client, job_id, key="owner-a"):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        state = client.get(f"/agent/v1/jobs/{job_id}", headers=headers(key)).json()
        if state["state"] in ("succeeded", "failed", "cancelled"):
            return state
        threading.Event().wait(0.1)
    raise AssertionError("job did not finish")


def test_job_lifecycle_and_owner_isolation(client):
    response = client.post("/agent/v1/jobs", headers=headers(), json={
        "capability_id": "alignment.needleman_wunsch",
        "arguments": {"seq1": "ATGCGTACGTAGCTA", "seq2": "ATGCGTACGTAGCTG"}})
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    state = wait_for(client, job_id)
    assert state["state"] == "succeeded"
    result = client.get(f"/agent/v1/jobs/{job_id}/result", headers=headers()).json()
    assert result["result"]
    foreign = client.get(f"/agent/v1/jobs/{job_id}", headers=headers("owner-b"))
    assert foreign.status_code == 404
    assert foreign.json()["error"]["code"] == "JOB_NOT_FOUND"
    terminal = client.post(f"/agent/v1/jobs/{job_id}/cancel", headers=headers())
    assert terminal.status_code == 409
    assert terminal.json()["error"]["code"] == "JOB_NOT_CANCELLABLE"


def test_jobs_refuse_sync_only_and_invalid_capabilities(client):
    sync_only = client.post("/agent/v1/jobs", headers=headers(), json={
        "capability_id": "sequence.gc_content", "arguments": {"seq": "ATCG"}})
    assert sync_only.status_code == 409
    assert sync_only.json()["error"]["code"] == "CAPABILITY_UNSUPPORTED"
    invalid = client.post("/agent/v1/jobs", headers=headers(), json={
        "capability_id": "alignment.needleman_wunsch",
        "arguments": {"seq1": 5, "seq2": "ATGC"}})
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "INVALID_ARGUMENTS"


def test_job_idempotency_replays_the_same_job(client):
    body = {"capability_id": "alignment.needleman_wunsch",
            "arguments": {"seq1": "ATGCGT", "seq2": "ATGCGT"}}
    plain = client.post("/agent/v1/jobs", headers=headers(), json=body)
    assert plain.status_code == 202, plain.text
    first = client.post("/agent/v1/jobs", headers={**headers(), "Idempotency-Key": "job-1"},
                        json=body)
    replay = client.post("/agent/v1/jobs",
                         headers={**headers(), "Idempotency-Key": "job-1"}, json=body)
    assert first.status_code == replay.status_code == 202
    assert replay.json()["id"] == first.json()["id"]
    assert replay.json()["replayed"] is True


# ── auth and scopes ─────────────────────────────────────────────────────────

def test_missing_key_is_unauthorized(client):
    assert client.get("/agent/v1/tools").status_code == 401


def test_scopes_are_enforced(client):
    assert client.get("/agent/v1/tools", headers=headers("reader")).status_code == 200
    denied = client.post("/agent/v1/invoke", headers=headers("reader"), json={
        "capability_id": "sequence.gc_content", "arguments": {"seq": "ATCG"}})
    assert denied.status_code == 403
    # The existing scope hierarchy lets "execute" read; the gateway inherits it.
    assert client.get("/agent/v1/tools", headers=headers("owner-a")).status_code == 200
    allowed = client.post("/agent/v1/invoke", headers=headers("owner-a"), json={
        "capability_id": "sequence.gc_content", "arguments": {"seq": "ATCG"}})
    assert allowed.status_code == 200


def test_admin_key_can_read_any_job(client):
    response = client.post("/agent/v1/jobs", headers=headers(), json={
        "capability_id": "alignment.needleman_wunsch",
        "arguments": {"seq1": "ATGCGT", "seq2": "ATGCGT"}})
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    assert client.get(f"/agent/v1/jobs/{job_id}",
                      headers=headers("admin")).status_code == 200


def test_result_for_an_unknown_job_is_a_structured_error(client):
    response = client.get("/agent/v1/jobs/no-such-job/result", headers=headers())
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "JOB_NOT_FOUND"


def test_invoke_still_succeeds_when_provenance_recording_fails(client, monkeypatch):
    from biosuite.api import agent_gateway

    class _BrokenTracker:
        def record(self, **_kwargs):
            raise RuntimeError("tracker offline")

    monkeypatch.setattr(agent_gateway, "get_global_tracker", lambda: _BrokenTracker())
    response = client.post("/agent/v1/invoke", headers=headers(), json={
        "capability_id": "sequence.gc_content", "arguments": {"seq": "ATCG"}})
    assert response.status_code == 200, response.text
    assert response.json()["result"] == 50.0
