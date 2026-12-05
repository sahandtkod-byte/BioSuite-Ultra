"""Edge-case coverage: refusal branches, cache expiry and fake executors."""
import builtins
import time

import pytest

from biosuite.agent import (codec, errors, gateway, idempotency, invoker,
                            jobs_service, mcp_server)
from biosuite.agent.codec import HandleStore
from biosuite.capabilities import agent_matrix, agent_schemas


def test_error_codes_are_validated():
    with pytest.raises(ValueError):
        errors.AgentError("NO_SUCH_CODE", "x")
    with pytest.raises(ValueError):
        errors.error_document("NO_SUCH_CODE", "x")
    assert errors.AgentError("INVALID_ARGUMENTS", "x").status == 422


def test_schema_helpers_edges():
    assert agent_schemas._default_schema([1]) == {"type": "array"}
    assert agent_schemas._default_schema({"a": 1}) == {"type": "object"}
    assert agent_schemas._default_schema(object()) == {}
    assert agent_schemas._without_null({"type": ["array", "null"]})["type"] == "array"
    assert agent_schemas._without_null({"type": ["string", "null"]})["type"] == "string"

    def annotated(value: "object") -> None:
        return None

    annotated.__annotations__["value"] = "NoSuchType"

    assert agent_schemas._resolved_hints(annotated) == {}


def test_matrix_can_write_to_an_explicit_path(tmp_path):
    target = agent_matrix.write_matrix(tmp_path / "matrix.md")
    assert target.read_text(encoding="utf-8").startswith("# Agent capability matrix")


def test_codec_edges_for_foreign_modules_and_subclasses():
    class NumpyLike:
        __module__ = "numpy.fake"

    class PandasLike:
        __module__ = "pandas.fake"

    with pytest.raises(codec.OpaqueObject):
        codec.encode(NumpyLike())
    with pytest.raises(codec.OpaqueObject):
        codec.encode(PandasLike())
    assert codec.schema_for("dict[str,int]") == {"type": "object"}

    class MyInt(int):
        pass

    class Pair(tuple):
        pass

    assert codec.schema_for(MyInt) == {"type": "integer"}
    assert codec.decode([1, 2], Pair) == (1, 2)
    assert codec.example_for(__import__("typing").Dict[str, int]) == {}


def test_decode_errors_are_wrapped_by_the_invoker():
    import dataclasses

    @dataclasses.dataclass
    class Payload:
        value: int

    def takes(value: Payload) -> None:
        return None

    assert invoker._decode_arguments(takes, {"value": {"value": 1}}) == {
        "value": Payload(1)}
    with pytest.raises(errors.AgentError) as excinfo:
        invoker._decode_arguments(takes, {"value": {"$handle": "missing"}})
    assert excinfo.value.code == "HANDLE_NOT_FOUND"
    with pytest.raises(errors.AgentError) as excinfo:
        invoker._decode_arguments(takes, {"value": [1]})
    assert excinfo.value.code == "INVALID_ARGUMENTS"


def test_engine_gate_and_timeout_refusals(monkeypatch):
    gated = next(row for row in agent_schemas.descriptors() if row["engine_gate"])
    monkeypatch.setattr(invoker.shutil, "which", lambda _tool: None)
    with pytest.raises(errors.AgentError) as excinfo:
        invoker.invoke_capability(gated["capability_id"], {})
    assert excinfo.value.code == "ENGINE_UNAVAILABLE"
    with pytest.raises(errors.AgentError) as excinfo:
        invoker.invoke_capability("sequence.gc_content", {"seq": "ATCG"}, timeout=0)
    assert excinfo.value.code == "INVALID_ARGUMENTS"
    assert invoker.capability_count()[0] == 341


def test_missing_engines_reports_absent_packages_and_present_engines(monkeypatch):
    assert invoker._missing_engines(
        {"requires_tools": [], "requires_packages": ["no_such_package_xyz"]}
    ) == ["no_such_package_xyz"]
    monkeypatch.setattr(invoker.shutil, "which", lambda tool: "/usr/bin/" + tool)
    supplied = dict(agent_schemas.descriptor("sequence.gc_content"))
    supplied["engine_gate"] = True
    supplied["requires_tools"] = ["python3"]
    supplied["requires_packages"] = ["json"]
    assert invoker._missing_engines(supplied) == []
    assert invoker._check_callable(supplied, "sequence.gc_content") is None


def test_unresolvable_annotations_decode_as_plain_json():
    def takes(value: "object") -> None:
        return None

    takes.__annotations__["value"] = "NoSuchType"

    assert invoker._decode_arguments(takes, {"value": [1, 2]}) == {"value": [1, 2]}
    assert invoker.iter_descriptors()[0]["capability_id"]


def test_invalid_descriptor_schema_is_an_internal_error():
    with pytest.raises(errors.AgentError) as excinfo:
        invoker._validate_against({"input_schema": {"type": "bogus"}}, {}, "x")
    assert excinfo.value.code == "INTERNAL"


class _BoomExecutor:
    def __init__(self, error):
        self.error = error

    def submit_agent(self, owner, capability_id, arguments):
        raise self.error


@pytest.mark.parametrize("error, code", [
    (errors.AgentError("QUEUE_FULL", "full"), "QUEUE_FULL"),
    (ValueError("not a job capability"), "CAPABILITY_UNSUPPORTED"),
    (RuntimeError("store died"), "QUEUE_FULL"),
])
@pytest.mark.parametrize("idempotency_key", [None, "retry-1"])
def test_submit_job_translates_executor_failures(error, code, idempotency_key):
    service = gateway.Gateway(executor=_BoomExecutor(error))
    with pytest.raises(errors.AgentError) as excinfo:
        service.submit_job("owner", "alignment.needleman_wunsch",
                           {"seq1": "ATCG", "seq2": "ATCG"},
                           idempotency_key=idempotency_key)
    assert excinfo.value.code == code
    assert service.cache._entries == {}


class _StubStore:
    def __init__(self, job):
        self.job = job

    def cleanup(self):
        return None

    def get(self, job_id):
        return self.job


class _StubExecutor:
    def __init__(self, job):
        self.store = _StubStore(job)
        self.cancelled = []

    def cancel(self, job_id):
        self.cancelled.append(job_id)


def _queued_job():
    return {"id": "j-1", "capability_id": "alignment.needleman_wunsch",
            "owner": "owner", "state": "queued", "created": 1.0, "updated": 1.0,
            "error": None, "result": None}


def test_job_result_and_cancel_branches():
    executor = _StubExecutor(_queued_job())
    service = gateway.Gateway(executor=executor)
    assert service.job_result("owner", "j-1")["result"] is None
    cancelled = service.cancel_job("owner", "j-1")
    assert executor.cancelled == ["j-1"]
    assert cancelled["state"] == "queued"


def test_idempotency_cache_expiry_eviction_and_timeout():
    cache = idempotency.IdempotencyCache(ttl=60.0, max_entries=1)
    cache.begin("a", "sequence.gc_content", {"seq": "A"})
    cache.finish("a", {"ok": 1})
    cache.begin("b", "sequence.gc_content", {"seq": "C"})
    cache.finish("b", {"ok": 2})
    cache.begin("c", "sequence.gc_content", {"seq": "G"})
    assert len(cache._entries) == 1
    cache.clear()
    assert cache._entries == {}

    in_flight = idempotency.IdempotencyCache(ttl=60.0, max_entries=1)
    in_flight.begin("x", "sequence.gc_content", {"seq": "A"})
    in_flight.begin("y", "sequence.gc_content", {"seq": "C"})
    assert len(in_flight._entries) == 2

    expired = idempotency.IdempotencyCache(ttl=0.0, max_entries=4)
    expired.begin("old", "sequence.gc_content", {"seq": "A"})
    expired.finish("old", {"ok": 1})
    expired.begin("new", "sequence.gc_content", {"seq": "C"})
    assert "old" not in expired._entries

    cache = idempotency.IdempotencyCache(ttl=0.02, max_entries=4)
    cache.begin("race", "sequence.gc_content", {"seq": "A"})
    with pytest.raises(errors.AgentError) as excinfo:
        cache.begin("race", "sequence.gc_content", {"seq": "A"})
    assert excinfo.value.code == "TIMEOUT"


def test_mcp_dispatch_application_error_and_argument_helpers(monkeypatch):
    server = mcp_server.McpServer(gateway.Gateway())
    monkeypatch.setattr(server, "_dispatch",
                        lambda method, params: (_ for _ in ()).throw(
                            errors.AgentError("TIMEOUT", "slow")))
    response = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list",
                              "params": {}})
    assert response["error"]["data"]["code_id"] == "TIMEOUT"
    assert mcp_server._object(None) == {}
    with pytest.raises(errors.AgentError):
        mcp_server._object([1])


def test_main_opens_the_job_executor_once_and_closes_it(monkeypatch):
    opened = []
    closed = []

    class _Executor:
        def close(self):
            closed.append(True)

    class _Server:
        def __init__(self, gw, **_kwargs):
            self.gateway = gw

        def serve(self):
            factory = self.gateway.executor_factory
            assert factory() is factory()
            return 0

    def _open():
        opened.append(True)
        return _Executor()

    monkeypatch.setattr(mcp_server, "McpServer", _Server)
    monkeypatch.setattr(jobs_service, "open_job_executor", _open)
    assert mcp_server.main([]) == 0
    assert opened == [True]
    assert closed == [True]


def test_serve_skips_writing_for_notifications():
    server = mcp_server.McpServer(gateway.Gateway())
    import io
    import json

    stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", "method": "ping"}) + "\n")
    stdout = io.StringIO()
    assert server.serve(stdin, stdout, io.StringIO()) == 0
    assert stdout.getvalue() == ""


def test_api_dependency_guard_exits_with_instructions(monkeypatch):
    from biosuite.api import _load_api_dependencies

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith(("fastapi", "starlette", "pydantic", "slowapi")):
            raise ModuleNotFoundError("No module named 'fastapi'", name="fastapi")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(SystemExit) as excinfo:
        _load_api_dependencies()
    assert "pip install" in str(excinfo.value.code)


def test_open_job_executor_survives_the_api_dependency_guard(monkeypatch, capsys):
    """A base install must keep discovery/invoke alive when jobs are requested."""
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.endswith("api.job_executor"):
            raise SystemExit(
                "BioSuite API dependencies are not installed (missing: slowapi).")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert jobs_service.open_job_executor() is None
    assert "job service unavailable" in capsys.readouterr().err
