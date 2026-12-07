"""In-process MCP protocol tests (coverage is counted, unlike the subprocess run)."""
import io
import json
import runpy
import time

import pytest

from biosuite.agent import jobs_service, mcp_server
from biosuite.agent.gateway import Gateway


@pytest.fixture
def server(tmp_path):
    executor = jobs_service.open_job_executor(tmp_path)
    srv = mcp_server.McpServer(Gateway(executor=executor))
    yield srv
    if executor is not None:
        executor.close()


def rpc(srv, method, params=None, message_id=1):
    message = {"jsonrpc": "2.0", "id": message_id, "method": method}
    if params is not None:
        message["params"] = params
    return srv.handle(message)


def initialize(srv, message_id=1, **params):
    params.setdefault("clientInfo", {"name": "pytest"})
    return rpc(srv, "initialize", params, message_id)


def call_tool(srv, name, arguments=None, message_id=2):
    return rpc(srv, "tools/call", {"name": name, "arguments": arguments or {}},
               message_id)


def test_initialize_and_protocol_version_negotiation(server):
    result = initialize(server, protocolVersion="2025-03-26")["result"]
    assert result["protocolVersion"] == "2025-03-26"
    assert result["serverInfo"]["name"] == "biosuite-ultra"
    assert result["capabilities"]["tools"]["listChanged"] is False
    fallback = initialize(server, message_id=9, protocolVersion="1999-01-01")
    assert fallback["result"]["protocolVersion"] == mcp_server.DEFAULT_PROTOCOL_VERSION
    assert rpc(server, "ping")["result"] == {}


def test_tools_list_covers_curated_and_gateway_surfaces(server):
    initialize(server)
    names = [tool["name"] for tool in rpc(server, "tools/list")["result"]["tools"]]
    assert "invoke_capability" in names
    assert "sequence.gc_content" in names
    assert {"job_submit", "job_status", "job_result", "job_cancel"} <= set(names)


def test_generic_and_curated_invocation(server):
    initialize(server)
    generic = call_tool(server, "invoke_capability", {
        "capability_id": "sequence.gc_content", "arguments": {"seq": "ATCG."}})
    assert generic["result"]["structuredContent"]["result"] == 50.0
    curated = call_tool(server, "sequence.gc_content", {"seq": "ATCG"},
                        message_id=3)
    assert curated["result"]["structuredContent"]["result"] == 50.0
    bad = call_tool(server, "sequence.gc_content", {"seq": "ATCG", "extra": 1},
                    message_id=4)
    assert bad["result"]["isError"] is True


def test_search_describe_and_health(server):
    initialize(server)
    found = call_tool(server, "search_capabilities", {"query": "gc"})
    assert found["result"]["structuredContent"]["returned"] >= 1
    described = call_tool(server, "describe_capability",
                          {"capability_id": "sequence.gc_content"}, message_id=3)
    assert described["result"]["structuredContent"]["capability_id"] == (
        "sequence.gc_content")
    health = call_tool(server, "gateway_health", {}, message_id=4)
    assert health["result"]["structuredContent"]["catalog_total"] == 341


def test_tool_errors_are_structured(server):
    initialize(server)
    unknown = call_tool(server, "no_such_tool")
    assert unknown["error"]["code"] == -32602
    assert unknown["error"]["data"]["code_id"] == "UNKNOWN_TOOL"
    missing = rpc(server, "tools/call", {"arguments": {}}, message_id=3)
    assert missing["error"]["code"] == -32602
    not_object = rpc(server, "tools/call", {"name": "gateway_health",
                                            "arguments": []}, message_id=4)
    assert not_object["error"]["code"] == -32602


def test_resources_are_readable(server):
    initialize(server)
    listed = rpc(server, "resources/list")["result"]["resources"]
    assert len(listed) == 3
    for uri in ("biosuite://catalog/manifest", "biosuite://agent/descriptors",
                "biosuite://health"):
        payload = rpc(server, "resources/read", {"uri": uri})["result"]["contents"][0]
        assert json.loads(payload["text"])
    assert rpc(server, "resources/read", {"uri": "biosuite://nope"})["error"]["code"] == -32602


def test_job_lifecycle_in_process(server):
    initialize(server)
    submitted = call_tool(server, "job_submit", {
        "capability_id": "alignment.needleman_wunsch",
        "arguments": {"seq1": "ATGCGTACGTAGCTA", "seq2": "ATGCGTACGTAGCTG"},
    })["result"]["structuredContent"]
    assert submitted["state"] in ("queued", "running", "succeeded")
    deadline = time.monotonic() + 30
    state = submitted
    while time.monotonic() < deadline:
        state = call_tool(server, "job_status", {"job_id": submitted["id"]},
                          message_id=3)["result"]["structuredContent"]
        if state["state"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)
    assert state["state"] == "succeeded", state
    result = call_tool(server, "job_result", {"job_id": submitted["id"]},
                       message_id=4)["result"]["structuredContent"]
    assert result["result"]
    cancelled = call_tool(server, "job_cancel", {"job_id": submitted["id"]},
                          message_id=5)
    assert cancelled["result"]["structuredContent"]["error"]["code"] == (
        "JOB_NOT_CANCELLABLE")
    unsupported = call_tool(server, "job_submit", {
        "capability_id": "sequence.gc_content", "arguments": {"seq": "ATCG"}},
        message_id=6)
    assert unsupported["result"]["structuredContent"]["error"]["code"] == (
        "CAPABILITY_UNSUPPORTED")


def test_job_tools_without_a_job_service_are_structured(tmp_path):
    srv = mcp_server.McpServer(Gateway())
    initialize(srv)
    response = call_tool(srv, "job_status", {"job_id": "missing"})
    assert response["result"]["structuredContent"]["error"]["code"] == "JOB_NOT_FOUND"


def test_protocol_errors_and_notifications(server):
    assert server.handle(["not", "an", "object"])["error"]["code"] == -32600
    assert server.handle({"jsonrpc": "2.0", "id": 1})["error"]["code"] == -32600
    assert server.handle({"jsonrpc": "2.0", "id": 1, "method": "ping",
                          "params": []})["error"]["code"] == -32600
    assert server.handle({"jsonrpc": "2.0", "method": "ping"}) is None
    assert server.handle({"jsonrpc": "2.0", "id": 2, "method": "nope"})["error"]["code"] == -32601


def test_serve_loop_handles_parse_error_and_internal_error(server, monkeypatch):
    stdin = io.StringIO("{bad json\n\n" + json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n")
    stdout, stderr = io.StringIO(), io.StringIO()
    assert server.serve(stdin, stdout, stderr) == 0
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert lines[0]["error"]["code"] == -32700
    assert lines[1]["result"] == {}

    def explode(_message):
        raise RuntimeError("boom")

    monkeypatch.setattr(server, "handle", explode)
    stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 2,
                                    "method": "ping"}) + "\n")
    stdout, stderr = io.StringIO(), io.StringIO()
    server.serve(stdin, stdout, stderr)
    assert json.loads(stdout.getvalue())["error"]["code"] == -32603
    assert "mcp internal error: RuntimeError: boom" in stderr.getvalue()


def test_token_authentication(server, monkeypatch):
    monkeypatch.setenv(mcp_server.TOKEN_ENV, "0123456789abcdef")
    denied = rpc(server, "initialize", {})
    assert denied["error"]["code"] == mcp_server.JSONRPC_APPLICATION_ERROR
    wrong = rpc(server, "initialize", {"token": "nope"}, message_id=2)
    assert wrong["error"]["code"] == mcp_server.JSONRPC_APPLICATION_ERROR
    accepted = rpc(server, "initialize", {"token": "0123456789abcdef"},
                   message_id=3)
    assert accepted["result"]["protocolVersion"]


def test_weak_token_refuses_to_start(monkeypatch):
    monkeypatch.setenv(mcp_server.TOKEN_ENV, "short")
    with pytest.raises(SystemExit):
        mcp_server.main([])


def test_main_serves_stdio_and_closes_the_job_executor(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOSUITE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BIOSUITE_AGENT_JOBS", str(tmp_path))
    requests = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "job_submit", "arguments": {
                        "capability_id": "alignment.needleman_wunsch",
                        "arguments": {"seq1": "ATCG", "seq2": "ATCG"}}}}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}),
    ]) + "\n"
    stdin, stdout, stderr = io.StringIO(requests), io.StringIO(), io.StringIO()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    monkeypatch.setattr("sys.stderr", stderr)
    assert mcp_server.main([]) == 0
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert responses[0]["result"]["serverInfo"]["name"] == "biosuite-ultra"
    assert responses[1]["result"]["structuredContent"]["id"]


def test_job_service_reports_a_busy_store(tmp_path):
    first = jobs_service.open_job_executor(tmp_path)
    assert first is not None
    try:
        assert jobs_service.open_job_executor(tmp_path) is None
    finally:
        first.close()
    reopened = jobs_service.open_job_executor(tmp_path)
    assert reopened is not None
    reopened.close()


def test_module_entry_points_exit_cleanly(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setattr("sys.stdout", io.StringIO())
    monkeypatch.setattr("sys.stderr", io.StringIO())
    for module in ("biosuite.mcp", "biosuite.agent.__main__"):
        with pytest.raises(SystemExit) as excinfo:
            runpy.run_module(module, run_name="__main__")
        assert excinfo.value.code == 0
