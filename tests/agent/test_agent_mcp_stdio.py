"""MCP over stdio, exercised by a real client in a subprocess.

The client speaks newline-delimited JSON-RPC exactly as an MCP client does; no
part of the server is imported into the test process for the protocol cases.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from biosuite.agent.mcp_server import (GATEWAY_TOOLS, McpServer,
                                       SUPPORTED_PROTOCOL_VERSIONS)

REPO_ROOT = Path(__file__).resolve().parents[2]


class McpProcess:
    def __init__(self, env_extra=None):
        env = dict(os.environ)
        env.update(env_extra or {})
        env.pop("BIOSUITE_AGENT_TOKEN", None)
        if env_extra and "BIOSUITE_AGENT_TOKEN" in env_extra:
            env["BIOSUITE_AGENT_TOKEN"] = env_extra["BIOSUITE_AGENT_TOKEN"]
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "biosuite.mcp"],
            cwd=str(REPO_ROOT), env=env, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE)
        self.next_id = 0

    def send(self, method, params=None, *, message_id=None, wait=True):
        if message_id is None:
            self.next_id += 1
            message_id = self.next_id
        message = {"jsonrpc": "2.0", "id": message_id, "method": method}
        if params is not None:
            message["params"] = params
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        if not wait:
            return message_id
        return json.loads(self.proc.stdout.readline())

    def notify(self, method, params=None):
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def raw(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def call_tool(self, name, arguments):
        return self.send("tools/call", {"name": name, "arguments": arguments})

    def close(self, timeout=20):
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=timeout)
        finally:
            self.proc.kill()


@pytest.fixture()
def mcp(tmp_path):
    client = McpProcess({"BIOSUITE_DATA_DIR": str(tmp_path)})
    yield client
    client.close()


def initialize(client, version="2025-06-18"):
    response = client.send("initialize", {"protocolVersion": version,
                                          "clientInfo": {"name": "pytest"}})
    client.notify("notifications/initialized")
    return response


# ── handshake and listing ───────────────────────────────────────────────────

def test_initialize_handshake(mcp):
    response = initialize(mcp)
    assert response["result"]["protocolVersion"] == "2025-06-18"
    assert response["result"]["serverInfo"]["name"] == "biosuite-ultra"
    assert response["result"]["capabilities"]["tools"]["listChanged"] is False


def test_unknown_protocol_version_falls_back_to_the_newest(mcp):
    response = initialize(mcp, version="1999-01-01")
    assert response["result"]["protocolVersion"] == SUPPORTED_PROTOCOL_VERSIONS[0]


def test_tools_list_has_curated_tools_and_the_gateway(mcp):
    initialize(mcp)
    tools = mcp.send("tools/list", {})["result"]["tools"]
    names = [tool["name"] for tool in tools]
    assert "sequence.gc_content" in names
    assert {"search_capabilities", "describe_capability", "invoke_capability",
            "job_submit", "job_status", "job_result", "job_cancel",
            "gateway_health"} <= set(names)
    assert len(names) == 4 + len(GATEWAY_TOOLS)
    for tool in tools:
        assert tool["inputSchema"]["type"] == "object"
        if "outputSchema" in tool:
            assert tool["outputSchema"]["type"] == "object"
            assert tool["outputSchema"]["properties"]["result"]


def test_search_and_describe_over_the_protocol(mcp):
    initialize(mcp)
    found = mcp.call_tool("search_capabilities", {"query": "gc", "limit": 3})
    payload = found["result"]["structuredContent"]
    assert found["result"]["isError"] is False
    assert any(row["capability_id"] == "sequence.gc_content"
               for row in payload["capabilities"])
    described = mcp.call_tool("describe_capability",
                              {"capability_id": "sequence.gc_content"})
    assert described["result"]["structuredContent"]["input_schema"]["required"] == ["seq"]


def test_invoke_over_the_protocol(mcp):
    initialize(mcp)
    response = mcp.call_tool("invoke_capability",
                             {"capability_id": "sequence.gc_content",
                              "arguments": {"seq": "ATCG-"}})
    payload = response["result"]["structuredContent"]
    assert payload["result"] == 50.0
    assert response["result"]["content"][0]["type"] == "text"


def test_curated_tool_call_uses_the_same_validator(mcp):
    initialize(mcp)
    ok = mcp.call_tool("sequence.gc_content", {"seq": "ATCG"})
    assert ok["result"]["structuredContent"]["result"] == 50.0
    bad = mcp.call_tool("sequence.gc_content", {"seq": "ATCG", "extra": 1})
    assert bad["result"]["isError"] is True
    assert bad["result"]["structuredContent"]["error"]["code"] == "INVALID_ARGUMENTS"


def test_gateway_health_is_available_as_a_tool(mcp):
    initialize(mcp)
    health = mcp.call_tool("gateway_health", {})["result"]["structuredContent"]
    assert health["catalog_total"] == 341


# ── jobs ────────────────────────────────────────────────────────────────────

def test_job_lifecycle_over_the_protocol(mcp):
    initialize(mcp)
    submitted = mcp.call_tool("job_submit", {
        "capability_id": "alignment.needleman_wunsch",
        "arguments": {"seq1": "ATGCGTACGTAGCTA", "seq2": "ATGCGTACGTAGCTG"},
    })["result"]["structuredContent"]
    assert submitted["state"] in ("queued", "running", "succeeded")

    deadline = time.monotonic() + 30
    state = submitted
    while time.monotonic() < deadline:
        state = mcp.call_tool("job_status",
                              {"job_id": submitted["id"]})["result"]["structuredContent"]
        if state["state"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)
    assert state["state"] == "succeeded", state

    result = mcp.call_tool("job_result",
                           {"job_id": submitted["id"]})["result"]["structuredContent"]
    assert result["result"]

    terminal = mcp.call_tool("job_cancel", {"job_id": submitted["id"]})
    assert terminal["result"]["isError"] is True
    assert terminal["result"]["structuredContent"]["error"]["code"] == (
        "JOB_NOT_CANCELLABLE")


def test_job_of_an_unsupported_capability_is_refused(mcp):
    initialize(mcp)
    response = mcp.call_tool("job_submit", {
        "capability_id": "sequence.gc_content", "arguments": {"seq": "ATCG"}})
    assert response["result"]["isError"] is True
    assert response["result"]["structuredContent"]["error"]["code"] == (
        "CAPABILITY_UNSUPPORTED")


def test_unknown_job_is_a_structured_error(mcp):
    initialize(mcp)
    response = mcp.call_tool("job_status", {"job_id": "missing"})
    assert response["result"]["structuredContent"]["error"]["code"] == "JOB_NOT_FOUND"


# ── protocol errors and discipline ──────────────────────────────────────────

def test_malformed_json_is_a_parse_error(mcp):
    response = mcp.raw("{not json")
    assert response["error"]["code"] == -32700
    assert response["id"] is None


def test_unknown_method_and_unknown_tool(mcp):
    initialize(mcp)
    unknown = mcp.send("tools/nope", {})
    assert unknown["error"]["code"] == -32601
    bad_tool = mcp.call_tool("no_such_tool", {})
    assert bad_tool["error"]["code"] == -32602
    assert bad_tool["error"]["data"]["code_id"] == "UNKNOWN_TOOL"


def test_unknown_capability_and_unavailable_engine_are_tool_errors(mcp):
    initialize(mcp)
    unknown = mcp.call_tool("invoke_capability",
                            {"capability_id": "no.such", "arguments": {}})
    assert unknown["result"]["structuredContent"]["error"]["code"] == (
        "UNKNOWN_CAPABILITY")
    unsafe = mcp.call_tool("invoke_capability",
                           {"capability_id": "utils.save_config", "arguments": {}})
    assert unsafe["result"]["structuredContent"]["error"]["code"] == "SAFETY_REFUSED"


def test_resources_list_and_read(mcp):
    initialize(mcp)
    uris = [row["uri"] for row in mcp.send("resources/list", {})["result"]["resources"]]
    assert uris == ["biosuite://catalog/manifest", "biosuite://agent/descriptors",
                    "biosuite://health"]
    manifest = mcp.send("resources/read",
                        {"uri": "biosuite://catalog/manifest"})["result"]["contents"][0]
    assert json.loads(manifest["text"])["total"] == 341
    descriptors = mcp.send("resources/read", {
        "uri": "biosuite://agent/descriptors"})["result"]["contents"][0]
    summary = json.loads(descriptors["text"])
    assert summary["catalog_total"] == 341
    assert summary["safety_classes"]["unsafe"] >= 1
    missing = mcp.send("resources/read", {"uri": "biosuite://nope"})
    assert missing["error"]["data"]["code_id"] == "UNKNOWN_RESOURCE"


def test_stdout_carries_protocol_messages_only(tmp_path):
    """Every stdout line is JSON; import-time logging stays on stderr."""
    script = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18"}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "invoke_capability",
                               "arguments": {"capability_id": "sequence.gc_content",
                                             "arguments": {"seq": "ATCG"}}}}),
    ]) + "\n"
    env = dict(os.environ)
    env["BIOSUITE_DATA_DIR"] = str(tmp_path)
    env.pop("BIOSUITE_AGENT_TOKEN", None)
    completed = subprocess.run([sys.executable, "-m", "biosuite.mcp"],
                               cwd=str(REPO_ROOT), env=env, input=script,
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr[-2000:]
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) == 3
    for line in lines:
        assert json.loads(line)["jsonrpc"] == "2.0"


# ── local token (fail closed) ───────────────────────────────────────────────

def test_configured_token_is_required_for_initialize(tmp_path):
    token = "s" * 24
    client = McpProcess({"BIOSUITE_DATA_DIR": str(tmp_path),
                         "BIOSUITE_AGENT_TOKEN": token})
    try:
        refused = client.send("initialize", {"protocolVersion": "2025-06-18"})
        assert refused["error"]["data"]["code_id"] == "UNAUTHORIZED"
        accepted = client.send("initialize", {"protocolVersion": "2025-06-18",
                                              "token": token})
        assert accepted["result"]["serverInfo"]["name"] == "biosuite-ultra"
    finally:
        client.close()


def test_a_weak_token_refuses_to_start(tmp_path):
    client = McpProcess({"BIOSUITE_DATA_DIR": str(tmp_path),
                         "BIOSUITE_AGENT_TOKEN": "short"})
    try:
        client.proc.stdin.close()
        assert client.proc.wait(timeout=20) != 0
        assert "at least 16 characters" in client.proc.stderr.read()
    finally:
        client.close()


# ── in-process protocol details ─────────────────────────────────────────────

def test_notifications_get_no_response():
    server = McpServer()
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_invalid_message_shapes_are_rejected_in_process():
    server = McpServer()
    assert server.handle([])["error"]["code"] == -32600
    assert server.handle({"id": 1})["error"]["code"] == -32600
    assert server.handle({"id": 2, "method": "ping", "params": []})["error"][
        "code"] == -32600
    assert server.handle({"id": 3, "method": "tools/call",
                          "params": {"name": ""}})["error"]["code"] == -32602
    assert server.handle({"id": 4, "method": "tools/call",
                          "params": {"name": "invoke_capability",
                                     "arguments": []}})["error"]["code"] == -32602


def test_required_string_arguments_are_checked():
    server = McpServer()
    response = server.handle({"id": 1, "method": "tools/call", "params": {
        "name": "describe_capability", "arguments": {}}})
    assert response["result"]["isError"] is True
    assert response["result"]["structuredContent"]["error"]["code"] == (
        "INVALID_ARGUMENTS")


def test_curated_schemas_are_validated_strictly(monkeypatch):
    """A curated schema that is itself invalid is a bug, not a silent pass."""
    from biosuite.agent import mcp_server
    from biosuite.agent.validation import SchemaError

    name = sorted(mcp_server._CURATED_IDS)[0]
    monkeypatch.setitem(mcp_server.MCP_INPUT_SCHEMAS, name, {
        "type": "object", "additionalProperties": False, "bogus": 1})
    with pytest.raises(SchemaError):
        McpServer()._curated(name, {})
