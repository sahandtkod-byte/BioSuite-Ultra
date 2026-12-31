"""Worker-isolation tests: subprocess execution, timeout, crash and memory limits."""
from __future__ import annotations

import io
import json
import os
import sys
import time
import types

import pytest

from biosuite.plugins import (
    CAPABILITY_CRASHED,
    CAPABILITY_FAILED,
    CAPABILITY_TIMEOUT,
    INVALID_ARGUMENTS,
    PluginError,
    PluginRegistry,
    load_plugin_from_directory,
)
from biosuite.plugins import worker as worker_module
from biosuite.plugins.worker import invoke_in_worker

ECHO_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}

HANDLERS = {
    "echo": "return {'text': text, 'pid': os.getpid()}",
    "crash": "os._exit(3)",
    "crash_noisy": "sys.stderr.write('last words'); sys.stderr.flush(); os._exit(4)",
    "sleep": "time.sleep(30)",
    "boom": "raise ValueError('bad input value')",
    "noisy": "print('debug noise'); print('more noise'); return {'text': text}",
    "nonserial": "return object()",
    "silent_exit": "sys.exit(0)",
}


def _manifest(name="isolated", timeout=10.0, memory=None, isolation="worker",
              handler=None, schema=None, handler_code=None):
    capabilities = []
    for cap_id, code in HANDLERS.items():
        if handler is not None and cap_id != handler:
            continue
        capabilities.append({
            "id": cap_id,
            "title": f"{cap_id} capability",
            "summary": "Worker test capability.",
            "input_schema": schema if schema is not None else ECHO_SCHEMA,
            "output_schema": {"type": "object", "properties": {},
                              "required": [], "additionalProperties": False},
            "handler": cap_id,
        })
    return {
        "name": name,
        "version": "0.1.0",
        "description": "Worker isolation test plugin.",
        "author": "BioSuite Ultra",
        "capabilities": capabilities,
        "isolation": isolation,
        "timeout_seconds": timeout,
        "memory_limit_mb": memory,
    }


def _write_plugin(directory, **manifest_kwargs):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "plugin.json").write_text(
        json.dumps(_manifest(**manifest_kwargs)), encoding="utf-8")
    handlers = "\n\n".join(
        f"    def {cap_id}(self, text=''):\n        {code}"
        for cap_id, code in HANDLERS.items())
    source = (
        "import os\nimport sys\nimport time\n\n"
        "from biosuite.plugins import CapabilityPlugin\n\n\n"
        "class Plugin(CapabilityPlugin):\n"
        + handlers + "\n")
    (directory / "__init__.py").write_text(source, encoding="utf-8")
    return directory


def _registered(directory):
    registry = PluginRegistry()
    manifest, plugin = load_plugin_from_directory(directory)
    registry.register(plugin, directory=directory)
    return registry


def test_worker_capability_runs_in_a_separate_process(tmp_path):
    directory = _write_plugin(tmp_path / "iso")
    registry = _registered(directory)
    result = registry.invoke("plugin.isolated.echo", {"text": "hi"})
    assert result["text"] == "hi"
    assert result["pid"] != os.getpid()


def test_worker_reports_handler_errors_as_capability_failed(tmp_path):
    registry = _registered(_write_plugin(tmp_path / "iso"))
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.isolated.boom", {"text": "x"})
    assert excinfo.value.code == CAPABILITY_FAILED
    assert "bad input value" in excinfo.value.message


def test_worker_validates_arguments_against_the_schema(tmp_path):
    registry = _registered(_write_plugin(tmp_path / "iso"))
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.isolated.echo", {})
    assert excinfo.value.code == INVALID_ARGUMENTS


def test_worker_ignores_plugin_stdout_noise(tmp_path):
    registry = _registered(_write_plugin(tmp_path / "iso"))
    assert registry.invoke("plugin.isolated.noisy", {"text": "clean"}) == {"text": "clean"}


def test_worker_serialises_non_json_results_as_errors(tmp_path):
    registry = _registered(_write_plugin(tmp_path / "iso"))
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.isolated.nonserial", {"text": "x"})
    assert excinfo.value.code == CAPABILITY_FAILED
    assert "JSON-serialisable" in excinfo.value.message


def test_worker_crash_does_not_take_the_parent_down(tmp_path):
    registry = _registered(_write_plugin(tmp_path / "iso"))
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.isolated.crash", {"text": "x"})
    assert excinfo.value.code == CAPABILITY_CRASHED
    assert "without a valid response" in excinfo.value.message

    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.isolated.crash_noisy", {"text": "x"})
    assert excinfo.value.code == CAPABILITY_CRASHED
    assert "last words" in excinfo.value.message


def test_worker_enforces_the_wall_clock_timeout(tmp_path):
    directory = _write_plugin(tmp_path / "slow", timeout=0.4)
    registry = _registered(directory)
    started = time.monotonic()
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.isolated.sleep", {"text": "x"})
    elapsed = time.monotonic() - started
    assert excinfo.value.code == CAPABILITY_TIMEOUT
    assert elapsed < 10


def test_worker_enforces_the_memory_limit(tmp_path, monkeypatch):
    directory = _write_plugin(tmp_path / "mem", memory=16, timeout=15.0)
    registry = _registered(directory)
    calls = []

    def fake_rss(pid):
        calls.append(pid)
        return 10**12 if len(calls) >= 2 else 1024

    monkeypatch.setattr(worker_module, "_process_rss_bytes", fake_rss)
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.isolated.sleep", {"text": "x"})
    assert excinfo.value.code == CAPABILITY_FAILED
    assert "memory limit" in excinfo.value.message


def test_invoke_in_worker_rejects_invalid_options(tmp_path):
    for bad_timeout in (0, -1, True, "5"):
        with pytest.raises(PluginError) as excinfo:
            invoke_in_worker(tmp_path, "plugin.x.y", {}, timeout=bad_timeout)
        assert excinfo.value.code == INVALID_ARGUMENTS
    with pytest.raises(PluginError) as excinfo:
        invoke_in_worker(tmp_path, "plugin.x.y", ["not", "a", "dict"])
    assert excinfo.value.code == INVALID_ARGUMENTS
    for bad_limit in (0, -5, True, "64"):
        with pytest.raises(PluginError) as excinfo:
            invoke_in_worker(tmp_path, "plugin.x.y", {}, memory_limit_mb=bad_limit)
        assert excinfo.value.code == INVALID_ARGUMENTS


def test_process_rss_helper_covers_all_sources(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert worker_module._process_rss_bytes(1) is None

    def raising_process(pid):
        raise RuntimeError("gone")

    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(Process=raising_process))
    assert worker_module._process_rss_bytes(1) is None

    fake = types.SimpleNamespace(
        Process=lambda pid: types.SimpleNamespace(
            memory_info=lambda: types.SimpleNamespace(rss=4096)))
    monkeypatch.setitem(sys.modules, "psutil", fake)
    assert worker_module._process_rss_bytes(1) == 4096


def test_parse_response_handles_malformed_and_valid_lines():
    assert worker_module._parse_response("") is None
    assert worker_module._parse_response("not json") is None
    assert worker_module._parse_response("[1, 2]") is None
    assert worker_module._parse_response('{"result": 1}') is None
    assert worker_module._parse_response('noise\n{"ok": true, "result": 7}\n') == {
        "ok": True, "result": 7}


def test_worker_reports_a_missing_plugin_directory(tmp_path):
    directory = _write_plugin(tmp_path / "gone")
    registry = _registered(directory)
    (directory / "plugin.json").unlink()
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.isolated.echo", {"text": "x"})
    assert excinfo.value.code == "MANIFEST_INVALID"


def test_worker_response_wraps_unexpected_errors(monkeypatch, tmp_path):
    from biosuite.plugins import registry as registry_module

    directory = _write_plugin(tmp_path / "iso")

    def explode(self, plugin, *, directory=None):
        raise RuntimeError("register exploded")

    monkeypatch.setattr(registry_module.PluginRegistry, "register", explode)
    response = worker_module.worker_response(str(directory), "plugin.isolated.echo",
                                             {"text": "x"})
    assert response["ok"] is False
    assert response["error"]["code"] == CAPABILITY_FAILED
    assert "register exploded" in response["error"]["message"]


def test_worker_main_handles_empty_and_malformed_requests(monkeypatch, tmp_path):
    directory = _write_plugin(tmp_path / "iso")
    for raw in ("", "{not json", "[1, 2]"):
        stdout = io.StringIO()
        monkeypatch.setattr(sys, "stdin", io.StringIO(raw))
        monkeypatch.setattr(sys, "stdout", stdout)
        assert worker_module.main(
            ["--plugin-dir", str(directory), "--capability", "plugin.isolated.echo"]) == 0
        payload = json.loads(stdout.getvalue())
        assert payload["ok"] is False
        assert payload["error"]["code"] == INVALID_ARGUMENTS

    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"arguments": {"text": "ok"}})))
    monkeypatch.setattr(sys, "stdout", stdout)
    assert worker_module.main(
        ["--plugin-dir", str(directory), "--capability", "plugin.isolated.echo"]) == 0
    payload = json.loads(stdout.getvalue())
    assert payload["ok"] is True
    assert payload["result"]["text"] == "ok"


def test_worker_parent_handles_error_envelopes_without_details(monkeypatch):
    class _FakeProcess:
        pid = 0
        returncode = 0

        def communicate(self, payload=None, timeout=None):
            return '{"ok": false}\n', ""

        def kill(self):
            return None

    monkeypatch.setattr(worker_module.subprocess, "Popen", lambda *a, **k: _FakeProcess())
    with pytest.raises(PluginError) as excinfo:
        invoke_in_worker("unused", "plugin.x.y", {})
    assert excinfo.value.code == CAPABILITY_FAILED
    assert excinfo.value.message == "worker reported an error"

    with pytest.raises(PluginError) as excinfo:
        invoke_in_worker("unused", "plugin.x.y", None)
    assert excinfo.value.code == CAPABILITY_FAILED


def test_worker_exit_without_protocol_output_reports_a_crash(tmp_path):
    registry = _registered(_write_plugin(tmp_path / "iso"))
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.isolated.silent_exit", {"text": "x"})
    assert excinfo.value.code == CAPABILITY_CRASHED
    assert "without a valid response" in excinfo.value.message


def test_worker_with_memory_limit_completes_when_within_budget(tmp_path):
    registry = _registered(_write_plugin(tmp_path / "memok", memory=512))
    assert registry.invoke("plugin.isolated.echo", {"text": "small"})["text"] == "small"


def test_worker_response_flags_non_serialisable_results(tmp_path):
    directory = _write_plugin(tmp_path / "iso")
    response = worker_module.worker_response(str(directory), "plugin.isolated.nonserial",
                                             {"text": "x"})
    assert response["ok"] is False
    assert response["error"]["code"] == CAPABILITY_FAILED
    assert "JSON-serialisable" in response["error"]["message"]

    with pytest.raises(PluginError) as excinfo:
        invoke_in_worker("unused", "plugin.x.y", None)
    assert excinfo.value.code == CAPABILITY_FAILED


def test_worker_exit_without_protocol_output_reports_a_crash(tmp_path):
    registry = _registered(_write_plugin(tmp_path / "iso"))
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.isolated.silent_exit", {"text": "x"})
    assert excinfo.value.code == CAPABILITY_CRASHED
    assert "without a valid response" in excinfo.value.message


def test_worker_with_memory_limit_completes_when_within_budget(tmp_path):
    registry = _registered(_write_plugin(tmp_path / "memok", memory=512))
    assert registry.invoke("plugin.isolated.echo", {"text": "small"})["text"] == "small"


def test_worker_response_flags_non_serialisable_results(tmp_path):
    directory = _write_plugin(tmp_path / "iso")
    response = worker_module.worker_response(str(directory), "plugin.isolated.nonserial",
                                             {"text": "x"})
    assert response["ok"] is False
    assert response["error"]["code"] == CAPABILITY_FAILED
    assert "JSON-serialisable" in response["error"]["message"]
