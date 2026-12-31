"""Agent-layer overlay tests for plugin and offline ML capabilities."""
from __future__ import annotations

import json

import pytest

from biosuite.agent import Gateway, invoker
from biosuite.agent.errors import AgentError
from biosuite.capabilities import plugin_overlay
from biosuite.plugins import CapabilityDescriptor, PluginError

PROMOTER = "TGGTGTTAACCTTACTATACTGGGCGGCCGGGGTTTGGCTATAAAGAACAAGTCTTTGCGCCCATAAATGTAGCCAGTGA"


def _descriptor(plugin="t", local_id="run", safety="read_only", schema=None):
    return CapabilityDescriptor(
        id=f"plugin.{plugin}.{local_id}",
        plugin=plugin,
        plugin_version="0.1.0",
        local_id=local_id,
        title=f"{local_id} title",
        summary=f"{local_id} summary",
        safety_class=safety,
        input_schema=schema if schema is not None else {
            "type": "object", "properties": {}, "required": [],
            "additionalProperties": False},
        output_schema={"type": "object", "properties": {}},
        ui={},
    )


class _FakeRegistry:
    def __init__(self, plugins, capabilities, invoke=None):
        self._plugins = plugins
        self._capabilities = capabilities
        self._invoke = invoke

    def list_plugins(self):
        return list(self._plugins)

    def list_capabilities(self):
        return list(self._capabilities)

    def invoke(self, capability_id, arguments=None):
        if self._invoke is not None:
            return self._invoke(capability_id, arguments)
        return {"ok": True}


def _plugin_row(name="t", dependencies=("numpy",), network=False):
    return {
        "name": name, "version": "0.1.0", "api_version": "8.0",
        "description": "fake plugin", "author": "BioSuite Ultra",
        "capabilities": [f"plugin.{name}.run"], "ui": {"kind": "none"},
        "permissions": {"fs_scope": "none", "network": network, "subprocess": False},
        "dependencies": list(dependencies),
    }


# ── descriptor projection ───────────────────────────────────────────────────

def test_overlay_projects_builtin_ml_capabilities_to_agent_descriptors():
    rows = plugin_overlay.plugin_descriptors()
    assert [row["capability_id"] for row in rows] == [
        "plugin.ml.list_models", "plugin.ml.predict_sequence"]
    predict = rows[1]
    assert predict["module"] == "plugin/ml"
    assert predict["function"] == "predict_sequence"
    assert predict["safety_class"] == "read_only"
    assert predict["invocation"] == "sync"
    assert predict["requires_packages"] == ["numpy"]
    assert predict["requires_tools"] == []
    assert predict["uses_network"] is False
    assert predict["required_inputs"] == ["sequence", "model"]
    assert predict["plugin"] == "ml"
    assert predict["plugin_version"] == "0.1.0"
    assert predict["engine_gate"] is False
    assert rows[0]["required_inputs"] == []


def test_plugin_descriptor_lookup_and_counts():
    assert plugin_overlay.plugin_descriptor("plugin.ml.list_models")["title"]
    with pytest.raises(KeyError):
        plugin_overlay.plugin_descriptor("plugin.ml.nope")
    assert plugin_overlay.plugin_ids() == [
        "plugin.ml.list_models", "plugin.ml.predict_sequence"]
    assert plugin_overlay.plugin_capability_count() == 2


def test_overlay_maps_safety_classes_permissions_and_odd_required_lists(monkeypatch):
    import biosuite.plugins as plugins

    network_cap = _descriptor(
        plugin="net", local_id="fetch", safety="network",
        schema={"type": "object", "properties": {}, "required": "seq",
                "additionalProperties": False})
    file_cap = _descriptor(plugin="net", local_id="write", safety="file_output",
                           schema={"type": "object", "properties": {},
                                   "additionalProperties": False})
    unsafe_cap = _descriptor(plugin="net", local_id="raw", safety="unsafe")
    registry = _FakeRegistry(
        [_plugin_row("net", dependencies=("numpy", "scipy"), network=True)],
        [network_cap, file_cap, unsafe_cap])
    monkeypatch.setattr(plugins, "get_plugin_registry", lambda: registry)

    rows = {row["function"]: row for row in plugin_overlay.plugin_descriptors()}
    assert rows["fetch"]["safety_class"] == "network_optional"
    assert rows["fetch"]["uses_network"] is True
    assert rows["fetch"]["required_inputs"] == []
    assert rows["fetch"]["requires_packages"] == ["numpy", "scipy"]
    assert rows["write"]["safety_class"] == "file_output"
    assert rows["write"]["required_inputs"] == []
    assert rows["raw"]["safety_class"] == "unsafe"


# ── invocation through the overlay ──────────────────────────────────────────

def test_invoke_plugin_capability_returns_an_agent_outcome():
    outcome = plugin_overlay.invoke_plugin_capability("plugin.ml.list_models")
    assert outcome["capability_id"] == "plugin.ml.list_models"

    outcome = plugin_overlay.invoke_plugin_capability("plugin.ml.list_models", {})
    assert outcome["capability_id"] == "plugin.ml.list_models"
    assert outcome["engine"] == "plugin"
    assert outcome["lossless"] is True
    assert outcome["safety_class"] == "read_only"
    assert outcome["elapsed_ms"] >= 0.0
    assert [m["name"] for m in outcome["result"]["models"]] == [
        "dna_promoter_kmer", "protein_hydrophobicity_kmer"]

    prediction = invoker.invoke_capability(
        "plugin.ml.predict_sequence",
        {"sequence": PROMOTER, "model": "dna_promoter_kmer"})
    assert prediction["result"]["label"] == "promoter_like"
    assert prediction["engine"] == "plugin"


def test_invoke_plugin_capability_reports_argument_errors():
    with pytest.raises(AgentError) as excinfo:
        plugin_overlay.invoke_plugin_capability("plugin.ml.nope", {})
    assert excinfo.value.code == "UNKNOWN_CAPABILITY"

    for bad_timeout in (0, -1, True, "5"):
        with pytest.raises(AgentError) as excinfo:
            plugin_overlay.invoke_plugin_capability(
                "plugin.ml.list_models", {}, timeout=bad_timeout)
        assert excinfo.value.code == "INVALID_ARGUMENTS"

    with pytest.raises(AgentError) as excinfo:
        plugin_overlay.invoke_plugin_capability("plugin.ml.list_models", ["x"])
    assert excinfo.value.code == "INVALID_ARGUMENTS"

    with pytest.raises(AgentError) as excinfo:
        invoker.invoke_capability("plugin.ml.predict_sequence", {"sequence": "ACGT"})
    assert excinfo.value.code == "INVALID_ARGUMENTS"
    assert excinfo.value.details["violations"]

    with pytest.raises(AgentError) as excinfo:
        invoker.invoke_capability(
            "plugin.ml.predict_sequence", {"sequence": "ACGTZZ", "model": "dna_promoter_kmer"})
    assert excinfo.value.code == "INVALID_ARGUMENTS"

    assert invoker.invoke_capability("plugin.ml.list_models", {}, timeout=5)["engine"] == "plugin"


def test_overlay_maps_plugin_failures_to_agent_error_codes(monkeypatch):
    import biosuite.plugins as plugins

    descriptor = _descriptor()

    def registry_raising(exc):
        return _FakeRegistry(
            [_plugin_row("t")], [descriptor],
            invoke=lambda _cid, _args: (_ for _ in ()).throw(exc))

    cases = [
        (PluginError("CAPABILITY_FAILED", "boom"), "EXECUTION_ERROR"),
        (PluginError("MANIFEST_INVALID", "bad schema"), "INVALID_ARGUMENTS"),
        (PluginError("PLUGIN_LOAD_FAILED", "bad load"), "EXECUTION_ERROR"),
        (PluginError("CAPABILITY_NOT_FOUND", "gone"), "UNKNOWN_CAPABILITY"),
    ]
    for error, expected in cases:
        monkeypatch.setattr(plugins, "get_plugin_registry", lambda e=error: registry_raising(e))
        with pytest.raises(AgentError) as excinfo:
            plugin_overlay.invoke_plugin_capability("plugin.t.run", {})
        assert excinfo.value.code == expected


def test_overlay_rejects_non_serializable_and_oversized_results(monkeypatch):
    import biosuite.plugins as plugins

    descriptor = _descriptor()
    monkeypatch.setattr(
        plugins, "get_plugin_registry",
        lambda: _FakeRegistry([_plugin_row("t")], [descriptor],
                              invoke=lambda _cid, _args: object()))
    with pytest.raises(AgentError) as excinfo:
        plugin_overlay.invoke_plugin_capability("plugin.t.run", {})
    assert excinfo.value.code == "RESULT_NOT_SERIALIZABLE"

    monkeypatch.setattr(
        plugins, "get_plugin_registry",
        lambda: _FakeRegistry([_plugin_row("t")], [descriptor],
                              invoke=lambda _cid, _args: "x" * 1_100_000))
    with pytest.raises(AgentError) as excinfo:
        plugin_overlay.invoke_plugin_capability("plugin.t.run", {})
    assert excinfo.value.code == "RESULT_TOO_LARGE"


# ── invoker integration ─────────────────────────────────────────────────────

def test_invoker_discovers_plugin_capabilities_in_iter_and_search():
    rows = invoker.iter_descriptors()
    assert len(rows) == 343
    assert [row["capability_id"] for row in rows[-2:]] == [
        "plugin.ml.list_models", "plugin.ml.predict_sequence"]

    found = invoker.search_capabilities("predict")
    assert "plugin.ml.predict_sequence" in [
        row["capability_id"] for row in found["capabilities"]]

    plugin_only = invoker.search_capabilities("", category="plugin")
    assert [row["capability_id"] for row in plugin_only["capabilities"]] == [
        "plugin.get_plugin_manager", "plugin.ml.list_models", "plugin.ml.predict_sequence"]

    deep = invoker.search_capabilities("", limit=50, offset=340)
    assert deep["returned"] == 3
    assert deep["total_matches"] == 343


def test_invoker_describes_and_rejects_plugin_capabilities():
    row = invoker.describe_capability("plugin.ml.predict_sequence")
    assert row["module"] == "plugin/ml"
    assert row["input_schema"]["required"] == ["sequence", "model"]
    with pytest.raises(AgentError) as excinfo:
        invoker.describe_capability("plugin.ml.nope")
    assert excinfo.value.code == "UNKNOWN_CAPABILITY"
    with pytest.raises(AgentError) as excinfo:
        invoker.invoke_capability("plugin.ml.list_models", {}, timeout=0)
    assert excinfo.value.code == "INVALID_ARGUMENTS"


def test_health_and_counts_report_the_plugin_overlay():
    health = invoker.gateway_health()
    assert health["catalog_total"] == 341
    assert health["plugin_total"] == 2
    assert health["plugin_capabilities"] == [
        "plugin.ml.list_models", "plugin.ml.predict_sequence"]
    assert invoker.capability_count() == (343, 308)


def test_gateway_routes_plugin_capabilities_through_discovery_and_invoke():
    gateway = Gateway()
    found = gateway.search("ml", limit=50)
    assert {row["capability_id"] for row in found["capabilities"]} >= {
        "plugin.ml.list_models", "plugin.ml.predict_sequence"}
    described = gateway.describe("plugin.ml.list_models")
    assert described["plugin"] == "ml"
    outcome = gateway.invoke("plugin.ml.list_models", {})
    assert outcome["engine"] == "plugin"
    assert json.loads(json.dumps(outcome))["result"]["models"]
