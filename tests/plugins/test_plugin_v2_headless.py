"""Headless guarantees and end-to-end built-in ML plugin tests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from biosuite.plugins import (
    INVALID_ARGUMENTS,
    PluginError,
    PluginRegistry,
    get_plugin_registry,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL = "primate_splice_site_kmer"
DONOR_SEQUENCE = "TTCTACTTCAGGCAGTGTCGTGGGCATCAGGTGAGTGAGTCAAGGCAGTGGGGAGGTAGC"
ACCEPTOR_SEQUENCE = "GTCTCTCTCTCTCTCTCTCTTTCTCTGCAGGTTCTCCCCATGACACCACCTGAACGTCTC"


def test_importing_the_plugin_package_is_headless():
    code = (
        "import sys, biosuite.plugins; "
        "heavy = [m for m in ('tkinter', 'customtkinter', 'matplotlib', 'numpy', 'sklearn') "
        "if m in sys.modules]; print(heavy)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=str(REPO_ROOT),
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_default_registry_manifest_is_json_ready_and_lists_ml_capabilities():
    registry = get_plugin_registry(refresh=True)
    central = registry.manifest()
    assert central["api_version"] == "8.0"
    assert [p["name"] for p in central["plugins"]] == ["ml"]
    ids = [capability["id"] for capability in central["capabilities"]]
    assert ids == ["plugin.ml.list_models", "plugin.ml.predict_sequence"]
    assert json.loads(json.dumps(central)) == central


def test_builtin_ml_plugin_lists_models_with_cards():
    registry = get_plugin_registry(refresh=True)
    result = registry.invoke("plugin.ml.list_models", {})
    names = [model["name"] for model in result["models"]]
    assert names == [MODEL]
    for model in result["models"]:
        assert set(model["card"]) >= {"training_data", "metrics", "limitations", "license"}
        assert len(model["labels"]) == 2
        assert "UCI Machine Learning Repository" in model["card"]["training_data"]


def test_builtin_ml_plugin_predicts_donor_and_acceptor_junctions():
    registry = get_plugin_registry(refresh=True)
    donor = registry.invoke("plugin.ml.predict_sequence",
                            {"sequence": DONOR_SEQUENCE, "model": MODEL})
    assert donor["label"] == "donor"
    assert donor["model"] == MODEL
    assert 0.5 <= donor["probability"] <= 1.0
    assert donor["abstained"] is False
    assert set(donor["scores"]) == {"acceptor", "donor"}

    acceptor = registry.invoke(
        "plugin.ml.predict_sequence",
        {"sequence": ACCEPTOR_SEQUENCE, "model": MODEL})
    assert acceptor["label"] == "acceptor"


def test_builtin_ml_plugin_reports_bad_inputs_as_invalid_arguments():
    registry = get_plugin_registry(refresh=True)
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.ml.predict_sequence",
                        {"sequence": DONOR_SEQUENCE, "model": "no_such_model"})
    assert excinfo.value.code == INVALID_ARGUMENTS

    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.ml.predict_sequence",
                        {"sequence": "ACGTZZZZ", "model": MODEL})
    assert excinfo.value.code == INVALID_ARGUMENTS

    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.ml.predict_sequence", {"sequence": DONOR_SEQUENCE})
    assert excinfo.value.code == INVALID_ARGUMENTS


def test_an_interface_can_register_extra_capabilities_without_touching_core():
    from biosuite.plugins import CapabilityPlugin, PluginCapability, PluginManifest

    class Counter(CapabilityPlugin):
        manifest = PluginManifest(
            name="counter", version="0.1.0", description="Counts letters.",
            author="BioSuite Ultra",
            capabilities=(PluginCapability(
                id="count", title="Count letters", summary="Count characters.",
                input_schema={"type": "object", "properties": {"text": {"type": "string"}},
                              "required": ["text"], "additionalProperties": False},
                output_schema={"type": "object", "properties": {"length": {"type": "integer"}},
                               "required": ["length"], "additionalProperties": False},
                handler="count"),),
        )

        def count(self, text):
            return {"length": len(text)}

    registry = PluginRegistry()
    registry.register_class(Counter)
    assert registry.invoke("plugin.counter.count", {"text": "ACGT"}) == {"length": 4}
    descriptors = [d.to_dict() for d in registry.list_capabilities()]
    assert descriptors[0]["plugin"] == "counter"
    assert json.dumps(registry.manifest())
