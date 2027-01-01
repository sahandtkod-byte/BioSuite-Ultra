"""Directory discovery and loading tests for the v8 plugin registry."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from biosuite.plugins import (
    PLUGIN_LOAD_FAILED,
    PluginError,
    PluginRegistry,
    discover_plugin_directories,
    discover_plugins,
    get_plugin_registry,
    load_plugin_from_directory,
)

PLUGIN_JSON = {
    "name": "sample",
    "version": "0.2.0",
    "description": "Sample local plugin.",
    "author": "BioSuite Ultra",
    "capabilities": [{
        "id": "ping",
        "title": "Ping",
        "summary": "Return pong.",
        "input_schema": {"type": "object", "properties": {}, "required": [],
                         "additionalProperties": False},
        "output_schema": {"type": "object", "properties": {"pong": {"type": "boolean"}},
                          "required": ["pong"], "additionalProperties": False},
        "handler": "ping",
    }],
    "ui": {"kind": "menu"},
}

PLUGIN_INIT = '''from biosuite.plugins import CapabilityPlugin


class Plugin(CapabilityPlugin):
    def ping(self):
        return {"pong": True}
'''


def _write_plugin(directory: Path, manifest=None, source=PLUGIN_INIT) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "plugin.json").write_text(
        json.dumps(manifest if manifest is not None else PLUGIN_JSON), encoding="utf-8")
    if source is not None:
        (directory / "__init__.py").write_text(source, encoding="utf-8")
    return directory


def test_discover_plugin_directories_orders_env_cwd_home_and_extra(monkeypatch, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    monkeypatch.setenv("BIOSUITE_PLUGIN_PATH", os.pathsep.join([str(first), "", str(second)]))
    cwd = Path.cwd()
    home = Path.home()

    directories = discover_plugin_directories(extra=[second, tmp_path / "third"])

    assert directories == [
        first, second, cwd / ".biosuite" / "plugins",
        home / ".biosuite" / "plugins", tmp_path / "third",
    ]


def test_discover_plugin_directories_defaults_to_cwd_and_home(monkeypatch):
    monkeypatch.delenv("BIOSUITE_PLUGIN_PATH", raising=False)
    directories = discover_plugin_directories()
    assert directories == [
        Path.cwd() / ".biosuite" / "plugins",
        Path.home() / ".biosuite" / "plugins",
    ]


def test_load_plugin_from_directory_imports_and_instantiates(tmp_path):
    directory = _write_plugin(tmp_path / "sample")
    manifest, plugin = load_plugin_from_directory(directory)
    assert manifest.name == "sample"
    assert plugin.manifest is manifest
    assert "biosuite_plugin_sample" in sys.modules
    assert plugin.ping() == {"pong": True}


def test_load_plugin_from_directory_requires_init_file(tmp_path):
    directory = _write_plugin(tmp_path / "noinit", source=None)
    with pytest.raises(PluginError, match="missing __init__.py") as excinfo:
        load_plugin_from_directory(directory)
    assert excinfo.value.code == PLUGIN_LOAD_FAILED


def test_load_plugin_from_directory_requires_plugin_class(tmp_path):
    directory = _write_plugin(tmp_path / "noclass", source="VALUE = 1\n")
    with pytest.raises(PluginError, match="must define a Plugin class"):
        load_plugin_from_directory(directory)

    directory = _write_plugin(tmp_path / "notsubclass", source="class Plugin:\n    pass\n")
    with pytest.raises(PluginError, match="must define a Plugin class"):
        load_plugin_from_directory(directory)


def test_load_plugin_from_directory_reports_import_and_constructor_errors(tmp_path):
    directory = _write_plugin(tmp_path / "broken", source="raise RuntimeError('import boom')\n")
    with pytest.raises(PluginError, match="failed to load"):
        load_plugin_from_directory(directory)
    assert "biosuite_plugin_broken" not in sys.modules

    directory = _write_plugin(
        tmp_path / "badinit",
        source=("from biosuite.plugins import CapabilityPlugin\n"
                "class Plugin(CapabilityPlugin):\n"
                "    def __init__(self):\n"
                "        raise TypeError('no manifest argument')\n"))
    with pytest.raises(PluginError, match="failed to load"):
        load_plugin_from_directory(directory)
    assert "biosuite_plugin_badinit" not in sys.modules


def test_load_plugin_from_directory_reports_unloadable_specs(tmp_path, monkeypatch):
    directory = _write_plugin(tmp_path / "sample")
    monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda *a, **k: None)
    with pytest.raises(PluginError, match="cannot load"):
        load_plugin_from_directory(directory)

    class LoaderlessSpec:
        loader = None

    monkeypatch.setattr(
        importlib.util, "spec_from_file_location", lambda *a, **k: LoaderlessSpec())
    with pytest.raises(PluginError, match="cannot load"):
        load_plugin_from_directory(directory)


def test_discover_plugins_loads_valid_and_reports_broken_directories(tmp_path):
    root = tmp_path / "plugins"
    _write_plugin(root / "good")
    _write_plugin(root / "brokenjson", manifest={})
    _write_plugin(root / "noinit", source=None)
    (root / "notaplugin").mkdir(parents=True)
    (root / "stray.txt").write_text("not a plugin directory", encoding="utf-8")
    registry = PluginRegistry()

    report = discover_plugins(registry, directories=[root, tmp_path / "missing"])

    assert [manifest.name for manifest in report.loaded] == ["sample"]
    assert sorted(f["directory"].split(os.sep)[-1] for f in report.failures) == [
        "brokenjson", "noinit"]
    assert all(f["error"]["error"]["code"] for f in report.failures)
    assert [d.id for d in registry.list_capabilities()] == ["plugin.sample.ping"]
    payload = report.to_dict()
    assert payload["loaded"][0]["name"] == "sample"
    assert len(payload["failures"]) == 2
    assert json.dumps(payload)


def test_discover_plugins_records_duplicate_plugin_names_as_failures(tmp_path):
    root = tmp_path / "plugins"
    _write_plugin(root / "first")
    _write_plugin(root / "second")
    registry = PluginRegistry()
    report = discover_plugins(registry, directories=[root])
    assert [manifest.name for manifest in report.loaded] == ["sample"]
    assert len(report.failures) == 1
    assert report.failures[0]["error"]["error"]["code"] == PLUGIN_LOAD_FAILED


def test_default_registry_registers_the_builtin_ml_plugin_and_refreshes():
    first = get_plugin_registry()
    assert first is get_plugin_registry()
    assert [p["name"] for p in first.list_plugins()] == ["ml"]
    refreshed = get_plugin_registry(refresh=True)
    assert refreshed is not first
    assert [d.id for d in refreshed.list_capabilities()] == [
        "plugin.ml.list_models", "plugin.ml.predict_sequence"]
