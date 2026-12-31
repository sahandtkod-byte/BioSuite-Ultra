"""Hot-reload watcher tests for local plugin directories."""
from __future__ import annotations

import json
import threading
import time

import pytest

from biosuite.plugins import PluginError, PluginRegistry, PluginWatcher
from biosuite.plugins import watcher as watcher_module

PLUGIN_JSON = {
    "name": "hot",
    "version": "0.1.0",
    "description": "Hot reload test plugin.",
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
}


def _source(value="True"):
    return (
        "from biosuite.plugins import CapabilityPlugin\n\n\n"
        "class Plugin(CapabilityPlugin):\n"
        f"    def ping(self):\n        return {{'pong': {value}}}\n")


def _write_plugin(directory, manifest=None, source=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "plugin.json").write_text(
        json.dumps(manifest if manifest is not None else PLUGIN_JSON), encoding="utf-8")
    (directory / "__init__.py").write_text(
        _source() if source is None else source, encoding="utf-8")
    return directory


def test_scan_loads_new_plugins_and_is_idempotent(tmp_path):
    root = tmp_path / "plugins"
    _write_plugin(root / "hot")
    registry = PluginRegistry()
    events = []
    watcher = PluginWatcher(registry, directories=[root], on_event=events.append)

    first = watcher.scan()
    assert [event["event"] for event in first] == ["loaded"]
    assert first[0]["plugin"] == "hot"
    assert registry.invoke("plugin.hot.ping") == {"pong": True}
    assert events == first

    assert watcher.scan() == []


def test_scan_reloads_a_changed_plugin_and_keeps_old_one_on_error(tmp_path):
    root = tmp_path / "plugins"
    directory = _write_plugin(root / "hot")
    registry = PluginRegistry()
    watcher = PluginWatcher(registry, directories=[root])
    assert [event["event"] for event in watcher.scan()] == ["loaded"]

    (directory / "__init__.py").write_text(_source("False"), encoding="utf-8")
    reloaded = watcher.scan()
    assert [event["event"] for event in reloaded] == ["reloaded"]
    assert registry.invoke("plugin.hot.ping") == {"pong": False}

    (directory / "__init__.py").write_text("raise RuntimeError('broken edit')\n",
                                           encoding="utf-8")
    errors = watcher.scan()
    assert [event["event"] for event in errors] == ["error"]
    assert errors[0]["error"]["code"] == "PLUGIN_LOAD_FAILED"
    assert registry.invoke("plugin.hot.ping") == {"pong": False}

    (directory / "__init__.py").write_text(_source("True"), encoding="utf-8")
    assert [event["event"] for event in watcher.scan()] == ["reloaded"]
    assert registry.invoke("plugin.hot.ping") == {"pong": True}


def test_scan_reports_a_broken_new_plugin_once_per_content(tmp_path):
    root = tmp_path / "plugins"
    _write_plugin(root / "broken", source="raise RuntimeError('bad')\n")
    registry = PluginRegistry()
    watcher = PluginWatcher(registry, directories=[root])
    first = watcher.scan()
    assert [event["event"] for event in first] == ["error"]
    assert watcher.scan() == []

    (root / "broken" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    second = watcher.scan()
    assert [event["event"] for event in second] == ["error"]
    assert second[0]["error"]["code"] == "PLUGIN_LOAD_FAILED"


def test_scan_unregisters_removed_plugins_and_ignores_broken_removals(tmp_path):
    root = tmp_path / "plugins"
    _write_plugin(root / "hot")
    _write_plugin(root / "broken", manifest={**PLUGIN_JSON, "name": "broken"},
                  source="raise RuntimeError('bad')\n")
    registry = PluginRegistry()
    watcher = PluginWatcher(registry, directories=[root])
    events = watcher.scan()
    assert sorted(event["event"] for event in events) == ["error", "loaded"]

    for path in (root / "broken").iterdir():
        path.unlink()
    (root / "broken").rmdir()
    removed_broken = watcher.scan()
    assert removed_broken == []

    for path in (root / "hot").iterdir():
        path.unlink()
    (root / "hot").rmdir()
    removed = watcher.scan()
    assert [event["event"] for event in removed] == ["removed"]
    assert removed[0]["plugin"] == "hot"
    assert registry.list_capabilities() == []


def test_scan_ignores_missing_roots_and_non_plugin_directories(tmp_path):
    root = tmp_path / "plugins"
    root.mkdir()
    (root / "not_a_plugin").mkdir()
    (root / "stray.txt").write_text("x", encoding="utf-8")
    registry = PluginRegistry()
    watcher = PluginWatcher(registry, directories=[root, tmp_path / "missing"])
    assert watcher.scan() == []


def test_scan_reports_fingerprint_errors(tmp_path, monkeypatch):
    root = tmp_path / "plugins"
    _write_plugin(root / "hot")
    registry = PluginRegistry()
    watcher = PluginWatcher(registry, directories=[root])

    def boom(path):
        raise OSError("permission denied")

    monkeypatch.setattr(watcher_module, "_fingerprint", boom)
    events = watcher.scan()
    assert [event["event"] for event in events] == ["error"]
    assert "permission denied" in events[0]["error"]


def test_scan_survives_register_and_unregister_errors(tmp_path):
    root = tmp_path / "plugins"
    _write_plugin(root / "hot")

    class _FakeRegistry:
        def __init__(self):
            self.fail_register = True
            self.fail_unregister = True

        def list_plugins(self):
            return []

        def register(self, plugin, *, directory=None):
            if self.fail_register:
                raise PluginError("PLUGIN_LOAD_FAILED", "register refused")
            return plugin.manifest

        def unregister(self, name):
            if self.fail_unregister:
                raise PluginError("CAPABILITY_NOT_FOUND", "gone")
            return None

    fake = _FakeRegistry()
    watcher = PluginWatcher(fake, directories=[root])
    failed = watcher.scan()
    assert [event["event"] for event in failed] == ["error"]
    assert "register refused" in failed[0]["error"]["message"]

    fake.fail_register = False
    watcher._state[str(root / "hot")]["fingerprint"] = "stale"
    assert [event["event"] for event in watcher.scan()] == ["loaded"]

    for path in (root / "hot").iterdir():
        path.unlink()
    (root / "hot").rmdir()
    removed = watcher.scan()
    assert [event["event"] for event in removed] == ["removed"]


def test_scan_uses_default_directories_when_none_given(tmp_path, monkeypatch):
    root = tmp_path / "plugins"
    _write_plugin(root / "hot")
    monkeypatch.setattr(watcher_module, "discover_plugin_directories", lambda: [root])
    registry = PluginRegistry()
    watcher = PluginWatcher(registry)
    assert [event["event"] for event in watcher.scan()] == ["loaded"]


def test_background_thread_runs_scan_and_stops_cleanly(tmp_path):
    root = tmp_path / "plugins"
    _write_plugin(root / "hot")
    registry = PluginRegistry()
    loaded = threading.Event()

    def on_event(event):
        if event["event"] == "loaded":
            loaded.set()

    watcher = PluginWatcher(registry, directories=[root], interval=0.05,
                            on_event=on_event)
    watcher.start()
    assert watcher.running is True
    watcher.start()  # already running: no second thread
    assert loaded.wait(10)
    watcher.stop()
    assert watcher.running is False
    watcher.stop()  # stopping an already stopped watcher is harmless
    assert watcher._thread is None


def test_watcher_can_stop_itself_from_an_event_callback(tmp_path):
    root = tmp_path / "plugins"
    _write_plugin(root / "hot")
    registry = PluginRegistry()
    holder = {}

    def on_event(_event):
        holder["watcher"].stop()

    watcher = PluginWatcher(registry, directories=[root], interval=0.05,
                            on_event=on_event)
    holder["watcher"] = watcher
    watcher.start()
    deadline = time.monotonic() + 10
    while watcher.running and time.monotonic() < deadline:
        time.sleep(0.02)
    assert watcher.running is False
