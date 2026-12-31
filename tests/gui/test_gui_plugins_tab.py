"""Plugins & Offline ML tab: schema-driven form, invocation and model listing."""
from __future__ import annotations

import json
import threading
import types

import customtkinter as ctk
import pytest

from biosuite import gui as gui_pkg  # noqa: F401  (keeps the gui package importable)
from biosuite.gui import main_window
from biosuite.plugins import CapabilityDescriptor

PROMOTER = "TGGTGTTAACCTTACTATACTGGGCGGCCGGGGTTTGGCTATAAAGAACAAGTCTTTGCGCCCATAAATGTAGCCAGTGA"


@pytest.fixture(autouse=True)
def inline_worker_threads(monkeypatch):
    class _Inline(threading.Thread):
        def start(self):
            self._target(*self._args, **self._kwargs)

    monkeypatch.setattr(main_window, "threading",
                        types.SimpleNamespace(Thread=_Inline, Event=threading.Event,
                                              Lock=threading.Lock))


@pytest.fixture(autouse=True)
def restore_plugins_tab(gui_app):
    original_descriptors = dict(gui_app._plugin_descriptors)
    original_capability = gui_app._plugin_capability_menu.get()
    yield
    gui_app._plugin_descriptors = original_descriptors
    gui_app._plugin_capability_menu.set(original_capability)
    gui_app._plugins_select_capability(original_capability)


def _rich_descriptor():
    schema = {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["fast", "accurate"]},
            "flag": {"type": "boolean"},
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "payload": {"type": "object"},
            "items": {"type": "array"},
            "name": {"type": "string"},
            "weird": [],
        },
        "required": ["name"],
        "additionalProperties": False,
    }
    return CapabilityDescriptor(
        id="plugin.test.rich", plugin="test", plugin_version="0.1.0", local_id="rich",
        title="Rich capability", summary="Exercises every schema type.",
        safety_class="read_only", input_schema=schema,
        output_schema={"type": "object", "properties": {}}, ui={})


def test_plugins_tab_is_registered_with_sidebar_and_default_capability(gui_app):
    assert "plugins" in gui_app.frames
    assert "plugins" in gui_app.sidebar_buttons
    assert gui_app.sidebar_buttons["plugins"].cget("text").strip() == "Plugins & Offline ML"
    assert set(gui_app._plugin_descriptors) == {
        "plugin.ml.list_models", "plugin.ml.predict_sequence"}
    assert gui_app._plugin_capability_menu.get() == "plugin.ml.list_models"
    assert gui_app._plugin_summary.cget("text") == "List the built-in k-mer models with their model cards."
    assert gui_app._plugin_inputs == {}


def test_plugins_refresh_models_lists_builtin_models(gui_app):
    gui_app._plugins_refresh_models()
    text = gui_app._plugin_models.get("1.0", "end")
    assert "dna_promoter_kmer 0.1.0" in text
    assert "protein_hydrophobicity_kmer 0.1.0" in text
    assert "accuracy: 0.9625" in text


def test_plugins_refresh_models_handles_an_empty_registry(gui_app, monkeypatch):
    import biosuite.ml as ml

    monkeypatch.setattr(ml, "get_model_registry",
                        lambda: types.SimpleNamespace(list_models=lambda: []))
    gui_app._plugins_refresh_models()
    assert gui_app._plugin_models.get("1.0", "end").strip() == "No offline models available."


def test_selecting_capability_builds_schema_form_and_runs_prediction(gui_app):
    gui_app._plugin_capability_menu.set("plugin.ml.predict_sequence")
    gui_app._plugins_select_capability("plugin.ml.predict_sequence")
    assert set(gui_app._plugin_inputs) == {"sequence", "model"}
    assert isinstance(gui_app._plugin_inputs["sequence"][1], ctk.CTkEntry)

    gui_app._plugin_inputs["sequence"][1].insert(0, PROMOTER)
    gui_app._plugin_inputs["model"][1].insert(0, "dna_promoter_kmer")
    gui_app._plugins_run()

    payload = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert payload["label"] == "promoter_like"
    assert payload["model"] == "dna_promoter_kmer"
    assert gui_app.status_bar.cget("text").strip().startswith("Ready")


def test_plugins_run_reports_plugin_errors_and_generic_failures(gui_app, monkeypatch):
    gui_app._plugin_capability_menu.set("plugin.ml.predict_sequence")
    gui_app._plugins_select_capability("plugin.ml.predict_sequence")
    gui_app._plugin_inputs["sequence"][1].insert(0, PROMOTER)
    gui_app._plugins_run()
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert error["error"]["code"] == "INVALID_ARGUMENTS"

    import biosuite.plugins as plugins

    def explode(_capability_id, _arguments):
        raise RuntimeError("boom")

    monkeypatch.setattr(plugins, "get_plugin_registry",
                        lambda: types.SimpleNamespace(invoke=explode))
    gui_app._plugins_run()
    assert "Error: boom" in gui_app._plugin_result.get("1.0", "end")


def test_plugins_run_without_a_selected_capability(gui_app):
    gui_app._plugin_capability_menu.set("(no capabilities)")
    gui_app._plugins_run()
    assert gui_app._plugin_result.get("1.0", "end").strip() == "No capability selected."


def test_plugins_select_unknown_capability_shows_placeholder(gui_app):
    gui_app._plugins_select_capability("plugin.ml.nope")
    assert gui_app._plugin_inputs == {}
    assert gui_app._plugin_summary.cget("text") == "No plugin capability selected."


def test_initial_capability_helper_handles_empty_and_sorted_inputs():
    assert gui_app_initial({}) is None
    assert gui_app_initial({"plugin.b.x": 1, "plugin.a.y": 2}) == "plugin.a.y"


def gui_app_initial(descriptors):
    from biosuite.gui.tabs.plugins import PluginsTabMixin
    return PluginsTabMixin._plugins_initial_capability(descriptors)


def test_schema_form_supports_enum_boolean_numeric_and_json_fields(gui_app):
    gui_app._plugin_descriptors["plugin.test.rich"] = _rich_descriptor()
    gui_app._plugins_select_capability("plugin.test.rich")
    assert set(gui_app._plugin_inputs) == {
        "mode", "flag", "count", "ratio", "payload", "items", "name", "weird"}
    mode_widget = gui_app._plugin_inputs["mode"][1]
    flag_widget = gui_app._plugin_inputs["flag"][1]
    assert isinstance(mode_widget, ctk.CTkOptionMenu)
    assert isinstance(flag_widget, ctk.CTkSwitch)

    mode_widget.set("accurate")
    flag_widget.select()
    for field, value in (("count", "3"), ("ratio", "1.5"),
                         ("payload", '{"k": 1}'), ("items", "[1, 2]"),
                         ("name", "x"), ("weird", "raw")):
        gui_app._plugin_inputs[field][1].insert(0, value)
    assert gui_app._plugins_collect_arguments() == {
        "mode": "accurate", "flag": True, "count": 3, "ratio": 1.5,
        "payload": {"k": 1}, "items": [1, 2], "name": "x", "weird": "raw"}

    for field in ("count", "ratio", "payload", "items", "name", "weird"):
        gui_app._plugin_inputs[field][1].delete(0, "end")
    assert gui_app._plugins_collect_arguments() == {
        "mode": "accurate", "flag": True, "name": "", "weird": ""}


def test_invalid_numeric_input_is_reported_before_invocation(gui_app):
    gui_app._plugin_descriptors["plugin.test.rich"] = _rich_descriptor()
    gui_app._plugins_select_capability("plugin.test.rich")
    gui_app._plugin_inputs["count"][1].insert(0, "not-a-number")
    gui_app._plugins_run()
    assert "Invalid input:" in gui_app._plugin_result.get("1.0", "end")
