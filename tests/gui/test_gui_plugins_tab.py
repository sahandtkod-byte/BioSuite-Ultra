"""Plugins & Offline ML tab: schema-driven form, invocation and model listing."""
from __future__ import annotations

import json
import sys
import threading
import types

import customtkinter as ctk
import pytest

from biosuite import gui as gui_pkg  # noqa: F401  (keeps the gui package importable)
from biosuite.gui import main_window
from biosuite.plugins import CapabilityDescriptor

MODEL = "primate_splice_site_kmer"
DONOR_SEQUENCE = (
    "TTCTACTTCAGGCAGTGTCGTGGGCATCAGGTGAGTGAGTCAAGGCAGTGGGGAGGTAGC")
ACCEPTOR_SEQUENCE = (
    "GTCTCTCTCTCTCTCTCTCTTTCTCTGCAGGTTCTCCCCATGACACCACCTGAACGTCTC")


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
    from biosuite.plugins.vocabulary import capability_label

    original_descriptors = dict(gui_app._plugin_descriptors)
    original_capability = gui_app._plugin_capability_menu.get()
    original_values = list(gui_app._plugin_capability_menu.cget("values"))
    yield
    if gui_app._plugin_watcher is not None:
        gui_app._plugin_watcher.stop()
        gui_app._plugin_watcher = None
    gui_app._plugin_watch_switch.deselect()
    gui_app._plugin_descriptors = original_descriptors
    gui_app._plugin_label_to_id = {
        capability_label(cid): cid for cid in sorted(original_descriptors)}
    gui_app._plugin_capability_menu.configure(values=original_values)
    gui_app._plugins_set_capability_value(
        gui_app._plugins_capability_id(original_capability))
    gui_app._plugins_select_capability(original_capability)
    gui_app._plugin_last_result = None
    gui_app._plugins_set_busy(False)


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


def _empty_schema_descriptor():
    return CapabilityDescriptor(
        id="plugin.test.bare", plugin="test", plugin_version="0.1.0", local_id="bare",
        title="Bare capability", summary="Has no input schema.",
        safety_class="read_only", input_schema=None,
        output_schema={"type": "object", "properties": {}}, ui={})


def test_plugins_tab_is_registered_with_sidebar_and_default_capability(gui_app):
    assert "plugins" in gui_app.frames
    assert "plugins" in gui_app.sidebar_buttons
    assert gui_app.sidebar_buttons["plugins"].cget("text").strip() == "Plugins & Offline ML"
    assert set(gui_app._plugin_descriptors) == {
        "plugin.ml.list_models", "plugin.ml.predict_sequence"}
    assert gui_app._plugin_capability_menu.get() == "ml list-models"
    assert gui_app._plugin_summary.cget("text") == "List the built-in k-mer models with their model cards."
    assert gui_app._plugin_cli_hint.cget("text") == "CLI: biosuite ml list-models"
    assert gui_app._plugin_inputs == {}
    assert gui_app._plugin_run_button.cget("text") == "Run"
    assert gui_app._plugin_plot_button.cget("text") == "Plot result"
    assert gui_app._plugin_copy_button.cget("text") == "Copy JSON"
    assert gui_app._plugin_load_button.cget("text") == "Load plugin..."
    assert gui_app._plugin_train_button.cget("text") == "Train model..."


def test_plugins_refresh_models_lists_builtin_models(gui_app):
    gui_app._plugins_refresh_models()
    text = gui_app._plugin_models.get("1.0", "end")
    assert f"{MODEL} 1.0.0" in text
    assert "task: splice_site_classification" in text
    assert "labels: acceptor, donor" in text
    assert "accuracy: 0.8887" in text
    assert "roc_auc: 0.9564" in text


def test_plugins_refresh_models_handles_an_empty_registry(gui_app, monkeypatch):
    import biosuite.ml as ml

    monkeypatch.setattr(ml, "get_model_registry",
                        lambda: types.SimpleNamespace(list_models=lambda: []))
    gui_app._plugins_refresh_models()
    assert gui_app._plugin_models.get("1.0", "end").strip() == "No offline models available."


def test_selecting_capability_builds_schema_form_and_runs_prediction(gui_app):
    gui_app._plugin_capability_menu.set("ml predict")
    gui_app._plugins_select_capability("ml predict")
    assert set(gui_app._plugin_inputs) == {"sequence", "model"}
    assert isinstance(gui_app._plugin_inputs["sequence"][1], ctk.CTkEntry)
    assert isinstance(gui_app._plugin_inputs["model"][1], ctk.CTkEntry)
    assert gui_app._plugin_cli_hint.cget("text") == (
        "CLI: biosuite ml predict <model> <sequence>")
    assert gui_app._plugin_summary.cget("text") == (
        "Classify a DNA or protein sequence with a built-in k-mer logistic model.")

    gui_app._plugin_inputs["sequence"][1].insert(0, DONOR_SEQUENCE)
    gui_app._plugin_inputs["model"][1].insert(0, MODEL)
    gui_app._plugins_run()

    payload = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert payload["label"] == "donor"
    assert payload["model"] == MODEL
    assert payload["abstained"] is False
    assert payload["scores"]["donor"] > 0.9
    assert gui_app._plugin_last_result == payload
    assert gui_app._plugin_run_button.cget("text") == "Run"
    assert gui_app.status_bar.cget("text").strip().startswith("Ready")


def test_prediction_accepts_an_acceptor_sequence_too(gui_app):
    gui_app._plugin_capability_menu.set("ml predict")
    gui_app._plugins_select_capability("ml predict")
    gui_app._plugin_inputs["sequence"][1].insert(0, ACCEPTOR_SEQUENCE)
    gui_app._plugin_inputs["model"][1].insert(0, MODEL)
    gui_app._plugins_run()
    payload = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert payload["label"] == "acceptor"
    assert payload["scores"]["acceptor"] > 0.9


def test_plugins_run_reports_plugin_errors_and_generic_failures(gui_app, monkeypatch):
    gui_app._plugin_capability_menu.set("ml predict")
    gui_app._plugins_select_capability("ml predict")
    gui_app._plugin_inputs["sequence"][1].insert(0, DONOR_SEQUENCE)
    gui_app._plugins_run()
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert error["error"]["code"] == "INVALID_ARGUMENTS"
    assert error["error"]["details"]["violations"]
    assert gui_app._plugin_last_result is None
    assert gui_app._plugin_run_button.cget("text") == "Run"

    import biosuite.plugins as plugins

    def explode(_capability_id, _arguments):
        raise RuntimeError("boom")

    monkeypatch.setattr(plugins, "get_plugin_registry",
                        lambda: types.SimpleNamespace(invoke=explode))
    gui_app._plugins_run()
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert error["error"]["code"] == "CAPABILITY_FAILED"
    assert error["error"]["message"] == "boom"


def test_plugins_run_without_a_selected_capability(gui_app):
    gui_app._plugin_capability_menu.set("(no capabilities)")
    gui_app._plugins_run()
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert error["error"]["code"] == "INVALID_ARGUMENTS"
    assert error["error"]["message"] == "no capability selected"


def test_plugins_select_unknown_capability_shows_placeholder(gui_app):
    gui_app._plugins_select_capability("plugin.ml.nope")
    assert gui_app._plugin_inputs == {}
    assert gui_app._plugin_summary.cget("text") == "No plugin capability selected."
    assert gui_app._plugin_cli_hint.cget("text") == ""


def test_initial_capability_helper_handles_empty_and_sorted_inputs():
    assert gui_app_initial({}) is None
    assert gui_app_initial({"plugin.b.x": 1, "plugin.a.y": 2}) == "plugin.a.y"


def gui_app_initial(descriptors):
    from biosuite.gui.tabs.plugins import PluginsTabMixin
    return PluginsTabMixin._plugins_initial_capability(descriptors)


def test_empty_descriptor_set_uses_placeholder_labels(gui_app):
    saved = gui_app._plugin_descriptors
    try:
        gui_app._plugin_descriptors = {}
        assert gui_app._plugins_capability_labels() == ["(no capabilities)"]
        gui_app._plugins_set_capability_value(None)
        assert gui_app._plugin_capability_menu.get() == "(no capabilities)"
    finally:
        gui_app._plugin_descriptors = saved


def test_schema_form_supports_enum_boolean_numeric_and_json_fields(gui_app):
    gui_app._plugin_descriptors["plugin.test.rich"] = _rich_descriptor()
    gui_app._plugins_select_capability("plugin.test.rich")
    assert set(gui_app._plugin_inputs) == {
        "mode", "flag", "count", "ratio", "payload", "items", "name", "weird"}
    mode_widget = gui_app._plugin_inputs["mode"][1]
    flag_widget = gui_app._plugin_inputs["flag"][1]
    assert isinstance(mode_widget, ctk.CTkComboBox)
    assert isinstance(flag_widget, ctk.CTkCheckBox)
    assert gui_app._plugin_cli_hint.cget("text") == (
        "CLI: biosuite plugin run plugin.test.rich "
        "<count> <flag> <items> <mode> <name> <payload> <ratio> <weird>")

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


def test_capability_without_input_schema_builds_an_empty_form(gui_app):
    gui_app._plugin_descriptors["plugin.test.bare"] = _empty_schema_descriptor()
    gui_app._plugins_select_capability("plugin.test.bare")
    assert gui_app._plugin_inputs == {}
    assert gui_app._plugin_cli_hint.cget("text") == (
        "CLI: biosuite plugin run plugin.test.bare")


def test_invalid_numeric_input_is_reported_before_invocation(gui_app):
    gui_app._plugin_descriptors["plugin.test.rich"] = _rich_descriptor()
    gui_app._plugins_select_capability("plugin.test.rich")
    gui_app._plugin_inputs["count"][1].insert(0, "not-a-number")
    gui_app._plugins_run()
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert error["error"]["code"] == "INVALID_ARGUMENTS"
    assert "expects an integer" in error["error"]["message"]

    gui_app._plugin_inputs["count"][1].delete(0, "end")
    gui_app._plugin_inputs["ratio"][1].insert(0, "not-a-number")
    gui_app._plugins_run()
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert "expects a number" in error["error"]["message"]

    gui_app._plugin_inputs["ratio"][1].delete(0, "end")
    gui_app._plugin_inputs["payload"][1].insert(0, "{not json")
    gui_app._plugins_run()
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert "is not valid JSON" in error["error"]["message"]


def test_plot_result_warns_until_a_prediction_is_available(gui_app, ui):
    gui_app._plugin_last_result = None
    gui_app._plugins_plot_result()
    assert "probability charts are available" in ui.messages_of("warning")[-1]

    gui_app._plugin_last_result = {"models": []}
    gui_app._plugins_plot_result()
    assert "probability charts are available" in ui.messages_of("warning")[-1]


def test_plot_result_handles_missing_plotly_and_build_failures(gui_app, ui, monkeypatch):
    gui_app._plugin_last_result = {
        "model": MODEL, "label": "donor", "probability": 0.99, "abstained": False,
        "scores": {"acceptor": 0.01, "donor": 0.99}}
    monkeypatch.setitem(sys.modules, "plotly", None)
    gui_app._plugins_plot_result()
    assert ui.messages_of("warning")[-1] == (
        "Install plotly for interactive plots: pip install plotly")

    import biosuite.ml.viz as viz

    def explode(_prediction, _theme):
        raise RuntimeError("bad figure")

    monkeypatch.setattr(viz, "prediction_probability_figure", explode)
    gui_app._plugins_plot_result()
    assert ui.messages_of("error")[-1] == "Failed to build the prediction plot: bad figure"


def test_plot_result_opens_a_themed_interactive_figure(gui_app, ui, monkeypatch):
    gui_app._plugin_last_result = {
        "model": MODEL, "label": "donor", "probability": 0.99, "abstained": False,
        "scores": {"acceptor": 0.01, "donor": 0.99}}
    shown = []
    monkeypatch.setattr(gui_app, "_show_interactive_plot",
                        lambda fig, title="Plot": shown.append((title, fig)))
    gui_app._plugins_plot_result()
    assert len(shown) == 1
    title, figure = shown[0]
    assert title == "Prediction probabilities"
    assert list(figure.data[0].x) == ["acceptor", "donor"]
    assert figure.layout.paper_bgcolor == gui_app.T["card"]
    assert list(figure.data[0].marker.color) == [
        gui_app.T["border_light"], gui_app.T["accent"]]


def test_copy_result_handles_empty_and_filled_result_panes(gui_app):
    gui_app._set_plugin_result("")
    gui_app._plugins_copy_result()
    assert "Nothing to copy yet" in gui_app.status_bar.cget("text")

    gui_app._set_plugin_result('{"label": "donor"}')
    gui_app._plugins_copy_result()
    assert "Result copied to clipboard" in gui_app.status_bar.cget("text")


def _fake_watcher_class(instances, events=None):
    class FakeWatcher:
        def __init__(self, registry, directories=None, *, interval=2.0, on_event=None):
            self.registry = registry
            self.on_event = on_event
            self.started = False
            self.stopped = False
            self.scans = 0
            self.events = list(events or [])
            instances.append(self)

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

        def scan(self):
            self.scans += 1
            return list(self.events)

    return FakeWatcher


def test_watch_toggle_starts_and_stops_the_watcher(gui_app, monkeypatch):
    import biosuite.gui.tabs.plugins as plugins_tab

    instances = []
    monkeypatch.setattr(plugins_tab, "PluginWatcher", _fake_watcher_class(instances))
    gui_app._plugin_watch_switch.select()
    gui_app._plugins_toggle_watch()
    assert gui_app._plugin_watcher is instances[0]
    assert instances[0].started is True
    assert gui_app.status_bar.cget("text").strip() == "Watching plugin folders..."

    gui_app._plugin_watch_switch.deselect()
    gui_app._plugins_toggle_watch()
    assert instances[0].stopped is True
    assert gui_app._plugin_watcher is None
    assert "Stopped watching" in gui_app.status_bar.cget("text")


def test_watch_toggle_off_without_a_watcher_is_harmless(gui_app):
    gui_app._plugin_watcher = None
    gui_app._plugin_watch_switch.deselect()
    gui_app._plugins_toggle_watch()
    assert "Stopped watching" in gui_app.status_bar.cget("text")


def test_watch_event_refreshes_capabilities_models_and_status(gui_app):
    gui_app._on_plugin_watch_event({"event": "loaded", "plugin": "demo"})
    assert "Plugin loaded: demo" in gui_app.status_bar.cget("text")
    gui_app._plugins_apply_watch_event({"event": "error", "directory": "/tmp/x"})
    assert "Plugin error: /tmp/x" in gui_app.status_bar.cget("text")


def test_reload_now_uses_a_temporary_or_existing_watcher(gui_app, monkeypatch):
    import biosuite.gui.tabs.plugins as plugins_tab

    events = [{"event": "loaded", "plugin": "demo"}, {"event": "removed", "plugin": "x"}]
    instances = []
    monkeypatch.setattr(plugins_tab, "PluginWatcher",
                        _fake_watcher_class(instances, events))
    gui_app._plugin_watcher = None
    returned = gui_app._plugins_reload_now()
    assert len(returned) == 2
    assert "Reloaded: 2 plugin event(s)" in gui_app.status_bar.cget("text")

    existing = instances[0]
    before = existing.scans
    gui_app._plugin_watcher = existing
    gui_app._plugins_reload_now()
    assert existing.scans == before + 1


def test_refresh_capabilities_keeps_or_resets_the_selection(gui_app):
    gui_app._plugin_capability_menu.set("ml predict")
    gui_app._plugins_select_capability("ml predict")
    gui_app._plugins_refresh_capabilities()
    assert gui_app._plugin_capability_menu.get() == "ml predict"

    gui_app._plugin_descriptors["plugin.stale.gone"] = _rich_descriptor()
    gui_app._plugin_capability_menu.set("plugin run plugin.stale.gone")
    gui_app._plugins_refresh_capabilities()
    assert gui_app._plugin_capability_menu.get() == "ml list-models"


def _write_demo_plugin(root, name="demo", version="0.1.0"):
    directory = root / name
    directory.mkdir(parents=True)
    manifest = {
        "name": name, "version": version, "api_version": "8.0",
        "description": "Demo plugin for GUI tests.", "author": "Tests",
        "capabilities": [{
            "id": "echo", "title": "Echo", "summary": "Echo text back.",
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"], "additionalProperties": False},
            "output_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"], "additionalProperties": False},
            "handler": "echo", "safety_class": "read_only"}],
        "ui": {"kind": "none"},
        "permissions": {"fs_scope": "none", "network": False, "subprocess": False},
        "dependencies": [], "isolation": "in_process", "timeout_seconds": 10,
        "memory_limit_mb": None,
    }
    (directory / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (directory / "__init__.py").write_text(
        "from biosuite.plugins import CapabilityPlugin\n\n"
        "class Plugin(CapabilityPlugin):\n"
        "    def echo(self, text):\n"
        "        return {'text': text}\n", encoding="utf-8")
    return directory


def test_load_dialog_cancel_and_success(gui_app, monkeypatch, tmp_path):
    import biosuite.gui.tabs.plugins as plugins_tab
    import biosuite.plugins as plugins

    directory = _write_demo_plugin(tmp_path)
    registry = plugins.PluginRegistry()
    monkeypatch.setattr(plugins, "get_plugin_registry", lambda: registry)
    monkeypatch.setattr(plugins_tab.filedialog, "askdirectory", lambda **kwargs: "")
    gui_app._plugins_load_dialog()

    monkeypatch.setattr(plugins_tab.filedialog, "askdirectory",
                        lambda **kwargs: str(directory))
    gui_app._plugins_load_dialog()
    assert "Loaded plugin demo 0.1.0" in gui_app.status_bar.cget("text")
    assert any(d.id == "plugin.demo.echo" for d in registry.list_capabilities())
    assert "plugin run plugin.demo.echo" in gui_app._plugin_capability_menu.cget("values")

    gui_app._plugins_load_dialog()
    assert "Loaded plugin demo 0.1.0" in gui_app.status_bar.cget("text")
    assert [d.id for d in registry.list_capabilities()] == ["plugin.demo.echo"]


def test_load_directory_reports_manifest_errors(gui_app, monkeypatch, tmp_path):
    import biosuite.gui.tabs.plugins as plugins_tab  # noqa: F401
    import biosuite.plugins as plugins

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "plugin.json").write_text("{not json", encoding="utf-8")
    registry = plugins.PluginRegistry()
    monkeypatch.setattr(plugins, "get_plugin_registry", lambda: registry)
    assert gui_app._plugins_load_directory(str(broken)) is None
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert error["error"]["code"] == "MANIFEST_INVALID"


def _write_training_files(tmp_path, records=10, labels=None, mismatch=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    fasta = tmp_path / "train.fasta"
    fasta.write_text("".join(
        f">seq{i}\n{'ACGTACGTACGT' if i % 2 == 0 else 'TTTTGGGGCCCC'}\n"
        for i in range(records)), encoding="utf-8")
    label_path = tmp_path / "labels.txt"
    if labels is None:
        labels = ["alpha" if i % 2 == 0 else "beta" for i in range(records)]
    if mismatch:
        labels = labels[:-1]
    label_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
    return fasta, label_path, tmp_path / "trained.npz"


def test_train_model_dialogs_cancel_cleanly(gui_app, monkeypatch):
    import biosuite.gui.tabs.plugins as plugins_tab

    monkeypatch.setattr(plugins_tab.filedialog, "askopenfilename", lambda **kwargs: "")
    gui_app._plugins_train_model()

    calls = [0]

    def answer(**kwargs):
        calls[0] += 1
        return "train.fasta" if calls[0] == 1 else ""

    monkeypatch.setattr(plugins_tab.filedialog, "askopenfilename", answer)
    gui_app._plugins_train_model()

    monkeypatch.setattr(plugins_tab.filedialog, "askopenfilename",
                        lambda **kwargs: "train.fasta")
    monkeypatch.setattr(plugins_tab.filedialog, "asksaveasfilename",
                        lambda **kwargs: "")
    gui_app._plugins_train_model()
    assert calls[0] == 2


def test_train_model_saves_a_model_and_reports_errors(gui_app, monkeypatch, tmp_path):
    import biosuite.gui.tabs.plugins as plugins_tab

    fasta, labels, output = _write_training_files(tmp_path)
    calls = [0]

    def pick(**kwargs):
        calls[0] += 1
        return str(fasta) if calls[0] == 1 else str(labels)

    monkeypatch.setattr(plugins_tab.filedialog, "askopenfilename", pick)
    monkeypatch.setattr(plugins_tab.filedialog, "asksaveasfilename",
                        lambda **kwargs: str(output))
    gui_app._plugins_train_model()
    assert output.is_file()
    metadata = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert metadata["name"] == "trained"
    assert gui_app._plugin_last_result is None
    assert gui_app._plugin_run_button.cget("text") == "Run"

    missing = tmp_path / "missing.fasta"
    output2 = tmp_path / "trained2.npz"
    monkeypatch.setattr(plugins_tab.filedialog, "askopenfilename",
                        lambda **kwargs: str(missing))
    monkeypatch.setattr(plugins_tab.filedialog, "asksaveasfilename",
                        lambda **kwargs: str(output2))
    gui_app._plugins_train_model()
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert error["error"]["code"] == "INVALID_ARGUMENTS"
    assert "could not read FASTA records" in error["error"]["message"]

    bad_fasta, bad_labels, output3 = _write_training_files(
        tmp_path / "bad", mismatch=True)
    calls[0] = 0

    def pick_bad(**kwargs):
        calls[0] += 1
        return str(bad_fasta) if calls[0] == 1 else str(bad_labels)

    monkeypatch.setattr(plugins_tab.filedialog, "askopenfilename", pick_bad)
    monkeypatch.setattr(plugins_tab.filedialog, "asksaveasfilename",
                        lambda **kwargs: str(output3))
    gui_app._plugins_train_model()
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert "FASTA records but" in error["error"]["message"]

    small_fasta, small_labels, output4 = _write_training_files(
        tmp_path / "small", records=2)
    calls[0] = 0

    def pick_small(**kwargs):
        calls[0] += 1
        return str(small_fasta) if calls[0] == 1 else str(small_labels)

    monkeypatch.setattr(plugins_tab.filedialog, "askopenfilename", pick_small)
    monkeypatch.setattr(plugins_tab.filedialog, "asksaveasfilename",
                        lambda **kwargs: str(output4))
    gui_app._plugins_train_model()
    error = json.loads(gui_app._plugin_result.get("1.0", "end"))
    assert error["error"]["code"] == "INVALID_ARGUMENTS"
    assert "at least 8" in error["error"]["message"]
