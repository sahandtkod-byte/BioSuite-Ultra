"""CLI tests for ``biosuite plugin`` and ``biosuite ml`` subcommands."""
from __future__ import annotations

import io
import json
import sys

import pytest

from biosuite.cli.menu import main_cli
from biosuite.cli.plugins_cli import V8_COMMANDS, dispatch_v8_command

MODEL = "primate_splice_site_kmer"
DONOR_SEQUENCE = "TTCTACTTCAGGCAGTGTCGTGGGCATCAGGTGAGTGAGTCAAGGCAGTGGGGAGGTAGC"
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
}
PLUGIN_INIT = """from biosuite.plugins import CapabilityPlugin


class Plugin(CapabilityPlugin):
    def ping(self):
        return {"pong": True}
"""


def _write_plugin(directory):
    directory.mkdir(parents=True)
    (directory / "plugin.json").write_text(json.dumps(PLUGIN_JSON), encoding="utf-8")
    (directory / "__init__.py").write_text(PLUGIN_INIT, encoding="utf-8")
    return directory


class _FakeRegistry:
    """Minimal registry stand-in for error-path tests."""

    def __init__(self, plugins=None, capabilities=None, invoke=None):
        self._plugins = plugins or []
        self._capabilities = capabilities or []
        self._invoke = invoke

    def list_plugins(self):
        return list(self._plugins)

    def list_capabilities(self):
        return list(self._capabilities)

    def manifest(self):
        return {"api_version": "8.0", "plugins": self._plugins, "capabilities": []}

    def invoke(self, capability_id, arguments=None):
        if self._invoke is not None:
            return self._invoke(capability_id, arguments)
        return {"ok": True}


# ── plugin list / load / run ────────────────────────────────────────────────

def test_plugin_list_prints_registered_plugins_and_capabilities(capsys):
    assert dispatch_v8_command("plugin", ["list"]) == 0
    out = capsys.readouterr().out
    assert "ml 0.1.0" in out
    assert "plugin.ml.list_models" in out
    assert "plugin.ml.predict_sequence" in out


def test_plugin_list_without_arguments_and_json_mode(capsys):
    assert dispatch_v8_command("plugin", []) == 0
    assert "ml 0.1.0" in capsys.readouterr().out

    assert dispatch_v8_command("plugin", ["list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["api_version"] == "8.0"
    assert [p["name"] for p in payload["plugins"]] == ["ml"]


def test_plugin_list_reports_an_empty_registry(monkeypatch, capsys):
    import biosuite.plugins as plugins

    monkeypatch.setattr(plugins, "get_plugin_registry", lambda: _FakeRegistry())
    assert dispatch_v8_command("plugin", ["list"]) == 0
    assert "No plugins registered." in capsys.readouterr().out


def test_plugin_load_registers_a_directory_and_run_invokes_it(monkeypatch, tmp_path, capsys):
    import biosuite.plugins as plugins

    registry = plugins.PluginRegistry()
    monkeypatch.setattr(plugins, "get_plugin_registry", lambda: registry)
    directory = _write_plugin(tmp_path / "sample")

    assert dispatch_v8_command("plugin", ["load", str(directory)]) == 0
    out = capsys.readouterr().out
    assert "Loaded plugin sample 0.2.0: plugin.sample.ping" in out

    assert dispatch_v8_command("plugin", ["run", "plugin.sample.ping"]) == 0
    assert json.loads(capsys.readouterr().out) == {"pong": True}

    assert dispatch_v8_command("plugin", ["run", "plugin.sample.ping", "{}"]) == 0
    assert json.loads(capsys.readouterr().out) == {"pong": True}


def test_plugin_run_reads_arguments_from_stdin(monkeypatch, capsys):
    payload = {"sequence": DONOR_SEQUENCE, "model": MODEL}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert dispatch_v8_command("plugin", ["run", "plugin.ml.predict_sequence", "-"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "donor"


def test_plugin_load_reports_errors_and_usage(capsys, tmp_path):
    assert dispatch_v8_command("plugin", ["load"]) == 2
    assert "Usage: biosuite plugin load" in capsys.readouterr().err

    assert dispatch_v8_command("plugin", ["load", str(tmp_path / "missing")]) == 2
    error = json.loads(capsys.readouterr().err)
    assert error["error"]["code"] in {"PLUGIN_LOAD_FAILED", "MANIFEST_INVALID"}


def test_plugin_run_reports_argument_and_capability_errors(capsys):
    assert dispatch_v8_command("plugin", ["run"]) == 2
    assert "Usage: biosuite plugin run" in capsys.readouterr().err

    assert dispatch_v8_command("plugin", ["run", "plugin.ml.list_models", "{not json"]) == 2
    assert "not valid JSON" in capsys.readouterr().err

    assert dispatch_v8_command("plugin", ["run", "plugin.ml.list_models", "[1, 2]"]) == 2
    assert "must be a JSON object" in capsys.readouterr().err

    assert dispatch_v8_command("plugin", ["run", "plugin.ml.no_such", "{}"]) == 2
    err = capsys.readouterr().err
    assert json.loads(err)["error"]["code"] == "CAPABILITY_NOT_FOUND"

    assert dispatch_v8_command("plugin", ["run", "plugin.ml.predict_sequence", "{}"]) == 2
    err = capsys.readouterr().err
    assert json.loads(err)["error"]["code"] == "INVALID_ARGUMENTS"


def test_plugin_run_returns_one_when_the_capability_fails(monkeypatch, capsys):
    import biosuite.plugins as plugins

    def boom(_capability_id, _arguments):
        raise plugins.PluginError("CAPABILITY_FAILED", "handler exploded")

    monkeypatch.setattr(plugins, "get_plugin_registry",
                        lambda: _FakeRegistry(invoke=boom))
    assert dispatch_v8_command("plugin", ["run", "plugin.x.y", "{}"]) == 1
    err = capsys.readouterr().err
    assert json.loads(err)["error"]["code"] == "CAPABILITY_FAILED"

    def slow(_capability_id, _arguments):
        raise plugins.PluginError("CAPABILITY_TIMEOUT", "too slow")

    monkeypatch.setattr(plugins, "get_plugin_registry",
                        lambda: _FakeRegistry(invoke=slow))
    assert dispatch_v8_command("plugin", ["run", "plugin.x.y", "{}"]) == 1
    err = capsys.readouterr().err
    assert json.loads(err)["error"]["code"] == "CAPABILITY_TIMEOUT"


def test_plugin_unknown_action_prints_usage(capsys):
    assert dispatch_v8_command("plugin", ["frobnicate"]) == 2
    assert "Usage: biosuite plugin list|load|run" in capsys.readouterr().err


def test_plugin_load_twice_reloads_the_plugin(monkeypatch, tmp_path, capsys):
    import biosuite.plugins as plugins

    registry = plugins.PluginRegistry()
    monkeypatch.setattr(plugins, "get_plugin_registry", lambda: registry)
    directory = _write_plugin(tmp_path / "sample")
    assert dispatch_v8_command("plugin", ["load", str(directory)]) == 0
    assert "Loaded plugin sample" in capsys.readouterr().out
    assert dispatch_v8_command("plugin", ["load", str(directory)]) == 0
    assert "Reloaded plugin sample" in capsys.readouterr().out


def test_plugin_watch_once_reports_changes_and_no_change(monkeypatch, tmp_path, capsys):
    import biosuite.plugins as plugins

    registry = plugins.PluginRegistry()
    monkeypatch.setattr(plugins, "get_plugin_registry", lambda: registry)
    _write_plugin(tmp_path / "sample")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert dispatch_v8_command("plugin", ["watch", str(tmp_path), "--once"]) == 0
    assert "loaded: sample" in capsys.readouterr().out
    assert dispatch_v8_command("plugin", ["watch", str(empty), "--once"]) == 0
    assert "No plugin changes." in capsys.readouterr().out


def test_plugin_watch_validates_interval_and_stops_on_interrupt(monkeypatch, tmp_path, capsys):
    import biosuite.cli.plugins_cli as plugins_cli

    assert dispatch_v8_command("plugin", ["watch", "--interval"]) == 2
    assert "Usage: biosuite plugin watch" in capsys.readouterr().err
    assert dispatch_v8_command("plugin", ["watch", "--interval", "abc"]) == 2
    assert "--interval must be a number" in capsys.readouterr().err

    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(plugins_cli.time, "sleep", interrupt)
    assert dispatch_v8_command("plugin", ["watch", str(tmp_path), "--interval", "0.5"]) == 0
    assert "Stopped watching." in capsys.readouterr().out


# ── ml list-models / predict / train ────────────────────────────────────────

def test_ml_list_models_text_and_json(capsys):
    assert dispatch_v8_command("ml", ["list-models"]) == 0
    out = capsys.readouterr().out
    assert MODEL in out
    assert "accuracy=0.8887" in out
    assert "roc_auc=0.9564" in out

    assert dispatch_v8_command("ml", ["list-models", "--json"]) == 0
    models = json.loads(capsys.readouterr().out)
    assert [m["name"] for m in models] == [MODEL]


def test_ml_predict_success_and_errors(capsys):
    assert dispatch_v8_command("ml", ["predict", MODEL, DONOR_SEQUENCE]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["label"] == "donor"
    assert payload["model"] == MODEL

    assert dispatch_v8_command("ml", ["predict", MODEL]) == 2
    assert "Usage: biosuite ml predict" in capsys.readouterr().err

    assert dispatch_v8_command("ml", ["predict", "no_such_model", "ACGT"]) == 2
    err = capsys.readouterr().err
    assert "unknown model" in err
    assert json.loads(err)["error"]["code"] == "INVALID_ARGUMENTS"

    assert dispatch_v8_command("ml", ["predict", MODEL, "ACGTZZ"]) == 2
    err = capsys.readouterr().err
    assert "outside the alphabet" in err
    assert json.loads(err)["error"]["code"] == "INVALID_ARGUMENTS"


def _training_files(tmp_path):
    positives = [
        "TATAAAACGTACGTACGTACGT", "ACGTACGTATATAACGTACGTAC", "GGGCGGACGTACGTACGTACGT",
        "ACGTGGGCGGACGTACGTACGT", "ACGTACGTACGTATAAAACGTACG", "TATAAAGGGCGGACGTACGTAC",
    ]
    negatives = [
        "CGTACGTACGTACGTACGTACGT", "ACGTACGTACGTACGTACGTACG", "GCTAGCTAGCTAGCTAGCTAGCT",
        "TTGCAATTGCAATTGCAATTGCA", "CCGGTTAACCGGTTAACCGGTTAA", "GATCGATCGATCGATCGATCGA",
    ]
    fasta = tmp_path / "train.fasta"
    fasta.write_text(
        "".join(f">p{i}\n{seq}\n" for i, seq in enumerate(positives))
        + "".join(f">n{i}\n{seq}\n" for i, seq in enumerate(negatives)),
        encoding="ascii")
    labels = tmp_path / "labels.txt"
    labels.write_text("\n".join(["promoter_like"] * 6 + ["background"] * 6) + "\n",
                      encoding="utf-8")
    return fasta, labels


def test_ml_train_writes_a_model_and_accepts_flags(tmp_path, capsys):
    from biosuite.ml import load_model

    fasta, labels = _training_files(tmp_path)
    output = tmp_path / "trained.npz"
    assert dispatch_v8_command(
        "ml", ["train", str(fasta), str(labels), str(output), "--k", "2"]) == 0
    out = capsys.readouterr().out
    assert "Saved" in out and "accuracy" in out
    assert output.is_file()
    weights, bias, metadata = load_model(output)
    assert metadata["name"] == "trained"
    assert metadata["features"] == {"k": 2, "alphabet": "ACGT"}
    assert weights.shape == (16,)
    assert isinstance(bias, float)

    second = tmp_path / "trained_alpha.npz"
    assert dispatch_v8_command(
        "ml", ["train", str(fasta), str(labels), str(second), "--alphabet", "ACGT"]) == 0
    assert second.is_file()


def test_ml_train_reports_input_errors(tmp_path, capsys):
    fasta, labels = _training_files(tmp_path)

    assert dispatch_v8_command("ml", ["train", str(fasta), str(labels)]) == 2
    assert "Usage: biosuite ml train" in capsys.readouterr().err

    assert dispatch_v8_command(
        "ml", ["train", str(fasta), str(labels), str(tmp_path / "o.npz"), "--k", "x"]) == 2
    assert "--k must be an integer" in capsys.readouterr().err

    assert dispatch_v8_command(
        "ml", ["train", str(fasta), str(labels), str(tmp_path / "o.npz"), "--k"]) == 2
    assert "Usage: biosuite ml train" in capsys.readouterr().err

    assert dispatch_v8_command(
        "ml", ["train", str(tmp_path / "missing.fasta"), str(labels),
               str(tmp_path / "o.npz")]) == 2
    assert "could not read FASTA" in capsys.readouterr().err

    assert dispatch_v8_command(
        "ml", ["train", str(fasta), str(tmp_path / "missing.txt"),
               str(tmp_path / "o.npz")]) == 2
    assert "labels file not found" in capsys.readouterr().err

    short_labels = tmp_path / "short.txt"
    short_labels.write_text("promoter_like\nbackground\n", encoding="utf-8")
    assert dispatch_v8_command(
        "ml", ["train", str(fasta), str(short_labels), str(tmp_path / "o.npz")]) == 2
    assert "FASTA records but 2 labels" in capsys.readouterr().err

    one_class = tmp_path / "one_class.txt"
    one_class.write_text("\n".join(["promoter_like"] * 12) + "\n", encoding="utf-8")
    assert dispatch_v8_command(
        "ml", ["train", str(fasta), str(one_class), str(tmp_path / "o.npz")]) == 2
    assert "exactly two distinct labels" in capsys.readouterr().err


def test_ml_missing_or_unknown_action_prints_usage(capsys):
    assert dispatch_v8_command("ml", []) == 2
    assert "Usage: biosuite ml list-models|predict|train" in capsys.readouterr().err
    assert dispatch_v8_command("ml", ["nope"]) == 2
    assert "Usage: biosuite ml list-models|predict|train" in capsys.readouterr().err


# ── main_cli wiring ─────────────────────────────────────────────────────────

def test_main_cli_dispatches_plugin_and_ml_commands(capsys):
    assert V8_COMMANDS == ("plugin", "ml")
    assert main_cli(["plugin", "list"]) == 0
    assert "plugin.ml.list_models" in capsys.readouterr().out
    assert main_cli(["ml", "list-models"]) == 0
    assert MODEL in capsys.readouterr().out


def test_main_cli_accepts_flags_after_plugin_and_ml_commands(capsys):
    assert main_cli(["plugin", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["api_version"] == "8.0"
    assert main_cli(["ml", "list-models", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["name"] == MODEL


def test_main_cli_still_rejects_unknown_flags_for_regular_commands(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main_cli(["gc", "ATCG", "--bogus"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
