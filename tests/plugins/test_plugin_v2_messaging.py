"""Shared error envelope and CLI/GUI vocabulary for the plugin layer."""
from __future__ import annotations

import json

from biosuite.plugins import PluginError, error_document
from biosuite.plugins.messaging import (
    error_from_exception,
    format_error,
    format_error_document,
)
from biosuite.plugins.vocabulary import (
    CAPABILITY_COMMANDS,
    CAPABILITY_LABELS,
    capability_command,
    capability_label,
)


def test_error_document_matches_plugin_error_envelope():
    plain = PluginError("CAPABILITY_FAILED", "boom")
    assert plain.to_dict() == {"error": {"code": "CAPABILITY_FAILED", "message": "boom"}}
    assert error_document("CAPABILITY_FAILED", "boom") == plain.to_dict()

    detailed = PluginError("INVALID_ARGUMENTS", "bad", {"field": "model"})
    assert detailed.to_dict() == {
        "error": {"code": "INVALID_ARGUMENTS", "message": "bad",
                  "details": {"field": "model"}}}


def test_error_from_exception_maps_plugin_validation_and_runtime_errors():
    plugin_error = PluginError("CAPABILITY_TIMEOUT", "too slow", {"seconds": 5})
    assert error_from_exception(plugin_error) == plugin_error.to_dict()

    for exc in (ValueError("bad value"), TypeError("bad type"), KeyError("missing")):
        document = error_from_exception(exc)
        assert document["error"]["code"] == "INVALID_ARGUMENTS"
        assert document["error"]["message"] == str(exc)

    runtime = error_from_exception(RuntimeError("exploded"))
    assert runtime == {
        "error": {"code": "CAPABILITY_FAILED", "message": "exploded"}}


def test_format_error_and_document_render_indented_json():
    text = format_error(ValueError("bad input"))
    assert json.loads(text) == {
        "error": {"code": "INVALID_ARGUMENTS", "message": "bad input"}}
    assert "\n" in text

    document = format_error_document("CAPABILITY_FAILED", "boom", {"x": 1})
    assert json.loads(document) == {
        "error": {"code": "CAPABILITY_FAILED", "message": "boom",
                  "details": {"x": 1}}}
    assert json.loads(format_error_document("INVALID_ARGUMENTS", "plain")) == {
        "error": {"code": "INVALID_ARGUMENTS", "message": "plain"}}


def test_capability_vocabulary_matches_cli_actions():
    assert CAPABILITY_LABELS["plugin.ml.list_models"] == "ml list-models"
    assert CAPABILITY_LABELS["plugin.ml.predict_sequence"] == "ml predict"
    assert CAPABILITY_COMMANDS["plugin.ml.list_models"] == "biosuite ml list-models"
    assert CAPABILITY_COMMANDS["plugin.ml.predict_sequence"] == (
        "biosuite ml predict <model> <sequence>")

    assert capability_label("plugin.ml.list_models") == "ml list-models"
    assert capability_label("plugin.ml.predict_sequence") == "ml predict"
    assert capability_label("plugin.demo.echo") == "plugin run plugin.demo.echo"

    assert capability_command("plugin.ml.predict_sequence") == (
        "biosuite ml predict <model> <sequence>")
    assert capability_command("plugin.demo.echo") == (
        "biosuite plugin run plugin.demo.echo")
    assert capability_command("plugin.demo.echo", ["text", "count"]) == (
        "biosuite plugin run plugin.demo.echo <text> <count>")
