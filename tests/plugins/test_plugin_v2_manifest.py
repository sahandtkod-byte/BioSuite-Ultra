"""Validation tests for the v8 plugin manifest and error envelope."""
from __future__ import annotations

import json

import pytest

from biosuite.plugins import (
    API_VERSION,
    MANIFEST_INVALID,
    PERMISSION_DEFAULTS,
    PluginCapability,
    PluginError,
    PluginManifest,
    load_manifest,
    parse_manifest,
)

INPUT_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}


def _capability(**overrides):
    data = {
        "id": "echo",
        "title": "Echo text",
        "summary": "Return the text unchanged.",
        "input_schema": INPUT_SCHEMA,
        "output_schema": OUTPUT_SCHEMA,
        "handler": "echo",
        "safety_class": "read_only",
    }
    data.update(overrides)
    return PluginCapability(**data)


def _manifest(**overrides):
    data = {
        "name": "demo",
        "version": "1.0.0",
        "description": "A demo plugin.",
        "author": "BioSuite Ultra",
        "capabilities": (_capability(),),
    }
    data.update(overrides)
    return PluginManifest(**data)


def _manifest_dict(**overrides):
    data = {
        "name": "demo",
        "version": "1.0.0",
        "description": "A demo plugin.",
        "author": "BioSuite Ultra",
        "capabilities": [{
            "id": "echo",
            "title": "Echo text",
            "summary": "Return the text unchanged.",
            "input_schema": INPUT_SCHEMA,
            "output_schema": OUTPUT_SCHEMA,
            "handler": "echo",
        }],
    }
    data.update(overrides)
    return data


# ── PluginError ─────────────────────────────────────────────────────────────

def test_plugin_error_carries_code_status_and_optional_details():
    error = PluginError(MANIFEST_INVALID, "bad manifest")
    assert error.code == MANIFEST_INVALID
    assert error.status == 400
    assert str(error) == "MANIFEST_INVALID: bad manifest"
    assert error.to_dict() == {"error": {"code": MANIFEST_INVALID, "message": "bad manifest"}}

    with_details = PluginError(MANIFEST_INVALID, "bad", {"field": "name"})
    assert with_details.to_dict()["error"]["details"] == {"field": "name"}


def test_plugin_error_rejects_unknown_codes():
    with pytest.raises(ValueError, match="unknown plugin error code"):
        PluginError("NOT_A_CODE", "x")


# ── PluginCapability ────────────────────────────────────────────────────────

def test_capability_round_trips_to_dict():
    cap = _capability()
    assert cap.to_dict() == {
        "id": "echo", "title": "Echo text", "summary": "Return the text unchanged.",
        "handler": "echo", "safety_class": "read_only",
        "input_schema": INPUT_SCHEMA, "output_schema": OUTPUT_SCHEMA,
    }


@pytest.mark.parametrize("bad_id", ["Echo", "1echo", "with space", "a/b", "", None, 7])
def test_capability_rejects_invalid_ids(bad_id):
    with pytest.raises(PluginError) as excinfo:
        _capability(id=bad_id)
    assert excinfo.value.code == MANIFEST_INVALID


@pytest.mark.parametrize("field,value", [
    ("title", ""), ("title", "  "), ("title", None),
    ("summary", ""), ("summary", 3),
    ("handler", "not an identifier"), ("handler", None),
    ("safety_class", "root"),
])
def test_capability_rejects_invalid_fields(field, value):
    with pytest.raises(PluginError) as excinfo:
        _capability(**{field: value})
    assert excinfo.value.code == MANIFEST_INVALID


@pytest.mark.parametrize("schema_field", ["input_schema", "output_schema"])
def test_capability_schemas_must_be_supported_object_schemas(schema_field):
    with pytest.raises(PluginError, match="type 'object'"):
        _capability(**{schema_field: {"type": "string"}})
    with pytest.raises(PluginError, match="properties must be an object"):
        _capability(**{schema_field: {"type": "object", "properties": ["x"]}})
    with pytest.raises(PluginError, match="unsupported JSON Schema keyword"):
        _capability(**{schema_field: {"type": "object", "properties": {}, "patternProperties": {}}})
    with pytest.raises(PluginError, match="unsupported JSON Schema keyword"):
        _capability(**{schema_field: {"type": "object", "properties": {}}})


# ── PluginManifest ──────────────────────────────────────────────────────────

def test_manifest_defaults_and_serialisation():
    manifest = _manifest()
    assert manifest.api_version == API_VERSION
    assert manifest.ui == {}
    assert manifest.permissions == PERMISSION_DEFAULTS
    assert manifest.dependencies == ()
    assert manifest.qualified_id("echo") == "plugin.demo.echo"
    payload = manifest.to_dict()
    assert payload["name"] == "demo"
    assert payload["capabilities"][0]["id"] == "echo"
    assert json.dumps(payload)  # JSON-ready


def test_manifest_accepts_capabilities_as_any_tuple_like_iterable():
    manifest = _manifest(capabilities=[_capability()])
    assert isinstance(manifest.capabilities, tuple)


@pytest.mark.parametrize("field,value,match", [
    ("name", "Demo", "manifest name"),
    ("name", None, "manifest name"),
    ("version", "1.0", "manifest version"),
    ("version", 1, "manifest version"),
    ("api_version", "", "api_version"),
    ("api_version", "7.9", "targets plugin API"),
    ("description", "", "description"),
    ("author", "   ", "author"),
])
def test_manifest_rejects_invalid_header_fields(field, value, match):
    with pytest.raises(PluginError, match=match) as excinfo:
        _manifest(**{field: value})
    assert excinfo.value.code == MANIFEST_INVALID


def test_manifest_requires_at_least_one_capability():
    with pytest.raises(PluginError, match="at least one capability"):
        _manifest(capabilities=())


def test_manifest_rejects_non_capability_items():
    with pytest.raises(PluginError, match="PluginCapability instances"):
        _manifest(capabilities=("echo",))


def test_manifest_rejects_duplicate_capability_ids():
    with pytest.raises(PluginError, match="duplicate capability ids"):
        _manifest(capabilities=(_capability(), _capability()))


def test_manifest_ui_and_permission_validation():
    manifest = _manifest(ui={"kind": "menu", "label": "Demo"}, permissions={"network": True})
    assert manifest.ui["label"] == "Demo"
    assert manifest.permissions == {"fs_scope": "none", "network": True, "subprocess": False}

    with pytest.raises(PluginError, match="ui must be an object"):
        _manifest(ui=["menu"])
    with pytest.raises(PluginError, match="ui.kind"):
        _manifest(ui={"kind": "sidebar"})
    with pytest.raises(PluginError, match="permissions must be an object"):
        _manifest(permissions=["network"])
    with pytest.raises(PluginError, match="unknown keys"):
        _manifest(permissions={"network": True, "root": True})
    with pytest.raises(PluginError, match="fs_scope"):
        _manifest(permissions={"fs_scope": ""})
    with pytest.raises(PluginError, match="network must be a boolean"):
        _manifest(permissions={"network": "yes"})
    with pytest.raises(PluginError, match="subprocess must be a boolean"):
        _manifest(permissions={"subprocess": 1})


def test_manifest_dependencies_must_be_non_empty_strings():
    assert _manifest(dependencies=["numpy", "scipy"]).dependencies == ("numpy", "scipy")
    with pytest.raises(PluginError, match="dependencies"):
        _manifest(dependencies=["numpy", ""])
    with pytest.raises(PluginError, match="dependencies"):
        _manifest(dependencies=[7])


# ── parse_manifest / load_manifest ──────────────────────────────────────────

def test_parse_manifest_builds_the_same_object_with_defaults():
    manifest = parse_manifest(_manifest_dict())
    assert manifest.name == "demo"
    assert manifest.capabilities[0].safety_class == "read_only"
    assert manifest.api_version == API_VERSION
    assert manifest.permissions == PERMISSION_DEFAULTS


def test_parse_manifest_reads_optional_fields():
    data = _manifest_dict(
        api_version="8.0",
        ui={"kind": "tab", "title": "Demo"},
        permissions={"fs_scope": "sandbox", "subprocess": True},
        dependencies=["numpy"],
    )
    data["capabilities"][0]["safety_class"] = "file_output"
    manifest = parse_manifest(data)
    assert manifest.ui == {"kind": "tab", "title": "Demo"}
    assert manifest.permissions["fs_scope"] == "sandbox"
    assert manifest.permissions["subprocess"] is True
    assert manifest.dependencies == ("numpy",)
    assert manifest.capabilities[0].safety_class == "file_output"


def test_parse_manifest_rejects_malformed_documents():
    with pytest.raises(PluginError, match="JSON object"):
        parse_manifest(["not", "a", "dict"])
    with pytest.raises(PluginError, match="unknown keys"):
        parse_manifest(_manifest_dict(extra=1))
    for key in ("name", "version", "description", "author", "capabilities"):
        data = _manifest_dict()
        data.pop(key)
        with pytest.raises(PluginError, match=f"missing required key '{key}'"):
            parse_manifest(data)
    with pytest.raises(PluginError, match="capabilities must be a list"):
        parse_manifest(_manifest_dict(capabilities={"id": "echo"}))
    with pytest.raises(PluginError, match="dependencies must be a list"):
        parse_manifest(_manifest_dict(dependencies="numpy"))


def test_parse_manifest_rejects_malformed_capability_entries():
    data = _manifest_dict()
    data["capabilities"] = ["echo"]
    with pytest.raises(PluginError, match=r"capabilities\[0\] must be an object"):
        parse_manifest(data)

    data = _manifest_dict()
    data["capabilities"][0]["extra"] = True
    with pytest.raises(PluginError, match=r"capabilities\[0\] has unknown keys"):
        parse_manifest(data)

    for key in ("id", "title", "summary", "input_schema", "output_schema", "handler"):
        data = _manifest_dict()
        data["capabilities"][0].pop(key)
        with pytest.raises(PluginError, match=f"missing required key '{key}'"):
            parse_manifest(data)


def test_load_manifest_reads_json_and_reports_io_and_json_errors(tmp_path):
    path = tmp_path / "plugin.json"
    path.write_text(json.dumps(_manifest_dict()), encoding="utf-8")
    assert load_manifest(path).name == "demo"

    with pytest.raises(PluginError, match="cannot read manifest"):
        load_manifest(tmp_path / "missing.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(PluginError, match="not valid JSON"):
        load_manifest(broken)


def test_manifest_isolation_timeout_and_memory_defaults_and_overrides():
    manifest = _manifest()
    assert manifest.isolation == "in_process"
    assert manifest.timeout_seconds == 30.0
    assert manifest.memory_limit_mb is None
    payload = manifest.to_dict()
    assert payload["isolation"] == "in_process"
    assert payload["timeout_seconds"] == 30.0
    assert payload["memory_limit_mb"] is None

    worker = _manifest(isolation="worker", timeout_seconds=5, memory_limit_mb=256)
    assert worker.isolation == "worker"
    assert worker.timeout_seconds == 5
    assert worker.memory_limit_mb == 256
    parsed = parse_manifest(_manifest_dict(
        isolation="worker", timeout_seconds=2.5, memory_limit_mb=128))
    assert parsed.isolation == "worker"
    assert parsed.timeout_seconds == 2.5
    assert parsed.memory_limit_mb == 128


@pytest.mark.parametrize("overrides,match", [
    ({"isolation": "container"}, "isolation"),
    ({"timeout_seconds": 0}, "timeout_seconds"),
    ({"timeout_seconds": -1}, "timeout_seconds"),
    ({"timeout_seconds": True}, "timeout_seconds"),
    ({"timeout_seconds": "5"}, "timeout_seconds"),
    ({"memory_limit_mb": 0}, "memory_limit_mb"),
    ({"memory_limit_mb": -4}, "memory_limit_mb"),
    ({"memory_limit_mb": True}, "memory_limit_mb"),
    ({"memory_limit_mb": "64"}, "memory_limit_mb"),
])
def test_manifest_rejects_invalid_isolation_and_limits(overrides, match):
    with pytest.raises(PluginError, match=match) as excinfo:
        _manifest(**overrides)
    assert excinfo.value.code == MANIFEST_INVALID
