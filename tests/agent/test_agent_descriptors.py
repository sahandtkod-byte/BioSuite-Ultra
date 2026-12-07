"""341/341 accounting and schema-contract tests for the agent descriptors."""
import hashlib
import json

import pytest

from biosuite.agent import paths as agent_paths
from biosuite.capabilities import agent_schemas
from biosuite.capabilities.catalog import list_capabilities
from biosuite.capabilities.manifest import build_manifest, manifest_json
from biosuite.agent.validation import validate


CATALOG_IDS = [capability.id for capability in list_capabilities()]


def test_every_catalog_id_has_exactly_one_descriptor():
    rows = agent_schemas.descriptors()
    ids = [row["capability_id"] for row in rows]
    assert len(ids) == 341
    assert len(set(ids)) == 341
    assert set(ids) == set(CATALOG_IDS)


def test_the_sidecar_is_exactly_what_the_generator_produces():
    """The packaged sidecar must never drift from catalog + signatures."""
    packaged = agent_schemas.schema_path().read_text(encoding="utf-8")
    assert packaged == agent_schemas.dumps_descriptors()


def test_descriptor_document_carries_version_and_dialect():
    document = agent_schemas.load_descriptors()
    assert document["schema_version"] == agent_schemas.AGENT_SCHEMA_VERSION
    assert document["json_schema_dialect"] == agent_schemas.JSON_SCHEMA_DIALECT
    assert document["catalog_total"] == 341
    assert document["catalog_version"] == "1.0.0"


def test_every_descriptor_is_complete_and_classified():
    required_fields = {
        "capability_id", "title", "summary", "module", "function",
        "safety_class", "invocation", "unsupported_reason", "input_schema",
        "output_schema", "examples", "required_inputs", "path_parameters",
        "path_modes", "requires_tools", "requires_packages", "uses_network",
        "fallback", "engine_gate", "omitted_parameters", "timeout_seconds",
        "max_result_bytes",
    }
    modes = {"input_file", "input_dir", "input_conditional",
             "output_file", "output_dir"}
    for row in agent_schemas.descriptors():
        assert set(row) == required_fields, row["capability_id"]
        assert set(row["path_modes"]) == set(row["path_parameters"])
        assert set(row["path_modes"].values()) <= modes
        assert row["safety_class"] in agent_schemas.SAFETY_CLASSES
        assert row["invocation"] in agent_schemas.INVOCATION_MODES
        assert row["input_schema"]["additionalProperties"] is False
        assert row["input_schema"]["$schema"] == agent_schemas.JSON_SCHEMA_DIALECT
        if row["invocation"] == "unsupported":
            assert row["unsupported_reason"], row["capability_id"]
            assert row["examples"] == []
        else:
            assert row["unsupported_reason"] is None
            assert row["examples"], row["capability_id"]
        if row["safety_class"] == "unsafe":
            assert row["invocation"] == "unsupported"


def test_every_file_like_parameter_has_a_reviewed_sandbox_mode():
    for row in agent_schemas.descriptors():
        for name in row["input_schema"].get("properties", {}):
            if agent_paths.OUTPUT_NAME.search(name) or agent_paths.INPUT_NAME.search(name):
                assert name in row["path_modes"], (row["capability_id"], name)


def test_path_modes_cover_the_reviewed_exceptions():
    cases = {
        ("md_simulation.run_simulation", "output_pdb"): "output_file",
        ("trimming.trim_pair_end", "input_r1"): "input_file",
        ("trimming.trim_pair_end", "output_r1"): "output_file",
        ("quantification.build_salmon_index", "index_dir"): "output_dir",
        ("quantification.salmon_quant", "index_dir"): "input_dir",
        ("quantification.kallisto_index", "index_file"): "output_file",
        ("file_formats.read_cram", "reference"): "input_file",
        ("blast.run_blast", "database"): "input_conditional",
        ("blast.run_blast_quick", "database"): "input_conditional",
        ("workflow/report.generate_pipeline_report", "output_path"): "output_file",
    }
    for (capability_id, name), expected in cases.items():
        assert agent_schemas.descriptor(capability_id)["path_modes"][name] == expected


def test_name_based_path_classification():
    assert agent_paths.classify("x.y", "output_file") == "output_file"
    assert agent_paths.classify("x.y", "output_dir") == "output_dir"
    assert agent_paths.classify("x.y", "outdir") == "output_dir"
    assert agent_paths.classify("x.y", "index_dir") == "input_dir"
    assert agent_paths.classify("x.y", "reads_r2") == "input_file"
    assert agent_paths.classify("x.y", "title") is None


def test_every_invocable_example_validates_against_its_schema():
    for row in agent_schemas.descriptors():
        if row["invocation"] == "unsupported":
            continue
        for example in row["examples"]:
            assert validate(example["arguments"], row["input_schema"],
                            path=row["capability_id"]) == []


def test_a_wrong_argument_is_reported_with_a_path():
    row = agent_schemas.descriptor("sequence.gc_content")
    violations = validate({"seq": 5}, row["input_schema"])
    assert violations and violations[0]["path"] == "$.seq"
    assert violations[0]["rule"] == "type"


def test_unknown_ids_raise_keyerror():
    with pytest.raises(KeyError):
        agent_schemas.descriptor("no.such.capability")


def test_descriptor_returns_a_copy_not_the_cache():
    first = agent_schemas.descriptor("sequence.gc_content")
    first["safety_class"] = "tampered"
    assert agent_schemas.descriptor("sequence.gc_content")["safety_class"] == "read_only"


def test_unsafe_entries_name_a_reason_and_are_never_invocable():
    unsafe = [row for row in agent_schemas.descriptors()
              if row["safety_class"] == "unsafe"]
    assert unsafe
    for row in unsafe:
        assert row["unsupported_reason"]
        assert row["invocation"] == "unsupported"


def test_the_packaged_manifest_is_untouched_by_the_descriptor_layer():
    from biosuite.capabilities import manifest

    document = build_manifest()
    assert document["total"] == 341
    assert document["schema_version"] == manifest.MANIFEST_SCHEMA_VERSION
    digest = hashlib.sha256(manifest_json(document).encode("utf-8")).hexdigest()
    # The same bytes the release pipeline pins for v7.0.1.
    assert digest == "b5b5b9b0cef5fbc7f356aff39ac9629ebc2cf94b6ef139a31e993d5a34107e80"


def test_every_descriptor_is_json_serialisable():
    for row in agent_schemas.descriptors():
        json.dumps(row, allow_nan=False)


def test_a_callable_without_a_signature_is_reported_as_opaque(monkeypatch):
    capability = next(c for c in list_capabilities() if c.id == "sequence.gc_content")

    def unsupported(function):
        raise TypeError("built-in callable without a signature")

    monkeypatch.setattr(agent_schemas.inspect, "signature", unsupported)
    row = agent_schemas._describe(capability)
    assert row["invocation"] == "unsupported"
    assert "no JSON form: signature" in row["unsupported_reason"]
    assert row["input_schema"]["properties"] == {}
