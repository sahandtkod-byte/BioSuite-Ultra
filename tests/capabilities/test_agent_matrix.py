"""The 341-row matrix is complete, honest and byte-identical to the generator."""
from collections import Counter

from biosuite.capabilities import agent_matrix, agent_schemas
from biosuite.capabilities.catalog import list_capabilities

STATES = {"ready", "requires-engine", "network-required", "unsafe", "blocked"}


def test_matrix_has_one_row_per_catalog_id():
    rows = agent_schemas.descriptors()
    ids = [row["capability_id"] for row in rows]
    assert len(rows) == 341
    assert len(set(ids)) == 341
    assert set(ids) == {capability.id for capability in list_capabilities()}


def test_every_row_has_both_schemas_and_a_defined_state():
    for row in agent_schemas.descriptors():
        assert row["input_schema"]["type"] == "object", row["capability_id"]
        assert row["output_schema"], row["capability_id"]
        assert agent_matrix.availability(row)[0] in STATES


def test_non_ready_rows_explain_themselves_and_the_fix():
    for row in agent_schemas.descriptors():
        state, reason, fix = agent_matrix.availability(row)
        if state == "ready":
            assert reason == "" and fix == "-", row["capability_id"]
            continue
        assert reason, row["capability_id"]
        assert fix and fix != "-", row["capability_id"]
        assert "schema" not in reason.lower() or "no JSON form" in reason


def test_no_row_is_unsupported_only_because_a_schema_is_missing():
    for row in agent_schemas.descriptors():
        if row["invocation"] != "unsupported":
            continue
        reason = (row["unsupported_reason"] or "").lower()
        assert reason, row["capability_id"]
        assert "schema" not in reason, row["capability_id"]
        assert row["input_schema"]["type"] == "object", row["capability_id"]


def test_matrix_counts_are_consistent_and_the_file_matches_the_generator():
    rows = agent_schemas.descriptors()
    counts = Counter(agent_matrix.availability(row)[0] for row in rows)
    assert sum(counts.values()) == 341
    rendered = agent_matrix.render_matrix(rows)
    table_lines = [line for line in rendered.splitlines() if line.startswith("| ")]
    assert len(table_lines) == 342  # header + 341 rows
    assert rendered == agent_matrix.MATRIX_PATH.read_text(encoding="utf-8")
