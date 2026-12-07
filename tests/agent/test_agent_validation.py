"""Unit tests for the strict JSON Schema subset used by descriptors."""
import pytest

from biosuite.agent.validation import SchemaError, validate


def schema(**overrides):
    base = {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object", "properties": {}, "required": [],
            "additionalProperties": False}
    base.update(overrides)
    return base


def rules(violations):
    return [entry["rule"] for entry in violations]


def test_a_valid_object_passes():
    definition = schema(properties={"n": {"type": "integer", "minimum": 1,
                                          "maximum": 10}},
                        required=["n"])
    assert validate({"n": 4}, definition) == []


def test_booleans_are_not_integers():
    definition = schema(properties={"n": {"type": "integer"}})
    assert rules(validate({"n": True}, definition)) == ["type"]


def test_integer_satisfies_number():
    definition = schema(properties={"x": {"type": "number"}})
    assert validate({"x": 3}, definition) == []


def test_union_types_and_null():
    definition = schema(properties={"x": {"type": ["string", "null"]}})
    assert validate({"x": None}, definition) == []
    assert rules(validate({"x": 1}, definition)) == ["type"]


def test_type_error_stops_at_the_value():
    definition = schema(properties={"x": {"type": "string", "maxLength": 2}})
    violations = validate({"x": 12}, definition)
    assert len(violations) == 1
    assert violations[0] == {"path": "$.x", "rule": "type",
                             "message": "expected string, got integer"}


def test_length_and_item_bounds():
    definition = schema(properties={
        "s": {"type": "string", "minLength": 2, "maxLength": 4},
        "a": {"type": "array", "items": {"type": "integer"},
              "minItems": 1, "maxItems": 2},
    })
    assert rules(validate({"s": "a", "a": []}, definition)) == ["minLength", "minItems"]
    assert rules(validate({"s": "abcde", "a": [1, 2, 3]}, definition)) == [
        "maxLength", "maxItems"]
    violations = validate({"a": [1, "x"]}, definition)
    assert violations[0]["path"] == "$.a[1]"


def test_numeric_bounds_and_enum():
    definition = schema(properties={
        "n": {"type": "integer", "minimum": 5, "maximum": 9},
        "mode": {"type": "string", "enum": ["a", "b"]},
    })
    assert rules(validate({"n": 4, "mode": "z"}, definition)) == ["minimum", "enum"]
    assert rules(validate({"n": 10}, definition)) == ["maximum"]


def test_required_and_unknown_arguments_are_reported():
    definition = schema(properties={"a": {"type": "string"}}, required=["a"])
    violations = validate({"b": "x"}, definition)
    assert {(entry["path"], entry["rule"]) for entry in violations} == {
        ("$.a", "required"), ("$.b", "additionalProperties")}


def test_max_properties_is_enforced():
    definition = schema(properties={"payload": {
        "type": "object", "additionalProperties": True, "maxProperties": 2}})
    assert rules(validate({"payload": {"a": 1, "b": 2, "c": 3}}, definition)) == [
        "maxProperties"]


def test_nested_additional_properties_schema_still_validates_values():
    definition = schema(properties={"payload": {
        "type": "object", "additionalProperties": {"type": "string"}}})
    assert rules(validate({"payload": {"k": 1}}, definition)) == ["type"]
    assert validate({"payload": {"k": "v"}}, definition) == []


def test_a_nested_open_object_is_allowed_but_the_root_is_not():
    open_root = schema(additionalProperties=True)
    with pytest.raises(SchemaError):
        validate({}, open_root)
    nested = schema(properties={"payload": {"type": "object",
                                            "additionalProperties": True}})
    assert validate({"payload": {"anything": [1, 2]}}, nested) == []


def test_unknown_keyword_is_a_programming_error():
    with pytest.raises(SchemaError):
        validate({}, {"type": "object", "oneOf": []})


def test_unknown_type_is_a_programming_error():
    with pytest.raises(SchemaError):
        validate({}, {"type": "banana"})


def test_non_object_schema_is_rejected():
    with pytest.raises(SchemaError):
        validate({}, ["not", "a", "schema"])


def test_instance_type_names_are_reported_faithfully():
    assert validate([], {"type": "array"}) == []
    assert validate(1.5, {"type": "number"}) == []
    assert rules(validate(object(), {"type": "string"})) == ["type"]
