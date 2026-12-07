"""Unit tests for the JSON codec and the live-object handle store."""
import dataclasses
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy
import pandas
import pytest

from biosuite.agent import codec


@dataclasses.dataclass
class Inner:
    value: int
    label: str = "x"


@dataclasses.dataclass
class Outer:
    inner: Inner
    items: List[int]
    optional: Optional[Inner] = None


@dataclasses.dataclass
class BrokenHint:
    value: object


# A dataclass whose annotation names a type that does not exist, set at runtime
# so the module itself stays importable: the codec must fall back to no hints.
BrokenHint.__annotations__["value"] = "NoSuchType"


def test_handle_store_is_bounded_and_strict():
    with pytest.raises(ValueError):
        codec.HandleStore(0)
    store = codec.HandleStore(2)
    first = store.put({"a": 1})
    second = store.put("two")
    assert store.get(first) == {"a": 1}
    assert len(store) == 2
    third = store.put([3])
    assert len(store) == 2
    with pytest.raises(KeyError):
        store.get(second)
    with pytest.raises(KeyError):
        store.get(42)
    assert store.get(third) == [3]


def test_encode_projects_json_scalars_and_containers():
    assert codec.encode(None) is None
    assert codec.encode(True) is True
    assert codec.encode("x") == "x"
    assert codec.encode(7) == 7
    assert codec.encode(1.5) == 1.5
    assert codec.encode({"a": [1, (2, 3)]}) == {"a": [1, [2, 3]]}
    assert codec.encode({1, 2}) == [1, 2]
    assert codec.encode(frozenset({"b"})) == ["b"]
    with pytest.raises(codec.OpaqueObject):
        codec.encode(float("nan"))
    with pytest.raises(codec.OpaqueObject):
        codec.encode(float("inf"))
    with pytest.raises(codec.OpaqueObject):
        codec.encode({1: "non-string key"})
    with pytest.raises(codec.OpaqueObject):
        nested = []
        cursor = nested
        for _ in range(40):
            child = []
            cursor.append(child)
            cursor = child
        codec.encode(nested)


def test_encode_projects_numpy_pandas_and_dataclasses():
    assert codec.encode(numpy.int64(5)) == 5
    assert codec.encode(numpy.array([[1, 2], [3, 4]])) == [[1, 2], [3, 4]]
    frame = pandas.DataFrame({"a": [1], "b": [2]})
    assert codec.encode(frame) == [{"a": 1, "b": 2}]
    assert codec.encode(pandas.Series([1, 2], name="s")) == [1, 2]
    assert codec.encode(Inner(3)) == {"value": 3, "label": "x"}


class _WithToDict:
    def to_dict(self):
        return {"ok": True}


class _WithBadToDict:
    def to_dict(self):
        return ["not", "a", "dict"]


def test_encode_accepts_to_dict_and_refuses_other_live_objects():
    assert codec.encode(_WithToDict()) == {"ok": True}
    with pytest.raises(codec.OpaqueObject):
        codec.encode(_WithBadToDict())
    with pytest.raises(codec.OpaqueObject):
        codec.encode(object())


def test_decode_resolves_handles_first():
    store = codec.HandleStore()
    handle = store.put(Inner(4))
    assert codec.decode({"$handle": handle}, Inner, store) == Inner(4)
    with pytest.raises(KeyError):
        codec.decode({"$handle": handle}, Inner)
    with pytest.raises(KeyError):
        codec.decode({"$handle": "missing"}, Inner, store)


def test_decode_primitives_arrays_and_frames():
    assert codec.decode("x", str) == "x"
    assert codec.decode(3, int) == 3
    assert codec.decode(1.0, float) == 1.0
    assert codec.decode(True, bool) is True
    assert codec.decode({}, dict) == {}
    assert codec.decode({"a": 1}, Dict[str, int]) == {"a": 1}
    assert codec.decode({"a": 1}, Any) == {"a": 1}
    array = codec.decode([[1, 2]], numpy.ndarray)
    assert array.tolist() == [[1, 2]]
    tagged = codec.decode({"$type": "ndarray", "data": [3, 4]}, numpy.ndarray)
    assert tagged.tolist() == [3, 4]
    assert codec.decode({"$type": "ndarray", "data": [3]}, Any).tolist() == [3]
    frame = codec.decode([{"a": 1}], pandas.DataFrame)
    assert list(frame.columns) == ["a"]
    tagged_frame = codec.decode(
        {"$type": "dataframe", "columns": ["a"], "records": [{"a": 2}]},
        pandas.DataFrame)
    assert tagged_frame["a"].tolist() == [2]
    series = codec.decode([1, 2], pandas.Series)
    assert series.tolist() == [1, 2]
    tagged_series = codec.decode(
        {"$type": "series", "values": [5], "index": [0], "name": "n"},
        pandas.Series)
    assert tagged_series.name == "n"


def test_decode_lists_tuples_and_type_errors():
    assert codec.decode([1, 2], List[int]) == [1, 2]
    assert codec.decode([{"value": 1}], List[Inner]) == [Inner(1)]
    assert codec.decode([1, 2], list) == [1, 2]
    assert codec.decode([1, 2], tuple) == (1, 2)
    assert codec.decode([1, 2], Tuple[int, ...]) == (1, 2)
    assert codec.decode([1, 2], Tuple[int, int]) == (1, 2)
    with pytest.raises(TypeError):
        codec.decode("not a list", List[int])
    with pytest.raises(TypeError):
        codec.decode("not a tuple", Tuple[int, ...])
    with pytest.raises(TypeError):
        codec.decode("not an object", Dict[str, int])


def test_decode_dataclasses_and_their_errors():
    built = codec.decode({"inner": {"value": 1}, "items": [1, 2]}, Outer)
    assert built == Outer(Inner(1), [1, 2], None)
    nested_handle = codec.decode(
        {"inner": {"$handle": "h"}, "items": []}, Outer,
        _handle_store("h", Inner(2)))
    assert nested_handle.inner == Inner(2)
    with pytest.raises(TypeError):
        codec.decode({"inner": {"value": 1}, "items": [], "extra": 1}, Outer)
    with pytest.raises(TypeError):
        codec.decode({"inner": {"value": 1}}, Outer)
    with pytest.raises(TypeError):
        codec.decode([], Outer)


def _handle_store(handle, value):
    store = codec.HandleStore()
    store._items[handle] = value
    return store


def test_schema_for_covers_the_annotation_shapes(monkeypatch):
    assert codec.schema_for(Any) == {}
    assert codec.schema_for(str) == {"type": "string"}
    assert codec.schema_for(bool) == {"type": "boolean"}
    assert codec.schema_for(int) == {"type": "integer"}
    assert codec.schema_for(float) == {"type": "number"}
    assert codec.schema_for(dict) == {"type": "object"}
    assert codec.schema_for(list) == {"type": "array"}
    assert codec.schema_for(tuple) == {"type": "array"}
    assert codec.schema_for(List[int]) == {"type": "array",
                                           "items": {"type": "integer"}}
    assert codec.schema_for(List) == {"type": "array"}
    assert codec.schema_for(Tuple[int, ...]) == {"type": "array",
                                                 "items": {"type": "integer"}}
    assert codec.schema_for(Dict[str, Any]) == {"type": "object"}
    assert codec.schema_for(Union[int, str]) == {}
    assert codec.schema_for(Optional[str]) == {"type": "string"}
    assert codec.schema_for(numpy.ndarray)["type"] == ["array", "object"]
    assert codec.schema_for(pandas.DataFrame)["type"] == ["array", "object"]
    assert codec.schema_for(pandas.Series)["type"] == ["array", "object"]
    schema = codec.schema_for(Inner)
    assert schema["required"] == ["value"]
    assert schema["additionalProperties"] is False
    assert "$handle" in schema["properties"]
    assert codec.schema_for(Inner, depth=3) == {}
    assert codec.schema_for(object()) == {}


def test_schema_for_string_annotations():
    assert codec.schema_for("ndarray")["type"] == ["array", "object"]
    assert codec.schema_for("pd.DataFrame")["type"] == ["array", "object"]
    assert codec.schema_for("Optional[ndarray]")["type"] == ["array", "object"]
    assert codec.schema_for("list[str]") == {"type": "array",
                                             "items": {"type": "string"}}


def test_live_kind_and_examples():
    from typing import Callable

    assert codec.live_kind(Callable) == "unsafe"
    assert codec.live_kind(Optional[Callable]) == "unsafe"
    assert codec.live_kind(str) is None
    assert codec.example_for(str) == "sample"
    assert codec.example_for(bool) is False
    assert codec.example_for(int) == 1
    assert codec.example_for(float) == 1.0
    assert codec.example_for(numpy.ndarray) == []
    assert codec.example_for(pandas.DataFrame) == []
    assert codec.example_for(list) == []
    assert codec.example_for(dict) == {}
    assert codec.example_for(List[int]) == [1]
    assert codec.example_for(List[Inner]) == [{"value": 1}]
    assert codec.example_for(Tuple[int, int]) == [1]
    assert codec.example_for(Tuple[str, ...]) == []
    assert codec.example_for(Inner) == {"value": 1}
    assert codec.example_for(Any) is None
    assert codec.example_for(object()) is None


def test_resolved_hints_falls_back_for_unresolvable_annotations():
    assert codec._hints(BrokenHint) == {}
    assert codec._build_dataclass(BrokenHint, {"value": 1}, None) == BrokenHint(1)
