"""JSON <-> Python value bridge for agent capability invocation.

The catalog calls into scientific code that speaks in arrays, data frames and
result dataclasses.  An agent speaks JSON.  This module is the single, explicit
translation layer between the two: it derives a JSON schema fragment from a type
annotation, decodes caller-supplied JSON into the annotated Python value, and
projects a return value back onto JSON.

Values that have no honest JSON form (a live logger, a callable, an open
matplotlib axes) are refused by :func:`encode` with :class:`OpaqueObject`; the
invoker answers those with a handle plus a short, lossy projection instead of
dropping the capability.  Live result objects travel between calls through
:class:`HandleStore`, so a producer's result can be handed to a formatter
without leaving the process.
"""
from __future__ import annotations

import dataclasses
import inspect
import math
import threading
import types
import typing
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional, get_args, get_origin

__all__ = [
    "HANDLE_KEY", "HandleStore", "OpaqueObject", "decode", "encode",
    "example_for", "live_kind", "schema_for", "type_name",
]

HANDLE_KEY = "$handle"

#: Annotations whose instances can neither be carried in JSON nor built from
#: caller data.  ``unsafe`` would let an agent run arbitrary code; ``blocked``
#: covers live GUI/log/session objects the process alone can create.
LIVE_TYPES: Dict[str, str] = {
    "Callable": "unsafe",
    "Logger": "unsafe",
    "Exception": "blocked",
    "Axes": "blocked",
    "Figure": "blocked",
    "Canvas": "blocked",
}

_PRIMITIVES = {
    "str": {"type": "string"},
    "int": {"type": "integer"},
    "float": {"type": "number"},
    "bool": {"type": "boolean"},
    "dict": {"type": "object"},
    "list": {"type": "array"},
    "tuple": {"type": "array"},
    "set": {"type": "array"},
    "frozenset": {"type": "array"},
}

#: Spellings produced by ``from __future__ import annotations`` and by hand.
_ARRAY_NAMES = frozenset({"ndarray", "np.ndarray", "numpy.ndarray",
                          "ndarray|None", "Optional[ndarray]"})
_FRAME_NAMES = frozenset({"pd.DataFrame", "DataFrame", "pandas.DataFrame",
                          "pd.DataFrame|None", "Optional[pd.DataFrame]"})
_SERIES_NAMES = frozenset({"pd.Series", "Series", "pandas.Series",
                           "pd.Series|None", "Optional[pd.Series]"})


class OpaqueObject(Exception):
    """A value with no JSON projection (carries the live object)."""

    def __init__(self, value: Any) -> None:
        super().__init__(type(value).__name__)
        self.value = value


class HandleStore:
    """Bounded, thread-safe store for live objects referenced by handle id.

    Handles are opaque random ids scoped to one gateway process.  The store is
    deliberately small: it exists so one call can pass its result to the next,
    not as a general object database.
    """

    def __init__(self, limit: int = 32) -> None:
        if limit < 1:
            raise ValueError("handle store limit must be positive")
        self._limit = limit
        self._items: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.Lock()

    def put(self, value: Any) -> str:
        handle = "h_" + uuid.uuid4().hex
        with self._lock:
            self._items[handle] = value
            while len(self._items) > self._limit:
                self._items.popitem(last=False)
        return handle

    def get(self, handle: Any) -> Any:
        if not isinstance(handle, str):
            raise KeyError(handle)
        with self._lock:
            try:
                value = self._items[handle]
            except KeyError:
                raise KeyError(handle) from None
            self._items.move_to_end(handle)
            return value

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def type_name(value: Any) -> str:
    """Return the short class name used in schemas and projections."""
    return type(value).__name__


def _is_union(origin: Any) -> bool:
    """True for ``Optional[X]`` and for the PEP 604 ``X | None`` spelling.

    ``typing.get_type_hints`` rewrites ``X | None`` into ``typing.Optional[X]``
    on Python 3.10 and leaves it as ``types.UnionType`` from 3.11 on, so both
    origins have to be recognised or the derived schema would depend on the
    interpreter that generated it.
    """
    return origin is typing.Union or origin is types.UnionType


def _name(annotation: Any) -> str:
    if annotation is inspect.Parameter.empty:
        return ""
    if isinstance(annotation, str):
        return annotation.replace(" ", "")
    origin = get_origin(annotation)
    if _is_union(origin):
        return "Optional[%s]" % "|".join(
            _name(arg) for arg in get_args(annotation) if arg is not type(None))
    if origin is not None:
        args = get_args(annotation)
        if not args:
            return getattr(origin, "__name__", str(origin))
        inner = ",".join(_name(arg) for arg in args)
        return "%s[%s]" % (getattr(origin, "__name__", str(origin)), inner)
    name = getattr(annotation, "__name__", None)
    if name is None:
        return str(annotation).replace("<class '", "").replace("'>", "")
    return name


def live_kind(annotation: Any) -> Optional[str]:
    """Return ``unsafe``/``blocked`` when an annotation names a live type."""
    annotation = _unwrap(annotation)
    return LIVE_TYPES.get(_name(annotation))


def _unwrap(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if _is_union(origin):
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _hints(target: Any) -> Dict[str, Any]:
    try:
        return dict(typing.get_type_hints(target))
    except (NameError, TypeError):
        return {}


# ── JSON projection ────────────────────────────────────────────────────────

def encode(value: Any, depth: int = 0) -> Any:
    """Project a Python value onto JSON data; raise for live objects."""
    if depth > 32:
        raise OpaqueObject(value)
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise OpaqueObject(value)
        return float(value)
    if isinstance(value, dict):
        projected: Dict[str, Any] = {}
        for key, entry in value.items():
            if not isinstance(key, str):
                raise OpaqueObject(value)
            projected[key] = encode(entry, depth + 1)
        return projected
    if isinstance(value, (list, tuple)):
        return [encode(entry, depth + 1) for entry in value]
    if isinstance(value, (set, frozenset)):
        return [encode(entry, depth + 1) for entry in sorted(value, key=str)]

    module = type(value).__module__ or ""
    if module.startswith("numpy"):
        if getattr(value, "ndim", 0) == 0 and callable(getattr(value, "item", None)):
            return encode(value.item(), depth + 1)
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            return encode(tolist(), depth + 1)
    if module.startswith("pandas"):
        if type_name(value) == "DataFrame":
            return encode(value.to_dict(orient="records"), depth + 1)
        if type_name(value) == "Series":
            return encode(list(value), depth + 1)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: encode(getattr(value, field.name), depth + 1)
                for field in dataclasses.fields(value)}
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        converted = to_dict()
        if isinstance(converted, dict):
            return encode(converted, depth + 1)
    raise OpaqueObject(value)


# ── schema derivation ─────────────────────────────────────────────────────

def _object_schema(annotation: Any, depth: int) -> Dict[str, Any]:
    """Describe a dataclass as a closed JSON object, or accept a live handle."""
    fields = dataclasses.fields(annotation)
    hints = _hints(annotation)
    properties: Dict[str, Any] = {
        HANDLE_KEY: {
            "type": "string",
            "description": "handle id of a live object returned by an earlier call",
        },
    }
    required: List[str] = []
    for field in fields:
        properties[field.name] = schema_for(hints.get(field.name, field.type),
                                            depth + 1)
        if field.default is dataclasses.MISSING \
                and field.default_factory is dataclasses.MISSING:
            required.append(field.name)
    schema: Dict[str, Any] = {"type": "object", "properties": properties,
                              "additionalProperties": False}
    if required:
        schema["required"] = required
    return schema


def schema_for(annotation: Any, depth: int = 0) -> Dict[str, Any]:
    """Derive the JSON schema fragment for one annotation; ``{}`` means any."""
    annotation = _unwrap(annotation)
    name = _name(annotation)
    if name in ("", "Any", "object", "inspect._empty"):
        return {}
    if name in _ARRAY_NAMES or name.startswith("ndarray[") or name.endswith("ndarray]"):
        return {"type": ["array", "object"], "description":
                "nested list of numbers, or {'$type': 'ndarray', 'data': [...]}"}
    if name in _FRAME_NAMES:
        return {"type": ["array", "object"], "description":
                "records (list of objects), column mapping, or "
                "{'$type': 'dataframe', 'columns', 'records'}"}
    if name in _SERIES_NAMES:
        return {"type": ["array", "object"], "description":
                "list of values or {'$type': 'series', 'values', 'index'}"}
    if name in _PRIMITIVES:
        return dict(_PRIMITIVES[name])
    if isinstance(annotation, str):
        for prefix, kind in (("list[", "array"), ("tuple[", "array"),
                             ("dict[", "object")):
            if name.startswith(prefix) and name.endswith("]"):
                if kind == "object":
                    return {"type": "object"}
                return {"type": "array",
                        "items": schema_for(name[len(prefix):-1], depth + 1)}
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (list, typing.List) or name in ("List", "list"):
        return {"type": "array", "items": schema_for(args[0], depth + 1)} \
            if args else {"type": "array"}
    if origin in (tuple, typing.Tuple) or name in ("Tuple", "tuple"):
        item = args[0] if args else inspect.Parameter.empty
        if len(args) == 2 and args[1] is Ellipsis:
            item = args[0]
        return {"type": "array", "items": schema_for(item, depth + 1)} \
            if item is not inspect.Parameter.empty else {"type": "array"}
    if origin in (dict, typing.Dict) or name in ("Dict", "dict"):
        return {"type": "object"}
    if _is_union(origin):
        return {}
    if isinstance(annotation, type):
        for base, label in ((int, "int"), (float, "float"), (str, "str")):
            if issubclass(annotation, base):
                return dict(_PRIMITIVES[label])
        if dataclasses.is_dataclass(annotation) and depth <= 2:
            return _object_schema(annotation, depth)
    return {}


# ── decoding ──────────────────────────────────────────────────────────────

def _to_ndarray(value: Any) -> Any:
    import numpy

    return numpy.asarray(value)


def _to_frame(records: Any, columns: Optional[List[str]]) -> Any:
    import pandas

    frame = pandas.DataFrame(records)
    return frame[columns] if columns else frame


def _to_series(values: Any, index: Optional[List[Any]], name: Optional[str]) -> Any:
    import pandas

    return pandas.Series(values, index=index, name=name)


def decode(value: Any, annotation: Any, store: Optional[HandleStore] = None) -> Any:
    """Decode one JSON argument according to its annotation.

    ``{"$handle": "..."}`` is resolved from ``store`` before anything else.
    Raises ``KeyError`` for an unknown handle and ``TypeError`` for a value that
    cannot be built.
    """
    if isinstance(value, dict) and HANDLE_KEY in value:
        if store is None:
            raise KeyError(value[HANDLE_KEY])
        return store.get(value[HANDLE_KEY])
    annotation = _unwrap(annotation)
    name = _name(annotation)
    if name in ("", "Any", "object", "inspect._empty"):
        if isinstance(value, dict) and value.get("$type") == "ndarray":
            return _to_ndarray(value.get("data"))
        return value
    if name in _ARRAY_NAMES or name.startswith("ndarray[") or name.endswith("ndarray]"):
        if isinstance(value, dict) and value.get("$type") == "ndarray":
            value = value.get("data")
        return _to_ndarray(value)
    if name in _FRAME_NAMES:
        if isinstance(value, dict) and value.get("$type") == "dataframe":
            return _to_frame(value.get("records", []), value.get("columns"))
        return _to_frame(value, None)
    if name in _SERIES_NAMES:
        if isinstance(value, dict) and value.get("$type") == "series":
            return _to_series(value.get("values", []), value.get("index"),
                              value.get("name"))
        return _to_series(value, None, None)
    if name in _PRIMITIVES:
        if name == "tuple":
            return tuple(value)
        return value
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (list, typing.List):
        if not isinstance(value, list):
            raise TypeError("expected a JSON array")
        item = args[0] if args else inspect.Parameter.empty
        return [decode(entry, item, store) for entry in value]
    if origin in (tuple, typing.Tuple):
        if not isinstance(value, list):
            raise TypeError("expected a JSON array")
        item = args[0] if args and args[0] is not Ellipsis else inspect.Parameter.empty
        return tuple(decode(entry, item, store) for entry in value)
    if origin in (dict, typing.Dict):
        if not isinstance(value, dict):
            raise TypeError("expected a JSON object")
        return value
    if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
        if not isinstance(value, dict):
            raise TypeError("expected a JSON object")
        return _build_dataclass(annotation, value, store)
    if isinstance(annotation, type) and issubclass(annotation, tuple):
        return tuple(value)
    return value


def _build_dataclass(annotation: Any, value: Dict[str, Any],
                     store: Optional[HandleStore]) -> Any:
    fields = {field.name: field for field in dataclasses.fields(annotation)}
    hints = _hints(annotation)
    unknown = sorted(set(value) - set(fields) - {HANDLE_KEY})
    if unknown:
        raise TypeError("unknown field(s) for %s: %s"
                        % (annotation.__name__, ", ".join(unknown)))
    kwargs = {}
    for name, field in fields.items():
        if name in value:
            kwargs[name] = decode(value[name], hints.get(name, field.type), store)
        elif field.default is dataclasses.MISSING \
                and field.default_factory is dataclasses.MISSING:
            raise TypeError("missing field for %s: %s"
                            % (annotation.__name__, name))
    return annotation(**kwargs)


# ── examples ──────────────────────────────────────────────────────────────

def example_for(annotation: Any, name: str = "") -> Any:
    """Return a schema-valid placeholder for one annotated parameter."""
    annotation = _unwrap(annotation)
    label = _name(annotation)
    if label in ("", "Any", "object", "inspect._empty"):
        return None
    if label == "str":
        return "sample"
    if label == "bool":
        return False
    if label == "int":
        return 1
    if label == "float":
        return 1.0
    if label in _ARRAY_NAMES or label in _FRAME_NAMES or label in _SERIES_NAMES:
        return []
    if label in ("list", "tuple", "set", "frozenset", "List", "Tuple", "Set"):
        return []
    if label in ("dict", "Dict"):
        return {}
    origin = get_origin(annotation)
    if origin in (list, typing.List, tuple, typing.Tuple):
        args = get_args(annotation)
        if origin is tuple and args and args[0] is int and len(args) == 2:
            return [1]
        if args and origin in (list, typing.List):
            item = example_for(args[0])
            return [item] if item is not None else []
        return []
    if origin in (dict, typing.Dict):
        return {}
    if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
        hints = _hints(annotation)
        payload: Dict[str, Any] = {}
        for field in dataclasses.fields(annotation):
            if field.default is dataclasses.MISSING \
                    and field.default_factory is dataclasses.MISSING:
                payload[field.name] = example_for(
                    hints.get(field.name, field.type), field.name)
        return payload
    return None
