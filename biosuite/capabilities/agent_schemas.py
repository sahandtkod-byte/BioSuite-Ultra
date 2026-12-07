"""Agent-facing descriptors for every catalogued capability (stdlib only).

The catalog answers *what BioSuite can do*; this module answers *how an
external agent may call it*.  Every one of the reviewed catalog entries gets a
descriptor with an input/output JSON Schema, a safety class, an invocation mode
and, when the entry cannot be called from JSON, an explicit refusal reason.

Descriptors are generated from the reviewed catalog and the real function
signatures by :func:`build_descriptors` and shipped as the static sidecar
``agent_schemas.json``.  Generation is a human-reviewed act: the test suite
re-derives the sidecar and fails when it drifts.  Loading the sidecar never
imports a ``biosuite.core`` module, so discovery stays cheap and side-effect
free.

Schema dialect: JSON Schema 2020-12.  The subset used here (type, properties,
required, additionalProperties, enum, minimum, maximum, minLength, minItems,
maxItems, items) is validated by :mod:`biosuite.agent.validation`. Every
descriptor also carries ``path_modes``: the reviewed sandbox mode
(input/output, file/directory) for each file-system parameter.
"""
from __future__ import annotations

import inspect
import json
import re
import typing
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

from biosuite.agent.codec import example_for, live_kind, schema_for

__all__ = [
    "AGENT_SCHEMA_VERSION",
    "JSON_SCHEMA_DIALECT",
    "SAFETY_CLASSES",
    "build_descriptors",
    "dumps_descriptors",
    "descriptor",
    "descriptors",
    "load_descriptors",
    "schema_path",
]

AGENT_SCHEMA_VERSION = "1.1.0"
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SAFETY_CLASSES = (
    "read_only",
    "file_input",
    "file_output",
    "external_engine",
    "network_optional",
    "unsafe",
)
INVOCATION_MODES = ("sync", "sync+job", "unsupported")

MAX_STRING = 1_000_000
MAX_ARRAY = 1000
MAX_OBJECT_PROPERTIES = 64

SIDECAR = Path(__file__).with_name("agent_schemas.json")

# ── reviewed classification tables (deterministic, no heuristics at runtime) ─

# Entries that mutate process-wide state, user configuration or the log rather
# than compute a result.  They stay catalogued and discoverable but are never
# invocable.
UNSAFE: Dict[str, str] = {
    "plugin.get_plugin_manager": "returns the live plugin manager and mutates process-wide plugin state",
    "provenance.get_global_tracker": "returns the live provenance tracker singleton",
    "provenance.tracked": "decorator that registers a tracker on a live callable",
    "parallel.get_default_pool": "returns the process-wide worker pool",
    "parallel.shutdown_default_pool": "shuts down the process-wide worker pool",
    "utils.save_config": "writes the user configuration file outside a bounded sandbox",
    "utils.save_session": "writes the user session file outside a bounded sandbox",
    "utils.autosave_session": "writes the user session file outside a bounded sandbox",
    "log.get_logger": "returns a configured process logger",
    "log.log_error": "writes to the process log",
    "utils.get_api_key": "returns a stored credential",
    "utils.set_api_key": "stores a credential",
    "utils.prompt_api_key": "interactive credential prompt",
    "utils.load_config": "reads user configuration that may hold credentials",
    "utils.load_session": "reads persisted user session state",
    "utils.set_theme": "mutates process-wide matplotlib settings",
    "utils.safe_float_input": "interactive terminal prompt; would block an unattended agent",
    "utils.safe_int_input": "interactive terminal prompt; would block an unattended agent",
    "utils.safe_list_input": "interactive terminal prompt; would block an unattended agent",
    "utils.ask_save_plot": "interactive save dialog; writes wherever the user points it",
    "utils.secure_temp_path": "creates temporary files outside a request-scoped sandbox",
    "log.log_performance": "writes to the process log",
    "log.log_warning": "writes to the process log",
    "log.log_step": "writes to the process log",
}

# Entries whose optional-only signature hides a required real-world input.
UNSUPPORTED_REASONS: Dict[str, str] = {
    "validators.validate_sequence": "returns a decorator, not JSON data",
    "validators.validate_file_extension": "returns a decorator, not JSON data",
    "validators.validate_dataframe_columns": "returns a decorator, not JSON data",
    "validators.validate_range": "returns a decorator, not JSON data",
    "validators.retry_on_error": "returns a decorator, not JSON data",
}

# Capability families whose invocation may be slow or launch a local executable;
# they are offered as jobs as well as synchronous calls.
JOB_FAMILIES = frozenset({
    "alignment", "assembly", "bayesian_phylogeny", "blast", "docking",
    "md_simulation", "ml_phylogeny", "msa", "peak_calling", "quantification",
    "read_aligner", "structure", "structure_prediction", "trimming",
})
NETWORK_MODULE = "databases"

# Illustrative placeholder inputs for generated examples.  They are schema
# examples, not claims about a scientific result.
SAMPLE_STRINGS = {
    "seq": "ATGCGTACGTAGCTAGCTAGCTA",
    "seq1": "ATGCGTACGTAGCTA",
    "seq2": "ATGCGTACGTAGCTG",
    "sequence": "ATGCGTACGTAGCTAGCTAGCTA",
    "target_seq": "ATGGCCATTGTAATGGGCCGCTGA",
    "query_seq": "ATGCGTACGTAGCTAGCTAGCTA",
    "template": "ATGCGTACGTAGCTAGCTAGCTA",
    "fwd_primer": "ATGCGTACGT",
    "rev_primer": "AGCTAGCTAG",
    "product": "ATGCGTACGTAGCTAGCTAGCTA",
    "expected_insert": "ATGCGTACGT",
    "vector_backbone": "AGCTAGCTAGCTAGCTAGCTAGCT",
    "qual_string": "IIIIHHHHGGGGFFFF",
    "pdb_id": "1CRN",
}



def schema_path() -> Path:
    """Return the path of the packaged descriptor sidecar."""
    return SIDECAR


def _read_sidecar() -> Dict[str, Any]:
    with SIDECAR.open("r", encoding="utf-8") as handle:
        return json.load(handle)


_CACHE: Optional[Dict[str, Any]] = None


def load_descriptors() -> Dict[str, Any]:
    """Load the packaged sidecar once and return it (never mutated by callers)."""
    global _CACHE
    if _CACHE is None:
        _CACHE = _read_sidecar()
    return _CACHE


def descriptors() -> List[Dict[str, Any]]:
    """Return every descriptor in catalog order."""
    return [deepcopy(row) for row in load_descriptors()["capabilities"]]


def descriptor(capability_id: str) -> Dict[str, Any]:
    """Return one descriptor by id; raise ``KeyError`` for an unknown id."""
    for row in load_descriptors()["capabilities"]:
        if row["capability_id"] == capability_id:
            return deepcopy(row)
    raise KeyError(capability_id)


# ── schema derivation ────────────────────────────────────────────────────────

_DOC_PARAMETER = re.compile(r"^\s{4}([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*:\s*(.+)$")


def _docstring_parameters(doc: str) -> Dict[str, str]:
    """Extract ``Args:`` descriptions from a Google-style docstring."""
    descriptions: Dict[str, str] = {}
    lines = (doc or "").splitlines()
    inside = False
    for line in lines:
        stripped = line.strip()
        if re.match(r"^(Args|Arguments|Parameters):\s*$", stripped):
            inside = True
            continue
        if inside and re.match(r"^(Returns|Raises|Yields|Examples?|Note|Notes):", stripped):
            break
        if inside:
            match = _DOC_PARAMETER.match(line)
            if match:
                descriptions[match.group(1)] = match.group(2).strip().rstrip(".")
    return descriptions

_DEFAULT_SCHEMAS = {
    "str": {"type": "string"},
    "int": {"type": "integer"},
    "float": {"type": "number"},
    "bool": {"type": "boolean"},
    "list": {"type": "array"},
    "tuple": {"type": "array"},
    "set": {"type": "array"},
    "dict": {"type": "object"},
}


def _resolved_hints(function) -> Dict[str, Any]:
    """Resolve string annotations against the function's module globals."""
    try:
        return dict(typing.get_type_hints(function))
    except (NameError, TypeError):
        return {}


def _default_schema(default: Any) -> Dict[str, Any]:
    if default is inspect.Parameter.empty or default is None:
        return {}
    name = type(default).__name__
    if name in _DEFAULT_SCHEMAS:
        return dict(_DEFAULT_SCHEMAS[name])
    return {}


def _without_null(schema: Dict[str, Any]) -> Dict[str, Any]:
    kind = schema.get("type")
    if isinstance(kind, list) and "null" in kind:
        remaining = [entry for entry in kind if entry != "null"]
        schema = dict(schema)
        schema["type"] = remaining[0] if len(remaining) == 1 else remaining
    return schema


def _parameter_schema(name: str, hint: Any, default: Any,
                      required: bool, description: str) -> Dict[str, Any]:
    """Build one closed input schema; every parameter gets a JSON form."""
    schema = schema_for(hint)
    if not schema:
        schema = _default_schema(default)
    if required:
        schema = _without_null(schema)
    if schema.get("type") == "string":
        schema.setdefault("maxLength", MAX_STRING)
    schema["description"] = description or name.replace("_", " ")
    return schema


def _return_schema(annotation: Any) -> Dict[str, Any]:
    """Every return value has a JSON projection; the marker means any JSON."""
    return schema_for(annotation) or {"description": "any JSON value"}


def _example_arguments(hints: Dict[str, Any], required: List[str]
                       ) -> Dict[str, Any]:
    arguments: Dict[str, Any] = {}
    for name in required:
        if name in SAMPLE_STRINGS:
            arguments[name] = SAMPLE_STRINGS[name]
        else:
            arguments[name] = example_for(hints.get(name, inspect.Parameter.empty),
                                          name)
    return arguments


def _safety_class(capability, path_modes: Dict[str, str],
                  live_unsafe: bool = False) -> str:
    if capability.id in UNSAFE or live_unsafe:
        return "unsafe"
    if capability.module.split("/")[0] == NETWORK_MODULE:
        return "network_optional"
    if any(mode.startswith("output") for mode in path_modes.values()) \
            or capability.function in ("make_database",):
        return "file_output"
    if path_modes:
        return "file_input"
    if capability.requires_tools:
        return "external_engine"
    return "read_only"


def _live_label(annotation: Any) -> str:
    name = getattr(annotation, "__name__", None)
    return name or str(annotation).replace("typing.", "")


def _signature_of(function):
    """Return the call signature, or ``None`` when the callable exposes none."""
    try:
        return inspect.signature(function)
    except (TypeError, ValueError):
        return None


def _describe(capability) -> Dict[str, Any]:
    import importlib

    module = importlib.import_module("biosuite.core." + capability.module.replace("/", "."))
    function = getattr(module, capability.function)
    signature = _signature_of(function)
    doc_parameters = _docstring_parameters(
        inspect.cleandoc(getattr(function, "__doc__", "") or ""))
    hints = _resolved_hints(function) if signature is not None else {}
    parameters: Dict[str, Any] = {}
    required: List[str] = []
    omitted: List[Dict[str, str]] = []
    blocked_required: List[str] = []
    live_unsafe = False
    if signature is None:
        blocked_required.append("signature (callable exposes no signature)")
    else:
        for parameter in signature.parameters.values():
            if parameter.kind is parameter.VAR_POSITIONAL:
                blocked_required.append("%s (*args)" % parameter.name)
                continue
            if parameter.kind is parameter.VAR_KEYWORD:
                omitted.append({
                    "name": parameter.name,
                    "reason": "**kwargs cannot be expressed in JSON; key-word "
                              "options are not exposed by this descriptor",
                })
                continue
            hint = hints.get(parameter.name, parameter.annotation)
            required_here = parameter.default is parameter.empty
            live = live_kind(hint)
            if live:
                if required_here:
                    blocked_required.append("%s (%s)" % (parameter.name, _live_label(hint)))
                    live_unsafe = live_unsafe or live == "unsafe"
                else:
                    omitted.append({
                        "name": parameter.name,
                        "reason": "live object with no JSON form; the "
                                  "implementation default is used",
                    })
                continue
            parameters[parameter.name] = _parameter_schema(
                parameter.name, hint, parameter.default, required_here,
                doc_parameters.get(parameter.name, ""),
            )
            if required_here:
                required.append(parameter.name)

    reasons: List[str] = []
    if capability.id in UNSAFE:
        reasons.append(UNSAFE[capability.id])
    if capability.id in UNSUPPORTED_REASONS:
        reasons.append(UNSUPPORTED_REASONS[capability.id])
    if blocked_required:
        reasons.append(
            "requires a live in-process object that JSON cannot carry; "
            "no JSON form: " + ", ".join(sorted(blocked_required)))
    output_schema = _return_schema(signature.return_annotation) if signature else {}

    from biosuite.agent.paths import classify as classify_path

    path_modes = {}
    for name in parameters:
        path_mode = classify_path(capability.id, name)
        if path_mode is not None:
            path_modes[name] = path_mode
    safety = _safety_class(capability, path_modes, live_unsafe)
    supported = not reasons
    if not supported:
        mode = "unsupported"
    elif capability.module.split("/")[0] in JOB_FAMILIES:
        mode = "sync+job"
    else:
        mode = "sync"

    examples: List[Dict[str, Any]] = []
    if supported:
        examples.append({
            "arguments": _example_arguments(hints, required),
            "illustrative": True,
            "note": "placeholder arguments that satisfy the schema; not a scientific result",
        })

    return {
        "capability_id": capability.id,
        "title": capability.summary.split(";")[0].strip() or capability.id,
        "summary": capability.summary,
        "module": capability.module,
        "function": capability.function,
        "safety_class": safety,
        "invocation": mode,
        "unsupported_reason": "; ".join(reasons) if reasons else None,
        "input_schema": {
            "$schema": JSON_SCHEMA_DIALECT,
            "type": "object",
            "properties": parameters,
            "required": required,
            "additionalProperties": False,
        },
        "output_schema": output_schema,
        "examples": examples,
        "required_inputs": required,
        "path_parameters": sorted(path_modes),
        "path_modes": {name: path_modes[name] for name in sorted(path_modes)},
        "requires_tools": list(capability.requires_tools),
        "requires_packages": list(capability.requires_packages),
        "engine_gate": bool(capability.requires_tools)
        and not capability.function.startswith("check_"),
        "fallback": (
            "not_required" if not capability.requires_tools
            else "documented"
            if re.search(r"built-in|fallback", capability.summary, re.IGNORECASE)
            else "none"),
        "uses_network": capability.module.split("/")[0] == NETWORK_MODULE,
        "omitted_parameters": omitted,
        "timeout_seconds": 60 if mode == "sync+job" else 30,
        "max_result_bytes": 1_048_576,
    }


def build_descriptors() -> Dict[str, Any]:
    """Derive every descriptor from the reviewed catalog and real signatures."""
    from .catalog import CATALOG_VERSION, list_capabilities

    rows = [_describe(capability) for capability in list_capabilities()]
    return {
        "schema_version": AGENT_SCHEMA_VERSION,
        "json_schema_dialect": JSON_SCHEMA_DIALECT,
        "catalog_version": CATALOG_VERSION,
        "catalog_total": len(rows),
        "capabilities": rows,
    }


def dumps_descriptors() -> str:
    """Return the canonical sidecar text (stable ordering, trailing newline)."""
    return json.dumps(build_descriptors(), indent=1, sort_keys=False,
                      ensure_ascii=True) + "\n"


if __name__ == "__main__":
    SIDECAR.write_text(dumps_descriptors(), encoding="utf-8")
