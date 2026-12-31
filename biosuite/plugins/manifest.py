"""Central plugin manifest: declarative capabilities, permissions and metadata.

A manifest is plain data (``plugin.json`` or a Python ``PluginManifest``).  It
never imports or executes plugin code; the registry validates it before any
handler can be called.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .errors import MANIFEST_INVALID, PluginError

__all__ = [
    "API_VERSION",
    "ISOLATION_MODES",
    "PERMISSION_DEFAULTS",
    "SAFETY_CLASSES",
    "UI_KINDS",
    "PluginCapability",
    "PluginManifest",
    "load_manifest",
    "parse_manifest",
]

API_VERSION = "8.0"
SAFETY_CLASSES = frozenset({"read_only", "file_output", "network", "unsafe"})
UI_KINDS = frozenset({"menu", "tab", "form", "none"})
ISOLATION_MODES = frozenset({"in_process", "worker"})
PERMISSION_DEFAULTS: Dict[str, Any] = {
    "fs_scope": "none",
    "network": False,
    "subprocess": False,
}

_MANIFEST_KEYS = frozenset({
    "name", "version", "api_version", "description", "author",
    "capabilities", "ui", "permissions", "dependencies",
    "isolation", "timeout_seconds", "memory_limit_mb",
})
_CAPABILITY_KEYS = frozenset({
    "id", "title", "summary", "input_schema", "output_schema",
    "handler", "safety_class",
})
_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")


def _invalid(message: str, details: Any = None) -> PluginError:
    return PluginError(MANIFEST_INVALID, message, details)


def _text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{field_name} must be a non-empty string")
    return value


def _schema(value: Any, field_name: str) -> dict:
    """Validate one JSON Schema object against the supported keyword subset."""
    if not isinstance(value, dict) or value.get("type") != "object":
        raise _invalid(f"{field_name} must be a JSON Schema object with type 'object'")
    if "properties" in value and not isinstance(value["properties"], dict):
        raise _invalid(f"{field_name} properties must be an object")
    from ..agent.validation import SchemaError, validate
    try:
        validate({}, value)
    except SchemaError as exc:
        raise _invalid(
            f"{field_name} uses an unsupported JSON Schema keyword: {exc}") from exc
    return value


@dataclass(frozen=True)
class PluginCapability:
    """One capability a plugin exposes through the headless registry."""

    id: str
    title: str
    summary: str
    input_schema: dict
    output_schema: dict
    handler: str
    safety_class: str = "read_only"

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _NAME_RE.match(self.id):
            raise _invalid(f"capability id {self.id!r} must match {_NAME_RE.pattern}")
        _text(self.title, "capability.title")
        _text(self.summary, "capability.summary")
        if not isinstance(self.handler, str) or not self.handler.isidentifier():
            raise _invalid(f"capability {self.id!r}: handler must be a Python identifier")
        if self.safety_class not in SAFETY_CLASSES:
            raise _invalid(
                f"capability {self.id!r}: unknown safety_class {self.safety_class!r}")
        _schema(self.input_schema, f"capability {self.id!r} input_schema")
        _schema(self.output_schema, f"capability {self.id!r} output_schema")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "summary": self.summary,
            "handler": self.handler,
            "safety_class": self.safety_class,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
        }


@dataclass(frozen=True)
class PluginManifest:
    """Declarative description of a plugin and its capabilities."""

    name: str
    version: str
    description: str
    author: str
    capabilities: Tuple[PluginCapability, ...]
    api_version: str = API_VERSION
    ui: dict = field(default_factory=dict)
    permissions: dict = field(default_factory=dict)
    dependencies: Tuple[str, ...] = ()
    isolation: str = "in_process"
    timeout_seconds: float = 30.0
    memory_limit_mb: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.match(self.name):
            raise _invalid(f"manifest name {self.name!r} must match {_NAME_RE.pattern}")
        if not isinstance(self.version, str) or not _VERSION_RE.match(self.version):
            raise _invalid(
                f"manifest version {self.version!r} must look like MAJOR.MINOR.PATCH")
        if not isinstance(self.api_version, str) or not self.api_version:
            raise _invalid("manifest api_version must be a non-empty string")
        if self.api_version.split(".")[0] != API_VERSION.split(".")[0]:
            raise _invalid(
                f"plugin {self.name!r} targets plugin API {self.api_version}; "
                f"this BioSuite supports {API_VERSION.split('.')[0]}.x")
        _text(self.description, "manifest description")
        _text(self.author, "manifest author")
        caps = tuple(self.capabilities)
        if not caps:
            raise _invalid(f"plugin {self.name!r} must declare at least one capability")
        if not all(isinstance(cap, PluginCapability) for cap in caps):
            raise _invalid("manifest capabilities must be PluginCapability instances")
        ids = [cap.id for cap in caps]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            raise _invalid(
                f"plugin {self.name!r} declares duplicate capability ids: {duplicates}")
        object.__setattr__(self, "capabilities", caps)
        object.__setattr__(self, "ui", self._validated_ui())
        object.__setattr__(self, "permissions", self._validated_permissions())
        deps = tuple(self.dependencies)
        if not all(isinstance(dep, str) and dep.strip() for dep in deps):
            raise _invalid("manifest dependencies must be non-empty strings")
        object.__setattr__(self, "dependencies", deps)
        self._validate_isolation_limits()

    def _validate_isolation_limits(self) -> None:
        if self.isolation not in ISOLATION_MODES:
            raise _invalid(
                f"manifest isolation {self.isolation!r} must be one of {sorted(ISOLATION_MODES)}")
        timeout = self.timeout_seconds
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or timeout <= 0):
            raise _invalid("manifest timeout_seconds must be a positive number")
        limit = self.memory_limit_mb
        if limit is not None and (
                isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise _invalid("manifest memory_limit_mb must be a positive integer or null")

    def _validated_ui(self) -> dict:
        ui = self.ui
        if not isinstance(ui, dict):
            raise _invalid("manifest ui must be an object")
        kind = ui.get("kind", "none")
        if kind not in UI_KINDS:
            raise _invalid(
                f"manifest ui.kind {kind!r} must be one of {sorted(UI_KINDS)}")
        return dict(ui)

    def _validated_permissions(self) -> dict:
        perms = self.permissions
        if not isinstance(perms, dict):
            raise _invalid("manifest permissions must be an object")
        unknown = sorted(set(perms) - set(PERMISSION_DEFAULTS))
        if unknown:
            raise _invalid(f"manifest permissions contain unknown keys: {unknown}")
        merged = dict(PERMISSION_DEFAULTS)
        merged.update(perms)
        if not isinstance(merged["fs_scope"], str) or not merged["fs_scope"]:
            raise _invalid("manifest permissions.fs_scope must be a non-empty string")
        for flag in ("network", "subprocess"):
            if not isinstance(merged[flag], bool):
                raise _invalid(f"manifest permissions.{flag} must be a boolean")
        return merged

    def qualified_id(self, capability_id: str) -> str:
        """Return the registry id ``plugin.<name>.<capability>``."""
        return f"plugin.{self.name}.{capability_id}"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "api_version": self.api_version,
            "description": self.description,
            "author": self.author,
            "capabilities": [cap.to_dict() for cap in self.capabilities],
            "ui": dict(self.ui),
            "permissions": dict(self.permissions),
            "dependencies": list(self.dependencies),
            "isolation": self.isolation,
            "timeout_seconds": self.timeout_seconds,
            "memory_limit_mb": self.memory_limit_mb,
        }


def parse_manifest(data: Any) -> PluginManifest:
    """Build a :class:`PluginManifest` from decoded ``plugin.json`` data."""
    if not isinstance(data, dict):
        raise _invalid("manifest must be a JSON object")
    unknown = sorted(set(data) - _MANIFEST_KEYS)
    if unknown:
        raise _invalid(f"manifest has unknown keys: {unknown}")
    for key in ("name", "version", "description", "author", "capabilities"):
        if key not in data:
            raise _invalid(f"manifest is missing required key {key!r}")
    raw_capabilities = data["capabilities"]
    if not isinstance(raw_capabilities, list):
        raise _invalid("manifest capabilities must be a list")
    dependencies = data.get("dependencies", [])
    if not isinstance(dependencies, list):
        raise _invalid("manifest dependencies must be a list")
    capabilities: List[PluginCapability] = []
    for index, raw in enumerate(raw_capabilities):
        if not isinstance(raw, dict):
            raise _invalid(f"manifest capabilities[{index}] must be an object")
        cap_unknown = sorted(set(raw) - _CAPABILITY_KEYS)
        if cap_unknown:
            raise _invalid(
                f"manifest capabilities[{index}] has unknown keys: {cap_unknown}")
        for key in ("id", "title", "summary", "input_schema", "output_schema", "handler"):
            if key not in raw:
                raise _invalid(
                    f"manifest capabilities[{index}] is missing required key {key!r}")
        capabilities.append(PluginCapability(
            id=raw["id"],
            title=raw["title"],
            summary=raw["summary"],
            input_schema=raw["input_schema"],
            output_schema=raw["output_schema"],
            handler=raw["handler"],
            safety_class=raw.get("safety_class", "read_only"),
        ))
    return PluginManifest(
        name=data["name"],
        version=data["version"],
        description=data["description"],
        author=data["author"],
        capabilities=tuple(capabilities),
        api_version=data.get("api_version", API_VERSION),
        ui=data.get("ui", {}),
        permissions=data.get("permissions", {}),
        dependencies=tuple(dependencies),
        isolation=data.get("isolation", "in_process"),
        timeout_seconds=data.get("timeout_seconds", 30.0),
        memory_limit_mb=data.get("memory_limit_mb"),
    )


def load_manifest(path: Any) -> PluginManifest:
    """Read and validate a ``plugin.json`` file."""
    manifest_path = Path(path)
    try:
        raw = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise _invalid(f"cannot read manifest {manifest_path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _invalid(f"manifest {manifest_path} is not valid JSON: {exc}") from exc
    return parse_manifest(data)
