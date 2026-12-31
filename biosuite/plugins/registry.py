"""Headless capability registry and directory discovery for plugins (stdlib only).

The registry is the single place where a capability-based plugin becomes
visible to every interface: the CLI, the desktop GUI, the REST API and the MCP
gateway all read :meth:`PluginRegistry.list_capabilities` and call
:meth:`PluginRegistry.invoke`.  Nothing here imports Tk, the CLI or the agent
package at module import time.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .base import CapabilityPlugin
from .errors import (
    CAPABILITY_FAILED,
    CAPABILITY_NOT_FOUND,
    INVALID_ARGUMENTS,
    MANIFEST_INVALID,
    PLUGIN_LOAD_FAILED,
    PluginError,
)
from .manifest import API_VERSION, PluginManifest, load_manifest

__all__ = [
    "CapabilityDescriptor",
    "DiscoveryReport",
    "PluginRegistry",
    "discover_plugin_directories",
    "discover_plugins",
    "get_plugin_registry",
    "load_plugin_from_directory",
]


@dataclass(frozen=True)
class CapabilityDescriptor:
    """JSON-serialisable view of one registered plugin capability."""

    id: str
    plugin: str
    plugin_version: str
    local_id: str
    title: str
    summary: str
    safety_class: str
    input_schema: dict
    output_schema: dict
    ui: dict

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "plugin": self.plugin,
            "plugin_version": self.plugin_version,
            "local_id": self.local_id,
            "title": self.title,
            "summary": self.summary,
            "safety_class": self.safety_class,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "ui": dict(self.ui),
        }


def _validate_arguments(arguments: dict, schema: dict) -> List[dict]:
    from ..agent.validation import SchemaError, validate
    try:
        return validate(arguments, schema)
    except SchemaError as exc:
        raise PluginError(
            MANIFEST_INVALID,
            f"capability input schema is not supported by the validator: {exc}") from exc


class PluginRegistry:
    """Registry of plugins and their capabilities (headless, no UI imports)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: Dict[str, CapabilityPlugin] = {}
        self._descriptors: Dict[str, CapabilityDescriptor] = {}
        self._handlers: Dict[str, Callable[..., Any]] = {}
        self._directories: Dict[str, Optional[Path]] = {}

    # -- registration -------------------------------------------------------

    def register(self, plugin: CapabilityPlugin, *,
                 directory: Optional[Any] = None) -> PluginManifest:
        """Register *plugin* atomically: either every capability is wired or none is.

        *directory* is the plugin folder on disk; worker-isolated plugins require it.
        """
        if not isinstance(plugin, CapabilityPlugin):
            raise PluginError(PLUGIN_LOAD_FAILED, "plugin must be a CapabilityPlugin instance")
        manifest = getattr(plugin, "manifest", None)
        if not isinstance(manifest, PluginManifest):
            raise PluginError(
                PLUGIN_LOAD_FAILED,
                "plugin must declare a PluginManifest on its manifest attribute")
        if manifest.name in self._plugins:
            raise PluginError(
                PLUGIN_LOAD_FAILED, f"plugin {manifest.name!r} is already registered")
        if manifest.isolation == "worker" and directory is None:
            raise PluginError(
                PLUGIN_LOAD_FAILED,
                f"plugin {manifest.name!r}: worker isolation requires a plugin directory")
        new_descriptors: Dict[str, CapabilityDescriptor] = {}
        new_handlers: Dict[str, Callable[..., Any]] = {}
        for cap in manifest.capabilities:
            qualified = manifest.qualified_id(cap.id)
            method = getattr(plugin, cap.handler, None)
            if not callable(method):
                raise PluginError(
                    PLUGIN_LOAD_FAILED,
                    f"plugin {manifest.name!r} capability {cap.id!r}: "
                    f"handler {cap.handler!r} is not a callable method")
            new_descriptors[qualified] = CapabilityDescriptor(
                id=qualified,
                plugin=manifest.name,
                plugin_version=manifest.version,
                local_id=cap.id,
                title=cap.title,
                summary=cap.summary,
                safety_class=cap.safety_class,
                input_schema=cap.input_schema,
                output_schema=cap.output_schema,
                ui=dict(manifest.ui),
            )
            new_handlers[qualified] = method
        plugin.on_load()
        with self._lock:
            self._plugins[manifest.name] = plugin
            self._directories[manifest.name] = Path(directory) if directory is not None else None
            self._descriptors.update(new_descriptors)
            self._handlers.update(new_handlers)
        return manifest

    def register_class(self, plugin_class: type) -> PluginManifest:
        """Instantiate a zero-argument plugin class and register the instance."""
        if not (isinstance(plugin_class, type) and issubclass(plugin_class, CapabilityPlugin)):
            raise PluginError(
                PLUGIN_LOAD_FAILED,
                "register_class expects a CapabilityPlugin subclass")
        try:
            instance = plugin_class()
        except Exception as exc:
            raise PluginError(
                PLUGIN_LOAD_FAILED,
                f"could not instantiate plugin class {plugin_class.__name__}: {exc}") from exc
        return self.register(instance)

    def unregister(self, name: str) -> None:
        """Remove a plugin and all of its capabilities."""
        with self._lock:
            plugin = self._plugins.pop(name, None)
            if plugin is None:
                raise PluginError(
                    CAPABILITY_NOT_FOUND, f"no plugin named {name!r} is registered")
            self._directories.pop(name, None)
            for qualified in [q for q, d in self._descriptors.items() if d.plugin == name]:
                del self._descriptors[qualified]
                del self._handlers[qualified]
        plugin.on_unload()

    # -- queries ------------------------------------------------------------

    def list_plugins(self) -> List[dict]:
        """Return a JSON-ready summary of every registered plugin."""
        with self._lock:
            manifests = sorted((p.manifest for p in self._plugins.values()),
                               key=lambda m: m.name)
        return [self._plugin_view(manifest) for manifest in manifests]

    @staticmethod
    def _plugin_view(manifest: PluginManifest) -> dict:
        return {
            "name": manifest.name,
            "version": manifest.version,
            "api_version": manifest.api_version,
            "description": manifest.description,
            "author": manifest.author,
            "capabilities": [manifest.qualified_id(c.id) for c in manifest.capabilities],
            "ui": dict(manifest.ui),
            "permissions": dict(manifest.permissions),
            "dependencies": list(manifest.dependencies),
        }

    def list_capabilities(self) -> List[CapabilityDescriptor]:
        """Return every registered capability descriptor, sorted by id."""
        with self._lock:
            return [self._descriptors[q] for q in sorted(self._descriptors)]

    def get_capability(self, capability_id: str) -> CapabilityDescriptor:
        """Return one descriptor or raise ``CAPABILITY_NOT_FOUND``."""
        with self._lock:
            descriptor = self._descriptors.get(capability_id)
        if descriptor is None:
            raise PluginError(
                CAPABILITY_NOT_FOUND, f"unknown plugin capability {capability_id!r}")
        return descriptor

    def manifest(self) -> dict:
        """Central manifest: API version, plugins and capability descriptors."""
        return {
            "api_version": API_VERSION,
            "plugins": self.list_plugins(),
            "capabilities": [d.to_dict() for d in self.list_capabilities()],
        }

    # -- invocation ---------------------------------------------------------

    def invoke(self, capability_id: str, arguments: Optional[dict] = None, *,
               _allow_worker: bool = True) -> Any:
        """Validate *arguments* against the input schema and run the handler.

        Capabilities of a plugin whose manifest sets ``isolation = "worker"``
        run in a child process with the manifest's timeout and memory limit;
        the worker child calls back with ``_allow_worker=False`` to run the
        handler in-process.
        """
        with self._lock:
            descriptor = self.get_capability(capability_id)
            manifest = self._plugins[descriptor.plugin].manifest
            worker_job = None
            if _allow_worker and manifest.isolation == "worker":
                worker_job = (self._directories[descriptor.plugin],
                              manifest.timeout_seconds, manifest.memory_limit_mb)
            else:
                handler = self._handlers[capability_id]
        if worker_job is not None:
            from . import worker as _worker
            directory, timeout, memory_limit = worker_job
            return _worker.invoke_in_worker(
                directory, capability_id, arguments,
                timeout=timeout, memory_limit_mb=memory_limit)
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise PluginError(INVALID_ARGUMENTS, "capability arguments must be an object")
        violations = _validate_arguments(arguments, descriptor.input_schema)
        if violations:
            raise PluginError(
                INVALID_ARGUMENTS,
                "arguments do not satisfy the capability's input schema",
                {"violations": violations})
        try:
            return handler(**arguments)
        except PluginError:
            raise
        except Exception as exc:
            raise PluginError(
                CAPABILITY_FAILED,
                f"capability {capability_id!r} failed: {exc}") from exc


def discover_plugin_directories(extra: Optional[Iterable[Any]] = None) -> List[Path]:
    """Directories searched for local plugins, in priority order."""
    candidates: List[Path] = []
    env = os.environ.get("BIOSUITE_PLUGIN_PATH", "")
    for chunk in env.split(os.pathsep):
        if chunk.strip():
            candidates.append(Path(chunk).expanduser())
    candidates.append(Path.cwd() / ".biosuite" / "plugins")
    candidates.append(Path.home() / ".biosuite" / "plugins")
    if extra is not None:
        candidates.extend(Path(item).expanduser() for item in extra)
    unique: List[Path] = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return unique


def load_plugin_from_directory(directory: Any) -> Tuple[PluginManifest, CapabilityPlugin]:
    """Load one plugin directory: ``plugin.json`` plus ``__init__.py`` with ``Plugin``."""
    path = Path(directory)
    manifest = load_manifest(path / "plugin.json")
    entry = path / "__init__.py"
    if not entry.is_file():
        raise PluginError(
            PLUGIN_LOAD_FAILED, f"plugin {manifest.name!r}: missing __init__.py in {path}")
    module_name = f"biosuite_plugin_{manifest.name.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, entry)
    if spec is None or spec.loader is None:
        raise PluginError(
            PLUGIN_LOAD_FAILED, f"plugin {manifest.name!r}: cannot load {entry}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        plugin_class = getattr(module, "Plugin", None)
        if not (isinstance(plugin_class, type) and issubclass(plugin_class, CapabilityPlugin)):
            raise PluginError(
                PLUGIN_LOAD_FAILED,
                f"plugin {manifest.name!r}: __init__.py must define a Plugin class "
                "deriving from CapabilityPlugin")
        instance = plugin_class(manifest=manifest)
    except PluginError:
        sys.modules.pop(module_name, None)
        raise
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise PluginError(
            PLUGIN_LOAD_FAILED, f"plugin {manifest.name!r} failed to load: {exc}") from exc
    return manifest, instance


@dataclass(frozen=True)
class DiscoveryReport:
    """Outcome of scanning plugin directories."""

    loaded: Tuple[PluginManifest, ...]
    failures: Tuple[dict, ...]

    def to_dict(self) -> dict:
        return {
            "loaded": [manifest.to_dict() for manifest in self.loaded],
            "failures": [dict(failure) for failure in self.failures],
        }


def discover_plugins(registry: PluginRegistry,
                     directories: Optional[Iterable[Any]] = None) -> DiscoveryReport:
    """Load every valid plugin directory; broken plugins are reported, not fatal."""
    loaded: List[PluginManifest] = []
    failures: List[dict] = []
    for directory in discover_plugin_directories(directories):
        if not directory.is_dir():
            continue
        for child in sorted(p for p in directory.iterdir() if p.is_dir()):
            if not (child / "plugin.json").is_file():
                continue
            try:
                manifest, plugin = load_plugin_from_directory(child)
                registry.register(plugin, directory=child)
            except PluginError as exc:
                failures.append({"directory": str(child), "error": exc.to_dict()})
            else:
                loaded.append(manifest)
    return DiscoveryReport(loaded=tuple(loaded), failures=tuple(failures))


_DEFAULT_REGISTRY: Optional[PluginRegistry] = None


def get_plugin_registry(refresh: bool = False) -> PluginRegistry:
    """Return the process-wide registry with the built-in plugins registered."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None or refresh:
        registry = PluginRegistry()
        from ..ml.plugin import MLPlugin
        registry.register_class(MLPlugin)
        _DEFAULT_REGISTRY = registry
    return _DEFAULT_REGISTRY
