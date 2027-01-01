"""Headless, capability-based plugin system for BioSuite (plugin API 8.0).

The same registry serves the CLI, the desktop GUI, the REST/MCP surfaces and
Python callers; importing this package pulls in the standard library only and
never imports Tk or an interface layer.

Example::

    from biosuite.plugins import get_plugin_registry

    registry = get_plugin_registry()
    registry.list_capabilities()                     # descriptors for menus
    registry.invoke("plugin.ml.predict_sequence",
                    {"sequence": "TTCTACTTCAGGCAGTGTCGTGGGCATCAGGTGAGTGAGTCAAGGCAGTGGGGAGGTAGC",
                     "model": "primate_splice_site_kmer"})
"""
from __future__ import annotations

from .base import CapabilityPlugin
from .errors import (
    CAPABILITY_CRASHED,
    CAPABILITY_FAILED,
    CAPABILITY_NOT_FOUND,
    CAPABILITY_TIMEOUT,
    INVALID_ARGUMENTS,
    MANIFEST_INVALID,
    PLUGIN_LOAD_FAILED,
    STATUS_BY_CODE,
    PluginError,
    error_document,
)
from .manifest import (
    API_VERSION,
    ISOLATION_MODES,
    PERMISSION_DEFAULTS,
    SAFETY_CLASSES,
    UI_KINDS,
    PluginCapability,
    PluginManifest,
    load_manifest,
    parse_manifest,
)
from .registry import (
    CapabilityDescriptor,
    DiscoveryReport,
    PluginRegistry,
    discover_plugin_directories,
    discover_plugins,
    get_plugin_registry,
    load_plugin_from_directory,
)
from .watcher import PluginWatcher

__all__ = [
    "API_VERSION",
    "CAPABILITY_CRASHED",
    "CAPABILITY_FAILED",
    "CAPABILITY_NOT_FOUND",
    "CAPABILITY_TIMEOUT",
    "INVALID_ARGUMENTS",
    "ISOLATION_MODES",
    "MANIFEST_INVALID",
    "PERMISSION_DEFAULTS",
    "PLUGIN_LOAD_FAILED",
    "SAFETY_CLASSES",
    "STATUS_BY_CODE",
    "UI_KINDS",
    "CapabilityDescriptor",
    "CapabilityPlugin",
    "DiscoveryReport",
    "PluginCapability",
    "PluginError",
    "PluginManifest",
    "PluginRegistry",
    "PluginWatcher",
    "discover_plugin_directories",
    "discover_plugins",
    "error_document",
    "get_plugin_registry",
    "load_manifest",
    "load_plugin_from_directory",
    "parse_manifest",
]
