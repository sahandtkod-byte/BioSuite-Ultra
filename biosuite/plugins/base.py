"""Base class for headless, capability-based plugins."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from .manifest import PluginManifest

__all__ = ["CapabilityPlugin"]


class CapabilityPlugin:
    """Base class for plugins that expose capabilities through the registry.

    Subclasses either declare ``manifest`` as a class attribute (pip-installed
    plugins) or receive it from the directory loader.  Each capability names a
    handler method on the instance; the registry passes the validated arguments
    as keyword arguments, so handler parameter names must match the properties
    of the capability's input schema.
    """

    manifest: Optional[PluginManifest] = None

    def __init__(self, manifest: Optional[PluginManifest] = None) -> None:
        if manifest is not None:
            self.manifest = manifest

    def on_load(self) -> None:
        """Called after the plugin is registered; override for initialisation."""
        return None

    def on_unload(self) -> None:
        """Called before the plugin is unregistered; override for cleanup."""
        return None

    def handlers(self) -> Dict[str, Callable[..., Any]]:
        """Map each local capability id to its bound handler method."""
        return {cap.id: getattr(self, cap.handler) for cap in self.manifest.capabilities}
