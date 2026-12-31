"""Directory watcher and hot-reload for local plugins (headless, stdlib only).

:class:`PluginWatcher` scans plugin directories (the same search path as
:func:`discover_plugin_directories`) and reconciles the registry with what is
on disk: new plugin folders are loaded, changed folders are reloaded (the old
plugin keeps serving if the new one fails to load) and removed folders are
unregistered.  :meth:`PluginWatcher.start` runs :meth:`scan` on a daemon
thread, so the CLI and the GUI pick up plugin edits without a restart.
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from .errors import PluginError
from .registry import (
    PluginRegistry,
    discover_plugin_directories,
    load_plugin_from_directory,
)

__all__ = ["PluginWatcher"]


def _fingerprint(directory: Path) -> str:
    """Content hash of ``plugin.json`` and every ``*.py`` file under *directory*."""
    digest = hashlib.sha256()
    files = [directory / "plugin.json"] + sorted(directory.rglob("*.py"))
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


class PluginWatcher:
    """Reconcile a :class:`PluginRegistry` with plugin folders on disk."""

    def __init__(self, registry: PluginRegistry,
                 directories: Optional[Iterable[Any]] = None, *,
                 interval: float = 2.0,
                 on_event: Optional[Callable[[dict], None]] = None) -> None:
        self.registry = registry
        self.directories = ([Path(p) for p in directories]
                            if directories is not None else None)
        self.interval = float(interval)
        self.on_event = on_event
        self._lock = threading.RLock()
        self._state: Dict[str, dict] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- scanning -----------------------------------------------------------

    def _record(self, events: List[dict], event: dict) -> dict:
        events.append(event)
        if self.on_event is not None:
            self.on_event(event)
        return event

    def _apply(self, child: Path, key: str, fingerprint: str,
               previous: Optional[dict]) -> dict:
        existing_name = previous["name"] if previous is not None else None
        try:
            manifest, plugin = load_plugin_from_directory(child)
        except PluginError as exc:
            self._state[key] = {"fingerprint": fingerprint, "name": existing_name,
                                "failed": True}
            return {"event": "error", "directory": key, "error": exc.to_dict()["error"]}
        if manifest.name in {row["name"] for row in self.registry.list_plugins()}:
            self.registry.unregister(manifest.name)
        try:
            self.registry.register(plugin, directory=child)
        except PluginError as exc:
            self._state[key] = {"fingerprint": fingerprint, "name": existing_name,
                                "failed": True}
            return {"event": "error", "directory": key, "error": exc.to_dict()["error"]}
        self._state[key] = {"fingerprint": fingerprint, "name": manifest.name,
                            "failed": False}
        kind = "reloaded" if existing_name is not None else "loaded"
        return {"event": kind, "plugin": manifest.name, "directory": key}

    def scan(self) -> List[dict]:
        """Reconcile the registry with disk once; return the events emitted."""
        with self._lock:
            events: List[dict] = []
            roots = (self.directories if self.directories is not None
                     else discover_plugin_directories())
            seen: Dict[str, str] = {}
            for root in roots:
                if not root.is_dir():
                    continue
                for child in sorted(p for p in root.iterdir() if p.is_dir()):
                    if not (child / "plugin.json").is_file():
                        continue
                    key = str(child)
                    try:
                        fingerprint = _fingerprint(child)
                    except OSError as exc:
                        self._record(events, {"event": "error", "directory": key,
                                              "error": str(exc)})
                        continue
                    seen[key] = fingerprint
                    previous = self._state.get(key)
                    if previous is not None and previous["fingerprint"] == fingerprint:
                        continue
                    event = self._apply(child, key, fingerprint, previous)
                    self._record(events, event)
            for key in [k for k in self._state if k not in seen]:
                entry = self._state.pop(key)
                if entry["name"] is not None:
                    try:
                        self.registry.unregister(entry["name"])
                    except PluginError:
                        pass
                    self._record(events, {"event": "removed", "plugin": entry["name"],
                                          "directory": key})
            return events

    # -- background loop ----------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            self.scan()
            self._stop.wait(self.interval)

    @property
    def running(self) -> bool:
        """True while the background scan thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start scanning on a daemon thread (no-op when already running)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop the background thread and wait briefly for it to exit."""
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(1.0, self.interval + 1.0))
