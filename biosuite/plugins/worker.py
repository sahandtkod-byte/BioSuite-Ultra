"""Subprocess worker for running third-party plugin capabilities in isolation.

The parent (:func:`invoke_in_worker`) starts ``python -m biosuite.plugins.worker``
with the plugin directory and capability id, writes one JSON request to stdin
and reads one JSON response from stdout.  Whatever the plugin prints is
redirected to a buffer inside the child so the protocol stream stays clean;
the parent enforces a wall-clock timeout and (when psutil is installed) a
resident-memory limit by killing the child.  A crashing or hanging plugin
therefore never takes the core process down.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
import threading
from typing import Any, Dict, Optional

from .errors import (
    CAPABILITY_CRASHED,
    CAPABILITY_FAILED,
    CAPABILITY_TIMEOUT,
    INVALID_ARGUMENTS,
    PluginError,
)

__all__ = ["invoke_in_worker", "main", "worker_response"]

_POLL_SECONDS = 0.05
_STDERR_TAIL = 400


def _process_rss_bytes(pid: int) -> Optional[int]:
    """Resident memory of *pid* in bytes, or ``None`` when unavailable."""
    try:
        import psutil
    except ImportError:
        return None
    try:
        return int(psutil.Process(pid).memory_info().rss)
    except Exception:
        return None


def _parse_response(stdout: str) -> Optional[dict]:
    """Decode the single protocol line printed by the child, or ``None``."""
    text = (stdout or "").strip()
    if not text:
        return None
    try:
        data = json.loads(text.splitlines()[-1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "ok" not in data:
        return None
    return data


def invoke_in_worker(plugin_dir: Any, capability_id: str,
                     arguments: Optional[Dict[str, Any]] = None, *,
                     timeout: float = 30.0,
                     memory_limit_mb: Optional[int] = None,
                     python: Optional[str] = None) -> Any:
    """Run one capability in a fresh child process and return its JSON result."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise PluginError(INVALID_ARGUMENTS, "timeout must be a positive number")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise PluginError(INVALID_ARGUMENTS, "arguments must be an object")
    if memory_limit_mb is not None and (
            isinstance(memory_limit_mb, bool) or not isinstance(memory_limit_mb, int)
            or memory_limit_mb < 1):
        raise PluginError(INVALID_ARGUMENTS,
                          "memory_limit_mb must be a positive integer")
    command = [python or sys.executable, "-m", "biosuite.plugins.worker",
               "--plugin-dir", str(plugin_dir), "--capability", capability_id]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8")
    limit_exceeded = threading.Event()
    stop_watchdog = threading.Event()
    watchdog = None
    if memory_limit_mb is not None:
        limit_bytes = memory_limit_mb * 1024 * 1024

        def watch() -> None:
            while not stop_watchdog.wait(_POLL_SECONDS):
                rss = _process_rss_bytes(process.pid)
                if rss is not None and rss > limit_bytes:
                    limit_exceeded.set()
                    process.kill()
                    return

        watchdog = threading.Thread(target=watch, daemon=True)
        watchdog.start()
    payload = json.dumps({"arguments": arguments})
    try:
        stdout, stderr = process.communicate(payload, timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise PluginError(
            CAPABILITY_TIMEOUT,
            f"capability {capability_id!r} exceeded the {timeout}s worker timeout"
        ) from None
    finally:
        stop_watchdog.set()
        if watchdog is not None:
            watchdog.join(timeout=1.0)
    if limit_exceeded.is_set():
        raise PluginError(
            CAPABILITY_FAILED,
            f"capability {capability_id!r} exceeded the {memory_limit_mb} MB worker "
            "memory limit")
    response = _parse_response(stdout)
    if response is None:
        tail = (stderr or "").strip()[-_STDERR_TAIL:]
        message = (f"worker for {capability_id!r} exited with code "
                   f"{process.returncode} without a valid response")
        if tail:
            message += f": {tail}"
        raise PluginError(CAPABILITY_CRASHED, message)
    if response.get("ok"):
        return response.get("result")
    error = response.get("error") or {}
    raise PluginError(
        str(error.get("code", CAPABILITY_FAILED)),
        str(error.get("message", "worker reported an error")),
        error.get("details"))


def worker_response(plugin_dir: str, capability_id: str,
                    arguments: Dict[str, Any]) -> dict:
    """Load the plugin in this process and return the JSON-ready response."""
    from .registry import PluginRegistry, load_plugin_from_directory

    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            _manifest, plugin = load_plugin_from_directory(plugin_dir)
            registry = PluginRegistry()
            registry.register(plugin, directory=plugin_dir)
            result = registry.invoke(capability_id, arguments, _allow_worker=False)
        payload: dict = {"ok": True, "result": result}
    except PluginError as exc:
        payload = {"ok": False, "error": exc.to_dict()["error"]}
    except Exception as exc:  # noqa: BLE001 - every failure becomes a response
        payload = {"ok": False, "error": {
            "code": CAPABILITY_FAILED,
            "message": f"{type(exc).__name__}: {exc}"}}
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        payload = {"ok": False, "error": {
            "code": CAPABILITY_FAILED,
            "message": f"result is not JSON-serialisable: {exc}"}}
    return payload


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="biosuite.plugins.worker")
    parser.add_argument("--plugin-dir", required=True)
    parser.add_argument("--capability", required=True)
    args = parser.parse_args(argv)
    raw = sys.stdin.read()
    try:
        request = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        request = {}
    arguments = request.get("arguments", {}) if isinstance(request, dict) else {}
    payload = worker_response(args.plugin_dir, args.capability, arguments)
    sys.stdout.write(json.dumps(payload, allow_nan=False) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
