"""One vocabulary for plugin and ML actions, shared by the CLI and the GUI.

The desktop GUI labels must read exactly like the CLI subcommands: a user who
runs ``biosuite ml predict`` sees ``ml predict`` in the GUI, never a synonym
such as "sequence prediction".  This module is the single place those labels
and their CLI templates live.
"""
from __future__ import annotations

from typing import Iterable

__all__ = [
    "CAPABILITY_COMMANDS",
    "CAPABILITY_LABELS",
    "capability_command",
    "capability_label",
]

#: Capability id -> the CLI action name shown in the GUI.
CAPABILITY_LABELS = {
    "plugin.ml.list_models": "ml list-models",
    "plugin.ml.predict_sequence": "ml predict",
}

#: Capability id -> the full CLI command template shown under the GUI form.
CAPABILITY_COMMANDS = {
    "plugin.ml.list_models": "biosuite ml list-models",
    "plugin.ml.predict_sequence": "biosuite ml predict <model> <sequence>",
}


def capability_label(capability_id: str) -> str:
    """Return the CLI-aligned label for *capability_id*."""
    return CAPABILITY_LABELS.get(capability_id, f"plugin run {capability_id}")


def capability_command(capability_id: str, fields: Iterable[str] = ()) -> str:
    """Return the CLI command template for *capability_id*."""
    template = CAPABILITY_COMMANDS.get(capability_id)
    if template is not None:
        return template
    arguments = " ".join(f"<{name}>" for name in fields)
    command = f"biosuite plugin run {capability_id}"
    return f"{command} {arguments}" if arguments else command
