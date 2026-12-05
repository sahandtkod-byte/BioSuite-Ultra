"""Render the agent capability matrix for the release review.

Every catalog id appears exactly once.  A row that is not ``ready`` carries the
concrete reason and the smallest fix; the matrix never hides a capability behind
a missing schema (a schema is generated for all 341 ids).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from biosuite.capabilities import agent_schemas

__all__ = ["MATRIX_PATH", "availability", "render_matrix", "write_matrix"]

MATRIX_PATH = Path(__file__).resolve().parents[2] / "AGENT_CAPABILITY_MATRIX.md"

HEADER = (
    "# Agent capability matrix (BioSuite Ultra v7.1.0)\n\n"
    "One row per catalog id. `mode` is the descriptor's invocation mode "
    "(`sync`, `both` = sync+job, `unsupported`). `availability` says why a "
    "capability is not callable through the generic path: `ready`, "
    "`requires-engine`, `network-required`, `unsafe` or `blocked`. No id is "
    "missing, duplicated or dropped, and every id has an input and output "
    "schema; `schema-missing` is impossible by construction and asserted by "
    "the test suite.\n\n"
    "| # | id | title | safety | schema | mode | availability | reason | smallest fix |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
)


def _escaped(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ").strip()


def _schema_status(row: Dict[str, Any]) -> str:
    properties = row["input_schema"].get("properties", {})
    typed = all("type" in schema or "$ref" in schema for schema in properties.values())
    if typed and row["output_schema"]:
        return "typed in/out"
    return "permissive in/out"


def availability(row: Dict[str, Any]) -> Tuple[str, str, str]:
    """Return ``(availability, reason, smallest_fix)`` for one descriptor row."""
    if row["safety_class"] == "unsafe":
        return ("unsafe", row.get("unsupported_reason") or "classified unsafe",
                "do not expose to agents; run the equivalent in-process with "
                "explicit operator consent")
    if row["invocation"] == "unsupported":
        return ("blocked", row.get("unsupported_reason") or "no JSON invocation",
                "use the paired data/text capability; a live object has no JSON call")
    if row["engine_gate"]:
        tools = ", ".join(row["requires_tools"])
        return ("requires-engine", "requires local engine(s): %s" % tools,
                "install %s and put it on PATH" % tools)
    if row["uses_network"]:
        return ("network-required", "contacts a public database",
                "set BIOSUITE_AGENT_ALLOW_NETWORK=1 and review the outbound policy")
    return ("ready", "", "-")


def render_matrix(rows: List[Dict[str, Any]] = None) -> str:
    """Render the full matrix as Markdown."""
    rows = agent_schemas.descriptors() if rows is None else rows
    lines = [HEADER]
    for index, row in enumerate(rows, start=1):
        state, reason, fix = availability(row)
        mode = "both" if row["invocation"] == "sync+job" else row["invocation"]
        lines.append("| %d | `%s` | %s | %s | %s | %s | %s | %s | %s |\n" % (
            index, row["capability_id"], _escaped(row["title"]),
            row["safety_class"], _schema_status(row), mode, state,
            _escaped(reason), _escaped(fix)))
    lines.append("\nTotals: %d rows; %s.\n" % (
        len(rows),
        ", ".join("%s %d" % (name, sum(1 for row in rows
                                       if availability(row)[0] == name))
                  for name in ("ready", "requires-engine", "network-required",
                               "unsafe", "blocked"))))
    return "".join(lines)


def write_matrix(path: Path = None) -> Path:
    """Write the rendered matrix and return its path."""
    target = MATRIX_PATH if path is None else Path(path)
    target.write_text(render_matrix(), encoding="utf-8")
    return target


if __name__ == "__main__":
    print(write_matrix())
