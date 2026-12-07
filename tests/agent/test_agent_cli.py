"""CLI surface: ``biosuite tools``, ``biosuite invoke`` and ``biosuite mcp``."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from biosuite.cli import agent as cli_agent
from biosuite.cli.menu import COMMAND_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[2]


def run(*args, stdin=None):
    return subprocess.run([sys.executable, "-m", "biosuite.cli.menu", *args],
                          cwd=str(REPO_ROOT), input=stdin, capture_output=True,
                          text=True, timeout=180)


def test_the_v701_command_registry_is_unchanged():
    assert len(COMMAND_REGISTRY) == 22


def test_tools_lists_matches(capsys):
    assert cli_agent.dispatch_agent_command("tools", ["gc"]) == 0
    out = capsys.readouterr().out
    assert "sequence.gc_content" in out


def test_tools_describe_prints_the_descriptor(capsys):
    assert cli_agent.dispatch_agent_command(
        "tools", ["describe", "sequence.gc_content"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["safety_class"] == "read_only"


def test_invoke_runs_a_capability(capsys):
    assert cli_agent.dispatch_agent_command(
        "invoke", ["sequence.gc_content", '{"seq": "ATCG"}']) == 0
    assert json.loads(capsys.readouterr().out)["result"] == 50.0


def test_invoke_reads_arguments_from_stdin(monkeypatch, capsys):
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO('{"seq": "GGCC"}'))
    assert cli_agent.dispatch_agent_command(
        "invoke", ["sequence.gc_content", "-"]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == 100.0


def test_invoke_usage_and_errors(capsys):
    assert cli_agent.dispatch_agent_command("invoke", []) == 2
    assert cli_agent.dispatch_agent_command(
        "invoke", ["sequence.gc_content", "{not json"]) == 2
    assert cli_agent.dispatch_agent_command(
        "invoke", ["sequence.gc_content", "[1, 2]"]) == 2
    assert cli_agent.dispatch_agent_command(
        "invoke", ["no.such", "{}"]) == 1
    assert cli_agent.dispatch_agent_command("tools", ["describe"]) == 2


def test_tools_describe_unknown_capability(capsys):
    assert cli_agent.dispatch_agent_command("tools", ["describe", "nope"]) == 1
    assert "UNKNOWN_CAPABILITY" in capsys.readouterr().err


def test_the_menu_dispatches_gateway_commands():
    completed = run("tools", "gc")
    assert completed.returncode == 0, completed.stderr
    assert "sequence.gc_content" in completed.stdout


def test_invoke_from_the_command_line():
    completed = run("invoke", "sequence.gc_content", '{"seq": "ATCG-"}')
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["result"] == 50.0


def test_mcp_command_serves_stdio():
    script = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                         "params": {"protocolVersion": "2024-11-05"}}) + "\n"
    completed = run("mcp", stdin=script)
    assert completed.returncode == 0, completed.stderr
    response = json.loads(completed.stdout.splitlines()[0])
    assert response["result"]["protocolVersion"] == "2024-11-05"


def test_invoke_without_arguments_reaches_validation(capsys):
    assert cli_agent.dispatch_agent_command("invoke", ["sequence.gc_content"]) == 1
    assert "INVALID_ARGUMENTS" in capsys.readouterr().err


def test_mcp_subcommand_calls_the_stdio_main(monkeypatch):
    from biosuite.agent import mcp_server

    calls = []

    def _main(argv):
        calls.append(list(argv))
        return 0

    monkeypatch.setattr(mcp_server, "main", _main)
    assert cli_agent.dispatch_agent_command("mcp", []) == 0
    assert calls == [[]]


def test_the_menu_dispatches_gateway_commands_in_process(capsys):
    from biosuite.cli import menu

    assert menu.main_cli(["tools", "gc"]) == 0
    assert "sequence.gc_content" in capsys.readouterr().out
