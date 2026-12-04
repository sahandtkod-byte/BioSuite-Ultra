"""
Tests for the BioSuite CLI module (biosuite/cli/menu.py).

Covers:
  - Menu rendering (print_menu)
  - Argument parser construction (_build_parser)
  - Dynamic function import (_import_func)
  - Non-interactive command execution (_execute_command)
  - COMMAND_REGISTRY completeness
  - main_cli non-interactive path
  - Theme change command
"""
import argparse
import io
import sys
from unittest.mock import patch

import pytest

from biosuite.cli import menu
from biosuite.cli.menu import (
    COMMAND_REGISTRY,
    _build_parser,
    _change_theme,
    _execute_command,
    _import_func,
    _read_numbers,
    main_cli,
    print_menu,
)

# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def parser():
    """Return a freshly-built argparse parser."""
    return _build_parser()


@pytest.fixture
def seq_args():
    """A minimal namespace mimicking parsed args for a single-sequence command."""
    ns = argparse.Namespace()
    ns.sequence = "ATCGATCG"
    return ns


@pytest.fixture
def pair_args():
    """A minimal namespace mimicking parsed args for a two-sequence alignment."""
    ns = argparse.Namespace()
    ns.seq1 = "AGTACGCA"
    ns.seq2 = "TATGC"
    return ns


# ── COMMAND_REGISTRY tests ───────────────────────────────────────────────────


class TestCommandRegistry:
    """Verify the command registry is complete and well-formed."""

    @pytest.mark.parametrize(
        "cmd",
        [
            "gc", "revcomp", "translate", "stats", "nw", "sw",
            "blast", "crispr", "epitope", "gwas", "hwe",
            "volcano", "pca", "manhattan", "digest", "primers",
            "gui", "api", "theme",
        ],
    )
    def test_expected_commands_exist(self, cmd):
        """All expected command keys should be present in the registry."""
        assert cmd in COMMAND_REGISTRY, f"Missing command '{cmd}' in COMMAND_REGISTRY"

    def test_registry_is_dict(self):
        """COMMAND_REGISTRY should be a plain, non-empty dictionary."""
        assert isinstance(COMMAND_REGISTRY, dict)
        assert len(COMMAND_REGISTRY) == 22

    def test_each_entry_has_required_keys(self):
        """Every registry entry must have at least 'func' and 'args'."""
        for name, entry in COMMAND_REGISTRY.items():
            assert "func" in entry, f"Entry '{name}' missing 'func'"
            assert "args" in entry, f"Entry '{name}' missing 'args'"

    def test_seq_commands_reference_core_modules(self):
        """Core sequence commands should reference biosuite.core.sequence."""
        for cmd in ("gc", "revcomp", "translate", "stats"):
            assert "biosuite.core.sequence" in COMMAND_REGISTRY[cmd]["func"]


# ── _build_parser tests ─────────────────────────────────────────────────────


class TestBuildParser:
    """Validate the argparse parser returned by _build_parser."""

    def test_returns_argparse_parser(self, parser):
        assert isinstance(parser, argparse.ArgumentParser)
        args = parser.parse_args(["gc", "ATCGATCG"])
        assert args.command == "gc"
        assert args.cmd_args == ["ATCGATCG"]

    def test_has_command_argument(self, parser):
        """Parser should accept an optional positional command."""
        args = parser.parse_args(["gc", "ATCGATCG"])
        assert args.command == "gc"
        assert args.cmd_args == ["ATCGATCG"]

    def test_has_gui_flag(self, parser):
        args = parser.parse_args(["--gui"])
        assert args.gui is True

    def test_has_api_flag(self, parser):
        args = parser.parse_args(["--api"])
        assert args.api is True

    def test_has_port_option(self, parser):
        args = parser.parse_args(["--port", "9000"])
        assert args.port == 9000

    def test_has_theme_option(self, parser):
        args = parser.parse_args(["--theme", "dark-purple"])
        assert args.theme == "dark-purple"

    def test_has_version_flag(self, parser):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--version"])
        assert exc_info.value.code == 0

    def test_no_args_gives_none_command(self, parser):
        args = parser.parse_args([])
        assert args.command is None


# ── _import_func tests ──────────────────────────────────────────────────────


class TestImportFunc:
    """Dynamic function import via _import_func."""

    def test_import_gc_content(self):
        func = _import_func("biosuite.core.sequence:gc_content")
        assert func("ATCGATCG") == 50.0

    def test_import_reverse_complement(self):
        func = _import_func("biosuite.core.sequence:reverse_complement")
        assert callable(func)
        result = func("ATCG")
        assert result == "CGAT"

    def test_import_needleman_wunsch(self):
        func = _import_func("biosuite.core.alignment:needleman_wunsch")
        a1, a2, score = func("ATCG", "ATCG")
        assert (a1, a2) == ("ATCG", "ATCG")
        assert score == 4

    def test_import_nonexistent_raises(self):
        with pytest.raises(AttributeError):
            _import_func("biosuite.core.sequence:does_not_exist")

    def test_import_bad_module_raises(self):
        with pytest.raises(ModuleNotFoundError):
            _import_func("biosuite.core.nonexistent:func")


# ── _execute_command tests ──────────────────────────────────────────────────


class TestExecuteCommand:
    """Execute commands registered in COMMAND_REGISTRY."""

    def test_gc_command(self, capsys):
        """GC command should print a percentage."""
        ns = argparse.Namespace()
        ns.sequence = "ATCGATCG"
        _execute_command("gc", ns)
        captured = capsys.readouterr()
        assert "50.0" in captured.out  # ATCGATCG → 4/8 = 50%

    def test_revcomp_command(self, capsys):
        """Revcomp command should print reverse complement."""
        ns = argparse.Namespace()
        ns.sequence = "ATCG"
        _execute_command("revcomp", ns)
        captured = capsys.readouterr()
        assert "CGAT" in captured.out

    def test_translate_command(self, capsys):
        """Translate command should print a protein."""
        ns = argparse.Namespace()
        ns.sequence = "ATGAAATTTTAA"
        ns.frame = 1
        _execute_command("translate", ns)
        captured = capsys.readouterr()
        assert "M" in captured.out  # ATG → M

    def test_stats_command(self, capsys):
        """Stats command should print composition stats."""
        ns = argparse.Namespace()
        ns.sequence = "ATCGATCG"
        _execute_command("stats", ns)
        captured = capsys.readouterr()
        assert "length" in captured.out

    def test_unknown_command(self, capsys):
        """Unknown command should print available commands."""
        ns = argparse.Namespace()
        _execute_command("nonexistent", ns)
        captured = capsys.readouterr()
        assert "Unknown command" in captured.out

    def test_theme_change(self, capsys):
        """Theme command should change theme without error."""
        ns = argparse.Namespace()
        ns.theme_name = "dark-green"
        _execute_command("theme", ns)
        captured = capsys.readouterr()
        assert "dark-green" in captured.out


# ── print_menu tests ────────────────────────────────────────────────────────


class TestPrintMenu:
    """print_menu should render without errors."""

    def test_print_menu_runs(self, capsys):
        """Menu should render to stdout without exceptions."""
        print_menu()
        captured = capsys.readouterr()
        assert len(captured.out) > 100  # non-trivial output

    def test_print_menu_contains_title(self, capsys):
        """Menu should contain the BioSuite title."""
        print_menu()
        captured = capsys.readouterr()
        assert "BIOSUITE" in captured.out or "Bioinformatic" in captured.out


# ── _change_theme tests ─────────────────────────────────────────────────────


class TestChangeTheme:
    """Theme change via _change_theme helper."""

    def test_change_theme_prints(self, capsys):
        _change_theme("dark-green")
        captured = capsys.readouterr()
        assert "dark-green" in captured.out


# ── main_cli tests ──────────────────────────────────────────────────────────


class TestMainCli:
    """Test the main_cli entry point in non-interactive mode."""

    def test_gc_command(self, capsys):
        """main_cli(['gc', 'ATCGATCG']) should compute GC content."""
        main_cli(["gc", "ATCGATCG"])
        captured = capsys.readouterr()
        assert "50.0" in captured.out

    def test_revcomp_command(self, capsys):
        main_cli(["revcomp", "ATCG"])
        captured = capsys.readouterr()
        assert "CGAT" in captured.out

    def test_translate_command(self, capsys):
        main_cli(["translate", "ATGAAATTTTAA"])
        captured = capsys.readouterr()
        assert "M" in captured.out

    def test_stats_command(self, capsys):
        main_cli(["stats", "ATCGATCG"])
        captured = capsys.readouterr()
        assert "length" in captured.out

    def test_unknown_command(self, capsys):
        main_cli(["badcmd"])
        captured = capsys.readouterr()
        assert "Unknown command" in captured.out

    def test_theme_command(self, capsys):
        main_cli(["theme", "dark-purple"])
        captured = capsys.readouterr()
        assert "dark-purple" in captured.out

    def test_missing_required_argument_is_a_usage_error(self, capsys):
        """Regression guard for BSU-014.

        `biosuite gc` used to propagate a raw
        ``TypeError: gc_content() missing 1 required positional argument``
        traceback.  It must now print a usage line and return exit code 2.
        """
        rc = main_cli(["gc"])
        captured = capsys.readouterr()
        assert rc == 2
        assert "Usage: biosuite gc <sequence>" in captured.out
        assert "Missing argument(s): sequence" in captured.out
        assert "Traceback" not in captured.out + captured.err

    def test_too_many_arguments_is_a_usage_error(self, capsys):
        """Extra positional arguments must not reach the core function."""
        rc = main_cli(["gc", "ATCG", "EXTRA"])
        captured = capsys.readouterr()
        assert rc == 2
        assert "Too many arguments" in captured.out


# ── Interactive mode mock test ───────────────────────────────────────────────


class TestInteractiveMode:
    """Interactive mode (with mocked input)."""

    def test_interactive_exits_on_zero(self, capsys):
        """Interactive mode should exit when user types '0'."""
        import sys as _sys
        with patch("builtins.input", return_value="0"), \
             patch.object(_sys, "argv", ["biosuite"]):
            main_cli()
        captured = capsys.readouterr()
        assert "Goodbye" in captured.out or "Thank you" in captured.out

    def test_interactive_choice_gc(self, capsys):
        """Choice '27' should trigger GC calculation in interactive mode."""
        with patch("builtins.input", side_effect=["27", "ATCGATCG", "0"]), \
             patch.object(sys, 'argv', ["biosuite"]):
            main_cli(argv=None)
        captured = capsys.readouterr()
        assert "50.0" in captured.out or "GC" in captured.out

    def test_interactive_exits_cleanly_on_eof(self, capsys):
        """Ctrl-D at the prompt is a normal way to leave the CLI."""
        with patch("builtins.input", side_effect=EOFError), \
             patch.object(sys, 'argv', ["biosuite"]):
            main_cli()
        captured = capsys.readouterr()
        assert "Goodbye" in captured.out

    def test_debug_mode_prints_the_traceback_and_keeps_the_session(
            self, capsys, monkeypatch):
        """BIOSUITE_DEBUG=1 turns the one-line error into a full traceback, and
        the session survives the failing option."""
        monkeypatch.setenv("BIOSUITE_DEBUG", "1")
        answers = iter(["27", "!!!", ""])

        def scripted(prompt=""):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError from None

        with patch("builtins.input", scripted), \
             patch.object(sys, 'argv', ["biosuite"]):
            main_cli()
        captured = capsys.readouterr()
        assert "Traceback" in captured.err, captured.err
        assert "session is still running" in captured.out

    def test_a_failing_option_keeps_the_session_running(self, capsys):
        """Without BIOSUITE_DEBUG the failure prints one line and the menu
        prompt comes back, so a bad paste cannot end the session."""
        answers = iter(["27", "!!!", "0"])

        def scripted(prompt=""):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError from None

        with patch("builtins.input", scripted), \
             patch.object(sys, 'argv', ["biosuite"]):
            main_cli()
        captured = capsys.readouterr()
        assert "session is still running" in captured.out
        assert "Goodbye" in captured.out

    def test_a_tk_failure_falls_back_to_the_plain_menu(self, monkeypatch):
        """A terminal launch is GUI-first, but a Tk-less host gets a clean CLI."""
        class TTY(io.StringIO):
            def isatty(self):
                return True

        sink = TTY()
        monkeypatch.setattr(sys, "stdin", TTY())
        monkeypatch.setattr(sys, "stdout", sink)
        monkeypatch.setattr(sys, "argv", ["biosuite"])
        monkeypatch.setattr(menu, "_launch_gui",
                            lambda: (_ for _ in ()).throw(RuntimeError("no display")))
        monkeypatch.setattr("builtins.input", lambda prompt="": "0")

        assert main_cli() == 0

        rendered = sink.getvalue()
        assert "Bioinformatic" in rendered or "BIOSUITE" in rendered
        assert "Goodbye" in rendered
        assert "\x1b[" not in rendered

    def test_a_tty_launch_uses_the_gui_when_it_starts(self, monkeypatch):
        """A working GUI returns before the menu is drawn."""
        class TTY(io.StringIO):
            def isatty(self):
                return True

        calls = []
        monkeypatch.setattr(sys, "stdin", TTY())
        monkeypatch.setattr(sys, "stdout", TTY())
        monkeypatch.setattr(sys, "argv", ["biosuite"])
        monkeypatch.setattr(menu, "_launch_gui", lambda: calls.append("gui"))

        assert main_cli() == 0
        assert calls == ["gui"]

    def test_the_cli_flag_skips_the_gui_and_colour(self, monkeypatch):
        buffer = io.StringIO()
        monkeypatch.setattr(sys, "stdout", buffer)
        monkeypatch.setattr("builtins.input", lambda prompt="": "0")

        assert main_cli(["--cli"]) == 0

        rendered = buffer.getvalue()
        assert "Goodbye" in rendered
        assert "\x1b[" not in rendered


def test_read_numbers_counts_the_bad_data_lines_it_skips(capsys, tmp_path):
    """A comment is ignored silently; a bad data line is skipped and counted, so a
    volcano over N-1 genes cannot announce itself as N."""
    import numpy as np

    path = tmp_path / "values.txt"
    path.write_text("# comment\n1.5\nnot a number\n2.5\n", encoding="utf-8")

    values = _read_numbers(str(path))

    np.testing.assert_allclose(values, [1.5, 2.5])
    captured = capsys.readouterr()
    assert "skipped 1 line(s)" in captured.err
    assert str(path) in captured.err


def test_read_numbers_ignores_a_single_header_row(capsys, tmp_path):
    """A header row is not a skipped data line and must not warn."""
    import numpy as np

    path = tmp_path / "values.txt"
    path.write_text("log2fc\n1.5\n-2.5\n", encoding="utf-8")

    values = _read_numbers(str(path))

    np.testing.assert_allclose(values, [1.5, -2.5])
    assert capsys.readouterr().err == ""


def test_read_numbers_still_counts_bad_lines_after_a_header(capsys, tmp_path):
    import numpy as np

    path = tmp_path / "values.txt"
    path.write_text("log2fc\n1.5\nnot a number\n2.5\n", encoding="utf-8")

    values = _read_numbers(str(path))

    np.testing.assert_allclose(values, [1.5, 2.5])
    captured = capsys.readouterr()
    assert "skipped 1 line(s)" in captured.err


def test_debug_mode_reraises_a_command_failure(monkeypatch):
    """The non-interactive boundary prints one line and returns 1; with
    BIOSUITE_DEBUG=1 the original exception propagates for the developer."""
    from biosuite.core import sequence

    monkeypatch.setenv("BIOSUITE_DEBUG", "1")
    monkeypatch.setattr(sequence, "gc_content",
                        lambda seq: (_ for _ in ()).throw(RuntimeError("boom")))
    args = argparse.Namespace(sequence="ATCG")

    with pytest.raises(RuntimeError):
        _execute_command("gc", args)
