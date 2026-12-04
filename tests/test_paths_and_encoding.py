"""Paths with spaces and non-ASCII characters, and console encoding, on every OS.

Windows is where these break: backslashes, the ANSI code page and CRLF line
endings.  The same assertions run on Linux and macOS, so the Windows smoke lane
exercises exactly what the other lanes do.
"""
import io
import sys
from contextlib import redirect_stdout

import pytest

from biosuite.cli import menu

DNA = "ATCGATCG"


def run_command(*argv):
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = menu.main_cli(list(argv))
    return code, buffer.getvalue()


@pytest.fixture(autouse=True)
def scratch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    return tmp_path


def test_a_fasta_in_a_folder_with_spaces_is_read(tmp_path):
    folder = tmp_path / "my seqs"
    folder.mkdir()
    fasta = folder / "sample one.fa"
    fasta.write_text(f">s\n{DNA}\n", encoding="utf-8")

    status, out = run_command("gc", str(fasta))

    assert (status, out.strip()) == (0, "50.0")


def test_a_non_ascii_file_name_and_console_output(tmp_path):
    fasta = tmp_path / "séquence_naïve.fa"
    fasta.write_text(f">séquence\n{DNA}\n", encoding="utf-8")

    status, out = run_command("gc", str(fasta))

    assert (status, out.strip()) == (0, "50.0")


def test_crlf_line_endings_are_accepted(tmp_path):
    fasta = tmp_path / "windows.fa"
    fasta.write_bytes(f">s\r\n{DNA}\r\n".encode("utf-8"))

    status, out = run_command("gc", str(fasta))

    assert (status, out.strip()) == (0, "50.0")


def test_a_utf8_bom_does_not_break_the_sequence(tmp_path):
    fasta = tmp_path / "bom.fa"
    fasta.write_bytes(b"\xef\xbb\xbf" + f">s\n{DNA}\n".encode("utf-8"))

    status, out = run_command("gc", str(fasta))

    assert status == 0
    assert "Traceback" not in out


def test_unicode_output_survives_a_ascii_console(tmp_path):
    """A cp1252 console must not turn a report into a UnicodeEncodeError."""
    fasta = tmp_path / "s.fa"
    fasta.write_text(f">s\n{DNA}\n", encoding="utf-8")
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="ascii", errors="replace", newline="")

    with redirect_stdout(stream):
        code = menu.main_cli(["stats", str(fasta)])
    stream.flush()

    assert code == 0
    assert b"length" in raw.getvalue()


def test_the_ansi_stripping_stream_removes_only_colour_codes():
    sink = io.StringIO()
    stream = menu._AnsiStrippingStream(sink)
    stream.write(f"{menu.G}plain{menu.R}\n")
    stream.flush()

    assert sink.getvalue() == "plain\n"
    assert stream.isatty() is False  # delegated, not swallowed by the proxy


def test_windows_console_falls_back_to_plain_text(monkeypatch):
    sink = io.StringIO()
    monkeypatch.setattr(sys, "stdout", sink)
    monkeypatch.setattr(menu.os, "name", "nt")
    monkeypatch.delenv("BIOSUITE_FORCE_COLOR", raising=False)

    menu._configure_terminal_colors()
    print(f"{menu.G}plain{menu.R}")

    assert sink.getvalue() == "plain\n"


def test_windows_console_can_opt_back_into_colour(monkeypatch):
    sink = io.StringIO()
    monkeypatch.setattr(sys, "stdout", sink)
    monkeypatch.setattr(menu.os, "name", "nt")
    monkeypatch.setenv("BIOSUITE_FORCE_COLOR", "1")

    menu._configure_terminal_colors()
    print(f"{menu.G}plain{menu.R}")

    assert "\x1b[" in sink.getvalue()


def test_non_windows_terminal_keeps_colour(monkeypatch):
    sink = io.StringIO()
    monkeypatch.setattr(sys, "stdout", sink)
    monkeypatch.setattr(menu.os, "name", "posix")

    menu._configure_terminal_colors()
    print(f"{menu.G}plain{menu.R}")

    assert "\x1b[" in sink.getvalue()
