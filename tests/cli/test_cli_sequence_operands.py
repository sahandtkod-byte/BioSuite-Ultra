"""QA-004 — one-sequence commands accept a file or stdin, not only a literal.

Before v7.0.0 every registry operand named ``sequence``/``seq1``/``seq2`` was
handed to the core function as the *literal string* the user typed, so
``biosuite gc /tmp/seq.fa`` answered ``Error: Invalid character '/' in sequence``
(exit 2) and there was no way to analyse a sequence stored on disk.

The contract these tests pin:

* a literal sequence is unchanged;
* an existing file is read (one FASTA record via ``read_fasta``, or plain text);
* a multi-FASTA file, an empty file/record and a directory are user errors (2);
* ``-`` reads stdin, refuses a terminal, and refuses empty input;
* a path-like value that does not exist is a clear ``File not found`` (2);
* ``blast`` keeps ``query``/``database`` as paths and never resolves a literal;
* no user error ever prints a ``Traceback``.
"""
import hashlib
import io
import pathlib
import sys
from contextlib import redirect_stdout

import pytest

from biosuite.cli import menu

DNA = "ATCGATCG"                      # 50 % GC — the value every literal test uses
DNA_LONG = ("ATGCGTACGTTAGCGTACAGTACTGCATGCATCGTCGGGATCGATCGCGATCGATCGCGATCGATCG"
            "ATCGATCGATCGATCGATCG")
PROTEIN = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPMSIRSGKYVSAYRNVYTAHESTVVPIFGTAVVG"
MANIFEST_SHA256 = "b5b5b9b0cef5fbc7f356aff39ac9629ebc2cf94b6ef139a31e993d5a34107e80"

TREE = pathlib.Path(__file__).resolve().parents[2]


class FakeTTY(io.StringIO):
    """A stdin that claims to be an interactive terminal."""

    def isatty(self):
        return True


def run_command(*argv):
    """Call ``main_cli`` the way the console script does and hand back (code, output)."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = menu.main_cli(list(argv))
    return code, buffer.getvalue()


def assert_user_error(status, out, *fragments):
    """A user error: exit 2, every fragment present, and never a traceback."""
    assert status == 2, out
    assert "Traceback" not in out
    for fragment in fragments:
        assert fragment in out, out


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # A terminal is never attached in a test run; individual tests replace this
    # with a pipe (StringIO) or a FakeTTY when they exercise "-".
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(menu, "_launch_gui", lambda: print("gui requested"))
    monkeypatch.setattr(menu, "_launch_api",
                        lambda port=8000: print(f"api requested on {port}"))
    return tmp_path


def write_fasta(path, *records):
    path.write_text("".join(f">{header}\n{body}\n" for header, body in records),
                    encoding="utf-8")
    return path


# ── the resolver itself ──────────────────────────────────────────────────────

def test_a_literal_sequence_is_returned_unchanged():
    assert menu._resolve_sequence_operand("ATCG", "sequence") == "ATCG"


def test_an_existing_fasta_file_yields_its_one_record(tmp_path):
    fasta = write_fasta(tmp_path / "seq.fa", ("seq one", DNA))

    assert menu._resolve_sequence_operand(str(fasta), "sequence") == DNA


def test_a_plain_text_file_is_read_without_fasta_headers(tmp_path):
    plain = tmp_path / "seq.txt"
    plain.write_text("ATCG\nATCG\n", encoding="utf-8")

    assert menu._resolve_sequence_operand(str(plain), "sequence") == DNA


def test_a_multi_record_fasta_is_a_user_error(tmp_path):
    fasta = write_fasta(tmp_path / "many.fa", ("a", "ATCG"), ("b", "GGGG"))

    with pytest.raises(ValueError, match="2 FASTA records"):
        menu._resolve_sequence_operand(str(fasta), "sequence")


def test_an_empty_fasta_record_is_a_user_error(tmp_path):
    fasta = tmp_path / "empty_record.fa"
    fasta.write_text(">a\n", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        menu._resolve_sequence_operand(str(fasta), "sequence")


def test_a_non_utf8_file_is_a_user_error(tmp_path):
    binary = tmp_path / "latin1.fa"
    binary.write_bytes(b">a\nATCG\xff\xfe\n")

    with pytest.raises(ValueError, match="UTF-8"):
        menu._resolve_sequence_operand(str(binary), "sequence")


def test_an_unreadable_file_is_a_user_error(tmp_path, monkeypatch):
    """A read that fails inside the OS is reported, never raised as a traceback.

    The sandbox filesystem does not enforce mode bits, so the failure is injected
    at ``Path.read_text`` — the same call a denied read fails in.
    """
    locked = tmp_path / "locked.fa"
    locked.write_text(f">a\n{DNA}\n", encoding="utf-8")

    def deny(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(pathlib.Path, "read_text", deny)
    with pytest.raises(ValueError, match="could not be read: Permission denied"):
        menu._resolve_sequence_operand(str(locked), "sequence")


def test_an_empty_operand_is_a_user_error():
    for value in ("", "   ", None):
        with pytest.raises(ValueError, match="is empty"):
            menu._resolve_sequence_operand(value, "seq1")


# ── one-sequence commands through the CLI ────────────────────────────────────

def test_gc_reads_a_fasta_file(tmp_path):
    fasta = write_fasta(tmp_path / "seq.fa", ("seq", DNA))

    status, out = run_command("gc", str(fasta))

    assert (status, out.strip()) == (0, "50.0")


def test_literal_sequences_still_work():
    status, out = run_command("gc", DNA)

    assert (status, out.strip()) == (0, "50.0")


def test_a_path_with_spaces_and_unicode_is_read(tmp_path):
    folder = tmp_path / "my seqs"
    folder.mkdir()
    fasta = write_fasta(folder / "séquence naïve.fa", ("seq", DNA))

    status, out = run_command("gc", str(fasta))

    assert (status, out.strip()) == (0, "50.0")


def test_a_missing_path_is_a_clear_user_error():
    status, out = run_command("gc", "missing.fa")

    assert_user_error(status, out, "File not found", "missing.fa")


def test_a_directory_is_a_clear_user_error(tmp_path):
    (tmp_path / "seqs").mkdir()

    status, out = run_command("gc", "seqs")

    assert_user_error(status, out, "directory")


def test_a_multi_fasta_file_is_rejected_by_the_command(tmp_path):
    fasta = write_fasta(tmp_path / "many.fa", ("a", "ATCG"), ("b", "GGGG"))

    status, out = run_command("gc", str(fasta))

    assert_user_error(status, out, "2 FASTA records")


def test_an_empty_fasta_file_is_rejected(tmp_path):
    empty = tmp_path / "nothing.fa"
    empty.write_text("", encoding="utf-8")

    status, out = run_command("gc", str(empty))

    assert_user_error(status, out, "no sequence")


@pytest.mark.parametrize("command", ["gc", "revcomp", "translate", "stats"])
def test_every_one_sequence_command_reads_a_fasta_file(command, tmp_path):
    fasta = write_fasta(tmp_path / "seq.fa", ("seq", DNA_LONG))

    status, out = run_command(command, str(fasta))

    assert status == 0, out
    assert "Traceback" not in out


def test_revcomp_of_a_file_is_the_expected_sequence(tmp_path):
    fasta = write_fasta(tmp_path / "seq.fa", ("seq", DNA))

    status, out = run_command("revcomp", str(fasta))

    assert (status, out.strip()) == (0, "CGATCGAT")


# ── stdin ────────────────────────────────────────────────────────────────────

def test_a_dash_reads_the_sequence_from_stdin(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("ATCGATCG\n"))

    status, out = run_command("gc", "-")

    assert (status, out.strip()) == (0, "50.0")


def test_a_dash_reads_a_fasta_record_from_stdin(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(f">seq\n\n{DNA}\n"))

    status, out = run_command("gc", "-")

    assert (status, out.strip()) == (0, "50.0")


def test_a_multi_record_fasta_on_stdin_is_refused(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(">a\nATCG\n>b\nGGGG\n"))

    status, out = run_command("gc", "-")

    assert_user_error(status, out, "2 FASTA records")


def test_a_dash_on_a_terminal_is_refused(monkeypatch):
    monkeypatch.setattr(sys, "stdin", FakeTTY("ATCG"))

    status, out = run_command("gc", "-")

    assert_user_error(status, out, "standard input", "terminal")


def test_empty_stdin_is_refused(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("   \n"))

    status, out = run_command("gc", "-")

    assert_user_error(status, out, "standard input")


# ── two-operand commands ─────────────────────────────────────────────────────

def test_nw_aligns_two_fasta_files(tmp_path):
    first = write_fasta(tmp_path / "a.fa", ("a", DNA_LONG))
    second = write_fasta(tmp_path / "b.fa", ("b", DNA_LONG))

    status, out = run_command("nw", str(first), str(second))

    assert status == 0
    assert "Score:" in out


def test_sw_aligns_a_file_and_a_literal(tmp_path):
    first = write_fasta(tmp_path / "a.fa", ("a", DNA_LONG))

    status, out = run_command("sw", str(first), DNA_LONG)

    assert status == 0
    assert "Score:" in out


def test_two_stdin_operands_are_refused(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("ATCG"))

    status, out = run_command("nw", "-", "-")

    assert_user_error(status, out, "standard input")


# ── digest / epitope / blast ─────────────────────────────────────────────────

def test_digest_resolves_the_sequence_and_keeps_the_enzyme_literal(tmp_path):
    plasmid = write_fasta(tmp_path / "plasmid.fa", ("p", "GAATTCGGATCC"))

    status, out = run_command("digest", str(plasmid), "EcoRI")

    assert status == 0
    assert "EcoRI" in out


def test_digest_still_accepts_a_literal_sequence():
    status, out = run_command("digest", "GAATTC", "EcoRI")

    assert status == 0, out


def test_epitope_accepts_a_protein_file(tmp_path):
    protein = write_fasta(tmp_path / "protein.fa", ("p", PROTEIN))

    status, out = run_command("epitope", str(protein))

    assert status == 0
    assert "Traceback" not in out


def test_blast_query_and_database_stay_paths(tmp_path):
    query = write_fasta(tmp_path / "query.fasta", ("query", DNA_LONG[:40]))
    database = write_fasta(tmp_path / "database.fasta", ("subject", DNA_LONG[:40]))

    status, out = run_command("blast", str(query), str(database))

    assert status == 0
    assert "Traceback" not in out


def test_blast_does_not_resolve_a_literal_query():
    """``query``/``database`` are files: a literal must stay a (missing) path."""
    status, out = run_command("blast", DNA_LONG, "database.fasta")

    assert_user_error(status, out, "File not found")


# ── the catalog is untouched ─────────────────────────────────────────────────

def test_the_packaged_manifest_is_byte_identical():
    manifest = TREE / "biosuite" / "capabilities" / "capabilities.json"

    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == MANIFEST_SHA256


def test_the_direct_command_count_is_still_twenty_two():
    assert len(menu.COMMAND_REGISTRY) == 22


# ── QA-004 regression: literals the core accepts ─────────────────────────────

@pytest.mark.parametrize("literal", ["ATCG-", "ATCG.", "ATCG*"])
def test_the_resolver_keeps_gap_and_mask_literals(literal):
    """``-``, ``.`` and ``*`` are IUPAC gap/mask characters, not path syntax."""
    assert menu._resolve_sequence_operand(literal, "sequence") == literal


@pytest.mark.parametrize("literal", ["ATCG-", "ATCG.", "ATCG*"])
def test_gap_and_mask_literals_reach_the_core(literal):
    """The core accepts these literals and scores them 50.0 % GC."""
    status, out = run_command("gc", literal)

    assert (status, out.strip()) == (0, "50.0")


def test_a_digit_literal_reaches_the_core_iupac_error():
    """``ATCG123`` is a bad literal, not a missing file: the core says so."""
    status, out = run_command("gc", "ATCG123")

    assert_user_error(status, out, "IUPAC nucleotides", "123")
    assert "File not found" not in out


# ── QA-004 regression: leading-dot literals ─────────────────────────────────

@pytest.mark.parametrize("literal", ["...", ".ATCG", "..ATCG"])
def test_the_resolver_keeps_a_leading_dot_literal(literal):
    """A dot is a gap character: ``.ATCG`` is a sequence, not a hidden file."""
    assert menu._resolve_sequence_operand(literal, "sequence") == literal


@pytest.mark.parametrize(("literal", "expected"),
                         [("...", "0.0"), (".ATCG", "50.0"), ("..ATCG", "50.0")])
def test_leading_dot_literals_reach_the_core(literal, expected):
    """The core scores them like any other literal (gaps carry no G or C)."""
    status, out = run_command("gc", literal)

    assert (status, out.strip()) == (0, expected)


def test_a_dot_only_literal_is_not_read_as_an_existing_directory(monkeypatch):
    """Windows resolves ``...`` to a directory; it is still a gap-only literal."""
    monkeypatch.setattr(menu.os.path, "isfile", lambda path: False)
    monkeypatch.setattr(menu.os.path, "isdir", lambda path: str(path) == "...")

    assert menu._resolve_sequence_operand("...", "sequence") == "..."


def test_a_hidden_directory_with_a_non_sequence_name_is_an_error(monkeypatch):
    """A leading-dot directory is only a literal when every char is sequence."""
    monkeypatch.setattr(menu.os.path, "isfile", lambda path: False)
    monkeypatch.setattr(menu.os.path, "isdir", lambda path: str(path) == ".hidden")

    with pytest.raises(ValueError, match="directory"):
        menu._resolve_sequence_operand(".hidden", "sequence")


@pytest.mark.parametrize("value", ["./.missing", ".missing.fa", "missing.fa"])
def test_a_leading_dot_path_is_still_a_file_error(value):
    """Path syntax wins over the literal rule: these name absent files."""
    status, out = run_command("gc", value)

    assert_user_error(status, out, "File not found", value)


def test_a_tilde_prefixed_value_is_a_file_error():
    """``~`` names a home-relative path even without a separator."""
    status, out = run_command("gc", "~missing")

    assert_user_error(status, out, "File not found", "~missing")


@pytest.mark.parametrize("value", ["missing.fa", "seqs/missing.fa", ".missing"])
def test_a_missing_path_like_value_is_a_file_error(value):
    status, out = run_command("gc", value)

    assert_user_error(status, out, "File not found", value)


@pytest.mark.parametrize("suffix", [".gz", ".bz2"])
def test_a_compressed_fasta_is_read(tmp_path, suffix):
    import bz2
    import gzip

    compressed = tmp_path / f"seq.fa{suffix}"
    opener = gzip.open if suffix == ".gz" else bz2.open
    with opener(compressed, "wt", encoding="utf-8") as handle:
        handle.write(f">seq\n{DNA}\n")

    status, out = run_command("gc", str(compressed))

    assert (status, out.strip()) == (0, "50.0")


def test_a_compressed_non_utf8_file_is_a_user_error(tmp_path):
    import gzip

    compressed = tmp_path / "latin1.fa.gz"
    with gzip.open(compressed, "wb") as handle:
        handle.write(b">a\nATCG\xff\xfe\n")

    with pytest.raises(ValueError, match="UTF-8"):
        menu._resolve_sequence_operand(str(compressed), "sequence")


@pytest.mark.parametrize("command", ["nw", "sw"])
def test_nw_and_sw_accept_a_gap_literal(command):
    status, out = run_command(command, "ATCG-", "ATCG-A")

    assert status == 0, out
    assert "Score:" in out
