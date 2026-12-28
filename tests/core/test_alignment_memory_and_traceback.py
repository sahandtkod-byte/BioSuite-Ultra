"""Memory bound and traceback fidelity of the pairwise aligners.

v7.1.0 kept two full int64 matrices (the DP table and the match/mismatch
table) — 16 bytes per cell, ~3.4 GiB for a 15 kb x 15 kb pair.  The aligners
now fill two rolling rows and store each cell's traceback step in one byte, so
memory is one byte per cell.  These tests pin both halves of that change:

* the outputs must stay byte-identical to the full-matrix implementation,
  including its traceback tie-breaking (diagonal, then up, then left), on
  random, gapped and tie-heavy inputs;
* peak traced memory must stay proportional to the cell count at one byte per
  cell (a return to full int64 matrices would exceed the ceiling by ~15x).
"""
import random
import tracemalloc

import numpy as np
import pytest

from biosuite.core.alignment import needleman_wunsch, smith_waterman

SCORE_SCHEMES = [
    (1, -1, -2),
    (2, -1, -2),
    (2, 0, -1),
    (3, -1, -2),
    (1, 0, 0),      # every cell ties: pure tie-breaking exercise
    (0, 0, 0),
    (1, -1, 0),
    (5, -4, -3),
]


def _reference_needleman_wunsch(seq1, seq2, match, mismatch, gap):
    """The v7.1.0 full-matrix implementation, kept here as the oracle."""
    n, m = len(seq1), len(seq2)
    dp = np.zeros((n + 1, m + 1), dtype=np.int64)
    dp[:, 0] = np.arange(n + 1) * gap
    dp[0, :] = np.arange(m + 1) * gap
    s1 = np.frombuffer(seq1.encode(), dtype="S1").reshape(-1, 1)
    s2 = np.frombuffer(seq2.encode(), dtype="S1").reshape(1, -1)
    scores = np.where(s1 == s2, match, mismatch)
    cols = np.arange(m + 1, dtype=np.int64) * gap
    for i in range(1, n + 1):
        best = np.empty(m + 1, dtype=np.int64)
        best[0] = dp[i - 1, 0] + gap
        best[1:] = np.maximum(dp[i - 1, :m] + scores[i - 1], dp[i - 1, 1:] + gap)
        dp[i, :] = cols + np.maximum.accumulate(best - cols)
    align1, align2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (
                match if seq1[i - 1] == seq2[j - 1] else mismatch):
            align1.append(seq1[i - 1]); align2.append(seq2[j - 1]); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + gap:
            align1.append(seq1[i - 1]); align2.append("-"); i -= 1
        else:
            align1.append("-"); align2.append(seq2[j - 1]); j -= 1
    return "".join(reversed(align1)), "".join(reversed(align2)), int(dp[n][m])


def _reference_smith_waterman(seq1, seq2, match, mismatch, gap):
    """The v7.1.0 full-matrix local aligner, kept here as the oracle."""
    n, m = len(seq1), len(seq2)
    dp = np.zeros((n + 1, m + 1), dtype=np.int64)
    max_score, max_pos = 0, (0, 0)
    s1 = np.frombuffer(seq1.encode(), dtype="S1").reshape(-1, 1)
    s2 = np.frombuffer(seq2.encode(), dtype="S1").reshape(1, -1)
    scores = np.where(s1 == s2, match, mismatch)
    cols = np.arange(m + 1, dtype=np.int64) * gap
    for i in range(1, n + 1):
        best = np.zeros(m + 1, dtype=np.int64)
        best[1:] = np.maximum(0, np.maximum(dp[i - 1, :m] + scores[i - 1],
                                            dp[i - 1, 1:] + gap))
        row = cols + np.maximum.accumulate(best - cols)
        dp[i, :] = row
        row_max = np.max(row[1:]) if m else 0
        if row_max > max_score:
            max_score = int(row_max)
            max_pos = (i, int(np.argmax(row[1:])) + 1)
    align1, align2 = [], []
    i, j = max_pos
    while i > 0 and j > 0 and dp[i][j] > 0:
        diag = dp[i - 1][j - 1] + (match if seq1[i - 1] == seq2[j - 1] else mismatch)
        if dp[i][j] == diag:
            align1.append(seq1[i - 1]); align2.append(seq2[j - 1]); i -= 1; j -= 1
        elif dp[i][j] == dp[i - 1][j] + gap:
            align1.append(seq1[i - 1]); align2.append("-"); i -= 1
        else:
            align1.append("-"); align2.append(seq2[j - 1]); j -= 1
    return "".join(reversed(align1)), "".join(reversed(align2)), max_score


def _random_pairs(count, seed=20261219, max_len=12, alphabet="ACGT"):
    rng = random.Random(seed)
    for _ in range(count):
        yield ("".join(rng.choice(alphabet) for _ in range(rng.randint(0, max_len))),
               "".join(rng.choice(alphabet) for _ in range(rng.randint(0, max_len))))


@pytest.mark.parametrize("scores", SCORE_SCHEMES, ids=lambda s: f"m{s[0]}_mm{s[1]}_g{s[2]}")
def test_needleman_wunsch_matches_the_full_matrix_reference(scores):
    match, mismatch, gap = scores
    for seq1, seq2 in _random_pairs(40):
        expected = _reference_needleman_wunsch(seq1, seq2, match, mismatch, gap)
        assert needleman_wunsch(seq1, seq2, match, mismatch, gap) == expected, (
            f"{seq1!r} vs {seq2!r} with {scores}")


@pytest.mark.parametrize("scores", SCORE_SCHEMES, ids=lambda s: f"m{s[0]}_mm{s[1]}_g{s[2]}")
def test_smith_waterman_matches_the_full_matrix_reference(scores):
    match, mismatch, gap = scores
    for seq1, seq2 in _random_pairs(40, seed=777):
        expected = _reference_smith_waterman(seq1, seq2, match, mismatch, gap)
        assert smith_waterman(seq1, seq2, match, mismatch, gap) == expected, (
            f"{seq1!r} vs {seq2!r} with {scores}")


TIE_HEAVY_PAIRS = [
    ("A" * 24, "A" * 24),
    ("AC" * 12, "CA" * 12),
    ("ACGT" * 6, "AGT" * 6),
    ("AAAA", "AA"),
    ("ACGT", "AGT"),
    ("AGT", "ACGT"),
    ("ACGTACGT", "ACGT"),
]


@pytest.mark.parametrize("seq1,seq2", TIE_HEAVY_PAIRS,
                         ids=["homopolymer", "alternating", "repeat-shift",
                              "homopolymer-gap", "left-gap", "up-gap", "short-prefix"])
def test_aligners_agree_with_the_reference_on_tie_heavy_inputs(seq1, seq2):
    for match, mismatch, gap in SCORE_SCHEMES:
        assert needleman_wunsch(seq1, seq2, match, mismatch, gap) == \
            _reference_needleman_wunsch(seq1, seq2, match, mismatch, gap)
        assert smith_waterman(seq1, seq2, match, mismatch, gap) == \
            _reference_smith_waterman(seq1, seq2, match, mismatch, gap)


@pytest.mark.parametrize("seq1,seq2,expected", [
    ("", "", ("", "", 0)),
    ("", "ACGT", ("----", "ACGT", -8)),
    ("ACGT", "", ("ACGT", "----", -8)),
], ids=["both-empty", "first-empty", "second-empty"])
def test_needleman_wunsch_handles_empty_sequences(seq1, seq2, expected):
    assert needleman_wunsch(seq1, seq2) == expected


@pytest.mark.parametrize("seq1,seq2", [("", ""), ("", "ACGT"), ("ACGT", "")],
                         ids=["both-empty", "first-empty", "second-empty"])
def test_smith_waterman_handles_empty_sequences(seq1, seq2):
    assert smith_waterman(seq1, seq2) == ("", "", 0)


@pytest.mark.parametrize("seq1,seq2,expected", [
    ("AACACAA", "AACCAA", ("AACACAA", "AAC-CAA", 4)),
    ("AACCAA", "AACACAA", ("AAC-CAA", "AACACAA", 4)),
], ids=["gap-in-second-row", "gap-in-first-row"])
def test_a_local_alignment_with_a_gap_walks_vertical_and_horizontal_steps(seq1, seq2, expected):
    """A gap in the second row takes an up step; in the first row a left step."""
    assert smith_waterman(seq1, seq2) == expected


@pytest.mark.parametrize("aligner", [needleman_wunsch, smith_waterman],
                         ids=["needleman-wunsch", "smith-waterman"])
def test_pairwise_alignment_peak_memory_is_one_byte_per_cell(aligner):
    rng = random.Random(7)
    seq1 = "".join(rng.choice("ACGT") for _ in range(1200))
    seq2 = "".join(rng.choice("ACGT") for _ in range(1200))
    tracemalloc.start()
    try:
        aligned1, aligned2, _score = aligner(seq1, seq2)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(aligned1) == len(aligned2)
    # 1200 x 1200 cells: one byte per cell is ~1.4 MiB.  The v7.1.0 pair of
    # int64 matrices would need ~23 MiB, so the 8 MiB ceiling catches a return
    # to full-matrix storage while leaving room for numpy's working arrays.
    assert peak < 8 * 1024 * 1024, f"peak traced memory {peak / 2**20:.1f} MiB"
