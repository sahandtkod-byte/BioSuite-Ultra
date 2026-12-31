"""Tests for k-mer feature extraction in biosuite.ml."""
from __future__ import annotations

import numpy as np
import pytest

from biosuite.ml import kmer_frequencies, kmer_matrix, kmer_size

DNA = "ACGT"
PROTEIN = "ACDEFGHIKLMNPQRSTVWY"


def _brute_force_frequencies(sequence: str, k: int, alphabet: str) -> np.ndarray:
    """Independent reference implementation of the k-mer frequency vector."""
    sequence = sequence.upper()
    size = len(alphabet) ** k
    counts = np.zeros(size, dtype=np.float64)
    if len(sequence) >= k:
        for start in range(len(sequence) - k + 1):
            kmer = sequence[start:start + k]
            index = 0
            for ch in kmer:
                index = index * len(alphabet) + alphabet.index(ch)
            counts[index] += 1
        counts /= (len(sequence) - k + 1)
    return counts


def test_kmer_size_counts_distinct_words():
    assert kmer_size(4, DNA) == 256
    assert kmer_size(2, PROTEIN) == 400
    assert kmer_size(1, "acgt") == 4


@pytest.mark.parametrize("k", [0, -1, True, 4.0, "4"])
def test_kmer_size_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        kmer_size(k, DNA)


@pytest.mark.parametrize("alphabet,match", [
    ("", "non-empty string"), (None, "non-empty string"), ("AAC", "distinct"),
    ("ACGé", "ASCII"),
])
def test_kmer_size_rejects_invalid_alphabets(alphabet, match):
    with pytest.raises(ValueError, match=match):
        kmer_size(2, alphabet)


def test_kmer_frequencies_places_each_word_at_its_index():
    vector = kmer_frequencies("ACGT", k=2, alphabet=DNA)
    expected = np.zeros(16, dtype=np.float32)
    expected[1] = 1 / 3  # AC
    expected[6] = 1 / 3  # CG
    expected[11] = 1 / 3  # GT
    assert vector.dtype == np.float32
    assert np.allclose(vector, expected)
    assert np.isclose(float(vector.sum()), 1.0)


def test_kmer_frequencies_is_case_insensitive_and_matches_reference():
    sequence = "acgtACGTGGTTAACCGT" * 3
    vector = kmer_frequencies(sequence, k=4, alphabet=DNA)
    reference = _brute_force_frequencies(sequence, 4, DNA)
    assert np.allclose(vector, reference.astype(np.float32))
    assert np.allclose(kmer_frequencies(sequence.upper(), k=4, alphabet=DNA), vector)


def test_kmer_frequencies_handles_protein_alphabet():
    vector = kmer_frequencies("ACDEFG", k=2, alphabet=PROTEIN)
    assert vector.shape == (400,)
    assert np.isclose(float(vector.sum()), 1.0)


def test_kmer_frequencies_returns_zeros_for_sequences_shorter_than_k():
    vector = kmer_frequencies("AC", k=4, alphabet=DNA)
    assert vector.shape == (256,)
    assert not vector.any()


def test_kmer_frequencies_rejects_bad_sequences():
    with pytest.raises(TypeError, match="sequence must be a string"):
        kmer_frequencies(None, k=2)
    with pytest.raises(ValueError, match="must not be empty"):
        kmer_frequencies("", k=2)
    with pytest.raises(ValueError, match="ASCII characters"):
        kmer_frequencies("ACGTβ", k=2)
    with pytest.raises(ValueError, match="outside the alphabet"):
        kmer_frequencies("ACGN", k=2)


def test_kmer_matrix_stacks_rows_and_handles_empty_input():
    matrix = kmer_matrix(["ACGT", "GGGG"], k=2, alphabet=DNA)
    assert matrix.shape == (2, 16)
    assert matrix.dtype == np.float32
    assert np.allclose(matrix[0], kmer_frequencies("ACGT", k=2, alphabet=DNA))
    assert np.allclose(matrix[1], kmer_frequencies("GGGG", k=2, alphabet=DNA))

    empty = kmer_matrix([], k=2, alphabet=DNA)
    assert empty.shape == (0, 16)
    assert empty.dtype == np.float32
