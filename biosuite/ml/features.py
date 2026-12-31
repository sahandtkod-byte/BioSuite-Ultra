"""K-mer feature extraction for the offline ML package (NumPy only).

A sequence is represented by the frequencies of its overlapping k-mers over a
fixed alphabet: 4^k dimensions for DNA (k=4 gives 256) and 20^k for proteins.
The extraction is deterministic and vectorised with NumPy, so the same model
always sees the same vector.
"""
from __future__ import annotations

from typing import Iterable, List

import numpy as np

__all__ = ["kmer_frequencies", "kmer_matrix", "kmer_size"]


def _checked(k: int, alphabet: str) -> str:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(alphabet, str) or not alphabet:
        raise ValueError("alphabet must be a non-empty string")
    if len(set(alphabet)) != len(alphabet):
        raise ValueError("alphabet characters must be distinct")
    upper = alphabet.upper()
    if not upper.isascii():
        raise ValueError("alphabet characters must be ASCII")
    return upper


def kmer_size(k: int, alphabet: str) -> int:
    """Number of distinct k-mers for *k* over *alphabet*."""
    return len(_checked(k, alphabet)) ** k


def kmer_frequencies(sequence: str, k: int = 4, alphabet: str = "ACGT") -> np.ndarray:
    """Return the normalised k-mer frequency vector (float32) of *sequence*.

    Sequences shorter than *k* but non-empty return an all-zero vector; an
    empty sequence, a non-ASCII sequence or a character outside *alphabet*
    raises ``ValueError``.
    """
    upper_alphabet = _checked(k, alphabet)
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string")
    if not sequence:
        raise ValueError("sequence must not be empty")
    upper = sequence.upper()
    if not upper.isascii():
        raise ValueError("sequence must contain ASCII characters only")
    index = {ch: i for i, ch in enumerate(upper_alphabet)}
    unknown = sorted({ch for ch in upper if ch not in index})
    if unknown:
        raise ValueError(
            "sequence contains characters outside the alphabet: " + "".join(unknown[:8]))
    size = len(upper_alphabet) ** k
    counts = np.zeros(size, dtype=np.float64)
    if len(upper) >= k:
        codes = np.frombuffer(upper.encode("ascii"), dtype=np.uint8).astype(np.int64)
        lookup = np.full(128, -1, dtype=np.int64)
        for ch, idx in index.items():
            lookup[ord(ch)] = idx
        mapped = lookup[codes]
        windows = len(upper) - k + 1
        kmers = np.zeros(windows, dtype=np.int64)
        base = len(upper_alphabet)
        for offset in range(k):
            kmers = kmers * base + mapped[offset:offset + windows]
        counts = np.bincount(kmers, minlength=size).astype(np.float64)
        counts /= windows
    return counts.astype(np.float32)


def kmer_matrix(sequences: Iterable[str], k: int = 4,
                alphabet: str = "ACGT") -> np.ndarray:
    """Stack :func:`kmer_frequencies` for every sequence into a 2-D array."""
    upper_alphabet = _checked(k, alphabet)
    rows: List[np.ndarray] = [
        kmer_frequencies(seq, k=k, alphabet=upper_alphabet) for seq in sequences
    ]
    if not rows:
        return np.zeros((0, len(upper_alphabet) ** k), dtype=np.float32)
    return np.vstack(rows).astype(np.float32)
