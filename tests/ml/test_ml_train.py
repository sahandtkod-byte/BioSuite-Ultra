"""Tests for offline model training in biosuite.ml.train."""
from __future__ import annotations

import numpy as np
import pytest

from biosuite.ml import (
    MAX_MODEL_BYTES,
    fit_and_save,
    load_model,
    train_kmer_logistic,
)

POSITIVE = [
    "TATAAAACGTACGTACGTACGT", "ACGTACGTATATAACGTACGTAC", "GGGCGGACGTACGTACGTACGT",
    "ACGTGGGCGGACGTACGTACGT", "ACGTACGTACGTATAAAACGTACG", "TATAAAGGGCGGACGTACGTAC",
]
NEGATIVE = [
    "CGTACGTACGTACGTACGTACGT", "ACGTACGTACGTACGTACGTACG", "GCTAGCTAGCTAGCTAGCTAGCT",
    "TTGCAATTGCAATTGCAATTGCA", "CCGGTTAACCGGTTAACCGGTTAA", "GATCGATCGATCGATCGATCGA",
]


def test_train_kmer_logistic_returns_weights_bias_and_card():
    weights, bias, metadata = train_kmer_logistic(
        POSITIVE + NEGATIVE,
        ["promoter_like"] * len(POSITIVE) + ["background"] * len(NEGATIVE),
        k=2, alphabet="ACGT", name="toy_promoter", version="0.2.0",
        training_data="unit-test synthetic set",
    )
    assert weights.shape == (16,)
    assert weights.dtype == np.float32
    assert isinstance(bias, float)
    assert metadata["name"] == "toy_promoter"
    assert metadata["version"] == "0.2.0"
    assert metadata["features"] == {"k": 2, "alphabet": "ACGT"}
    assert metadata["labels"] == ["background", "promoter_like"]
    assert metadata["abstain_threshold"] == 0.5
    metrics = metadata["card"]["metrics"]
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert metrics["n_train"] + metrics["n_test"] == 12
    assert metadata["card"]["training_data"] == "unit-test synthetic set"
    assert metadata["card"]["license"] == "MIT"
    assert "validated" in metadata["card"]["limitations"]


def test_training_is_deterministic_for_a_fixed_seed():
    labels = ["promoter_like"] * len(POSITIVE) + ["background"] * len(NEGATIVE)
    first = train_kmer_logistic(POSITIVE + NEGATIVE, labels, k=2, seed=7)
    second = train_kmer_logistic(POSITIVE + NEGATIVE, labels, k=2, seed=7)
    assert np.array_equal(first[0], second[0])
    assert first[1] == second[1]
    assert first[2]["card"]["metrics"] == second[2]["card"]["metrics"]


def test_fit_and_save_round_trips_through_the_safe_format(tmp_path):
    labels = ["promoter_like"] * len(POSITIVE) + ["background"] * len(NEGATIVE)
    path = tmp_path / "toy.npz"
    metadata = fit_and_save(path, POSITIVE + NEGATIVE, labels, k=2, name="toy")
    weights, bias, loaded = load_model(path)
    assert loaded == metadata
    assert weights.shape == (16,)
    assert isinstance(bias, float)
    assert path.stat().st_size < MAX_MODEL_BYTES


def test_training_rejects_mismatched_or_too_small_inputs():
    labels = ["promoter_like"] * len(POSITIVE) + ["background"] * len(NEGATIVE)
    with pytest.raises(ValueError, match="same length"):
        train_kmer_logistic(POSITIVE, labels)
    with pytest.raises(ValueError, match="at least 8"):
        train_kmer_logistic(POSITIVE[:4], ["promoter_like"] * 2 + ["background"] * 2)


def test_training_requires_exactly_two_classes():
    with pytest.raises(ValueError, match="exactly two distinct labels"):
        train_kmer_logistic(POSITIVE + NEGATIVE, ["only_one"] * 12)
    three = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    with pytest.raises(ValueError, match="exactly two distinct labels"):
        train_kmer_logistic(POSITIVE + NEGATIVE, three)


def test_training_requires_at_least_two_sequences_per_class():
    eight = POSITIVE[:4] + NEGATIVE[:4]
    seven_promoters_one_background = ["promoter_like"] * 7 + ["background"]
    with pytest.raises(ValueError, match="at least two sequences per class"):
        train_kmer_logistic(eight, seven_promoters_one_background)

    one_promoter_seven_background = ["background"] * 7 + ["promoter_like"]
    with pytest.raises(ValueError, match="at least two sequences per class"):
        train_kmer_logistic(eight, one_promoter_seven_background)
