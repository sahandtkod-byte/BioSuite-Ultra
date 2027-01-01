"""Tests for the safe NPZ model format in biosuite.ml."""
from __future__ import annotations

import json

import numpy as np
import pytest

from biosuite.ml import (
    MAX_MODEL_BYTES,
    ModelFormatError,
    ModelNotFoundError,
    load_model,
    model_size_bytes,
    save_model,
)


def _metadata(**overrides):
    data = {
        "name": "demo_model",
        "version": "0.1.0",
        "task": "sequence_classification",
        "features": {"k": 2, "alphabet": "ACGT"},
        "labels": ["background", "promoter_like"],
        "abstain_threshold": 0.5,
        "card": {
            "training_data": "synthetic demo data",
            "metrics": {"accuracy": 0.9},
            "limitations": "linear k-mer model",
            "license": "MIT",
        },
    }
    data.update(overrides)
    return data


def _save_valid(tmp_path, name="model.npz", weights=None, bias=0.25, metadata=None):
    weights = np.arange(16, dtype=np.float32) / 100.0 if weights is None else weights
    return save_model(tmp_path / name, weights, bias,
                      _metadata() if metadata is None else metadata)


def test_save_and_load_round_trip(tmp_path):
    path = _save_valid(tmp_path)
    assert path.name == "model.npz"
    assert model_size_bytes(path) == path.stat().st_size
    assert path.stat().st_size < MAX_MODEL_BYTES

    weights, bias, metadata = load_model(path)
    assert weights.dtype == np.float32
    assert np.allclose(weights, np.arange(16, dtype=np.float32) / 100.0)
    assert bias == pytest.approx(0.25)
    assert metadata == _metadata()


def test_save_model_creates_parent_directories(tmp_path):
    path = save_model(tmp_path / "nested" / "dir" / "model.npz",
                      np.ones(4, dtype=np.float32), 0.0, _metadata())
    assert path.is_file()


def test_save_model_requires_npz_suffix(tmp_path):
    with pytest.raises(ModelFormatError, match="must end with .npz"):
        save_model(tmp_path / "model.bin", np.ones(4), 0.0, _metadata())


def test_save_model_validates_weights_and_bias(tmp_path):
    with pytest.raises(ModelFormatError, match="non-empty 1-D array"):
        _save_valid(tmp_path, weights=np.ones((2, 2), dtype=np.float32))
    with pytest.raises(ModelFormatError, match="non-empty 1-D array"):
        _save_valid(tmp_path, weights=np.array([], dtype=np.float32))
    with pytest.raises(ModelFormatError, match="weights must be finite"):
        _save_valid(tmp_path, weights=np.array([1.0, np.nan], dtype=np.float32))
    with pytest.raises(ModelFormatError, match="bias must be a number"):
        _save_valid(tmp_path, bias="not-a-number")
    with pytest.raises(ModelFormatError, match="bias must be finite"):
        _save_valid(tmp_path, bias=float("inf"))


def test_save_model_enforces_the_size_budget(tmp_path):
    big = np.random.default_rng(0).standard_normal(400_000).astype(np.float32)
    target = tmp_path / "too_big.npz"
    with pytest.raises(ModelFormatError, match="above the"):
        save_model(target, big, 0.0, _metadata())
    assert not target.exists()


@pytest.mark.parametrize("metadata,match", [
    ("not-a-dict", "JSON object"),
    ({}, "missing keys"),
    (_metadata(name=""), "non-empty string"),
    (_metadata(version=" "), "non-empty string"),
    (_metadata(task=None), "non-empty string"),
    (_metadata(features=["k"]), "must contain 'k' and 'alphabet'"),
    (_metadata(features={"k": 2}), "must contain 'k' and 'alphabet'"),
    (_metadata(features={"k": 0, "alphabet": "ACGT"}), "positive integer"),
    (_metadata(features={"k": True, "alphabet": "ACGT"}), "positive integer"),
    (_metadata(features={"k": 2, "alphabet": ""}), "non-empty string"),
    (_metadata(labels="ab"), "two distinct non-empty strings"),
    (_metadata(labels=["a"]), "two distinct non-empty strings"),
    (_metadata(labels=["a", ""]), "two distinct non-empty strings"),
    (_metadata(labels=["a", "a"]), "two distinct non-empty strings"),
    (_metadata(card=["training_data"]), "card must be an object"),
    (_metadata(card={"training_data": "x"}), "model card is missing fields"),
    (_metadata(abstain_threshold=1.5), r"number in \[0, 1\]"),
    (_metadata(abstain_threshold=-0.1), r"number in \[0, 1\]"),
    (_metadata(abstain_threshold=True), r"number in \[0, 1\]"),
    (_metadata(abstain_threshold="0.5"), r"number in \[0, 1\]"),
])
def test_metadata_validation_rejects_bad_documents(tmp_path, metadata, match):
    with pytest.raises(ModelFormatError, match=match):
        _save_valid(tmp_path, metadata=metadata)


def test_metadata_validation_accepts_threshold_boundaries_and_default(tmp_path):
    for threshold in (0.0, 1.0):
        _save_valid(tmp_path, name=f"m_{threshold}.npz",
                    metadata=_metadata(abstain_threshold=threshold))
    metadata = _metadata()
    metadata.pop("abstain_threshold")
    weights, _, loaded = load_model(_save_valid(tmp_path, name="no_thr.npz", metadata=metadata))
    assert weights.shape == (16,)
    assert "abstain_threshold" not in loaded


def test_load_model_missing_file_raises_model_not_found(tmp_path):
    with pytest.raises(ModelNotFoundError, match="model file not found"):
        load_model(tmp_path / "missing.npz")
    with pytest.raises(ModelNotFoundError, match="model file not found"):
        model_size_bytes(tmp_path / "missing.npz")


def test_load_model_reports_missing_arrays_and_corrupt_files(tmp_path):
    missing = tmp_path / "missing_arrays.npz"
    np.savez_compressed(missing, weights=np.ones(4, dtype=np.float32))
    with pytest.raises(ModelFormatError, match="missing arrays"):
        load_model(missing)

    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"this is not a zip archive")
    with pytest.raises(ModelFormatError, match="cannot read model archive"):
        load_model(corrupt)


def test_load_model_reports_bad_metadata_json(tmp_path):
    path = tmp_path / "bad_json.npz"
    np.savez_compressed(path, weights=np.ones(4, dtype=np.float32),
                        bias=np.float32(0.0), metadata=np.array("{not json"))
    with pytest.raises(ModelFormatError, match="cannot read model archive"):
        load_model(path)


def test_load_model_reports_empty_or_nonfinite_arrays(tmp_path):
    empty_bias = tmp_path / "empty_bias.npz"
    np.savez_compressed(empty_bias, weights=np.ones(4, dtype=np.float32),
                        bias=np.array([], dtype=np.float32),
                        metadata=np.array(json.dumps(_metadata())))
    with pytest.raises(ModelFormatError, match="cannot read model archive"):
        load_model(empty_bias)

    bad_weights = tmp_path / "nan_weights.npz"
    np.savez_compressed(bad_weights, weights=np.array([1.0, np.nan], dtype=np.float32),
                        bias=np.float32(0.0), metadata=np.array(json.dumps(_metadata())))
    with pytest.raises(ModelFormatError, match="weights must be finite"):
        load_model(bad_weights)

    bad_shape = tmp_path / "matrix_weights.npz"
    np.savez_compressed(bad_shape, weights=np.ones((2, 2), dtype=np.float32),
                        bias=np.float32(0.0), metadata=np.array(json.dumps(_metadata())))
    with pytest.raises(ModelFormatError, match="non-empty 1-D array"):
        load_model(bad_shape)

    bad_bias = tmp_path / "inf_bias.npz"
    np.savez_compressed(bad_bias, weights=np.ones(4, dtype=np.float32),
                        bias=np.float32("inf"), metadata=np.array(json.dumps(_metadata())))
    with pytest.raises(ModelFormatError, match="bias must be finite"):
        load_model(bad_bias)


def test_load_model_validates_metadata_after_reading(tmp_path):
    path = tmp_path / "bad_meta.npz"
    np.savez_compressed(path, weights=np.ones(4, dtype=np.float32),
                        bias=np.float32(0.0),
                        metadata=np.array(json.dumps(_metadata(card={}))))
    with pytest.raises(ModelFormatError, match="model card is missing fields"):
        load_model(path)
