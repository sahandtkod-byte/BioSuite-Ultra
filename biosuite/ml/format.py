"""Safe NPZ model format for :mod:`biosuite.ml`.

A model archive is a compressed NumPy ``.npz`` holding float32 ``weights``, a
scalar ``bias`` and a JSON ``metadata`` string (the model card).  Archives are
read with ``allow_pickle=False`` so loading a model can never execute code.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Tuple

import numpy as np

from .errors import ModelFormatError, ModelNotFoundError

__all__ = ["MAX_MODEL_BYTES", "load_model", "model_size_bytes", "save_model"]

MAX_MODEL_BYTES = 1_000_000
_REQUIRED_METADATA = ("name", "version", "task", "features", "labels", "card")
_REQUIRED_CARD = ("training_data", "metrics", "limitations", "license")
_FEATURE_KEYS = ("k", "alphabet")


def _validate_metadata(metadata: Any) -> dict:
    if not isinstance(metadata, dict):
        raise ModelFormatError("model metadata must be a JSON object")
    missing = [key for key in _REQUIRED_METADATA if key not in metadata]
    if missing:
        raise ModelFormatError(f"model metadata is missing keys: {missing}")
    for key in ("name", "version", "task"):
        if not isinstance(metadata[key], str) or not metadata[key].strip():
            raise ModelFormatError(f"model metadata {key!r} must be a non-empty string")
    features = metadata["features"]
    if not isinstance(features, dict) or any(key not in features for key in _FEATURE_KEYS):
        raise ModelFormatError("model metadata features must contain 'k' and 'alphabet'")
    k = features["k"]
    alphabet = features["alphabet"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ModelFormatError("model metadata features.k must be a positive integer")
    if not isinstance(alphabet, str) or not alphabet:
        raise ModelFormatError("model metadata features.alphabet must be a non-empty string")
    labels = metadata["labels"]
    if (not isinstance(labels, list) or len(labels) != 2
            or not all(isinstance(label, str) and label for label in labels)
            or labels[0] == labels[1]):
        raise ModelFormatError(
            "model metadata labels must be two distinct non-empty strings")
    card = metadata["card"]
    if not isinstance(card, dict):
        raise ModelFormatError("model metadata card must be an object")
    missing_card = [key for key in _REQUIRED_CARD if key not in card]
    if missing_card:
        raise ModelFormatError(f"model card is missing fields: {missing_card}")
    threshold = metadata.get("abstain_threshold", 0.5)
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not 0.0 <= threshold <= 1.0):
        raise ModelFormatError(
            "model metadata abstain_threshold must be a number in [0, 1]")
    return metadata


def model_size_bytes(path: Any) -> int:
    """Size of a saved model archive in bytes."""
    model_path = Path(path)
    if not model_path.is_file():
        raise ModelNotFoundError(f"model file not found: {model_path}")
    return model_path.stat().st_size


def save_model(path: Any, weights: Any, bias: Any, metadata: dict) -> Path:
    """Write *weights*, *bias* and *metadata* to a compressed NPZ archive.

    Raises :class:`ModelFormatError` if the metadata is invalid, the arrays are
    not finite, the path does not end with ``.npz``, or the archive exceeds
    :data:`MAX_MODEL_BYTES`.
    """
    _validate_metadata(metadata)
    weight_array = np.asarray(weights, dtype=np.float32)
    if weight_array.ndim != 1 or weight_array.size == 0:
        raise ModelFormatError("weights must be a non-empty 1-D array")
    if not np.all(np.isfinite(weight_array)):
        raise ModelFormatError("weights must be finite")
    try:
        bias_value = float(bias)
    except (TypeError, ValueError) as exc:
        raise ModelFormatError("bias must be a number") from exc
    if not np.isfinite(bias_value):
        raise ModelFormatError("bias must be finite")
    model_path = Path(path)
    if model_path.suffix != ".npz":
        raise ModelFormatError(f"model path must end with .npz: {model_path}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        model_path,
        weights=weight_array,
        bias=np.float32(bias_value),
        metadata=np.array(json.dumps(metadata, sort_keys=True)),
    )
    size = model_path.stat().st_size
    if size > MAX_MODEL_BYTES:
        model_path.unlink()
        raise ModelFormatError(
            f"model archive is {size} bytes, above the {MAX_MODEL_BYTES}-byte budget")
    return model_path


def load_model(path: Any) -> Tuple[np.ndarray, float, dict]:
    """Load and validate a model archive; never executes pickled code."""
    model_path = Path(path)
    if not model_path.is_file():
        raise ModelNotFoundError(f"model file not found: {model_path}")
    try:
        with np.load(model_path, allow_pickle=False) as archive:
            missing = [
                key for key in ("weights", "bias", "metadata") if key not in archive.files
            ]
            if missing:
                raise ModelFormatError(f"model archive is missing arrays: {missing}")
            weights = np.asarray(archive["weights"], dtype=np.float32)
            bias = float(np.asarray(archive["bias"]).reshape(-1)[0])
            metadata = json.loads(str(np.asarray(archive["metadata"]).reshape(-1)[0]))
    except ModelFormatError:
        raise
    except Exception as exc:
        raise ModelFormatError(
            f"cannot read model archive {model_path.name}: {exc}") from exc
    if weights.ndim != 1 or weights.size == 0:
        raise ModelFormatError("weights must be a non-empty 1-D array")
    if not np.all(np.isfinite(weights)):
        raise ModelFormatError("weights must be finite")
    if not np.isfinite(bias):
        raise ModelFormatError("bias must be finite")
    _validate_metadata(metadata)
    return weights, bias, metadata
