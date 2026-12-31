"""Offline, lightweight machine learning for BioSuite (on-device, no network).

Foundation package of v8: k-mer feature extraction, a safe NPZ model format,
tiny logistic models (weights under 1 MB) and a headless capability plugin that
exposes model listing and prediction to the CLI, GUI and agent gateway.
"""
from __future__ import annotations

from .errors import ModelFormatError, ModelNotFoundError
from .features import kmer_frequencies, kmer_matrix, kmer_size
from .format import MAX_MODEL_BYTES, load_model, model_size_bytes, save_model
from .models import (
    WEIGHTS_DIR,
    KmerLogisticModel,
    ModelRegistry,
    Prediction,
    get_model_registry,
)
from .train import fit_and_save, train_kmer_logistic

__all__ = [
    "MAX_MODEL_BYTES",
    "KmerLogisticModel",
    "ModelFormatError",
    "ModelNotFoundError",
    "ModelRegistry",
    "Prediction",
    "WEIGHTS_DIR",
    "fit_and_save",
    "get_model_registry",
    "kmer_frequencies",
    "kmer_matrix",
    "kmer_size",
    "load_model",
    "model_size_bytes",
    "save_model",
    "train_kmer_logistic",
]
