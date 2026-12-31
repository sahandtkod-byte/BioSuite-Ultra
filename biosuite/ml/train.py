"""Train lightweight k-mer logistic models with scikit-learn (offline).

scikit-learn is already a base dependency of BioSuite, so users can fit a
small model on their own labelled sequences without installing anything else.
The result is a plain ``(weights, bias, metadata)`` triple that
:func:`biosuite.ml.format.save_model` writes as a safe NPZ archive.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np

from .features import kmer_matrix
from .format import save_model

__all__ = ["fit_and_save", "train_kmer_logistic"]

_MIN_TRAINING_SEQUENCES = 8


def train_kmer_logistic(
    sequences: Sequence[str],
    labels: Sequence[str],
    *,
    k: int = 4,
    alphabet: str = "ACGT",
    name: str = "custom",
    version: str = "1.0.0",
    task: str = "sequence_classification",
    test_size: float = 0.2,
    seed: int = 42,
    C: float = 1.0,
    training_data: str = "user-provided labelled sequences",
    license: str = "MIT",
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Fit a binary logistic regression on k-mer frequencies.

    Returns ``(weights, bias, metadata)`` ready for
    :func:`biosuite.ml.format.save_model`; the metadata carries the model card
    with held-out accuracy, ROC-AUC and the training-set provenance note.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    if len(sequences) != len(labels):
        raise ValueError("sequences and labels must have the same length")
    if len(sequences) < _MIN_TRAINING_SEQUENCES:
        raise ValueError(
            f"at least {_MIN_TRAINING_SEQUENCES} labelled sequences are required")
    classes = sorted(set(labels))
    if len(classes) != 2:
        raise ValueError("exactly two distinct labels are required")
    y = np.array([1 if label == classes[1] else 0 for label in labels], dtype=np.int64)
    if int(y.sum()) < 2 or int((1 - y).sum()) < 2:
        raise ValueError("at least two sequences per class are required")
    X = kmer_matrix(sequences, k=k, alphabet=alphabet)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)
    model = LogisticRegression(C=C, max_iter=1000, random_state=seed)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, model.predict(X_test))), 6),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 6),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }
    metadata: Dict[str, Any] = {
        "name": name,
        "version": version,
        "task": task,
        "features": {"k": k, "alphabet": alphabet.upper()},
        "labels": classes,
        "abstain_threshold": 0.5,
        "card": {
            "training_data": training_data,
            "metrics": metrics,
            "limitations": (
                "Linear k-mer frequency model; predictions are only as good as the "
                "training data and must be validated on an independent held-out set."),
            "license": license,
        },
    }
    return model.coef_[0].astype(np.float32), float(model.intercept_[0]), metadata


def fit_and_save(path: Any, sequences: Sequence[str], labels: Sequence[str],
                 **kwargs: Any) -> Dict[str, Any]:
    """Train a model and write it to *path*; returns its metadata."""
    weights, bias, metadata = train_kmer_logistic(sequences, labels, **kwargs)
    save_model(path, weights, bias, metadata)
    return metadata
