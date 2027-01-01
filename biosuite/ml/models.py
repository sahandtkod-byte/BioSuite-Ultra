"""Offline k-mer logistic models and the built-in model registry.

Built-in models are tiny (weights and bias in a compressed NPZ well under
1 MB) and loaded lazily; prediction is a dot product over a k-mer frequency
vector, so inference runs in milliseconds on a laptop CPU with no network.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .errors import ModelFormatError, ModelNotFoundError
from .features import kmer_frequencies
from .format import load_model

__all__ = [
    "WEIGHTS_DIR",
    "KmerLogisticModel",
    "ModelRegistry",
    "Prediction",
    "get_model_registry",
]

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


@dataclass(frozen=True)
class Prediction:
    """Result of one sequence classification."""

    model: str
    label: str
    probability: float
    abstained: bool
    scores: Dict[str, float]

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "label": self.label,
            "probability": self.probability,
            "abstained": self.abstained,
            "scores": dict(self.scores),
        }


class KmerLogisticModel:
    """Binary logistic regression over k-mer frequencies, loaded from NPZ."""

    def __init__(self, metadata: dict, weights: np.ndarray, bias: float) -> None:
        self.metadata = metadata
        self.name = metadata["name"]
        self.version = metadata["version"]
        self.task = metadata["task"]
        self.labels = list(metadata["labels"])
        self.k = metadata["features"]["k"]
        self.alphabet = metadata["features"]["alphabet"]
        self.weights = weights
        self.bias = float(bias)

    @classmethod
    def from_file(cls, path: Any) -> KmerLogisticModel:
        """Load a model archive and check the weight vector matches its features."""
        weights, bias, metadata = load_model(path)
        alphabet = metadata["features"]["alphabet"]
        k = metadata["features"]["k"]
        expected = len(alphabet) ** k
        if weights.size != expected:
            raise ModelFormatError(
                f"model {metadata['name']!r}: weight length {weights.size} does not "
                f"match k={k} over a {len(alphabet)}-letter alphabet ({expected})")
        return cls(metadata, weights, bias)

    def predict_proba(self, sequence: str) -> Tuple[float, float]:
        """Return ``(P(label 0), P(label 1))`` for *sequence*."""
        vector = kmer_frequencies(sequence, k=self.k, alphabet=self.alphabet)
        logit = float(np.dot(self.weights, vector) + self.bias)
        if logit >= 0.0:
            positive = 1.0 / (1.0 + math.exp(-logit))
        else:
            exp_logit = math.exp(logit)
            positive = exp_logit / (1.0 + exp_logit)
        return 1.0 - positive, positive

    def predict(self, sequence: str) -> Prediction:
        """Classify *sequence*, abstaining when confidence is below threshold."""
        p0, p1 = self.predict_proba(sequence)
        threshold = float(self.metadata.get("abstain_threshold", 0.5))
        if p1 >= p0:
            label, probability = self.labels[1], p1
        else:
            label, probability = self.labels[0], p0
        return Prediction(
            model=self.name,
            label=label,
            probability=probability,
            abstained=probability < threshold,
            scores={self.labels[0]: p0, self.labels[1]: p1},
        )

    def explain(self, sequence: str, top_n: int = 5) -> List[dict]:
        """Return the k-mers that contributed most towards label 1."""
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer")
        vector = kmer_frequencies(sequence, k=self.k, alphabet=self.alphabet)
        contributions = vector * self.weights
        order = np.argsort(contributions)[::-1][:top_n]
        return [
            {"kmer": self._decode(int(index)), "contribution": float(contributions[index])}
            for index in order
        ]

    def _decode(self, index: int) -> str:
        base = len(self.alphabet)
        chars: List[str] = []
        value = index
        for _ in range(self.k):
            chars.append(self.alphabet[value % base])
            value //= base
        return "".join(reversed(chars))


class ModelRegistry:
    """Lazy registry of built-in models shipped under ``biosuite/ml/weights``."""

    def __init__(self, weights_dir: Optional[Path] = None) -> None:
        self._weights_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR
        self._models: Dict[str, KmerLogisticModel] = {}
        self._cards: Optional[Dict[str, dict]] = None

    def _load_cards(self) -> Dict[str, dict]:
        if self._cards is None:
            cards: Dict[str, dict] = {}
            if self._weights_dir.is_dir():
                for path in sorted(self._weights_dir.glob("*.npz")):
                    _, _, metadata = load_model(path)
                    cards[path.stem] = metadata
            self._cards = cards
        return self._cards

    def list_models(self) -> List[dict]:
        """Return a public card (name, version, task, labels, card) per model."""
        cards = self._load_cards()
        return [
            {
                "name": name,
                "version": cards[name]["version"],
                "task": cards[name]["task"],
                "labels": list(cards[name]["labels"]),
                "card": dict(cards[name]["card"]),
            }
            for name in sorted(cards)
        ]

    def get(self, name: str) -> KmerLogisticModel:
        """Return the named model, loading and caching it on first use."""
        if name in self._models:
            return self._models[name]
        cards = self._load_cards()
        if name not in cards:
            raise ModelNotFoundError(f"unknown model {name!r}; available: {sorted(cards)}")
        model = KmerLogisticModel.from_file(self._weights_dir / f"{name}.npz")
        self._models[name] = model
        return model

    def predict(self, model_name: str, sequence: str) -> Prediction:
        """Classify *sequence* with the named model."""
        return self.get(model_name).predict(sequence)


_DEFAULT_REGISTRY: Optional[ModelRegistry] = None


def get_model_registry() -> ModelRegistry:
    """Return the process-wide model registry."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = ModelRegistry()
    return _DEFAULT_REGISTRY
