"""Build the shipped offline ML models from public, real biological datasets.

The built-in model weights under ``biosuite/ml/weights`` are reproducible from
this script.  It reads the UCI "Primate splice-junction gene sequences" data
file (``splice.data``), keeps the clean exon-intron (EI, donor) and intron-exon
(IE, acceptor) junctions, evaluates a k-mer logistic model with stratified
k-fold cross-validation and refits on every sequence for the shipped weights.

Usage::

    python scripts/train_builtin_models.py --splice-data splice.data \
        --output biosuite/ml/weights/primate_splice_site_kmer.npz

The data file is not vendored in the repository; download it from the UCI
Machine Learning Repository (see ``SOURCE_URL`` below).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biosuite.ml.format import model_size_bytes, save_model  # noqa: E402

SOURCE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "molecular-biology/splice-junction-gene-sequences/splice.data"
)
DATASET_TITLE = "Primate splice-junction gene sequences (DNA), UCI ML Repository"
CITATION = (
    "Towell, G., Noordewier, M. & Shavlik, J. (1991). Training Knowledge-Based "
    "Neural Networks to Recognize Genes in DNA Sequences. Advances in Neural "
    "Information Processing Systems 3 (GenBank 64.1 sequences)."
)
MODEL_NAME = "primate_splice_site_kmer"
MODEL_VERSION = "1.0.0"
K = 5
ALPHABET = "ACGT"
C = 50.0
CV_FOLDS = 5
SEED = 42


def parse_splice(path: Path) -> Tuple[List[str], List[str], dict]:
    """Return ``(sequences, labels, summary)`` for the EI/IE splice junctions.

    Rows are ``label, name, sequence``.  Only EI (donor) and IE (acceptor)
    junctions made of unambiguous A/C/G/T bases are kept; non-splice (N) rows
    and sequences with ambiguous bases are excluded and counted.
    """
    sequences: List[str] = []
    labels: List[str] = []
    summary = {"rows": 0, "excluded_non_splice": 0, "excluded_ambiguous": 0,
               "excluded_malformed": 0}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        summary["rows"] += 1
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            summary["excluded_malformed"] += 1
            continue
        label, _name, sequence = parts
        sequence = sequence.lower()
        if label not in ("EI", "IE"):
            summary["excluded_non_splice"] += 1
            continue
        if not sequence or set(sequence) - set("acgt"):
            summary["excluded_ambiguous"] += 1
            continue
        sequences.append(sequence.upper())
        labels.append("donor" if label == "EI" else "acceptor")
    return sequences, labels, summary


def cross_validated_metrics(sequences: List[str], labels: List[str]) -> dict:
    """Stratified k-fold accuracy and ROC-AUC for the shipped hyper-parameters."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    from biosuite.ml.features import kmer_matrix

    X = kmer_matrix(sequences, k=K, alphabet=ALPHABET)
    y = [1 if label == "donor" else 0 for label in labels]
    fold_accuracy: List[float] = []
    probabilities = [0.0] * len(y)
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    for train_index, test_index in folds.split(X, y):
        model = LogisticRegression(C=C, max_iter=3000, random_state=SEED)
        model.fit(X[train_index], [y[i] for i in train_index])
        fold_probabilities = model.predict_proba(X[test_index])[:, 1]
        for position, index in enumerate(test_index):
            probabilities[index] = float(fold_probabilities[position])
        fold_accuracy.append(float(accuracy_score(
            [y[i] for i in test_index], fold_probabilities >= 0.5)))
    mean_accuracy = sum(fold_accuracy) / len(fold_accuracy)
    variance = sum((value - mean_accuracy) ** 2 for value in fold_accuracy) / len(fold_accuracy)
    return {
        "accuracy": round(mean_accuracy, 4),
        "roc_auc": round(float(roc_auc_score(y, probabilities)), 4),
        "accuracy_std": round(variance ** 0.5, 4),
        "cv_folds": CV_FOLDS,
        "cv_seed": SEED,
        "n_total": len(y),
        "n_donor": sum(y),
        "n_acceptor": len(y) - sum(y),
    }


def build(splice_data: Path, output: Path) -> dict:
    """Train the splice-site model and write it to *output*; returns its metadata."""
    sequences, labels, summary = parse_splice(splice_data)
    if len(sequences) < 100:
        raise SystemExit(
            f"expected at least 100 clean EI/IE junctions in {splice_data}, found {len(sequences)}")
    metrics = cross_validated_metrics(sequences, labels)
    source_sha256 = hashlib.sha256(splice_data.read_bytes()).hexdigest()

    # Refit the shipped weights on every sequence after the cross-validated
    # evaluation, using the same feature extractor and logistic model.
    from sklearn.linear_model import LogisticRegression

    from biosuite.ml.features import kmer_matrix

    X = kmer_matrix(sequences, k=K, alphabet=ALPHABET)
    y = [1 if label == "donor" else 0 for label in labels]
    final_model = LogisticRegression(C=C, max_iter=3000, random_state=SEED)
    final_model.fit(X, y)
    weights = final_model.coef_[0].astype("float32")
    bias = float(final_model.intercept_[0])
    metadata = {
        "name": MODEL_NAME,
        "version": MODEL_VERSION,
        "task": "splice_site_classification",
        "features": {"k": K, "alphabet": ALPHABET},
        "labels": ["acceptor", "donor"],
    }
    metadata["abstain_threshold"] = 0.5
    metadata["card"] = {
        "training_data": (
            "UCI Machine Learning Repository 'Primate splice-junction gene sequences' "
            f"(GenBank 64.1): {metrics['n_total']} clean 60-nt exon-intron (EI, donor) "
            f"and intron-exon (IE, acceptor) junctions ({metrics['n_donor']} donor, "
            f"{metrics['n_acceptor']} acceptor). Excluded: {summary['excluded_non_splice']} "
            f"non-splice (N) rows, {summary['excluded_ambiguous']} sequences with ambiguous "
            "bases. Source file SHA-256: " + source_sha256),
        "metrics": metrics,
        "evaluation": (
            f"Stratified {CV_FOLDS}-fold cross-validation (shuffled, seed {SEED}) on all "
            f"{metrics['n_total']} sequences; the shipped weights were refit on all "
            "sequences after evaluation."),
        "limitations": (
            "Linear k-mer frequency model (k=6) on 60-nt junctions: it ignores position-"
            "specific and long-range context, was trained only on primate GenBank 64.1 "
            "donor/acceptor junctions (not on non-splice sequences or other species), and "
            "is a lightweight teaching/baseline model, not a clinical splice-site caller."),
        "license": (
            "Model weights: MIT. Training data: UCI Machine Learning Repository public "
            "research dataset (cite Towell, Noordewier & Shavlik 1991)."),
        "source_url": SOURCE_URL,
        "dataset_title": DATASET_TITLE,
        "citation": CITATION,
        "preprocessing": (
            "Lower-cased sequences over A/C/G/T only; labels mapped EI -> donor, "
            "IE -> acceptor; k-mer frequencies (4^5 = 1,024 features) with L2 logistic "
            f"regression (C={C})."),
        "hyperparameters": {"k": K, "alphabet": ALPHABET, "C": C, "seed": SEED},
    }
    save_model(output, weights, bias, metadata)
    return metadata


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splice-data", required=True, type=Path,
                        help="path to the UCI splice.data file")
    parser.add_argument("--output", type=Path,
                        default=REPO_ROOT / "biosuite" / "ml" / "weights" /
                        f"{MODEL_NAME}.npz")
    args = parser.parse_args(argv)
    metadata = build(args.splice_data, args.output)
    print(json.dumps({
        "model": metadata["name"],
        "output": str(args.output),
        "size_bytes": model_size_bytes(args.output),
        "metrics": metadata["card"]["metrics"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
