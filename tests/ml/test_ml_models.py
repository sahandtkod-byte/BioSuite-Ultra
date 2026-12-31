"""Tests for the built-in k-mer models and the model registry."""
from __future__ import annotations

import json

import numpy as np
import pytest

from biosuite.ml import (
    MAX_MODEL_BYTES,
    WEIGHTS_DIR,
    KmerLogisticModel,
    ModelFormatError,
    ModelNotFoundError,
    ModelRegistry,
    get_model_registry,
    save_model,
)

PROMOTER_SEQUENCE = "TGGTGTTAACCTTACTATACTGGGCGGCCGGGGTTTGGCTATAAAGAACAAGTCTTTGCGCCCATAAATGTAGCCAGTGA"
BACKGROUND_SEQUENCE = "CGTGTTACACAGATGCCGCAAGGTAAGGTAGTTCCCAGGGTGTATGCGATGATCAGAGTATGCAAACTGAGCTTTGAGCT"
HYDROPHOBIC_PEPTIDE = "AVLIFWMAVLIFWMAVLIFWMAVLIFWMAVLIFWMAAVV"
POLAR_PEPTIDE = "DEQKRHDEQKRHDEQKRHDEQKRHDEQKRHDEQKRHDEQK"


def _metadata(name="toy", k=2, alphabet="ACGT", labels=None, threshold=0.5):
    data = {
        "name": name,
        "version": "0.1.0",
        "task": "sequence_classification",
        "features": {"k": k, "alphabet": alphabet},
        "labels": labels or ["negative", "positive"],
        "abstain_threshold": threshold,
        "card": {
            "training_data": "unit-test fixture",
            "metrics": {"accuracy": 1.0},
            "limitations": "fixture model",
            "license": "MIT",
        },
    }
    return data


def test_builtin_weights_exist_and_stay_under_the_size_budget():
    files = sorted(WEIGHTS_DIR.glob("*.npz"))
    assert [path.name for path in files] == [
        "dna_promoter_kmer.npz", "protein_hydrophobicity_kmer.npz"]
    for path in files:
        assert 0 < path.stat().st_size < MAX_MODEL_BYTES
        assert path.stat().st_size < 100_000  # well below the 1 MB ceiling


def test_registry_lists_builtin_models_with_complete_cards():
    registry = ModelRegistry()
    models = registry.list_models()
    assert [model["name"] for model in models] == [
        "dna_promoter_kmer", "protein_hydrophobicity_kmer"]
    for model in models:
        assert model["version"] == "0.1.0"
        assert model["task"].endswith("_demo")
        assert len(model["labels"]) == 2
        assert set(model["card"]) == {"training_data", "metrics", "limitations", "license"}
        assert 0.0 <= model["card"]["metrics"]["accuracy"] <= 1.0
        assert 0.0 <= model["card"]["metrics"]["roc_auc"] <= 1.0
        assert "synthetic" in model["card"]["training_data"]


def test_registry_get_caches_models_and_rejects_unknown_names():
    registry = ModelRegistry()
    first = registry.get("dna_promoter_kmer")
    second = registry.get("dna_promoter_kmer")
    assert first is second
    with pytest.raises(ModelNotFoundError, match="unknown model"):
        registry.get("no_such_model")


def test_registry_handles_missing_and_custom_weight_directories(tmp_path):
    empty = ModelRegistry(weights_dir=tmp_path / "does_not_exist")
    assert empty.list_models() == []
    with pytest.raises(ModelNotFoundError, match=r"available: \[\]"):
        empty.get("anything")

    custom = tmp_path / "weights"
    save_model(custom / "toy.npz", np.ones(16, dtype=np.float32), 0.0, _metadata())
    registry = ModelRegistry(weights_dir=custom)
    assert [model["name"] for model in registry.list_models()] == ["toy"]
    assert registry.get("toy").name == "toy"


def test_registry_predict_delegates_to_the_named_model():
    registry = ModelRegistry()
    prediction = registry.predict("dna_promoter_kmer", PROMOTER_SEQUENCE)
    assert prediction.label == "promoter_like"


def test_builtin_dna_model_classifies_promoter_and_background_sequences():
    model = ModelRegistry().get("dna_promoter_kmer")
    promoter = model.predict(PROMOTER_SEQUENCE)
    assert promoter.label == "promoter_like"
    assert promoter.abstained is False
    assert promoter.probability == pytest.approx(promoter.scores["promoter_like"])
    assert promoter.scores["background"] + promoter.scores["promoter_like"] == pytest.approx(1.0)
    assert promoter.to_dict() == {
        "model": "dna_promoter_kmer", "label": "promoter_like",
        "probability": promoter.probability, "abstained": False,
        "scores": dict(promoter.scores),
    }

    background = model.predict(BACKGROUND_SEQUENCE)
    assert background.label == "background"
    assert background.probability == pytest.approx(background.scores["background"])


def test_builtin_protein_model_classifies_hydrophobic_and_polar_peptides():
    model = ModelRegistry().get("protein_hydrophobicity_kmer")
    assert model.predict(HYDROPHOBIC_PEPTIDE).label == "transmembrane_like"
    assert model.predict(POLAR_PEPTIDE).label == "soluble_like"


def _sign_weights():
    weights = np.zeros(16, dtype=np.float32)
    weights[0] = 2.0    # k-mer AA
    weights[5] = -2.0   # k-mer CC (index 1*4 + 1)
    return weights


def test_predict_proba_covers_both_logit_signs():
    model = KmerLogisticModel(_metadata(), _sign_weights(), 0.0)
    positive_p0, positive_p1 = model.predict_proba("AA")
    assert positive_p1 > 0.5 > positive_p0
    negative_p0, negative_p1 = model.predict_proba("CC")
    assert negative_p0 > 0.5 > negative_p1
    assert positive_p0 + positive_p1 == pytest.approx(1.0)
    assert negative_p0 + negative_p1 == pytest.approx(1.0)


def test_predict_abstains_when_confidence_is_below_threshold():
    weights = _sign_weights()
    confident = KmerLogisticModel(_metadata(threshold=0.5), weights, 0.0).predict("AA")
    assert confident.abstained is False

    unsure = KmerLogisticModel(_metadata(threshold=0.99), weights, 0.0).predict("AA")
    assert unsure.label == "positive"
    assert unsure.abstained is True

    always_ok = KmerLogisticModel(_metadata(threshold=0.0), weights, 0.0).predict("AA")
    assert always_ok.abstained is False


def test_predict_uses_default_threshold_when_metadata_omits_it():
    metadata = _metadata()
    metadata.pop("abstain_threshold")
    model = KmerLogisticModel(metadata, _sign_weights(), 0.0)
    assert model.predict("AA").abstained is False


def test_explain_returns_top_contributing_kmers_for_label_one():
    model = ModelRegistry().get("dna_promoter_kmer")
    top = model.explain(PROMOTER_SEQUENCE, top_n=3)
    assert len(top) == 3
    assert top[0]["kmer"] in {"TATA", "TAAA", "ATAA"}
    contributions = [entry["contribution"] for entry in top]
    assert contributions == sorted(contributions, reverse=True)

    protein = ModelRegistry().get("protein_hydrophobicity_kmer")
    peptide_top = protein.explain(HYDROPHOBIC_PEPTIDE, top_n=2)
    assert all(len(entry["kmer"]) == 2 for entry in peptide_top)
    assert all(ch in "ACDEFGHIKLMNPQRSTVWY" for entry in peptide_top for ch in entry["kmer"])


@pytest.mark.parametrize("top_n", [0, -1, True, "3"])
def test_explain_rejects_invalid_top_n(top_n):
    model = ModelRegistry().get("dna_promoter_kmer")
    with pytest.raises(ValueError, match="top_n must be a positive integer"):
        model.explain(PROMOTER_SEQUENCE, top_n=top_n)


def test_from_file_rejects_weights_that_do_not_match_the_declared_features(tmp_path):
    path = tmp_path / "mismatch.npz"
    save_model(path, np.ones(10, dtype=np.float32), 0.0, _metadata(k=2, alphabet="ACGT"))
    with pytest.raises(ModelFormatError, match="weight length 10 does not match"):
        KmerLogisticModel.from_file(path)


def test_default_model_registry_is_a_singleton():
    first = get_model_registry()
    assert first is get_model_registry()
    assert [model["name"] for model in first.list_models()] == [
        "dna_promoter_kmer", "protein_hydrophobicity_kmer"]
    assert json.dumps(first.list_models())
