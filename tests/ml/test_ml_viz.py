"""Palette-aware Plotly figure for ML prediction results."""
from __future__ import annotations

import pytest

from biosuite.gui.themes import THEMES
from biosuite.ml.viz import prediction_probability_figure


def _prediction(label="donor", probability=0.99, abstained=False):
    return {
        "model": "primate_splice_site_kmer",
        "label": label,
        "probability": probability,
        "abstained": abstained,
        "scores": {"acceptor": 1.0 - probability, "donor": probability},
    }


def test_figure_uses_the_active_theme_palette_for_dark_and_light():
    for theme_name in ("dark", "light"):
        theme = THEMES[theme_name]
        figure = prediction_probability_figure(_prediction(), theme)
        assert figure.layout.paper_bgcolor == theme["card"]
        assert figure.layout.plot_bgcolor == theme["card"]
        assert figure.layout.title.font.color == theme["text"]
        bar = figure.data[0]
        assert list(bar.x) == ["acceptor", "donor"]
        assert list(bar.y) == pytest.approx([0.01, 0.99])
        assert list(bar.marker.color) == [theme["border_light"], theme["accent"]]
        assert bar.textposition == "outside"
        assert figure.layout.yaxis.range == (0, 1.15)


def test_figure_falls_back_to_the_dark_palette_without_a_theme():
    for theme in (None, {}, {"accent": None}):
        figure = prediction_probability_figure(_prediction(), theme)
        assert figure.layout.paper_bgcolor == "#151a21"
        assert figure.data[0].marker.color == ("#34404d", "#14b8a6")


def test_figure_marks_abstained_predictions_and_defaults_probability():
    prediction = _prediction(label="acceptor", probability=0.6, abstained=True)
    prediction.pop("probability")
    figure = prediction_probability_figure(prediction)
    assert "abstained" in figure.layout.title.text
    assert "acceptor" in figure.layout.title.text
    assert figure.data[0].marker.color[0] == "#14b8a6"

    minimal = {"scores": {"acceptor": 0.4, "donor": 0.6}}
    title = prediction_probability_figure(minimal).layout.title.text
    assert title.startswith("model:")
    assert "60.0%" in title


@pytest.mark.parametrize("prediction", [
    None,
    [],
    {},
    {"scores": None},
    {"scores": {}},
    {"scores": []},
])
def test_figure_rejects_predictions_without_scores(prediction):
    with pytest.raises(ValueError, match="no class scores to plot"):
        prediction_probability_figure(prediction)
