"""Palette-aware Plotly figures for offline ML predictions.

The desktop GUI passes its active theme palette (``BioSuiteApp.T``) so the
chart matches the rest of BioSuite Ultra in dark and light themes: the
predicted class uses the accent colour, the other class uses the border
colour, and the paper/plot background follows the card surface.  The chart is
written by the existing ``_show_interactive_plot`` bridge (standalone HTML
opened in the browser), so it behaves like every other interactive plot.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

__all__ = ["prediction_probability_figure"]

_DEFAULT_THEME = {
    "card": "#151a21", "text": "#e6ebf1", "text_dim": "#a8b3c0",
    "accent": "#14b8a6", "border_light": "#34404d", "border": "#262e39",
}


def _theme_value(theme: Optional[Mapping[str, str]], key: str) -> str:
    value = None if theme is None else theme.get(key)
    return value or _DEFAULT_THEME[key]


def prediction_probability_figure(prediction: Mapping[str, Any],
                                  theme: Optional[Mapping[str, str]] = None):
    """Build a Plotly bar chart of the class probabilities in *prediction*.

    *prediction* is the dictionary returned by ``plugin.ml.predict_sequence``
    (``model``, ``label``, ``probability``, ``abstained``, ``scores``).
    Raises ``ValueError`` when there are no class scores to plot.
    """
    import plotly.graph_objects as go

    scores = prediction.get("scores") if isinstance(prediction, Mapping) else None
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("prediction has no class scores to plot")
    labels = list(scores)
    values = [float(scores[label]) for label in labels]
    predicted = str(prediction.get("label", ""))
    model = str(prediction.get("model", "model"))
    probability = float(prediction.get("probability", max(values)))
    abstained = bool(prediction.get("abstained", False))

    accent = _theme_value(theme, "accent")
    muted = _theme_value(theme, "border_light")
    background = _theme_value(theme, "card")
    text = _theme_value(theme, "text")
    grid = _theme_value(theme, "border")
    dim = _theme_value(theme, "text_dim")

    colors = [accent if label == predicted else muted for label in labels]
    title = f"{model}: {predicted} ({probability:.1%})"
    if abstained:
        title += " - abstained"
    figure = go.Figure(go.Bar(
        x=labels, y=values, marker_color=colors,
        text=[f"{value:.1%}" for value in values], textposition="outside",
        textfont={"color": text},
        hovertemplate="%{x}: %{y:.4f}<extra></extra>",
    ))
    figure.update_layout(
        title={"text": title, "font": {"color": text, "size": 16}},
        xaxis={"title": "Class", "color": dim, "gridcolor": grid, "linecolor": grid},
        yaxis={"title": "Probability", "range": [0, 1.15], "color": dim,
               "gridcolor": grid},
        paper_bgcolor=background, plot_bgcolor=background,
        font={"color": text, "family": "Segoe UI, Arial, sans-serif"},
        margin={"l": 60, "r": 30, "t": 70, "b": 50},
        showlegend=False, bargap=0.45,
        template=None,
    )
    return figure
