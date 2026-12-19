"""One export path for matplotlib and Plotly figures: ``save_figure``.

Before v7.2 an ``interactive=True`` figure could only be written as HTML, the
matplotlib ``output_html=`` path turned ``report.pdf`` into ``report.pdf.png``,
and the GUI save dialog had no TIFF option.  ``save_figure(fig, path, dpi=...,
fmt=...)`` now infers the format from the extension for both back ends and
names the optional ``[export]`` extra when Plotly's static engine is missing.
"""
import sys
import types

import matplotlib
matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pytest

from biosuite.plotting import plot_api as pa


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def mpl_fig():
    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    ax.plot([0.0, 1.0], [0.0, 1.0])
    return fig


@pytest.fixture
def plotly_fig():
    pytest.importorskip("plotly.graph_objects")
    return pa.volcano([2.0, -2.5, 1.5], [0.001, 0.4, 0.02], interactive=True)


def _fake_kaleido(monkeypatch):
    """Make ``import kaleido`` succeed without installing the package."""
    monkeypatch.setitem(sys.modules, "kaleido", types.ModuleType("kaleido"))


# ── matplotlib figures ───────────────────────────────────────────────────────

@pytest.mark.parametrize("ext", ["png", "pdf", "svg", "tiff", "tif"])
def test_matplotlib_figure_is_written_in_the_format_of_the_extension(tmp_path, mpl_fig, ext):
    target = tmp_path / f"figure.{ext}"

    assert pa.save_figure(mpl_fig, str(target)) == str(target)

    data = target.read_bytes()
    assert len(data) > 500
    if ext == "png":
        assert data[:4] == b"\x89PNG"
    elif ext == "pdf":
        assert data[:5] == b"%PDF-"
    elif ext == "svg":
        assert data[:5] == b"<?xml"
    else:
        assert data[:4] in (b"II*\x00", b"MM\x00*"), "TIFF magic"


def test_fmt_overrides_the_extension(tmp_path, mpl_fig):
    target = tmp_path / "figure.out"

    pa.save_figure(mpl_fig, str(target), fmt="pdf")

    assert target.read_bytes()[:5] == b"%PDF-"


def test_fmt_accepts_the_short_tif_and_leading_dot_spellings(tmp_path, mpl_fig):
    short = tmp_path / "short.tif"
    dotted = tmp_path / "dotted.tiff"

    pa.save_figure(mpl_fig, str(short), fmt="tif")
    pa.save_figure(mpl_fig, str(dotted), fmt=".tiff")

    assert short.read_bytes()[:4] in (b"II*\x00", b"MM\x00*")
    assert dotted.read_bytes()[:4] in (b"II*\x00", b"MM\x00*")


def test_dpi_controls_the_raster_size(tmp_path, mpl_fig):
    low = tmp_path / "low.png"
    high = tmp_path / "high.png"

    pa.save_figure(mpl_fig, str(low), dpi=50)
    pa.save_figure(mpl_fig, str(high), dpi=150)

    assert mpimg.imread(str(high)).shape[0] > mpimg.imread(str(low)).shape[0]


def test_default_dpi_is_150(tmp_path, mpl_fig):
    default = tmp_path / "default.png"
    explicit = tmp_path / "explicit.png"

    pa.save_figure(mpl_fig, str(default))
    pa.save_figure(mpl_fig, str(explicit), dpi=150)

    assert mpimg.imread(str(default)).shape == mpimg.imread(str(explicit)).shape


def test_a_path_without_an_extension_is_refused(tmp_path, mpl_fig):
    with pytest.raises(ValueError, match="no extension"):
        pa.save_figure(mpl_fig, str(tmp_path / "figure"))


def test_an_unknown_format_is_refused(tmp_path, mpl_fig):
    with pytest.raises(ValueError, match="does not write"):
        pa.save_figure(mpl_fig, str(tmp_path / "figure.bmp"))


def test_matplotlib_cannot_write_html(tmp_path, mpl_fig):
    with pytest.raises(ValueError, match="HTML"):
        pa.save_figure(mpl_fig, str(tmp_path / "figure.html"))


def test_something_that_is_not_a_figure_is_refused(tmp_path):
    with pytest.raises(TypeError, match="matplotlib Figure"):
        pa.save_figure(object(), str(tmp_path / "figure.png"))


# ── Plotly figures ───────────────────────────────────────────────────────────

def test_plotly_figure_writes_html_for_an_html_path(tmp_path, plotly_fig):
    target = tmp_path / "interactive.html"

    assert pa.save_figure(plotly_fig, str(target)) == str(target)

    text = target.read_text(encoding="utf-8").lower()
    assert "<html" in text and "plotly" in text


def test_plotly_figure_writes_html_for_the_htm_alias(tmp_path, plotly_fig):
    target = tmp_path / "interactive.htm"

    pa.save_figure(plotly_fig, str(target), fmt="htm")

    assert "<html" in target.read_text(encoding="utf-8").lower()


@pytest.mark.parametrize("ext,fmt", [("png", "png"), ("pdf", "pdf"), ("svg", "svg"),
                                     ("tif", "tiff")])
def test_plotly_static_export_goes_through_write_image(tmp_path, monkeypatch,
                                                       plotly_fig, ext, fmt):
    _fake_kaleido(monkeypatch)
    calls = []

    def record(self, path, **kwargs):
        calls.append((str(path), kwargs))

    monkeypatch.setattr(type(plotly_fig), "write_image", record)
    target = tmp_path / f"interactive.{ext}"

    assert pa.save_figure(plotly_fig, str(target), dpi=192) == str(target)
    assert calls == [(str(target), {"format": fmt, "scale": 2.0})]


def test_plotly_static_export_without_dpi_passes_no_scale(tmp_path, monkeypatch, plotly_fig):
    _fake_kaleido(monkeypatch)
    calls = []
    monkeypatch.setattr(type(plotly_fig), "write_image",
                        lambda self, path, **kwargs: calls.append(kwargs))

    pa.save_figure(plotly_fig, str(tmp_path / "interactive.png"))

    assert calls == [{"format": "png"}]


def test_plotly_static_export_without_kaleido_names_the_extra(tmp_path, monkeypatch,
                                                              plotly_fig):
    monkeypatch.setitem(sys.modules, "kaleido", None)
    target = tmp_path / "interactive.png"

    with pytest.raises(RuntimeError) as excinfo:
        pa.save_figure(plotly_fig, str(target))

    message = str(excinfo.value)
    assert "kaleido" in message
    assert "biosuite-ultra[export]" in message
    assert ".html" in message, "the error should point at the HTML alternative"
    assert list(tmp_path.iterdir()) == []


# ── the plot functions' output_html= argument ────────────────────────────────

def test_a_matplotlib_plot_with_a_pdf_output_html_writes_a_pdf(tmp_path):
    target = tmp_path / "volcano.pdf"

    pa.volcano([2.0, -2.5], [0.001, 0.4], output_html=str(target))

    assert sorted(p.name for p in tmp_path.iterdir()) == ["volcano.pdf"]
    assert target.read_bytes()[:5] == b"%PDF-"


def test_an_interactive_plot_with_a_svg_output_html_uses_static_export(tmp_path, monkeypatch):
    go = pytest.importorskip("plotly.graph_objects")
    _fake_kaleido(monkeypatch)
    calls = []
    monkeypatch.setattr(go.Figure, "write_image",
                        lambda self, path, **kwargs: calls.append((str(path), kwargs)))
    target = tmp_path / "volcano.svg"

    pa.volcano([2.0, -2.5], [0.001, 0.4], interactive=True, output_html=str(target))

    assert calls == [(str(target), {"format": "svg"})]
