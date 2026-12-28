"""v7.0.0 QA-005: the theme switch rebuilds behind a themed panel.

``_apply_theme`` used to rebuild all 37 tab frames inline, so the window sat blank
while it happened.  It now shows a themed panel and rebuilds on the next idle
slice; the rebuild leaves that panel alone; the tab and the sequence text survive
the switch; and no button keeps the previous palette.
"""
import pytest

from biosuite.core import utils as core_utils
from biosuite.gui import main_window
from biosuite.gui.themes import THEMES


def other_theme(app):
    return next(key for key in THEMES if key != app.current_theme_key)


@pytest.fixture
def themed(ui, monkeypatch):
    """The session app with its config writer captured and its theme restored."""
    saved_config = dict(core_utils.config)
    written = []
    monkeypatch.setattr(main_window, "save_config", lambda cfg: written.append(dict(cfg)))
    original_key = ui.app.current_theme_key
    yield ui, written
    core_utils.config.clear()
    core_utils.config.update(saved_config)
    if ui.app.current_theme_key != original_key:
        ui.app._apply_theme(original_key)


def test_applying_a_theme_defers_the_rebuild(themed, monkeypatch):
    ui, _written = themed
    app = ui.app
    scheduled = []
    monkeypatch.setattr(app, "after", lambda ms, func=None, *a: scheduled.append((ms, func)))
    rebuilt = []
    monkeypatch.setattr(app, "_rebuild_ui", lambda: rebuilt.append(True))

    app._apply_theme(other_theme(app))

    assert rebuilt == [], "the rebuild ran inline instead of being deferred"
    # customtkinter may queue its own after(1, focus) when the appearance mode
    # changes, so look for the zero-delay rebuild callback instead of assuming it
    # is the first entry in the queue.
    assert (0, app._finish_theme_switch) in scheduled
    assert app._theme_overlay is not None
    assert app._theme_overlay.winfo_exists()


def test_the_scheduled_callback_rebuilds_and_removes_the_overlay(themed, monkeypatch):
    ui, written = themed
    app = ui.app
    monkeypatch.setattr(app, "after", lambda ms, func=None, *a: None)
    before = dict(app.frames)
    target = other_theme(app)

    app._apply_theme(target)
    overlay = app._theme_overlay
    app._finish_theme_switch()

    assert written[-1]['theme'] == target
    assert all(app.frames[key] is not before[key] for key in before), "frames were not rebuilt"
    assert overlay.winfo_exists() == 0
    assert app._theme_overlay is None


def test_the_overlay_uses_the_new_palette(themed, monkeypatch):
    ui, _written = themed
    app = ui.app
    monkeypatch.setattr(app, "after", lambda ms, func=None, *a: None)

    app._apply_theme(other_theme(app))

    assert app._theme_overlay.cget('fg_color') == app.T['sidebar_bg']


def test_the_rebuild_leaves_the_overlay_alive(themed):
    ui, _written = themed
    app = ui.app
    app._show_theme_overlay()
    overlay = app._theme_overlay
    try:
        app._rebuild_ui()
        assert overlay.winfo_exists()
    finally:
        app._hide_theme_overlay()


def test_the_switch_keeps_the_tab_and_the_sequence(themed, monkeypatch):
    ui, _written = themed
    app = ui.app
    monkeypatch.setattr(app, "after", lambda ms, func=None, *a: None)
    app._show_frame('cloning')
    app.seq_text.delete('1.0', 'end')
    app.seq_text.insert('1.0', 'ATCGATCG')

    app._apply_theme(other_theme(app))
    app._finish_theme_switch()

    assert app._current_frame == 'cloning'
    assert app.seq_text.get('1.0', 'end').strip() == 'ATCGATCG'


def _hex_colors(widget, seen=None):
    """Every hex ``fg_color``/``text_color`` in the window, keyed by widget path."""
    seen = {} if seen is None else seen
    for option in ('fg_color', 'text_color', 'hover_color'):
        try:
            value = widget.cget(option)
        except Exception:
            continue
        if isinstance(value, str) and value.startswith('#'):
            seen.setdefault(widget, set()).add(value.upper())
    for child in widget.winfo_children():
        _hex_colors(child, seen)
    return seen


def test_no_button_keeps_the_previous_palette(themed, monkeypatch):
    """Allow the new palette plus the semantic success/danger colours."""
    ui, _written = themed
    app = ui.app
    old = app.current_theme_key
    monkeypatch.setattr(app, "after", lambda ms, func=None, *a: None)

    app._apply_theme(other_theme(app))
    app._finish_theme_switch()

    old_palette = {str(value).upper() for value in THEMES[old].values()
                   if isinstance(value, str) and value.startswith('#')}
    new_palette = {str(value).upper() for value in app.T.values()
                   if isinstance(value, str) and value.startswith('#')}
    # Pure black/white are contrast literals hard-coded in the widget builders
    # (main_window.py:1034, dialogs.py:98), not palette entries: a button that
    # keeps one is not showing a stale theme colour.
    contrast_literals = {'#000000', '#FFFFFF'}
    allowed = new_palette | contrast_literals | {str(app.T[key]).upper()
                             for key in ('success', 'danger') if key in app.T}
    stale = {path: colors - allowed for path, colors in _hex_colors(app).items()
             if (colors & old_palette) - allowed}
    assert stale == {}


def test_hiding_without_an_overlay_is_safe(themed):
    ui, _written = themed
    ui.app._theme_overlay = None
    ui.app._hide_theme_overlay()
    assert ui.app._theme_overlay is None
