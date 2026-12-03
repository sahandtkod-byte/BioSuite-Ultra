"""v7.0.0 QA-008: the Linux sidebar scrolls with the wheel.

X11 delivers wheel motion as ``Button-4``/``Button-5`` on the widget under the
pointer and Tk binds neither, so the sidebar did not scroll.  The toplevel
routes those events to the sidebar canvas and leaves everything else alone.

Direction is asserted through the handler (``num=4`` up, ``num=5`` down) rather
than through ``event_generate``: Tk 9 rewrites a synthesised ``<Button-4>`` to
``num=8`` (and ``<Button-5>`` to ``num=9``), so a generated event pins the
routing, not the direction.  The routing tests generate on a sidebar *button*,
which only a toplevel binding sees; they bind the handler themselves when the
platform did not (the app binds on X11 only), and the fixture puts the toplevel
bindings and the scroll position back afterwards.
"""
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from biosuite.gui import main_window

LINUX = sys.platform.startswith('linux')
WHEEL_SEQUENCES = ('<Button-4>', '<Button-5>')


@pytest.fixture
def sidebar(ui):
    """The session app at the sidebar's top, with bindings restored afterwards."""
    app = ui.app
    canvas = app.sidebar_scroll._parent_canvas
    saved = {sequence: app.bind(sequence) for sequence in WHEEL_SEQUENCES}
    assert canvas.yview()[1] < 1.0, "the sidebar content fits, nothing to scroll"
    canvas.yview_moveto(0)
    app.update()
    assert canvas.yview()[0] == 0.0
    yield app, canvas
    for sequence, script in saved.items():
        app.unbind(sequence)
        if script:
            app.tk.call('bind', app._w, sequence, script)
    canvas.yview_moveto(0)
    app.update()


def _ensure_wheel_binding(app, sequences):
    """Bind the sidebar handler on this toplevel where the platform did not."""
    for sequence in sequences:
        if '_on_sidebar_wheel' not in (app.bind(sequence) or ''):
            app.bind(sequence, app._on_sidebar_wheel, add='+')


def _one_notch(canvas):
    """The window fraction one wheel notch moves the sidebar, to 2% accuracy."""
    canvas.yview_moveto(0.5)
    start = canvas.yview()[0]
    canvas.yview_scroll(1, 'units')
    delta = canvas.yview()[0] - start
    canvas.yview_moveto(0.5)
    assert delta > 0
    return delta


def test_wheel_up_scrolls_the_sidebar_toward_the_top(sidebar):
    app, canvas = sidebar
    step = _one_notch(canvas)
    before = canvas.yview()[0]

    result = app._on_sidebar_wheel(SimpleNamespace(widget=canvas, num=4))

    assert result == 'break'
    assert before - canvas.yview()[0] == pytest.approx(step, rel=0.05)


def test_wheel_down_scrolls_the_sidebar_toward_the_bottom(sidebar):
    app, canvas = sidebar
    step = _one_notch(canvas)
    before = canvas.yview()[0]

    result = app._on_sidebar_wheel(SimpleNamespace(widget=canvas, num=5))

    assert result == 'break'
    assert canvas.yview()[0] - before == pytest.approx(step, rel=0.05)


def test_a_widget_outside_the_sidebar_is_not_consumed(sidebar):
    app, canvas = sidebar
    before = canvas.yview()

    assert app._on_sidebar_wheel(SimpleNamespace(widget=app.seq_text, num=5)) is None
    assert canvas.yview() == before


def test_a_wheel_event_on_a_sidebar_child_scrolls_the_sidebar(sidebar):
    """A child button's bindtags reach the toplevel; a canvas-only bind misses it."""
    app, canvas = sidebar
    step = _one_notch(canvas)
    canvas.yview_moveto(0)
    app.update()
    before = canvas.yview()[0]
    button = next(iter(app.sidebar_buttons.values()))
    _ensure_wheel_binding(app, ('<Button-5>',))

    button.event_generate('<Button-5>', x=5, y=5, when='now')
    app.update()

    assert canvas.yview()[0] - before == pytest.approx(step, rel=0.05)


def test_a_button_4_event_on_a_sidebar_child_reaches_the_canvas(sidebar):
    """Exactly one notch either way: Tk 9 delivers a synthesised Button-4 as num=8."""
    app, canvas = sidebar
    step = _one_notch(canvas)
    canvas.yview_moveto(0.5)
    before = canvas.yview()[0]
    button = next(iter(app.sidebar_buttons.values()))
    _ensure_wheel_binding(app, ('<Button-4>',))

    button.event_generate('<Button-4>', x=5, y=5, when='now')
    app.update()

    assert abs(canvas.yview()[0] - before) == pytest.approx(step, rel=0.05)


def test_a_wheel_event_outside_the_sidebar_moves_nothing(sidebar):
    app, canvas = sidebar
    before = canvas.yview()
    _ensure_wheel_binding(app, ('<Button-5>',))

    app.seq_text.event_generate('<Button-5>', x=5, y=5, when='now')
    app.update()

    assert canvas.yview() == before


def test_the_wheel_is_bound_once_on_the_toplevel(ui):
    app = ui.app
    expected = 1 if LINUX else 0

    for sequence in WHEEL_SEQUENCES:
        script = app.bind(sequence) or ''
        count = script.count('_on_sidebar_wheel')
        assert count == expected, (
            f"{sequence} has {count} sidebar bindings, expected {expected}")


def test_no_mousewheel_second_binding_is_added(ui):
    assert not ui.app.bind('<MouseWheel>')


def test_windows_and_macos_bind_nothing(monkeypatch):
    fake = mock.Mock()
    monkeypatch.setattr(main_window.sys, 'platform', 'win32')
    main_window.BioSuiteApp._bind_sidebar_wheel(fake)
    assert fake.bind.call_count == 0

    monkeypatch.setattr(main_window.sys, 'platform', 'linux')
    main_window.BioSuiteApp._bind_sidebar_wheel(fake)
    assert fake.bind.call_count == 2


def test_no_sidebar_means_no_canvas():
    app = mock.Mock()
    del app.sidebar_scroll
    assert main_window.BioSuiteApp._sidebar_canvas_containing(app, mock.Mock()) is None


def test_a_widget_outside_the_sidebar_has_no_canvas(ui):
    assert ui.app._sidebar_canvas_containing(ui.app.seq_text) is None
