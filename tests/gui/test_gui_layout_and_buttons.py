"""Layout fixes for 7.2: sidebar gap, status bar order, sequence action row, labels.

Structural checks on the widgets the session app builds once: the sidebar search
results frame must stay unpacked until there is something to show, the theme
label must be packed before the expanding status text, the Sequence results card
must not put five buttons in one packed row, and sidebar labels are plain text.
"""
import customtkinter as ctk
import pytest


def _descendants(widget):
    out = []
    for child in widget.winfo_children():
        out.append(child)
        out.extend(_descendants(child))
    return out


def test_the_sidebar_has_no_empty_search_gap(gui_app):
    app = gui_app
    assert app._search_results.winfo_manager() == '', "empty results frame is packed"

    app.sidebar_search.insert(0, "seq")
    try:
        app._on_module_search()
        assert app._search_results.winfo_manager() == "pack"
        assert app._search_result_buttons
    finally:
        app.sidebar_search.delete(0, "end")
        app._on_module_search()

    assert app._search_results.winfo_manager() == "", "gap returns after clearing search"
    assert app._search_result_buttons == []


def test_a_query_with_no_matches_keeps_the_results_frame_hidden(gui_app):
    app = gui_app
    app.sidebar_search.insert(0, "zzzzqqqqxxxx")
    try:
        app._on_module_search()
        assert app._search_results.winfo_manager() == ""
        assert app._search_result_buttons == []
    finally:
        app.sidebar_search.delete(0, "end")
        app._on_module_search()


def test_the_theme_label_is_packed_before_the_expanding_status_text(gui_app):
    app = gui_app
    slaves = app.status_container.pack_slaves()
    assert slaves.index(app.status_right) < slaves.index(app.status_bar)
    # The strip itself must be packed before the expanding content frame, or it
    # only gets its 200px default width and the labels collide at the left.
    main_slaves = app.pack_slaves()
    assert main_slaves.index(app.status_container) < main_slaves.index(app.content)


def test_all_sequence_result_buttons_fit_on_two_rows(gui_app):
    app = gui_app
    seq_frame = app.frames["sequence"]
    buttons = {w.cget("text"): w for w in _descendants(seq_frame)
               if isinstance(w, ctk.CTkButton)}
    for label in ("GC%", "Rev Comp", "Translate", "Stats", "Copy"):
        assert label in buttons, f"{label} missing from the Sequence tab"
    analysis_rows = {buttons[label].master
                     for label in ("GC%", "Rev Comp", "Translate", "Stats")}
    assert len(analysis_rows) == 1
    assert buttons["Copy"].master not in analysis_rows, "Copy is clipped next to the four buttons"


def test_sidebar_labels_and_titles_are_plain_text(gui_app):
    app = gui_app
    for key, button in app.sidebar_buttons.items():
        text = button.cget("text").strip()
        assert text, key
        assert all(ord(ch) < 128 for ch in text), f"{key} label still carries an icon: {text!r}"
    app._show_frame("plots")
    assert app.title().strip() == "BioSuite Ultra  ·  Plots Gallery"


def test_action_button_variants_style_themselves(gui_app):
    app = gui_app
    parent = app.frames["plots"]
    buttons = {
        "primary": app._action_button(parent, "P", lambda: None),
        "secondary": app._action_button(parent, "S", lambda: None, "secondary"),
        "ghost": app._action_button(parent, "G", lambda: None, "ghost"),
        "danger": app._action_button(parent, "D", lambda: None, "danger"),
        "success": app._action_button(parent, "K", lambda: None, "success"),
    }
    try:
        assert buttons["primary"].cget("fg_color") == app.T["accent"]
        assert buttons["primary"].cget("text_color") == app.T["on_accent"]
        assert buttons["secondary"].cget("fg_color") == app.T["card"]
        assert buttons["secondary"].cget("border_width") == 1
        assert buttons["secondary"].cget("border_color") == app.T["border_light"]
        assert buttons["ghost"].cget("fg_color") == "transparent"
        assert buttons["ghost"].cget("text_color") == app.T["text_dim"]
        assert buttons["danger"].cget("fg_color") == app.T["danger"]
        assert buttons["danger"].cget("text_color") == app.T["on_danger"]
        assert buttons["success"].cget("fg_color") == app.T["success"]
        assert buttons["success"].cget("text_color") == app.T["on_accent"]
    finally:
        for button in buttons.values():
            button.destroy()


def test_an_unknown_button_variant_is_refused(gui_app):
    with pytest.raises(ValueError, match="unknown variant"):
        gui_app._action_button(gui_app.frames["plots"], "x", lambda: None, "bogus")


def test_the_focus_ring_callbacks_work_with_and_without_an_event(gui_app):
    app = gui_app
    entry = app._input_entry(app.frames["plots"], "Focus ring probe")
    try:
        assert entry.cget("border_color") == app.T["border"]
        paint_focus = app._focus_ring(entry, app.T["border_focus"])
        paint_rest = app._focus_ring(entry, app.T["border"])

        paint_focus()  # invoked without the event object
        assert entry.cget("border_color") == app.T["border_focus"]

        paint_rest()
        assert entry.cget("border_color") == app.T["border"]
    finally:
        entry.destroy()
