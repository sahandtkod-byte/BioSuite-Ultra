"""The four palettes and the plot catalogue agree on their shape.

Every theme is read through the same keys, so a missing colour in one palette is
a KeyError at the moment the user switches to it — on the user's machine, not in
the theme dictionary.  The catalogue's ids become the gallery's dispatch keys, so
a duplicate would silently replace one plot with another.

The contrast test recomputes the WCAG ratio for every text token and its paired
foreground token: v7.1 shipped muted text between 2.34:1 and 2.84:1, and the
reworked palettes are meant to stay at or above AA (4.5:1).
"""
import re

from biosuite.gui.themes import DEFAULT_THEME, PLOT_CATEGORIES, THEMES

#: Keys the app reads from ``self.T``; a palette without them cannot be applied.
REQUIRED_KEYS = {
    'name', 'ctk_mode', 'bg', 'bg_secondary', 'card', 'card_hover',
    'accent', 'accent_dim', 'accent_glow', 'on_accent', 'text', 'text_dim',
    'text_muted', 'border', 'border_light', 'border_focus',
    'sidebar_bg', 'sidebar_text', 'sidebar_hover', 'sidebar_active',
    'sidebar_active_text', 'danger', 'danger_dim', 'on_danger',
    'success', 'success_dim', 'warning', 'info', 'input_bg',
    'scrollbar', 'header_accent', 'overlay', 'dialog_bg', 'dialog_border',
}

#: (foreground, background) token pairs that must stay readable (WCAG AA).
TEXT_PAIRS = [
    ('text', 'bg'), ('text', 'card'), ('text', 'sidebar_bg'),
    ('text_dim', 'bg'), ('text_dim', 'card'),
    ('text_muted', 'bg'), ('text_muted', 'card'), ('text_muted', 'sidebar_bg'),
    ('sidebar_text', 'sidebar_bg'),
    ('sidebar_active_text', 'sidebar_active'),
    ('on_accent', 'accent'), ('on_accent', 'accent_dim'),
    ('on_accent', 'success'), ('on_accent', 'success_dim'),
    ('on_danger', 'danger'), ('on_danger', 'danger_dim'),
    ('danger', 'card'), ('success', 'card'),
    ('warning', 'card'), ('info', 'card'),
]


def _luminance(colour):
    channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
              for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(foreground, background):
    lighter, darker = sorted((_luminance(foreground), _luminance(background)),
                             reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_every_theme_defines_the_same_palette_keys():
    key_sets = {name: set(theme) for name, theme in THEMES.items()}

    assert len(key_sets) == 4
    assert len({frozenset(keys) for keys in key_sets.values()}) == 1, key_sets
    assert REQUIRED_KEYS <= next(iter(key_sets.values()))


def test_the_default_theme_is_one_of_the_palettes():
    assert DEFAULT_THEME in THEMES
    assert THEMES[DEFAULT_THEME]['ctk_mode'] == 'dark'


def test_every_text_token_meets_wcag_aa_on_its_surface():
    for theme_name, theme in THEMES.items():
        for foreground, background in TEXT_PAIRS:
            ratio = _contrast(theme[foreground], theme[background])
            assert ratio >= 4.5, (
                f"{theme_name}: {foreground} on {background} is "
                f"{ratio:.2f}:1, below WCAG AA (4.5:1)")


def test_every_colour_is_a_hex_triplet():
    for theme_name, theme in THEMES.items():
        for key, value in theme.items():
            if key in ('name', 'ctk_mode'):
                continue
            assert re.fullmatch(r'#[0-9a-fA-F]{6}', value), (
                f"{theme_name}.{key} is not a #rrggbb colour: {value!r}")


def test_every_theme_declares_a_mode_and_a_display_name():
    for theme_name, theme in THEMES.items():
        assert theme['ctk_mode'] in ('dark', 'light'), theme_name
        assert isinstance(theme['name'], str) and theme['name'].strip(), theme_name


def test_the_plot_catalogue_has_nine_categories_and_forty_plot_types():
    entries = [entry for category in PLOT_CATEGORIES.values() for entry in category]

    assert len(PLOT_CATEGORIES) == 9
    assert len(entries) == 40
    assert len({plot_id for _label, plot_id in entries}) == 40, "a duplicate id hides a plot"


def test_every_catalogue_entry_names_a_label_and_an_id():
    for category, entries in PLOT_CATEGORIES.items():
        assert entries, category
        for label, plot_id in entries:
            assert isinstance(label, str) and label
            assert isinstance(plot_id, str) and plot_id
