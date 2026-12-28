"""
Theme definitions, plot categories, and font constants for BioSuite GUI.

Four palettes ship in v7.2:

* ``dark``  - the default neutral dark theme (teal accent).
* ``light`` - the reworked light theme: light surfaces and a light sidebar.
* ``dark-green`` / ``dark-purple`` - the optional "cyber" themes.

Every palette carries the same keys (the GUI reads ``self.T[key]`` directly).
The text tokens (``text``, ``text_dim``, ``text_muted``) and the paired
``on_accent`` / ``sidebar_active_text`` tokens are chosen to meet WCAG AA
(4.5:1) against the surfaces they are drawn on; ``tests/gui/test_gui_themes.py``
recomputes the ratios so a palette edit cannot quietly regress them.
"""

DEFAULT_THEME = 'dark'

THEMES = {
    'dark': {
        'name': 'Dark', 'ctk_mode': 'dark',
        'bg': '#0e1116', 'bg_secondary': '#12161d', 'card': '#151a21',
        'card_hover': '#1b222b', 'accent': '#14b8a6', 'accent_dim': '#0d9488',
        'accent_glow': '#0d9488', 'on_accent': '#04201c',
        'text': '#e6ebf1', 'text_dim': '#a8b3c0', 'text_muted': '#8b97a6',
        'border': '#262e39', 'border_light': '#34404d', 'border_focus': '#14b8a6',
        'sidebar_bg': '#0b0f14', 'sidebar_text': '#a8b3c0', 'sidebar_hover': '#161c24',
        'sidebar_active': '#14b8a6', 'sidebar_active_text': '#04201c',
        'danger': '#ef4444', 'danger_dim': '#f87171', 'on_danger': '#1a0606',
        'success': '#22c55e', 'success_dim': '#16a34a',
        'warning': '#f59e0b', 'info': '#38bdf8',
        'input_bg': '#10151c', 'scrollbar': '#2a3441', 'header_accent': '#14b8a6',
        'overlay': '#000000', 'dialog_bg': '#151a21', 'dialog_border': '#2f3a47',
    },
    'light': {
        'name': 'Light', 'ctk_mode': 'light',
        'bg': '#f5f7fa', 'bg_secondary': '#eef1f6', 'card': '#ffffff',
        'card_hover': '#f3f6fa', 'accent': '#0f766e', 'accent_dim': '#115e59',
        'accent_glow': '#0f766e', 'on_accent': '#ffffff',
        'text': '#0f172a', 'text_dim': '#475569', 'text_muted': '#5b6b82',
        'border': '#dfe4ea', 'border_light': '#c9d1db', 'border_focus': '#0f766e',
        'sidebar_bg': '#ffffff', 'sidebar_text': '#475569', 'sidebar_hover': '#eef2f7',
        'sidebar_active': '#0f766e', 'sidebar_active_text': '#ffffff',
        'danger': '#b91c1c', 'danger_dim': '#991b1b', 'on_danger': '#ffffff',
        'success': '#15803d', 'success_dim': '#166534',
        'warning': '#b45309', 'info': '#0369a1',
        'input_bg': '#ffffff', 'scrollbar': '#c9d1db', 'header_accent': '#0f766e',
        'overlay': '#0f172a', 'dialog_bg': '#ffffff', 'dialog_border': '#c9d1db',
    },
    'dark-green': {
        'name': 'Green Cyber', 'ctk_mode': 'dark',
        'bg': '#0a0f0a', 'bg_secondary': '#0d170d', 'card': '#111c11',
        'card_hover': '#162216', 'accent': '#00ff88', 'accent_dim': '#00cc6a',
        'accent_glow': '#00cc6a', 'on_accent': '#000000',
        'text': '#e0ffe8', 'text_dim': '#6b9b7a', 'text_muted': '#7fa78d',
        'border': '#1a3a1a', 'border_light': '#2a5a2a', 'border_focus': '#00ff88',
        'sidebar_bg': '#060d06', 'sidebar_text': '#a0d0a0', 'sidebar_hover': '#0f1f0f',
        'sidebar_active': '#00ff88', 'sidebar_active_text': '#000000',
        'danger': '#ff4444', 'danger_dim': '#ff6b6b', 'on_danger': '#1a0606',
        'success': '#00ff88', 'success_dim': '#00cc6a',
        'warning': '#f59e0b', 'info': '#38bdf8',
        'input_bg': '#0a150a', 'scrollbar': '#1a3a1a', 'header_accent': '#00ff88',
        'overlay': '#000000', 'dialog_bg': '#0d1a0d', 'dialog_border': '#00cc6a',
    },
    'dark-purple': {
        'name': 'Purple Cyber', 'ctk_mode': 'dark',
        'bg': '#0a0a12', 'bg_secondary': '#0f0f1a', 'card': '#13132a',
        'card_hover': '#1a1a35', 'accent': '#b44aff', 'accent_dim': '#c06bff',
        'accent_glow': '#9933e6', 'on_accent': '#12061f',
        'text': '#e8e0ff', 'text_dim': '#8a7aaa', 'text_muted': '#9a8cc0',
        'border': '#2a1a3a', 'border_light': '#3a2a5a', 'border_focus': '#b44aff',
        'sidebar_bg': '#08080f', 'sidebar_text': '#b0a0d0', 'sidebar_hover': '#150f22',
        'sidebar_active': '#b44aff', 'sidebar_active_text': '#12061f',
        'danger': '#ff4466', 'danger_dim': '#ff6b85', 'on_danger': '#1a0606',
        'success': '#44ffaa', 'success_dim': '#2bd98a',
        'warning': '#f59e0b', 'info': '#38bdf8',
        'input_bg': '#0a0a18', 'scrollbar': '#2a1a3a', 'header_accent': '#d080ff',
        'overlay': '#000000', 'dialog_bg': '#120f1f', 'dialog_border': '#9933e6',
    },
}

PLOT_CATEGORIES = {
    'Advanced Biological': [
        ('Volcano Plot', 'volcano'), ('PCA Plot', 'pca'),
        ('Manhattan Plot', 'manhattan'), ('MA Plot', 'ma'), ('Venn Diagram', 'venn'),
    ],
    'Basic Biological': [
        ('Barplot', 'barplot'), ('Boxplot', 'boxplot'), ('Heatmap', 'heatmap'),
        ('Scatter Plot', 'scatter'), ('Time Series', 'timeseries'),
    ],
    'Mathematical': [
        ('Sine', 'sine'), ('Cosine', 'cosine'), ('Linear', 'linear'),
        ('Quadratic', 'quadratic'), ('Cubic', 'cubic'),
        ('Exponential', 'exponential'), ('Logistic', 'logistic'),
    ],
    'Specialized': [
        ('GSEA Plot', 'gsea'), ('Motif Logo', 'motif'), ('Sankey Diagram', 'sankey'),
    ],
    'Additional': [
        ('QQ-plot', 'qq'), ('Clustered Heatmap', 'clustered_heatmap'),
        ('Circos Plot', 'circos'), ('Alignment Viewer', 'alignment'), ('UMAP Plot', 'umap'),
    ],
    'New Plots': [
        ('Violin Plot', 'violin'), ('Raincloud Plot', 'raincloud'),
        ('Ridge Plot', 'ridge'), ('Dot Plot', 'dotplot'),
    ],
    'Genomics': [
        ('UpSet Plot', 'upset'), ('Genome Browser', 'genome_browser'),
        ('Synteny Dotplot', 'synteny'),
    ],
    'Sequence': [
        ('Sequence Logo', 'seq_logo'), ('Conservation Bar', 'conservation_bar'),
    ],
    'Interactive': [
        ('Interactive Scatter', 'interactive_scatter'), ('Interactive Bar', 'interactive_bar'),
        ('Interactive Heatmap', 'interactive_heatmap'), ('Interactive Volcano', 'interactive_volcano'),
        ('Interactive Line', 'interactive_line'), ('Interactive Pie', 'interactive_pie'),
    ],
}

PLOT_FUNCS = {}  # Populated by _build_plot_funcs after heavy imports load

# ─── Font Constants ───────────────────────────────────────────────────────────

FONT_FAMILY = 'Segoe UI'
FONT_MONO = 'Consolas'
# Five-step scale: caption 11, body 12, sub/heading 14/18, title 24.
FONT_TITLE = (FONT_FAMILY, 24, 'bold')
FONT_HEADING = (FONT_FAMILY, 18, 'bold')
FONT_SUBHEADING = (FONT_FAMILY, 14, 'bold')
FONT_BODY = (FONT_FAMILY, 12)
FONT_SMALL = (FONT_FAMILY, 11)
FONT_SIDEBAR = (FONT_FAMILY, 12)
FONT_CODE = (FONT_MONO, 11)
FONT_BUTTON = (FONT_FAMILY, 12, 'bold')
