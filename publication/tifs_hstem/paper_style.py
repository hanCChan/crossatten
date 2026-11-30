"""Paper-size typography and redundant method encodings."""

import matplotlib as mpl
from matplotlib import font_manager

INK = "#202326"
GRAY = "#55575a"
RULE = "#b9bbbe"
MUTED = "#7a7b7e"
TEAL = "#0072BD"  # HStem method color; architecture colors are defined separately.
BLUE = "#6F8FB5"
OCHRE = "#D95319"
WIDTH = 7.10
COLUMN = 3.475
METHOD_COLORS = {'h0': TEAL, 'ma': OCHRE, 'dann': '#77AC30', 'ce': '#7E2F8E',
                 'P0': '#666666', 'LP': BLUE, 'H0': TEAL, 'S1': '#A65B9A', 'H1': '#E49A25'}

for candidate in ("Times New Roman", "TeX Gyre Termes", "Liberation Serif"):
    try:
        FONT_PATH = font_manager.findfont(candidate, fallback_to_default=False)
        FONT = candidate
        break
    except ValueError:
        continue
else:
    FONT = "STIXGeneral"
    FONT_PATH = font_manager.findfont(FONT, fallback_to_default=False)


def apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.5, "mathtext.fontset": "stix",
        "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "normal",
        "axes.linewidth": .65, "axes.labelcolor": INK, "text.color": INK,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "legend.fontsize": 8, "legend.frameon": True,
        "legend.facecolor": "white", "legend.edgecolor": "#8e9499", "legend.framealpha": 1.0,
        "axes.grid": True, "grid.color": "#e1e4e8", "grid.linewidth": .45, "grid.alpha": 1.0,
        "axes.axisbelow": True,
        "lines.linewidth": 1.05, "lines.markersize": 4,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "hstem-tifs-journal",
        "hatch.linewidth": .48,
    })
