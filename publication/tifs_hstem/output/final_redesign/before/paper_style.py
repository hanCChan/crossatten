"""Paper-size typography and redundant method encodings."""

import matplotlib as mpl
from matplotlib import font_manager

INK = "#202326"
GRAY = "#55575a"
RULE = "#b9bbbe"
MUTED = "#7a7b7e"
TEAL = "#1a6258"
BLUE = "#3a5980"
OCHRE = "#955521"
WIDTH = 7.10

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
        "font.family": "serif", "font.serif": [FONT, "STIXGeneral"],
        "font.size": 8.5, "mathtext.fontset": "stix",
        "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "normal",
        "axes.linewidth": .65, "axes.labelcolor": INK, "text.color": INK,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": .65, "ytick.major.width": .65,
        "legend.fontsize": 8, "legend.frameon": False,
        "lines.linewidth": 1.05, "lines.markersize": 4,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "hstem-tifs-journal",
        "hatch.linewidth": .48,
    })
