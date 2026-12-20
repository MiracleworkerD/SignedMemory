'Shared, colorblind-validated Morandi-inspired palette + matplotlib style for all figures'
import matplotlib.pyplot as plt

# Categorical, in fixed assignment order -- never re-cycled or reassigned by rank.
BLUE = "#2A5D9E"     # dusty denim blue   -- primary / "exact" / model A
RUST = "#BD4A2A"     # terracotta         -- secondary / "flawed baseline" / model B
PLUM = "#834287"     # muted plum         -- tertiary
OCHRE = "#A8781F"    # dusty ochre        -- quaternary
CATEGORICAL = [BLUE, RUST, PLUM, OCHRE]

INK = "#2B2B29"          # primary text/ink, warm near-black (not pure #000)
INK_SECONDARY = "#6B6A63"  # secondary text, muted warm gray
GRID = "#E4E1D8"          # recessive grid/axis, warm light gray
SURFACE = "#FCFCFB"       # chart surface (matches validator's default)


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": INK,
        "axes.edgecolor": INK_SECONDARY,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
    })


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK_SECONDARY)
    ax.spines["bottom"].set_color(INK_SECONDARY)
