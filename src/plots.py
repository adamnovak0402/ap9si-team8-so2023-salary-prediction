# Colours and small helpers for the figures.

import matplotlib.pyplot as plt

BLUE = "#2a78d6"
INK = "#333333"
GREY = "#9a9a9a"
ORANGE = "#d6782a"
GRID = "#e6e6e6"
DPI = 200

# Serif style used for the report and the descriptive figures.
SERIF_STYLE = {
    "font.size": 9,
    "font.family": "serif",
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
}


# Use it as "with serifStyle():", the figures drawn inside get the serif style.
def serifStyle():
    return plt.rc_context(SERIF_STYLE)


# Hide the top and right border and draw the grid under the data.
def removeSpines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


# Save the figure as pdf and png and close it.
def saveFigure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / f"{name}.pdf", dpi=DPI)
    fig.savefig(folder / f"{name}.png", dpi=DPI)
    plt.close(fig)
