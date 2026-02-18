"""Warm Minimal visualization style for the quant portfolio.

Apply this style before creating any figures to ensure visual consistency
across all 10 portfolio projects. The aesthetic: earth-tone palette,
EB Garamond serif typography, cream backgrounds, dense layouts.

Usage
-----
    from eigenportfolio_rmt.style import apply_style, PALETTE
    apply_style()
"""

from __future__ import annotations

import matplotlib as mpl

# ---------- Color palette ----------
PALETTE = {
    "dark_teal":     "#2a4858",   # Primary — main data series, titles
    "copper":        "#b5722a",   # Secondary — highlights, second series
    "sage":          "#5a8a6a",   # Tertiary — third series, confidence bands, gains
    "terracotta":    "#c44a2f",   # Danger — drawdowns, losses, negative
    "umber":         "#8b6f5c",   # Neutral 1 — fifth series
    "muted_gold":    "#a0894d",   # Neutral 2 — sixth series, special markers
    "dark_brown":    "#2a2118",   # Text — titles, primary labels
    "warm_gray":     "#8b7b6b",   # Secondary text — axes, ticks, gridlines
    "cream":         "#FFFDF9",   # Background — always this, never transparent
    "parchment":     "#f5f0e8",   # Card/panel background — stat cards, insets
}

# Ordered cycle for multi-series plots
COLOR_CYCLE = [
    PALETTE["dark_teal"],
    PALETTE["copper"],
    PALETTE["sage"],
    PALETTE["terracotta"],
    PALETTE["umber"],
    PALETTE["muted_gold"],
]

# Positive/negative pair — use consistently
COLOR_POS = PALETTE["sage"]        # #5a8a6a — gains, positive returns
COLOR_NEG = PALETTE["terracotta"]  # #c44a2f — losses, drawdowns

# ---------- rcParams ----------
QUANT_RC: dict[str, object] = {
    # Figure
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "figure.facecolor": PALETTE["cream"],
    "figure.constrained_layout.use": True,

    # Axes
    "axes.facecolor": PALETTE["cream"],
    "axes.edgecolor": PALETTE["warm_gray"],
    "axes.linewidth": 0.8,
    "axes.titlesize": 14,
    "axes.titleweight": "semibold",
    "axes.titlecolor": PALETTE["dark_brown"],
    "axes.titlepad": 12,
    "axes.labelsize": 11,
    "axes.labelcolor": PALETTE["dark_brown"],
    "axes.labelpad": 8,
    "axes.prop_cycle": mpl.cycler(color=COLOR_CYCLE),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,

    # Grid
    "grid.color": PALETTE["warm_gray"],
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
    "grid.linewidth": 0.5,

    # Ticks
    "xtick.labelsize": 9,
    "xtick.color": PALETTE["warm_gray"],
    "xtick.direction": "out",
    "xtick.major.size": 4,
    "xtick.major.width": 0.6,
    "ytick.labelsize": 9,
    "ytick.color": PALETTE["warm_gray"],
    "ytick.direction": "out",
    "ytick.major.size": 4,
    "ytick.major.width": 0.6,

    # Lines
    "lines.linewidth": 1.8,
    "lines.markersize": 5,

    # Legend
    "legend.fontsize": 9,
    "legend.frameon": False,
    "legend.loc": "upper right",

    # Font — EB Garamond as primary
    "font.family": "serif",
    "font.serif": ["EB Garamond", "Garamond", "Georgia", "DejaVu Serif"],
    "mathtext.fontset": "cm",

    # Savefig
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": PALETTE["cream"],
    "savefig.pad_inches": 0.15,
}


def apply_style() -> None:
    """Apply the Warm Minimal quant portfolio matplotlib style globally."""
    mpl.rcParams.update(QUANT_RC)


def get_palette() -> dict[str, str]:
    """Return the named color palette."""
    return PALETTE.copy()
