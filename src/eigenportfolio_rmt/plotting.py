"""Visualization functions for eigenportfolio analysis.

All plots follow the Warm Minimal style guide:
- EB Garamond serif typography
- Earth-tone palette (dark teal, copper, sage, terracotta)
- Cream backgrounds (#FFFDF9), never transparent
- Dense, information-rich layouts

Always call apply_style() before generating figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eigenportfolio_rmt.style import PALETTE, COLOR_POS, COLOR_NEG, apply_style

apply_style()

FIGURES_DIR = Path(__file__).parents[2] / "figures"


def save_fig(fig: plt.Figure, name: str, *, dpi: int = 300) -> None:
    """Save figure to the figures/ directory."""
    path = FIGURES_DIR / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=PALETTE["cream"])
    print(f"Saved: {path}")


def plot_eigenvalue_spectrum(
    eigenvalues: np.ndarray,
    mp_x: np.ndarray,
    mp_pdf: np.ndarray,
    *,
    lambda_plus: float | None = None,
    n_signal: int | None = None,
    title: str = "Eigenvalue Spectrum vs Marchenko\u2013Pastur",
) -> plt.Figure:
    """Plot empirical eigenvalue histogram against the MP theoretical density.

    This is Deliverable 1: the core visual demonstrating RMT denoising.

    Parameters
    ----------
    eigenvalues : np.ndarray
        Empirical eigenvalues of the sample correlation matrix.
    mp_x : np.ndarray
        Support points for the MP density.
    mp_pdf : np.ndarray
        MP density values.
    lambda_plus : float, optional
        MP upper bound. If provided, drawn as a vertical line.
    n_signal : int, optional
        Number of signal eigenvalues. Annotated if provided.
    title : str
        Figure title.
    """
    fig, ax = plt.subplots()

    # Bin only within the visible region for proper resolution
    xlim_right = lambda_plus * 3 if lambda_plus is not None else max(mp_x) * 1.2
    visible_evals = eigenvalues[eigenvalues <= xlim_right]
    bins = np.linspace(visible_evals.min() * 0.9, xlim_right, 80)

    ax.hist(
        visible_evals,
        bins=bins,
        density=True,
        color=PALETTE["dark_teal"],
        alpha=0.65,
        edgecolor=PALETTE["cream"],
        linewidth=0.5,
        label="Empirical",
    )

    ax.plot(
        mp_x,
        mp_pdf,
        color=PALETTE["copper"],
        linewidth=2.5,
        label="Marchenko\u2013Pastur",
    )

    if lambda_plus is not None:
        ax.axvline(
            lambda_plus,
            color=PALETTE["terracotta"],
            linewidth=1.2,
            linestyle="--",
            alpha=0.8,
            label=f"$\\lambda_+$ = {lambda_plus:.2f}",
        )

    # Zoom into MP region — large eigenvalues stretch the axis
    xlim_right = lambda_plus * 3 if lambda_plus is not None else max(mp_x) * 1.2
    ax.set_xlim(0, xlim_right)

    if n_signal is not None:
        # Annotate signal eigenvalues that are beyond the visible range
        signal_evals = eigenvalues[eigenvalues > lambda_plus] if lambda_plus is not None else []
        visible_signal = sum(1 for e in signal_evals if e <= xlim_right)
        beyond = len(signal_evals) - visible_signal

        label = f"{n_signal} signal eigenvalues"
        if beyond > 0:
            label += f"\n(largest: {eigenvalues[0]:.1f})"
        ax.annotate(
            label,
            xy=(0.97, 0.92),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=10,
            fontstyle="italic",
            color=PALETTE["warm_gray"],
        )

    ax.set_xlabel(r"Eigenvalue $\lambda$")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(loc="upper left")

    return fig


def plot_turnover_analysis(
    dates: pd.DatetimeIndex,
    turnover: np.ndarray,
    turnover_denoised: np.ndarray,
    *,
    title: str = "Portfolio Turnover: Raw vs RMT-Denoised",
) -> plt.Figure:
    """Plot portfolio turnover comparison — raw correlation vs denoised.

    This is Deliverable 2: demonstrating that RMT denoising stabilizes
    portfolio weights and reduces unnecessary rebalancing.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Rebalance dates.
    turnover : np.ndarray
        Turnover from raw correlation portfolios.
    turnover_denoised : np.ndarray
        Turnover from RMT-denoised portfolios.
    title : str
        Figure title.
    """
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7), height_ratios=[3, 1], sharex=True
    )

    # Top: turnover time series
    ax1.plot(
        dates,
        turnover,
        color=PALETTE["warm_gray"],
        linewidth=1.0,
        alpha=0.7,
        label="Raw correlation",
    )
    ax1.plot(
        dates,
        turnover_denoised,
        color=PALETTE["dark_teal"],
        linewidth=1.8,
        label="RMT-denoised",
    )
    ax1.set_ylabel("Turnover (L1 norm)")
    ax1.set_title(title)
    ax1.legend()

    # Bottom: turnover reduction ratio
    reduction = 1 - turnover_denoised / np.where(turnover > 0, turnover, np.nan)
    ax2.fill_between(
        dates,
        reduction,
        0,
        where=reduction >= 0,
        color=COLOR_POS,
        alpha=0.3,
    )
    ax2.fill_between(
        dates,
        reduction,
        0,
        where=reduction < 0,
        color=COLOR_NEG,
        alpha=0.3,
    )
    ax2.axhline(0, color=PALETTE["warm_gray"], linewidth=0.5)
    ax2.set_ylabel("Reduction %")
    ax2.set_xlabel("Date")

    return fig
