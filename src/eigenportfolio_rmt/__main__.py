"""Run the full eigenportfolio RMT pipeline.

Usage:
    python -m eigenportfolio_rmt

This loads the daily returns, computes the sample correlation matrix,
runs Marchenko-Pastur denoising, extracts eigenportfolios, computes
rolling turnover, and generates all figures.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from eigenportfolio_rmt.core import (
    denoise_correlation,
    eigenportfolio_weights,
    marchenko_pastur_pdf,
    mp_bounds,
)
from eigenportfolio_rmt.data import compute_correlation_matrix, load_returns
from eigenportfolio_rmt.plotting import (
    plot_eigenvalue_spectrum,
    plot_turnover_analysis,
    save_fig,
)
from eigenportfolio_rmt.style import apply_style
# rolling_correlation not needed — inline computation for efficiency

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Execute the full analysis pipeline."""
    apply_style()

    # ── Step 1: Load data ──
    logger.info("Loading daily returns...")
    returns = load_returns()

    # ── Step 2: Compute correlation matrix ──
    logger.info("Computing sample correlation matrix...")
    corr, ratio = compute_correlation_matrix(returns)
    n_assets = corr.shape[0]
    logger.info("N=%d assets, T/N=%.2f", n_assets, ratio)

    # ── Step 3: Eigenvalue decomposition ──
    eigenvalues = np.sort(np.linalg.eigvalsh(corr))[::-1]

    # Theoretical MP density
    lambda_minus, lambda_plus = mp_bounds(ratio)
    x = np.linspace(max(0.01, lambda_minus * 0.5), lambda_plus * 2, 1000)
    mp_pdf = marchenko_pastur_pdf(x, ratio)

    n_signal = int(np.sum(eigenvalues > lambda_plus))
    logger.info(
        "MP bounds: λ₋=%.3f, λ₊=%.3f | %d signal eigenvalues detected",
        lambda_minus,
        lambda_plus,
        n_signal,
    )

    # ── Step 4: Generate Deliverable 1 — Eigenvalue Spectrum ──
    logger.info("Generating Figure 1: eigenvalue spectrum...")
    fig1 = plot_eigenvalue_spectrum(
        eigenvalues,
        x,
        mp_pdf,
        lambda_plus=lambda_plus,
        n_signal=n_signal,
    )
    save_fig(fig1, "fig1_eigenvalue_spectrum")

    # ── Step 5: Denoise and extract eigenportfolios ──
    logger.info("Denoising correlation matrix...")
    corr_denoised = denoise_correlation(corr, ratio)
    weights = eigenportfolio_weights(corr_denoised, n_components=3)
    logger.info("Top eigenportfolio weight concentration: %.3f (L1-norm of top 10)",
                np.sort(np.abs(weights[0]))[-10:].sum())

    # ── Step 6: Rolling turnover comparison ──
    logger.info("Computing rolling turnover...")
    window = 252  # 1-year rolling window
    rebalance_freq = 21  # Monthly rebalancing (every 21 business days)
    n_subset = 100  # Use top-100 assets by variance for speed

    # Select asset subset — most volatile assets are most interesting for RMT
    asset_var = returns.var()
    top_assets = asset_var.nlargest(n_subset).index
    returns_sub = returns[top_assets]
    returns_sub_arr = returns_sub.values
    dates = returns.index

    # Pre-compute sigma_sq from the full-sample correlation to reuse in loop
    from eigenportfolio_rmt.core import fit_noise_variance
    sigma_sq_est = fit_noise_variance(
        np.sort(np.linalg.eigvalsh(corr))[::-1], ratio
    )

    ratio_sub = window / n_subset  # T/N for the subset

    # Compute correlations at monthly intervals only
    rebalance_indices = list(range(window, len(dates), rebalance_freq))
    logger.info(
        "Rolling window: %d days, rebalance every %d days, %d assets → %d iterations",
        window, rebalance_freq, n_subset, len(rebalance_indices),
    )

    turnover_raw = []
    turnover_denoised = []
    rebalance_dates_list = []
    prev_w_raw = None
    prev_w_denoised = None

    for end_idx in rebalance_indices:
        chunk = returns_sub_arr[end_idx - window : end_idx]
        std = np.std(chunk, axis=0, ddof=1)
        std = np.where(std > 0, std, 1.0)
        standardized = (chunk - np.mean(chunk, axis=0)) / std
        corr_t = standardized.T @ standardized / (window - 1)
        np.fill_diagonal(corr_t, 1.0)

        # Raw portfolio: leading eigenvector
        evals_t, evecs_t = np.linalg.eigh(corr_t)
        idx_t = np.argsort(evals_t)[::-1]
        w_raw = evecs_t[:, idx_t[0]]
        w_raw = w_raw / np.sum(np.abs(w_raw))

        # Denoised portfolio: reuse pre-computed sigma_sq
        corr_denoised_t = denoise_correlation(
            corr_t, ratio_sub, sigma_sq=sigma_sq_est
        )
        w_denoised = eigenportfolio_weights(corr_denoised_t, n_components=1)[0]

        if prev_w_raw is not None:
            turnover_raw.append(np.sum(np.abs(w_raw - prev_w_raw)))
            turnover_denoised.append(np.sum(np.abs(w_denoised - prev_w_denoised)))
            rebalance_dates_list.append(dates[end_idx - 1])

        prev_w_raw = w_raw
        prev_w_denoised = w_denoised

    turnover_raw = np.array(turnover_raw)
    turnover_denoised = np.array(turnover_denoised)
    turnover_dates = pd.DatetimeIndex(rebalance_dates_list)

    logger.info(
        "Mean turnover — Raw: %.4f, Denoised: %.4f (%.1f%% reduction)",
        turnover_raw.mean(),
        turnover_denoised.mean(),
        100 * (1 - turnover_denoised.mean() / turnover_raw.mean()),
    )

    # ── Step 7: Generate Deliverable 2 — Turnover Analysis ──
    logger.info("Generating Figure 2: turnover analysis...")

    # Smooth with 3-period rolling mean (each period ≈ 1 month)
    smooth_window = 3
    turnover_raw_smooth = pd.Series(turnover_raw).rolling(smooth_window, min_periods=1).mean().values
    turnover_den_smooth = pd.Series(turnover_denoised).rolling(smooth_window, min_periods=1).mean().values

    fig2 = plot_turnover_analysis(
        turnover_dates,
        turnover_raw_smooth,
        turnover_den_smooth,
    )
    save_fig(fig2, "fig2_turnover_analysis")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("EIGENPORTFOLIO RMT — RESULTS SUMMARY")
    print("=" * 60)
    print(f"Universe:             {n_assets} assets, {len(returns)} days")
    print(f"T/N ratio:            {ratio:.2f}")
    print(f"MP upper bound (λ₊):  {lambda_plus:.3f}")
    print(f"Signal eigenvalues:   {n_signal} (above λ₊)")
    print(f"Noise eigenvalues:    {n_assets - n_signal}")
    print(f"Top 5 eigenvalues:    {eigenvalues[:5].round(2)}")
    print(f"Mean turnover (raw):  {turnover_raw.mean():.4f}")
    print(f"Mean turnover (RMT):  {turnover_denoised.mean():.4f}")
    print(f"Turnover reduction:   {100 * (1 - turnover_denoised.mean() / turnover_raw.mean()):.1f}%")
    print("=" * 60)
    print("\nFigures saved to figures/")


if __name__ == "__main__":
    main()
