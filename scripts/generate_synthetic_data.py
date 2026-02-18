#!/usr/bin/env python3
"""Generate realistic synthetic daily equity returns for RMT analysis.

Uses a sector-structured factor model calibrated to empirical S&P 500
statistics. The approach follows QuantStart's structured correlation
method and standard quant finance practice:

    r_it = Σ_k β_ik * f_kt + σ_i * ε_it

where:
    - f_kt ~ N(μ_k, σ_k²) are sector/market factors
    - β_ik are factor loadings (sparse: each stock loads on market + its sector)
    - ε_it ~ N(0, 1) is idiosyncratic noise
    - σ_i scales the idiosyncratic component

Calibration targets (from empirical S&P 500 daily data):
    - Mean daily return:     ~0.04%  (≈10% annualized)
    - Daily volatility:      ~1.2%   (≈19% annualized)
    - Cross-asset correlation: 0.25-0.45 within sector, 0.10-0.25 across
    - Eigenvalue spectrum:   5-15 eigenvalues above MP bound (sector + market factors)
    - T/N ratio:             ~5-6 (2500 days / 450 assets)

References
----------
- QuantStart: "Generating Synthetic Equity Data with Realistic Correlation Structure"
- Laloux et al. (1999): empirical eigenvalue spectrum of S&P 500
- Bouchaud & Potters (2003): "Theory of Financial Risk and Derivative Pricing"
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────
# Calibration parameters (sourced from empirical S&P 500 stats)
# ──────────────────────────────────────────────────────────────

# GICS-inspired sector structure with realistic asset counts
SECTORS = {
    "Technology":       65,
    "Healthcare":       60,
    "Financials":       55,
    "ConsumerDisc":     50,
    "Industrials":      50,
    "CommServices":     30,
    "ConsumerStaples":  30,
    "Energy":           25,
    "Utilities":        25,
    "RealEstate":       20,
    "Materials":        20,
}
# Total: 430 assets

N_ASSETS = sum(SECTORS.values())
T_OBS = 2520  # ~10 years of trading days (252/year)

# Annual return/vol targets per sector (empirical ranges 2014-2024)
SECTOR_PARAMS = {
    #                  ann_ret  ann_vol  intra_corr
    "Technology":      (0.15,   0.22,    0.40),
    "Healthcare":      (0.11,   0.20,    0.30),
    "Financials":      (0.10,   0.21,    0.45),
    "ConsumerDisc":    (0.12,   0.20,    0.35),
    "Industrials":     (0.11,   0.18,    0.35),
    "CommServices":    (0.13,   0.23,    0.30),
    "ConsumerStaples": (0.09,   0.14,    0.40),
    "Energy":          (0.06,   0.30,    0.50),
    "Utilities":       (0.08,   0.16,    0.45),
    "RealEstate":      (0.08,   0.20,    0.40),
    "Materials":       (0.09,   0.19,    0.35),
}

MARKET_FACTOR_VOL = 0.008   # Daily market factor volatility (~13% ann)
MARKET_LOADING_MEAN = 0.8   # Average market beta
MARKET_LOADING_STD = 0.25   # Dispersion in market beta
IDIO_VOL_MEAN = 0.012       # Mean daily idiosyncratic vol (~19% ann)
IDIO_VOL_STD = 0.003        # Dispersion in idiosyncratic vol


def generate_returns(
    seed: int = 42,
    t_obs: int = T_OBS,
) -> pd.DataFrame:
    """Generate synthetic daily returns using a sector-structured factor model.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    t_obs : int
        Number of trading days to simulate.

    Returns
    -------
    returns : pd.DataFrame
        Daily log returns, shape (t_obs, N_ASSETS), with business day index
        and ticker-like column names.
    """
    rng = np.random.default_rng(seed)

    n_sectors = len(SECTORS)
    sector_names = list(SECTORS.keys())
    sector_sizes = list(SECTORS.values())
    n_assets = sum(sector_sizes)

    # ── Factor returns ──
    # 1 market factor + 11 sector factors = 12 total
    n_factors = 1 + n_sectors

    # Market factor: slight positive drift, realistic vol
    market_drift = 0.10 / 252  # ~10% annual drift (equity risk premium)
    market_returns = rng.normal(market_drift, MARKET_FACTOR_VOL, size=(t_obs, 1))

    # Sector factors: zero-mean (relative to market), moderate vol
    sector_factor_vols = []
    for name in sector_names:
        _, ann_vol, _ = SECTOR_PARAMS[name]
        # Sector factor vol — needs to be strong enough to push eigenvalues
        # above the MP bound; empirically 0.5x sector vol works
        sector_factor_vols.append(ann_vol * 0.5 / np.sqrt(252))

    sector_returns = np.column_stack([
        rng.normal(0, vol, size=t_obs) for vol in sector_factor_vols
    ])

    factor_returns = np.hstack([market_returns, sector_returns])  # (T, 12)

    # ── Factor loadings matrix ── shape (N, 12)
    # Each asset loads on the market factor + its own sector factor
    loadings = np.zeros((n_assets, n_factors))

    asset_idx = 0
    tickers = []

    for sector_idx, (sector_name, count) in enumerate(SECTORS.items()):
        # Market betas: centered around MARKET_LOADING_MEAN with dispersion
        market_betas = rng.normal(MARKET_LOADING_MEAN, MARKET_LOADING_STD, size=count)
        market_betas = np.clip(market_betas, 0.2, 1.8)  # Realistic beta range

        # Sector loadings: positive, with some variation
        _, _, intra_corr = SECTOR_PARAMS[sector_name]
        sector_loading = np.sqrt(intra_corr) * rng.uniform(0.6, 1.4, size=count)

        loadings[asset_idx:asset_idx + count, 0] = market_betas
        loadings[asset_idx:asset_idx + count, 1 + sector_idx] = sector_loading

        # Generate ticker-like names: TECH_001, HLTH_002, etc.
        prefix = sector_name[:4].upper()
        for i in range(count):
            tickers.append(f"{prefix}_{i+1:03d}")

        asset_idx += count

    # ── Idiosyncratic returns ──
    idio_vols = rng.normal(IDIO_VOL_MEAN, IDIO_VOL_STD, size=n_assets)
    idio_vols = np.clip(idio_vols, 0.005, 0.04)  # Floor/cap
    idio_returns = rng.normal(0, 1, size=(t_obs, n_assets)) * idio_vols[np.newaxis, :]

    # ── Combine: r = B * f + eps ──
    systematic = factor_returns @ loadings.T  # (T, N)
    returns = systematic + idio_returns

    # ── Create DataFrame with realistic index ──
    dates = pd.bdate_range(start="2014-01-02", periods=t_obs, freq="B")
    df = pd.DataFrame(returns, index=dates, columns=tickers)
    df.index.name = "date"

    return df


def print_summary(returns: pd.DataFrame) -> None:
    """Print summary statistics of generated data."""
    print(f"Shape: {returns.shape} (T={returns.shape[0]}, N={returns.shape[1]})")
    print(f"Date range: {returns.index[0].date()} to {returns.index[-1].date()}")
    print(f"T/N ratio: {returns.shape[0] / returns.shape[1]:.2f}")
    print()

    ann_ret = returns.mean() * 252
    ann_vol = returns.std() * np.sqrt(252)
    print(f"Annualized return: {ann_ret.mean():.2%} (mean), "
          f"[{ann_ret.quantile(0.05):.2%}, {ann_ret.quantile(0.95):.2%}] (5-95%)")
    print(f"Annualized vol:    {ann_vol.mean():.2%} (mean), "
          f"[{ann_vol.quantile(0.05):.2%}, {ann_vol.quantile(0.95):.2%}] (5-95%)")

    corr = returns.corr().values
    np.fill_diagonal(corr, np.nan)
    print(f"Pairwise correlation: {np.nanmean(corr):.3f} (mean), "
          f"{np.nanmedian(corr):.3f} (median)")

    eigenvalues = np.linalg.eigvalsh(returns.corr().values)[::-1]
    mp_upper = (1 + 1 / np.sqrt(returns.shape[0] / returns.shape[1])) ** 2
    n_signal = np.sum(eigenvalues > mp_upper)
    print(f"Eigenvalues above MP bound ({mp_upper:.2f}): {n_signal}")
    print(f"Top 5 eigenvalues: {eigenvalues[:5].round(2)}")


if __name__ == "__main__":
    output_dir = Path(__file__).parents[1] / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "daily_returns.csv"

    print("Generating synthetic daily returns...")
    print("=" * 60)
    returns = generate_returns(seed=42)
    print_summary(returns)

    returns.to_csv(output_path)
    print(f"\nSaved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1e6:.1f} MB")
