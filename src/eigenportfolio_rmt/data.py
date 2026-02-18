"""Data loading and preprocessing for eigenportfolio analysis.

Handles loading daily return data, computing correlation matrices,
and basic data quality checks.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parents[2] / "data"


def load_returns(
    path: Path | str | None = None,
) -> pd.DataFrame:
    """Load daily returns from CSV.

    Parameters
    ----------
    path : Path or str, optional
        Path to returns CSV. If None, uses default in data/processed/.

    Returns
    -------
    returns : pd.DataFrame
        Daily returns with DatetimeIndex and asset columns.
    """
    if path is None:
        path = DATA_DIR / "processed" / "daily_returns.csv"
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Returns file not found: {path}. "
            "See data/README.md for instructions on obtaining the dataset."
        )

    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index)

    logger.info(
        "Loaded returns: %d observations x %d assets, %s to %s",
        len(df),
        df.shape[1],
        df.index[0].date(),
        df.index[-1].date(),
    )

    return df


def compute_correlation_matrix(
    returns: pd.DataFrame,
    *,
    min_periods: int = 60,
) -> tuple[np.ndarray, float]:
    """Compute the sample correlation matrix and T/N ratio.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns, shape (T, N).
    min_periods : int
        Minimum overlapping observations required per pair.

    Returns
    -------
    corr : np.ndarray
        Sample correlation matrix, shape (N, N).
    ratio : float
        Ratio q = T/N.
    """
    # Drop assets with too many NaNs
    valid_cols = returns.columns[returns.notna().sum() >= min_periods]
    returns_clean = returns[valid_cols].dropna()

    t_obs, n_assets = returns_clean.shape
    ratio = t_obs / n_assets

    logger.info(
        "Correlation matrix: T=%d, N=%d, q=T/N=%.2f",
        t_obs,
        n_assets,
        ratio,
    )

    if ratio <= 1.0:
        logger.warning(
            "T/N ratio %.2f <= 1: correlation matrix will be singular. "
            "Consider reducing N or increasing T.",
            ratio,
        )

    corr = returns_clean.corr().values

    # Guard against numerical issues
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)

    return corr, ratio
