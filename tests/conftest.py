"""Shared test fixtures for eigenportfolio-rmt."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded random generator for reproducible tests."""
    return np.random.default_rng(42)


@pytest.fixture
def sample_correlation(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Generate a synthetic sample correlation matrix with known structure.

    Creates a matrix with 3 'signal' eigenvalues and bulk noise,
    mimicking a real financial correlation matrix.

    Returns
    -------
    corr : np.ndarray
        Sample correlation matrix, shape (50, 50).
    ratio : float
        T/N ratio used to generate it.
    """
    n_assets = 50
    t_obs = 250
    ratio = t_obs / n_assets  # q = 5.0

    # True factor structure: 3 factors + noise
    factors = rng.standard_normal((t_obs, 3))
    loadings = rng.standard_normal((3, n_assets)) * 0.5
    noise = rng.standard_normal((t_obs, n_assets))

    returns = factors @ loadings + noise

    # Correlation matrix
    std = np.std(returns, axis=0, ddof=1)
    std = np.where(std > 0, std, 1.0)
    standardized = (returns - np.mean(returns, axis=0)) / std
    corr = standardized.T @ standardized / (t_obs - 1)
    np.fill_diagonal(corr, 1.0)

    return corr, ratio
