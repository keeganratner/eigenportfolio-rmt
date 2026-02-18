"""Shared utility functions for eigenportfolio analysis."""

from __future__ import annotations

import numpy as np


def ensure_psd(matrix: np.ndarray, *, tol: float = 1e-8) -> np.ndarray:
    """Ensure a matrix is positive semi-definite.

    Clips negative eigenvalues to a small positive value and reconstructs.

    Parameters
    ----------
    matrix : np.ndarray
        Symmetric matrix, shape (N, N).
    tol : float
        Minimum eigenvalue threshold.

    Returns
    -------
    psd_matrix : np.ndarray
        Nearest PSD matrix.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues = np.clip(eigenvalues, a_min=tol, a_max=None)
    return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T


def rolling_correlation(
    returns: np.ndarray,
    window: int,
) -> list[np.ndarray]:
    """Compute rolling correlation matrices.

    Parameters
    ----------
    returns : np.ndarray
        Return matrix, shape (T, N).
    window : int
        Rolling window size in days.

    Returns
    -------
    correlations : list[np.ndarray]
        List of correlation matrices, one per valid window.
    """
    t_obs, _ = returns.shape
    correlations = []

    for end in range(window, t_obs + 1):
        chunk = returns[end - window : end]
        # Standardize columns
        std = np.std(chunk, axis=0, ddof=1)
        std = np.where(std > 0, std, 1.0)
        standardized = (chunk - np.mean(chunk, axis=0)) / std
        corr = standardized.T @ standardized / (window - 1)
        np.fill_diagonal(corr, 1.0)
        correlations.append(corr)

    return correlations
