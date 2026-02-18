"""Core estimators for Marchenko-Pastur denoising and eigenportfolio construction.

Implements:
- Marchenko-Pastur theoretical density
- Eigenvalue denoising via RMT clipping
- Denoised covariance / correlation matrix reconstruction
- Eigenportfolio weights from cleaned principal components

References
----------
1. Marchenko & Pastur (1967). "Distribution of eigenvalues for some sets
   of random matrices." Mathematics of the USSR-Sbornik, 1(4), 457.
2. Laloux et al. (1999). "Noise dressing of financial correlation matrices."
   Physical Review Letters, 83(7), 1467.
3. Bun, Bouchaud & Potters (2017). "Cleaning large correlation matrices."
   Risk Magazine.
"""

from __future__ import annotations

import logging

import numpy as np

try:
    from scipy.optimize import minimize_scalar
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

logger = logging.getLogger(__name__)


def marchenko_pastur_pdf(
    x: np.ndarray,
    ratio: float,
    *,
    sigma_sq: float = 1.0,
) -> np.ndarray:
    """Compute the Marchenko-Pastur probability density function.

    Parameters
    ----------
    x : np.ndarray
        Evaluation points (eigenvalue support), shape (n,).
    ratio : float
        Ratio q = T/N (number of observations / number of assets).
        Must be > 1 for the standard MP law.
    sigma_sq : float
        Noise variance parameter. Default 1.0 (correlation matrix).

    Returns
    -------
    pdf : np.ndarray
        MP density evaluated at each point in x.
    """
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}")

    q = ratio
    lambda_minus = sigma_sq * (1 - 1 / np.sqrt(q)) ** 2
    lambda_plus = sigma_sq * (1 + 1 / np.sqrt(q)) ** 2

    pdf = np.zeros_like(x, dtype=np.float64)
    mask = (x >= lambda_minus) & (x <= lambda_plus) & (x > 0)

    pdf[mask] = (
        q
        / (2 * np.pi * sigma_sq)
        * np.sqrt((lambda_plus - x[mask]) * (x[mask] - lambda_minus))
        / x[mask]
    )

    return pdf


def mp_bounds(
    ratio: float,
    *,
    sigma_sq: float = 1.0,
) -> tuple[float, float]:
    """Return the Marchenko-Pastur upper and lower bounds.

    Parameters
    ----------
    ratio : float
        Ratio q = T/N.
    sigma_sq : float
        Noise variance.

    Returns
    -------
    lambda_minus, lambda_plus : tuple[float, float]
    """
    lambda_minus = sigma_sq * (1 - 1 / np.sqrt(ratio)) ** 2
    lambda_plus = sigma_sq * (1 + 1 / np.sqrt(ratio)) ** 2
    return float(lambda_minus), float(lambda_plus)


def fit_noise_variance(
    eigenvalues: np.ndarray,
    ratio: float,
) -> float:
    """Estimate the noise variance sigma^2 from the bulk eigenvalues.

    Fits the MP upper bound to the empirical distribution by minimizing
    the KL divergence between the empirical and theoretical densities.

    Parameters
    ----------
    eigenvalues : np.ndarray
        Sorted eigenvalues of the sample correlation matrix, shape (p,).
    ratio : float
        Ratio q = T/N.

    Returns
    -------
    sigma_sq : float
        Estimated noise variance.
    """
    if eigenvalues.ndim != 1:
        raise ValueError(
            f"Expected 1D eigenvalue array, got shape {eigenvalues.shape}"
        )

    def _objective(sigma_sq: float) -> float:
        """Sum-of-squares fit between empirical histogram and MP density."""
        sigma_sq = max(sigma_sq, 1e-8)
        _, lp = mp_bounds(ratio, sigma_sq=sigma_sq)
        bulk = eigenvalues[eigenvalues <= lp]
        if len(bulk) == 0:
            return 1e10
        hist, bin_edges = np.histogram(bulk, bins=50, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        theory = marchenko_pastur_pdf(bin_centers, ratio, sigma_sq=sigma_sq)
        return float(np.sum((hist - theory) ** 2))

    if _HAS_SCIPY:
        result = minimize_scalar(_objective, bounds=(0.5, 2.0), method="bounded")
        return float(result.x)

    # Fallback: grid search (no scipy dependency required)
    grid = np.linspace(0.5, 2.0, 200)
    losses = np.array([_objective(s) for s in grid])
    return float(grid[np.argmin(losses)])


def denoise_correlation(
    corr: np.ndarray,
    ratio: float,
    *,
    sigma_sq: float | None = None,
    method: str = "clip",
) -> np.ndarray:
    """Denoise a sample correlation matrix using RMT.

    Eigenvalues below the MP upper bound are replaced (clipped to their
    average, or shrunk toward identity) to remove noise.

    Parameters
    ----------
    corr : np.ndarray
        Sample correlation matrix, shape (N, N).
    ratio : float
        Ratio q = T/N.
    sigma_sq : float, optional
        Noise variance. Estimated from data if None.
    method : str
        Denoising method: "clip" replaces noise eigenvalues with their mean.

    Returns
    -------
    corr_denoised : np.ndarray
        Denoised correlation matrix, shape (N, N).
    """
    eigenvalues, eigenvectors = np.linalg.eigh(corr)

    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    if sigma_sq is None:
        sigma_sq = fit_noise_variance(eigenvalues, ratio)

    _, lambda_plus = mp_bounds(ratio, sigma_sq=sigma_sq)

    # Identify signal vs noise
    n_signal = int(np.sum(eigenvalues > lambda_plus))
    logger.info(
        "RMT denoising: %d signal eigenvalues above λ₊=%.4f (of %d total)",
        n_signal,
        lambda_plus,
        len(eigenvalues),
    )

    if method == "clip":
        noise_eigenvalues = eigenvalues[n_signal:]
        noise_mean = np.mean(noise_eigenvalues) if len(noise_eigenvalues) > 0 else 0.0
        eigenvalues_clean = eigenvalues.copy()
        eigenvalues_clean[n_signal:] = noise_mean
    else:
        raise ValueError(f"Unknown denoising method: {method}")

    # Reconstruct
    corr_denoised = eigenvectors @ np.diag(eigenvalues_clean) @ eigenvectors.T

    # Force unit diagonal
    d = np.sqrt(np.diag(corr_denoised))
    d = np.where(d > 0, d, 1.0)
    corr_denoised = corr_denoised / np.outer(d, d)

    return corr_denoised


def eigenportfolio_weights(
    corr_denoised: np.ndarray,
    *,
    n_components: int = 1,
) -> np.ndarray:
    """Extract eigenportfolio weights from the denoised correlation matrix.

    Parameters
    ----------
    corr_denoised : np.ndarray
        Denoised correlation matrix, shape (N, N).
    n_components : int
        Number of principal eigenportfolios to return.

    Returns
    -------
    weights : np.ndarray
        Portfolio weights, shape (n_components, N). Each row sums to ~1.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(corr_denoised)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]

    # Top eigenvectors as portfolio weights (normalized)
    weights = eigenvectors[:, :n_components].T
    weights = weights / np.sum(np.abs(weights), axis=1, keepdims=True)

    return weights
