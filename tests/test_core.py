"""Tests for core RMT estimators."""

from __future__ import annotations

import numpy as np
import pytest

from eigenportfolio_rmt.core import (
    denoise_correlation,
    eigenportfolio_weights,
    marchenko_pastur_pdf,
    mp_bounds,
)


class TestMarchenkoPasturPDF:
    """Tests for the MP density function."""

    def test_integrates_to_one(self) -> None:
        """MP density should integrate to approximately 1."""
        ratio = 5.0
        x = np.linspace(0.01, 5.0, 10000)
        pdf = marchenko_pastur_pdf(x, ratio)
        integral = np.trapezoid(pdf, x)
        assert abs(integral - 1.0) < 0.02

    def test_zero_outside_support(self) -> None:
        """PDF should be zero outside [λ₋, λ₊]."""
        ratio = 5.0
        _, lp = mp_bounds(ratio)
        x_outside = np.array([0.0, lp + 1.0, lp + 10.0])
        pdf = marchenko_pastur_pdf(x_outside, ratio)
        np.testing.assert_array_equal(pdf, 0.0)

    def test_invalid_ratio_raises(self) -> None:
        """Negative ratio should raise ValueError."""
        with pytest.raises(ValueError, match="positive"):
            marchenko_pastur_pdf(np.array([1.0]), ratio=-1.0)


class TestMPBounds:
    """Tests for MP bound computation."""

    def test_bounds_ordering(self) -> None:
        """λ₋ should always be less than λ₊."""
        for q in [2.0, 5.0, 10.0, 100.0]:
            lm, lp = mp_bounds(q)
            assert lm < lp

    def test_known_values(self) -> None:
        """Check bounds for q=4, σ²=1 (well-known case)."""
        lm, lp = mp_bounds(4.0, sigma_sq=1.0)
        assert abs(lm - 0.25) < 0.01
        assert abs(lp - 2.25) < 0.01


class TestDenoiseCorrelation:
    """Tests for the full denoising pipeline."""

    def test_output_shape(
        self, sample_correlation: tuple[np.ndarray, float]
    ) -> None:
        """Denoised matrix should have same shape as input."""
        corr, ratio = sample_correlation
        denoised = denoise_correlation(corr, ratio)
        assert denoised.shape == corr.shape

    def test_unit_diagonal(
        self, sample_correlation: tuple[np.ndarray, float]
    ) -> None:
        """Denoised correlation matrix should have 1s on the diagonal."""
        corr, ratio = sample_correlation
        denoised = denoise_correlation(corr, ratio)
        np.testing.assert_allclose(np.diag(denoised), 1.0, atol=1e-6)

    def test_symmetry(
        self, sample_correlation: tuple[np.ndarray, float]
    ) -> None:
        """Denoised matrix should be symmetric."""
        corr, ratio = sample_correlation
        denoised = denoise_correlation(corr, ratio)
        np.testing.assert_allclose(denoised, denoised.T, atol=1e-10)

    def test_fewer_signal_eigenvalues(
        self, sample_correlation: tuple[np.ndarray, float]
    ) -> None:
        """Denoised matrix should have fewer large eigenvalues than raw."""
        corr, ratio = sample_correlation
        denoised = denoise_correlation(corr, ratio)

        raw_eigs = np.sort(np.linalg.eigvalsh(corr))[::-1]
        clean_eigs = np.sort(np.linalg.eigvalsh(denoised))[::-1]

        # The denoised eigenvalue spread should be smaller
        assert np.std(clean_eigs) < np.std(raw_eigs)


class TestEigenportfolioWeights:
    """Tests for portfolio weight extraction."""

    def test_weights_sum(
        self, sample_correlation: tuple[np.ndarray, float]
    ) -> None:
        """Absolute weights should sum to approximately 1."""
        corr, ratio = sample_correlation
        denoised = denoise_correlation(corr, ratio)
        weights = eigenportfolio_weights(denoised, n_components=1)
        assert abs(np.sum(np.abs(weights[0])) - 1.0) < 1e-10

    def test_multiple_components(
        self, sample_correlation: tuple[np.ndarray, float]
    ) -> None:
        """Should return correct number of component portfolios."""
        corr, ratio = sample_correlation
        denoised = denoise_correlation(corr, ratio)
        weights = eigenportfolio_weights(denoised, n_components=3)
        assert weights.shape == (3, corr.shape[0])
