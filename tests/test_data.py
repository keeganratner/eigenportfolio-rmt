"""Tests for data loading and correlation computation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eigenportfolio_rmt.data import compute_correlation_matrix


class TestComputeCorrelation:
    """Tests for correlation matrix computation."""

    def test_shape_and_diagonal(self) -> None:
        """Output should be (N, N) with unit diagonal."""
        rng = np.random.default_rng(99)
        returns = pd.DataFrame(
            rng.standard_normal((200, 10)),
            index=pd.bdate_range("2020-01-01", periods=200),
            columns=[f"ASSET_{i}" for i in range(10)],
        )
        corr, ratio = compute_correlation_matrix(returns)
        assert corr.shape == (10, 10)
        np.testing.assert_allclose(np.diag(corr), 1.0, atol=1e-10)
        assert ratio == 20.0

    def test_ratio_computation(self) -> None:
        """T/N ratio should equal rows / columns."""
        rng = np.random.default_rng(99)
        returns = pd.DataFrame(
            rng.standard_normal((500, 25)),
            index=pd.bdate_range("2020-01-01", periods=500),
            columns=[f"A{i}" for i in range(25)],
        )
        _, ratio = compute_correlation_matrix(returns)
        assert ratio == 20.0
