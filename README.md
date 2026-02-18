# Eigenportfolio via Random Matrix Theory

Denoise sample correlation matrices using the Marchenko–Pastur law to separate signal from noise eigenvalues, then construct eigenportfolios with stable, low-turnover weights.

<p align="center">
  <img src="figures/fig1_eigenvalue_spectrum.png" width="680" alt="Eigenvalue spectrum vs Marchenko–Pastur density">
</p>

## Overview

Sample correlation matrices estimated from finite return histories are noisy. In a universe of *N* assets observed over *T* days, when the ratio *q = T/N* is not large, a significant fraction of the eigenvalue spectrum reflects estimation noise rather than genuine cross-sectional structure.

Random Matrix Theory provides an exact characterization of this noise: the Marchenko–Pastur distribution describes the expected eigenvalue density of a purely random correlation matrix. Eigenvalues exceeding the theoretical upper bound λ₊ carry statistically significant information — everything below is noise.

This project implements the full pipeline: estimate the sample correlation matrix, compare its spectrum to the MP law, clip noise eigenvalues, reconstruct a denoised matrix, and extract eigenportfolios. The key practical result is that RMT-denoised portfolios exhibit lower turnover at rebalance, because the weights are no longer responding to noise fluctuations.

## Mathematical Framework

The Marchenko–Pastur density for ratio *q = T/N* and noise variance σ² is:

$$f_{\text{MP}}(\lambda) = \frac{q}{2\pi\sigma^2} \frac{\sqrt{(\lambda_+ - \lambda)(\lambda - \lambda_-)}}{\lambda}$$

with support bounds:

$$\lambda_{\pm} = \sigma^2 \left(1 \pm \frac{1}{\sqrt{q}}\right)^2$$

Eigenvalues λ > λ₊ are classified as signal; the rest are replaced by their average to produce a denoised correlation matrix C̃ = V Λ̃ Vᵀ.

## Results

### Eigenvalue Spectrum

| Metric | Value |
|--------|-------|
| Universe | 430 assets, 2520 days |
| T/N ratio | 5.86 |
| MP upper bound (λ₊) | 1.997 |
| Signal eigenvalues | 11 |
| Noise eigenvalues | 419 |
| Largest eigenvalue | 102.22 (market factor) |

The bulk of the eigenvalue spectrum (97.4%) falls within the Marchenko–Pastur bounds and carries no reliable information for portfolio construction.

### Turnover Analysis

<p align="center">
  <img src="figures/fig2_turnover_analysis.png" width="680" alt="Portfolio turnover: raw vs RMT-denoised">
</p>

| Metric | Raw | Denoised | Δ |
|--------|-----|----------|---|
| Mean monthly turnover | 0.0385 | 0.0353 | −8.4% |

Rolling 1-year window, monthly rebalancing, 100-asset subset by variance. Denoising consistently reduces turnover by removing the noise-driven component of weight fluctuations.

## Quick Start

```bash
git clone https://github.com/keeganratner/eigenportfolio-rmt.git
cd eigenportfolio-rmt
pip install -e ".[dev]"

# Generate synthetic data
python scripts/generate_synthetic_data.py

# Run the full pipeline
python -m eigenportfolio_rmt

# Run tests
pytest

# Explore interactively
jupyter lab notebooks/demo.ipynb
```

## Project Structure

```
eigenportfolio-rmt/
├── src/eigenportfolio_rmt/
│   ├── core.py         # MP density, denoising, eigenportfolio weights
│   ├── data.py         # Data loading and correlation computation
│   ├── plotting.py     # All visualizations (Warm Minimal style)
│   ├── style.py        # Shared color palette and rcParams
│   └── utils.py        # PSD enforcement, rolling correlations
├── scripts/
│   └── generate_synthetic_data.py  # Sector-structured factor model
├── tests/              # pytest suite with synthetic data fixtures
├── notebooks/
│   └── demo.ipynb      # Full walkthrough
├── figures/            # Rendered plots
└── data/
    └── processed/      # Daily returns CSV (generated)
```

## Data

Returns are generated from a sector-structured factor model calibrated to S&P 500 empirical statistics:

- **Market factor**: daily vol ~0.8%, average beta ~0.8
- **11 GICS sector factors**: capturing cross-sector correlation structure
- **Idiosyncratic noise**: mean daily vol ~1.2%, calibrated to produce realistic pairwise correlations (~0.22 average)

Run `python scripts/generate_synthetic_data.py` to regenerate. The script prints diagnostic statistics for verification.

## References

1. Marchenko, V.A. & Pastur, L.A. (1967). "Distribution of eigenvalues for some sets of random matrices." *Mathematics of the USSR-Sbornik*, 1(4), 457.
2. Laloux, L., Cizeau, P., Bouchaud, J.P. & Potters, M. (1999). "Noise dressing of financial correlation matrices." *Physical Review Letters*, 83(7), 1467. [arXiv:cond-mat/9810255](https://arxiv.org/abs/cond-mat/9810255)
3. Bun, J., Bouchaud, J.P. & Potters, M. (2017). "Cleaning large correlation matrices: tools from Random Matrix Theory." *Physics Reports*, 666, 1-109. [arXiv:1610.08104](https://arxiv.org/abs/1610.08104)

---
