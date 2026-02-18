# Data

## Synthetic Returns

Daily returns generated from a sector-structured factor model calibrated to S&P 500 empirical statistics.

**Date range**: 2014-01-02 to 2023-08-30
**Frequency**: Daily (business days)
**Assets**: 430 (distributed across 11 GICS sectors)

## Files

- `processed/daily_returns.csv` — Synthetic daily returns. Columns are asset identifiers (SECTOR_NNN format), index is date.

## Generation

The factor model follows:

$$r_{i,t} = \beta_i^m f_t^m + \beta_i^s f_t^s + \epsilon_{i,t}$$

where $f^m$ is the market factor, $f^s$ is the sector factor, and $\epsilon$ is idiosyncratic noise.

Run `python scripts/generate_synthetic_data.py` to regenerate. The script prints diagnostic statistics including T/N ratio, number of signal eigenvalues, mean correlation, and annualized volatility.

## Calibration Targets

| Statistic | Target | Actual |
|-----------|--------|--------|
| T/N ratio | ~5–6 | 5.86 |
| Signal eigenvalues | 8–12 | 11 |
| Mean pairwise correlation | ~0.20–0.30 | 0.22 |
| Annualized volatility (median) | ~20–25% | 22.85% |
