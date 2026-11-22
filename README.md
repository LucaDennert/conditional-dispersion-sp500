# Who Earns the Correlation Risk Premium? Dispersion Trading on the S&P 500, 1996–2025

S&P 500 index options consistently price more correlation among the index members than is later realized. This repository measures that correlation risk premium with thirty years of listed option quotes. It then asks who can actually earn it with a dispersion trade (short index volatility, long volatility on the members): an investor who pays the bid/ask spread, or a market-making desk that trades close to mid.

- **Paper:** [`paper/main.pdf`](paper/main.pdf) (LaTeX sources in `paper/`).
- **Pre-registration:** [`PREREGISTRATION.md`](PREREGISTRATION.md), committed before any result was computed, with dated amendments.
- **Data:** OptionMetrics IvyDB US and CRSP via WRDS, January 1996 to August 2025. The data are licensed and are not included. `notebooks/01_estrazione_ivydb_us.ipynb` reproduces the extraction for anyone with WRDS access.

## Main results

| | Investor (full spread) | Desk at mid |
|---|---|---|
| Correlation risk premium (3M) | 8.5 correlation points, 95% CI 6.5–10.5 | same |
| Vega-neutral dispersion, top-20, held to expiry | 0.31 vol pts per tranche (not significant) | 1.16 |
| Correlation-weighted (long leg × √IC), top-20, held to expiry | 0.57 (CI 0.21–0.94), Sharpe 0.51 | 1.24, Sharpe 1.09 |
| Short SPX straddle alone | 1.45, Sharpe 0.71 | 1.80 |

Vol points per quarterly tranche per unit of vega, 1996–2025.

- **Tails.** In the 2008 and 2020 crashes the correlation-weighted trade lost 1.6 and 3.0 vol points per unit of vega budget. A short SPX straddle lost 25 and 24.
- **Proposed strategy.** Each tranche is sized by richness (implied correlation minus a walk-forward HAR forecast) net of the day's spreads. It halves the capital used and the drawdown, but earns the same per unit of risk as trading every month.
- **Machine learning.** Walk-forward ridge regression and gradient boosting fail out of sample.
- **Correlation swaps.** A simulated short swap breaks even at a dealer margin of 8.5 correlation points, but only 4.8 since 2020. For swaps, the richness signal does improve results.
- **Pre-registered timing test (2011–2025).** Dropped; see `results/kill_test_report.txt`.

## Structure

```
paper/      LaTeX paper (main.tex = public version), figures, bibliography
src/        all analysis code (see pipeline below)
results/    aggregated tables, reports and figures only
notebooks/  WRDS extraction notebook
```

## Pipeline

Run from the repository root with `DATA` = working-data folder and `RAW` = raw WRDS extracts. Intermediate files are pickles.

| Step | Script | Output |
|---|---|---|
| Panel data, signals, forecast | `src/build_data.py`, `src/signals.py`, `src/forecast.py` | weights, implied/realized correlation, HAR forecast |
| Correlation risk premium | `src/premium.py` | `results/premium_report.txt` |
| Contract selection and quotes | `src/select_contracts.py`, `src/listed_paths.py` | listed straddles and daily quotes |
| P&L engine | `src/listed_engine.py DATA [exit10\|expiry]`, `src/tranches.py`, `src/ladder.py` | daily P&L per straddle and tranche |
| Basic trade, costs, tails, stress | `src/basic_trade.py` | `results/basic_trade_report.txt` |
| Proposed (richness) strategy | `src/richness.py`, `src/proposed_strategy.py` | `results/richness_report.txt`, `results/proposed_strategy.json` |
| Investor vs market maker | `src/spread_scenarios.py` | `results/spread_scenarios_report.txt` |
| Correlation swaps | `src/corr_swap.py` | `results/corr_swap_report.txt` |
| Machine learning | `src/ml_walkforward.py` | `results/ml_walkforward_report.txt` |
| Pre-registered test | `src/cost_corr.py`, `src/part4_model.py`, `src/kill_test.py` | `results/kill_test_report.txt` |
| Stylized check (standardized vols) | `src/simple_dispersion.py`, `src/simple_dispersion_report.py` | `results/SIMPLE_DISPERSION.md` |
