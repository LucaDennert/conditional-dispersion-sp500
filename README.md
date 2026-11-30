# Who Earns the Correlation Risk Premium? Dispersion Trading on the S&P 500, 1996–2025

S&P 500 index options consistently price more correlation among the index members than is later realized. This repository measures that correlation risk premium with thirty years of listed option quotes. It then asks who can actually earn it with a dispersion trade (short index volatility, long volatility on the members): an investor who pays the bid/ask spread, or a market-making desk that trades close to mid.

- **Paper:** [`paper/main.pdf`](paper/main.pdf) (LaTeX sources in `paper/`).
- **Pre-registration:** [`PREREGISTRATION.md`](PREREGISTRATION.md), committed before any result was computed, with dated amendments.
- **Data:** OptionMetrics IvyDB US and CRSP via WRDS, January 1996 to August 2025. The data are licensed and are not included. `notebooks/01_estrazione_ivydb_us.ipynb` reproduces the extraction for anyone with WRDS access.

## Main results

Every result is reported first at mid (option spreads not paid, hedging costs paid), then for an investor paying the full quoted spread.

| | Desk at mid | Investor (full spread) |
|---|---|---|
| Correlation risk premium (3M) | 8.5 correlation points, 95% CI 6.5–10.5 | same |
| Correlation-weighted (long leg × √IC), top-20, held to expiry | 1.24 (CI 0.86–1.63), Sharpe 1.09 | 0.57 (CI 0.21–0.94), Sharpe 0.51 |
| Vega-neutral dispersion, top-20, held to expiry | 1.16, Sharpe 0.76 | 0.31 (not significant), Sharpe 0.20 |
| Short SPX straddle alone | 1.80, Sharpe 0.87 | 1.45, Sharpe 0.71 |

Vol points per quarterly tranche per unit of vega, 1996–2025; Sharpe ratios of the monthly ladder.

- **Tails.** In the Lehman and Covid windows the correlation-weighted trade made +0.1 and −2.3 vol points per unit of vega budget at mid (−1.6 and −3.0 for the investor). A short SPX straddle lost 24 and 23 at mid, 25 and 24 for the investor.
- **Proposed strategy.** Each tranche is sized by richness (implied correlation minus a walk-forward HAR forecast) net of the day's cost. Sharpe 0.75 at mid (0.82 trading every month), 0.23 for the investor (0.26): it uses less capital but earns the same per unit of risk.
- **Simple level rules.** Trading only when implied correlation is above its historical mean or 75th percentile, or above the historical median or 75th percentile of realized correlation, does not beat trading every month, at mid or for the investor. Above the mean a tranche earns more (1.18 vs 0.76 at mid) but the Sharpe ratio falls (0.81 vs 0.88); 75th-percentile rules are clearly worse.
- **Machine learning.** Walk-forward ridge regression and gradient boosting fail out of sample, at mid and for the investor.
- **Correlation swaps.** A simulated short swap breaks even at a dealer margin of 8.5 correlation points, but only 4.8 since 2020. Here timing works: selling only when implied correlation exceeds its historical 75th percentile raises the average payoff from 7.2 to 13.1 correlation points and halves the worst loss (−17 vs −35).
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
| Mid-first tables and figures | `src/mid_tables.py`, `src/mid_figures.py` | `results/mid_tables_report.txt` |
| Level rules (IC vs historical IC / RC thresholds) | `src/ic_threshold.py` | `results/ic_threshold_report.txt` |
| Investor vs market maker | `src/spread_scenarios.py` | `results/spread_scenarios_report.txt` |
| Correlation swaps | `src/corr_swap.py` | `results/corr_swap_report.txt` |
| Machine learning | `src/ml_walkforward.py DATA RES [fs]` | `results/ml_walkforward_report.txt`, `results/ml_walkforward_mid_report.txt` |
| Pre-registered test | `src/cost_corr.py`, `src/part4_model.py`, `src/kill_test.py` | `results/kill_test_report.txt` |
| Stylized check (standardized vols) | `src/simple_dispersion.py`, `src/simple_dispersion_report.py` | `results/SIMPLE_DISPERSION.md` |
