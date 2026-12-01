# Who Earns the Correlation Risk Premium? Dispersion Trading on the S&P 500, 1996–2025

S&P 500 index options consistently price more correlation among the index members than is later realized. This repository measures that correlation risk premium with thirty years of listed option quotes. It then asks who can actually earn it with a dispersion trade (short index volatility, long volatility on the members): an investor who pays the bid/ask spread, or a market-making desk that trades close to mid.

- **Paper:** [`paper/main.pdf`](paper/main.pdf) (LaTeX sources in `paper/`).
- **Pre-registration:** [`PREREGISTRATION.md`](PREREGISTRATION.md), committed before any result was computed, with dated amendments.
- **Data:** OptionMetrics IvyDB US and CRSP via WRDS, January 1996 to August 2025. The data are licensed and are not included. `notebooks/01_estrazione_ivydb_us.ipynb` reproduces the extraction for anyone with WRDS access.

## Main results

Every result is reported at mid with no transaction costs, and with all costs. The costs considered, and no others: hedge fees (1 bp of traded notional for stocks, 0.5 bp for index futures), the bid/ask spread on the daily delta hedge (CRSP closing quotes; one E-mini tick for the index), and the bid/ask spread on the options.

| Vol pts per quarterly tranche, 1996–2025 | Mid, no costs | All costs |
|---|---|---|
| Correlation risk premium (3M) | 8.5 correlation points, 95% CI 6.5–10.5 | — |
| Correlation-weighted (long leg × √IC), top-20, held to expiry | 1.38 (CI 1.00–1.77), Sharpe 1.21 | −0.16 (CI −0.49–0.19), Sharpe −0.14 |
| Vega-neutral dispersion, top-20, held to expiry | 1.35, Sharpe 0.88 | −0.85 (significant), Sharpe −0.56 |
| Short SPX straddle alone | 1.86, Sharpe 0.90 | 1.35, Sharpe 0.66 |

Sharpe ratios of the monthly ladder.

- **Costs.** Per correlation-weighted tranche: hedge fees 0.14, hedge spread 0.73 (2.32 in 1996–2002, 0.24 from 2003), option spread 0.67. About 1.5 vol points in total, as much as the premium the trade earns at mid. Over 2003–2025 alone: 0.84 at mid, −0.08 with all costs.
- **Tails.** In the Lehman and Covid windows the correlation-weighted trade made +0.3 and −2.2 vol points per unit of vega budget at mid. A short SPX straddle lost 24 and 23.
- **Simple level rules** (IC above its historical mean or 75th percentile, or above the historical median or 75th percentile of realized correlation): no improvement at mid (Sharpe 0.91, 0.39, 1.02, 0.93 vs 1.01 every month). With all costs the historical-mean rule breaks even (Sharpe 0.04 vs −0.17, p = 0.10).
- **1996–2000 is an outlier**: the correlation-weighted trade earned 3.98 per tranche at mid then, 0.75–0.99 in every later sub-period; excluding it, 0.85 at mid.
- **Historical P&L at today's costs** (2023–2025 median spreads, same fees): correlation-weighted 0.80 per tranche over 1996–2025, but 0.28 (CI −0.03 to 0.61, not significant) excluding 1996–2000.
- **Proposed strategy** (richness sizing with a cost hurdle): Sharpe 0.87 at mid (0.96 every month); with all costs −0.02 (−0.15 every month), not significant.
- **EWMA forecast of realized correlation** (λ = 0.94, 0.97, 0.985): worse than HAR on its own (RMSE 12.8–13.7 vs 11.4 corr. points); EWMA + IC matches HAR (Sharpe 0.87 at mid); no variant is significantly better with all costs.
- **Machine learning.** Walk-forward ridge regression and gradient boosting fail out of sample.
- **Correlation swaps.** Break-even dealer margin 8.5 correlation points (4.8 since 2020). Selling only when IC exceeds its historical 75th percentile raises the average payoff from 7.2 to 13.1 and halves the worst loss.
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
| EWMA forecast robustness | `src/ewma_forecast.py` | `results/ewma_forecast_report.txt` |
| Historical P&L at today's costs | `src/today_costs.py` | `results/today_costs_report.txt` |
| Hedge bid/ask spread | `src/hedge_spread.py DATA RAW` | column `hsp` in the engine legs |
| Tables at mid and with all costs, cost decomposition, figures | `src/mid_tables.py`, `src/mid_figures.py`, `src/paper_tables.py` | `results/mid_tables_report.txt`, `results/key_numbers.json`, `paper/tables/` |
| Level rules (IC vs historical IC / RC thresholds) | `src/ic_threshold.py` | `results/ic_threshold_report.txt` |
| Investor vs market maker | `src/spread_scenarios.py` | `results/spread_scenarios_report.txt` |
| Correlation swaps | `src/corr_swap.py` | `results/corr_swap_report.txt` |
| Machine learning | `src/ml_walkforward.py DATA RES [fs]` | `results/ml_walkforward_report.txt`, `results/ml_walkforward_mid_report.txt` |
| Pre-registered test | `src/cost_corr.py`, `src/part4_model.py`, `src/kill_test.py` | `results/kill_test_report.txt` |
| Stylized check (standardized vols) | `src/simple_dispersion.py`, `src/simple_dispersion_report.py` | `results/SIMPLE_DISPERSION.md` |
