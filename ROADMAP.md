# Roadmap and status (handoff notes)

*Last update: 2026-11-22. Read this first when resuming work.*

## Paper structure (final)

1. **The correlation risk premium, 1996–2025.** Implied vs subsequently realized correlation, by period, maturity and VIX regime.
2. **The basic dispersion trade on listed contracts.** Short SPX straddle, long top-20 straddles, delta-hedged, held to expiry; returns before and after costs, implementation choices, factor regressions.
3. **Risks.** Tail distribution, stress episodes, worst tranches, risks not captured by the backtest.
4. **Proposed strategy.** Correlation-weighted trade sized by richness (IC minus walk-forward HAR forecast) net of the entry-day cost hurdle; full methodology and formulas.
5. **Investors vs market makers.** Results at mid and with 25%, 50% and 100% of the spread paid.
6. **Correlation swaps.** Synthetic short swap, break-even dealer margin, richness rule.
7. **Machine learning.** Walk-forward ridge regression and gradient boosting.
8. **Appendix: pre-registered test.** Original rule and final trade, tested once on 2011–2025, both dropped.

## Status

| Item | Status |
|---|---|
| Data | Complete (CRSP, IvyDB standardized options, vol surfaces, listed option quotes, zero curve, Fama–French). |
| Analysis | Complete for all sections above (scripts and reports listed in `README.md`). |
| Paper | `paper/main.tex` (public, single author) compiles to `paper/main.pdf`. Co-authored versions are kept outside the repository. |
| Optional extensions | Cboe COR3M cross-check; Marshall (2009) replication; Linders–Schoutens implied correlation from member smiles; sector-ETF long leg (needs a new WRDS extraction). |

## How to rebuild the working data

The raw files are in a local `data_raw/` folder (licensed, not in git). Stage them into the session, then:

```
python -m src.build_data RAW_DIR DATA_DIR
python -m src.validate_data RAW_DIR DATA_DIR
python -m src.signals DATA_DIR
python -m src.forecast DATA_DIR results
python -m src.simple_dispersion DATA_DIR results
python -m src.simple_dispersion_report DATA_DIR RAW_DIR results
```

Intermediate files are pickles: this environment has no parquet engine.

## WRDS access notes

- **Library access.** Through the Bocconi OpenAthens proxy, in the desktop app's built-in browser. Web query forms only.
  - Code lists are limited to 4096 characters: upload a file instead.
  - Date pickers: set the end date before the start date.
  - Downloads can stay as hidden temp files in Downloads: check them with `gzip -t`.
  - The library account is shared, so other users' queries appear in the query list.
- **IvyDB US** covers 1996-01-04 to 2025-08-29. IvyDB Europe is not licensed.
- **Personal account**: active since 2026-11-13. Needed for Python/JupyterHub, i.e. for the listed-option extraction (`notebooks/01_estrazione_ivydb_us.ipynb`, two-step contract selection).
