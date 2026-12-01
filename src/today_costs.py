"""Historical P&L of the basic trade charged at today's costs, and the effect of the 1996-2000 period.

Today's costs = median costs of the last part of the sample (entries 2023-01 to 2025-08), applied to every tranche:
    option half-spread  median entry half-spread of the top-20 stock straddles and of the SPX straddle (vol points)
    hedge spread        median half-spread of the traded hedge notional (bp), stocks and index separately
    hedge fees          unchanged (1 bp stocks, 0.5 bp index)
Each historical tranche keeps its own mid P&L and its own traded hedge notional; only the price of trading changes.
Run: python -m src.today_costs DATA_DIR RESULTS_DIR
"""
import copy
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.basic_trade import sharpe_tranche
from src.stats import block_bootstrap_ci

TODAY = ("2023-01-01", "2025-08-31")
BP = np.array([0.5e-4, 1e-4])
PERIODS = {"Full sample, 1996-2025": ("1996", "2025"), "Excluding 1996-2000 (2001-2025)": ("2001", "2025"),
           "1996-2000 only": ("1996", "2000"), "2011-2025": ("2011", "2025")}


def leg_costs(T):
    rows = []
    for t in T.entries():
        E = T.E[t]
        k = (E["rank"] >= 0) & (E["rank"] < 20)
        bp = np.where(E["rank"] < 0, BP[0], BP[1])
        notional = E["hc"].sum(1) / bp
        hsp = E["hsp"].sum(1)
        rows.append(dict(t=t, hs_spx=E["hs"][0, 0], hs_stk=np.nanmedian(E["hs"][k, 0]),
                         hsr_spx=hsp[0] / notional[0], hsr_stk=np.nansum(hsp[k]) / np.nansum(notional[k])))
    return pd.DataFrame(rows).set_index("t")


def today_object(T, c):
    """Copy of the tranche object with every leg charged today's median spreads."""
    T2 = copy.copy(T)
    T2.E = {}
    for t, E in T.E.items():
        E2 = dict(E)
        spx = (E["rank"] < 0)[:, None]
        E2["hs"] = np.where(spx, c["hs_spx"], c["hs_stk"]) * np.ones_like(E["hs"])
        bp = np.where(spx, BP[0], BP[1])
        E2["hsp"] = E["hc"] / bp * np.where(spx, c["hsr_spx"], c["hsr_stk"])
        T2.E[t] = E2
    return T2


def main(data: Path, res: Path):
    T = pickle.load(open(data / "tranches_expiry.pkl", "rb"))
    sig = pd.read_pickle(data / "signals_monthly.pkl")
    sq = lambda t: float(np.sqrt(max(sig.ic.get(t, np.nan), 0.0)))
    lc = leg_costs(T)
    today = lc.loc[TODAY[0]:TODAY[1]].median()
    by_year = lc.groupby(lc.index.year).median()
    T2 = today_object(T, today)

    def series(TT, f, cw=False, leg="pnl"):
        return pd.Series({t: TT.daily(t, top=20, long_mult=sq(t) if cw else 1.0, spread_mult=f, hedge_mult=f, legs=True)[leg].sum()
                          for t in TT.entries()})

    S = {}
    for key, cw, leg in [("vn", False, "pnl"), ("cw", True, "pnl"), ("short", False, "short")]:
        S[(key, "mid")] = series(T, 0.0, cw, leg)
        S[(key, "hist")] = series(T, 1.0, cw, leg)
        S[(key, "today")] = series(T2, 1.0, cw, leg)

    rows = []
    for key, name in [("cw", "Dispersion, correlation-weighted"), ("vn", "Dispersion, vega-neutral"), ("short", "Short SPX straddle alone")]:
        for per, (a, b) in PERIODS.items():
            r = {"strategy": name, "period": per}
            for c in ["mid", "hist", "today"]:
                x = S[(key, c)].loc[a:b]
                lo, hi = block_bootstrap_ci(x.values, np.mean, block=3)
                r.update({c: x.mean(), f"{c}_lo": lo, f"{c}_hi": hi, f"{c}_sh": sharpe_tranche(x.values)})
            r["n"] = len(S[(key, "mid")].loc[a:b])
            rows.append(r)
    tab = pd.DataFrame(rows).set_index(["strategy", "period"])

    out = {"today_costs": today.to_dict(), "by_year": by_year, "table": tab, "series": S}
    pickle.dump(out, open(data / "today_costs_out.pkl", "wb"))
    with open(res / "today_costs_report.txt", "w") as f:
        f.write("Median costs by entry year (top-20 stocks, SPX): option half-spread in vol points, hedge half-spread in bp\n")
        f.write((by_year * pd.Series({"hs_spx": 1, "hs_stk": 1, "hsr_spx": 1e4, "hsr_stk": 1e4})).round(3).to_string() + "\n\n")
        f.write(f"Today's costs (median of entries {TODAY[0]} to {TODAY[1]}): option half-spread SPX {today.hs_spx:.3f}, "
                f"stocks {today.hs_stk:.3f} vol points; hedge half-spread SPX {1e4 * today.hsr_spx:.2f} bp, "
                f"stocks {1e4 * today.hsr_stk:.2f} bp; fees unchanged\n\n")
        f.write("Mean P&L per tranche (vol points per unit vega) at mid, with historical costs and with today's costs\n")
        f.write(tab.round(3).to_string() + "\n")
    print(open(res / "today_costs_report.txt").read())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
