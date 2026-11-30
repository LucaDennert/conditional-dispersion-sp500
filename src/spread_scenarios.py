"""Results from mid without transaction costs to all costs.

Costs: hedge fees (1 bp stocks / 0.5 bp index of traded hedge notional), hedge bid/ask spread
(CRSP closing quotes for stocks, one E-mini tick for the index), option bid/ask spread.
Scenarios (key = fraction f of the option half-spread paid):
  "No costs"  everything at mid, no fees: the standard gross result
  f = 0       hedge fees and hedge spread paid, options at mid
  f = 0.25, 0.5, 1  hedge costs paid and a fraction f of the option half-spread (1 = all costs)
For the proposed strategy the cost hurdle is recomputed with the same costs.
Run: python -m src.spread_scenarios DATA_DIR RESULTS_DIR
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ladder import ladder_daily, to_monthly
from src.richness import entry_costs
from src.stats import block_bootstrap_ci, max_drawdown, sharpe

FS = [1.0, 0.5, 0.25, 0.0, -1.0]          # -1.0 = no costs at all


def ck(f):
    return dict(spread_mult=0.0, hedge_mult=0.0) if f < 0 else dict(spread_mult=f, hedge_mult=1.0)


def main(data: Path, res: Path):
    T = pickle.load(open(data / "tranches_expiry.pkl", "rb"))
    T10 = pickle.load(open(data / "tranches_obj.pkl", "rb"))
    sig = pd.read_pickle(data / "signals_monthly.pkl")
    spx = pd.read_pickle(data / "spx_daily.pkl")
    fc = pd.read_pickle(data / "richness_signal.pkl")
    tc = pd.read_pickle(data / "tranche_costs.pkl")
    cal = spx.index
    sq = lambda t: float(np.sqrt(max(sig.ic.get(t, np.nan), 0.0)))
    one = lambda t: 1.0

    rows = []
    specs = {
        "Vega-neutral, top-20, to expiry": (T, dict(top=20)),
        "Correlation-weighted, top-20, to expiry": (T, dict(top=20, long_mult="sq")),
        "Vega-neutral, top-20, exit 10 days early": (T10, dict(top=20)),
    }
    for name, (TT, kw) in specs.items():
        for f in FS:
            vals = {}
            for t in TT.entries():
                k = dict(kw)
                if k.get("long_mult") == "sq":
                    k["long_mult"] = sq(t)
                vals[t] = TT.daily(t, **ck(f), **k).sum()
            x = pd.Series(vals)
            lo, hi = block_bootstrap_ci(x.values, np.mean, block=3)
            k2 = dict(kw); 
            if k2.get("long_mult") == "sq":
                k2["long_mult"] = sq
            D, X, _ = ladder_daily(TT, None, "1996-01-01", "2025-08-29", cal, **ck(f), **k2)
            m = to_monthly(D)["pnl"]
            rows.append({"strategy": name, "f": f, "mean": x.mean(), "ci_lo": lo, "ci_hi": hi,
                         "mean_2011_2025": x.loc["2011":].mean(), "sharpe": sharpe(m.values), "maxDD": max_drawdown(m.values)})
    # short SPX straddle alone
    for f in FS:
        x = pd.Series({t: T.daily(t, top=20, **ck(f), legs=True)["short"].sum() for t in T.entries()})
        lo, hi = block_bootstrap_ci(x.values, np.mean, block=3)
        D, X, _ = ladder_daily(T, None, "1996-01-01", "2025-08-29", cal, top=20, **ck(f))
        m = to_monthly(D)["short"]
        rows.append({"strategy": "Short SPX straddle alone", "f": f, "mean": x.mean(), "ci_lo": lo, "ci_hi": hi,
                     "mean_2011_2025": x.loc["2011":].mean(), "sharpe": sharpe(m.values), "maxDD": max_drawdown(m.values)})
    tab = pd.DataFrame(rows).set_index(["strategy", "f"])

    # proposed strategy with scenario-consistent hurdle (2000-2025 walk-forward window)
    conv = (2 * tc.sigma_I / tc.cross).reindex(fc.index)
    ent = entry_costs(T, 20, sq).reindex(fc.index)
    hedge = fc["exp_hedge_sqrt(IC)"]
    prow = []
    a, b = fc.index[0], "2025-08-29"
    for f in FS:
        c = (max(f, 0) * ent + (0 if f < 0 else 1) * hedge) / 100 * conv
        size = ((fc.richness - c) / fc.rmse).clip(lower=0, upper=1)
        D, X, n = ladder_daily(T, size, a, b, cal, top=20, long_mult=sq, **ck(f))
        Db, Xb, _ = ladder_daily(T, None, a, b, cal, top=20, long_mult=sq, **ck(f))
        m, mb = to_monthly(D)["pnl"], to_monthly(Db)["pnl"]
        lo, hi = block_bootstrap_ci(m.values, sharpe, block=3)
        prow.append({"f": f, "avg_vega": float(X.mean()), "mean_month": float(m.mean()), "per_unit_vega": float(m.mean() / X.mean()),
                     "sharpe": sharpe(m.values), "sh_lo": lo, "sh_hi": hi, "maxDD": max_drawdown(m.values),
                     "always_mean_month": float(mb.mean()), "always_sharpe": sharpe(mb.values), "always_maxDD": max_drawdown(mb.values),
                     "share_traded": float((size > 0).mean()), "hurdle_mean": float(c.mean())})
    prop = pd.DataFrame(prow).set_index("f")
    txt = ("## Per-tranche net P&L (vol pts per unit vega) by fraction f of the half-spread paid; full sample 1996-2025; ladder Sharpe and max DD\n"
           + tab.round(3).to_string()
           + "\n\n## Proposed strategy (2000-2025) with hurdle recomputed for each f\n" + prop.round(3).to_string())
    (res / "spread_scenarios_report.txt").write_text(txt + "\n")
    pickle.dump({"tab": tab, "prop": prop}, open(data / "spread_scenarios_out.pkl", "wb"))
    print(txt)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, c in [("Short SPX straddle alone", "C3"), ("Correlation-weighted, top-20, to expiry", "C0"),
                    ("Vega-neutral, top-20, to expiry", "C2"), ("Vega-neutral, top-20, exit 10 days early", "C7")]:
        d = tab.loc[name]
        d = d.loc[[-1.0, 0.0, 0.25, 0.5, 1.0]]
        xs = [0, 1, 2, 3, 4]
        ax.plot(xs, d["mean"], marker="o", color=c, label=name)
        ax.fill_between(xs, d["ci_lo"], d["ci_hi"], color=c, alpha=0.12)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(xs); ax.set_xticklabels(["Mid,\nno costs", "Hedge costs,\noptions at mid", "+ 1/4 option\nspread",
                                           "+ 1/2 option\nspread", "All costs"], fontsize=7.5)
    ax.set_ylabel("P&L per tranche (vol pts per unit vega)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(res / "fig_spread_scenarios.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
