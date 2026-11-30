"""Simple level rules: open a full tranche only when implied correlation is high (vs past IC or past realized correlation).

Rules (3M implied correlation IC_t on the entry date):
  full-sample mean / 75th percentile   thresholds computed on 1996-2025 (look-ahead, in-sample benchmark)
  historical mean / 75th percentile    thresholds computed on IC_{t0..t-1} only (tradable; needs 36 months)
Trade: correlation-weighted top-20 dispersion held to expiry (vega-neutral as robustness).
Common evaluation window: first month with a historical threshold (Apr 1999) to Aug 2025.
Results at mid first, then for an investor paying the full spread. Also short correlation swap payoffs.
Run: python -m src.ic_threshold DATA_DIR RESULTS_DIR
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ladder import ladder_daily, to_monthly
from src.stats import block_bootstrap_ci, block_bootstrap_sharpe_diff, max_drawdown, sharpe

MIN_OBS = 36
FS = {"mid": 0.0, "investor": 1.0}
CRASH = {"Lehman": ("2008-09-01", "2008-11-30"), "Covid": ("2020-02-15", "2020-04-15")}


def thresholds(ic, rc):
    """Thresholds for IC_t. IC-based: distribution of past implied correlation (t0..t-1).
    RC-based: distribution of realized correlation (63-day window ending at each past entry date, up to t)."""
    past = ic.shift(1)
    rc = rc.reindex(ic.index)
    return {
        "Full-sample IC mean": pd.Series(ic.mean(), index=ic.index),
        "Full-sample IC 75th pct": pd.Series(ic.quantile(0.75), index=ic.index),
        "Historical IC mean": past.expanding(MIN_OBS).mean(),
        "Historical IC 75th pct": past.expanding(MIN_OBS).quantile(0.75),
        "Full-sample RC median": pd.Series(rc.median(), index=ic.index),
        "Full-sample RC 75th pct": pd.Series(rc.quantile(0.75), index=ic.index),
        "Historical RC median": rc.expanding(MIN_OBS).median(),
        "Historical RC 75th pct": rc.expanding(MIN_OBS).quantile(0.75),
    }


def main(data: Path, res: Path):
    T = pickle.load(open(data / "tranches_expiry.pkl", "rb"))
    sig = pd.read_pickle(data / "signals_monthly.pkl")
    spx = pd.read_pickle(data / "spx_daily.pkl")
    prem = pd.read_pickle(data / "premium_monthly.pkl")
    cal = spx.index
    ic = sig.ic.dropna()
    sq = lambda t: float(np.sqrt(max(ic.get(t, np.nan), 0.0)))
    one = lambda t: 1.0
    th = thresholds(ic, sig.rc63)
    start = max(th["Historical IC mean"].dropna().index[0], th["Historical RC median"].dropna().index[0])
    end = pd.Timestamp("2025-08-29")
    rules = {"Every month": pd.Series(1.0, index=ic.index)}
    for k, v in th.items():
        rules[f"IC > {k}"] = (ic > v).astype(float).where(v.notna(), 0.0)

    rows, monthly = [], {}
    for lab, f in FS.items():
        for leg, fn in [("CW", sq), ("VN", one)]:
            tr = pd.Series({t: T.daily(t, top=20, long_mult=fn(t), spread_mult=f, hedge_mult=f).sum() for t in T.entries()})
            tr = tr[(tr.index >= start) & (tr.index <= end)]
            Db, Xb, nb = ladder_daily(T, None, start, end, cal, top=20, long_mult=fn, spread_mult=f, hedge_mult=f)
            Mb = to_monthly(Db)["pnl"]
            for rname, size in rules.items():
                z = size.reindex(tr.index).fillna(0.0)
                on, off = tr[z > 0], tr[z == 0]
                D, X, n = ladder_daily(T, size, start, end, cal, top=20, long_mult=fn, spread_mult=f, hedge_mult=f)
                M = to_monthly(D)["pnl"]
                e, eb = float(X.mean()), float(Xb.mean())
                Mbs = Mb * (e / eb)
                d, p = block_bootstrap_sharpe_diff(M.values, Mbs.values, block=3, draws=10_000, seed=0)
                lo, hi = block_bootstrap_ci(on.values, np.mean, block=3)
                slo, shi = block_bootstrap_ci(M.values, sharpe, block=3)
                r = {"exec": lab, "sizing": leg, "rule": rname, "share_traded": len(on) / len(tr),
                     "mean_traded": on.mean(), "lo": lo, "hi": hi, "mean_not_traded": off.mean() if len(off) else np.nan,
                     "ladder_mean": M.mean(), "per_unit_vega": M.mean() / e, "sharpe": sharpe(M.values), "sh_lo": slo,
                     "sh_hi": shi, "maxDD": max_drawdown(M.values), "sharpe_diff": d, "p": p,
                     "dd_ratio": max_drawdown(M.values) / max_drawdown(Mbs.values)}
                for c, (a, b) in CRASH.items():
                    r[c] = D.loc[a:b, "pnl"].sum()
                rows.append(r)
                monthly[(lab, leg, rname)] = M
    tab = pd.DataFrame(rows).set_index(["exec", "sizing", "rule"])

    # correlation swap (h = 0) under the same rules
    cs = []
    x = prem.crp91.dropna()
    x = x[(x.index >= start) & (x.index <= end)]
    for rname, size in rules.items():
        z = size.reindex(x.index).fillna(0.0)
        on = x[z > 0]
        lo, hi = block_bootstrap_ci(on.values, np.mean, block=3)
        cs.append({"rule": rname, "share": len(on) / len(x), "mean": on.mean() * 100, "lo": lo * 100, "hi": hi * 100,
                   "loss_share": (on < 0).mean(), "worst": on.min() * 100})
    cs = pd.DataFrame(cs).set_index("rule")

    thr = pd.DataFrame({"IC": ic, **th}).loc[start:]
    lines = [f"Window {start.date()} to {end.date()}. Full-sample mean {ic.mean():.3f}, 75th pct {ic.quantile(0.75):.3f}; "
             f"RC63 full-sample median {sig.rc63.median():.3f}, 75th pct {sig.rc63.quantile(0.75):.3f}",
             "## Dispersion (per tranche: vol pts per unit vega; ladder: per unit vega budget per month)\n" + tab.round(3).to_string(),
             "## Short correlation swap at h = 0 (correlation points)\n" + cs.round(3).to_string()]
    txt = "\n\n".join(lines)
    (res / "ic_threshold_report.txt").write_text(txt + "\n")
    pickle.dump({"tab": tab, "cs": cs, "thr": thr, "monthly": monthly, "start": start}, open(data / "ic_threshold_out.pkl", "wb"))
    print(txt)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.plot(ic.index, ic, color="#BBB6C9", lw=1, label="Implied correlation (3M)")
    ax.plot(thr.index, thr["Historical IC mean"], color="#1F0F4D", lw=1.6, label="Historical IC mean (up to t)")
    ax.plot(thr.index, thr["Historical IC 75th pct"], color="#1F0F4D", lw=1.2, ls="--", label="Historical IC 75th pct")
    ax.plot(thr.index, thr["Historical RC median"], color="#A63D40", lw=1.6, label="Historical RC median (up to t)")
    ax.plot(thr.index, thr["Historical RC 75th pct"], color="#A63D40", lw=1.2, ls="--", label="Historical RC 75th pct")
    ax.legend(frameon=False, fontsize=7); ax.set_ylabel("Implied correlation")
    ax = axes[1]
    for rname, c, ls in [("Every month", "grey", "--"), ("IC > Historical IC mean", "#1F0F4D", "-"),
                         ("IC > Historical IC 75th pct", "#1F0F4D", ":"), ("IC > Historical RC median", "#A63D40", "-"),
                         ("IC > Historical RC 75th pct", "#A63D40", ":")]:
        m = monthly[("mid", "CW", rname)]
        ax.plot(m.index.to_timestamp(), m.cumsum(), color=c, ls=ls, lw=1.5, label=rname)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("Cumulative P&L at mid, vol pts per unit vega budget")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(res / "fig_ic_threshold.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
