"""Mid-first figures for the basic trade: cumulative ladder P&L, tranche distribution and stress episodes,
at mid with no transaction costs (no fees, no spreads) and with all costs (hedge fees, hedge spread, option spread).

Run: python -m src.mid_figures DATA_DIR RESULTS_DIR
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

NAVY, RED, GREEN, GRAY = "#1F0F4D", "#A63D40", "#4C8C6B", "#8C8C8C"


def main(data: Path, res: Path):
    T = pickle.load(open(data / "tranches_expiry.pkl", "rb"))
    sig = pd.read_pickle(data / "signals_monthly.pkl")
    spx = pd.read_pickle(data / "spx_daily.pkl")
    mt = pickle.load(open(data / "mid_tables.pkl", "rb"))
    cal = spx.index
    sq = lambda t: float(np.sqrt(max(sig.ic.get(t, np.nan), 0.0)))
    a, b = T.entries()[0], pd.Timestamp("2025-08-29")

    M = {}
    for lab, f in [("mid", 0.0), ("investor", 1.0)]:
        Dv, _, _ = ladder_daily(T, None, a, b, cal, top=20, long_mult=1.0, spread_mult=f, hedge_mult=f)
        Dc, _, _ = ladder_daily(T, None, a, b, cal, top=20, long_mult=sq, spread_mult=f, hedge_mult=f)
        M[lab] = {"vn": to_monthly(Dv)["pnl"], "cw": to_monthly(Dc)["pnl"], "short": to_monthly(Dv)["short"],
                  "long": to_monthly(Dv)["long"]}

    # 1. cumulative ladder P&L, mid solid, investor dashed
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for key, c, name in [("short", RED, "Short SPX straddle"), ("cw", NAVY, "Dispersion, correlation-weighted"),
                         ("vn", GRAY, "Dispersion, vega-neutral"), ("long", GREEN, "Long top-20 straddles")]:
        for lab, ls, lw in [("mid", "-", 1.8), ("investor", "--", 1.1)]:
            m = M[lab][key]
            ax.plot(m.index.to_timestamp(), m.cumsum(), color=c, ls=ls, lw=lw,
                    label=f"{name} ({'mid, no costs' if lab == 'mid' else 'all costs'})")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("Cumulative P&L, vol pts per unit of vega budget")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout(); fig.savefig(res / "fig_mid_cumulative.png", dpi=150)

    # 2. tails: distribution per tranche at mid, and stress episodes (mid bars, investor markers)
    by = {}
    for t in T.entries():
        if t > b:
            continue
        d = T.daily(t, top=20, long_mult=sq(t), spread_mult=0.0, hedge_mult=0.0, legs=True)
        by[t] = (d["short"].sum(), d["pnl"].sum())
    by = pd.DataFrame(by, index=["short", "cw"]).T
    st = mt["stress"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axs[0]
    bins = np.linspace(-25, 25, 51)
    ax.hist(by["short"].clip(-25, 25), bins=bins, alpha=0.55, color=RED, label="Short SPX straddle alone")
    ax.hist(by["cw"].clip(-25, 25), bins=bins, alpha=0.6, color=NAVY, label="Dispersion, correlation-weighted")
    ax.set_xlabel("P&L per tranche at mid, no costs (vol pts per unit vega); clipped at +/-25")
    ax.set_ylabel("Number of tranches")
    ax.legend(frameon=False, fontsize=8)
    ax = axs[1]
    mid, inv = st.xs("mid", level="exec"), st.xs("investor", level="exec")
    yy = np.arange(len(mid))
    ax.barh(yy - 0.27, mid["short"], height=0.27, color=RED, label="Short SPX straddle (mid, no costs)")
    ax.barh(yy, mid["vn"], height=0.27, color=GRAY, label="Dispersion VN (mid, no costs)")
    ax.barh(yy + 0.27, mid["cw"], height=0.27, color=NAVY, label="Dispersion CW (mid, no costs)")
    ax.scatter(inv["short"], yy - 0.27, marker="|", color="black", s=60, zorder=3, label="All costs")
    ax.scatter(inv["vn"], yy, marker="|", color="black", s=60, zorder=3)
    ax.scatter(inv["cw"], yy + 0.27, marker="|", color="black", s=60, zorder=3)
    ax.set_yticks(yy); ax.set_yticklabels(mid.index, fontsize=8); ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlabel("Cumulative P&L over the episode, vol pts per unit vega budget")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=4)
    fig.tight_layout(); fig.savefig(res / "fig_mid_tails.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
