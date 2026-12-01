"""Two cost cases for every headline table:
  mid  (f = 0): options marked and traded at mid, hedge at the close, no transaction costs at all
  all costs (f = 1): hedge fees (1 bp stocks / 0.5 bp index of traded notional), hedge bid/ask spread
       (CRSP closing quotes; one E-mini tick for the index) and option bid/ask spread
Also a decomposition of the costs per tranche.

Run: python -m src.mid_tables DATA_DIR RAW_DIR RESULTS_DIR
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.basic_trade import PERIODS, STRESS, sharpe_tranche
from src.ladder import ladder_daily, to_monthly
from src.richness import entry_costs, evaluate
from src.stats import block_bootstrap_ci, max_drawdown, ols_newey_west, sharpe

FS = {"mid": 0.0, "investor": 1.0}
CRASH = {"Lehman": ("2008-09-01", "2008-11-30"), "Covid": ("2020-02-15", "2020-04-15")}


def crash(D):
    return {k: float(D["pnl"].loc[a:b].sum()) for k, (a, b) in CRASH.items()}


def main(data: Path, raw: Path, res: Path):
    T = pickle.load(open(data / "tranches_expiry.pkl", "rb"))
    T10 = pickle.load(open(data / "tranches_obj.pkl", "rb"))
    sig = pd.read_pickle(data / "signals_monthly.pkl")
    spx = pd.read_pickle(data / "spx_daily.pkl")
    fc = pd.read_pickle(data / "richness_signal.pkl")
    tc = pd.read_pickle(data / "tranche_costs.pkl")
    cal = spx.index
    sq = lambda t: float(np.sqrt(max(sig.ic.get(t, np.nan), 0.0)))
    out = {}

    # ---- tranche-level series
    def series(TT, f, cw=False, top=20, leg=None):
        vals = {}
        for t in TT.entries():
            d = TT.daily(t, top=top, long_mult=sq(t) if cw else 1.0, spread_mult=f, hedge_mult=f, legs=True)
            vals[t] = d[leg].sum() if leg else d["pnl"].sum()
        return pd.Series(vals)

    S = {}
    for lab, f in FS.items():
        S[("vn", lab)] = series(T, f)
        S[("cw", lab)] = series(T, f, cw=True)
        S[("short", lab)] = series(T, f, leg="short")
        S[("long", lab)] = series(T, f, leg="long")
        S[("vn50", lab)] = series(T, f, top=50)
        S[("vn_x10", lab)] = series(T10, f, top=20)
        S[("vn50_x10", lab)] = series(T10, f, top=50)

    # 1. by period
    rows = []
    for name, (a, b) in list(PERIODS.items()) + [("Excl. 1996-2000", ("2001", "2025"))]:
        r = {"period": name}
        for k in ["vn", "cw"]:
            for lab in FS:
                x = S[(k, lab)].loc[a:b]
                lo, hi = block_bootstrap_ci(x.values, np.mean, block=3)
                r.update({f"{k}_{lab}": x.mean(), f"{k}_{lab}_lo": lo, f"{k}_{lab}_hi": hi,
                          f"{k}_{lab}_sh": sharpe_tranche(x.values), f"{k}_{lab}_hit": (x > 0).mean()})
        r["n"] = len(S[("vn", "mid")].loc[a:b])
        r["short_mid"] = S[("short", "mid")].loc[a:b].mean(); r["long_mid"] = S[("long", "mid")].loc[a:b].mean()
        r["spread_cost_vn"] = (S[("vn", "mid")] - S[("vn", "investor")]).loc[a:b].mean()
        rows.append(r)
    out["by_period"] = pd.DataFrame(rows).set_index("period")

    # 2. implementation variants
    rows = []
    for key, name in [("vn", "Top-20, VN, to expiry"), ("vn50", "Top-50, VN, to expiry"), ("vn_x10", "Top-20, VN, exit 10 days early"),
                      ("vn50_x10", "Top-50, VN, exit 10 days early"), ("cw", "Top-20, CW, to expiry")]:
        r = {"variant": name}
        for lab in FS:
            x = S[(key, lab)]
            lo, hi = block_bootstrap_ci(x.values, np.mean, block=3)
            r.update({f"{lab}": x.mean(), f"{lab}_lo": lo, f"{lab}_hi": hi, f"{lab}_sh": sharpe_tranche(x.values)})
        rows.append(r)
    out["impl"] = pd.DataFrame(rows).set_index("variant")

    # 2b. cost decomposition per tranche: mid -> fees -> hedge spread -> option spread
    def tot(TT, t, cw, top, leg, **k):
        d = TT.daily(t, top=top, long_mult=sq(t) if cw else 1.0, legs=True, **k)
        return d[leg].sum()
    steps = {"gross": dict(spread_mult=0, hedge_mult=0),
             "fees": dict(spread_mult=0, fee_mult=1, hedge_spread_mult=0),
             "fees_hsp": dict(spread_mult=0, hedge_mult=1),
             "all": dict(spread_mult=1, hedge_mult=1)}
    rows = []
    for name, TT, cw, top, leg in [("Dispersion, vega-neutral, top-20, to expiry", T, False, 20, "pnl"),
                                   ("Dispersion, correlation-weighted, top-20, to expiry", T, True, 20, "pnl"),
                                   ("Dispersion, vega-neutral, top-20, exit 10 days early", T10, False, 20, "pnl"),
                                   ("Short SPX straddle alone", T, False, 20, "short")]:
        v = {k: pd.Series({t: tot(TT, t, cw, top, leg, **kw) for t in TT.entries()}) for k, kw in steps.items()}
        r = {"strategy": name, "mid_no_costs": v["gross"].mean(), "hedge_fees": v["gross"].mean() - v["fees"].mean(),
             "hedge_spread": v["fees"].mean() - v["fees_hsp"].mean(), "option_spread": v["fees_hsp"].mean() - v["all"].mean(),
             "all_costs": v["all"].mean()}
        for per, (a, b) in [("1996-2002", ("1996", "2002")), ("2003-2025", ("2003", "2025"))]:
            r[f"hedge_spread_{per}"] = (v["fees"] - v["fees_hsp"]).loc[a:b].mean()
            r[f"option_spread_{per}"] = (v["fees_hsp"] - v["all"]).loc[a:b].mean()
            r[f"hedge_fees_{per}"] = (v["gross"] - v["fees"]).loc[a:b].mean()
        rows.append(r)
    out["costs"] = pd.DataFrame(rows).set_index("strategy")

    # 3. tails and 4. stress (ladder)
    rows, strows = [], []
    for lab, f in FS.items():
        D, _, _ = ladder_daily(T, None, "1996-01-01", "2025-08-29", cal, top=20, spread_mult=f, hedge_mult=f)
        Dq, _, _ = ladder_daily(T, None, "1996-01-01", "2025-08-29", cal, top=20, long_mult=sq, spread_mult=f, hedge_mult=f)
        M, Mq = to_monthly(D), to_monthly(Dq)
        for key, name, m in [("short", "Short SPX straddle alone", M["short"]), ("long", "Long top-20 straddles alone", M["long"]),
                             ("vn", "Dispersion, vega-neutral", M["pnl"]), ("cw", "Dispersion, correlation-weighted", Mq["pnl"])]:
            x = S[(key, lab)]
            q5, q1 = x.quantile(0.05), x.quantile(0.01)
            slo, shi = block_bootstrap_ci(m.values, sharpe, block=3)
            rows.append({"strategy": name, "exec": lab, "mean": x.mean(), "sd": x.std(), "skew": x.skew(),
                         "VaR5": -q5, "CVaR5": -x[x <= q5].mean(), "CVaR1": -x[x <= q1].mean(), "worst": x.min(),
                         "ladder_sharpe": sharpe(m.values), "sh_lo": slo, "sh_hi": shi,
                         "worst_month": m.min(), "maxDD": max_drawdown(m.values)})
        for ep, (a, b) in STRESS.items():
            strows.append({"episode": ep, "exec": lab, "short": D.loc[a:b, "short"].sum(), "long": D.loc[a:b, "long"].sum(),
                           "vn": D.loc[a:b, "pnl"].sum(), "cw": Dq.loc[a:b, "pnl"].sum()})
    out["tails"] = pd.DataFrame(rows).set_index(["strategy", "exec"])
    out["stress"] = pd.DataFrame(strows).set_index(["episode", "exec"])

    # 5. factor regressions
    ff = pd.read_csv(raw / "ff5_umd_daily.csv", parse_dates=["date"]).set_index("date")[["mktrf", "smb", "hml", "rmw", "cma", "umd"]]
    ex = pd.Series({t: T.E[t]["dates"][-1] for t in T.entries()})
    F = []
    for t in ex.index:
        w = ff.loc[(ff.index > t) & (ff.index <= ex[t])]
        r = (w.sum() * 100).to_dict(); r["dVIX"] = spx["vix"].asof(ex[t]) - spx["vix"].asof(t); F.append(r)
    F = pd.DataFrame(F, index=ex.index)
    rows = []
    specs = {"CAPM": ["mktrf"], "FF5 + momentum": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
             "FF5 + momentum + dVIX": ["mktrf", "smb", "hml", "rmw", "cma", "umd", "dVIX"], "Short SPX straddle": None}
    for key in ["vn", "cw"]:
        for lab in FS:
            y = S[(key, lab)]
            for name, cols in specs.items():
                X = S[("short", lab)].to_frame("short") if cols is None else F[cols]
                ok = X.notna().all(axis=1) & y.notna()
                o = ols_newey_west(y[ok].values, X[ok].values, 2, names=list(X.columns))
                rows.append({"trade": key, "exec": lab, "model": name, "alpha": o.params[0], "t_alpha": o.tstat[0],
                             "beta1": o.params[1], "t_beta1": o.tstat[1], "R2": o.r2})
    out["factors"] = pd.DataFrame(rows).set_index(["trade", "exec", "model"])

    # 6. richness strategies (hurdle recomputed for each f)
    conv = (2 * tc.sigma_I / tc.cross).reindex(fc.index)
    a, b = fc.index[0], "2025-08-29"
    rows = []
    for lab, f in FS.items():
        for leg, fn, hcol in [("VN", lambda t: 1.0, "exp_hedge_vega-neutral"), ("CW", sq, "exp_hedge_sqrt(IC)")]:
            ent = entry_costs(T, 20, fn).reindex(fc.index)
            c = f * (ent + fc[hcol]) / 100 * conv          # mid: no costs, no hurdle beyond zero
            Db, Xb, nb = ladder_daily(T, None, a, b, cal, top=20, long_mult=fn, spread_mult=f, hedge_mult=f)
            r0 = evaluate(Db, Xb, Db, Xb, "Every month"); r0.update({"exec": lab, "sizing": leg, "tranches": nb, **crash(Db)})
            rows.append(r0)
            if leg == "CW":
                Ds = Db.assign(pnl=Db["short"])
                rs = evaluate(Ds, Xb, Ds, Xb, "Short SPX straddle alone")
                rs.update({"exec": lab, "sizing": leg, "tranches": nb, **crash(Ds)})
                rows.append(rs)
            for rule, size in [("Richness, continuous", ((fc.richness - c) / fc.rmse).clip(0, 1)),
                               ("Richness, binary", (fc.richness > c).astype(float))]:
                D, X, n = ladder_daily(T, size, a, b, cal, top=20, long_mult=fn, spread_mult=f, hedge_mult=f)
                r = evaluate(D, X, Db, Xb, rule); r.update({"exec": lab, "sizing": leg, "tranches": n, **crash(D),
                                                             "per_unit_vega": float(to_monthly(D)["pnl"].mean() / X.mean())})
                rows.append(r)
    out["richness"] = pd.DataFrame(rows).set_index(["exec", "sizing", "strategy"])

    pickle.dump(out, open(data / "mid_tables.pkl", "wb"))
    txt = "\n\n".join(f"## {k}\n" + v.round(3).to_string() for k, v in out.items())
    (res / "mid_tables_report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
