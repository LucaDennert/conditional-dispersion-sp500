"""EWMA forecast of future realized correlation, compared with the walk-forward HAR forecast.

EWMA (RiskMetrics) variances of daily log returns, zero mean:
    s2_t = lam * s2_{t-1} + (1 - lam) * r_t^2       (index and every member; a missing return keeps s2)
The EWMA average correlation on date t plugs the EWMA vols into equation (avg corr) with the previous
month-end weights. Forecasts of the correlation realized over the next 63 trading days:
    EWMA raw         RC_hat = RC_ewma(t)
    EWMA + IC        z(RC) = a + b z(RC_ewma) + c z(IC), walk-forward on targets already realized at t
Compared with the HAR forecast of the paper and the naive forecast (trailing 63-day RC), out of sample,
and used in the richness strategy at mid (no costs) and with all costs.

Run: python -m src.ewma_forecast DATA_DIR RESULTS_DIR
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.corr import average_correlation, fisher_z, inv_fisher_z
from src.ladder import ladder_daily
from src.richness import H, MIN_OBS, entry_costs, evaluate
from src.stats import block_bootstrap_ci, ols_newey_west

LAMS = [0.94, 0.97, 0.985]
TD = 252


def ewma_var(R, lam, seed=21):
    """EWMA variance per column; a missing return leaves the variance unchanged; a new name starts at r^2."""
    out = np.full(R.shape, np.nan)
    s2 = np.nanmean(R[:seed] ** 2, axis=0)
    for i in range(R.shape[0]):
        r = R[i]
        ok = np.isfinite(r)
        r2 = np.where(ok, r, 0.0) ** 2
        new = np.where(np.isfinite(s2), lam * s2 + (1 - lam) * r2, r2)
        s2 = np.where(ok, new, s2)
        out[i] = s2
    return out


def ewma_rc(data: Path):
    members = pd.read_pickle(data / "members_daily.pkl")
    weights = pd.read_pickle(data / "weights_monthly.pkl")
    spx = pd.read_pickle(data / "spx_daily.pkl")
    sig = pd.read_pickle(data / "signals_monthly.pkl")
    dates = spx.index
    R = members.pivot_table(index="date", columns="permno", values="logret").reindex(dates)
    permnos = R.columns.values
    pos = {d: i for i, d in enumerate(dates)}
    out = {}
    for lam in LAMS:
        V = ewma_var(R.values, lam)
        vi = ewma_var(spx["spx_logret"].values[:, None], lam)[:, 0]
        rec = {}
        for t in sig.index:
            i = pos[t]
            w = weights[weights["month"] == (t.to_period("M") - 1)]
            if w.empty or i < 63:
                continue
            wv = pd.Series(w["weight"].values, index=w["permno"].values).reindex(permnos).fillna(0.0).values
            s = np.sqrt(V[i] * TD)
            rec[t] = average_correlation(np.sqrt(vi[i] * TD), s, wv)
        out[f"ewma_{lam}"] = pd.Series(rec)
    return pd.DataFrame(out)


def walk_forward(d, xcols, cal):
    pos = {x: i for i, x in enumerate(cal)}
    rows = []
    for t in d.index:
        known = [s for s in d.index if s < t and pos[s] + H <= pos[t] and np.isfinite(d.at[s, "rc91"])]
        if len(known) < MIN_OBS:
            continue
        tr = d.loc[known].dropna(subset=xcols)
        X = np.column_stack([np.ones(len(tr)), fisher_z(tr[xcols].values)])
        b, *_ = np.linalg.lstsq(X, fisher_z(tr.rc91.values), rcond=None)
        fit = inv_fisher_z(X @ b)
        x0 = np.concatenate([[1.0], fisher_z(d.loc[t, xcols].values.astype(float))])
        rows.append({"date": t, "rc_hat": float(inv_fisher_z(x0 @ b)),
                     "rmse": float(np.sqrt(np.mean((tr.rc91.values - fit) ** 2)))})
    return pd.DataFrame(rows).set_index("date")


def raw_forecast(d, col, cal):
    """Forecast = the EWMA level; RMSE from past forecasts whose target window had ended at t."""
    pos = {x: i for i, x in enumerate(cal)}
    rows = []
    for t in d.index:
        known = [s for s in d.index if s < t and pos[s] + H <= pos[t] and np.isfinite(d.at[s, "rc91"])]
        if len(known) < MIN_OBS:
            continue
        e = d.loc[known, "rc91"] - d.loc[known, col]
        rows.append({"date": t, "rc_hat": float(d.at[t, col]), "rmse": float(np.sqrt(np.nanmean(e ** 2)))})
    return pd.DataFrame(rows).set_index("date")


def main(data: Path, res: Path):
    sig = pd.read_pickle(data / "signals_monthly.pkl")
    prem = pd.read_pickle(data / "premium_monthly.pkl")
    cal = pd.read_pickle(data / "spx_daily.pkl").index
    fc = pd.read_pickle(data / "richness_signal.pkl")
    E = ewma_rc(data)
    d = sig[["rc21", "rc63", "rc252", "ic"]].join(E).join(prem[["rc91"]])

    F = {"HAR (paper)": fc[["richness", "rmse"]].assign(rc_hat=lambda x: d.ic.reindex(x.index) - x.richness)[["rc_hat", "rmse"]],
         "Naive: trailing 63-day RC": raw_forecast(d, "rc63", cal)}
    for lam in LAMS:
        F[f"EWMA {lam}, raw"] = raw_forecast(d, f"ewma_{lam}", cal)
        F[f"EWMA {lam} + IC"] = walk_forward(d, [f"ewma_{lam}", "ic"], cal)
    common = sorted(set.intersection(*[set(f.index) for f in F.values()]))

    # 1. forecast accuracy, out of sample, on the realized 63-day correlation; and the premium it implies
    acc = []
    for k, f in F.items():
        f = f.loc[common]
        y = d.loc[common, "rc91"]
        ok = y.notna()
        e = (y - f.rc_hat)[ok]
        rich = d.loc[common, "ic"] - f.rc_hat
        prem_real = (d.loc[common, "ic"] - y)[ok]
        r = rich[ok]
        reg = ols_newey_west(prem_real.values, r.values, lags=3)
        acc.append({"forecast": k, "oos_rmse": float(np.sqrt(np.mean(e ** 2))), "bias": float(e.mean()),
                    "corr_fcst_rc": float(np.corrcoef(f.rc_hat[ok], y[ok])[0, 1]),
                    "mean_richness": float(rich.mean()), "slope_premium_on_richness": float(reg.params[1]),
                    "t_slope_nw": float(reg.tstat[1]), "r2": float(reg.r2), "n": int(ok.sum())})
    acc = pd.DataFrame(acc).set_index("forecast")

    # 2. richness strategy (CW, top-20, to expiry) with each forecast, at mid and with all costs
    T = pickle.load(open(data / "tranches_expiry.pkl", "rb"))
    tc = pd.read_pickle(data / "tranche_costs.pkl")
    sq = lambda t: float(np.sqrt(max(sig.ic.get(t, np.nan), 0.0)))
    ent = entry_costs(T, 20, sq)
    a, b_ = pd.Timestamp(common[0]), pd.Timestamp("2025-08-29")
    rows = []
    for lab, f_ in [("mid", 0.0), ("all costs", 1.0)]:
        k = dict(spread_mult=f_, hedge_mult=f_)
        Db, Xb, _ = ladder_daily(T, None, a, b_, cal, top=20, long_mult=sq, **k)
        r0 = evaluate(Db, Xb, Db, Xb, "Every month"); r0.update({"costs": lab, "forecast": "-"})
        rows.append(r0)
        for name in ["HAR (paper)", "EWMA 0.94, raw", "EWMA 0.97, raw", "EWMA 0.985, raw", "EWMA 0.97 + IC"]:
            f = F[name].loc[common]
            conv = (2 * tc.sigma_I / tc.cross).reindex(f.index)
            c = f_ * (ent.reindex(f.index) + fc["exp_hedge_sqrt(IC)"].reindex(f.index)) / 100 * conv
            rich = sig.ic.reindex(f.index) - f.rc_hat
            size = ((rich - c) / f.rmse).clip(0, 1).fillna(0)
            D, X, n = ladder_daily(T, size, a, b_, cal, top=20, long_mult=sq, **k)
            r = evaluate(D, X, Db, Xb, "Richness, continuous"); r.update({"costs": lab, "forecast": name,
                                                                           "months_traded": float((size > 0).mean())})
            rows.append(r)
    strat = pd.DataFrame(rows).set_index(["costs", "forecast"])

    pickle.dump({"ewma": E, "forecasts": F, "accuracy": acc, "strategy": strat}, open(data / "ewma_forecast_out.pkl", "wb"))
    with open(res / "ewma_forecast_report.txt", "w") as fh:
        fh.write(f"EWMA vs HAR forecasts of 63-day realized correlation, common sample {common[0].date()} to {common[-1].date()}\n\n")
        fh.write("## 1. Out-of-sample accuracy (correlation units) and premium regression IC-RC on richness\n")
        fh.write(acc.round(4).to_string() + "\n\n")
        fh.write("## 2. Richness strategy (CW, top-20, held to expiry), continuous sizing\n")
        cols = ["avg_vega", "mean_month", "sharpe", "sh_lo", "sh_hi", "maxDD", "sharpe_diff", "p", "dd_ratio", "months_traded"]
        fh.write(strat[[c for c in cols if c in strat.columns]].round(3).to_string() + "\n")
    print(open(res / "ewma_forecast_report.txt").read())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
