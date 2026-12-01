"""Write the LaTeX tables of the paper (paper/tables/*.tex) and a JSON of key numbers from the result pickles.

Two cost cases everywhere:
  Mid (no costs)  options and hedges at mid / close, no fees, no spreads
  All costs       hedge fees (1 bp stocks, 0.5 bp index of traded notional) + hedge bid/ask spread
                  (CRSP closing quotes; one E-mini tick for the index) + option bid/ask spread
Run: python -m src.paper_tables DATA_DIR PAPER_DIR RESULTS_DIR
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.basic_trade import sharpe_tranche
from src.ladder import ladder_daily, to_monthly
from src.stats import block_bootstrap_ci, max_drawdown, sharpe

M = "$-$"


def n(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", M)


def ci(m, lo, hi, d=2):
    return f"{n(m, d)} [{n(lo, d)}, {n(hi, d)}]"


def pct(x):
    return f"{100 * x:.0f}\\%"


def wrap(cap, label, colspec, header, body, resize=True, size="\\small"):
    t = [r"\begin{table}[t]", r"  \centering", f"  {size}", f"  \\caption{{{cap}}}", f"  \\label{{{label}}}"]
    if resize:
        t.append(r"  \resizebox{\textwidth}{!}{%")
    t += [f"  \\begin{{tabular}}{{{colspec}}}", r"    \toprule", "    " + header, r"    \midrule"]
    t += ["    " + r for r in body]
    t += [r"    \bottomrule", r"  \end{tabular}" + ("}" if resize else ""), r"\end{table}"]
    return "\n".join(t) + "\n"


COSTS_NOTE = ("\\emph{Mid}: options traded and marked at mid, hedge at the closing price, no fees: no transaction "
              "costs. \\emph{All costs}: hedge fees (1\\,bp of traded notional for stocks, 0.5\\,bp for the index), "
              "bid/ask spread on the hedge (CRSP closing quotes; one E-mini tick for the index) and bid/ask spread on "
              "the options.")


def main(data: Path, paper: Path, res: Path):
    out = paper / "tables"; out.mkdir(exist_ok=True)
    mt = pickle.load(open(data / "mid_tables.pkl", "rb"))
    ss = pickle.load(open(data / "spread_scenarios_out.pkl", "rb"))
    it = pickle.load(open(data / "ic_threshold_out.pkl", "rb"))
    ml1 = pickle.load(open(data / "ml_walkforward_out.pkl", "rb"))
    ml0 = pickle.load(open(data / "ml_walkforward_mid_out.pkl", "rb"))
    K = {}

    # ---------------- basic by period
    bp = mt["by_period"]
    body = []
    for key, title in [("vn", "Panel A: vega-neutral (textbook)"), ("cw", "Panel B: correlation-weighted (long leg $\\times\\sqrt{\\text{IC}}$)")]:
        body.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for per, r in bp.iterrows():
            row = [per.replace("-", "--").replace("Excl.", "Full sample excl."), f"{int(r.n)}",
                   ci(r[f"{key}_mid"], r[f"{key}_mid_lo"], r[f"{key}_mid_hi"]), n(r[f"{key}_mid_sh"]), pct(r[f"{key}_mid_hit"]),
                   ci(r[f"{key}_investor"], r[f"{key}_investor_lo"], r[f"{key}_investor_hi"]), n(r[f"{key}_investor_sh"]),
                   n(r[f"{key}_mid"] - r[f"{key}_investor"]),
                   n(r.short_mid) if key == "vn" else "", n(r.long_mid) if key == "vn" else ""]
            body.append(" & ".join(row) + " \\\\")
        if key == "vn":
            body.append("\\midrule")
    (out / "tab_basic.tex").write_text(wrap(
        "The basic trade on listed contracts: short SPX straddle, long straddles on the top-20 members, delta-hedged daily, "
        "held to expiry. Mean P\\&L per tranche in vol points per unit of vega, 95\\% block-bootstrap CIs in brackets. "
        + COSTS_NOTE + " ``Costs'' is the difference. Sharpe ratios annualized from non-overlapping tranches; ``Hit'' is the "
        "share of profitable tranches at mid. Short and long legs at mid. ``Full sample excl. 1996--2000'' covers 2001--2025.",
        "tab:basic", "lrcrrcrrrr",
        "& & \\multicolumn{3}{c}{Mid (no costs)} & \\multicolumn{2}{c}{All costs} & & \\multicolumn{2}{c}{Legs at mid} \\\\ "
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(lr){9-10} Period & Tranches & Mean [95\\% CI] & Sharpe & Hit & Mean [95\\% CI] & Sharpe & Costs & Short & Long \\\\",
        body))
    K["by_period"] = bp.round(3).to_dict()

    # ---------------- cost decomposition
    c = mt["costs"]
    body = []
    for s, r in c.iterrows():
        short = {"Dispersion, vega-neutral, top-20, to expiry": "Dispersion VN, to expiry",
                 "Dispersion, correlation-weighted, top-20, to expiry": "Dispersion CW, to expiry",
                 "Dispersion, vega-neutral, top-20, exit 10 days early": "Dispersion VN, exit early",
                 "Short SPX straddle alone": "Short SPX straddle"}[s]
        body.append(" & ".join([short, n(r.mid_no_costs), n(-r.hedge_fees), n(-r.hedge_spread), n(-r.option_spread), n(r.all_costs),
                                n(-r["hedge_spread_1996-2002"]), n(-r["option_spread_1996-2002"]),
                                n(-r["hedge_spread_2003-2025"]), n(-r["option_spread_2003-2025"])]) + " \\\\")
    (out / "tab_costs.tex").write_text(wrap(
        "From mid to all costs: mean P\\&L per tranche (vol points per unit of vega), 1996--2025, and the cost of each "
        "component. Hedge fees: 1\\,bp (stocks) and 0.5\\,bp (index) of the notional traded to rebalance the delta hedge. "
        "Hedge spread: half the bid/ask spread on the same notional, from CRSP closing quotes of each stock on each day "
        "and one E-mini tick (0.25 index points) for the index. Option spread: half the quoted bid/ask spread of each "
        "straddle at entry (and at exit when closing before expiry). The last four columns split the two spread costs "
        "between 1996--2002 and 2003--2025. VN = vega-neutral, CW = correlation-weighted, top-20 names.",
        "tab:costs", "lrrrrrrrrr",
        "& & \\multicolumn{3}{c}{Costs, 1996--2025} & & \\multicolumn{2}{c}{1996--2002} & \\multicolumn{2}{c}{2003--2025} \\\\ "
        "\\cmidrule(lr){3-5}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10} Strategy & Mid (no costs) & Hedge fees & Hedge spread & "
        "Option spread & All costs & Hedge spr. & Option spr. & Hedge spr. & Option spr. \\\\", body))
    K["costs"] = c.round(3).to_dict()

    # ---------------- implementation
    im = mt["impl"]
    body = [" & ".join([v.replace("VN", "vega-neutral").replace("CW", "correlation-weighted"), ci(r.mid, r.mid_lo, r.mid_hi), n(r.mid_sh),
                        ci(r.investor, r.investor_lo, r.investor_hi), n(r.investor_sh), n(r.mid - r.investor)]) + " \\\\"
            for v, r in im.iterrows()]
    (out / "tab_impl.tex").write_text(wrap(
        "Implementation choices, full sample, P\\&L per tranche (vol points per unit vega). " + COSTS_NOTE +
        " Sharpe ratios annualized from non-overlapping tranches.",
        "tab:impl", "lcrcrr",
        "& \\multicolumn{2}{c}{Mid (no costs)} & \\multicolumn{2}{c}{All costs} & \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5} "
        "Variant & Mean [95\\% CI] & Sharpe & Mean [95\\% CI] & Sharpe & Total costs \\\\", body))
    K["impl"] = im.round(3).to_dict()

    # ---------------- factors
    f = mt["factors"]
    body = []
    for lab, title in [("mid", "Panel A: mid (no costs)"), ("investor", "Panel B: all costs")]:
        body.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for model in ["CAPM", "FF5 + momentum", "FF5 + momentum + dVIX", "Short SPX straddle"]:
            a, b = f.loc[("vn", lab, model)], f.loc[("cw", lab, model)]
            body.append(" & ".join([model.replace("dVIX", "$\\Delta$VIX"),
                                    f"{n(a.alpha)} ({n(a.t_alpha, 1)})", f"{n(a.beta1)} ({n(a.t_beta1, 1)})", n(a.R2),
                                    f"{n(b.alpha)} ({n(b.t_alpha, 1)})", f"{n(b.beta1)} ({n(b.t_beta1, 1)})", n(b.R2)]) + " \\\\")
        if lab == "mid":
            body.append("\\midrule")
    (out / "tab_factors.tex").write_text(wrap(
        "Factor regressions of tranche P\\&L (vol points), at mid (no costs) and with all costs. Newey--West $t$-statistics "
        "with two lags. ``Slope'' is the market beta, except in the last row of each panel, where it is the loading on the "
        "P\\&L of a short SPX straddle with the same costs.",
        "tab:factors", "lrrrrrr",
        "& \\multicolumn{3}{c}{Vega-neutral} & \\multicolumn{3}{c}{Correlation-weighted} \\\\ "
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7} Model & Alpha ($t$) & Slope ($t$) & $R^2$ & Alpha ($t$) & Slope ($t$) & $R^2$ \\\\", body))
    K["factors"] = {str(k): v for k, v in f.round(3).to_dict("index").items()}

    # ---------------- tails
    t = mt["tails"]
    body = []
    for lab, title in [("mid", "Panel A: mid (no costs)"), ("investor", "Panel B: all costs")]:
        body.append(f"\\multicolumn{{11}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for s in ["Short SPX straddle alone", "Long top-20 straddles alone", "Dispersion, vega-neutral", "Dispersion, correlation-weighted"]:
            r = t.loc[(s, lab)]
            body.append(" & ".join([s, n(r["mean"]), n(r["sd"]), n(r["skew"]), n(r.VaR5, 1), n(r.CVaR5, 1), n(r.CVaR1, 1), n(r.worst, 1),
                                    n(r.ladder_sharpe), n(r.worst_month, 1), n(r.maxDD, 1)]) + " \\\\")
        if lab == "mid":
            body.append("\\midrule")
    (out / "tab_tails.tex").write_text(wrap(
        "Distribution of P\\&L per tranche (vol points per unit vega), ladder Sharpe ratios and drawdowns (per unit of vega "
        "budget), at mid (no costs) and with all costs (hedge fees, hedge spread, option spread). VaR and CVaR are losses: "
        "CVaR$_{5\\%}$ is the average loss in the worst 5\\% of tranches.",
        "tab:tails", "lrrrrrrrrrr",
        "& Mean & S.d. & Skew & VaR$_{5\\%}$ & CVaR$_{5\\%}$ & CVaR$_{1\\%}$ & Worst & Sharpe (ladder) & Worst month & Max DD \\\\", body))
    K["tails"] = {str(k): v for k, v in t.round(3).to_dict("index").items()}

    # ---------------- stress
    st = mt["stress"]
    names = {"LTCM / Russia (Aug-Oct 1998)": ("LTCM / Russia, Aug--Oct 1998", 45.7), "9/11 (Sep 2001)": ("9/11, Sep--Oct 2001", 43.7),
             "2002 bear market (Jul-Oct 2002)": ("Bear market, Jul--Oct 2002", 45.1), "Lehman (Sep-Nov 2008)": ("Lehman, Sep--Nov 2008", 80.9),
             "Flash crash (May 2010)": ("Flash crash, May--Jun 2010", 45.8), "US downgrade (Aug 2011)": ("US downgrade, Aug--Sep 2011", 48.0),
             "China deval. (Aug 2015)": ("China devaluation, Aug--Sep 2015", 40.7), "Volmageddon (Feb 2018)": ("Volmageddon, Feb--Mar 2018", 37.3),
             "Covid (Feb-Mar 2020)": ("Covid, Feb--Apr 2020", 82.7), "Yen carry unwind (Aug 2024)": ("Yen carry unwind, Jul--Aug 2024", 38.6)}
    body = []
    for ep, (lab, vix) in names.items():
        a, b = st.loc[(ep, "mid")], st.loc[(ep, "investor")]
        body.append(" & ".join([lab, n(a.short, 1), n(a.long, 1), n(a.vn, 1), n(a.cw, 1), n(b.short, 1), n(b.vn, 1), n(b.cw, 1), f"{vix:.1f}"]) + " \\\\")
    (out / "tab_stress.tex").write_text(wrap(
        "Stress episodes: cumulative P\\&L of the ladder over each window, vol points per unit of vega budget, at mid (no "
        "costs) and with all costs. VN = vega-neutral, CW = correlation-weighted.",
        "tab:stress", "lrrrrrrrr",
        "& \\multicolumn{4}{c}{Mid (no costs)} & \\multicolumn{3}{c}{All costs} & \\\\ \\cmidrule(lr){2-5}\\cmidrule(lr){6-8} "
        "Episode & Short SPX & Long basket & VN & CW & Short SPX & VN & CW & VIX peak \\\\", body))
    K["stress"] = {str(k): v for k, v in st.round(2).to_dict("index").items()}

    # ---------------- proposed and richness
    rr = mt["richness"]
    body = []
    for lab, title in [("mid", "Panel A: mid (no costs)"), ("investor", "Panel B: all costs")]:
        body.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for s, nm in [("Richness, continuous", "Proposed (richness-sized, CW, top-20)"), ("Every month", "Same trade every month, full size"),
                      ("Short SPX straddle alone", "Short SPX straddle alone, every month")]:
            r = rr.loc[(lab, "CW", s)]
            body.append(" & ".join([nm, n(r.avg_vega), n(r.mean_month, 3), n(r.mean_month / r.avg_vega, 3), ci(r.sharpe, r.sh_lo, r.sh_hi),
                                    n(r.maxDD, 1), n(r.worst_month, 1), n(r.Lehman, 1, sign=True), n(r.Covid, 1, sign=True)]) + " \\\\")
        if lab == "mid":
            body.append("\\midrule")
    (out / "tab_proposed.tex").write_text(wrap(
        "The proposed strategy against alternatives, April 2000--August 2025, at mid (no costs) and with all costs (hedge "
        "fees, hedge spread, option spread; the hurdle uses the same costs). Monthly ladder P\\&L in vol points per unit of "
        "vega budget. ``Vega'' is the average share of the budget in use; ``per unit vega'' divides the mean by it. Crash "
        "results are cumulative over the Lehman (September--November 2008) and Covid (mid-February to mid-April 2020) windows.",
        "tab:proposed", "lrrrcrrrr",
        "Strategy & Vega & Mean & Per unit vega & Sharpe [95\\% CI] & Max DD & Worst month & Lehman & Covid \\\\", body))
    body = []
    for lab, title in [("mid", "Panel A: mid (no costs)"), ("investor", "Panel B: all costs")]:
        body.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for sz, szn in [("VN", "Vega-neutral"), ("CW", "Correlation-weighted")]:
            for k, s in enumerate(["Every month", "Richness, continuous", "Richness, binary"]):
                r = rr.loc[(lab, sz, s)]
                nm = s + (" (proposed)" if (sz == "CW" and s == "Richness, continuous") else "")
                tail = ["", "", ""] if s == "Every month" else [n(r.sharpe_diff), n(r.p), n(r.dd_ratio)]
                body.append(" & ".join([szn if k == 0 else "", nm, n(r.avg_vega), n(r.mean_month, 3), ci(r.sharpe, r.sh_lo, r.sh_hi), n(r.maxDD, 1)] + tail) + " \\\\")
        if lab == "mid":
            body.append("\\midrule")
    (out / "tab_rich.tex").write_text(wrap(
        "Richness strategies against trading every month (walk-forward, April 2000--August 2025), at mid (no costs) and with "
        "all costs, with the hurdle computed from the same costs. $\\Delta$SR and $p$: Sharpe difference against trading every "
        "month rescaled to the same average vega, one-sided block-bootstrap $p$-value. DD ratio: maximum drawdown relative "
        "to that benchmark.",
        "tab:rich", "llrrcrrrr", "Sizing & Strategy & Vega & Mean & Sharpe [95\\% CI] & Max DD & $\\Delta$SR & $p$ & DD ratio \\\\", body))
    K["richness"] = {str(k): v for k, v in rr.round(3).to_dict("index").items()}

    # ---------------- level rules
    tb = it["tab"]
    order = ["Every month", "IC > Historical IC mean", "IC > Historical IC 75th pct", "IC > Historical RC median", "IC > Historical RC 75th pct",
             "IC > Full-sample IC mean", "IC > Full-sample IC 75th pct", "IC > Full-sample RC median", "IC > Full-sample RC 75th pct"]
    body = []
    for lab, title in [("mid", "Panel A: mid (no costs)"), ("investor", "Panel B: all costs")]:
        body.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for rule in order:
            r = tb.loc[(lab, "CW", rule)]
            nm = rule.replace(">", "$>$").replace("Historical", "historical").replace("Full-sample", "full-sample")
            if "Full" in rule:
                nm = f"\\textit{{{nm}}}"
            base = rule == "Every month"
            body.append(" & ".join([nm, pct(r.share_traded), ci(r.mean_traded, r.lo, r.hi), "" if base else n(r.mean_not_traded),
                                    ci(r.sharpe, r.sh_lo, r.sh_hi), n(r.maxDD, 1), "" if base else n(r.sharpe_diff, 2, sign=True),
                                    "" if base else n(r.p), n(r.Lehman, 1), n(r.Covid, 1)]) + " \\\\")
        if lab == "mid":
            body.append("\\midrule")
    (out / "tab_levels.tex").write_text(wrap(
        "Level rules for the correlation-weighted trade, April 1999--August 2025, at mid (no costs) and with all costs (hedge "
        "fees, hedge spread, option spread). A full tranche is opened only when $\\mathrm{IC}_t$ exceeds the threshold. "
        "``Historical'' thresholds use data up to $t$ only; ``full-sample'' thresholds (italics) use 1996--2025 data "
        "(look-ahead, in-sample benchmark). Per-tranche means in vol points per unit vega (95\\% CI); Sharpe ratios, drawdowns "
        "and crash results for the monthly ladder per unit of vega budget. $\\Delta$SR and $p$ as in Table~\\ref{tab:rich}.",
        "tab:levels", "lrcrcrrrrr",
        "Rule & Traded & Mean if traded [95\\% CI] & Mean if not & Sharpe [95\\% CI] & Max DD & $\\Delta$SR & $p$ & Lehman & Covid \\\\", body))
    K["levels"] = {str(k): v for k, v in tb.round(3).to_dict("index").items()}
    K["levels_swap"] = it["cs"].round(4).to_dict("index")

    # ---------------- spread scenarios
    sp = ss["tab"]
    lab_f = {-1.0: "Mid, no costs", 0.0: "Hedge costs, options at mid", 0.25: "+ $\\frac14$ of option spread",
             0.5: "+ $\\frac12$ of option spread", 1.0: "All costs"}
    body = []
    for s in ["Correlation-weighted, top-20, to expiry", "Vega-neutral, top-20, to expiry", "Vega-neutral, top-20, exit 10 days early", "Short SPX straddle alone"]:
        for k, fv in enumerate([-1.0, 0.0, 0.25, 0.5, 1.0]):
            r = sp.loc[(s, fv)]
            body.append(" & ".join([s if k == 0 else "", lab_f[fv], ci(r["mean"], r.ci_lo, r.ci_hi), n(r.mean_2011_2025), n(r.sharpe), n(r.maxDD, 1)]) + " \\\\")
        if s != "Short SPX straddle alone":
            body.append("\\midrule")
    (out / "tab_spread.tex").write_text(wrap(
        "P\\&L per tranche (vol points per unit vega, 95\\% CI), 1996--2025, as costs are added one at a time. ``Hedge costs'': "
        "hedge fees (1\\,bp stocks, 0.5\\,bp index) and hedge bid/ask spread; then a fraction of the quoted half-spread on every "
        "option trade, up to the full spread (all costs). Sharpe ratios and maximum drawdowns are for the monthly ladder.",
        "tab:spread", "llcrrr", "Strategy & Costs paid & Mean per tranche [95\\% CI] & 2011--2025 & Sharpe & Max DD \\\\", body))
    K["spread"] = {str(k): v for k, v in sp.round(3).to_dict("index").items()}
    pr = ss["prop"]
    body = []
    for fv in [-1.0, 0.0, 0.25, 0.5, 1.0]:
        r = pr.loc[fv]
        body.append(" & ".join([lab_f[fv], n(100 * r.hurdle_mean, 1), pct(r.share_traded), n(r.avg_vega), n(r.mean_month, 3),
                                ci(r.sharpe, r.sh_lo, r.sh_hi), n(r.maxDD, 1), n(r.always_sharpe), n(r.always_maxDD, 1)]) + " \\\\")
    (out / "tab_spreadprop.tex").write_text(wrap(
        "The proposed strategy (Section~\\ref{sec:timing}) as costs are added, April 2000--August 2025, with the cost hurdle "
        "recomputed from the costs paid. Monthly ladder per unit of vega budget. ``Every month'' is the correlation-weighted "
        "trade at full size with the same costs. Hurdle: average cost hurdle in correlation points.",
        "tab:spreadprop", "lrrrrcrrr",
        "& & & & & & & \\multicolumn{2}{c}{Every month} \\\\ \\cmidrule(lr){8-9} Costs paid & Hurdle & Traded & Vega & Mean & Sharpe [95\\% CI] & Max DD & Sharpe & Max DD \\\\", body))
    K["spreadprop"] = {str(k): v for k, v in pr.round(3).to_dict("index").items()}

    # ---------------- ML
    body = []
    for tabd, title in [(ml0, "Panel A: mid (no costs)"), (ml1, "Panel B: all costs")]:
        body.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for s, nm, dk in [("Unconditional (main trade)", "Every month", None), ("ML timing: ridge", "Ridge regression", "ridge"),
                          ("ML timing: gbm", "Gradient-boosted trees", "gbm")]:
            r = tabd["tab"].loc[s]
            tail = ["", "", ""] if dk is None else [n(r.sharpe_diff, 2, sign=True), n(r.p), n(tabd["diag"][dk]["oos_corr_pred_actual"])]
            body.append(" & ".join([nm, n(r.avg_vega), n(r.mean_month, 3), ci(r.sharpe, r.sh_lo, r.sh_hi), n(r.maxDD, 1)] + tail) + " \\\\")
        if title.startswith("Panel A"):
            body.append("\\midrule")
    (out / "tab_ml.tex").write_text(wrap(
        "Walk-forward machine-learning timing of the correlation-weighted trade, 2003--2025, at mid (no costs) and with all "
        "costs. Monthly ladder P\\&L per unit of vega budget; comparisons as in Table~\\ref{tab:rich}. The last column is the "
        "out-of-sample correlation between predicted and realized tranche P\\&L.",
        "tab:ml", "lrrcrrrr", "Strategy & Vega & Mean & Sharpe [95\\% CI] & Max DD & $\\Delta$SR & $p$ & Corr(forecast, outcome) \\\\", body))
    K["ml"] = {"mid": ml0["tab"].round(3).to_dict("index"), "all": ml1["tab"].round(3).to_dict("index"),
               "diag_mid": ml0["diag"], "diag_all": ml1["diag"]}

    # ---------------- EWMA forecast (robustness of the richness signal)
    ew = pickle.load(open(data / "ewma_forecast_out.pkl", "rb"))
    acc, st = ew["accuracy"], ew["strategy"]
    names = {"HAR (paper)": "HAR, walk-forward (paper)", "Naive: trailing 63-day RC": "Naive: trailing 63-day RC",
             "EWMA 0.94, raw": "EWMA, $\\lambda = 0.94$", "EWMA 0.97, raw": "EWMA, $\\lambda = 0.97$",
             "EWMA 0.985, raw": "EWMA, $\\lambda = 0.985$", "EWMA 0.94 + IC": "EWMA ($\\lambda = 0.94$) + IC, walk-forward",
             "EWMA 0.97 + IC": "EWMA ($\\lambda = 0.97$) + IC, walk-forward", "EWMA 0.985 + IC": "EWMA ($\\lambda = 0.985$) + IC, walk-forward"}
    body = []
    for k, r in acc.iterrows():
        body.append(" & ".join([names[k], n(100 * r.oos_rmse, 1), n(100 * r.bias, 1, sign=True), n(r.corr_fcst_rc),
                                n(100 * r.mean_richness, 1), f"{n(r.slope_premium_on_richness)} ({n(r.t_slope_nw, 1)})", n(r.r2)]) + " \\\\")
    (out / "tab_ewma_acc.tex").write_text(wrap(
        "Forecasts of the correlation realized over the next 63 trading days, out of sample, April 2000--August 2025 "
        f"({int(acc.n.iloc[0])} months). RMSE, bias (realized minus forecast) and mean richness in correlation points. "
        "Last columns: regression of the realized premium IC $-$ RC on richness IC $-\\widehat{\\mathrm{RC}}$, Newey--West "
        "$t$-statistic with three lags.",
        "tab:ewma_acc", "lrrrrcr",
        "Forecast & RMSE & Bias & Corr.\\ with RC & Mean richness & Slope ($t$) & $R^2$ \\\\", body))
    body = []
    for lab, title in [("mid", "Mid (no costs)"), ("all costs", "All costs")]:
        b0 = st.loc[(lab, "-")]
        for k in ["HAR (paper)", "EWMA 0.94, raw", "EWMA 0.97, raw", "EWMA 0.985, raw", "EWMA 0.97 + IC"]:
            r = st.loc[(lab, k)]
            body.append(" & ".join([title if k == "HAR (paper)" else "", names[k], pct(r.months_traded), n(r.avg_vega),
                                    ci(r.sharpe, r.sh_lo, r.sh_hi), n(r.maxDD, 1), n(r.sharpe_diff, 2, sign=True), n(r.p)]) + " \\\\")
        body.append(" & ".join(["", "Every month (benchmark)", "100\\%", n(b0.avg_vega), ci(b0.sharpe, b0.sh_lo, b0.sh_hi), n(b0.maxDD, 1), "", ""]) + " \\\\")
        if lab == "mid":
            body.append("\\midrule")
    (out / "tab_ewma_strat.tex").write_text(wrap(
        "The richness strategy of Section~\\ref{sec:timing} (correlation-weighted, top-20, continuous sizing) with each "
        "forecast, April 2000--August 2025, at mid (no costs) and with all costs. $\\Delta$SR and $p$ as in Table~\\ref{tab:rich}.",
        "tab:ewma_strat", "llrrcrrr", "Costs & Forecast & Traded & Vega & Sharpe [95\\% CI] & Max DD & $\\Delta$SR & $p$ \\\\", body))
    K["ewma"] = {"accuracy": acc.round(4).to_dict("index"), "strategy": {str(k): v for k, v in st.round(3).to_dict("index").items()}}

    # ---------------- historical P&L at today's costs, with and without 1996-2000
    tcp = pickle.load(open(data / "today_costs_out.pkl", "rb"))
    tt, tc = tcp["table"], tcp["today_costs"]
    lab = {"Full sample, 1996-2025": "Full sample, 1996--2025", "Excluding 1996-2000 (2001-2025)": "Excluding 1996--2000 (2001--2025)",
           "1996-2000 only": "1996--2000 only", "2011-2025": "2011--2025"}
    body = []
    for k, (strat, title) in enumerate([("Dispersion, correlation-weighted", "Panel A: dispersion, correlation-weighted"),
                                        ("Dispersion, vega-neutral", "Panel B: dispersion, vega-neutral"),
                                        ("Short SPX straddle alone", "Panel C: short SPX straddle alone")]):
        if k:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for per, r in tt.loc[strat].iterrows():
            body.append(" & ".join([lab[per], f"{int(r.n)}", ci(r.mid, r.mid_lo, r.mid_hi), ci(r["hist"], r.hist_lo, r.hist_hi),
                                    ci(r.today, r.today_lo, r.today_hi), n(r.today_sh), n(r.mid - r.today)]) + " \\\\")
    (out / "tab_today.tex").write_text(wrap(
        "Historical P\\&L charged at today's costs. Mean P\\&L per tranche (vol points per unit of vega), top-20 names, held to "
        "expiry, 95\\% block-bootstrap CIs. \\emph{Mid}: no transaction costs. \\emph{Historical costs}: all costs as paid at the "
        "time (Table~\\ref{tab:basic}). \\emph{Today's costs}: every tranche keeps its own mid P\\&L and traded hedge notional, "
        f"but pays the median spreads of 2023--2025 entries: option half-spread {tc['hs_stk']:.2f} vol points for the stock "
        f"straddles and {tc['hs_spx']:.3f} for the SPX straddle; hedge half-spread {1e4 * tc['hsr_stk']:.2f}\\,bp for stocks and "
        f"{1e4 * tc['hsr_spx']:.2f}\\,bp for the index; the same hedge fees as before. Sharpe ratio of the today's-costs P\\&L "
        "annualized from non-overlapping tranches; the last column is today's total cost.",
        "tab:today", "lrcccrr",
        "& & & & \\multicolumn{2}{c}{Today's costs} & \\\\ \\cmidrule(lr){5-6} Period & Tranches & Mid (no costs) & "
        "Historical costs & Mean [95\\% CI] & Sharpe & Costs \\\\", body))
    K["today_costs"] = {"costs": {k: float(v) for k, v in tc.items()},
                        "table": {f"{a} | {b}": v for (a, b), v in tt.round(3).to_dict("index").items()}}

    # ---------------- 2003-2025 all-in summary (robustness to the pre-2003 hedge-spread regime)
    T = pickle.load(open(data / "tranches_expiry.pkl", "rb"))
    sig = pd.read_pickle(data / "signals_monthly.pkl")
    cal = pd.read_pickle(data / "spx_daily.pkl").index
    sq = lambda t: float(np.sqrt(max(sig.ic.get(t, np.nan), 0.0)))
    sub = {}
    for nm, lm in [("vn", lambda t: 1.0), ("cw", sq)]:
        for lab, k in [("mid", dict(spread_mult=0, hedge_mult=0)), ("all", dict(spread_mult=1, hedge_mult=1))]:
            x = pd.Series({t: T.daily(t, top=20, long_mult=lm(t), **k).sum() for t in T.entries() if t >= pd.Timestamp("2003-01-01")})
            lo, hi = block_bootstrap_ci(x.values, np.mean, block=3)
            D, _, _ = ladder_daily(T, None, "2003-01-01", "2025-08-29", cal, top=20, long_mult=lm, **k)
            mm = to_monthly(D)["pnl"]
            sub[f"{nm}_{lab}"] = {"mean": round(float(x.mean()), 3), "lo": round(lo, 3), "hi": round(hi, 3),
                                  "sharpe_ladder": round(sharpe(mm.values), 3), "maxDD": round(max_drawdown(mm.values), 2)}
    K["sub2003"] = sub
    json.dump(K, open(res / "key_numbers.json", "w"), indent=1, default=float)
    print(json.dumps(sub, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
