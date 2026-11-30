"""Bid/ask spread paid on the delta hedge, added to the engine legs as column `hsp`.

Traded hedge notional on day d is |h_d - h_{d-1}| = hc_d / bp (hc = fee of `bp` per unit notional, see
listed_engine). The spread paid on that trade is |dh| x relative half-spread of the hedge instrument:
    stocks  CRSP closing quotes: (ask - bid) / (ask + bid), same stock and day. Quotes with bid <= 0,
            ask <= bid or a half-spread above 5% are treated as missing and replaced by the stock's
            median over the previous 21 trading days (then by that day's cross-sectional median).
    index   E-mini S&P 500 future quoted one tick wide (0.25 index points): half-spread 0.125 / SPX.
As for the fee, the hedge is netted against exercise at expiry (no spread on the final unwind).

Run: python -m src.hedge_spread DATA_DIR RAW_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPX_SECID = 108105
BP = {"index": 0.5e-4, "stock": 1e-4}
ES_HALF_TICK = 0.125


def half_spreads(data: Path, raw: Path) -> pd.DataFrame:
    d = pd.read_csv(raw / "crsp_sp500_constituents_daily.csv.gz",
                    usecols=["PERMNO", "DlyCalDt", "DlyBid", "DlyAsk"], parse_dates=["DlyCalDt"])
    d = d.drop_duplicates(["PERMNO", "DlyCalDt"])
    ok = (d.DlyBid > 0) & (d.DlyAsk > d.DlyBid)
    d["hsr"] = np.where(ok, (d.DlyAsk - d.DlyBid) / (d.DlyAsk + d.DlyBid), np.nan)
    d.loc[d.hsr > 0.05, "hsr"] = np.nan
    mem = pd.read_pickle(data / "members_daily.pkl").dropna(subset=["secid"])[["permno", "date", "secid"]]
    d = d.merge(mem, left_on=["PERMNO", "DlyCalDt"], right_on=["permno", "date"], how="inner")
    cal = pd.read_pickle(data / "spx_daily.pkl").index
    H = d.pivot_table(index="date", columns="secid", values="hsr").reindex(cal)
    fill = H.rolling(21, min_periods=1).median().shift(1)
    H = H.fillna(fill)
    xmed = H.median(axis=1)
    H = H.apply(lambda col: col.fillna(xmed))
    spx = pd.read_pickle(data / "spx_daily.pkl")["spx"]
    H[SPX_SECID] = ES_HALF_TICK / spx
    return H


def add_column(data: Path, H: pd.DataFrame):
    stacked = H.stack().rename("hsr")
    stacked.index.names = ["date", "secid"]
    for fn in ["engine_legs_expiry.pkl", "engine_legs.pkl"]:
        legs = pd.read_pickle(data / fn)
        key = pd.MultiIndex.from_arrays([legs.date, legs.secid.astype(float)])
        hsr = stacked.reindex(key).values
        med = float(np.nanmedian(H.drop(columns=[SPX_SECID]).values))
        hsr = np.where(np.isnan(hsr), med, hsr)
        bp = np.where(legs.secid == SPX_SECID, BP["index"], BP["stock"])
        legs["hsp"] = (legs.hc.values / bp * hsr).astype("float32")
        legs.to_pickle(data / fn)
        g = legs.groupby(legs.secid == SPX_SECID)[["hc", "hsp"]].sum()
        print(fn, g.round(1).to_dict())


if __name__ == "__main__":
    data, raw = Path(sys.argv[1]), Path(sys.argv[2])
    H = half_spreads(data, raw)
    H.to_pickle(data / "hedge_halfspread.pkl")
    yr = H.drop(columns=[SPX_SECID]).groupby(H.index.year).median().median(axis=1) * 1e4
    print("median stock half-spread (bp) by year:\n", yr.round(1).to_string())
    print("index half-spread (bp):", (H[SPX_SECID].groupby(H.index.year).mean() * 1e4).round(2).to_dict())
    add_column(data, H)
