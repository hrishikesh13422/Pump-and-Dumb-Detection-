import pandas as pd
import numpy as np
from typing import Tuple, List

def generate_matched_ohlcv(events_df, n_currencies=12, seed=42):
    np.random.seed(seed)
    pumps = events_df[events_df["success"] == 1].dropna(subset=["pump_date"]).copy()
    pumps["pump_date"] = pd.to_datetime(pumps["pump_date"])
    # Strip timezone if present
    if pumps["pump_date"].dt.tz is not None:
        pumps["pump_date"] = pumps["pump_date"].dt.tz_localize(None)
    top = events_df["currency"].value_counts().head(n_currencies).index.tolist()
    all_dfs, all_pts = [], []
    for curr in top:
        cp = pumps[pumps["currency"] == curr]["pump_date"].tolist()
        start, end, n = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-03-01"), 6000
        ts = pd.date_range(start=start, periods=n, freq="60min")
        bp = np.random.uniform(0.02, 2.0)
        sigma = np.random.uniform(0.015, 0.04)
        dt = 1 / (24)
        prices = np.zeros(n); prices[0] = bp
        for i in range(1, n):
            mr = -0.003 * (prices[i-1] - bp) / bp
            prices[i] = prices[i-1] * np.exp(np.random.normal(mr, sigma * np.sqrt(dt)))
        vol = np.random.lognormal(8, 0.8, n) * (1 + 0.3 * np.sin(2 * np.pi * np.array(ts.hour) / 24))
        for pt in cp:
            pt = pd.Timestamp(pt)
            if pt.tzinfo: pt = pt.tz_localize(None)
            all_pts.append(pt)
            idx = int(np.argmin(np.abs((ts - pt).total_seconds())))
            if idx < 30 or idx >= n - 30: continue
            mag = np.random.uniform(0.5, 3.0)
            pd_dur, dd_dur = np.random.randint(3, 6), np.random.randint(6, 12)
            for j in range(1, 20):
                if idx - j >= 0:
                    vol[idx-j] *= (1 + 0.3 * np.exp(-j/4))
                    prices[idx-j] *= (1 + 0.008 * np.exp(-j/5))
            for j in range(pd_dur):
                if idx+j < n:
                    prices[idx+j] *= (1 + mag*(pd_dur-j)/(pd_dur**2)*2)
                    vol[idx+j] *= np.random.uniform(15, 40)
            ds = idx + pd_dur
            for j in range(dd_dur):
                if ds+j < n:
                    prices[ds+j] *= max(0.3, 1 - mag*0.8*(dd_dur-j)/(dd_dur**2)*2)
                    vol[ds+j] *= np.random.uniform(8, 20)
        op = np.roll(prices, 1); op[0] = bp
        iv = sigma * np.sqrt(dt) * 0.4
        hi = np.maximum(prices, op) * (1 + np.abs(np.random.normal(0, iv, n)))
        lo = np.minimum(prices, op) * (1 - np.abs(np.random.normal(0, iv, n)))
        hi = np.maximum(hi, np.maximum(prices, op))
        lo = np.minimum(lo, np.minimum(prices, op))
        lo = np.maximum(lo, 1e-8)
        all_dfs.append(pd.DataFrame({"timestamp": ts, "open": op, "high": hi, "low": lo, "close": prices, "volume": vol, "currency": curr}))
    return pd.concat(all_dfs, ignore_index=True).sort_values("timestamp").reset_index(drop=True), sorted(set(all_pts))
