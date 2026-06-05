import pandas as pd
import numpy as np
from datetime import timedelta

def compute_signals(df, windows=[6, 12, 24, 48]):
    df = df.copy()
    for w in windows:
        if "pdi_score" in df.columns:
            df[f"pdi_velocity_sw{w}"] = df["pdi_score"].rolling(w).apply(
                lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) >= 3 else 0, raw=True)
            df[f"pdi_max_sw{w}"] = df["pdi_score"].rolling(w).max()
        if "volume" in df.columns:
            vm, vs = df["volume"].rolling(w*4).mean(), df["volume"].rolling(w*4).std().replace(0, np.nan)
            df[f"vol_zscore_sw{w}"] = (df["volume"].rolling(w).mean() - vm) / vs
        if "return_volatility_20" in df.columns:
            vb = df["return_volatility_20"].rolling(w*4).mean().replace(0, np.nan)
            df[f"vol_ratio_sw{w}"] = df["return_volatility_20"].rolling(w).mean() / vb
    return df

def compute_alerts(df, threshold=0.75):
    df = df.copy()
    sig_cols = [c for c in df.columns if any(c.startswith(p) for p in ["pdi_velocity_sw", "pdi_max_sw", "vol_zscore_sw", "vol_ratio_sw"])]
    if not sig_cols:
        df["alert_score"] = 0.0
        df["alert_level"] = "LOW"
        return df
    scores = pd.DataFrame(index=df.index)
    for c in sig_cols:
        scores[c] = df[c].rank(pct=True)
    df["alert_score"] = scores.mean(axis=1).fillna(0)
    conditions = [df["alert_score"] >= 0.9, df["alert_score"] >= 0.75, df["alert_score"] >= 0.6, df["alert_score"] >= 0.4]
    df["alert_level"] = np.select(conditions, ["CRITICAL", "HIGH", "MEDIUM", "LOW"], default="LOW")
    return df

def backtest(df, pump_timestamps, threshold=0.75):
    if "timestamp" not in df.columns or "alert_score" not in df.columns:
        return {}
    results = {"threshold": threshold, "total_pumps": len(pump_timestamps), "detected": 0, "lead_times": [], "missed": []}
    for pt in pump_timestamps:
        pt = pd.Timestamp(pt)
        if pt.tzinfo: pt = pt.tz_localize(None)
        pre = df[(df["timestamp"] >= pt - timedelta(hours=24)) & (df["timestamp"] < pt)]
        if not pre.empty:
            alerts = pre[pre["alert_score"] >= threshold]
            if not alerts.empty:
                results["detected"] += 1
                lt = (pt - alerts["timestamp"].min()).total_seconds() / 3600
                results["lead_times"].append(round(float(lt), 2))
            else:
                results["missed"].append(str(pt))
        else:
            results["missed"].append(str(pt))
    # False positives
    pump_idx = set()
    for pt in pump_timestamps:
        pt = pd.Timestamp(pt)
        if pt.tzinfo: pt = pt.tz_localize(None)
        rng = df[(df["timestamp"] >= pt - timedelta(hours=24)) & (df["timestamp"] <= pt + timedelta(hours=24))].index
        pump_idx.update(rng)
    fp = df[(~df.index.isin(pump_idx)) & (df["alert_score"] >= threshold)]
    total_non = len(df) - len(pump_idx)
    results["false_alerts"] = len(fp)
    results["fpr"] = round(len(fp) / max(total_non, 1), 4)
    results["detection_rate"] = round(results["detected"] / max(results["total_pumps"], 1), 4)
    if results["lead_times"]:
        results["mean_lead_time_h"] = round(float(np.mean(results["lead_times"])), 2)
        results["median_lead_time_h"] = round(float(np.median(results["lead_times"])), 2)
    return results
