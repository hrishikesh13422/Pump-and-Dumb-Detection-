import pandas as pd
import numpy as np
from datetime import timedelta

def generate_mixed(ohlcv_df, pump_timestamps, ratio=3.0, pump_window_h=24, buffer_h=6):
    df = ohlcv_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    pts = [pd.Timestamp(t) for t in pump_timestamps]
    df["label"] = 0
    df["_buffer"] = False
    for pt in pts:
        if pt.tzinfo: pt = pt.tz_localize(None)
        pm = (df["timestamp"] >= pt - timedelta(hours=1)) & (df["timestamp"] <= pt + timedelta(hours=pump_window_h))
        df.loc[pm, "label"] = 1
        bm = (df["timestamp"] >= pt - timedelta(hours=buffer_h)) & (df["timestamp"] <= pt + timedelta(hours=pump_window_h+buffer_h)) & (~pm)
        df.loc[bm, "_buffer"] = True
    pump_rows = df[df["label"] == 1]
    normal_cands = df[(df["label"] == 0) & (~df["_buffer"])]
    n_pump = len(pump_rows)
    n_normal = min(int(n_pump * ratio), len(normal_cands))
    if n_normal > 0:
        sampled = normal_cands.sample(n=n_normal, random_state=42)
    else:
        sampled = normal_cands
    mixed = pd.concat([pump_rows, sampled], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    mixed = mixed.drop(columns=["_buffer"], errors="ignore")
    return mixed, {"total": len(mixed), "pump": n_pump, "normal": n_normal, "ratio": round(n_normal/max(n_pump,1), 2)}

def temporal_split(df, train=0.7, val=0.15):
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    t1, t2 = int(n*train), int(n*(train+val))
    return df.iloc[:t1].copy(), df.iloc[t1:t2].copy(), df.iloc[t2:].copy()
