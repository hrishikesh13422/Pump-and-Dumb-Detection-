import pandas as pd
import numpy as np
from datetime import timedelta

def event_summary(df):
    return {
        "total_events": len(df),
        "unique_channels": int(df["channel"].nunique()),
        "unique_currencies": int(df["currency"].nunique()),
        "unique_exchanges": int(df["exchange"].nunique()) if "exchange" in df.columns else 0,
        "overall_success_rate": round(float(df["success"].mean()), 4),
        "date_range_start": str(df["pump_date"].min()),
        "date_range_end": str(df["pump_date"].max()),
        "top_channels": df["channel"].value_counts().head(10).to_dict(),
        "top_currencies": df["currency"].value_counts().head(10).to_dict(),
    }

def channel_profile(df):
    g = df.groupby("channel")
    p = pd.DataFrame({
        "total_pumps": g.size(),
        "success_rate": g["success"].mean(),
        "unique_currencies": g["currency"].nunique(),
        "first_pump": g["pump_date"].min(),
        "last_pump": g["pump_date"].max(),
    })
    p["activity_days"] = (p["last_pump"] - p["first_pump"]).dt.days
    p["pumps_per_month"] = np.where(p["activity_days"] > 0, p["total_pumps"] / (p["activity_days"] / 30.0), p["total_pumps"])
    ref = df["pump_date"].max()
    p["days_since_last"] = (ref - p["last_pump"]).dt.days
    return p.sort_values("total_pumps", ascending=False).reset_index()

def currency_profile(df):
    g = df.groupby("currency")
    p = pd.DataFrame({
        "times_pumped": g.size(),
        "unique_channels": g["channel"].nunique(),
        "success_rate": g["success"].mean(),
    })
    p["multi_channel_ratio"] = p["unique_channels"] / p["unique_channels"].max()
    return p.sort_values("times_pumped", ascending=False).reset_index()

def temporal_patterns(df):
    df2 = df.copy()
    df2["month"] = df2["pump_date"].dt.to_period("M")
    df2["weekday"] = df2["pump_date"].dt.day_name()
    df2["hour"] = df2["pump_date"].dt.hour
    monthly = df2.groupby("month").size()
    trend_slope = 0.0
    trend_dir = "insufficient_data"
    if len(monthly) >= 3:
        t = np.polyfit(range(len(monthly)), monthly.values, 1)
        trend_slope = round(float(t[0]), 4)
        trend_dir = "increasing" if t[0] > 0 else "decreasing"
    return {
        "monthly_counts": {str(k): int(v) for k, v in monthly.items()},
        "weekday_dist": df2["weekday"].value_counts().to_dict(),
        "hourly_dist": {int(k): int(v) for k, v in df2["hour"].value_counts().sort_index().items()},
        "trend_slope": trend_slope,
        "trend_direction": trend_dir,
    }

def detect_coordination(df, window_hours=4.0):
    df2 = df.sort_values("pump_date")
    results = []
    for curr in df2["currency"].unique():
        cd = df2[df2["currency"] == curr].sort_values("pump_date")
        if len(cd) < 2:
            continue
        for i in range(len(cd)):
            end = cd.iloc[i]["pump_date"] + timedelta(hours=window_hours)
            cluster = cd[(cd["pump_date"] >= cd.iloc[i]["pump_date"]) & (cd["pump_date"] <= end)]
            if cluster["channel"].nunique() > 1:
                results.append({"currency": curr, "channels": cluster["channel"].nunique(), "events": len(cluster)})
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).drop_duplicates(subset=["currency"]).sort_values("channels", ascending=False).reset_index(drop=True)
