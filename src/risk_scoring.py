import pandas as pd
import numpy as np
from config import RISK_WEIGHTS, DECAY_HALFLIFE

def score_channels(df):
    ref = df["pump_date"].max()
    g = df.groupby("channel")
    s = pd.DataFrame({"frequency_raw": g.size(), "success_rate": g["success"].mean()})
    s["frequency_norm"] = s["frequency_raw"] / s["frequency_raw"].max()
    s["recency_score"] = g.apply(lambda x: np.exp(-np.log(2) * (ref - x["pump_date"]).dt.days / DECAY_HALFLIFE).mean())
    s["target_diversity"] = g["currency"].nunique() / df["currency"].nunique()
    w = RISK_WEIGHTS
    s["risk_score"] = (w["frequency"] * s["frequency_norm"] + w["success"] * s["success_rate"] +
                       w["recency"] * s["recency_score"] + w["diversity"] * s["target_diversity"]).clip(0, 1)
    s["risk_tier"] = pd.cut(s["risk_score"], bins=[0, 0.25, 0.5, 0.75, 1.0],
        labels=["Low", "Medium", "High", "Critical"], include_lowest=True)
    s["confidence"] = (1 - np.exp(-0.1 * s["frequency_raw"])).round(3)
    return s.sort_values("risk_score", ascending=False).reset_index()

def score_currencies(df):
    g = df.groupby("currency")
    s = pd.DataFrame({"times_pumped": g.size(), "channels_targeting": g["channel"].nunique(), "success_rate": g["success"].mean()})
    s["pump_freq_norm"] = s["times_pumped"] / s["times_pumped"].max()
    s["multi_channel_score"] = s["channels_targeting"] / df["channel"].nunique()
    ref = df["pump_date"].max()
    s["recency_score"] = g.apply(lambda x: np.exp(-np.log(2) * (ref - x["pump_date"]).dt.days / DECAY_HALFLIFE).mean())
    s["vulnerability_score"] = (0.35*s["pump_freq_norm"] + 0.25*s["multi_channel_score"] +
                                 0.25*s["success_rate"] + 0.15*s["recency_score"]).clip(0, 1)
    s["risk_tier"] = pd.cut(s["vulnerability_score"], bins=[0, 0.25, 0.5, 0.75, 1.0],
        labels=["Low", "Medium", "High", "Critical"], include_lowest=True)
    return s.sort_values("vulnerability_score", ascending=False).reset_index()
