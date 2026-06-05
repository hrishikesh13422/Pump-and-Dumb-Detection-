import pandas as pd
import numpy as np
from config import PDI_WEIGHTS

COMPONENTS = {
    "liquidity": ["amihud_illiquidity_20", "bid_ask_spread_proxy", "volume_concentration_20"],
    "volatility": ["garman_klass_volatility_20", "parkinson_volatility_20", "return_volatility_20"],
    "spike": ["kyle_lambda_proxy_20", "price_acceleration_10", "volume_price_divergence_20"],
    "microstructure": ["vpin_proxy", "roll_spread_estimator_20", "tail_risk_ratio_20"],
}

def robust_normalize(s):
    c = s.dropna()
    if len(c) == 0: return pd.Series(0.5, index=s.index)
    med, iqr = c.median(), c.quantile(0.75) - c.quantile(0.25)
    if iqr == 0:
        mn, mx = c.min(), c.max()
        if mx == mn: return pd.Series(0.5, index=s.index)
        return (s - mn) / (mx - mn)
    return 1 / (1 + np.exp(-(s - med) / iqr))

def compute_pdi(df):
    df = df.copy()
    comp_vals = {}
    for comp_name, feats in COMPONENTS.items():
        avail = [f for f in feats if f in df.columns]
        if not avail:
            df[f"pdi_{comp_name}"] = 0.5
        else:
            normed = pd.concat([robust_normalize(df[f]) for f in avail], axis=1)
            df[f"pdi_{comp_name}"] = normed.mean(axis=1)
        comp_vals[comp_name] = df[f"pdi_{comp_name}"]
    # Weighted geometric mean
    log_sum = pd.Series(0.0, index=df.index)
    tw = 0
    for name, vals in comp_vals.items():
        w = PDI_WEIGHTS[name]
        log_sum += w * np.log(vals.clip(lower=1e-6))
        tw += w
    df["pdi_score"] = np.exp(log_sum / tw).clip(0, 1)
    df["pdi_risk_level"] = pd.cut(df["pdi_score"], bins=[0, 0.3, 0.5, 0.7, 0.85, 1.0],
        labels=["Very Low", "Low", "Moderate", "High", "Critical"], include_lowest=True)
    return df
