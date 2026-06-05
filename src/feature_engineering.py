import pandas as pd
import numpy as np
from config import ROLLING_WINDOWS

class FeatureEngine:
    def __init__(self, df):
        self.df = df.copy()
        if "timestamp" in self.df.columns:
            self.df = self.df.sort_values("timestamp").reset_index(drop=True)
        self.df["returns"] = self.df["close"].pct_change()
        self.df["log_returns"] = np.log(self.df["close"] / self.df["close"].shift(1))
        self.df["dollar_volume"] = self.df["close"] * self.df["volume"]

    def compute_all(self):
        self._basic()
        self._volatility()
        self._liquidity()
        self._microstructure()
        self._price_patterns()
        self.df = self.df.replace([np.inf, -np.inf], np.nan)
        return self.df

    def _basic(self):
        for w in ROLLING_WINDOWS:
            self.df[f"returns_mean_{w}"] = self.df["returns"].rolling(w).mean()
            self.df[f"volume_std_{w}"] = self.df["volume"].rolling(w).std()
            self.df[f"volume_mean_{w}"] = self.df["volume"].rolling(w).mean()
            self.df[f"price_range_{w}"] = (self.df["high"].rolling(w).max() - self.df["low"].rolling(w).min()) / self.df["close"]
            safe = self.df["volume"].rolling(w).mean().replace(0, np.nan)
            self.df[f"volume_momentum_{w}"] = self.df["volume"] / safe

    def _volatility(self):
        for w in ROLLING_WINDOWS:
            self.df[f"return_volatility_{w}"] = self.df["returns"].rolling(w).std()
        hl2 = np.log(self.df["high"] / self.df["low"]) ** 2
        for w in [10, 20]:
            self.df[f"parkinson_volatility_{w}"] = np.sqrt(hl2.rolling(w).mean() / (4 * np.log(2)))
            gk = 0.5 * np.log(self.df["high"]/self.df["low"])**2 - (2*np.log(2)-1) * np.log(self.df["close"]/self.df["open"])**2
            self.df[f"garman_klass_volatility_{w}"] = np.sqrt(gk.rolling(w).mean().clip(lower=0))

    def _liquidity(self):
        safe_dv = self.df["dollar_volume"].replace(0, np.nan)
        illiq = self.df["returns"].abs() / safe_dv
        for w in [10, 20]:
            self.df[f"amihud_illiquidity_{w}"] = illiq.rolling(w).mean()
        # Corwin-Schultz spread
        h, l = np.log(self.df["high"]), np.log(self.df["low"])
        beta = (h - l)**2 + (h.shift(1) - l.shift(1))**2
        h2 = pd.concat([h, h.shift(1)], axis=1).max(axis=1)
        l2 = pd.concat([l, l.shift(1)], axis=1).min(axis=1)
        gamma = (h2 - l2)**2
        ratio = (np.sqrt(2*beta) - np.sqrt(beta)) / (3 - 2*np.sqrt(2))
        alpha = ratio.clip(lower=0)
        self.df["bid_ask_spread_proxy"] = (2*(np.exp(alpha)-1)/(1+np.exp(alpha))).clip(0, 1)
        for w in [10, 20]:
            rs = self.df["volume"].rolling(w).sum().replace(0, np.nan)
            share = self.df["volume"] / rs
            self.df[f"volume_concentration_{w}"] = (share**2).rolling(w).sum()
            avg = self.df["volume"].rolling(w).mean().replace(0, np.nan)
            self.df[f"turnover_ratio_{w}"] = self.df["volume"] / avg

    def _microstructure(self):
        hl = (self.df["high"] - self.df["low"]).replace(0, np.nan)
        buy = self.df["volume"] * ((self.df["close"] - self.df["low"]) / hl).fillna(0.5)
        sell = self.df["volume"] * ((self.df["high"] - self.df["close"]) / hl).fillna(0.5)
        imb = (buy - sell).abs()
        tv = self.df["volume"].replace(0, np.nan)
        self.df["vpin_proxy"] = (imb.rolling(20).mean() / tv.rolling(20).mean()).clip(0, 1)
        pc = self.df["close"].diff().abs()
        sv = (self.df["volume"] * np.sign(self.df["close"] - self.df["open"])).abs().replace(0, np.nan)
        lam = pc / sv
        for w in [20]:
            self.df[f"kyle_lambda_proxy_{w}"] = lam.rolling(w).mean()
        dp = self.df["close"].diff()
        for w in [20]:
            cov = dp.rolling(w).apply(lambda x: np.cov(x[:-1], x[1:])[0,1] if len(x)>2 else 0, raw=True)
            self.df[f"roll_spread_estimator_{w}"] = np.sqrt((-cov).clip(lower=0))

    def _price_patterns(self):
        vel = self.df["close"].diff()
        acc = vel.diff()
        for w in [5, 10]:
            self.df[f"price_acceleration_{w}"] = acc.rolling(w).mean()
        for w in [10, 20]:
            vn = self.df["volume"].rolling(w).apply(lambda x: (x[-1]-x.mean())/(x.std()+1e-10), raw=True)
            rn = self.df["returns"].rolling(w).apply(lambda x: (x[-1]-x.mean())/(x.std()+1e-10), raw=True)
            self.df[f"volume_price_divergence_{w}"] = vn - rn.abs()
        for w in [20, 50]:
            self.df[f"tail_risk_ratio_{w}"] = self.df["returns"].rolling(w).apply(
                lambda x: (np.abs(x) > 2*x.std()).sum()/len(x) if x.std()>0 else 0, raw=True)
        for w in [20]:
            self.df[f"mean_reversion_speed_{w}"] = self.df["returns"].rolling(w).apply(
                lambda x: np.corrcoef(x[:-1], x[1:])[0,1] if len(x)>3 and np.std(x)>0 else 0, raw=True)

    def feature_columns(self):
        skip = {"timestamp","open","high","low","close","volume","returns","log_returns","dollar_volume","label","currency","pump_date"}
        return [c for c in self.df.columns if c not in skip]
