import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings("ignore")
from config import ML_RF, ML_GB

class Classifier:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.results = {}

    def train_eval(self, X_train, y_train, X_test, y_test, model_name="random_forest", label="default"):
        Xtr = pd.DataFrame(self.scaler.fit_transform(X_train.fillna(0)), columns=X_train.columns)
        Xte = pd.DataFrame(self.scaler.transform(X_test.fillna(0)), columns=X_test.columns)
        model = RandomForestClassifier(**ML_RF) if model_name == "random_forest" else GradientBoostingClassifier(**ML_GB)
        model.fit(Xtr, y_train)
        self.models[label] = model
        yp = model.predict(Xte)
        ypr = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else None
        m = {
            "label": label, "model": model_name,
            "accuracy": round(accuracy_score(y_test, yp), 4),
            "precision": round(precision_score(y_test, yp, zero_division=0), 4),
            "recall": round(recall_score(y_test, yp, zero_division=0), 4),
            "f1_score": round(f1_score(y_test, yp, zero_division=0), 4),
            "confusion_matrix": confusion_matrix(y_test, yp).tolist(),
            "n_features": len(X_train.columns),
        }
        if ypr is not None:
            try: m["roc_auc"] = round(roc_auc_score(y_test, ypr), 4)
            except: m["roc_auc"] = None
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
            m["feature_importance"] = imp.head(15).to_dict()
        self.results[label] = m
        return m

    def cross_val(self, X, y, model_name="random_forest", label="cv"):
        Xs = pd.DataFrame(self.scaler.fit_transform(X.fillna(0)), columns=X.columns)
        model = RandomForestClassifier(**ML_RF) if model_name == "random_forest" else GradientBoostingClassifier(**ML_GB)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_validate(model, Xs, y, cv=cv, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"], return_train_score=False)
        r = {"label": label, "model": model_name}
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            s = scores[f"test_{metric}"]
            r[metric] = {"mean": round(float(np.mean(s)), 4), "std": round(float(np.std(s)), 4),
                         "folds": [round(float(x), 4) for x in s]}
        self.results[label] = r
        return r

    def ablation(self, df, all_cols, label_col="label"):
        groups = {
            "baseline_only": ["return_volatility_20", "volume_std_20", "returns_mean_20"],
            "liquidity_features": ["amihud_illiquidity_20", "bid_ask_spread_proxy", "volume_concentration_20", "turnover_ratio_20"],
            "microstructure_features": ["vpin_proxy", "kyle_lambda_proxy_20", "roll_spread_estimator_20"],
            "pdi_enhanced": ["pdi_score"],
            "all_structural": all_cols,
        }
        y = df[label_col].astype(int)
        results = {}
        for gname, feats in groups.items():
            if feats == all_cols:
                cols = [c for c in all_cols if c in df.columns]
            else:
                cols = [c for c in feats if c in df.columns]
            if not cols: continue
            X = df[cols].copy()
            r = self.cross_val(X, y, "random_forest", f"ablation_{gname}")
            r["group"] = gname
            r["n_features"] = len(cols)
            results[gname] = r
        # Compute improvement
        if "baseline_only" in results:
            bf1 = results["baseline_only"]["f1"]["mean"]
            for gn, r in results.items():
                cf1 = r["f1"]["mean"]
                r["improvement"] = round((cf1 - bf1) / max(bf1, 1e-6) * 100, 2)
        # Significance tests
        keys = [k for k in results if "f1" in results[k] and "folds" in results[k]["f1"]]
        for i in range(len(keys)):
            for j in range(i+1, len(keys)):
                f1, f2 = results[keys[i]]["f1"]["folds"], results[keys[j]]["f1"]["folds"]
                if len(f1) == len(f2):
                    t, p = stats.ttest_rel(f1, f2)
                    results[f"sig_{keys[i]}_vs_{keys[j]}"] = {"t": round(float(t), 4), "p": round(float(p), 4), "significant": p < 0.05}
        return results
