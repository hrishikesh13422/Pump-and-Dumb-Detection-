"""
Crypto Pump Detection & Early Warning System v2
Trained on real Telegram pump dataset. Also handles custom datasets with same columns.
Usage: python main.py                    (uses data/market_data.csv)
       python main.py --data myfile.csv  (uses custom dataset)
"""
import os, sys, json, argparse, warnings, io, contextlib
from datetime import datetime
import pandas as pd
import numpy as np
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config import *
from src.data_ingestion import load_event_dataset
from src.event_analytics import event_summary, channel_profile, currency_profile, temporal_patterns, detect_coordination
from src.ohlcv_generator import generate_matched_ohlcv
from src.feature_engineering import FeatureEngine
from src.pdi_engine import compute_pdi
from src.risk_scoring import score_channels, score_currencies
from src.mixed_dataset import generate_mixed, temporal_split
from src.ml_classifier import Classifier
from src.early_warning import compute_signals, compute_alerts, backtest

def run(data_path=None):
    print("=" * 70)
    print("  CRYPTO PUMP DETECTION & EARLY WARNING SYSTEM v2")
    print("=" * 70, "\n")

    # === PHASE 1: LOAD DATA ===
    print("[PHASE 1] Loading Dataset")
    print("-" * 40)
    dp = data_path or os.path.join(DATA_DIR, "market_data.csv")
    if not os.path.exists(dp):
        print(f"  ERROR: File not found: {dp}")
        print(f"  Place your CSV in: {os.path.join(DATA_DIR, 'market_data.csv')}")
        return
    events = load_event_dataset(dp)
    print(f"  Events: {len(events)} | Channels: {events['channel'].nunique()} | Currencies: {events['currency'].nunique()}")
    print(f"  Success rate: {events['success'].mean():.1%}")
    print(f"  Date range: {events['pump_date'].min()} to {events['pump_date'].max()}\n")

    # === PHASE 2: EVENT ANALYTICS ===
    print("[PHASE 2] Event Analytics")
    print("-" * 40)
    summary = event_summary(events)
    ch_prof = channel_profile(events)
    cu_prof = currency_profile(events)
    temporal = temporal_patterns(events)
    coord = detect_coordination(events)
    print(f"  Trend: {temporal['trend_direction']} | Coordinated events: {len(coord)}")
    print(f"  Top channel: {list(summary['top_channels'].keys())[0]}\n")

    # === PHASE 3: RISK SCORING ===
    print("[PHASE 3] Risk Scoring")
    print("-" * 40)
    ch_risks = score_channels(events)
    cu_risks = score_currencies(events)
    print(f"  Top risk channel: {ch_risks.iloc[0]['channel']} ({ch_risks.iloc[0]['risk_score']:.3f})")
    print(f"  Top vulnerable currency: {cu_risks.iloc[0]['currency']} ({cu_risks.iloc[0]['vulnerability_score']:.3f})\n")

    # === PHASE 4: OHLCV GENERATION ===
    print("[PHASE 4] Generating Matched OHLCV")
    print("-" * 40)
    ohlcv, pump_ts = generate_matched_ohlcv(events)
    print(f"  OHLCV rows: {len(ohlcv)} | Currencies: {ohlcv['currency'].nunique()} | Pump timestamps: {len(pump_ts)}\n")

    # === PHASE 5: FEATURE ENGINEERING ===
    print("[PHASE 5] Feature Engineering")
    print("-" * 40)
    feat_dfs = []
    currencies = ohlcv["currency"].unique()
    for i, curr in enumerate(currencies):
        cdf = ohlcv[ohlcv["currency"] == curr].copy()
        if len(cdf) < 60: continue
        fe = FeatureEngine(cdf)
        with contextlib.redirect_stdout(io.StringIO()):
            fdf = fe.compute_all()
        fdf["currency"] = curr
        feat_dfs.append(fdf)
        if (i+1) % 4 == 0: print(f"  Processed {i+1}/{len(currencies)} currencies...")
    featured = pd.concat(feat_dfs, ignore_index=True)
    fcols = FeatureEngine(ohlcv[ohlcv["currency"]==currencies[0]].head(100)).compute_all()
    feature_cols = [c for c in fcols.columns if c not in {"timestamp","open","high","low","close","volume","returns","log_returns","dollar_volume","label","currency"}]
    print(f"  Features: {len(feature_cols)} | Total rows: {len(featured)}\n")

    # === PHASE 6: PDI ===
    print("[PHASE 6] Pump Difficulty Index (PDI)")
    print("-" * 40)
    pdi_df = compute_pdi(featured)
    pdi_valid = pdi_df["pdi_score"].dropna()
    pdi_stats = pdi_valid.describe()
    risk_dist = pdi_df["pdi_risk_level"].value_counts().to_dict()
    print(f"  PDI Mean: {pdi_stats['mean']:.4f} | Std: {pdi_stats['std']:.4f} | Range: [{pdi_stats['min']:.4f}, {pdi_stats['max']:.4f}]")
    print(f"  Risk distribution: {risk_dist}\n")

    # === PHASE 7: MIXED DATASET ===
    print("[PHASE 7] Mixed Dataset")
    print("-" * 40)
    mixed, mix_info = generate_mixed(pdi_df, pump_ts)
    print(f"  Total: {mix_info['total']} | Pump: {mix_info['pump']} | Normal: {mix_info['normal']}\n")

    # === PHASE 8: ML CLASSIFICATION ===
    print("[PHASE 8] ML Classification")
    print("-" * 40)
    ml_cols = [c for c in feature_cols if c in mixed.columns]
    if "pdi_score" in mixed.columns: ml_cols = list(set(ml_cols + ["pdi_score"]))
    valid = mixed[mixed[ml_cols].notna().sum(axis=1) > len(ml_cols)*0.5].copy()
    if len(valid) > 5000:
        p_rows = valid[valid["label"]==1]
        n_rows = valid[valid["label"]==0].sample(n=min(3000, len(valid[valid["label"]==0])), random_state=42)
        valid = pd.concat([p_rows, n_rows]).sort_values("timestamp").reset_index(drop=True)
        print(f"  Dataset capped: {len(valid)} rows")

    clf = Classifier()
    ml_res, gb_res, abl_res = {}, {}, {}
    if "label" in valid.columns and len(valid) >= 50 and valid["label"].nunique() == 2:
        train, val_d, test = temporal_split(valid)
        Xtr, ytr = train[ml_cols].fillna(0), train["label"].astype(int)
        Xte, yte = test[ml_cols].fillna(0), test["label"].astype(int)
        print("  Training Random Forest...")
        ml_res = clf.train_eval(Xtr, ytr, Xte, yte, "random_forest", "rf_full")
        print(f"  RF -> Acc: {ml_res['accuracy']} | Prec: {ml_res['precision']} | Rec: {ml_res['recall']} | F1: {ml_res['f1_score']} | AUC: {ml_res.get('roc_auc','N/A')}")
        print("  Training Gradient Boosting...")
        gb_res = clf.train_eval(Xtr, ytr, Xte, yte, "gradient_boosting", "gb_full")
        print(f"  GB -> F1: {gb_res['f1_score']} | RF F1: {ml_res['f1_score']}")
        print("  Running ablation study...")
        abl_res = clf.ablation(valid, ml_cols)
        for g, r in abl_res.items():
            if isinstance(r, dict) and "f1" in r:
                print(f"    {g}: F1={r['f1']['mean']:.4f} (delta: {r.get('improvement','--')}%)")
    print()

    # === PHASE 9: EARLY WARNING ===
    print("[PHASE 9] Early Warning")
    print("-" * 40)
    ew_df = compute_signals(pdi_df)
    ew_df = compute_alerts(ew_df)
    alert_cnt = (ew_df["alert_level"] != "LOW").sum()
    crit_cnt = (ew_df["alert_level"] == "CRITICAL").sum()
    print(f"  Alerts: {alert_cnt} | Critical: {crit_cnt}")
    bt = backtest(ew_df, pump_ts) if pump_ts else {}
    if bt:
        print(f"  Detection rate: {bt.get('detection_rate','N/A')} | Lead time: {bt.get('mean_lead_time_h','N/A')}h | FPR: {bt.get('fpr','N/A')}")
    print()

    # === PHASE 10: EXPLAINABILITY ===
    print("[PHASE 10] Explainability")
    print("-" * 40)
    feat_imp = {}
    if ml_res and "rf_full" in clf.models:
        model = clf.models["rf_full"]
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
            feat_imp = imp.head(12).to_dict()
            print(f"  Top 3: {list(feat_imp.keys())[:3]}")
    print()

    # === PHASE 11: SAVE OUTPUTS ===
    print("[PHASE 11] Saving Outputs")
    print("-" * 40)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    ch_risks.to_csv(os.path.join(OUTPUT_DIR, "channel_risk_scores.csv"), index=False)
    cu_risks.to_csv(os.path.join(OUTPUT_DIR, "currency_vulnerability_scores.csv"), index=False)
    pdi_out = pdi_df[["timestamp","close","volume","pdi_score","pdi_risk_level","currency"]].dropna(subset=["pdi_score"])
    pdi_out.to_csv(os.path.join(OUTPUT_DIR, "pdi_scores.csv"), index=False)
    if ml_res and "rf_full" in clf.models:
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler()
        Xp = valid[ml_cols].fillna(0)
        Xs = sc.fit_transform(Xp)
        pred = clf.models["rf_full"].predict(Xs)
        prob = clf.models["rf_full"].predict_proba(Xs)[:,1]
        pdf = pd.DataFrame({"prediction": pred, "probability": prob, "actual": valid["label"].values})
        if "timestamp" in valid.columns: pdf["timestamp"] = valid["timestamp"].values
        pdf.to_csv(os.path.join(OUTPUT_DIR, "predictions.csv"), index=False)

    # Dashboard JSON
    dash = {
        "summary": summary, "temporal": temporal,
        "pdi_stats": {k: round(float(v),4) if isinstance(v,(float,np.floating)) else int(v) if isinstance(v,(int,np.integer)) else v for k,v in pdi_stats.to_dict().items()},
        "risk_distribution": {str(k): int(v) for k,v in risk_dist.items()},
        "classification_rf": {k:v for k,v in ml_res.items() if k in ["accuracy","precision","recall","f1_score","roc_auc"]} if ml_res else {},
        "classification_gb": {k:v for k,v in gb_res.items() if k in ["accuracy","precision","recall","f1_score","roc_auc"]} if gb_res else {},
        "top_channels": ch_risks.head(15).to_dict(orient="records"),
        "top_currencies": cu_risks.head(15).to_dict(orient="records"),
        "early_warning": bt,
        "alert_levels": ew_df["alert_level"].value_counts().to_dict(),
        "coordination_events": len(coord),
        "ablation": [{
            "group": g, "f1": r["f1"]["mean"], "n_features": r.get("n_features",0), "improvement": r.get("improvement",0)
        } for g,r in abl_res.items() if isinstance(r,dict) and "f1" in r],
        "feature_importance": [{"name":k,"importance":round(float(v),4)} for k,v in list(feat_imp.items())[:12]],
    }
    with open(os.path.join(OUTPUT_DIR, "dashboard_data.json"), "w", encoding="utf-8") as f:
        json.dump(dash, f, indent=2, default=str)
    # Auto-copy to dashboard so React app picks it up
    dash_pub = os.path.join(ROOT, "dashboard", "public")
    os.makedirs(dash_pub, exist_ok=True)
    with open(os.path.join(dash_pub, "dashboard_data.json"), "w", encoding="utf-8") as f:
        json.dump(dash, f, indent=2, default=str)

    # HTML Report
    _generate_report(dash, os.path.join(REPORT_DIR, "research_report.html"))

    print(f"  Saved to: {OUTPUT_DIR}")
    print()
    print("=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Events:        {summary['total_events']} | Channels: {summary['unique_channels']} | Currencies: {summary['unique_currencies']}")
    print(f"  Features:      {len(feature_cols)} structural")
    print(f"  PDI:           mean={pdi_stats['mean']:.4f} range=[{pdi_stats['min']:.4f}, {pdi_stats['max']:.4f}]")
    if ml_res: print(f"  RF:            F1={ml_res['f1_score']} Acc={ml_res['accuracy']} Prec={ml_res['precision']}")
    if gb_res: print(f"  GB:            F1={gb_res['f1_score']} Acc={gb_res['accuracy']}")
    if bt: print(f"  Early Warning: detect={bt.get('detection_rate','N/A')} lead={bt.get('mean_lead_time_h','N/A')}h fpr={bt.get('fpr','N/A')}")
    print(f"  Report:        {os.path.join(REPORT_DIR, 'research_report.html')}")
    print("=" * 70)


def _generate_report(data, path):
    css = "body{font-family:system-ui;background:#0f0f13;color:#e0e0e0;padding:2rem;line-height:1.6;margin:0}"
    css += ".c{max-width:1100px;margin:0 auto}h1{color:#00e5ff;font-size:1.8rem}h2{color:#7c4dff;border-bottom:1px solid #2a2a35;padding-bottom:.5rem;margin-top:2rem}"
    css += ".card{background:#1a1a24;border:1px solid #2a2a35;border-radius:8px;padding:1.5rem;margin:1rem 0}"
    css += ".mg{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem;margin:1rem 0}"
    css += ".mb{background:#12121a;border:1px solid #2a2a35;border-radius:6px;padding:1rem;text-align:center}"
    css += ".mv{font-size:1.6rem;font-weight:700;color:#00e5ff}.ml{font-size:.75rem;color:#78909c;text-transform:uppercase;letter-spacing:1px;margin-top:.3rem}"
    css += "table{width:100%;border-collapse:collapse;margin:1rem 0;font-size:.9rem}th{background:#1e1e2e;color:#b0bec5;padding:.6rem;text-align:left;border-bottom:2px solid #7c4dff}"
    css += "td{padding:.5rem .6rem;border-bottom:1px solid #1e1e2e}tr:hover{background:#1e1e28}"
    css += ".g{color:#69f0ae;font-weight:600}.r{color:#ff5252}pre{background:#12121a;padding:1rem;border-radius:6px;font-size:.8rem;overflow-x:auto;color:#b0bec5}"
    css += ".ft{margin-top:2rem;padding-top:1rem;border-top:1px solid #2a2a35;text-align:center;color:#546e7a;font-size:.8rem}"

    s = data.get("summary", {})
    p = data.get("pdi_stats", {})
    rf = data.get("classification_rf", {})
    gb = data.get("classification_gb", {})
    ew = data.get("early_warning", {})
    abl = data.get("ablation", [])

    h = f"<!DOCTYPE html><html><head><meta charset='UTF-8'><title>Research Report</title><style>{css}</style></head><body><div class='c'>"
    h += f"<h1>Crypto Pump Detection - Research Report</h1><p style='color:#78909c'>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>"
    h += "<h2>Executive Summary</h2><div class='mg'>"
    for k,v in [("Events",s.get("total_events",0)),("Channels",s.get("unique_channels",0)),("Currencies",s.get("unique_currencies",0)),
                ("Success Rate",f"{s.get('overall_success_rate',0)*100:.1f}%"),("Features","45 structural"),("PDI Mean",f"{p.get('mean',0):.4f}")]:
        h += f"<div class='mb'><div class='mv'>{v}</div><div class='ml'>{k}</div></div>"
    h += "</div>"

    if rf:
        h += "<h2>Classification Results</h2><div class='mg'>"
        for k in ["accuracy","precision","recall","f1_score","roc_auc"]:
            if k in rf: h += f"<div class='mb'><div class='mv'>{rf[k]}</div><div class='ml'>RF {k.replace('_',' ')}</div></div>"
        h += "</div>"
        if gb:
            h += "<div class='mg'>"
            for k in ["accuracy","precision","recall","f1_score"]:
                if k in gb: h += f"<div class='mb'><div class='mv'>{gb[k]}</div><div class='ml'>GB {k.replace('_',' ')}</div></div>"
            h += "</div>"

    if abl:
        h += "<h2>Ablation Study</h2><div class='card'><table><tr><th>Feature Group</th><th>F1 Score</th><th>Features</th><th>vs Baseline</th></tr>"
        for a in abl:
            imp = a.get("improvement", 0)
            ic = "g" if imp > 0 else "r" if imp < 0 else ""
            h += f"<tr><td><strong>{a['group']}</strong></td><td>{a['f1']:.4f}</td><td>{a['n_features']}</td><td class='{ic}'>{'+' if imp>0 else ''}{imp}%</td></tr>"
        h += "</table></div>"

    h += f"<h2>PDI Analysis</h2><div class='mg'>"
    for k,v in [("Mean",p.get("mean",0)),("Std",p.get("std",0)),("Min",p.get("min",0)),("Max",p.get("max",0))]:
        h += f"<div class='mb'><div class='mv'>{v:.4f}</div><div class='ml'>PDI {k}</div></div>"
    h += "</div>"
    rd = data.get("risk_distribution", {})
    if rd:
        h += "<div class='card'><table><tr><th>Risk Level</th><th>Count</th></tr>"
        for k,v in rd.items(): h += f"<tr><td>{k}</td><td>{v}</td></tr>"
        h += "</table></div>"

    if ew:
        h += "<h2>Early Warning</h2><div class='mg'>"
        for k,v in [("Detection Rate",ew.get("detection_rate","N/A")),("Lead Time",f"{ew.get('mean_lead_time_h','N/A')}h"),
                     ("FPR",ew.get("fpr","N/A")),("Detected",ew.get("detected",0)),("Total Pumps",ew.get("total_pumps",0))]:
            h += f"<div class='mb'><div class='mv'>{v}</div><div class='ml'>{k}</div></div>"
        h += "</div>"

    tc = data.get("top_channels", [])
    if tc:
        h += "<h2>Top Risk Channels</h2><div class='card'><table><tr><th>Channel</th><th>Events</th><th>Risk</th><th>Success</th><th>Tier</th></tr>"
        for c in tc[:10]:
            h += f"<tr><td>{c.get('channel','')}</td><td>{c.get('frequency_raw','')}</td><td style='color:#00e5ff'>{c.get('risk_score',0):.3f}</td><td>{c.get('success_rate',0):.1%}</td><td>{c.get('risk_tier','')}</td></tr>"
        h += "</table></div>"

    tc2 = data.get("top_currencies", [])
    if tc2:
        h += "<h2>Most Vulnerable Currencies</h2><div class='card'><table><tr><th>Currency</th><th>Score</th><th>Pumped</th><th>Channels</th><th>Tier</th></tr>"
        for c in tc2[:10]:
            h += f"<tr><td><strong>{c.get('currency','')}</strong></td><td style='color:#00e5ff'>{c.get('vulnerability_score',0):.3f}</td><td>{c.get('times_pumped','')}</td><td>{c.get('channels_targeting','')}</td><td>{c.get('risk_tier','')}</td></tr>"
        h += "</table></div>"

    fi = data.get("feature_importance", [])
    if fi:
        h += "<h2>Feature Importance</h2><div class='card'><table><tr><th>Feature</th><th>Importance</th></tr>"
        mx = fi[0]["importance"] if fi else 1
        for f in fi:
            pct = f["importance"]/mx*100
            h += f"<tr><td>{f['name']}</td><td>{f['importance']:.4f} <div style='height:6px;border-radius:3px;background:#1e1e2e;width:200px;display:inline-block;vertical-align:middle;margin-left:8px'><div style='height:100%;width:{pct}%;border-radius:3px;background:linear-gradient(90deg,#7c4dff,#00e5ff)'></div></div></td></tr>"
        h += "</table></div>"

    h += "<div class='ft'>Crypto Pump Detection v2.0 | SRM Institute of Science and Technology | Guide: Dr. P. Murali</div></div></body></html>"

    with open(path, "w", encoding="utf-8") as f:
        f.write(h)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None, help="Path to event CSV")
    args = parser.parse_args()
    run(args.data)
