import os
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")
ROLLING_WINDOWS = [5, 10, 20, 50]
PDI_WEIGHTS = {"liquidity": 0.30, "volatility": 0.25, "spike": 0.25, "microstructure": 0.20}
ML_RF = {"n_estimators": 150, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 5, "class_weight": "balanced", "random_state": 42, "n_jobs": -1}
ML_GB = {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "random_state": 42}
RISK_WEIGHTS = {"frequency": 0.40, "success": 0.30, "recency": 0.20, "diversity": 0.10}
DECAY_HALFLIFE = 90
