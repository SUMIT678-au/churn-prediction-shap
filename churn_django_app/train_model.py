"""
train_model.py - rebuild the deployed churn model in THIS environment.

Reproduces the deployment pipeline of the thesis notebook (Section 11):
  * preprocessing: median-impute + standardise numerics; mode-impute + one-hot categoricals
  * model: XGBoost, regularised fixed hyper-parameters (no tuning)
  * class imbalance: cost-sensitive learning via scale_pos_weight (no SMOTE)
  * Gender is EXCLUDED (near-zero SHAP importance; hold-out AUC 0.838 with / 0.839 without)
  * decision threshold t* = 0.32, chosen on out-of-fold TRAINING predictions
    (profit-aware; base case: acceptance 0.30, 12-month horizon, incentive = 1 month, margin 1.0)

Writes predictor/artifacts/churn_xgb_pipeline.joblib, feature_schema.json and run_metadata.json.
Run once after `pip install -r requirements.txt`:   python train_model.py
"""
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ART = Path(__file__).resolve().parent / "predictor" / "artifacts"
RANDOM_STATE = 42
TARGET = "churn"
NUMERIC = ["Tenure Months", "Monthly Charges", "Total Charges"]
EXCLUDED = ["Gender"]
DECISION_THRESHOLD = 0.32          # t* from out-of-fold training predictions (thesis Section 6.7)

XGB_PARAMS = dict(n_estimators=400, max_depth=5, learning_rate=0.08, subsample=0.9,
                  colsample_bytree=0.9, eval_metric="logloss", tree_method="hist",
                  n_jobs=-1, random_state=RANDOM_STATE)


def build_preprocessor(numeric, categorical):
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)],
                             remainder="drop", verbose_feature_names_out=False)


def main():
    df = pd.read_csv(ART / "telco_train.csv")
    leaked = [c for c in EXCLUDED if c in df.columns]
    df = df.drop(columns=leaked)
    y = df.pop(TARGET).astype(int)
    numeric = [c for c in NUMERIC if c in df.columns]
    categorical = [c for c in df.columns if c not in numeric]

    spw = float((y == 0).sum() / (y == 1).sum())        # class weight for the minority class
    model = XGBClassifier(scale_pos_weight=spw, **XGB_PARAMS)
    pipe = Pipeline([("pre", build_preprocessor(numeric, categorical)), ("model", model)])
    pipe.fit(df[numeric + categorical], y)
    joblib.dump(pipe, ART / "churn_xgb_pipeline.joblib")

    features = []
    for c in numeric:
        s = df[c].dropna()
        features.append({"name": c, "type": "numeric", "min": float(round(s.min(), 2)),
                         "max": float(round(s.max(), 2)), "default": float(round(s.median(), 2))})
    for c in categorical:
        features.append({"name": c, "type": "categorical",
                         "options": sorted(map(str, df[c].dropna().unique())),
                         "default": str(df[c].mode().iloc[0])})
    schema = {"target": "churn", "positive_label": 1, "model": "XGBoost",
              "imbalance_strategy": "class_weight (scale_pos_weight)",
              "excluded_features": EXCLUDED,
              "decision_threshold": DECISION_THRESHOLD,
              "train_rows": int(len(df)), "churn_rate": float(round(y.mean(), 4)),
              "features": features}
    (ART / "feature_schema.json").write_text(json.dumps(schema, indent=2))

    meta = {"python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__, "shap": shap.__version__,
            "random_state": RANDOM_STATE, "scale_pos_weight": round(spw, 4),
            "decision_threshold": DECISION_THRESHOLD}
    (ART / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Trained on {len(df):,} rows, {len(numeric)} numeric + {len(categorical)} categorical features "
          f"(excluded: {EXCLUDED}). scale_pos_weight={spw:.3f}. Saved to {ART}")


if __name__ == "__main__":
    main()
