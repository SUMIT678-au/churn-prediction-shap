"""
ml.py - model loading and inference for the churn predictor.

Loads the serialised preprocessing + XGBoost pipeline once and exposes:
  * get_schema()  -> feature schema used to build the web form (Gender is NOT in it)
  * predict(dict) -> churn probability, decision and per-customer SHAP drivers

SHAP values are exact TreeSHAP contributions (log-odds scale) computed on the encoded row and then
SUMMED BACK TO THE ORIGINAL FEATURES, the same aggregation used in the thesis analysis. Inputs are
scored in memory only; nothing is stored or logged by this module.

Framework-agnostic (no Django imports) so it can be unit-tested on its own.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import shap

ART = Path(__file__).resolve().parent / "artifacts"

_pipeline = None
_schema = None
_explainer = None
_feat_names = None
_groups = None        # original feature name -> list of encoded column indices

BAND_HIGH = 0.60
BAND_MEDIUM = 0.30


def _load():
    global _pipeline, _schema, _explainer, _feat_names, _groups
    if _pipeline is None:
        art = ART / "churn_xgb_pipeline.joblib"
        if not art.exists():
            raise RuntimeError(
                "Model artefact not found. Run  'python train_model.py'  once to "
                "generate it in this environment, then restart the server.")
        try:
            pipe = joblib.load(art)
        except Exception as e:  # version mismatch or corrupt pickle
            raise RuntimeError(
                "Could not load the model artefact (usually a library-version "
                "mismatch). Regenerate it in THIS environment:\n"
                "    python train_model.py\n"
                "then restart the server.\n"
                f"Original error: {type(e).__name__}: {e}")
        schema = json.loads((ART / "feature_schema.json").read_text())
        pre = pipe.named_steps["pre"]
        feat_names = list(pre.get_feature_names_out())
        # map every encoded column back to its original feature (longest-prefix match)
        originals = sorted((f["name"] for f in schema["features"]), key=len, reverse=True)
        groups = {f["name"]: [] for f in schema["features"]}
        for i, col in enumerate(feat_names):
            for name in originals:
                if col == name or col.startswith(name + "_"):
                    groups[name].append(i)
                    break
        _pipeline, _schema = pipe, schema
        _feat_names, _groups = feat_names, groups
        _explainer = shap.TreeExplainer(pipe.named_steps["model"])
    return _pipeline, _schema, _explainer, _feat_names, _groups


def get_schema() -> dict:
    return _load()[1]


def band(p: float) -> str:
    return "High" if p >= BAND_HIGH else ("Medium" if p >= BAND_MEDIUM else "Low")


def clean_inputs(inputs: dict, schema: dict) -> dict:
    """Coerce and validate one submission against the schema (unknown/blank -> default)."""
    row = {}
    for f in schema["features"]:
        v = inputs.get(f["name"])
        if f["type"] == "numeric":
            try:
                v = float(v)
                if not np.isfinite(v):
                    raise ValueError
            except (TypeError, ValueError):
                v = float(f["default"])
            lo, hi = f.get("min"), f.get("max")
            if lo is not None:
                v = max(v, float(lo))
            if hi is not None:
                v = min(v, float(hi))
        else:
            v = str(v) if v is not None else f["default"]
            if v not in f["options"]:
                v = f["default"]
        row[f["name"]] = v
    return row


def predict(inputs: dict) -> dict:
    """Return churn risk, the decision at the profit threshold and the top SHAP drivers."""
    pipe, schema, explainer, feat_names, groups = _load()
    row = clean_inputs(inputs, schema)
    X = pd.DataFrame([row])

    proba = float(pipe.predict_proba(X)[0, 1])
    threshold = float(schema.get("decision_threshold", 0.5))

    Xt = pd.DataFrame(pipe.named_steps["pre"].transform(X), columns=feat_names)
    sv = np.asarray(explainer.shap_values(Xt))
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    sv = sv[0]

    drivers = []
    for name, idx in groups.items():
        contribution = float(sv[idx].sum()) if idx else 0.0
        value = row[name]
        shown = f"{value:g}" if isinstance(value, float) else str(value)
        drivers.append({
            "feature": name,
            "value": shown,
            "shap": contribution,
            "direction": "increases" if contribution > 0 else "decreases",
        })
    drivers.sort(key=lambda d: abs(d["shap"]), reverse=True)
    top = drivers[:8]
    max_abs = max((abs(d["shap"]) for d in top), default=1.0) or 1.0
    for d in top:
        d["width"] = int(round(100 * abs(d["shap"]) / max_abs))

    return {
        "proba": proba,
        "percent": round(proba * 100, 1),
        "flagged": proba >= threshold,
        "threshold": threshold,
        "band": band(proba),
        "drivers": top,
    }
