# Customer Churn Predictor - Django app (dark mode)

Real-time web app that scores a telecom customer's churn risk with an XGBoost model and explains
every prediction with SHAP. It serves the **deployment pipeline of the final thesis notebook**.

## What changed in this version (matches the final thesis)
- **Gender removed** from the form and the model (near-zero SHAP importance; hold-out ROC-AUC 0.838 with
  Gender, 0.839 without). The form now has **18 features**. **Senior Citizen is kept**; the age-group
  disparity is reported in the thesis (Section 6.8), not corrected.
- **Class weights** (`scale_pos_weight`) instead of SMOTE, as in the analysis. No imbalanced-learn needed.
- **Decision threshold 0.32** (profit-aware, chosen on out-of-fold training predictions, not on the test set).
  The page says "Flag for a retention offer" at or above this threshold. Risk bands (Low < 0.30,
  Medium 0.30-0.60, High >= 0.60) are for display only.
- **SHAP drivers are summed back to the original features** (e.g. `Contract: Month-to-month`), as in the thesis,
  instead of listing one-hot columns.
- Inputs are validated against the schema (blank/invalid values fall back to defaults, numbers are clamped).
- Inputs are scored in memory and **not stored** by the application. Use test profiles only.
- `train_model.py` and `telco_train.csv` are included, so the model is rebuilt in your own environment.
- Settings read `DJANGO_SECRET_KEY`, `DJANGO_DEBUG` and `DJANGO_ALLOWED_HOSTS` from the environment.
- `python manage.py test` runs 5 checks (Gender absent, high/low risk ordering, drivers, bad input, page).

## Run it
```bash
pip install -r requirements.txt
python train_model.py        # rebuilds predictor/artifacts/*.joblib + feature_schema.json in YOUR environment
python manage.py test        # optional
python manage.py runserver   # open http://127.0.0.1:8000
```
No database or migrations are needed.

## Deploying again on PythonAnywhere
1. Upload this folder (replace the old one) and run `pip install --user -r requirements.txt` in a Bash console.
2. Run `python train_model.py` **in that console** (a model saved with other library versions may not load).
3. In the Web tab set the environment variables `DJANGO_SECRET_KEY` (any long random string) and, for a public
   site, `DJANGO_DEBUG=0` with `DJANGO_ALLOWED_HOSTS=yourname.pythonanywhere.com`; run
   `python manage.py collectstatic` and map `/static/` to `staticfiles`.
4. Reload the web app, then **retake the screenshots** (the form no longer shows Gender).

## Structure
```
churn_django_app/
├── manage.py
├── train_model.py            # rebuilds the model (run once per environment)
├── requirements.txt
├── churn_project/            # settings, urls, wsgi/asgi (no DB)
└── predictor/
    ├── ml.py                 # loads pipeline, predicts, aggregates SHAP per original feature
    ├── views.py, tests.py
    ├── artifacts/
    │   ├── telco_train.csv            # 7,043 rows, 18 features + churn (no identifiers, no Gender)
    │   ├── churn_xgb_pipeline.joblib  # created by train_model.py
    │   ├── feature_schema.json        # created by train_model.py (threshold, exclusions, features)
    │   └── run_metadata.json          # library versions + seed
    ├── templates/predictor/index.html
    └── static/predictor/style.css
```
