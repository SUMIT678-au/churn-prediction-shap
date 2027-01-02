# Customer Churn Prediction using Machine Learning and SHAP Analysis

Code for the MSc thesis *Customer Churn Prediction using Machine Learning and SHAP Analysis*
(Sumit kumar Xxx, York St John University, module LDS7007M).

An explainable churn framework: Logistic Regression, Random Forest and XGBoost are trained with one
leakage-free pipeline on two **independent** telecom datasets, explained with SHAP, compared across datasets,
evaluated with a simplified cost-benefit model, and deployed as a Django web app.

**Live demo:** https://sumitkumar941173.pythonanywhere.com/

## Repository layout

```
.
├── notebooks/
│   ├── Customer_Churn_Prediction_SHAP_Modeling_FINAL_run.ipynb   # full study, executed (outputs included)
│   └── data/README.md                                            # where to put the two datasets
├── churn_django_app/                                             # real-time prediction app with SHAP drivers
│   ├── train_model.py                                            # rebuilds the deployed model
│   ├── predictor/ (ml.py, views.py, tests.py, artifacts/, templates/, static/)
│   └── README.md                                                 # app details and PythonAnywhere deployment
├── requirements-notebook.txt
└── LICENSE
```

## What the study does

- **Data:** IBM Telco customer churn (7,043 customers, 33-column Cognos release) and a third-party synthetic
  dataset (250,000 customers, undocumented generator, not derived from the IBM data).
- **Protocol:** single 80/20 split; stratified 10-fold cross-validation on the training part only; the hold-out
  is used once for final metrics and SHAP. Class weights handle imbalance (SMOTE and SMOTE-NC are tested in an
  ablation and give no ROC-AUC gain). Fixed hyper-parameters, no tuning.
- **Statistics:** Holm-corrected Wilcoxon tests, Nadeau-Bengio corrected t-test, McNemar, bootstrap intervals.
- **Explanations:** TreeSHAP, summed back to the original features; a validity test removes the top-3 SHAP
  features and compares the AUC drop with 20 random 3-feature removals.
- **Cross-dataset analysis:** both datasets share only five features, so SHAP shares, ranks and directions are
  compared on those, and a model trained on one dataset is scored on the other (two-way transfer).
- **Decision threshold:** chosen on out-of-fold training predictions with a simplified cost-benefit model
  (acceptance 0.30, 12-month horizon, incentive of one month's charge, margin 1.0), plus a 135-scenario
  sensitivity analysis. This is not an implementation of the MPC or EMP measures.

## Headline results (hold-out)

| | Telco | Synthetic |
|---|---|---|
| ROC-AUC, Logistic Regression / Random Forest / XGBoost | 0.849 / 0.853 / 0.838 | 0.901 / 0.945 / 0.946 |
| Ensembles significantly better than Logistic Regression? | No | Yes (Holm p = 0.006) |

- Contract type and tenure are the top two drivers in both datasets (Spearman rho = 1.00 over the five shared
  features, which is descriptive only: 1 of 120 possible orderings, exact p = 0.008).
- Synthetic-trained model scored on Telco: ROC-AUC 0.771 (95% CI 0.746 to 0.799), against 0.822 for the
  Telco-trained model.
- Threshold t* = 0.32 raises recall from 0.71 to 0.81 and the net saving by 4.4%, but the bootstrap interval
  includes zero, so the gain is not demonstrated.
- Senior citizens are flagged at 69.4% against 38.9% for other customers; this is reported, not corrected.

## Run the notebook

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-notebook.txt
# put the two datasets in notebooks/data/ (see notebooks/data/README.md)
cd notebooks && jupyter lab
```

All settings (seed 42, folds, hold-out size, cost-model grid, bootstrap sizes) are in the CONFIG cell. Set
`CHURN_DRY_RUN=1` for a quick smoke test; do not use it for reported numbers. The notebook asserts 7,043 rows
and 33 columns for the IBM file. The full run on 250,000 synthetic records is slow on a laptop.

## Run the web app

```bash
cd churn_django_app
pip install -r requirements.txt
python train_model.py        # required once: builds the model files (not stored in git, they depend on library versions)
python manage.py test        # 5 tests
python manage.py runserver   # http://127.0.0.1:8000
```

The app takes 18 customer attributes (Gender is not an input), returns a churn probability, a risk band,
a flag at the 0.32 threshold and the top SHAP drivers. Inputs are scored in memory and not stored.
Probabilities come from a class-weighted model and are not calibrated.

## Limitations

- SHAP shows what the model relies on, not what causes churn.
- The synthetic dataset is an independent third-party file; nothing here shows that synthetic data reproduces
  real churn drivers.
- The IBM file is a sample of a fictional telecom. The cost-model values are assumptions, not estimates.
- The deployed model is refitted on all 7,043 IBM records, so no hold-out remains for it; every reported metric
  comes from the model fitted on the 80% training split.

## Data and licence

Code: MIT (see `LICENSE`). The raw datasets are not included and keep their own terms, see
`notebooks/data/README.md`.

## Citation

Kumar, S. (2026). *Customer Churn Prediction using Machine Learning and SHAP Analysis*. MSc thesis,
York St John University.
