# Data

The two raw datasets are not redistributed in this repository. Download them and place them in this folder
with exactly these file names, then run the notebook from the `notebooks/` folder.

| File | Source | Used as |
|---|---|---|
| `Telco_customer_churn.xlsx` (sheet `Telco_Churn`) | IBM Telco customer churn, Cognos Analytics 11.1.3+ release (33 columns, 7,043 rows). IBM Samples Team (2019), https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113 | real-world sample (fictional telecom) |
| `customer_churn_dataset_250k.csv` | "250K Customer Churn Prediction Dataset" by Rhythm_Ghai (2026), Kaggle. Third-party, generator undocumented. | independent synthetic dataset |

Use the 33-column IBM release. The older 21-column Kaggle version does not contain Churn Score, Churn Reason
and CLTV, and the notebook asserts 7,043 rows and 33 columns.

Check each dataset's licence on its source page before you redistribute it. A processed copy of the IBM data
(18 predictors plus the target, no identifiers, no Gender) is already included for the web app in
`churn_django_app/predictor/artifacts/telco_train.csv`.
