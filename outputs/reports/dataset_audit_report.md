# IBM Telco Customer Churn - Dataset Audit Report

## 1. Executive Summary
The IBM Telco Customer Churn dataset is structured as a single table containing customer billing, service usage, and demographic information. The dataset is complete for most features, but contains minor whitespace anomalies in the `TotalCharges` column that must be handled during preprocessing. The target class `Churn` exhibits moderate imbalance (~26.5% churn rate), which requires custom loss weightings during model training.

## 2. Dataset Shape & Columns
* **Total Rows**: 7,043
* **Total Columns**: 21 (20 features + 1 target)
* **Dtypes**:
  - Numerical: `tenure` (int64), `MonthlyCharges` (float64)
  - Categorical/Text: `customerID` and 18 other object type fields, including `TotalCharges` (which is mistakenly typed as object due to blank strings).

## 3. Data Quality & Missing Values
* **Standard NaNs**: 0 across all columns.
* **Non-Standard Missing Values**:
  - `TotalCharges` contains exactly **11 rows** with blank spaces (`" "`).
  - These rows correspond to customers with `tenure = 0` (new sign-ups who have not yet been billed).
  - **Action**: These blank spaces must be replaced with `NaN` and imputed (or filled with `0` since tenure is 0) during preprocessing.

## 4. Class Distribution & Imbalance
* **Target Variable**: `Churn`
  - `No` (Non-Churned): 5,174 (73.46%)
  - `Yes` (Churned): 1,869 (26.54%)
* **Imbalance Ratio**: ~2.77:1

## 5. Categorical Feature Cardinality
All categorical features have low cardinality, except for `customerID`:
* `customerID`: 7,043 unique values (Unique ID, drop candidate)
* `gender`: 2 unique values (`['Female', 'Male']`)
* `Partner`: 2 unique values (`['Yes', 'No']`)
* `Dependents`: 2 unique values (`['No', 'Yes']`)
* `PhoneService`: 2 unique values (`['No', 'Yes']`)
* `MultipleLines`: 3 unique values (`["No phone service", 'No', 'Yes']`)
* `InternetService`: 3 unique values (`['DSL', 'Fiber optic', 'No']`)
* `OnlineSecurity`: 3 unique values (`['No', 'Yes', 'No internet service']`)
* `OnlineBackup`: 3 unique values (`['Yes', 'No', 'No internet service']`)
* `DeviceProtection`: 3 unique values (`['No', 'Yes', 'No internet service']`)
* `TechSupport`: 3 unique values (`['No', 'Yes', 'No internet service']`)
* `StreamingTV`: 3 unique values (`['No', 'Yes', 'No internet service']`)
* `StreamingMovies`: 3 unique values (`['No', 'Yes', 'No internet service']`)
* `Contract`: 3 unique values (`['Month-to-month', 'One year', 'Two year']`)
* `PaperlessBilling`: 2 unique values (`['Yes', 'No']`)
* `PaymentMethod`: 4 unique values (`['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']`)

## 6. Leakage & Drop Decisions
* `customerID`: Verified unique for all 7,043 rows. It must be dropped as it has no predictive power and introduces high cardinality.
* No other obvious feature leakage columns detected.

## 7. Actionable Preprocessing Recommendations
1. Drop `customerID`.
2. Convert `TotalCharges` to float64, replacing space characters `" "` with `0.0` or `NaN` (to be filled with 0.0, given their tenure is 0).
3. Encode binary categorical features to 0/1.
4. One-hot encode remaining multi-value categorical columns.
5. Apply standardization to `tenure`, `MonthlyCharges`, and `TotalCharges`.
