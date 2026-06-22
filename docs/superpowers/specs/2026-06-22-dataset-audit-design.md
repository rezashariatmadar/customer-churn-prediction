# Spec: Dataset Audit (Milestone 0) Design

* **Date**: 2026-06-22
* **Status**: Proposed
* **Topic**: Dataset Audit (Milestone 0)

---

## 1. Objective & Scope

The objective of Milestone 0 is to audit the raw IBM Telco Customer Churn dataset (`data/raw/Telco-Customer-Churn.csv`) to understand its structure, quality issues, missing values, class distributions, and feature leakage risks. 

This spec defines the interactive notebook execution and the output structure of the standalone audit report.

---

## 2. Architecture & Data Flow

```mermaid
graph TD
    RawData[data/raw/Telco-Customer-Churn.csv] -->|Read via pandas| Notebook[notebooks/00_dataset_audit.ipynb]
    Config[configs/experiment.yaml] -->|Path & Seed Config| Notebook
    Notebook -->|Inspection & Analysis| Findings[Data Findings & Insights]
    Findings -->|Write out| Report[outputs/reports/dataset_audit_report.md]
```

---

## 3. Component Design

### 3.1 Notebook Analysis (`notebooks/00_dataset_audit.ipynb`)

The Jupyter notebook will contain the following interactive analysis steps:
1. **Setup**: Import utilities (`src.utils.seed`, `src.utils.config`), set global random seed `42`.
2. **Metadata Inspection**:
   * Inspect row/column count (Expected: 7043 rows, 21 columns).
   * Review `df.dtypes` and column names.
3. **Data Quality Audit**:
   * Count standard null values (`df.isna().sum()`).
   * Count non-standard null values (empty strings `" "` or whitespace-only values).
   * Examine which columns contain missingness (e.g. `TotalCharges`).
4. **Cardinality & Class Distribution**:
   * Calculate churn distribution ratio (Target: `Churn`).
   * For each categorical feature, print unique value counts and unique values list.
5. **Leakage & ID Review**:
   * Confirm if `customerID` is unique across all rows.
   * Review features for any potential source of feature leakage.
6. **Summary of Findings**:
   * Markdown block detailing observations and preprocessing action items.

### 3.2 Standalone Report (`outputs/reports/dataset_audit_report.md`)

The generated markdown report will document:
* **Dataset Shape**: Row and column count.
* **Target Balance**: Count and percentage of `Churn=Yes` vs. `Churn=No`.
* **Missing Value Analysis**: Details of columns with standard or non-standard missing values (counts and percentages).
* **Cardinality Table**: Categorical features with their distinct count.
* **Leakage and Drop Decisions**: Recommendation to drop `customerID` and reasons.
* **Preprocessing Recommendations**: Instructions for next step (handling missing values, encoding categoricals, scaling numericals).

---

## 4. Testing & Verification

1. **Notebook Execution**: Run the entire notebook sequentially without errors.
2. **Report Completeness**: Verify that the report covers all goals in the master plan.
3. **Reproducibility**: Ensure seed initialization is set correctly and the dataset matches the raw file.
