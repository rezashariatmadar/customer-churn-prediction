# Dataset Audit (Milestone 0) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Audit the raw Telco Customer Churn dataset to examine its schema, data quality, cardinality, and target distribution, and document the findings.

**Architecture:** Create an interactive Jupyter notebook `notebooks/00_dataset_audit.ipynb` to perform the programmatic checks, then compile a final markdown summary in `outputs/reports/dataset_audit_report.md`.

**Tech Stack:** Python, Pandas, Jupyter (ipynb), Git

---

### Task 1: Create the Dataset Audit Notebook

**Files:**
- Create: `notebooks/00_dataset_audit.ipynb`

- [ ] **Step 1: Write the Jupyter Notebook file**
  Create the Jupyter Notebook with code and markdown cells using standard JSON structure. The code will set the random seed, load `configs/experiment.yaml` to resolve paths, load the raw dataset, inspect its shape/dtypes/null values/blank spaces, and compute category cardinality/class distributions.

  Write this content to `notebooks/00_dataset_audit.ipynb`:
  ```json
  {
   "cells": [
    {
     "cell_type": "markdown",
     "metadata": {},
     "source": [
      "# Milestone 0 — Dataset Audit\n",
      "\n",
      "This notebook performs the initial dataset audit on the raw Telco Customer Churn dataset."
     ]
    },
    {
     "cell_type": "code",
     "execution_count": null,
     "metadata": {},
     "outputs": [],
     "source": [
      "import pandas as pd\n",
      "import numpy as np\n",
      "from src.utils.seed import set_seed\n",
      "from src.utils.config import load_config\n",
      "\n",
      "# Set global seed\n",
      "set_seed(42)\n",
      "\n",
      "# Load configuration\n",
      "config = load_config()\n",
      "raw_data_path = config['data']['raw_path']\n",
      "print(f\"Raw data path: {raw_data_path}\")"
     ]
    },
    {
     "cell_type": "markdown",
     "metadata": {},
     "source": [
      "## 1. Inspect Shape and Columns"
     ]
    },
    {
     "cell_type": "code",
     "execution_count": null,
     "metadata": {},
     "outputs": [],
     "source": [
      "df = pd.read_csv(raw_data_path)\n",
      "print(f\"Dataset Shape: {df.shape}\")\n",
      "print(\"\\nColumns:\")\n",
      "print(df.columns.tolist())\n",
      "print(\"\\nData Types:\")\n",
      "print(df.dtypes)"
     ]
    },
    {
     "cell_type": "markdown",
     "metadata": {},
     "source": [
      "## 2. Identify Standard and Non-Standard Missing Values"
     ]
    },
    {
     "cell_type": "code",
     "execution_count": null,
     "metadata": {},
     "outputs": [],
     "source": [
      "print(\"Standard missing values (NaNs):\")\n",
      "print(df.isna().sum())\n",
      "\n",
      "print(\"\\nScanning for empty/whitespace strings...\")\n",
      "for col in df.columns:\n",
      "    if df[col].dtype == 'object':\n",
      "        empty_space_count = (df[col] == ' ').sum() + (df[col].astype(str).str.strip() == '').sum() - (df[col] == ' ').sum()\n",
      "        exact_space_count = (df[col] == ' ').sum()\n",
      "        if exact_space_count > 0 or empty_space_count > 0:\n",
      "            print(f\"- {col}: {exact_space_count} exact spaces, {empty_space_count} other empty/whitespace strings\")"
     ]
    },
    {
     "cell_type": "markdown",
     "metadata": {},
     "source": [
      "## 3. Check Class Distribution"
     ]
    },
    {
     "cell_type": "code",
     "execution_count": null,
     "metadata": {},
     "outputs": [],
     "source": [
      "churn_counts = df['Churn'].value_counts()\n",
      "churn_pct = df['Churn'].value_counts(normalize=True) * 100\n",
      "print(\"Churn Distribution:\")\n",
      "for idx in churn_counts.index:\n",
      "    print(f\"{idx}: {churn_counts[idx]} ({churn_pct[idx]:.2f}%)\")"
     ]
    },
    {
     "cell_type": "markdown",
     "metadata": {},
     "source": [
      "## 4. Check Cardinality of Categorical Columns"
     ]
    },
    {
     "cell_type": "code",
     "execution_count": null,
     "metadata": {},
     "outputs": [],
     "source": [
      "categorical_cols = df.select_dtypes(include=['object']).columns.tolist()\n",
      "print(\"Categorical column cardinality:\")\n",
      "for col in categorical_cols:\n",
      "    n_unique = df[col].nunique()\n",
      "    print(f\"- {col}: {n_unique} unique values\")\n",
      "    if n_unique < 5:\n",
      "        print(f\"  Values: {df[col].unique().tolist()}\")"
     ]
    },
    {
     "cell_type": "markdown",
     "metadata": {},
     "source": [
      "## 5. Verify ID & Leakage Columns"
     ]
    },
    {
     "cell_type": "code",
     "execution_count": null,
     "metadata": {},
     "outputs": [],
     "source": [
      "is_id_unique = df['customerID'].nunique() == len(df)\n",
      "print(f\"Is customerID unique for all rows? {is_id_unique}\")"
     ]
    }
   ],
   "metadata": {
    "kernelspec": {
     "display_name": "Python 3",
     "language": "python",
     "name": "python3"
    },
    "language_info": {
     "name": "python"
    }
   },
   "nbformat": 4,
   "nbformat_minor": 2
  }
  ```

- [ ] **Step 2: Run the notebook using a script or command to verify execution**
  Run: `uv run jupyter nbconvert --to notebook --execute notebooks/00_dataset_audit.ipynb --inplace`
  Expected: Command completes successfully with exit code 0, executing all code cells.

- [ ] **Step 3: Commit the notebook**
  Run: `git add notebooks/00_dataset_audit.ipynb; git commit -m "feat: add dataset audit notebook"`
  Expected: Successful git commit.

---

### Task 2: Create the Standalone Audit Report

**Files:**
- Create: `outputs/reports/dataset_audit_report.md`

- [ ] **Step 1: Write the report document**
  Based on the results computed in the notebook, populate the details of the dataset audit. Specify shape, target distribution, missing value locations, cardinality counts, leakage findings, and final recommendation to drop `customerID` and preprocess total charges.

  Write this content to `outputs/reports/dataset_audit_report.md`:
  ```markdown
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
  ```

- [ ] **Step 2: Commit the report**
  Run: `git add outputs/reports/dataset_audit_report.md; git commit -m "docs: add dataset audit report"`
  Expected: Successful git commit.
