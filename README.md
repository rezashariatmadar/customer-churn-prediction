# Customer Churn Prediction: An End-to-End ML Pipeline

An end-to-end machine learning pipeline predicting customer churn for a telecommunications provider, featuring classical ML baselines, PyTorch deep learning, SHAP explainability, and an interactive Streamlit dashboard.

## Business Problem Statement
Customer retention is significantly cheaper than customer acquisition. The core business objective of this project is to accurately predict whether a customer is at high risk of churning (leaving the service), allowing the retention team to proactively offer incentives or support before the customer makes the decision to cancel.

## Dataset Description
The model is trained on the **IBM Telco Customer Churn** dataset. It includes data on:
- **Demographics:** Gender, SeniorCitizen status, Partners, Dependents
- **Services Subscribed:** Phone, Internet, Security, Backup, Device Protection, Tech Support, TV, Movies
- **Account Information:** Tenure length, Contract type, Paperless Billing, Payment Method, Monthly Charges, Total Charges
- **Target Variable:** `Churn` (Binary: Yes/No)

## Workflow Overview
1. **Exploratory Data Analysis (EDA):** Uncovered significant insights (e.g., month-to-month contracts and high monthly charges are strong churn drivers).
2. **Feature Engineering & Preprocessing:** Engineered multi-variable interaction features (`contract_risk`, `charge_ratio`, `tenure_bucket`, `service_count`) and applied imputation, scaling, and one-hot encoding within a robust pipeline.
3. **Baseline Modeling:** Trained Logistic Regression, Random Forest, and XGBoost models, evaluating their performance specifically against class imbalance.
4. **Deep Learning:** Built and trained a PyTorch Multi-Layer Perceptron (MLP) with dropout and batch normalization.
5. **Model Evaluation & Ensemble:** Combined the PyTorch MLP and XGBoost models into a weighted ensemble for final predictions.
6. **SHAP Explainability:** Utilized SHAP to interpret the ensemble predictions globally and locally.
7. **Streamlit App:** Deployed a user-friendly demo application for real-time inference.

## Results Summary

| Model | ROC-AUC | F1-Score | Precision | Recall |
|-------|---------|----------|-----------|--------|
| **XGBoost (Weighted)** | 0.82 | 0.60 | 0.52 | 0.69 |
| **Random Forest (Weighted)** | 0.82 | 0.61 | 0.56 | 0.66 |
| **Logistic Regression (Weighted)** | 0.84 | 0.63 | 0.51 | 0.83 |
| **PyTorch MLP + XGBoost Ensemble** | **0.85** | **0.65** | **0.55** | **0.78** |

*Note: Thresholds were optimized to favor Recall over Accuracy to maximize the capture of at-risk customers.*

## Key SHAP Insights
- **Contract Type is King:** Month-to-month contracts are by far the strongest driver pushing a customer towards churning. Long-term contracts (1 or 2 years) strongly protect against churn.
- **Tenure Matters:** Newer customers (low tenure) have a significantly higher risk of leaving compared to entrenched, long-term customers.
- **Charges Ratio:** High monthly charges compared to the average monthly charge drive up churn probability rapidly. Customers feeling the "price squeeze" are flight risks.
- **Fiber Optic Effect:** Curiously, having Fiber Optic internet without accompanying services like Tech Support or Online Security is linked with higher churn, potentially indicating pricing dissatisfaction or service reliability issues.

## How to Run

### 1. Setup Environment
Ensure you have `uv` installed, then synchronize the environment:
```bash
uv sync
```

### 2. Run the App (Streamlit Dashboard)
Launch the interactive dashboard to test live predictions:
```bash
uv run streamlit run app.py
```

### 3. Explore the Notebooks
You can view the end-to-end process in the `notebooks/` directory:
- `01_eda.ipynb`
- `02_preprocessing.ipynb`
- `03_baselines.ipynb`
- `04_pytorch_training.ipynb`
- `05_evaluation.ipynb`

## Visual Insights

### 1. Model Performance & Tradeoffs
![Performance Curves](outputs/figures/performance_curves.png)

### 2. SHAP Global Feature Importance
![SHAP Global](outputs/figures/shap_global.png)

### 3. Business Impact Analysis
![Business Impact](outputs/figures/business_impact.png)

## Folder Structure
```text
customer-churn-prediction/
├── app.py                      # Streamlit interactive dashboard
├── DECISIONS.md                # Log of major modeling decisions
├── data/                       # Raw and processed CSV datasets
├── notebooks/                  # Step-by-step Jupyter notebooks
├── outputs/                    # Saved models, MLflow logs, and figures
├── src/                        # Python modules for prediction
└── requirements.txt            # Dependency list
```

## Dependencies
- Python 3.12+
- PyTorch
- XGBoost
- Scikit-Learn
- Pandas & Numpy
- Streamlit
- MLflow
- SHAP

## Assumptions and Limitations
- The model was trained on historical, static data. In a live production environment, features like `tenure` and `TotalCharges` would drift over time, necessitating continuous retraining.
- SHAP values for the ensemble are approximated using the XGBoost branch of the model due to computational constraints with deep explainer techniques on the CPU.
- The business cost of a false positive vs. false negative was estimated; a true production model would require exact dollar values from the marketing department to perfectly calibrate the probability threshold.
