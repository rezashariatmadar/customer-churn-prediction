# Customer Churn Prediction — Master Plan

## Project Objective

Build a résumé-grade, end-to-end churn prediction system using the **IBM Telco Customer Churn** dataset. The project demonstrates strong fundamentals in problem framing, data analysis, preprocessing, feature engineering, baseline modeling, deep learning with PyTorch, evaluation under class imbalance, explainability with SHAP, experiment tracking with MLflow, and clean documentation.

The final deliverable should look like a real applied ML project — not a notebook dump.

---

## 1. Dataset

**IBM Telco Customer Churn** (available on Kaggle and UCI).

### Why this dataset works
- Classic binary classification with a clear business story.
- Mixed feature types: numerical, categorical, contract/billing behavior, tenure and service usage.
- Supports both classical ML baselines and a PyTorch neural network.
- Ideal for demonstrating preprocessing, imbalance handling, explainability, and business interpretation.

### Core business question
> Can we predict whether a customer is likely to churn, and what factors drive that prediction?

| Item              | Detail                                                    |
|-------------------|-----------------------------------------------------------|
| Target variable   | `Churn` (binary)                                          |
| Prediction output | Churn probability + binary decision via threshold         |
| Problem type      | Supervised · binary classification · tabular · imbalanced |

---

## 2. Deliverables

### Must-have
- Clean GitHub repository with a professional README
- Reproducible training pipeline
- EDA notebook with written insights
- Preprocessing pipeline (fit on train only)
- Baseline models section
- PyTorch MLP with full training loop
- Evaluation report (metrics + plots)
- SHAP explainability analysis
- MLflow experiment tracking
- **Streamlit demo** — interactive churn risk predictor

### Nice-to-have
- Dockerfile
- Model card
- Calibration curve
- Precision-recall curve
- Probability threshold tradeoff plot

---

## 3. Repository Structure

```text
customer-churn-prediction/
│
├── data/
│   ├── raw/                    # original downloaded file, never modified
│   ├── processed/              # train/val/test splits after preprocessing
│   └── external/               # any reference data
│
├── notebooks/
│   ├── 00_dataset_audit.ipynb  # first look: shapes, types, nulls, balance
│   ├── 01_eda.ipynb            # full exploratory analysis with insights
│   ├── 02_preprocessing.ipynb  # pipeline design and validation
│   ├── 03_baselines.ipynb      # logistic regression, random forest, XGBoost
│   └── 04_pytorch_training.ipynb
│
├── src/
│   ├── data/
│   │   ├── load_data.py        # load raw CSV, basic type fixes
│   │   └── split_data.py       # stratified train/val/test split
│   │
│   ├── features/
│   │   └── preprocess.py       # all encoding, scaling, imputation in one place
│   │
│   ├── models/
│   │   ├── baseline.py         # sklearn baselines
│   │   ├── pytorch_model.py    # MLP architecture
│   │   └── train_utils.py      # training loop, early stopping, checkpointing
│   │
│   ├── evaluation/
│   │   ├── metrics.py          # metric computation helpers
│   │   ├── plots.py            # ROC, confusion matrix, loss curves
│   │   └── shap_analysis.py    # SHAP summary and local explanations
│   │
│   └── utils/
│       ├── seed.py             # global seed setter
│       ├── config.py           # loads experiment.yaml
│       └── paths.py            # project-root-relative path constants
│
├── configs/
│   └── experiment.yaml         # all hyperparameters and paths in one file
│
├── outputs/
│   ├── figures/
│   ├── reports/
│   └── models/
│
├── app/
│   └── streamlit_app.py        # interactive churn risk demo
│
├── mlruns/                     # MLflow tracking (gitignored)
├── train.py                    # entrypoint: full training run
├── evaluate.py                 # entrypoint: evaluation on test set
├── predict.py                  # entrypoint: single-row inference
├── requirements.txt
├── README.md
└── .gitignore
```

> **Collapse rule:** `features/` is a single file (`preprocess.py`) with well-named functions inside it. Splitting encoding, scaling, and imputation into separate files would be over-engineered for a single-dataset project and makes the repo look padded.

---

## 4. High-Level Workflow

```
Raw data → Audit → EDA → Preprocessing → Baselines → PyTorch MLP
→ Evaluation → SHAP → MLflow → Streamlit → README → GitHub
```

---

## 5. Milestone Plan

### Milestone 0 — Dataset Audit `notebook: 00_dataset_audit.ipynb` · ~2h

**Goal:** understand exactly what you're working with before touching anything.

- [x] Download dataset and place in `data/raw/`
- [x] Inspect shape, column names, and dtypes
- [x] Identify and document non-standard missing values (e.g. blank strings, `" "`)
- [x] Check class distribution — compute churn rate
- [x] Check cardinality of every categorical column
- [x] Flag leakage-risk columns
- [x] Confirm `customerID` should be dropped
- [x] Write a short observations section at the bottom of the notebook

**Output:** a clear written summary of what needs fixing and why.

---

### Milestone 1 — EDA `notebook: 01_eda.ipynb` · ~6h (Completed)

**Goal:** Extract exhaustive business insights, uncover hidden patterns, and rigorously rank predictive features. Nothing escapes.

#### Univariate
- Distribution plots (KDE & histogram) for numerical features.
- Count plots for all categorical features with percentage labels.
- Target balance chart.
- **Outlier Detection:** Boxplots and IQR analysis for numericals.

#### Bivariate (churn vs feature)
- Churn rate by contract type, payment method, internet service.
- Churn rate by tenure bucket and monthly charge bucket.
- **Statistical Testing:** Chi-square test p-values for categoricals vs Churn.
- **Statistical Testing:** Mann-Whitney U test p-values for numericals vs Churn.

#### Multivariate & Advanced
- Tenure vs monthly charges (scatter, colored by churn).
- Contract type × payment method heatmap (churn rate overlay).
- **Service Bundle Analysis:** Churn risk based on combination of services (Internet + TV + Security).
- **Dimensionality Reduction:** t-SNE or UMAP scatter plot to identify churn clusters.

#### Feature Power & Correlation
- Correlation heatmap for numerical features (flag multicollinearity > 0.8).
- **Information Value (IV) & Weight of Evidence (WoE):** Rank all features by predictive strength.
- Cramér's V heatmap for categorical feature interactions.

#### Required outputs
- All plots saved to `outputs/figures/`.
- `outputs/reports/feature_power_ranking.csv` (IV scores).

#### Written insights (mandatory)
End the notebook with a comprehensive breakdown:
- Which customer segments are high-flight-risk?
- Which features hold the highest Information Value?
- Are there hidden interactions (e.g., specific bundles driving churn)?
- Recommendation on features to drop (e.g., due to multicollinearity).

---

### Milestone 2 — Preprocessing `notebook: 02_preprocessing.ipynb` · ~3h (Completed)

**Goal:** build a clean, leakage-free preprocessing pipeline.

#### Columns to remove
- `customerID` (unique identifier, no predictive value)
- Any leakage-prone columns discovered during audit

#### Numerical features
- Impute missing values (median, fit on train only)
- Standardize with `StandardScaler`
- Examine skewness; apply log transform if strongly skewed

#### Categorical features
- Fix non-standard missing values (blank → `NaN`)
- Convert binary categories to 0/1
- One-hot encode remaining categoricals
- Consider target encoding for high-cardinality columns if any exist

#### Splitting strategy
- Stratified three-way split: **70% train / 15% val / 15% test**
- Fit all transformers on train only
- Apply to val and test without refitting
- Save processed splits to `data/processed/`

#### Pipeline artifact
- Save the fitted `sklearn` pipeline to `outputs/models/preprocessor.pkl`

---

### Milestone 3 — Baselines `notebook: 03_baselines.ipynb` · ~3h

**Goal:** establish a meaningful benchmark before building the neural network.

#### Models
- Logistic Regression
- Random Forest
- XGBoost (optional but recommended)

#### For each model
- Train with default hyperparameters first
- Then with class weighting enabled
- Evaluate on validation set
- Log all results to MLflow

#### Metrics to report
| Metric           | Why                                         |
|------------------|---------------------------------------------|
| ROC-AUC          | Overall discriminative power                |
| F1-score         | Balance of precision and recall             |
| Precision        | False alarm rate                            |
| Recall           | Churn capture rate (most business-critical) |
| Confusion matrix | Absolute counts                             |

#### Threshold analysis
- Evaluate at multiple thresholds (0.3, 0.4, 0.5, 0.6)
- Report how recall and precision trade off

#### Output
- Baseline comparison table saved to `outputs/reports/baseline_results.csv`

---

### Milestone 4 — PyTorch MLP `notebook: 04_pytorch_training.ipynb` · ~5h

**Goal:** train a well-regularized neural network that beats the best baseline.

#### Architecture

```
Input(n_features)
→ Linear(256) → BatchNorm → ReLU → Dropout(0.3)
→ Linear(128) → BatchNorm → ReLU → Dropout(0.3)
→ Linear(64)  → ReLU
→ Linear(1)   → Sigmoid
```

#### Training setup
| Setting        | Value                                               |
|----------------|-----------------------------------------------------|
| Loss           | `BCEWithLogitsLoss` with `pos_weight` for imbalance |
| Optimizer      | AdamW                                               |
| Learning rate  | start at 1e-3, compare 1e-4 and 5e-4                |
| Batch size     | 64 or 128                                           |
| Max epochs     | 100                                                 |
| Early stopping | patience = 10 on validation F1                      |

#### Dataset class
- Implement a `ChurnDataset(Dataset)` that returns `(features_tensor, label_tensor)` pairs

#### Training loop
- Log train loss and val loss every epoch
- Save best checkpoint by validation F1
- Plot training curves after training

#### Artifacts to save
- `outputs/models/best_mlp.pt` — best checkpoint
- `outputs/figures/training_curves.png`
- Training history as CSV

---

### Milestone 5 — Evaluation · ~2h

**Goal:** produce a credible final evaluation report.

- [ ] Load best checkpoint
- [ ] Evaluate on validation set (for tuning reference)
- [ ] **Evaluate on test set exactly once**
- [ ] Generate and save:
  - Confusion matrix
  - ROC curve (with AUC annotated)
  - Precision-recall curve
  - Threshold tradeoff plot
- [ ] Compare PyTorch MLP vs best baseline in a summary table
- [ ] Write a plain-English interpretation of the results

#### Business translation layer
- How many churners does the model capture at threshold X?
- How many false alarms does it produce?
- What is the estimated retention outreach cost vs benefit?

---

### Milestone 6 — SHAP Explainability · ~2h

**Goal:** explain why the model predicts churn for individuals and overall.

#### Global analysis
- SHAP summary plot (beeswarm)
- SHAP bar chart (mean absolute values)
- Top 10 most important features

#### Local analysis
- 3–5 example customers: one clear churner, one clear retainer, one borderline case
- SHAP waterfall or force plot for each

#### Questions to answer in writing
- Which features push churn risk up?
- Which features reduce churn risk?
- Are the model's explanations sensible from a business perspective?
- What would you recommend to the retention team based on these insights?

---

### Milestone 7 — MLflow Tracking · ~1h

**Goal:** make all experiments reproducible and comparable.

#### What to log per run
- All hyperparameters from `experiment.yaml`
- Metrics: F1, ROC-AUC, precision, recall (train + val)
- Artifacts: model checkpoint, training curves, confusion matrix
- Tags: model type, dataset version, experiment name

#### Experiments to compare
- Baseline runs (LR, RF, XGB)
- MLP with different learning rates
- MLP with different dropout rates
- MLP with vs without class weighting

#### Usage
```bash
uv run mlflow ui   # opens at http://localhost:5000
```

---

### Milestone 8 — Streamlit Demo · ~2h

**Goal:** an interactive app where anyone can enter customer attributes and get a churn probability.

#### App behavior
- Sidebar inputs for key features (contract type, tenure, monthly charges, internet service, etc.)
- On submit: run inference through loaded pipeline + model
- Display: churn probability as a gauge or progress bar
- Display: top 3 SHAP drivers for that prediction (inline bar chart)
- Display: plain-English risk interpretation (low / medium / high)

#### Implementation notes
- Load `preprocessor.pkl` and `best_mlp.pt` at startup
- Keep inference logic in `predict.py`, import it from the app
- No retraining inside the app

```bash
uv run streamlit run app/streamlit_app.py
```

---

### Milestone 9 — Final Packaging · ~3h

**Goal:** make the repo look professional on GitHub.

#### README sections (required)
1. Project title and one-sentence summary
2. Business problem statement
3. Dataset description
4. Workflow overview (brief)
5. Results summary table (baseline vs MLP)
6. Key SHAP insights (3–5 bullet points)
7. How to run (setup + train + evaluate + Streamlit)
8. Folder structure
9. Dependencies
10. Assumptions and limitations

#### Cleanup checklist
- [ ] Clear all notebook outputs before committing
- [ ] Remove any hardcoded local paths
- [ ] Confirm `requirements.txt` is complete and pinned
- [ ] Add `mlruns/` and `data/raw/` to `.gitignore`
- [ ] Add at least 3 screenshots to `outputs/figures/` and embed in README
- [ ] Write a `DECISIONS.md` — one paragraph per major modeling decision

---

## 6. Coding Standards

- Type hints on all public functions
- Docstrings on all public functions
- No hardcoded paths — use `paths.py`
- No hardcoded hyperparameters — use `experiment.yaml`
- Consistent random seeds set via `seed.py`
- Notebooks for exploration only — final logic lives in `src/`
- Every meaningful experiment logged to MLflow

---

## 7. Decision Log

Keep `DECISIONS.md` at the repo root. Record:

- Why this dataset was chosen
- Why certain columns were removed
- Why specific preprocessing choices were made
- Why certain metrics were prioritized over others
- Why a particular threshold was selected
- Why the final architecture was chosen

This is what you talk through in interviews.

---

## 8. What to Avoid

- Reporting only accuracy on an imbalanced dataset
- Skipping baselines
- Touching test data before final evaluation
- Putting all logic inside notebooks
- Skipping SHAP
- A README shorter than 400 words
- Separate files for every tiny utility function (over-engineering)
- Claiming features you didn't actually build

---

## 9. Total Estimated Time

| Milestone           | Estimate |
|---------------------|----------|
| 0 — Dataset audit   | ~2h      |
| 1 — EDA             | ~4h      |
| 2 — Preprocessing   | ~3h      |
| 3 — Baselines       | ~3h      |
| 4 — PyTorch MLP     | ~5h      |
| 5 — Evaluation      | ~2h      |
| 6 — SHAP            | ~2h      |
| 7 — MLflow          | ~1h      |
| 8 — Streamlit demo  | ~2h      |
| 9 — Final packaging | ~3h      |
| **Total**           | **~27h** |

Spread across 2–3 weeks working part-time, this is very achievable.

---

## 10. Success Criteria

The project is done when:

- The repository is clean, structured, and reproducible
- The model is properly evaluated with meaningful metrics
- The SHAP section tells a clear business story
- The Streamlit demo runs without errors
- The README explains the whole project in under 5 minutes
- It looks like something you'd be proud to show in an interview