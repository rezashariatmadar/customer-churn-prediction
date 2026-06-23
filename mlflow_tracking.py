"""
mlflow_tracking.py
Logs all experiment runs — baselines, tuned MLP, XGBoost, ensemble —
to a local MLflow tracking store (mlruns/).

Run once:   uv run python mlflow_tracking.py
Then UI:    uv run mlflow ui --port 5000
"""
import sys, os
sys.path.insert(0, '.')
os.environ["PYTHONIOENCODING"] = "utf-8"

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
import joblib, json
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import mlflow.xgboost
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tempfile, shutil

from src.utils.seed import set_seed
set_seed(42)

DEVICE      = torch.device('cpu')
MODELS_DIR  = 'outputs/models'
FIGURES_DIR = 'outputs/figures'
REPORTS_DIR = 'outputs/reports'

# ── Tracking URI ─────────────────────────────────────────────────────────────
# MLflow 3+ requires a database backend (file store is deprecated)
TRACKING_URI = "sqlite:///mlflow.db"
mlflow.set_tracking_uri(TRACKING_URI)
EXPERIMENT   = "customer-churn-prediction"
mlflow.set_experiment(EXPERIMENT)

# ── Load data ─────────────────────────────────────────────────────────────────
train_df = pd.read_csv('data/processed/train.csv')
val_df   = pd.read_csv('data/processed/val.csv')
test_df  = pd.read_csv('data/processed/test.csv')

X_train = train_df.drop('Churn', axis=1).values.astype('float32')
y_train = train_df['Churn'].values
X_val   = val_df.drop('Churn', axis=1).values.astype('float32')
y_val   = val_df['Churn'].values
X_test  = test_df.drop('Churn', axis=1).values.astype('float32')
y_test  = test_df['Churn'].values

feature_names = train_df.drop('Churn', axis=1).columns.tolist()
n_features    = len(feature_names)
pos_weight    = (len(y_train) - y_train.sum()) / y_train.sum()

print(f"Data: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
print(f"Tracking URI: {os.path.abspath(TRACKING_URI)}")

# ── Helpers ───────────────────────────────────────────────────────────────────
def log_metrics_split(y_true, y_pred, y_prob, prefix):
    mlflow.log_metrics({
        f"{prefix}_f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_roc_auc":   float(roc_auc_score(y_true, y_prob)),
        f"{prefix}_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_recall":    float(recall_score(y_true, y_pred)),
    })

def save_confusion_matrix(y_true, y_pred, title, path):
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({'figure.facecolor':'#0f1117','axes.facecolor':'#1a1d27',
                         'axes.edgecolor':'#2d3250','text.color':'#e0e0e0',
                         'xtick.color':'#a0a0a0','ytick.color':'#a0a0a0'})
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor('#0f1117')
    cmap = LinearSegmentedColormap.from_list('db', ['#1a1d27', '#60a5fa'])
    ax.imshow(cm, cmap=cmap)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['No Churn','Churn']); ax.set_yticklabels(['No Churn','Churn'])
    for i in range(2):
        for j in range(2):
            lbl = ['TN','FP','FN','TP'][i*2+j]
            ax.text(j,i,f'{lbl}\n{cm[i,j]}',ha='center',va='center',
                    fontsize=11,fontweight='bold',color='white')
    ax.set_title(title, color='white')
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches='tight', facecolor='#0f1117')
    plt.close()

# ════════════════════════════════════════════════════════════════════════════
# RUN 1 — Baseline: Logistic Regression (weighted)
# ════════════════════════════════════════════════════════════════════════════
print("\n[1/4] Logging Baseline LR...")
with mlflow.start_run(run_name="baseline_lr_weighted"):
    mlflow.set_tags({
        "model_type":      "logistic_regression",
        "dataset_version": "v1-engineered",
        "experiment_name": "baseline",
        "milestone":       "3",
    })
    params = {"C": 1.0, "class_weight": "balanced", "max_iter": 1000, "solver": "lbfgs"}
    mlflow.log_params(params)

    lr = LogisticRegression(**params, random_state=42)
    lr.fit(X_train, y_train)

    val_pred = lr.predict(X_val)
    val_prob = lr.predict_proba(X_val)[:, 1]
    log_metrics_split(y_val, val_pred, val_prob, "val")

    test_pred = lr.predict(X_test)
    test_prob = lr.predict_proba(X_test)[:, 1]
    log_metrics_split(y_test, test_pred, test_prob, "test")

    tmp = tempfile.mkdtemp()
    cm_path = os.path.join(tmp, "confusion_matrix.png")
    save_confusion_matrix(y_test, test_pred, "LR Baseline — Test", cm_path)
    mlflow.log_artifact(cm_path, artifact_path="plots")
    mlflow.sklearn.log_model(lr, artifact_path="model", registered_model_name=None)
    shutil.rmtree(tmp)
    print(f"  val_f1={f1_score(y_val,val_pred):.4f}  test_f1={f1_score(y_test,test_pred):.4f}")

# ════════════════════════════════════════════════════════════════════════════
# RUN 2 — Tuned XGBoost
# ════════════════════════════════════════════════════════════════════════════
print("[2/4] Logging Tuned XGBoost...")
with mlflow.start_run(run_name="tuned_xgboost"):
    mlflow.set_tags({
        "model_type":      "xgboost",
        "dataset_version": "v1-engineered",
        "experiment_name": "grid_search",
        "milestone":       "4",
    })
    xgb_model = joblib.load(os.path.join(MODELS_DIR, 'best_xgb.pkl'))
    xgb_params = xgb_model.get_params()
    # Log key params only
    log_params = {k: xgb_params[k] for k in
                  ['n_estimators','learning_rate','max_depth','subsample',
                   'colsample_bytree','scale_pos_weight','random_state']
                  if k in xgb_params}
    mlflow.log_params(log_params)

    val_prob  = xgb_model.predict_proba(X_val)[:, 1]
    val_pred  = xgb_model.predict(X_val)
    test_prob = xgb_model.predict_proba(X_test)[:, 1]
    test_pred = xgb_model.predict(X_test)

    log_metrics_split(y_val,  val_pred,  val_prob,  "val")
    log_metrics_split(y_test, test_pred, test_prob, "test")

    tmp = tempfile.mkdtemp()
    cm_path = os.path.join(tmp, "confusion_matrix.png")
    save_confusion_matrix(y_test, test_pred, "Tuned XGBoost — Test", cm_path)
    mlflow.log_artifact(cm_path, artifact_path="plots")
    mlflow.xgboost.log_model(xgb_model.get_booster(), artifact_path="model")
    shutil.rmtree(tmp)
    print(f"  val_f1={f1_score(y_val,val_pred):.4f}  test_f1={f1_score(y_test,test_pred):.4f}")

# ════════════════════════════════════════════════════════════════════════════
# RUN 3 — Tuned MLP (Optuna best)
# ════════════════════════════════════════════════════════════════════════════
print("[3/4] Logging Tuned MLP...")

class BestMLP(nn.Module):
    def __init__(self, n, layers_cfg, dropout):
        super().__init__()
        net, in_dim = [], n
        for out_dim in layers_cfg:
            net += [nn.Linear(in_dim, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        net.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*net)
    def forward(self, x): return self.net(x).sigmoid()

class ChurnDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

mlp_model = BestMLP(n_features, [128, 64, 512], dropout=0.16).to(DEVICE)
mlp_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'best_mlp.pt'),
                                      map_location=DEVICE, weights_only=True))
mlp_model.eval()

def mlp_probs(X):
    dl = DataLoader(ChurnDataset(X, np.zeros(len(X))), batch_size=256, shuffle=False)
    out = []
    with torch.no_grad():
        for Xb, _ in dl:
            out.append(mlp_model(Xb).numpy().flatten())
    return np.concatenate(out)

with mlflow.start_run(run_name="tuned_mlp_optuna"):
    mlflow.set_tags({
        "model_type":      "pytorch_mlp",
        "dataset_version": "v1-engineered",
        "experiment_name": "optuna_hpo",
        "milestone":       "4",
        "n_features":      str(n_features),
    })
    mlflow.log_params({
        "architecture":  "[128, 64, 512]",
        "n_layers":      3,
        "dropout":       0.16,
        "lr":            1.55e-4,
        "weight_decay":  4.88e-5,
        "batch_size":    128,
        "optimizer":     "AdamW",
        "scheduler":     "CosineAnnealingLR",
        "pos_weight":    round(float(pos_weight), 3),
        "optuna_trials": 40,
        "n_features":    n_features,
    })

    val_prob_mlp  = mlp_probs(X_val)
    val_pred_mlp  = (val_prob_mlp  >= 0.5).astype(int)
    test_prob_mlp = mlp_probs(X_test)
    test_pred_mlp = (test_prob_mlp >= 0.5).astype(int)

    log_metrics_split(y_val,  val_pred_mlp,  val_prob_mlp,  "val")
    log_metrics_split(y_test, test_pred_mlp, test_prob_mlp, "test")

    # Log training history
    history_path = os.path.join(REPORTS_DIR, 'mlp_training_history.csv')
    if os.path.exists(history_path):
        hist = pd.read_csv(history_path)
        for _, row in hist.iterrows():
            mlflow.log_metrics({
                "train_loss": row["train_loss"],
                "val_f1":     row["val_f1"],
                "val_roc_auc":row["val_roc_auc"],
            }, step=int(row["epoch"]))

    tmp = tempfile.mkdtemp()
    cm_path = os.path.join(tmp, "confusion_matrix.png")
    save_confusion_matrix(y_test, test_pred_mlp, "Tuned MLP (Optuna) — Test", cm_path)
    mlflow.log_artifact(cm_path, artifact_path="plots")

    # Log training curves figure
    curves_src = os.path.join(FIGURES_DIR, 'training_curves.png')
    if os.path.exists(curves_src):
        mlflow.log_artifact(curves_src, artifact_path="plots")

    # Log model checkpoint
    mlflow.log_artifact(os.path.join(MODELS_DIR, 'best_mlp.pt'), artifact_path="model")
    shutil.rmtree(tmp)
    print(f"  val_f1={f1_score(y_val,val_pred_mlp):.4f}  test_f1={f1_score(y_test,test_pred_mlp):.4f}")

# ════════════════════════════════════════════════════════════════════════════
# RUN 4 — Ensemble (MLP + XGBoost)
# ════════════════════════════════════════════════════════════════════════════
print("[4/4] Logging Ensemble...")
with mlflow.start_run(run_name="ensemble_mlp_xgboost"):
    mlflow.set_tags({
        "model_type":      "soft_vote_ensemble",
        "dataset_version": "v1-engineered",
        "experiment_name": "ensemble",
        "milestone":       "4",
        "components":      "tuned_mlp+tuned_xgboost",
    })
    ens_cfg = json.load(open(os.path.join(MODELS_DIR, 'ensemble_config.json')))
    mlflow.log_params({
        "mlp_weight":      ens_cfg['mlp_weight'],
        "xgb_weight":      ens_cfg['xgb_weight'],
        "threshold":       ens_cfg['threshold'],
        "blend_method":    "soft_vote",
    })

    xgb_model2 = joblib.load(os.path.join(MODELS_DIR, 'best_xgb.pkl'))
    val_ens  = ens_cfg['mlp_weight']*mlp_probs(X_val)  + ens_cfg['xgb_weight']*xgb_model2.predict_proba(X_val)[:,1]
    test_ens = ens_cfg['mlp_weight']*mlp_probs(X_test) + ens_cfg['xgb_weight']*xgb_model2.predict_proba(X_test)[:,1]
    val_pred_ens  = (val_ens  >= ens_cfg['threshold']).astype(int)
    test_pred_ens = (test_ens >= ens_cfg['threshold']).astype(int)

    log_metrics_split(y_val,  val_pred_ens,  val_ens,  "val")
    log_metrics_split(y_test, test_pred_ens, test_ens, "test")

    tmp = tempfile.mkdtemp()
    cm_path = os.path.join(tmp, "confusion_matrix.png")
    save_confusion_matrix(y_test, test_pred_ens, f"Ensemble @ t={ens_cfg['threshold']} — Test", cm_path)
    mlflow.log_artifact(cm_path, artifact_path="plots")

    # Log key output figures
    for fig_name in ['final_evaluation.png', 'shap_global.png', 'business_impact.png']:
        src = os.path.join(FIGURES_DIR, fig_name)
        if os.path.exists(src):
            mlflow.log_artifact(src, artifact_path="plots")

    mlflow.log_artifact(os.path.join(MODELS_DIR, 'ensemble_config.json'), artifact_path="model")
    shutil.rmtree(tmp)
    print(f"  val_f1={f1_score(y_val,val_pred_ens):.4f}  test_f1={f1_score(y_test,test_pred_ens):.4f}")

# ── Summary comparison ────────────────────────────────────────────────────────
print("\n=== MLflow Experiment Summary ===")
client = mlflow.tracking.MlflowClient(tracking_uri=TRACKING_URI)
exp    = client.get_experiment_by_name(EXPERIMENT)
runs   = client.search_runs(
    experiment_ids=[exp.experiment_id],
    order_by=["metrics.val_f1 DESC"]
)
rows = []
for r in runs:
    m = r.data.metrics
    rows.append({
        'run':           r.data.tags.get('mlflow.runName',''),
        'val_f1':        round(m.get('val_f1',0), 4),
        'val_roc_auc':   round(m.get('val_roc_auc',0), 4),
        'test_f1':       round(m.get('test_f1',0), 4),
        'test_roc_auc':  round(m.get('test_roc_auc',0), 4),
    })
summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
summary.to_csv(os.path.join(REPORTS_DIR, 'mlflow_summary.csv'), index=False)

print(f"\nDone. Launch UI:  uv run mlflow ui --port 5000")
