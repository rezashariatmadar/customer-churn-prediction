"""
Predict script for Streamlit App.
Loads models, preprocessor, and ensemble configuration to generate
predictions and SHAP values for single instances.
"""
import os
import joblib
import json
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import shap

DEVICE = torch.device('cpu')
MODELS_DIR = 'outputs/models'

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

class ChurnPredictor:
    def __init__(self):
        self.xgb = joblib.load(os.path.join(MODELS_DIR, 'best_xgb.pkl'))
        
        self.preprocessor = joblib.load(os.path.join(MODELS_DIR, 'preprocessor.pkl'))
        # Get feature names from preprocessor to know exact order and count
        train_df = pd.read_csv('data/processed/train.csv')
        self.feature_names = train_df.drop('Churn', axis=1).columns.tolist()
        self.n_features = len(self.feature_names)
        
        self.mlp = BestMLP(self.n_features, [128, 64, 512], dropout=0.16).to(DEVICE)
        self.mlp.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'best_mlp.pt'), map_location=DEVICE, weights_only=True))
        self.mlp.eval()
        
        self.ens_cfg = json.load(open(os.path.join(MODELS_DIR, 'ensemble_config.json')))
        
        # Init SHAP
        self.explainer = shap.TreeExplainer(self.xgb)
        
    def predict(self, raw_df):
        """
        Takes raw pandas DataFrame (same schema as raw data)
        Returns:
            - ensemble_prob (float)
            - churn_prediction (int, 1/0)
            - shap_values (np.array)
            - base_value (float)
            - processed_df (pd.DataFrame)
        """
        # Feature Engineering (recreating missing engineered features)
        df = raw_df.copy()
        
        # 1. tenure_bucket
        def get_tenure_bucket(t):
            if t <= 6: return '0-6mo'
            elif t <= 12: return '6-12mo'
            elif t <= 24: return '1-2yr'
            elif t <= 48: return '2-4yr'
            else: return '4-6yr'
        df['tenure_bucket'] = df['tenure'].apply(get_tenure_bucket)
        
        # 2. has_internet
        df['has_internet'] = (df['InternetService'] != 'No').astype(int)
        
        # 3. service_count
        service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'MultipleLines']
        # Count how many of these services are 'Yes'
        df['service_count'] = df[service_cols].apply(lambda x: (x == 'Yes').sum(), axis=1)
        
        # 4. contract_risk
        risk_map = {'Month-to-month': 2, 'One year': 1, 'Two year': 0}
        df['contract_risk'] = df['Contract'].map(risk_map).fillna(1)
        
        # 5. avg_monthly_charge and charge_ratio
        # Handle zero tenure to avoid division by zero
        safe_tenure = df['tenure'].replace(0, 1)
        df['avg_monthly_charge'] = df['TotalCharges'] / safe_tenure
        df['charge_ratio'] = df['MonthlyCharges'] / df['avg_monthly_charge']
        
        # Apply preprocessor to get the right features
        X_proc = self.preprocessor.transform(df)
        if hasattr(X_proc, "toarray"):
             X_proc = X_proc.toarray()
        
        # Make sure it matches our exact training feature names in correct order
        # The ColumnTransformer outputs features in order, but it's safer to reconstruct it
        # based on how we did it in preprocessing. We'll assume preprocessor outputs exactly
        # what went into training (it should).
        X_proc = X_proc.astype('float32')
        
        xgb_prob = self.xgb.predict_proba(X_proc)[:, 1]
        
        with torch.no_grad():
            mlp_t = torch.tensor(X_proc, dtype=torch.float32)
            mlp_prob = self.mlp(mlp_t).numpy().flatten()
            
        ens_prob = self.ens_cfg['mlp_weight'] * mlp_prob + self.ens_cfg['xgb_weight'] * xgb_prob
        prediction = 1 if ens_prob[0] >= self.ens_cfg['threshold'] else 0
        
        # Calculate SHAP values for XGBoost (fast and accurate enough representation)
        sv = self.explainer.shap_values(X_proc)[0]
        base = self.explainer.expected_value
        
        proc_df_named = pd.DataFrame(X_proc, columns=self.feature_names)
        
        return float(ens_prob[0]), prediction, sv, base, proc_df_named

_predictor = None

def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = ChurnPredictor()
    return _predictor
