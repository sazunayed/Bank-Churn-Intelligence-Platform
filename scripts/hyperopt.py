import pandas as pd
import numpy as np
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, 'scripts'))
from train_model import load_data, engineer_features, encode_categoricals, FEATURE_NAMES

df_raw = load_data(os.path.join(ROOT, "data", "bank_customers.csv"))
df_feat = engineer_features(df_raw)
df_feat = encode_categoricals(df_feat)

X = df_feat[FEATURE_NAMES]
y = df_feat["churned"]

scale_pos = (y == 0).sum() / (y == 1).sum()

model = XGBClassifier(eval_metric="auc", random_state=42, n_jobs=-1, scale_pos_weight=scale_pos)

param_grid = {
    'max_depth': [3, 4, 5, 6, 8, 10],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'n_estimators': [100, 200, 300, 500],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'min_child_weight': [1, 3, 5, 7],
    'gamma': [0, 0.1, 0.2, 0.5, 1],
    'reg_alpha': [0, 0.01, 0.1, 1],
    'reg_lambda': [0.1, 1, 5, 10]
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

random_search = RandomizedSearchCV(
    model, param_distributions=param_grid, n_iter=50,
    scoring='roc_auc', n_jobs=-1, cv=skf, random_state=42, verbose=2
)

random_search.fit(X, y)

print("Best Parameters:")
print(random_search.best_params_)
print(f"Best AUC: {random_search.best_score_}")
