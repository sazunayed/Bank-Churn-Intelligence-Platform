import argparse
import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")



#CONFIG
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

DEFAULT_DATA = os.path.join(ROOT, "data", "bank_customers.csv")
DEFAULT_ROWS = 5_000   # recommended minimum for reliable AUC

# Categorical columns that need label-encoding before training
CAT_COLS = ["gender", "location", "segment", "occupation"]

# Final ordered feature list fed into XGBoost  (must match main.py exactly)
FEATURE_NAMES = [
    "gender", "age", "location", "segment", "occupation",
    "tenure_months", "num_products", "credit_score",
    "has_credit_card", "is_active_member",
    "monthly_fee", "log_balance", "log_salary",
    "has_loan", "loan_to_balance_ratio", "balance_salary_ratio",
    "fee_salary_ratio", "balance_per_product",
    "num_complaints", "nps_score",
    "digital_logins_monthly", "branch_visits_yearly", "last_transaction_days_ago",
    "is_dormant", "is_highly_dormant", "is_high_complainer",
    "low_digital", "is_new_customer", "is_single_product",
    "engagement_score", "financial_stress", "loyalty_score", "risk_score",
]

# XGBoost hyper-parameters
XGBOOST_PARAMS = dict(
    n_estimators        = 300,
    max_depth           = 3,        # Prevent overfitting with shallow trees
    learning_rate       = 0.01,     # Slow learning for better generalization
    subsample           = 0.6,
    colsample_bytree    = 1.0,
    colsample_bylevel   = 0.75,
    min_child_weight    = 3,
    gamma               = 0.5,      # Higher gamma to prevent over-splits
    reg_alpha           = 0.1,
    reg_lambda          = 1.0,
    eval_metric         = "auc",
    random_state        = 42,
    n_jobs              = -1,
)

# Risk tier thresholds
RISK_THRESHOLDS = {"Critical": 0.75, "High": 0.50, "Medium": 0.25}

#ARGUMENT PARSING
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the XGBoost churn model for the Churn Analytics Platform."
    )
    parser.add_argument("--data",    type=str,  default=DEFAULT_DATA,
                        help="Path to input CSV (default: data/bank_customers.csv)")
    parser.add_argument("--no-shap", action="store_true",
                        help="Skip SHAP plot generation (faster)")
    return parser.parse_args()

#STEP 1 – DATA LOADING
def load_data(path: str) -> pd.DataFrame:
    """Load raw customer CSV and print a quick summary."""
    print(f"\n{'═'*60}")
    print("  STEP 1 · Load Data")
    print(f"{'═'*60}")
    df = pd.read_csv(path)
    churn_pct = df["churned"].mean() * 100
    print(f"  Rows        : {len(df):,}")
    print(f"  Columns     : {df.shape[1]}")
    print(f"  Churn rate  : {churn_pct:.1f}%")
    return df


#STEP 2 – FEATURE ENGINEERING
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create all derived features used by the model.
    Must stay in sync with the prediction logic in main.py.
    """
    print(f"\n{'═'*60}")
    print("  STEP 2 · Feature Engineering")
    print(f"{'═'*60}")

    d = df.copy()

    # --- Log transforms (reduce skew in monetary columns) ---
    d["log_balance"] = np.log1p(d["account_balance"])
    d["log_salary"]  = np.log1p(d["estimated_salary"])

    # --- Loan features ---
    d["has_loan"]             = (d["loan_amount"] > 0).astype(int)
    d["loan_to_balance_ratio"] = d["loan_amount"] / (d["account_balance"] + 1)

    # --- Ratio features ---
    d["balance_salary_ratio"] = d["account_balance"] / (d["estimated_salary"] + 1)
    d["fee_salary_ratio"]     = d["monthly_fee"]      / (d["estimated_salary"] + 1)
    d["balance_per_product"]  = d["account_balance"]  / d["num_products"].clip(lower=1)

    # --- Behaviour flags ---
    d["is_dormant"]         = (d["last_transaction_days_ago"] > 90).astype(int)
    d["is_highly_dormant"]  = (d["last_transaction_days_ago"] > 180).astype(int)
    d["is_high_complainer"] = (d["num_complaints"] >= 3).astype(int)
    d["low_digital"]        = (d["digital_logins_monthly"] < 5).astype(int)
    d["is_new_customer"]    = (d["tenure_months"] < 12).astype(int)
    d["is_single_product"]  = (d["num_products"] == 1).astype(int)

    # --- Composite scores ---
    d["engagement_score"] = (
        d["digital_logins_monthly"] * 0.4
        + d["branch_visits_yearly"] * 0.3
        + d["is_active_member"] * 10
        - d["last_transaction_days_ago"] * 0.05
    ).clip(lower=0)

    d["financial_stress"] = (
        d["loan_to_balance_ratio"] * 0.4
        + d["fee_salary_ratio"]     * 0.3
        + d["num_complaints"]       * 0.3
    )

    d["loyalty_score"] = (
        d["tenure_months"]  * 0.5
        + d["num_products"] * 5
        + d["has_credit_card"] * 3
        - d["num_complaints"]  * 4
    ).clip(lower=0)

    d["risk_score"] = (
        d["is_dormant"]         * 20
        + d["is_high_complainer"] * 25
        + d["low_digital"]        * 15
        + d["is_new_customer"]    * 10
        + (d["nps_score"] < 5).astype(int) * 15
        + d["financial_stress"]   * 10
    )

    print(f"  Features created : {len(FEATURE_NAMES)}")
    return d


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode all categorical columns in-place."""
    for col in CAT_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
    return df


#STEP 3 – TRAIN / TEST SPLIT
def split_data(df: pd.DataFrame):
    """Stratified 80 / 20 split. Returns X_train, X_test, y_train, y_test."""
    print(f"\n{'═'*60}")
    print("  STEP 3 · Train / Test Split  (80 / 20, stratified)")
    print(f"{'═'*60}")

    X = df[FEATURE_NAMES]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  Train rows  : {len(X_train):,}")
    print(f"  Test rows   : {len(X_test):,}")
    return X_train, X_test, y_train, y_test


#STEP 4 – MODEL TRAINING

def train_model(X_train: pd.DataFrame, X_test: pd.DataFrame,
                y_train: pd.Series,  y_test: pd.Series) -> XGBClassifier:
    """
    Train XGBoost with:
    • Automatic class-weight balancing (scale_pos_weight)
    • Early stopping (patience=40) to prevent overfitting
    • 5-fold cross-validation AUC printed for confidence check
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    print(f"\n{'═'*60}")
    print("  STEP 4 · Train XGBoost")
    print(f"{'═'*60}")

    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"  scale_pos_weight : {scale_pos:.2f}  (auto class balancing)")

    # Cross-validation for honest AUC estimate
    cv_model = XGBClassifier(**XGBOOST_PARAMS, scale_pos_weight=scale_pos)
    skf   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(cv_model, X_train, y_train,
                                cv=skf, scoring="roc_auc", n_jobs=-1)
    print(f"  5-Fold CV AUC    : {cv_scores.mean():.4f}  ±  {cv_scores.std():.4f}")

    # Final model with early stopping on hold-out
    model = XGBClassifier(**XGBOOST_PARAMS, scale_pos_weight=scale_pos,
                          early_stopping_rounds=40)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    print(f"  Best iteration   : {model.best_iteration}")
    print("  Training complete.")
    return model


#STEP 5 – EVALUATION
def evaluate_model(model: XGBClassifier,
                   X_train: pd.DataFrame,
                   y_train: pd.Series,
                   X_test: pd.DataFrame,
                   y_test: pd.Series) -> None:
    """Print ROC-AUC and classification report to stdout."""
    print(f"\n{'═'*60}")
    print("  STEP 5 · Evaluation")
    print(f"{'═'*60}")

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)
    auc    = roc_auc_score(y_test, y_prob)

    y_prob_train = model.predict_proba(X_train)[:, 1]
    auc_train    = roc_auc_score(y_train, y_prob_train)

    print(f"  Train ROC-AUC: {auc_train:.4f}")
    print(f"  Test ROC-AUC : {auc:.4f}")
    print()
    print(classification_report(y_test, y_pred,
                                 target_names=["Retained", "Churned"],
                                 digits=4))


#STEP 6 – SAVE MODEL ARTEFACTS
def save_artefacts(model: XGBClassifier) -> None:
    """Persist model and feature list to the models/ directory."""
    print(f"\n{'═'*60}")
    print("  STEP 6 · Save Model Artefacts")
    print(f"{'═'*60}")

    models_dir   = os.path.join(ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)

    model_path   = os.path.join(models_dir, "xgboost_churn_model.pkl")
    feature_path = os.path.join(models_dir, "feature_names.pkl")

    joblib.dump(model,         model_path)
    joblib.dump(FEATURE_NAMES, feature_path)

    print(f"  Model saved    →  {model_path}")
    print(f"  Features saved →  {feature_path}")


#STEP 7 – WRITE PREDICTIONS CSV
def _risk_tier(prob: float) -> str:
    if prob >= RISK_THRESHOLDS["Critical"]: return "Critical"
    if prob >= RISK_THRESHOLDS["High"]:     return "High"
    if prob >= RISK_THRESHOLDS["Medium"]:   return "Medium"
    return "Low"


def write_predictions(model: XGBClassifier,
                      df_raw: pd.DataFrame,
                      df_feat: pd.DataFrame) -> None:
    """
    Append churn_probability and risk_tier to the original raw DataFrame
    and save to data/bank_customers_with_predictions.csv.
    """
    print(f"\n{'═'*60}")
    print("  STEP 7 · Write Predictions CSV")
    print(f"{'═'*60}")

    probs      = model.predict_proba(df_feat[FEATURE_NAMES])[:, 1]
    df_out     = df_raw.copy()
    df_out["churn_probability"] = np.round(probs, 4)
    df_out["risk_tier"]         = [_risk_tier(p) for p in probs]

    out_path = os.path.join(ROOT, "data", "bank_customers_with_predictions.csv")
    df_out.to_csv(out_path, index=False)

    tier_counts = df_out["risk_tier"].value_counts().to_dict()
    print(f"  Saved  →  {out_path}")
    print(f"  Risk distribution : {tier_counts}")


#STEP 8 – SHAP PLOTS (optional)

def generate_shap_plots(model: XGBClassifier, X_test: pd.DataFrame) -> None:
    """Generate and save SHAP summary + importance bar plots."""
    print(f"\n{'═'*60}")
    print("  STEP 8 · SHAP Plots")
    print(f"{'═'*60}")

    try:
        import shap
        import matplotlib.pyplot as plt

        img_dir = os.path.join(ROOT, "static", "images")
        os.makedirs(img_dir, exist_ok=True)

        print("  Computing SHAP values (may take a moment) …")
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        # Beeswarm summary
        plt.figure()
        shap.summary_plot(shap_values, X_test,
                          feature_names=FEATURE_NAMES,
                          show=False, max_display=15)
        plt.tight_layout()
        path_beeswarm = os.path.join(img_dir, "shap_summary.png")
        plt.savefig(path_beeswarm, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Beeswarm  →  {path_beeswarm}")

        # Bar importance
        plt.figure()
        shap.summary_plot(shap_values, X_test,
                          feature_names=FEATURE_NAMES,
                          plot_type="bar", show=False, max_display=15)
        plt.tight_layout()
        path_bar = os.path.join(img_dir, "shap_importance.png")
        plt.savefig(path_bar, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Bar chart →  {path_bar}")

    except ImportError:
        print("  shap not installed – skipping.  Run:  pip install shap")


#MAIN PIPELINE
def run(data_path: str, skip_shap: bool = False) -> None:
    """Execute the full training pipeline end-to-end."""

    # 1. Load
    df_raw  = load_data(data_path)

    # 2. Feature engineering + encoding
    df_feat = engineer_features(df_raw)
    df_feat = encode_categoricals(df_feat)

    # 3. Split
    X_train, X_test, y_train, y_test = split_data(df_feat)

    # 4. Train
    model = train_model(X_train, X_test, y_train, y_test)

    # 5. Evaluate
    evaluate_model(model, X_train, y_train, X_test, y_test)

    # 6. Save artefacts
    save_artefacts(model)

    # 7. Predictions CSV
    write_predictions(model, df_raw, df_feat)

    # 8. SHAP plots (optional)
    if not skip_shap:
        generate_shap_plots(model, X_test)

    print(f"\n{'═'*60}")
    print("  ✓  Training pipeline complete.")
    print(f"{'═'*60}\n")

#CLI ENTRY POINT
if __name__ == "__main__":
    args = parse_args()
    run(data_path=args.data, skip_shap=args.no_shap)
