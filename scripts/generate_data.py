import argparse
import os
import numpy as np
import pandas as pd


# CONFIG
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

DEFAULT_OUT  = os.path.join(ROOT, "data", "bank_customers.csv")
DEFAULT_ROWS = 5_000   # recommended minimum for reliable training
DEFAULT_SEED = 42

# Categorical value pools with sampling probabilities
GENDERS = {
    "values": ["Male", "Female"],
    "probs":  [0.52, 0.48],
}
LOCATIONS = {
    "values": ["Dhaka", "Chittagong", "Sylhet", "Rajshahi", "Khulna", "Barishal", "Mymensingh"],
    "probs":  [0.40, 0.20, 0.10, 0.10, 0.08, 0.07, 0.05],
}
SEGMENTS = {
    "values": ["Retail", "SME", "Corporate", "Premium"],
    "probs":  [0.55, 0.25, 0.12, 0.08],
}
OCCUPATIONS = {
    "values": ["Student", "Homemaker", "Salaried", "Business", "Government", "Retired", "Freelancer"],
    "probs":  [0.15, 0.10, 0.35, 0.18, 0.10, 0.07, 0.05],
}

# Base monthly fee (BDT) per segment
SEGMENT_FEES = {"Retail": 300, "SME": 600, "Corporate": 1_200, "Premium": 2_000}


#ARGUMENT PARSING
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic bank customer data for the Churn Platform."
    )
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS,
                        help=f"Number of customer rows to generate (default: {DEFAULT_ROWS})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Random seed for reproducibility (default: {DEFAULT_SEED})")
    parser.add_argument("--out",  type=str, default=DEFAULT_OUT,
                        help=f"Output CSV path (default: data/bank_customers.csv)")
    return parser.parse_args()


#GENERATION HELPERS
def _generate_categoricals(rng: np.random.Generator, n: int) -> dict:
    """Sample all categorical columns."""
    return {
        "gender":     rng.choice(GENDERS["values"],     size=n, p=GENDERS["probs"]),
        "location":   rng.choice(LOCATIONS["values"],   size=n, p=LOCATIONS["probs"]),
        "segment":    rng.choice(SEGMENTS["values"],    size=n, p=SEGMENTS["probs"]),
        "occupation": rng.choice(OCCUPATIONS["values"], size=n, p=OCCUPATIONS["probs"]),
    }


def _generate_numerics(rng: np.random.Generator, n: int, segment: np.ndarray) -> dict:
    """Generate all numeric feature columns."""
    monthly_fee = np.array(
        [SEGMENT_FEES[s] + rng.integers(-50, 50) for s in segment]
    )
    loan_amount = np.where(
        rng.random(n) < 0.35,
        np.round(rng.uniform(10_000, 500_000, size=n), 2),
        0.0,
    )
    return {
        "age":                       rng.integers(18, 72, size=n),
        "tenure_months":             rng.integers(1, 120, size=n),
        "credit_score":              rng.integers(300, 850, size=n),
        "num_products":              rng.choice([1, 2, 3, 4], size=n, p=[0.50, 0.30, 0.15, 0.05]),
        "has_credit_card":           rng.choice([0, 1], size=n, p=[0.30, 0.70]),
        "is_active_member":          rng.choice([0, 1], size=n, p=[0.25, 0.75]),
        "account_balance":           np.round(rng.exponential(40_000, size=n).clip(0, 500_000), 2),
        "estimated_salary":          np.round(rng.uniform(8_000, 150_000, size=n), 0),
        "monthly_fee":               monthly_fee,
        "loan_amount":               loan_amount,
        "num_complaints":            rng.choice([0,1,2,3,4,5], size=n, p=[0.55,0.25,0.10,0.05,0.03,0.02]),
        "nps_score":                 rng.integers(0, 11, size=n),
        "digital_logins_monthly":    rng.integers(0, 60, size=n),
        "branch_visits_yearly":      rng.integers(0, 20, size=n),
        "last_transaction_days_ago": rng.integers(0, 365, size=n),
    }


def _generate_churn_label(rng: np.random.Generator, features: dict) -> np.ndarray:
    """
    Realistic churn probability with strong, learnable feature signals.

    Strategy
    --------
    • Uses a weighted latent score built from the same features that
      train_model.py engineers, so XGBoost can actually learn them.
    • Passes the score through a sigmoid + small Gaussian noise so labels
      are probabilistic (not perfectly deterministic) — avoids overfitting.
    • Targets a churn rate of ~25-30% for better class balance.
    """
    n = len(features["num_complaints"])

    # Continuous risk drivers (mirror of train_model feature engineering)
    is_dormant         = (features["last_transaction_days_ago"] > 90).astype(float)
    is_highly_dormant  = (features["last_transaction_days_ago"] > 180).astype(float)
    is_high_complainer = (features["num_complaints"] >= 3).astype(float)
    low_digital        = (features["digital_logins_monthly"] < 5).astype(float)
    is_new_customer    = (features["tenure_months"] < 12).astype(float)
    is_single_product  = (features["num_products"] == 1).astype(float)
    low_nps            = (features["nps_score"] <= 4).astype(float)
    inactive           = (features["is_active_member"] == 0).astype(float)
    low_balance        = (features["account_balance"] < 5_000).astype(float)
    high_complaints    = features["num_complaints"].astype(float) / 5.0

    # Weighted latent score
    score = (
          0.30 * is_highly_dormant
        + 0.20 * is_high_complainer
        + 0.18 * inactive
        + 0.15 * low_nps
        + 0.12 * low_digital
        + 0.10 * is_dormant
        + 0.08 * is_new_customer
        + 0.07 * is_single_product
        + 0.06 * low_balance
        + 0.10 * high_complaints
        - 0.10 * (features["credit_score"] > 700).astype(float)
        - 0.08 * (features["num_products"] >= 3).astype(float)
        - 0.06 * (features["tenure_months"] > 60).astype(float)
    )

    # Sigmoid transform + small noise → probability
    noise = rng.normal(0, 0.08, size=n)
    prob  = 1.0 / (1.0 + np.exp(-(score * 3.5 - 2.5 + noise)))
    prob  = prob.clip(0.02, 0.95)

    return (rng.random(n) < prob).astype(int)


def _build_dataframe(n: int, cats: dict, nums: dict, churned: np.ndarray) -> pd.DataFrame:
    """Assemble all columns into the final DataFrame in canonical column order."""
    customer_ids = [f"EBL{str(i + 1).zfill(5)}" for i in range(n)]

    return pd.DataFrame({
        "customer_id":               customer_ids,
        "gender":                    cats["gender"],
        "age":                       nums["age"],
        "location":                  cats["location"],
        "segment":                   cats["segment"],
        "occupation":                cats["occupation"],
        "tenure_months":             nums["tenure_months"],
        "account_balance":           nums["account_balance"],
        "num_products":              nums["num_products"],
        "credit_score":              nums["credit_score"],
        "has_credit_card":           nums["has_credit_card"],
        "is_active_member":          nums["is_active_member"],
        "num_complaints":            nums["num_complaints"],
        "nps_score":                 nums["nps_score"],
        "estimated_salary":          nums["estimated_salary"],
        "monthly_fee":               nums["monthly_fee"],
        "loan_amount":               nums["loan_amount"],
        "digital_logins_monthly":    nums["digital_logins_monthly"],
        "branch_visits_yearly":      nums["branch_visits_yearly"],
        "last_transaction_days_ago": nums["last_transaction_days_ago"],
        "churned":                   churned,
    })


#PUBLIC ENTRY POINT
def generate(rows: int = DEFAULT_ROWS,
             seed: int  = DEFAULT_SEED,
             out:  str  = DEFAULT_OUT) -> pd.DataFrame:
    """
    Generate a synthetic bank customer CSV.

    Parameters
    ----------
    rows : int   – Number of rows to generate.
    seed : int   – NumPy random seed for reproducibility.
    out  : str   – Destination CSV path.

    Returns
    -------
    pd.DataFrame – The generated dataset.
    """
    rng = np.random.default_rng(seed)

    print(f"[generate_data] Generating {rows:,} rows  (seed={seed}) …")

    cats    = _generate_categoricals(rng, rows)
    nums    = _generate_numerics(rng, rows, cats["segment"])
    churned = _generate_churn_label(rng, {**cats, **nums})
    df      = _build_dataframe(rows, cats, nums, churned)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)

    print(f"[generate_data] ✓ Saved {len(df):,} rows  →  {out}")
    print(f"[generate_data] ✓ Churn rate : {churned.mean() * 100:.1f}%")
    return df


#CLI ENTRY POINT
if __name__ == "__main__":
    args = parse_args()
    generate(rows=args.rows, seed=args.seed, out=args.out)
