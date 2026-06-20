from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REGIONS = ["NY", "CA", "TX", "FL", "IL", "WA", "MA", "GA"]
MERCHANT_CATEGORIES = [
    "grocery",
    "fuel",
    "restaurant",
    "electronics",
    "travel",
    "gaming",
    "digital_goods",
    "cash_advance",
]
HIGH_RISK_CATEGORIES = {"gaming", "digital_goods", "cash_advance", "electronics"}


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def make_business_demo_data(
    n_rows: int = 60000,
    n_users: int = 2500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a realistic transaction dataset with user/device/region signals."""
    rng = np.random.default_rng(random_state)

    user_ids = np.array([f"U{idx:05d}" for idx in range(n_users)])
    user_home_region = rng.choice(REGIONS, size=n_users)
    user_primary_device = np.array([f"D{idx:05d}" for idx in range(n_users)])
    user_amount_mean = rng.lognormal(mean=3.1, sigma=0.75, size=n_users)
    user_amount_sigma = rng.uniform(0.35, 0.95, size=n_users)

    chosen_user_idx = rng.choice(n_users, size=n_rows, replace=True)
    timestamps = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        np.sort(rng.integers(0, 180 * 24 * 60 * 60, size=n_rows)),
        unit="s",
    )

    home_region = user_home_region[chosen_user_idx]
    primary_device = user_primary_device[chosen_user_idx]
    amount = rng.lognormal(
        mean=np.log(user_amount_mean[chosen_user_idx]),
        sigma=user_amount_sigma[chosen_user_idx],
    )
    category = rng.choice(
        MERCHANT_CATEGORIES,
        size=n_rows,
        p=[0.22, 0.12, 0.20, 0.11, 0.10, 0.08, 0.10, 0.07],
    )
    merchant_id = np.array([f"M{idx:04d}" for idx in rng.integers(0, 900, size=n_rows)])

    device_change = rng.random(n_rows) < 0.06
    device_id = primary_device.copy()
    device_id[device_change] = np.array(
        [f"D_NEW_{idx:06d}" for idx in rng.integers(0, 400000, size=device_change.sum())]
    )

    region_change = rng.random(n_rows) < 0.08
    region = home_region.copy()
    region[region_change] = rng.choice(REGIONS, size=region_change.sum())

    hour = pd.Series(timestamps).dt.hour.to_numpy()
    is_night = ((hour <= 5) | (hour >= 23)).astype(int)
    high_risk_category = np.isin(category, list(HIGH_RISK_CATEGORIES)).astype(int)
    amount_ratio_to_user_mean = amount / user_amount_mean[chosen_user_idx]

    latent_risk = (
        -7.6
        + 1.35 * np.log1p(amount_ratio_to_user_mean)
        + 1.10 * device_change.astype(float)
        + 0.95 * region_change.astype(float)
        + 0.75 * is_night.astype(float)
        + 0.90 * high_risk_category.astype(float)
        + rng.normal(0, 0.75, size=n_rows)
    )
    fraud_probability = sigmoid(latent_risk)
    is_fraud = rng.binomial(1, fraud_probability)

    fraud_idx = is_fraud == 1
    amount[fraud_idx] *= rng.uniform(1.4, 4.5, size=fraud_idx.sum())
    fraud_device_mask = fraud_idx & (rng.random(n_rows) < 0.45)
    device_id[fraud_device_mask] = np.array(
        [
            f"D_FRAUD_{idx:06d}"
            for idx in rng.integers(0, 500000, size=fraud_device_mask.sum())
        ]
    )

    df = pd.DataFrame(
        {
            "transaction_id": [f"T{idx:08d}" for idx in range(n_rows)],
            "user_id": user_ids[chosen_user_idx],
            "timestamp": timestamps.astype(str),
            "amount": amount.round(2),
            "merchant_id": merchant_id,
            "merchant_category": category,
            "device_id": device_id,
            "region": region,
            "home_region": home_region,
            "is_fraud": is_fraud.astype(int),
        }
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a business-style fraud demo dataset.")
    parser.add_argument("--output", default="data/raw/business_transactions_demo.csv")
    parser.add_argument("--rows", type=int, default=60000)
    parser.add_argument("--users", type=int, default=2500)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = make_business_demo_data(
        n_rows=args.rows,
        n_users=args.users,
        random_state=args.random_state,
    )
    df.to_csv(output_path, index=False)
    fraud_count = int(df["is_fraud"].sum())
    print(
        f"Saved {len(df)} rows to {output_path} "
        f"with {fraud_count} fraud rows ({fraud_count / len(df):.4%})."
    )


if __name__ == "__main__":
    main()
