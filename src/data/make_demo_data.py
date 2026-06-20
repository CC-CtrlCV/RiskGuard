from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_demo_creditcard_data(
    n_rows: int = 20000,
    fraud_rate: float = 0.005,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a Kaggle-schema-compatible demo fraud dataset.

    This is not a replacement for the real Kaggle dataset. It is only a
    reproducible smoke-test dataset for validating the project pipeline.
    """
    if not 0 < fraud_rate < 1:
        raise ValueError("fraud_rate must be between 0 and 1.")

    rng = np.random.default_rng(random_state)
    y = rng.binomial(1, fraud_rate, size=n_rows)

    time_values = np.sort(rng.integers(0, 2 * 24 * 60 * 60, size=n_rows))
    normal_amount = rng.lognormal(mean=3.0, sigma=0.9, size=n_rows)
    fraud_amount = rng.lognormal(mean=4.2, sigma=1.0, size=n_rows)
    amount = np.where(y == 1, fraud_amount, normal_amount)

    features = rng.normal(0, 1, size=(n_rows, 28))

    # Inject a few stable fraud signals so the end-to-end pipeline has a
    # meaningful PR-AUC and threshold curve on the demo data.
    fraud_idx = y == 1
    features[fraud_idx, 2] += rng.normal(2.0, 0.7, size=fraud_idx.sum())
    features[fraud_idx, 9] -= rng.normal(2.5, 0.8, size=fraud_idx.sum())
    features[fraud_idx, 13] -= rng.normal(3.0, 0.8, size=fraud_idx.sum())
    features[fraud_idx, 16] += rng.normal(2.2, 0.7, size=fraud_idx.sum())

    # Create a mild night-time fraud pattern without making it too easy.
    night_mask = ((time_values % (24 * 60 * 60)) // 3600 < 6) & fraud_idx
    features[night_mask, 0] += 1.0

    df = pd.DataFrame(features, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Amount", amount.round(2))
    df.insert(0, "Time", time_values.astype(int))
    df["Class"] = y.astype(int)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a demo credit card fraud dataset.")
    parser.add_argument("--output", default="data/raw/demo_creditcard.csv")
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--fraud-rate", type=float, default=0.005)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = make_demo_creditcard_data(
        n_rows=args.rows,
        fraud_rate=args.fraud_rate,
        random_state=args.random_state,
    )
    df.to_csv(output_path, index=False)
    fraud_count = int(df["Class"].sum())
    print(
        f"Saved {len(df)} rows to {output_path} "
        f"with {fraud_count} fraud rows ({fraud_count / len(df):.4%})."
    )


if __name__ == "__main__":
    main()
