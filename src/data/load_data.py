from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


REQUIRED_CREDIT_CARD_COLUMNS = {"Time", "Amount", "Class"}


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Load transaction data from a CSV file."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Put creditcard.csv under data/raw/ first."
        )
    return pd.read_csv(data_path)


def validate_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    """Raise a readable error when required columns are missing."""
    required = set(required_columns)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def validate_credit_card_schema(df: pd.DataFrame) -> None:
    """Validate the classic Kaggle credit card fraud schema."""
    validate_columns(df, REQUIRED_CREDIT_CARD_COLUMNS)
    v_columns = {f"V{i}" for i in range(1, 29)}
    missing_v_columns = sorted(v_columns.difference(df.columns))
    if missing_v_columns:
        raise ValueError(f"Missing PCA feature columns: {missing_v_columns}")
