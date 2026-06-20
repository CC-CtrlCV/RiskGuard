from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetSplit:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_valid: pd.DataFrame
    y_valid: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def split_features_target(
    df: pd.DataFrame,
    target_col: str,
    drop_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into numeric features and binary target."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    drop_columns = drop_columns or []
    columns_to_drop = [target_col, *[col for col in drop_columns if col in df.columns]]
    X = df.drop(columns=columns_to_drop)
    X = X.select_dtypes(include=[np.number, "bool"]).copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    y = df[target_col].astype(int)
    return X, y


def time_order_split(
    df: pd.DataFrame,
    target_col: str,
    train_size: float = 0.60,
    valid_size: float = 0.20,
    time_col: str | None = None,
    drop_columns: list[str] | None = None,
) -> DatasetSplit:
    """Split by transaction time to mimic future-data evaluation."""
    if not 0 < train_size < 1:
        raise ValueError("train_size must be between 0 and 1.")
    if not 0 < valid_size < 1:
        raise ValueError("valid_size must be between 0 and 1.")
    if train_size + valid_size >= 1:
        raise ValueError("train_size + valid_size must be less than 1.")

    ordered = df.sort_values(time_col) if time_col and time_col in df.columns else df.copy()
    n_rows = len(ordered)
    train_end = int(n_rows * train_size)
    valid_end = int(n_rows * (train_size + valid_size))

    train_df = ordered.iloc[:train_end]
    valid_df = ordered.iloc[train_end:valid_end]
    test_df = ordered.iloc[valid_end:]

    X_train, y_train = split_features_target(train_df, target_col, drop_columns)
    X_valid, y_valid = split_features_target(valid_df, target_col, drop_columns)
    X_test, y_test = split_features_target(test_df, target_col, drop_columns)
    return DatasetSplit(X_train, y_train, X_valid, y_valid, X_test, y_test)


def stratified_random_split(
    df: pd.DataFrame,
    target_col: str,
    train_size: float = 0.60,
    valid_size: float = 0.20,
    random_state: int = 42,
    drop_columns: list[str] | None = None,
) -> DatasetSplit:
    """Stratified random split, useful as a baseline against time split."""
    from sklearn.model_selection import train_test_split

    X, y = split_features_target(df, target_col, drop_columns)
    test_size = 1 - train_size - valid_size
    if test_size <= 0:
        raise ValueError("train_size + valid_size must be less than 1.")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=train_size,
        stratify=y,
        random_state=random_state,
    )
    valid_ratio = valid_size / (valid_size + test_size)
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp,
        y_temp,
        train_size=valid_ratio,
        stratify=y_temp,
        random_state=random_state,
    )
    return DatasetSplit(X_train, y_train, X_valid, y_valid, X_test, y_test)


def align_feature_columns(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep validation and test features in the exact training column order."""
    train_columns = list(X_train.columns)
    return X_train, X_valid.reindex(columns=train_columns, fill_value=0), X_test.reindex(
        columns=train_columns,
        fill_value=0,
    )
