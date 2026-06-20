from __future__ import annotations

import numpy as np
import pandas as pd

HIGH_RISK_MERCHANT_CATEGORIES = {"gaming", "digital_goods", "cash_advance", "electronics"}


def add_time_amount_features(
    df: pd.DataFrame,
    time_col: str = "Time",
    amount_col: str = "Amount",
) -> pd.DataFrame:
    """Add leak-safe amount and time features available in the Kaggle dataset."""
    out = df.copy()

    if amount_col in out.columns:
        amount = out[amount_col].clip(lower=0)
        out["amount_log1p"] = np.log1p(amount)

    if time_col in out.columns:
        if pd.api.types.is_numeric_dtype(out[time_col]):
            parsed_time = pd.Series(pd.NaT, index=out.index)
        else:
            parsed_time = pd.to_datetime(out[time_col], errors="coerce")
        if parsed_time.notna().any():
            out["hour_of_day"] = parsed_time.dt.hour.astype("Int64")
            out["day_of_week"] = parsed_time.dt.dayofweek.astype("Int64")
            out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
            out["is_night"] = out["hour_of_day"].between(0, 5).astype(int)
            return out

        time_values = pd.to_numeric(out[time_col], errors="coerce")
        seconds_per_day = 24 * 60 * 60
        out["hour_of_day"] = ((time_values % seconds_per_day) // 3600).astype("Int64")
        out["is_night"] = out["hour_of_day"].between(0, 5).astype(int)

    return out


def add_user_behavior_features(
    df: pd.DataFrame,
    user_col: str = "user_id",
    timestamp_col: str = "timestamp",
    amount_col: str = "amount",
    device_col: str = "device_id",
    region_col: str = "region",
    merchant_col: str = "merchant_id",
    category_col: str = "merchant_category",
    home_region_col: str = "home_region",
) -> pd.DataFrame:
    """Add prior-behavior features when business columns are available.

    The features use only transactions observed before the current row within each user.
    If the expected business columns are absent, the input is returned unchanged.
    """
    if user_col not in df.columns:
        return df.copy()

    out = df.copy()
    sort_columns = [user_col]
    if timestamp_col in out.columns:
        out[timestamp_col] = pd.to_datetime(out[timestamp_col], errors="coerce")
        sort_columns.append(timestamp_col)
    out = out.sort_values(sort_columns).copy()
    grouped = out.groupby(user_col, sort=False)

    if timestamp_col in out.columns:
        out["time_since_last_transaction"] = (
            grouped[timestamp_col].diff().dt.total_seconds().fillna(-1)
        )
        timestamp_seconds = out[timestamp_col].astype("int64") // 1_000_000_000
        out["_timestamp_seconds"] = timestamp_seconds
        out["txn_count_last_1h"] = grouped["_timestamp_seconds"].transform(
            lambda s: prior_rolling_count(s, window_seconds=3600)
        )
        out["txn_count_last_24h"] = grouped["_timestamp_seconds"].transform(
            lambda s: prior_rolling_count(s, window_seconds=24 * 3600)
        )

    if amount_col in out.columns:
        prior_mean = grouped[amount_col].transform(lambda s: s.expanding().mean().shift(1))
        prior_std = grouped[amount_col].transform(lambda s: s.expanding().std().shift(1))
        out["user_amount_mean_prior"] = prior_mean
        out["user_amount_std_prior"] = prior_std.fillna(0)
        out["amount_to_user_mean_ratio"] = out[amount_col] / prior_mean.replace(0, np.nan)
        out["amount_zscore_by_user"] = (
            (out[amount_col] - prior_mean) / prior_std.replace(0, np.nan)
        )
        out["amount_to_user_mean_ratio"] = out["amount_to_user_mean_ratio"].replace(
            [np.inf, -np.inf],
            np.nan,
        )
        out["amount_zscore_by_user"] = out["amount_zscore_by_user"].replace(
            [np.inf, -np.inf],
            np.nan,
        )
        if "_timestamp_seconds" in out.columns:
            rolling_means = [
                prior_rolling_amount_mean(
                    group[amount_col],
                    group["_timestamp_seconds"],
                    window_seconds=7 * 24 * 3600,
                )
                for _, group in grouped
            ]
            out["avg_amount_last_7d"] = pd.concat(rolling_means).sort_index()

    out["txn_count_user_prior"] = grouped.cumcount()

    if device_col in out.columns:
        out["is_new_device_for_user"] = grouped[device_col].transform(
            lambda s: (~s.duplicated()).astype(int)
        )

    if region_col in out.columns:
        out["is_new_region_for_user"] = grouped[region_col].transform(
            lambda s: (~s.duplicated()).astype(int)
        )

    if merchant_col in out.columns:
        out["is_new_merchant_for_user"] = grouped[merchant_col].transform(
            lambda s: (~s.duplicated()).astype(int)
        )

    if category_col in out.columns:
        out["is_high_risk_merchant_category"] = out[category_col].isin(
            HIGH_RISK_MERCHANT_CATEGORIES
        ).astype(int)

    if home_region_col in out.columns and region_col in out.columns:
        out["is_region_different_from_home"] = (out[home_region_col] != out[region_col]).astype(int)

    return out.drop(columns=["_timestamp_seconds"], errors="ignore").sort_index()


def prior_rolling_count(timestamp_seconds: pd.Series, window_seconds: int) -> pd.Series:
    """Count prior user transactions within a trailing time window."""
    values = timestamp_seconds.to_numpy()
    counts = np.zeros(len(values), dtype=float)
    for idx, current in enumerate(values):
        left = np.searchsorted(values[:idx], current - window_seconds, side="left")
        counts[idx] = idx - left
    return pd.Series(counts, index=timestamp_seconds.index)


def prior_rolling_amount_mean(
    amount: pd.Series,
    timestamp_seconds: pd.Series,
    window_seconds: int,
) -> pd.Series:
    """Mean prior amount within a trailing time window."""
    amounts = amount.to_numpy(dtype=float)
    times = timestamp_seconds.to_numpy()
    means = np.full(len(amounts), np.nan, dtype=float)
    for idx, current in enumerate(times):
        left = np.searchsorted(times[:idx], current - window_seconds, side="left")
        window = amounts[left:idx]
        if window.size:
            means[idx] = float(np.mean(window))
    return pd.Series(means, index=amount.index)


def build_features(
    df: pd.DataFrame,
    add_kaggle_time_amount: bool = True,
    time_col: str = "Time",
    amount_col: str = "Amount",
) -> pd.DataFrame:
    """Build first-version and optional business-behavior features."""
    features = df.copy()
    if add_kaggle_time_amount:
        features = add_time_amount_features(features, time_col=time_col, amount_col=amount_col)
    features = add_user_behavior_features(features)
    return features
