import pandas as pd

from src.features.build_features import add_time_amount_features, add_user_behavior_features


def test_add_time_amount_features():
    df = pd.DataFrame({"Time": [0, 3600 * 23], "Amount": [0.0, 99.0]})

    out = add_time_amount_features(df)

    assert "amount_log1p" in out.columns
    assert out["hour_of_day"].tolist() == [0, 23]
    assert out["is_night"].tolist() == [1, 0]


def test_add_user_behavior_features_are_prior_only():
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1"],
            "timestamp": ["2024-01-01 00:00:00", "2024-01-01 00:10:00", "2024-01-01 00:30:00"],
            "amount": [10.0, 30.0, 50.0],
            "device_id": ["d1", "d1", "d2"],
            "region": ["r1", "r2", "r2"],
        }
    )

    out = add_user_behavior_features(df)

    assert out.loc[0, "txn_count_user_prior"] == 0
    assert out.loc[1, "user_amount_mean_prior"] == 10.0
    assert out.loc[2, "user_amount_mean_prior"] == 20.0
    assert out.loc[1, "time_since_last_transaction"] == 600.0
    assert out.loc[2, "is_new_device_for_user"] == 1
    assert out.loc[2, "is_new_region_for_user"] == 0


def test_add_user_behavior_features_include_velocity_and_region():
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1"],
            "timestamp": ["2024-01-01 00:00:00", "2024-01-01 00:30:00", "2024-01-02 00:10:00"],
            "amount": [10.0, 20.0, 40.0],
            "device_id": ["d1", "d1", "d2"],
            "region": ["r1", "r2", "r2"],
            "home_region": ["r1", "r1", "r1"],
            "merchant_id": ["m1", "m2", "m2"],
            "merchant_category": ["grocery", "digital_goods", "fuel"],
        }
    )

    out = add_user_behavior_features(df)

    assert out.loc[1, "txn_count_last_1h"] == 1
    assert out.loc[2, "txn_count_last_24h"] == 1
    assert out.loc[1, "is_new_merchant_for_user"] == 1
    assert out.loc[2, "is_new_merchant_for_user"] == 0
    assert out.loc[1, "is_high_risk_merchant_category"] == 1
    assert out.loc[1, "is_region_different_from_home"] == 1
