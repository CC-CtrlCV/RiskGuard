from src.data.make_business_demo_data import make_business_demo_data


def test_make_business_demo_data_schema():
    df = make_business_demo_data(n_rows=2000, n_users=200, random_state=7)

    expected = {
        "transaction_id",
        "user_id",
        "timestamp",
        "amount",
        "merchant_id",
        "merchant_category",
        "device_id",
        "region",
        "home_region",
        "is_fraud",
    }

    assert expected.issubset(df.columns)
    assert len(df) == 2000
    assert df["is_fraud"].isin([0, 1]).all()
    assert df["is_fraud"].sum() > 0
