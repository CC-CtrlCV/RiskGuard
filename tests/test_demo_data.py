from src.data.make_demo_data import make_demo_creditcard_data


def test_make_demo_creditcard_data_schema():
    df = make_demo_creditcard_data(n_rows=1000, fraud_rate=0.01, random_state=7)

    expected_columns = ["Time", "Amount", *[f"V{i}" for i in range(1, 29)], "Class"]

    assert df.columns.tolist() == expected_columns
    assert len(df) == 1000
    assert df["Class"].sum() > 0
    assert df["Class"].isin([0, 1]).all()
