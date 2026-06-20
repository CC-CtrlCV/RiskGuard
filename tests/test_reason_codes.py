from src.explainability.generate_report import reason_text


def test_reason_text_for_known_feature_groups():
    assert "amount" in reason_text("Amount", 1.2).lower()
    assert "timing" in reason_text("is_night", 0.5).lower()
    assert "anonymous" in reason_text("V14", 2.0).lower()
    assert "device" in reason_text("is_new_device_for_user", 1.0).lower()
