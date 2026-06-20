from src.models.run_experiments import build_experiment_config, deep_update


def test_deep_update_preserves_nested_values():
    base = {"model": {"name": "lightgbm", "n_estimators": 100}, "data": {"target_col": "Class"}}
    updates = {"model": {"name": "logistic_regression"}}

    merged = deep_update(base, updates)

    assert merged["model"]["name"] == "logistic_regression"
    assert merged["model"]["n_estimators"] == 100
    assert merged["data"]["target_col"] == "Class"


def test_build_experiment_config_uses_unique_artifacts():
    base = {
        "data": {"raw_path": "data/raw/demo_creditcard.csv"},
        "model": {"name": "lightgbm"},
        "artifacts": {"model_path": "artifacts/model.joblib"},
    }
    experiment = {"name": "lightgbm_smote", "model": {"resampling": "smote"}}

    config = build_experiment_config(base, experiment)

    assert config["model"]["resampling"] == "smote"
    assert config["artifacts"]["model_path"] == "artifacts/demo_creditcard_lightgbm_smote_model.joblib"
