from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path


DEFAULT_DATASET = "mlg-ulb/creditcardfraud"


def configure_kaggle_dir(config_dir: str | Path = "config/kaggle") -> None:
    """Prefer a project-local Kaggle config directory when it has credentials."""
    local_config_dir = Path(config_dir)
    if (local_config_dir / "kaggle.json").exists():
        os.environ["KAGGLE_CONFIG_DIR"] = str(local_config_dir.resolve())
        return

    home_config = Path.home() / ".kaggle" / "kaggle.json"
    if home_config.exists():
        return

    raise FileNotFoundError(
        "Kaggle credentials were not found. Put kaggle.json under "
        "config/kaggle/kaggle.json or %USERPROFILE%\\.kaggle\\kaggle.json."
    )


def download_credit_card_fraud(
    output_dir: str | Path = "data/raw",
    dataset: str = DEFAULT_DATASET,
    unzip: bool = True,
) -> Path:
    """Download the Kaggle credit card fraud dataset."""
    configure_kaggle_dir()
    from kaggle.api.kaggle_api_extended import KaggleApi

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset, path=str(output_path), quiet=False, unzip=False)

    zip_path = output_path / f"{dataset.split('/')[-1]}.zip"
    if unzip and zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(output_path)
        zip_path.unlink()

    downloaded_csv = output_path / "creditcard.csv"
    if not downloaded_csv.exists():
        candidates = sorted(output_path.glob("*.csv"))
        if candidates:
            shutil.copy2(candidates[0], downloaded_csv)
    if not downloaded_csv.exists():
        raise FileNotFoundError(
            "Download completed, but creditcard.csv was not found in data/raw."
        )
    return downloaded_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Kaggle credit card fraud data.")
    parser.add_argument("--output-dir", default="data/raw")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    args = parser.parse_args()

    path = download_credit_card_fraud(output_dir=args.output_dir, dataset=args.dataset)
    print(f"Dataset ready at {path}")


if __name__ == "__main__":
    main()
