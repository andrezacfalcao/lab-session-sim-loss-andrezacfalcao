import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config, seed_everything, ensure_dir
from src.data_processing import prepare_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    paths_cfg = cfg["paths"]
    data_dir = Path(paths_cfg["data_dir"])
    if not data_dir.is_absolute():
        data_dir = ROOT_DIR / data_dir

    processed_dir = Path(paths_cfg["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = ROOT_DIR / processed_dir

    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"

    ensure_dir(processed_dir)

    train_df, test_df = prepare_data(
        train_path=train_path,
        test_path=test_path,
        processed_dir=str(processed_dir),
        n_splits=cfg["eval"]["n_splits"],
        bins=cfg["eval"]["stratify_bins"],
        seed=cfg["seed"],
    )

    out_train = processed_dir / "train_processed.parquet"
    out_test = processed_dir / "test_processed.parquet"
    train_df.to_parquet(out_train, index=False)
    test_df.to_parquet(out_test, index=False)


if __name__ == "__main__":
    main()
