import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config, ensure_dir
from src.feature_engineering import encode_pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    cfg = load_config(args.config)

    processed_dir = Path(cfg["paths"]["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = ROOT_DIR / processed_dir
    out_dir = processed_dir / "embeddings"
    ensure_dir(str(out_dir))

    train_df = pd.read_parquet(processed_dir / "train_processed.parquet")
    test_df = pd.read_parquet(processed_dir / "test_processed.parquet")

    model_path = Path(cfg["model"]["output_dir"])
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path
    model = SentenceTransformer(str(model_path))

    u_tr, v_tr = encode_pairs(model, train_df, batch_size=args.batch_size, normalize=cfg["model"]["normalize_embeddings"])
    u_te, v_te = encode_pairs(model, test_df, batch_size=args.batch_size, normalize=cfg["model"]["normalize_embeddings"])

    import numpy as np

    np.save(out_dir / "u_train.npy", u_tr)
    np.save(out_dir / "v_train.npy", v_tr)
    np.save(out_dir / "u_test.npy", u_te)
    np.save(out_dir / "v_test.npy", v_te)


if __name__ == "__main__":
    main()
