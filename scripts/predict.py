import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config
from src.feature_engineering import encode_pairs, pair_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    processed_dir = Path(cfg["paths"]["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = ROOT_DIR / processed_dir
    emb_dir = processed_dir / "embeddings"
    models_dir = Path(cfg["paths"]["models_dir"])
    if not models_dir.is_absolute():
        models_dir = ROOT_DIR / models_dir

    test_df = pd.read_parquet(processed_dir / "test_processed.parquet")

    model_path = Path(cfg["model"]["output_dir"])
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path
    model = SentenceTransformer(str(model_path))
    u_te, v_te = encode_pairs(model, test_df, batch_size=128, normalize=cfg["model"]["normalize_embeddings"])

    X_te = pair_features(u_te, v_te)

    bundle = joblib.load(models_dir / "regressor_mlp.joblib")
    scaler = bundle["scaler"]
    models = bundle["models"]

    Xs = scaler.transform(X_te)

    preds = np.mean([m.predict(Xs) for m in models], axis=0)
    preds = np.clip(preds, 0.0, 5.0)

    submission_path = Path(cfg["paths"]["submission_path"])
    if not submission_path.is_absolute():
        submission_path = ROOT_DIR / submission_path

    sub = pd.DataFrame({"index": test_df.index, "predictions": preds})
    sub.to_csv(submission_path, index=False)
    print(f"Saved submission to {submission_path}")


if __name__ == "__main__":
    main()
