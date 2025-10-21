import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config, seed_everything, ensure_dir
from src.feature_engineering import pair_features, scale_features
from src.models import build_regressor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    processed_dir = Path(cfg["paths"]["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = ROOT_DIR / processed_dir
    emb_dir = processed_dir / "embeddings"
    out_models = Path(cfg["paths"]["models_dir"])
    if not out_models.is_absolute():
        out_models = ROOT_DIR / out_models
    ensure_dir(str(out_models))

    u_tr = np.load(emb_dir / "u_train.npy")
    v_tr = np.load(emb_dir / "v_train.npy")

    train_df = pd.read_parquet(processed_dir / "train_processed.parquet")
    y = train_df["similarity_score"].to_numpy()

    X = pair_features(u_tr, v_tr)
    Xs, scaler = scale_features(X)

    kf = KFold(n_splits=cfg["eval"]["n_splits"], shuffle=True, random_state=cfg["seed"])

    oof = np.zeros(len(Xs))
    models = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(Xs)):
        X_tr, X_va = Xs[tr_idx], Xs[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        reg = build_regressor(random_state=cfg["seed"] + fold)
        reg.fit(X_tr, y_tr)
        oof[va_idx] = reg.predict(X_va)
        models.append(reg)

    mse = mean_squared_error(y, oof)
    print(f"MSE OOF: {mse:.5f}")

    joblib.dump({"models": models, "scaler": scaler}, out_models / "regressor_mlp.joblib")


if __name__ == "__main__":
    main()
