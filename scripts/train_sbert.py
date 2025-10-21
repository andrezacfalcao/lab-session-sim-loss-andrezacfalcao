import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config, seed_everything, get_device, ensure_dir
from src.models import build_sbert, finetune_sbert


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    device = get_device(cfg["device"]["prefer_cuda"]).type

    processed_dir = Path(cfg["paths"]["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = ROOT_DIR / processed_dir
    train_path = processed_dir / "train_processed.parquet"

    df = pd.read_parquet(train_path)
    tr = df[df["fold"] != args.fold]
    va = df[df["fold"] == args.fold]

    model = build_sbert(cfg["model"]["base"], cfg["model"]["max_seq_length"])
    model.to(device)

    outdir = Path(cfg["model"]["output_dir"])
    if not outdir.is_absolute():
        outdir = ROOT_DIR / outdir
    ensure_dir(str(outdir))

    finetune_sbert(
        model=model,
        train_df=tr,
        val_df=va,
        output_dir=str(outdir),
        num_epochs=cfg["training"]["num_epochs"],
        train_batch_size=cfg["training"]["train_batch_size"],
        learning_rate=float(cfg["training"]["learning_rate"]),
        warmup_ratio=float(cfg["training"]["warmup_ratio"]),
        evaluation_steps=int(cfg["training"]["evaluation_steps"]),
        label_scale=float(cfg["loss"]["label_scale"]),
    )


if __name__ == "__main__":
    main()
