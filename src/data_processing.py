import os
from pathlib import Path
import unicodedata
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .utils import ensure_dir


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    x = text.strip().lower()
    x = unicodedata.normalize("NFKC", x)
    return x


def load_train_test(train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test


def apply_basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "sentence1" in df.columns:
        df["sentence1_norm"] = df["sentence1"].astype(str).map(normalize_text)
    if "sentence2" in df.columns:
        df["sentence2_norm"] = df["sentence2"].astype(str).map(normalize_text)
    return df


def stratified_split(df: pd.DataFrame, n_splits: int = 5, bins: int = 10, seed: int = 42) -> pd.DataFrame:
    df = df.copy()
    y = df["similarity_score"].to_numpy()
    y_bins = pd.qcut(y, q=bins, duplicates="drop").astype(str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold_id, (_, val_idx) in enumerate(skf.split(np.zeros_like(y), y_bins)):
        df.loc[val_idx, "fold"] = fold_id
    return df


def persist_processed(train_df: pd.DataFrame, processed_dir: str | Path) -> None:
    processed_dir = Path(processed_dir)
    ensure_dir(str(processed_dir))
    train_out = processed_dir / "train.parquet"
    val_out = processed_dir / "val_index.parquet"
    train_df.to_parquet(train_out, index=False)
    train_df[["fold"]].to_parquet(val_out, index=True)


def prepare_data(train_path: str | Path, test_path: str | Path, processed_dir: str | Path, n_splits: int, bins: int, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    processed_dir = Path(processed_dir)
    ensure_dir(str(processed_dir))
    train_processed = processed_dir / "train_processed.parquet"
    test_processed = processed_dir / "test_processed.parquet"
    if train_processed.exists() and test_processed.exists():
        train_df = pd.read_parquet(train_processed)
        test_df = pd.read_parquet(test_processed)
        return train_df, test_df
    train_df, test_df = load_train_test(str(train_path), str(test_path))
    train_df = apply_basic_clean(train_df)
    test_df = apply_basic_clean(test_df)
    train_df = stratified_split(train_df, n_splits=n_splits, bins=bins, seed=seed)
    persist_processed(train_df, processed_dir)
    return train_df, test_df
