from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler


def encode_pairs(model: SentenceTransformer, df: pd.DataFrame, batch_size: int = 128, normalize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    s1 = df["sentence1_norm"].tolist()
    s2 = df["sentence2_norm"].tolist()
    u = model.encode(s1, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=normalize, show_progress_bar=False)
    v = model.encode(s2, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=normalize, show_progress_bar=False)
    return u, v


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.sum(u * v, axis=1)


def pair_features(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    cos = cosine_similarity(u, v).reshape(-1, 1)
    dot = np.sum(u * v, axis=1, keepdims=True)
    l1 = np.sum(np.abs(u - v), axis=1, keepdims=True)
    l2 = np.sqrt(np.sum((u - v) ** 2, axis=1, keepdims=True))
    hadamard = u * v
    had_mean = hadamard.mean(axis=1, keepdims=True)
    had_std = hadamard.std(axis=1, keepdims=True)
    had_max = hadamard.max(axis=1, keepdims=True)
    abs_diff = np.abs(u - v)
    ad_mean = abs_diff.mean(axis=1, keepdims=True)
    ad_std = abs_diff.std(axis=1, keepdims=True)
    ad_max = abs_diff.max(axis=1, keepdims=True)
    feats = np.hstack([cos, dot, l1, l2, had_mean, had_std, had_max, ad_mean, ad_std, ad_max])
    return feats


def scale_features(X: np.ndarray) -> Tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    return Xs, scaler


def transform_with_scaler(X: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(X)
