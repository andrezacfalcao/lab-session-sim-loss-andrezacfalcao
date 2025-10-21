from typing import Dict, Optional

import numpy as np
from sentence_transformers import SentenceTransformer, losses, InputExample
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader
from sklearn.neural_network import MLPRegressor


def build_sbert(model_name: str, max_seq_length: int = 256) -> SentenceTransformer:
    model = SentenceTransformer(model_name)
    model.max_seq_length = max_seq_length
    return model


def make_examples(df, scale: float = 5.0):
    ex = []
    y = df["similarity_score"].astype(float).to_numpy() / scale
    s1 = df["sentence1_norm"].tolist()
    s2 = df["sentence2_norm"].tolist()
    for a, b, t in zip(s1, s2, y):
        ex.append(InputExample(texts=[a, b], label=float(t)))
    return ex


def finetune_sbert(
    model: SentenceTransformer,
    train_df,
    val_df,
    output_dir: str,
    num_epochs: int = 3,
    train_batch_size: int = 64,
    learning_rate: float = 2e-5,
    warmup_ratio: float = 0.1,
    evaluation_steps: int = 250,
    label_scale: float = 5.0,
) -> SentenceTransformer:
    train_examples = make_examples(train_df, scale=label_scale)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=train_batch_size)
    train_loss = losses.CosineSimilarityLoss(model)

    evaluator = None
    if val_df is not None and len(val_df) > 0:
        val_examples = make_examples(val_df, scale=label_scale)
        evaluator = EmbeddingSimilarityEvaluator.from_input_examples(val_examples, name="sts-val")

    warmup_steps = int(len(train_dataloader) * num_epochs * warmup_ratio)

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=num_epochs,
        warmup_steps=warmup_steps,
        evaluator=evaluator,
        evaluation_steps=evaluation_steps,
        output_path=output_dir,
        optimizer_params={"lr": learning_rate},
        scheduler="WarmupLinear",
        show_progress_bar=True,
    )
    return model


def build_regressor(random_state: int = 42) -> MLPRegressor:
    return MLPRegressor(hidden_layer_sizes=(256, 128), activation="relu", alpha=1e-4, early_stopping=True, random_state=random_state, max_iter=200)
