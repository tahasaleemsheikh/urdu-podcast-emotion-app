"""Model loading and prediction logic for the Streamlit app (kept separate from the UI so it can be tested)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = Path(__file__).parent / "app_model"
REQUIRED_COLUMNS = ["start_s", "transcript"]
BATCH_SIZE = 16


def load_model(model_dir=MODEL_DIR):
    config = json.load(open(Path(model_dir) / "config.json", encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(config["encoder"])
    encoder = AutoModel.from_pretrained(config["encoder"]).eval()
    checkpoint = torch.load(Path(model_dir) / "head.pt", map_location="cpu", weights_only=False)
    # same MLP as in the training notebook
    classifier = nn.Sequential(nn.Linear(config["input_dim"], 256), nn.ReLU(), nn.Dropout(0.3),
                               nn.Linear(256, len(config["classes"])))
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier.eval()
    return {"config": config, "tokenizer": tokenizer, "encoder": encoder, "classifier": classifier,
            "feature_mean": torch.tensor(np.asarray(checkpoint["feature_mean"]), dtype=torch.float32),
            "feature_std": torch.tensor(np.asarray(checkpoint["feature_std"]), dtype=torch.float32)}


def validate(episode_df):
    """Returns a list of error messages (empty = OK)."""
    missing = [col for col in REQUIRED_COLUMNS if col not in episode_df.columns]
    if missing:
        return [f"Missing required column(s): {', '.join(missing)}. "
                f"The CSV must contain at least: {', '.join(REQUIRED_COLUMNS)}. "
                f"Found columns: {', '.join(map(str, episode_df.columns))}"]
    errors = []
    if len(episode_df) == 0:
        errors.append("The CSV has no rows.")
    bad_start = int(pd.to_numeric(episode_df["start_s"], errors="coerce").isna().sum())
    if bad_start:
        errors.append(f"Column start_s must be numeric (seconds); {bad_start} row(s) are empty or not numbers.")
    return errors


@torch.no_grad()
def predict(episode_df, model, progress_callback):
    """Predicts one emotion per clip. progress_callback(fraction) is called after every batch."""
    config = model["config"]
    texts = episode_df["transcript"].fillna("").astype(str).tolist()
    order = np.argsort([len(text) for text in texts])          # length-sorted batches -> less padding
    probabilities = np.zeros((len(texts), len(config["classes"])), dtype=np.float32)
    for start in range(0, len(texts), BATCH_SIZE):
        batch_idx = order[start:start + BATCH_SIZE]
        tokens = model["tokenizer"]([texts[i] for i in batch_idx], padding=True, truncation=True,
                                    max_length=config["max_tokens"], return_tensors="pt")
        hidden_states = model["encoder"](**tokens).last_hidden_state
        if config["pooling"] == "mean":
            mask = tokens["attention_mask"].unsqueeze(-1).float()
            features = (hidden_states * mask).sum(1) / mask.sum(1)
        else:
            features = hidden_states[:, 0]
        features = (features - model["feature_mean"]) / model["feature_std"]
        probabilities[batch_idx] = torch.softmax(model["classifier"](features), -1).numpy()
        progress_callback((start + len(batch_idx)) / len(texts))
    predictions = episode_df.copy()
    predictions["start_s"] = pd.to_numeric(predictions["start_s"])
    predictions["predicted_emotion"] = np.array(config["classes"])[probabilities.argmax(1)]
    predictions["confidence"] = probabilities.max(1).round(3)
    return predictions.sort_values("start_s").reset_index(drop=True)


def trend_table(predictions, bin_minutes=5):
    """Share of each emotion in each bin of `bin_minutes` minutes."""
    time_bin = (predictions["start_s"] // (bin_minutes * 60)).astype(int)
    trend = pd.crosstab(time_bin, predictions["predicted_emotion"], normalize="index")
    trend.index = [f"{b * bin_minutes}-{(b + 1) * bin_minutes}" for b in trend.index]
    trend.index.name = "minutes"
    return trend
