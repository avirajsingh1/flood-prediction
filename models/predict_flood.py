"""
Generate flood predictions using trained models.
Output: Flood Probability or Flood / No Flood classification.
"""

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.data_utils import load_cached_dataset
from models.train_lstm import FloodLSTM

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RF_MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model.pkl"
LSTM_MODEL_PATH = PROJECT_ROOT / "models" / "lstm_model.pkl"


def load_rf_model():
    """Load trained Random Forest model."""
    if not RF_MODEL_PATH.exists():
        raise FileNotFoundError(f"Random Forest model not found. Run train_random_forest.py first.")
    with open(RF_MODEL_PATH, "rb") as f:
        return pickle.load(f)


def load_lstm_model():
    """Load trained LSTM model."""
    if not LSTM_MODEL_PATH.exists():
        raise FileNotFoundError(f"LSTM model not found. Run train_lstm.py first.")
    with open(LSTM_MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict_random_forest(
    rainfall: float,
    river_level: float,
) -> tuple[int, float]:
    """
    Predict flood using Random Forest.
    Returns (classification: 0 or 1, probability).
    """
    data = load_rf_model()
    model = data["model"]
    X = np.array([[rainfall, river_level]])
    pred = model.predict(X)[0]
    # Probability from ensemble (proportion of trees voting 1)
    proba = model.predict_proba(X)[0][1] if hasattr(model, "predict_proba") else float(pred)
    return int(pred), float(proba)


def predict_lstm(
    df: pd.DataFrame,
    state: str,
    seq_length: int = 7,
) -> tuple[int, float]:
    """
    Predict flood using LSTM for a given state.
    Uses the last seq_length days of data.
    Returns (classification: 0 or 1, probability).
    """
    data = load_lstm_model()
    features = data["features"]
    X_mean = data["X_mean"]
    X_std = data["X_std"]
    seq_len = data["seq_length"]

    state_df = df[df["State"] == state].sort_values("Date").tail(seq_len)
    if len(state_df) < seq_len:
        logger.warning(f"Insufficient history for {state}. Using RF fallback.")
        return predict_random_forest(
            state_df["Rainfall"].iloc[-1] if "Rainfall" in state_df.columns else 0,
            state_df["River_Level"].iloc[-1] if "River_Level" in state_df.columns else 0,
        )

    X = state_df[features].values.astype(np.float32)
    X = (X - X_mean) / X_std
    X = torch.FloatTensor(X).unsqueeze(0)

    model = FloodLSTM(**data["model_config"])
    model.load_state_dict(data["model_state"])
    model.eval()

    with torch.no_grad():
        prob = model(X).item()
    pred = 1 if prob >= 0.5 else 0
    return pred, prob


def predict_for_latest(
    model_type: str = "random_forest",
) -> dict:
    """
    Generate predictions for the latest data in the merged dataset.
    Returns dict with predictions and metadata.
    """
    df = load_cached_dataset("merged_flood_dataset.csv")
    if df is None or len(df) == 0:
        raise FileNotFoundError("Merged dataset not found.")

    df["Date"] = pd.to_datetime(df["Date"])
    latest_date = df["Date"].max()

    results = []
    for state in df["State"].unique():
        state_df = df[df["State"] == state]
        latest = state_df[state_df["Date"] == latest_date]
        if len(latest) == 0:
            continue
        row = latest.iloc[0]
        rainfall = row["Rainfall"]
        river_level = row["River_Level"]

        if model_type == "lstm":
            try:
                pred, prob = predict_lstm(df, state)
            except Exception:
                pred, prob = predict_random_forest(rainfall, river_level)
        else:
            pred, prob = predict_random_forest(rainfall, river_level)

        results.append({
            "state": state,
            "date": latest_date,
            "rainfall": rainfall,
            "river_level": river_level,
            "flood_prediction": "Flood" if pred == 1 else "No Flood",
            "flood_probability": round(prob, 4),
        })

    return {
        "predictions": results,
        "latest_date": str(latest_date.date()),
        "model_type": model_type,
    }


if __name__ == "__main__":
    model_type = sys.argv[1] if len(sys.argv) > 1 else "random_forest"
    try:
        result = predict_for_latest(model_type)
        print(f"Predictions ({result['latest_date']}):")
        for p in result["predictions"]:
            print(f"  {p['state']}: {p['flood_prediction']} (prob={p['flood_probability']:.2%})")
    except Exception as e:
        logger.error(str(e))
        sys.exit(1)
