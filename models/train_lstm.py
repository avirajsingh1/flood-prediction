"""
Train LSTM neural network for time-series flood prediction.
- Feature selection
- Sequence preparation
- Model training
- Accuracy evaluation
"""

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.data_utils import load_cached_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "lstm_model.pkl"
FEATURES = ["Rainfall", "River_Level"]
TARGET = "Flood"
SEQ_LENGTH = 7  # Use past 7 days for prediction
HIDDEN_SIZE = 64
NUM_LAYERS = 2
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001


class FloodLSTM(nn.Module):
    """LSTM model for flood prediction."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # Last timestep
        return torch.sigmoid(self.fc(out))


def create_sequences(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    seq_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create sequences for LSTM: each sample is (seq_length, n_features) -> target.
    Groups by state, then creates sequences within each state's time series.
    """
    df = df.sort_values(["State", "Date"])
    X_list, y_list = [], []

    for state in df["State"].unique():
        state_df = df[df["State"] == state].sort_values("Date").reset_index(drop=True)
        if len(state_df) < seq_length + 1:
            continue

        values = state_df[features].values.astype(np.float32)
        targets = state_df[target].values.astype(np.float32)

        for i in range(len(state_df) - seq_length):
            X_list.append(values[i : i + seq_length])
            y_list.append(targets[i + seq_length])

    return np.array(X_list), np.array(y_list).reshape(-1, 1)


def train_lstm() -> FloodLSTM:
    """
    Train LSTM model for flood prediction.
    Returns trained model.
    """
    logger.info("Training LSTM model...")

    df = load_cached_dataset("merged_flood_dataset.csv")
    if df is None or len(df) == 0:
        raise FileNotFoundError("Merged dataset not found. Run merge_datasets.py first.")

    df["Date"] = pd.to_datetime(df["Date"])
    for col in FEATURES + [TARGET]:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    X, y = create_sequences(df, FEATURES, TARGET, SEQ_LENGTH)
    if len(X) == 0:
        raise ValueError("Insufficient data for sequences. Need more time-series data.")

    # Train/test split (temporal - last 20% for test)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Normalize features
    X_mean, X_std = X_train.mean(axis=(0, 1)), X_train.std(axis=(0, 1)) + 1e-8
    X_train = (X_train - X_mean) / X_std
    X_test = (X_test - X_mean) / X_std

    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train),
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FloodLSTM(
        input_size=len(FEATURES),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
    ).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch + 1}/{EPOCHS}, Loss: {total_loss / len(train_loader):.4f}")

    # Evaluate
    model.eval()
    with torch.no_grad():
        X_test_t = torch.FloatTensor(X_test).to(device)
        preds = model(X_test_t).cpu().numpy()
        pred_classes = (preds >= 0.5).astype(int)
        accuracy = (pred_classes.flatten() == y_test.flatten().astype(int)).mean()
    logger.info(f"LSTM Test Accuracy: {accuracy:.4f}")

    # Save model and scaler params
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model_state": model.state_dict(),
            "model_config": {"input_size": len(FEATURES), "hidden_size": HIDDEN_SIZE, "num_layers": NUM_LAYERS},
            "features": FEATURES,
            "seq_length": SEQ_LENGTH,
            "X_mean": X_mean,
            "X_std": X_std,
        }, f)
    logger.info(f"LSTM model saved to {MODEL_PATH}")

    return model


if __name__ == "__main__":
    try:
        train_lstm()
    except Exception as e:
        logger.error(str(e))
        sys.exit(1)
