"""
Train Random Forest baseline model for flood prediction.
- Feature selection
- Train/test split
- Model training
- Accuracy evaluation
"""

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.data_utils import DATA_DIR, load_cached_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "random_forest_model.pkl"
FEATURES = ["Rainfall", "River_Level"]
TARGET = "Flood"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_merged_data() -> pd.DataFrame:
    """Load the merged flood dataset."""
    df = load_cached_dataset("merged_flood_dataset.csv")
    if df is None or len(df) == 0:
        raise FileNotFoundError("Merged dataset not found. Run merge_datasets.py first.")
    return df


def prepare_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Prepare feature matrix X and target y."""
    # Ensure required columns exist
    for col in FEATURES + [TARGET]:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    X = df[FEATURES].values
    y = df[TARGET].values.astype(int)

    # Handle any remaining NaN
    mask = ~np.isnan(X).any(axis=1)
    X = X[mask]
    y = y[mask]

    return X, y


def train_random_forest() -> RandomForestClassifier:
    """
    Train Random Forest classifier for flood prediction.
    Returns trained model.
    """
    logger.info("Training Random Forest model...")

    df = load_merged_data()
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    logger.info(f"Random Forest Accuracy: {accuracy:.4f}")
    logger.info(f"Classification Report:\n{classification_report(y_test, y_pred)}")
    logger.info(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    # Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "features": FEATURES, "target": TARGET}, f)
    logger.info(f"Model saved to {MODEL_PATH}")

    return model


if __name__ == "__main__":
    try:
        train_random_forest()
    except Exception as e:
        logger.error(str(e))
        sys.exit(1)
