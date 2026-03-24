"""
Data utilities for the Flood Prediction System.
Handles loading, saving, and validation of datasets.
"""

import os
import logging
from pathlib import Path

import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Project root and data directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def ensure_data_dir() -> Path:
    """
    Ensure the data directory exists.
    Returns the path to the data directory.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def load_cached_dataset(filename: str) -> pd.DataFrame | None:
    """
    Load a cached dataset from the data directory.
    Returns None if file doesn't exist or is invalid.
    """
    filepath = DATA_DIR / filename
    if not filepath.exists():
        logger.warning(f"Cached dataset not found: {filepath}")
        return None
    try:
        df = pd.read_csv(filepath)
        logger.info(f"Loaded cached dataset: {filename} ({len(df)} rows)")
        return df
    except Exception as e:
        logger.error(f"Failed to load {filename}: {e}")
        return None


def save_dataset(df: pd.DataFrame, filename: str) -> bool:
    """
    Save a DataFrame to the data directory.
    Returns True on success.
    """
    ensure_data_dir()
    filepath = DATA_DIR / filename
    try:
        df.to_csv(filepath, index=False)
        logger.info(f"Saved dataset: {filename} ({len(df)} rows)")
        return True
    except Exception as e:
        logger.error(f"Failed to save {filename}: {e}")
        return False


def generate_sample_rainfall_data() -> pd.DataFrame:
    """
    Generate sample rainfall data when real data is unavailable.
    Based on typical Indian monsoon patterns.
    """
    import numpy as np
    from datetime import datetime, timedelta

    np.random.seed(42)
    states = ["Assam", "Bihar", "Kerala", "Maharashtra", "West Bengal"]
    dates = [datetime(2020, 7, 1) + timedelta(days=i) for i in range(365)]
    records = []
    for date in dates:
        for state in states:
            # Higher rainfall in monsoon months (June-September)
            monsoon_factor = 2.0 if 6 <= date.month <= 9 else 0.5
            rainfall = max(0, np.random.exponential(30) * monsoon_factor + np.random.normal(20, 15))
            records.append({"date": date.strftime("%Y-%m-%d"), "state": state, "rainfall": round(rainfall, 2)})
    return pd.DataFrame(records)


def generate_sample_river_level_data() -> pd.DataFrame:
    """
    Generate sample river water level data when real data is unavailable.
    """
    import numpy as np
    from datetime import datetime, timedelta

    np.random.seed(43)
    states = ["Assam", "Bihar", "Kerala", "Maharashtra", "West Bengal"]
    dates = [datetime(2020, 7, 1) + timedelta(days=i) for i in range(365)]
    records = []
    for date in dates:
        for state in states:
            monsoon_factor = 1.3 if 6 <= date.month <= 9 else 0.8
            level = 3.0 + np.random.exponential(2) * monsoon_factor + np.random.normal(0, 0.5)
            level = max(1.0, min(15.0, level))
            records.append({"date": date.strftime("%Y-%m-%d"), "state": state, "river_water_level": round(level, 2)})
    return pd.DataFrame(records)


def generate_sample_flood_events() -> pd.DataFrame:
    """
    Generate sample flood event data when real data is unavailable.
    Based on IFI-Impacts dataset structure.
    """
    import numpy as np
    from datetime import datetime, timedelta

    np.random.seed(44)
    states = ["Assam", "Bihar", "Kerala", "Maharashtra", "West Bengal"]
    records = []
    base_date = datetime(2020, 1, 1)
    for i in range(500):
        date = base_date + timedelta(days=np.random.randint(0, 1000))
        state = np.random.choice(states)
        # Flood events more likely in monsoon
        flood_prob = 0.3 if 6 <= date.month <= 9 else 0.05
        flood_event = 1 if np.random.random() < flood_prob else 0
        records.append({
            "date": date.strftime("%Y-%m-%d"),
            "state": state,
            "flood_event": flood_event,
            "severity": np.random.randint(1, 5) if flood_event else 0,
        })
    return pd.DataFrame(records)
