"""
Preprocess flood-related datasets.
- Converts dates to datetime
- Handles missing values
- Normalizes numeric values
- Aligns datasets by date and location
- Removes duplicate entries
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.data_utils import load_cached_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_date_column(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Convert date column to datetime, handling multiple formats."""
    if date_col not in df.columns:
        logger.warning(f"Date column '{date_col}' not found in {list(df.columns)}")
        return df

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    invalid_dates = df[date_col].isna().sum()
    if invalid_dates > 0:
        df = df.dropna(subset=[date_col])
        logger.info(f"Dropped {invalid_dates} rows with invalid dates")
    return df


def handle_missing_values(df: pd.DataFrame, numeric_fill: str = "median") -> pd.DataFrame:
    """Handle missing values - fill numeric with median, drop critical nulls."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            if numeric_fill == "median":
                df[col] = df[col].fillna(df[col].median())
            elif numeric_fill == "mean":
                df[col] = df[col].fillna(df[col].mean())
            elif numeric_fill == "zero":
                df[col] = df[col].fillna(0)
        elif df[col].dtype == object:
            df[col] = df[col].fillna("Unknown")
    return df


def normalize_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Min-max normalize numeric columns to [0, 1]."""
    df = df.copy()
    for col in columns:
        if col in df.columns and df[col].dtype in [np.float64, np.int64]:
            min_val, max_val = df[col].min(), df[col].max()
            if max_val > min_val:
                df[col] = (df[col] - min_val) / (max_val - min_val)
            else:
                df[col] = 0.5
    return df


def remove_duplicates(df: pd.DataFrame, subset: list[str] | None = None) -> pd.DataFrame:
    """Remove duplicate entries."""
    before = len(df)
    df = df.drop_duplicates(subset=subset)
    after = len(df)
    if before > after:
        logger.info(f"Removed {before - after} duplicate rows")
    return df


def preprocess_rainfall(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess rainfall dataset."""
    df = parse_date_column(df)
    df = handle_missing_values(df)
    df = remove_duplicates(df, subset=["date", "state"])
    # Normalize rainfall (optional - can be done after merge)
    return df


def preprocess_river_level(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess river level dataset."""
    df = parse_date_column(df)
    df = handle_missing_values(df)
    df = remove_duplicates(df, subset=["date", "state"])
    return df


def preprocess_flood_events(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess flood events dataset."""
    df = parse_date_column(df)
    if "flood_event" not in df.columns:
        df["flood_event"] = 1  # All records are flood events
    df = handle_missing_values(df)
    df = remove_duplicates(df, subset=["date", "state"])
    return df


def preprocess_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load and preprocess all three datasets.
    Returns (rainfall_df, river_df, flood_df).
    """
    rainfall = load_cached_dataset("rainfall_data.csv")
    river = load_cached_dataset("river_level_data.csv")
    flood = load_cached_dataset("flood_events.csv")

    if rainfall is None or len(rainfall) == 0:
        raise FileNotFoundError("Rainfall data not found. Run fetch_rainfall_data.py first.")
    if river is None or len(river) == 0:
        raise FileNotFoundError("River level data not found. Run fetch_river_data.py first.")
    if flood is None or len(flood) == 0:
        raise FileNotFoundError("Flood events not found. Run fetch_flood_events.py first.")

    rainfall = preprocess_rainfall(rainfall)
    river = preprocess_river_level(river)
    flood = preprocess_flood_events(flood)

    logger.info(f"Preprocessed: rainfall={len(rainfall)}, river={len(river)}, flood={len(flood)}")
    return rainfall, river, flood


if __name__ == "__main__":
    try:
        rainfall, river, flood = preprocess_all()
        print("Rainfall:", rainfall.head())
        print("River:", river.head())
        print("Flood:", flood.head())
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
