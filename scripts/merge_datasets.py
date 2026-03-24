"""
Merge rainfall, river level, and flood events into a single dataset.
Merge keys: date, state/district
Output: data/merged_flood_dataset.csv
"""

import logging
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.data_utils import save_dataset
from scripts.preprocess_data import preprocess_all

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def standardize_state_names(df: pd.DataFrame, state_col: str = "state") -> pd.DataFrame:
    """Standardize state/district names for consistent merging."""
    if state_col not in df.columns:
        return df
    df = df.copy()
    df[state_col] = df[state_col].astype(str).str.strip().str.title()
    return df


def merge_datasets(
    rainfall: pd.DataFrame,
    river: pd.DataFrame,
    flood: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge the three datasets on date and state.
    Creates a row per (date, state) with rainfall, river_water_level, flood_event.
    """
    # Standardize state names
    rainfall = standardize_state_names(rainfall)
    river = standardize_state_names(river)
    flood = standardize_state_names(flood)

    # Ensure date is datetime
    for df in [rainfall, river, flood]:
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])

    # Aggregate flood events: for each (date, state), flood_event = 1 if any flood
    flood["date"] = pd.to_datetime(flood["date"])
    flood_agg = flood.groupby([flood["date"].dt.normalize(), "state"]).agg(
        flood_event=("flood_event", "max"),
    ).reset_index()

    # Normalize dates for merging
    rainfall["date"] = pd.to_datetime(rainfall["date"]).dt.normalize()
    river["date"] = pd.to_datetime(river["date"]).dt.normalize()

    # Merge rainfall and river on date, state (inner to ensure we have both)
    merged = rainfall.merge(
        river,
        on=["date", "state"],
        how="inner",
    )

    # Clean up duplicate columns from merge
    if "river_water_level" not in merged.columns and "river_water_level_river" in merged.columns:
        merged["river_water_level"] = merged["river_water_level_river"]
    merged = merged[[c for c in merged.columns if not c.endswith("_river")]]

    # Merge flood events (left join - not all dates have floods)
    merged = merged.merge(
        flood_agg[["date", "state", "flood_event"]],
        on=["date", "state"],
        how="left",
    )

    # Fill flood_event: 0 where not a flood, 1 where flood
    merged["flood_event"] = merged["flood_event"].fillna(0).astype(int)

    # Rename for final schema: Date, State, Rainfall, River_Level, Flood
    merged = merged.rename(columns={
        "date": "Date",
        "state": "State",
        "rainfall": "Rainfall",
        "river_water_level": "River_Level",
        "flood_event": "Flood",
    })

    # Select final columns
    output_cols = ["Date", "State", "Rainfall", "River_Level", "Flood"]
    merged = merged[output_cols]

    # Drop rows with critical nulls
    merged = merged.dropna(subset=["Rainfall", "River_Level"])
    merged = merged.drop_duplicates(subset=["Date", "State"])

    return merged


def run_merge() -> pd.DataFrame:
    """Load preprocessed data, merge, and save."""
    logger.info("Merging datasets...")
    rainfall, river, flood = preprocess_all()
    merged = merge_datasets(rainfall, river, flood)
    save_dataset(merged, "merged_flood_dataset.csv")
    logger.info(f"Merged dataset: {len(merged)} rows saved to merged_flood_dataset.csv")
    return merged


if __name__ == "__main__":
    try:
        df = run_merge()
        print(df.head(15))
        print(f"\nTotal rows: {len(df)}")
        print(f"Flood events: {df['Flood'].sum()}")
    except Exception as e:
        logger.error(str(e))
        sys.exit(1)
