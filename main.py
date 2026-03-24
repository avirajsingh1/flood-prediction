"""
Flood Prediction System - Main Application
Displays real data to users: rainfall, river levels, flood risk, historical statistics.
"""

import logging
import sys
from pathlib import Path

import pandas as pd

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_utils import load_cached_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_latest_rainfall() -> list[dict]:
    """Get latest rainfall data by state."""
    df = load_cached_dataset("rainfall_data.csv")
    if df is None or len(df) == 0:
        return []
    date_col = "date" if "date" in df.columns else "Date"
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    latest_date = df[date_col].max()
    latest = df[df[date_col] == latest_date]
    state_col = "state" if "state" in latest.columns else "State"
    if state_col in latest.columns:
        rain_col = "rainfall" if "rainfall" in latest.columns else "Rainfall"
        return latest.groupby(state_col).agg({rain_col: "mean"}).rename(columns={rain_col: "rainfall"}).reset_index().rename(columns={state_col: "state"}).to_dict("records")
    return latest.to_dict("records")


def get_latest_river_levels() -> list[dict]:
    """Get latest river water level data by state."""
    df = load_cached_dataset("river_level_data.csv")
    if df is None or len(df) == 0:
        return []
    date_col = "date" if "date" in df.columns else "Date"
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    latest_date = df[date_col].max()
    latest = df[df[date_col] == latest_date]
    state_col = "state" if "state" in latest.columns else "State"
    if state_col in latest.columns:
        level_col = "river_water_level" if "river_water_level" in latest.columns else "River_Level"
        return latest.groupby(state_col).agg({level_col: "mean"}).rename(columns={level_col: "river_water_level"}).reset_index().rename(columns={state_col: "state"}).to_dict("records")
    return latest.to_dict("records")


def get_predicted_flood_risk() -> list[dict]:
    """Get predicted flood risk from trained model."""
    try:
        from models.predict_flood import predict_for_latest
        result = predict_for_latest("random_forest")
        return result["predictions"]
    except Exception as e:
        logger.warning(f"Could not load predictions: {e}")
        return []


def get_historical_flood_stats() -> dict:
    """Get historical flood statistics from merged dataset."""
    df = load_cached_dataset("merged_flood_dataset.csv")
    if df is None or len(df) == 0:
        return {}
    if "Flood" not in df.columns:
        return {}
    total = len(df)
    floods = df["Flood"].sum()
    return {
        "total_records": int(total),
        "flood_events": int(floods),
        "flood_percentage": round(100 * floods / total, 2) if total > 0 else 0,
        "states_covered": df["State"].nunique() if "State" in df.columns else 0,
    }


def display_dashboard():
    """Display the flood prediction dashboard to the user."""
    print("\n" + "=" * 60)
    print("       FLOOD PREDICTION SYSTEM - DASHBOARD")
    print("=" * 60)

    # Latest rainfall
    print("\n📊 LATEST RAINFALL DATA")
    print("-" * 40)
    rainfall = get_latest_rainfall()
    if rainfall:
        for r in rainfall[:10]:
            state = r.get("state", r.get("State", "N/A"))
            rain = r.get("rainfall", r.get("Rainfall", "N/A"))
            print(f"  {state}: {rain} mm")
    else:
        print("  No rainfall data available. Run the pipeline first.")

    # Latest river levels
    print("\n🌊 LATEST RIVER WATER LEVELS")
    print("-" * 40)
    river = get_latest_river_levels()
    if river:
        for r in river[:10]:
            state = r.get("state", r.get("State", "N/A"))
            level = r.get("river_water_level", r.get("River_Level", "N/A"))
            print(f"  {state}: {level} m")
    else:
        print("  No river level data available. Run the pipeline first.")

    # Predicted flood risk
    print("\n⚠️  PREDICTED FLOOD RISK")
    print("-" * 40)
    predictions = get_predicted_flood_risk()
    if predictions:
        for p in predictions:
            risk = "HIGH" if p["flood_probability"] >= 0.6 else "MEDIUM" if p["flood_probability"] >= 0.3 else "LOW"
            print(f"  {p['state']}: {p['flood_prediction']} (Risk: {risk}, Prob: {p['flood_probability']:.1%})")
    else:
        print("  No predictions available. Run the pipeline to train models.")

    # Historical statistics
    print("\n📈 HISTORICAL FLOOD STATISTICS")
    print("-" * 40)
    stats = get_historical_flood_stats()
    if stats:
        print(f"  Total records: {stats['total_records']}")
        print(f"  Flood events: {stats['flood_events']}")
        print(f"  Flood rate: {stats['flood_percentage']}%")
        print(f"  States covered: {stats['states_covered']}")
    else:
        print("  No historical data available.")

    print("\n" + "=" * 60)
    print("Data sources: IMD (rainfall), CWC (river levels), IFI-Impacts (flood events)")
    print("=" * 60 + "\n")


def main():
    """Main entry point."""
    import argparse
    parser = argparse.ArgumentParser(description="Flood Prediction System")
    parser.add_argument(
        "--run-pipeline",
        action="store_true",
        help="Run full data pipeline (fetch, merge, train, predict) before displaying",
    )
    args = parser.parse_args()

    if args.run_pipeline:
        from scripts.run_pipeline import run_pipeline
        logger.info("Running full pipeline...")
        if not run_pipeline():
            logger.error("Pipeline failed.")
            sys.exit(1)

    display_dashboard()


if __name__ == "__main__":
    main()
