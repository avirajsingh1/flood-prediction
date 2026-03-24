"""
Interactive flood risk map using Folium.

Loads:
- merged_flood_dataset.csv for latest rainfall and river levels
- models.predict_flood.predict_for_latest for state-level flood probabilities

Outputs:
- visualization/flood_map.html
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import folium
import pandas as pd

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.predict_flood import predict_for_latest  # type: ignore  # noqa: E402
from utils.data_utils import load_cached_dataset  # type: ignore  # noqa: E402


# Basic coordinates for key Indian states/districts as a fallback
LOCATION_COORDS: Dict[str, Tuple[float, float]] = {
    "Assam": (26.2006, 92.9376),
    "Bihar": (25.0961, 85.3131),
    "Kerala": (10.8505, 76.2711),
    "Maharashtra": (19.7515, 75.7139),
    "West Bengal": (22.9868, 87.8550),
    "Patna": (25.5941, 85.1376),
}


def classify_risk(prob: float) -> Tuple[str, str]:
    """Return (risk_label, color) based on flood probability."""
    if prob < 0.3:
        return "LOW", "green"
    if prob < 0.6:
        return "MODERATE", "orange"
    return "HIGH", "red"


def get_lat_lon(row: pd.Series) -> Tuple[float, float]:
    """Determine latitude and longitude for a row."""
    # If dataset already has coordinates, prefer them
    for lat_col in ("latitude", "lat", "Latitude"):
        for lon_col in ("longitude", "lon", "Longitude", "lng"):
            if lat_col in row.index and lon_col in row.index:
                if pd.notna(row[lat_col]) and pd.notna(row[lon_col]):
                    return float(row[lat_col]), float(row[lon_col])

    # Fallback to mapping dictionary
    keys = []
    for col in ("district", "District", "state", "State"):
        if col in row.index and pd.notna(row[col]):
            keys.append(str(row[col]))
    for key in keys:
        if key in LOCATION_COORDS:
            return LOCATION_COORDS[key]

    # Default to center of India
    return 22.9734, 78.6569


def build_flood_map() -> folium.Map:
    """Create a Folium map populated with flood risk markers."""
    df = load_cached_dataset("merged_flood_dataset.csv")
    if df is None or len(df) == 0:
        raise FileNotFoundError("Merged dataset not found. Please run the merge pipeline first.")

    # Standardize columns
    df = df.rename(columns={c: c.lower() for c in df.columns})
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

    # Get latest date records
    latest_date = df["date"].max()
    latest_df = df[df["date"] == latest_date].copy()

    # Attach model-based flood probabilities at state level
    try:
        pred_result = predict_for_latest(model_type="random_forest")
        pred_df = pd.DataFrame(pred_result.get("predictions", []))
        pred_df = pred_df.rename(columns={"state": "state", "flood_probability": "flood_probability"})
    except Exception:
        pred_df = pd.DataFrame()

    if not pred_df.empty and "state" in latest_df.columns:
        latest_df = latest_df.merge(
            pred_df[["state", "flood_probability"]],
            on="state",
            how="left",
        )
    else:
        # If predictions unavailable, approximate probability from Flood label (0 or 1)
        if "flood" in latest_df.columns:
            latest_df["flood_probability"] = latest_df["flood"].astype(float)
        else:
            latest_df["flood_probability"] = 0.0

    # Fallback: fill missing probabilities with 0
    latest_df["flood_probability"] = latest_df["flood_probability"].fillna(0.0)

    # Initialize base map over India
    base_location = [22.9734, 78.6569]
    m = folium.Map(location=base_location, zoom_start=5, tiles="cartodbpositron")

    for _, row in latest_df.iterrows():
        lat, lon = get_lat_lon(row)
        prob = float(row.get("flood_probability", 0.0))
        risk_label, color = classify_risk(prob)

        location_label = (
            str(row.get("district"))
            if pd.notna(row.get("district", None))
            else str(row.get("state", "Unknown"))
        )
        rainfall = row.get("rainfall", "N/A")
        river_level = row.get("river_level", row.get("river_water_level", "N/A"))

        popup_html = (
            f"<b>Location:</b> {location_label}<br>"
            f"<b>Date:</b> {latest_date.date()}<br>"
            f"<b>Rainfall:</b> {rainfall} mm<br>"
            f"<b>River Level:</b> {river_level} m<br>"
            f"<b>Flood Risk:</b> {risk_label} ({prob:.1%})"
        )

        folium.CircleMarker(
            location=(lat, lon),
            radius=7,
            color=color,
            fill=True,
            fill_opacity=0.8,
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(m)

    return m


def save_map(output_path: Path | None = None) -> Path:
    """Build and save the flood map to HTML."""
    if output_path is None:
        output_path = PROJECT_ROOT / "visualization" / "flood_map.html"

    m = build_flood_map()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_path))
    return output_path


if __name__ == "__main__":
    path = save_map()
    print(f"Flood map saved to: {path}")

