"""
Streamlit dashboard for real-time flood monitoring.

Uses:
- merged_flood_dataset.csv for historical data
- models.predict_flood.predict_for_latest for latest flood probabilities
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
import streamlit as st

try:
    import plotly.express as px

    USE_PLOTLY = True
except Exception:  # pragma: no cover - optional dependency
    import matplotlib.pyplot as plt

    USE_PLOTLY = False

import sys

# Ensure project root on path so we can import utils/models
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.predict_flood import predict_for_latest  # type: ignore  # noqa: E402
from utils.data_utils import load_cached_dataset  # type: ignore  # noqa: E402


# ---------------------------------------------------------------------------
# Data loading and transformation helpers
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_merged_data() -> pd.DataFrame:
    """Load and standardize merged flood dataset."""
    df = load_cached_dataset("merged_flood_dataset.csv")
    if df is None or len(df) == 0:
        return pd.DataFrame()

    # Standardize column names to lower-case snake-ish
    col_map = {c: c.lower() for c in df.columns}
    df = df.rename(columns=col_map)

    # Expected canonical columns
    rename_map = {
        "date": "date",
        "state": "state",
        "district": "district",
        "rainfall": "rainfall",
        "river_level": "river_level",
        "river_water_level": "river_level",
        "flood": "flood",
        "flood_event": "flood",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

    # Ensure numeric types
    for col in ("rainfall", "river_level"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "flood" in df.columns:
        df["flood"] = df["flood"].fillna(0).astype(int)

    return df


@st.cache_data(show_spinner=False)
def load_latest_predictions(model_type: str = "random_forest") -> pd.DataFrame:
    """Load latest flood predictions as DataFrame keyed by state."""
    try:
        result = predict_for_latest(model_type=model_type)
    except Exception:
        return pd.DataFrame()

    preds = result.get("predictions", [])
    if not preds:
        return pd.DataFrame()
    df = pd.DataFrame(preds)
    # Standardize column names
    df = df.rename(columns={"state": "state", "flood_probability": "flood_probability"})
    return df


def classify_risk(prob: float) -> Tuple[str, str]:
    """Map probability to (risk_label, color)."""
    if prob < 0.3:
        return "LOW RISK", "green"
    if prob < 0.6:
        return "MODERATE RISK", "orange"
    return "HIGH RISK", "red"


def get_location_options(df: pd.DataFrame) -> pd.Series:
    """Return sorted list of locations (state or district)."""
    if "district" in df.columns and df["district"].notna().any():
        return df["district"].dropna().sort_values().unique()
    if "state" in df.columns:
        return df["state"].dropna().sort_values().unique()
    return pd.Series([], dtype=str)


def filter_by_location(df: pd.DataFrame, location: str | None) -> pd.DataFrame:
    """Filter dataframe for the selected state/district."""
    if df.empty or location is None:
        return df
    if "district" in df.columns and location in df["district"].values:
        return df[df["district"] == location]
    if "state" in df.columns and location in df["state"].values:
        return df[df["state"] == location]
    return df


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def render_line_chart(df: pd.DataFrame, y_col: str, title: str):
    """Render a time-series line chart for the given column."""
    if df.empty or "date" not in df.columns or y_col not in df.columns:
        st.info(f"No data available for {title}.")
        return

    df_plot = df.sort_values("date")

    if USE_PLOTLY:
        fig = px.line(df_plot, x="date", y=y_col, title=None)
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=300)
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(df_plot["date"], df_plot[y_col], marker="o", linewidth=1)
        ax.set_xlabel("Date")
        ax.set_ylabel(y_col.replace("_", " ").title())
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)


def render_historical_flood_trend(df: pd.DataFrame):
    """Show flood occurrences by month."""
    if df.empty or "date" not in df.columns or "flood" not in df.columns:
        st.info("No historical flood information available.")
        return

    df = df.copy()
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby("month")["flood"].sum().reset_index()
    monthly = monthly.sort_values("month")

    if USE_PLOTLY:
        fig = px.bar(monthly, x="month", y="flood", labels={"flood": "Flood Events"})
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=300)
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(monthly["month"], monthly["flood"])
        ax.set_xlabel("Month")
        ax.set_ylabel("Flood Events")
        ax.grid(True, axis="y", alpha=0.3)
        st.pyplot(fig)


# ---------------------------------------------------------------------------
# Streamlit layout
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="Real-Time Flood Monitoring System",
        layout="wide",
    )

    st.title("Real-Time Flood Monitoring System")

    df = load_merged_data()
    preds_df = load_latest_predictions(model_type="random_forest")

    if df.empty:
        st.error(
            "Merged dataset is not available. "
            "Please run the data pipeline to generate `merged_flood_dataset.csv`."
        )
        return

    # Location selector
    col_left, col_right = st.columns([2, 1])
    with col_left:
        locations = get_location_options(df)
        selected_location = None
        if len(locations) > 0:
            selected_location = st.selectbox(
                "Select Location (State or District)",
                options=list(locations),
                index=0,
            )
        else:
            st.info("No location information available.")

    with col_right:
        st.write("Latest prediction model: **Random Forest**")

    filtered = filter_by_location(df, selected_location)

    # Compute latest snapshot for KPIs
    latest_date = df["date"].max()
    latest_rows = filtered[filtered["date"] == latest_date] if not filtered.empty else df[df["date"] == latest_date]
    latest_row = latest_rows.iloc[0] if not latest_rows.empty else None

    # Join predictions by state for risk indicator
    risk_label = "N/A"
    risk_color = "gray"
    risk_prob = None
    if not preds_df.empty:
        if selected_location and "district" in df.columns and selected_location in df["district"].values:
            # Fallback: use state-level prediction if available
            state_val = latest_row["state"] if latest_row is not None and "state" in latest_row else None
        else:
            state_val = (
                latest_row["state"]
                if latest_row is not None and "state" in latest_row
                else (selected_location if selected_location in preds_df["state"].values else None)
            )
        if state_val is not None and state_val in preds_df["state"].values:
            prob = float(preds_df.loc[preds_df["state"] == state_val, "flood_probability"].iloc[0])
            risk_prob = prob
            risk_label, risk_color = classify_risk(prob)

    # Top metrics section
    st.markdown("---")
    st.subheader("Latest Conditions")
    m1, m2, m3 = st.columns(3)
    with m1:
        rainfall_val = latest_row["rainfall"] if latest_row is not None and "rainfall" in latest_row else None
        st.metric(
            label="Rainfall (mm)",
            value=f"{rainfall_val:.2f}" if rainfall_val is not None else "N/A",
        )
    with m2:
        river_val = latest_row["river_level"] if latest_row is not None and "river_level" in latest_row else None
        st.metric(
            label="River Water Level (m)",
            value=f"{river_val:.2f}" if river_val is not None else "N/A",
        )
    with m3:
        if risk_prob is not None:
            st.metric(
                label="Flood Probability",
                value=f"{risk_prob:.1%}",
            )
        else:
            st.metric(label="Flood Probability", value="N/A")

    # Main charts: rainfall and river level
    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Rainfall Trend")
        render_line_chart(filtered if not filtered.empty else df, "rainfall", "Rainfall Trend")
    with c2:
        st.subheader("River Water Level")
        render_line_chart(filtered if not filtered.empty else df, "river_level", "River Level Trend")

    # Flood risk indicator and historical trends
    st.markdown("---")
    c3, c4 = st.columns([1, 2])
    with c3:
        st.subheader("Flood Risk")
        if risk_prob is not None:
            st.markdown(
                f"<div style='padding:1rem;border-radius:0.5rem;"
                f"background-color:{risk_color};color:white;font-weight:bold;"
                f"text-align:center;font-size:1.2rem;'>"
                f"{risk_label}<br/><span style='font-size:0.9rem;'>Probability: {risk_prob:.1%}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Flood risk prediction is not available for the selected location.")

    with c4:
        st.subheader("Historical Flood Trends")
        render_historical_flood_trend(filtered if not filtered.empty else df)

    # Data table
    st.markdown("---")
    st.subheader("Latest Dataset Snapshot")
    latest_slice = (
        filtered[filtered["date"] == latest_date]
        if not filtered.empty
        else df[df["date"] == latest_date]
    )
    if latest_slice.empty:
        latest_slice = df.sort_values("date", ascending=False).head(100)
    st.dataframe(latest_slice.sort_values("date", ascending=False).reset_index(drop=True))


if __name__ == "__main__":
    main()

