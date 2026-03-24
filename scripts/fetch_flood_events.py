"""
Fetch historical flood events from IFI-Impacts Flood Dataset.
Source: Zenodo - https://zenodo.org/records/16994648

Downloads CSV files from Zenodo; falls back to sample data on failure.
"""

import io
import logging
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.data_utils import ensure_data_dir, save_dataset, load_cached_dataset, generate_sample_flood_events
from utils.scraper_utils import fetch_url_with_retry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# IFI-Impacts dataset on Zenodo
ZENODO_RECORD_ID = "16994648"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"


def download_zenodo_dataset() -> pd.DataFrame | None:
    """
    Download IFI-Impacts flood dataset from Zenodo using their API.
    Returns DataFrame with flood event data.
    """
    # Get record metadata
    response = fetch_url_with_retry(ZENODO_API_URL)
    if response is None:
        return None

    try:
        metadata = response.json()
        files = metadata.get("files", [])

        for file_info in files:
            # Zenodo API: files have "links" with "download", "content", or "self"
            links = file_info.get("links", {})
            download_url = links.get("download", links.get("content", links.get("self", "")))
            filename = file_info.get("key", file_info.get("filename", ""))

            # Prefer CSV files
            if not str(filename).lower().endswith(".csv"):
                continue

            logger.info(f"Downloading {filename} from Zenodo...")
            file_response = fetch_url_with_retry(download_url)
            if file_response is None:
                continue

            df = pd.read_csv(io.BytesIO(file_response.content))
            if len(df) > 0:
                return df
    except Exception as e:
        logger.error(f"Zenodo download failed: {e}")
    return None


def normalize_flood_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize flood events DataFrame to standard schema.
    Expected columns: date, state, flood_event, severity (optional)
    """
    # Map common column names
    column_mapping = {
        "Date": "date",
        "date": "date",
        "State": "state",
        "state": "state",
        "State_Name": "state",
        "District": "district",
        "district": "district",
        "Flood": "flood_event",
        "flood_event": "flood_event",
        "flood": "flood_event",
        "Severity": "severity",
        "severity": "severity",
        "Damage": "severity",
        "Fatalities": "fatalities",
    }
    df = df.rename(columns={c: column_mapping[c] for c in df.columns if c in column_mapping})

    # Ensure flood_event column
    if "flood_event" not in df.columns:
        if "flood" in df.columns:
            df["flood_event"] = (df["flood"] > 0).astype(int)
        else:
            df["flood_event"] = 1  # Assume all records are flood events

    # Ensure date and state
    if "state" not in df.columns and "district" in df.columns:
        df["state"] = df["district"]
    if "date" not in df.columns:
        for col in ["Date", "year", "Year"]:
            if col in df.columns:
                df["date"] = df[col].astype(str)
                break

    return df


def fetch_flood_events() -> pd.DataFrame:
    """
    Main entry point: fetch historical flood events.
    Tries Zenodo first, then cached, then sample data.
    """
    logger.info("Fetching flood event data...")

    # Try Zenodo download
    df = download_zenodo_dataset()
    if df is not None and len(df) > 0:
        df = normalize_flood_events(df)
        logger.info(f"Successfully downloaded {len(df)} flood event records from Zenodo")
        ensure_data_dir()
        save_dataset(df, "flood_events.csv")
        return df

    # Try cached data
    df = load_cached_dataset("flood_events.csv")
    if df is not None and len(df) > 0:
        logger.info("Using cached flood event data")
        return df

    # Fallback to sample data
    logger.warning("Using sample flood event data (real data unavailable)")
    df = generate_sample_flood_events()
    save_dataset(df, "flood_events.csv")
    return df


if __name__ == "__main__":
    df = fetch_flood_events()
    print(f"Flood events: {len(df)} rows")
    print(df.head(10))
