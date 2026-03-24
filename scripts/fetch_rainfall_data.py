"""
Fetch rainfall data from India Meteorological Department (IMD).
Source: https://mausam.imd.gov.in

Attempts to download/scrape real data; falls back to sample data on failure.
"""

import logging
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.data_utils import ensure_data_dir, save_dataset, load_cached_dataset, generate_sample_rainfall_data
from utils.scraper_utils import fetch_url_with_retry, fetch_html

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# IMD data sources
IMD_RAINFALL_URL = "https://mausam.imd.gov.in/imd_latest/contents/rainfall_time_series.php"
IMD_GRID_DATA_BASE = "https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html"


def scrape_imd_rainfall() -> pd.DataFrame | None:
    """
    Attempt to scrape rainfall data from IMD website.
    Returns DataFrame with columns: date, state, rainfall
    """
    soup = fetch_html(IMD_RAINFALL_URL)
    if soup is None:
        return None

    records = []
    try:
        # Look for tables containing rainfall data
        tables = soup.find_all("table")
        for table in tables:
            rows = table.find_all("tr")
            for row in rows[1:]:  # Skip header
                cells = row.find_all(["td", "th"])
                if len(cells) >= 3:
                    try:
                        date_val = cells[0].get_text(strip=True)
                        location = cells[1].get_text(strip=True) if len(cells) > 1 else "All India"
                        rainfall_val = cells[2].get_text(strip=True).replace(",", "")
                        rainfall = float(rainfall_val) if rainfall_val and rainfall_val != "-" else None
                        if date_val and rainfall is not None:
                            records.append({
                                "date": date_val,
                                "state": location,
                                "rainfall": rainfall,
                            })
                    except (ValueError, IndexError):
                        continue
        if records:
            return pd.DataFrame(records)
    except Exception as e:
        logger.warning(f"IMD scraping failed: {e}")
    return None


def fetch_rainfall_data() -> pd.DataFrame:
    """
    Main entry point: fetch rainfall data.
    Tries real sources first, then cached, then sample data.
    """
    logger.info("Fetching rainfall data...")

    # Try scraping IMD
    df = scrape_imd_rainfall()
    if df is not None and len(df) > 0:
        logger.info(f"Successfully scraped {len(df)} rainfall records from IMD")
        ensure_data_dir()
        save_dataset(df, "rainfall_data.csv")
        return df

    # Try cached data
    df = load_cached_dataset("rainfall_data.csv")
    if df is not None and len(df) > 0:
        logger.info("Using cached rainfall data")
        return df

    # Fallback to sample data
    logger.warning("Using sample rainfall data (real data unavailable)")
    df = generate_sample_rainfall_data()
    save_dataset(df, "rainfall_data.csv")
    return df


if __name__ == "__main__":
    df = fetch_rainfall_data()
    print(f"Rainfall data: {len(df)} rows")
    print(df.head(10))
