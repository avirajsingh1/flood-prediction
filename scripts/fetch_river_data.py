"""
Fetch river water level data from Central Water Commission (CWC).
Source: https://cwc.gov.in

Attempts to download/scrape real data; falls back to sample data on failure.
"""

import logging
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.data_utils import ensure_data_dir, save_dataset, load_cached_dataset, generate_sample_river_level_data
from utils.scraper_utils import fetch_html, fetch_url_with_retry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# CWC data sources
CWC_RESERVOIR_URL = "https://cwc.gov.in/en/reservoir-level-storage-bulletin"
DATA_GOV_CWC = "https://api.data.gov.in/resource/"


def scrape_cwc_river_levels() -> pd.DataFrame | None:
    """
    Attempt to scrape river/reservoir level data from CWC.
    Returns DataFrame with columns: date, state, river_water_level
    """
    soup = fetch_html(CWC_RESERVOIR_URL)
    if soup is None:
        return None

    records = []
    try:
        tables = soup.find_all("table")
        for table in tables:
            rows = table.find_all("tr")
            for row in rows[1:]:
                cells = row.find_all(["td", "th"])
                if len(cells) >= 3:
                    try:
                        date_val = cells[0].get_text(strip=True)
                        location = cells[1].get_text(strip=True) if len(cells) > 1 else "Unknown"
                        level_val = cells[2].get_text(strip=True).replace(",", "")
                        level = float(level_val) if level_val and level_val != "-" else None
                        if date_val and level is not None:
                            records.append({
                                "date": date_val,
                                "state": location,
                                "river_water_level": level,
                            })
                    except (ValueError, IndexError):
                        continue
        if records:
            return pd.DataFrame(records)
    except Exception as e:
        logger.warning(f"CWC scraping failed: {e}")
    return None


def fetch_river_data() -> pd.DataFrame:
    """
    Main entry point: fetch river water level data.
    Tries real sources first, then cached, then sample data.
    """
    logger.info("Fetching river water level data...")

    # Try scraping CWC
    df = scrape_cwc_river_levels()
    if df is not None and len(df) > 0:
        logger.info(f"Successfully scraped {len(df)} river level records from CWC")
        ensure_data_dir()
        save_dataset(df, "river_level_data.csv")
        return df

    # Try cached data
    df = load_cached_dataset("river_level_data.csv")
    if df is not None and len(df) > 0:
        logger.info("Using cached river level data")
        return df

    # Fallback to sample data
    logger.warning("Using sample river level data (real data unavailable)")
    df = generate_sample_river_level_data()
    save_dataset(df, "river_level_data.csv")
    return df


if __name__ == "__main__":
    df = fetch_river_data()
    print(f"River level data: {len(df)} rows")
    print(df.head(10))
