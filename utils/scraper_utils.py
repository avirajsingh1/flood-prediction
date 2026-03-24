"""
Web scraping utilities for the Flood Prediction System.
Handles HTTP requests, retries, and common parsing operations.
"""

import logging
import time
from datetime import datetime
from typing import Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Request configuration
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
RETRY_DELAY = 2


def fetch_url_with_retry(
    url: str,
    method: str = "GET",
    params: Optional[dict] = None,
    timeout: int = REQUEST_TIMEOUT,
) -> Optional[requests.Response]:
    """
    Fetch URL with retry logic for network failures.
    Returns Response object or None on failure.
    """
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.request(
                method=method,
                url=url,
                params=params,
                headers=REQUEST_HEADERS,
                timeout=timeout,
            )
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            logger.warning(f"Attempt {attempt + 1}/{MAX_RETRIES} failed for {url}: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))
    logger.error(f"All retries failed for {url}")
    return None


def fetch_json(url: str) -> Optional[dict]:
    """Fetch URL and parse as JSON."""
    response = fetch_url_with_retry(url)
    if response is None:
        return None
    try:
        return response.json()
    except ValueError as e:
        logger.error(f"Invalid JSON from {url}: {e}")
        return None


def fetch_html(url: str) -> Optional[BeautifulSoup]:
    """Fetch URL and parse as HTML."""
    response = fetch_url_with_retry(url)
    if response is None:
        return None
    try:
        return BeautifulSoup(response.content, "html.parser")
    except Exception as e:
        logger.error(f"Failed to parse HTML from {url}: {e}")
        return None


def parse_date(date_str: str) -> Optional[datetime]:
    """
    Parse various date formats to datetime.
    Handles: YYYY-MM-DD, DD/MM/YYYY, DD-MM-YYYY, etc.
    """
    if pd.isna(date_str) or date_str == "":
        return None
    formats = [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%Y/%m/%d",
        "%d %b %Y",
        "%d %B %Y",
        "%Y%m%d",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(str(date_str).strip(), fmt)
        except ValueError:
            continue
    logger.warning(f"Could not parse date: {date_str}")
    return None
