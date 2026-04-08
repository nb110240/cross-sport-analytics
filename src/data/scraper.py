"""Web scraping for Basketball Reference and FBref.

Supplements API data with advanced metrics not available through nba_api.
"""

import logging
import time
from io import StringIO

import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

BBREF_BASE = "https://www.basketball-reference.com"
FBREF_BASE = "https://fbref.com"
REQUEST_DELAY = 3.0  # Be respectful to these sites
HEADERS = {
    "User-Agent": "Mozilla/5.0 (sports-analytics-research)"
}


def _fetch_page(url: str) -> BeautifulSoup | None:
    """Fetch a page with rate limiting and error handling."""
    time.sleep(REQUEST_DELAY)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        return BeautifulSoup(resp.content, "lxml")
    except requests.RequestException as e:
        logger.warning(f"Failed to fetch {url}: {e}")
        return None


def scrape_bbref_advanced(season: int) -> pd.DataFrame:
    """Scrape advanced stats from Basketball Reference for a season.

    Args:
        season: End year of season (e.g., 2024 for 2023-24 season).

    Returns:
        DataFrame with PER, TS%, BPM, VORP, Win Shares, etc.
    """
    url = f"{BBREF_BASE}/leagues/NBA_{season}_advanced.html"
    soup = _fetch_page(url)
    if soup is None:
        return pd.DataFrame()

    table = soup.find("table", {"id": "advanced_stats"})
    if table is None:
        logger.warning(f"No advanced stats table found for {season}")
        return pd.DataFrame()

    df = pd.read_html(StringIO(str(table)))[0]
    # Remove header rows that appear within the table
    df = df[df["Player"] != "Player"]
    df["Season"] = f"{season - 1}-{str(season)[2:]}"
    logger.info(f"Scraped {len(df)} rows from BBRef advanced stats {season}")
    return df


def scrape_fbref_stats(league: str = "Big5", season: str = "2023-2024") -> pd.DataFrame:
    """Scrape player stats from FBref.

    Args:
        league: League identifier (Big5, Premier-League, etc.)
        season: Season string (e.g., "2023-2024")

    Returns:
        DataFrame with per-90 stats.
    """
    url = f"{FBREF_BASE}/en/comps/{league}/{season}/stats/{season}-{league}-Stats"
    soup = _fetch_page(url)
    if soup is None:
        return pd.DataFrame()

    table = soup.find("table", {"id": "stats_standard"})
    if table is None:
        logger.warning(f"No stats table found for {league} {season}")
        return pd.DataFrame()

    df = pd.read_html(StringIO(str(table)))[0]
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(col).strip("_") for col in df.columns]

    df = df[df.iloc[:, 0] != df.columns[0]]  # Remove repeated headers
    df["season"] = season
    logger.info(f"Scraped {len(df)} rows from FBref {league} {season}")
    return df
