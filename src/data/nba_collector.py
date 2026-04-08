"""NBA data collection using nba_api.

Pulls player stats, game logs, and advanced metrics for multiple seasons.
Saves raw data to data/raw/nba/ as parquet files.
"""

import logging
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import (
    LeagueDashPlayerStats,
    PlayerGameLog,
    LeagueDashPlayerBioStats,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw/nba")
PROCESSED_DIR = Path("data/processed/nba")
SEASONS = [
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
]
MIN_MINUTES = 500
REQUEST_DELAY = 0.8  # seconds between API calls to avoid rate limiting


def _api_call_with_retry(endpoint_cls, max_retries=3, **kwargs):
    """Call an nba_api endpoint with retry logic and rate limiting."""
    for attempt in range(max_retries):
        try:
            time.sleep(REQUEST_DELAY)
            result = endpoint_cls(**kwargs)
            return result.get_data_frames()[0]
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(REQUEST_DELAY * (attempt + 2))
            else:
                logger.error(f"All {max_retries} attempts failed for {endpoint_cls.__name__}")
                raise
    return pd.DataFrame()


def collect_player_stats(seasons: list[str] | None = None) -> pd.DataFrame:
    """Collect per-game player stats for all specified seasons."""
    seasons = seasons or SEASONS
    all_stats = []

    for season in seasons:
        logger.info(f"Collecting player stats for {season}")
        df = _api_call_with_retry(
            LeagueDashPlayerStats,
            season=season,
            per_mode_detailed="PerGame",
            season_type_all_star="Regular Season",
        )
        df["SEASON"] = season
        all_stats.append(df)

    combined = pd.concat(all_stats, ignore_index=True)
    combined = combined[combined["MIN"] * combined["GP"] >= MIN_MINUTES]
    logger.info(f"Collected {len(combined)} player-seasons (≥{MIN_MINUTES} total minutes)")
    return combined


def collect_advanced_stats(seasons: list[str] | None = None) -> pd.DataFrame:
    """Collect advanced stats (PER, TS%, USG%, etc.) for all specified seasons."""
    seasons = seasons or SEASONS
    all_stats = []

    for season in seasons:
        logger.info(f"Collecting advanced stats for {season}")
        df = _api_call_with_retry(
            LeagueDashPlayerStats,
            season=season,
            per_mode_detailed="PerGame",
            season_type_all_star="Regular Season",
            measure_type_detailed_defense="Advanced",
        )
        df["SEASON"] = season
        all_stats.append(df)

    combined = pd.concat(all_stats, ignore_index=True)
    logger.info(f"Collected {len(combined)} advanced stat rows")
    return combined


def collect_bio_stats(seasons: list[str] | None = None) -> pd.DataFrame:
    """Collect player bio stats (age, height, weight, experience)."""
    seasons = seasons or SEASONS
    all_stats = []

    for season in seasons:
        logger.info(f"Collecting bio stats for {season}")
        df = _api_call_with_retry(
            LeagueDashPlayerBioStats,
            season=season,
            season_type_all_star="Regular Season",
        )
        df["SEASON"] = season
        all_stats.append(df)

    combined = pd.concat(all_stats, ignore_index=True)
    logger.info(f"Collected {len(combined)} bio stat rows")
    return combined


def collect_game_logs(player_ids: list[int], seasons: list[str] | None = None) -> pd.DataFrame:
    """Collect individual game logs for specified players and seasons."""
    seasons = seasons or SEASONS
    all_logs = []

    for i, pid in enumerate(player_ids):
        for season in seasons:
            logger.info(
                f"Game logs: player {i + 1}/{len(player_ids)}, season {season}"
            )
            try:
                df = _api_call_with_retry(
                    PlayerGameLog,
                    player_id=pid,
                    season=season,
                    season_type_all_star="Regular Season",
                )
                if not df.empty:
                    df["SEASON"] = season
                    all_logs.append(df)
            except Exception as e:
                logger.warning(f"Skipping player {pid} season {season}: {e}")

    if not all_logs:
        return pd.DataFrame()

    combined = pd.concat(all_logs, ignore_index=True)
    logger.info(f"Collected {len(combined)} game log rows")
    return combined


def save_data(df: pd.DataFrame, name: str, directory: Path = RAW_DIR):
    """Save DataFrame as parquet file."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.parquet"
    df.to_parquet(path, index=False)
    logger.info(f"Saved {len(df)} rows to {path}")


def run_collection():
    """Run the full NBA data collection pipeline."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Player per-game stats
    player_stats = collect_player_stats()
    save_data(player_stats, "player_stats", RAW_DIR / "player_stats")

    # 2. Advanced stats
    advanced = collect_advanced_stats()
    save_data(advanced, "advanced_stats", RAW_DIR / "advanced")

    # 3. Bio stats
    bio = collect_bio_stats()
    save_data(bio, "bio_stats", RAW_DIR / "player_stats")

    # 4. Game logs for qualifying players
    qualifying_ids = player_stats["PLAYER_ID"].unique().tolist()
    logger.info(f"Collecting game logs for {len(qualifying_ids)} qualifying players")
    game_logs = collect_game_logs(qualifying_ids)
    save_data(game_logs, "game_logs", RAW_DIR / "game_logs")

    logger.info("NBA data collection complete!")
    return {
        "player_stats": player_stats,
        "advanced": advanced,
        "bio": bio,
        "game_logs": game_logs,
    }


if __name__ == "__main__":
    run_collection()
