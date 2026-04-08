"""Soccer data collection using StatsBomb open data.

Loads event-level data for all available free competitions
and aggregates to player-season level.
"""

import logging
from pathlib import Path

import pandas as pd
from statsbombpy import sb

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw/soccer")
PROCESSED_DIR = Path("data/processed/soccer")


def get_available_competitions() -> pd.DataFrame:
    """Get all available free competitions from StatsBomb."""
    comps = sb.competitions()
    logger.info(f"Found {len(comps)} competition-seasons available")
    return comps


def collect_matches(competition_id: int, season_id: int) -> pd.DataFrame:
    """Collect all matches for a competition-season."""
    try:
        matches = sb.matches(competition_id=competition_id, season_id=season_id)
        logger.info(f"  Found {len(matches)} matches")
        return matches
    except Exception as e:
        logger.warning(f"  Failed to load matches: {e}")
        return pd.DataFrame()


def collect_events(match_id: int) -> pd.DataFrame:
    """Collect all events for a single match."""
    try:
        events = sb.events(match_id=match_id)
        return events
    except Exception as e:
        logger.warning(f"  Failed to load events for match {match_id}: {e}")
        return pd.DataFrame()


def collect_lineups(match_id: int) -> dict:
    """Collect lineup data for a single match."""
    try:
        lineups = sb.lineups(match_id=match_id)
        return lineups
    except Exception as e:
        logger.warning(f"  Failed to load lineups for match {match_id}: {e}")
        return {}


def aggregate_player_stats(events: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Aggregate event-level data to player-season level stats."""
    if events.empty:
        return pd.DataFrame()

    # Filter to on-ball events with a player
    player_events = events.dropna(subset=["player"])

    # Shots
    shots = player_events[player_events["type"] == "Shot"]
    shot_stats = shots.groupby("player").agg(
        shots=("type", "count"),
        goals=("shot_outcome", lambda x: (x == "Goal").sum()),
        xg=("shot_statsbomb_xg", "sum"),
    ).reset_index()

    # Passes
    passes = player_events[player_events["type"] == "Pass"]
    pass_stats = passes.groupby("player").agg(
        passes=("type", "count"),
        pass_completions=("pass_outcome", lambda x: x.isna().sum()),  # NaN = complete
        assists=("pass_goal_assist", lambda x: x.sum() if x.dtype == bool else 0),
        key_passes=("pass_shot_assist", lambda x: x.sum() if x.dtype == bool else 0),
    ).reset_index()

    # Carries
    carries = player_events[player_events["type"] == "Carry"]
    carry_stats = carries.groupby("player").agg(
        carries=("type", "count"),
    ).reset_index()

    # Defensive actions
    defensive_types = ["Pressure", "Tackle", "Interception", "Block"]
    defensive = player_events[player_events["type"].isin(defensive_types)]
    def_stats = defensive.groupby(["player", "type"]).size().unstack(fill_value=0).reset_index()
    for col in defensive_types:
        if col not in def_stats.columns:
            def_stats[col] = 0
    def_stats.columns = [c.lower().replace(" ", "_") for c in def_stats.columns]

    # Minutes (approximate from event timestamps)
    minutes_df = player_events.groupby("player").agg(
        matches_with_events=("match_id", "nunique"),
    ).reset_index()

    # Merge all stats
    stats = minutes_df
    for df in [shot_stats, pass_stats, carry_stats, def_stats]:
        if not df.empty:
            stats = stats.merge(df, on="player", how="left")

    stats = stats.fillna(0)
    return stats


def run_collection():
    """Run the full soccer data collection pipeline."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Get competitions
    comps = get_available_competitions()
    save_parquet(comps, RAW_DIR / "competitions" / "competitions.parquet")

    all_matches = []
    all_events = []
    all_player_stats = []

    for _, comp in comps.iterrows():
        comp_id = comp["competition_id"]
        season_id = comp["season_id"]
        comp_name = comp.get("competition_name", comp_id)
        season_name = comp.get("season_name", season_id)

        logger.info(f"Processing {comp_name} {season_name}")

        # Matches
        matches = collect_matches(comp_id, season_id)
        if matches.empty:
            continue
        matches["competition_id"] = comp_id
        matches["season_id"] = season_id
        all_matches.append(matches)

        # Events for each match
        comp_events = []
        for match_id in matches["match_id"].unique():
            events = collect_events(match_id)
            if not events.empty:
                events["competition_id"] = comp_id
                events["season_id"] = season_id
                comp_events.append(events)

        if comp_events:
            season_events = pd.concat(comp_events, ignore_index=True)
            all_events.append(season_events)

            # Aggregate to player-season
            player_stats = aggregate_player_stats(season_events, matches)
            if not player_stats.empty:
                player_stats["competition_id"] = comp_id
                player_stats["season_id"] = season_id
                player_stats["competition_name"] = comp_name
                player_stats["season_name"] = season_name
                all_player_stats.append(player_stats)

    # Save matches
    if all_matches:
        matches_df = pd.concat(all_matches, ignore_index=True)
        save_parquet(matches_df, RAW_DIR / "matches" / "all_matches.parquet")
        logger.info(f"Saved {len(matches_df)} total matches")

    # Save aggregated player stats
    if all_player_stats:
        player_df = pd.concat(all_player_stats, ignore_index=True)
        save_parquet(player_df, PROCESSED_DIR / "player_seasons.parquet")
        logger.info(f"Saved {len(player_df)} player-season rows")

    logger.info("Soccer data collection complete!")


def save_parquet(df: pd.DataFrame, path: Path):
    """Save DataFrame as parquet file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info(f"Saved {len(df)} rows to {path}")


if __name__ == "__main__":
    run_collection()
