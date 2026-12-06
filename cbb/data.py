"""Download and load men's college basketball data from the SportsDataverse.

ESPN data, published as Parquet files on GitHub by the sportsdataverse-data repo.
Season naming: season 2027 = the 2026-27 season (named after the year it ends).
"""
from __future__ import annotations

from pathlib import Path
import urllib.request

import pandas as pd

BASE_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

FILES = {
    "team_box": "espn_mens_college_basketball_team_boxscores/team_box_{season}.parquet",
    "schedule": "espn_mens_college_basketball_schedules/mbb_schedule_{season}.parquet",
}


def download(seasons, force: bool = False) -> None:
    """Download team box scores and schedules for the given seasons into data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for season in seasons:
        for kind, pattern in FILES.items():
            rel = pattern.format(season=season)
            dest = RAW_DIR / Path(rel).name
            if dest.exists() and not force:
                continue
            print(f"downloading {dest.name}")
            urllib.request.urlretrieve(f"{BASE_URL}/{rel}", dest)


def load_team_box(seasons) -> pd.DataFrame:
    """Team box scores: two rows per game (one per team)."""
    frames = [pd.read_parquet(RAW_DIR / f"team_box_{s}.parquet") for s in seasons]
    return pd.concat(frames, ignore_index=True)


def load_schedule(seasons) -> pd.DataFrame:
    """Schedule: one row per game, including games that haven't been played yet."""
    frames = [pd.read_parquet(RAW_DIR / f"mbb_schedule_{s}.parquet") for s in seasons]
    return pd.concat(frames, ignore_index=True)


# Box score columns we keep for each side of a game
STAT_COLS = [
    "team_score", "field_goals_made", "field_goals_attempted",
    "three_point_field_goals_made", "three_point_field_goals_attempted",
    "free_throws_made", "free_throws_attempted",
    "offensive_rebounds", "defensive_rebounds", "total_turnovers",
    "assists", "steals", "blocks", "fouls",
]


def load_games(seasons) -> pd.DataFrame:
    """One row per completed game, home vs. away, with box score stats for both sides.

    Columns are prefixed `home_` and `away_`. `neutral` is True for neutral-site games
    (most early-season tournaments and all of March Madness).
    """
    box = load_team_box(seasons)
    keep = ["game_id", "season", "season_type", "game_date", "team_id",
            "team_display_name"] + STAT_COLS

    home = box.loc[box.team_home_away == "home", keep]
    away = box.loc[box.team_home_away == "away", keep]
    home = home.rename(columns={c: f"home_{c}" for c in keep[4:]})
    away = away.rename(columns={c: f"away_{c}" for c in keep[4:]})
    away = away.drop(columns=["season", "season_type", "game_date"])
    games = home.merge(away, on="game_id", how="inner")

    sched = load_schedule(seasons)[["game_id", "neutral_site", "conference_competition"]]
    sched = sched.drop_duplicates("game_id")
    games = games.merge(sched, on="game_id", how="left")
    games = games.rename(columns={"neutral_site": "neutral",
                                  "conference_competition": "conf_game"})
    games["neutral"] = games["neutral"].fillna(False).astype(bool)
    games["conf_game"] = games["conf_game"].fillna(False).astype(bool)

    games = games.rename(columns={"home_team_score": "home_score",
                                  "away_team_score": "away_score"})
    games["game_date"] = pd.to_datetime(games["game_date"])
    games["margin"] = games["home_score"] - games["away_score"]
    games["home_win"] = (games["margin"] > 0).astype(int)

    # Drop bad rows: unplayed/forfeits (0-0) and duplicates
    games = games[(games.home_score + games.away_score) > 0]
    games = games.drop_duplicates("game_id")
    return games.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def load_upcoming(season: int) -> pd.DataFrame:
    """Scheduled games that haven't been played yet this season."""
    s = load_schedule([season])
    s = s[~s["status_type_completed"].astype(bool)]
    cols = ["game_id", "season", "game_date", "game_date_time", "neutral_site",
            "home_id", "home_display_name", "home_logo",
            "away_id", "away_display_name", "away_logo"]
    s = s[cols].rename(columns={"home_id": "home_team_id", "away_id": "away_team_id",
                                "neutral_site": "neutral"})
    s["game_date"] = pd.to_datetime(s["game_date"])
    return s.sort_values("game_date_time").reset_index(drop=True)
