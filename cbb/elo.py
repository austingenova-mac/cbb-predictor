"""Elo ratings — the baseline every other model has to beat.

Each team has one number. After every game, the winner takes points from the loser;
upsets and blowouts move ratings more. Ratings are computed in date order, and the
rating stored for a game is the one *before* it was played, so there's no leakage.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def expected(diff: float) -> float:
    """Win probability for a team rated `diff` Elo points higher."""
    return 1.0 / (1.0 + 10 ** (-diff / 400))


def run_elo(games: pd.DataFrame, k: float = 25.0, hca: float = 95.0,
            carryover: float = 0.9, new_team: float = 1300.0,
            mean: float = 1500.0) -> tuple[pd.DataFrame, dict]:
    """Run Elo over games sorted by date.

    k          how fast ratings move
    hca        home-court advantage in Elo points (0 at neutral sites)
    carryover  share of last season's rating kept (rest regresses toward `mean`)
    new_team   starting rating for a team we've never seen; most new IDs in ESPN data
               are non-Division-I schools, so they start below average

    Returns (per-game DataFrame of pre-game ratings and probabilities, final ratings).
    """
    ratings: dict[int, float] = {}
    season_of: dict[int, int] = {}
    out = []

    for row in games.sort_values(["game_date", "game_id"]).itertuples(index=False):
        h, a, season = row.home_team_id, row.away_team_id, row.season
        for t in (h, a):
            if t not in ratings:
                ratings[t] = new_team
            elif season_of[t] != season:                  # new season: regress to mean
                ratings[t] = mean + carryover * (ratings[t] - mean)
            season_of[t] = season

        rh, ra = ratings[h], ratings[a]
        adv = 0.0 if row.neutral else hca
        p_home = expected(rh + adv - ra)
        out.append((row.game_id, rh, ra, p_home))

        # Margin-of-victory multiplier (FiveThirtyEight style): blowouts count more, but
        # damped when a heavy favourite wins big, which stops ratings from inflating.
        margin = row.margin
        winner_diff = (rh + adv - ra) if margin > 0 else (ra - rh - adv)
        mov_mult = math.log(abs(margin) + 1) * (2.2 / (winner_diff * 0.001 + 2.2))
        delta = k * mov_mult * ((1.0 if margin > 0 else 0.0) - p_home)
        ratings[h] = rh + delta
        ratings[a] = ra - delta

    df = pd.DataFrame(out, columns=["game_id", "home_elo", "away_elo", "elo_prob"])
    run_elo.last_season_of = season_of    # remembered for current_elo()
    return df, ratings


def current_elo(games: pd.DataFrame, season: int, carryover: float = 0.9,
                mean: float = 1500.0, **kwargs) -> dict:
    """Ratings to use for upcoming games: teams that haven't played yet this season get the
    usual between-season regression toward the mean."""
    _, ratings = run_elo(games, carryover=carryover, mean=mean, **kwargs)
    season_of = run_elo.last_season_of
    return {t: (r if season_of[t] == season else mean + carryover * (r - mean))
            for t, r in ratings.items()}


