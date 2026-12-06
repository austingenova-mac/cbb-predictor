"""Feature engineering: possessions, efficiency, four factors, and pre-game averages.

THE RULE THAT MATTERS MOST: every feature for a game must be computed using only
games played *before* that game. Otherwise the model "sees the future" in training,
looks amazing, and then falls apart on real upcoming games. That's data leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Per-game stats we turn into season-to-date averages
RATE_STATS = ["off_eff", "def_eff", "tempo", "efg", "tov_rate", "orb_rate", "ft_rate",
              "opp_efg", "opp_tov_rate", "opp_orb_rate", "opp_ft_rate"]


def possessions(fga, orb, tov, fta):
    """Standard possession estimate (the one KenPom uses)."""
    return fga - orb + tov + 0.475 * fta


def team_game_table(games: pd.DataFrame) -> pd.DataFrame:
    """Reshape games (one row per game) into team-games (two rows per game, one per team).

    Each row has the team's own stats, its opponent's stats, and per-game rates.
    """
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        t = pd.DataFrame({
            "game_id": games.game_id,
            "season": games.season,
            "game_date": games.game_date,
            "team_id": games[f"{side}_team_id"],
            "opp_id": games[f"{opp}_team_id"],
            "is_home": int(side == "home") * (~games.neutral).astype(int),
            "pts": games[f"{side}_score"],
            "opp_pts": games[f"{opp}_score"],
        })
        for prefix, s in (("", side), ("opp_", opp)):
            t[f"{prefix}fgm"] = games[f"{s}_field_goals_made"]
            t[f"{prefix}fga"] = games[f"{s}_field_goals_attempted"]
            t[f"{prefix}fg3m"] = games[f"{s}_three_point_field_goals_made"]
            t[f"{prefix}fta"] = games[f"{s}_free_throws_attempted"]
            t[f"{prefix}ftm"] = games[f"{s}_free_throws_made"]
            t[f"{prefix}orb"] = games[f"{s}_offensive_rebounds"]
            t[f"{prefix}drb"] = games[f"{s}_defensive_rebounds"]
            t[f"{prefix}tov"] = games[f"{s}_total_turnovers"]
        rows.append(t)
    tg = pd.concat(rows, ignore_index=True)

    # Possessions: average both teams' estimates (they should be nearly equal)
    poss = (possessions(tg.fga, tg.orb, tg.tov, tg.fta)
            + possessions(tg.opp_fga, tg.opp_orb, tg.opp_tov, tg.opp_fta)) / 2
    tg["poss"] = poss.clip(lower=40)
    tg["tempo"] = tg["poss"]                           # (40-min games; OT inflates slightly)
    tg["off_eff"] = 100 * tg.pts / tg.poss               # points per 100 possessions
    tg["def_eff"] = 100 * tg.opp_pts / tg.poss

    # Dean Oliver's "four factors" — offense and the same for the defense
    def ff(pfx, other):
        efg = (tg[f"{pfx}fgm"] + 0.5 * tg[f"{pfx}fg3m"]) / tg[f"{pfx}fga"]
        tov = tg[f"{pfx}tov"] / tg.poss
        orb = tg[f"{pfx}orb"] / (tg[f"{pfx}orb"] + tg[f"{other}drb"])
        ftr = tg[f"{pfx}ftm"] / tg[f"{pfx}fga"]
        return efg, tov, orb, ftr

    tg["efg"], tg["tov_rate"], tg["orb_rate"], tg["ft_rate"] = ff("", "opp_")
    tg["opp_efg"], tg["opp_tov_rate"], tg["opp_orb_rate"], tg["opp_ft_rate"] = ff("opp_", "")
    tg = tg.replace([np.inf, -np.inf], np.nan)
    return tg.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def pregame_averages(tg: pd.DataFrame, prior_weight: float = 5.0) -> pd.DataFrame:
    """Season-to-date averages of each stat, using ONLY games before the current one.

    Early in the season a team has played 2-3 games, so its averages are noisy. We blend
    with the league average as if we'd seen `prior_weight` average games already
    ("shrinkage"). Later, a better prior would be last season's numbers — a good TODO.
    """
    tg = tg.sort_values(["team_id", "game_date", "game_id"]).copy()
    league = tg.groupby("season")[RATE_STATS].transform("mean")
    tg[RATE_STATS] = tg[RATE_STATS].fillna(league)       # rare bad box scores
    g = tg.groupby(["team_id", "season"], sort=False)

    tg["games_played"] = g.cumcount()       # number of games BEFORE this one
    out = tg[["game_id", "team_id", "season", "games_played"]].copy()
    for col in RATE_STATS:
        # cumulative sum, minus the current game (= shift) -> only past games
        past_sum = g[col].cumsum() - tg[col].fillna(0)
        n = tg["games_played"]
        out[f"pre_{col}"] = (past_sum + prior_weight * league[col]) / (n + prior_weight)
    out["pre_net_eff"] = out.pre_off_eff - out.pre_def_eff
    return out


def build_model_table(games: pd.DataFrame, elo_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per game with home-minus-away feature differences + the target."""
    tg = team_game_table(games)
    pre = pregame_averages(tg)
    feats = [c for c in pre.columns if c.startswith("pre_")] + ["games_played"]

    h = pre[["game_id", "team_id"] + feats].rename(columns={c: f"home_{c}" for c in feats}
                                                  | {"team_id": "home_team_id"})
    a = pre[["game_id", "team_id"] + feats].rename(columns={c: f"away_{c}" for c in feats}
                                                  | {"team_id": "away_team_id"})
    df = games[["game_id", "season", "season_type", "game_date", "home_team_id",
                "away_team_id", "home_team_display_name", "away_team_display_name",
                "neutral", "conf_game", "margin", "home_win"]]
    df = df.merge(h, on=["game_id", "home_team_id"]).merge(a, on=["game_id", "away_team_id"])

    for c in feats:
        df[f"diff_{c}"] = df[f"home_{c}"] - df[f"away_{c}"]
    df["home_court"] = (~df.neutral).astype(int)

    if elo_df is not None:
        df = df.merge(elo_df[["game_id", "home_elo", "away_elo", "elo_prob"]], on="game_id")
        df["diff_elo"] = df.home_elo - df.away_elo
    return df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
