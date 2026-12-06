"""The final model: build the full feature table and fit win-probability + spread models.

Final features (chosen in notebooks 01-02):
    diff_adj_em  opponent-adjusted efficiency margin, home minus away (ridge ratings)
    diff_elo     Elo rating difference
    home_court   1 for a true home game, 0 at a neutral site

Adding the four factors and gradient boosting improved test log loss by only ~0.002, so the
final model stays simple, fast and easy to explain.
"""
from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cbb import data, elo, features, ratings

FEATURES = ["diff_adj_em", "diff_elo", "home_court"]
ALPHA = 1.0  # ridge strength for the adjusted ratings (tuned on 2020-2023, notebook 02)


def build_history(seasons):
    """Everything needed to train: games, schedule, D1 list, team-games, and the model table
    (one row per completed game with leakage-safe pre-game features)."""
    games = data.load_games(seasons)
    schedule = data.load_schedule(seasons)
    d1 = ratings.d1_teams(schedule)
    tg = features.team_game_table(games)
    elo_games, _ = elo.run_elo(games)
    df = features.build_model_table(games, elo_games)
    rolling = ratings.rolling_ratings(tg, d1, alpha=ALPHA)
    df = ratings.attach_ratings(df, rolling, d1)
    return {"games": games, "schedule": schedule, "d1": d1, "tg": tg, "df": df}


def fit(df: pd.DataFrame) -> dict:
    """Win probability (logistic regression) and predicted margin (linear regression)."""
    win = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    win.fit(df[FEATURES], df.home_win)
    margin = LinearRegression().fit(df[FEATURES], df.margin)
    return {"win": win, "margin": margin}


def predict(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "home_win_prob": models["win"].predict_proba(X[FEATURES])[:, 1],
        "home_margin": models["margin"].predict(X[FEATURES]),
    }, index=X.index)
