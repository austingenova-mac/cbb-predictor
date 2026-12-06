"""Opponent-adjusted efficiency ratings (the idea behind KenPom), fit with ridge regression.

THE MODEL. For every team-game, the points a team scores per 100 possessions is roughly:

    off_eff  ≈  league_avg  +  OFFENSE[team]  +  DEFENSE[opponent]  +  HOME * home_flag

OFFENSE[team] = how many points per 100 possessions better than average this team scores
DEFENSE[opp]  = how many points per 100 possessions the opponent *allows* above average
                (negative = good defense)

Write every team-game as one row of a big matrix: a 1 in the team's offense column, a 1 in
the opponent's defense column, and +1/-1/0 in the home column. Then a single linear
regression solves for every team's ratings at once, so every team gets adjusted for its
schedule automatically.

WHY RIDGE? With ~360 teams and only a handful of games each in November, plain least
squares overfits wildly (a team that beat two weak opponents by 40 looks like a juggernaut).
Ridge adds a penalty `alpha * sum(coef**2)` that pulls every rating toward 0 (= average)
unless the data really supports it. That's regularization. Bigger alpha = more shrinkage.

LEAKAGE. Ratings are refit every week using only games before that week starts, and each
game is matched to the most recent fit *before* it was played.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import Ridge

NON_D1 = -1  # every non-Division-I opponent is pooled into one "team"


def d1_teams(schedule: pd.DataFrame, min_games: int = 15) -> pd.DataFrame:
    """Teams with a full schedule in a season are treated as Division I.

    Non-D1 schools show up 1-3 times a season (as cupcake opponents). Giving each one its
    own rating would be pure noise, so they all share a single NON_D1 rating instead.
    Uses the *schedule* (known before the season), so this isn't leakage.
    """
    long = pd.concat([
        schedule[["season", "game_id", "home_id"]].rename(columns={"home_id": "team_id"}),
        schedule[["season", "game_id", "away_id"]].rename(columns={"away_id": "team_id"}),
    ])
    counts = long.drop_duplicates().groupby(["season", "team_id"]).size()
    d1 = counts[counts >= min_games].reset_index()[["season", "team_id"]]
    return d1


def fit_ratings(tg: pd.DataFrame, alpha: float = 1.0,
                weights: np.ndarray | None = None) -> tuple[pd.DataFrame, float]:
    """Fit one set of ratings on the team-games in `tg`.

    `tg` needs columns team_key, opp_key (team IDs with non-D1 mapped to NON_D1),
    is_home (1 = home, 0 = neutral/away), off_eff.
    Returns (ratings table, home-court advantage in points per 100 possessions).
    """
    teams = pd.Index(sorted(set(tg.team_key) | set(tg.opp_key)))
    n, k = len(tg), len(teams)
    rows = np.arange(n)
    off_cols = teams.get_indexer(tg.team_key)
    def_cols = teams.get_indexer(tg.opp_key) + k

    # home column: +1 if this team is at home, -1 if the opponent is at home, 0 neutral
    opp_home = tg.groupby("game_id").is_home.transform("sum") - tg.is_home
    home = (tg.is_home - opp_home).to_numpy(dtype=float)

    X = sp.hstack([
        sp.csr_matrix((np.ones(n), (rows, off_cols)), shape=(n, k)),
        sp.csr_matrix((np.ones(n), (rows, def_cols - k)), shape=(n, k)),
        sp.csr_matrix(home.reshape(-1, 1)),
    ]).tocsr()

    model = Ridge(alpha=alpha, fit_intercept=True, solver="sparse_cg")
    model.fit(X, tg.off_eff.to_numpy(), sample_weight=weights)

    coef = model.coef_
    out = pd.DataFrame({
        "team_key": teams,
        "adj_o": model.intercept_ + coef[:k],            # points scored /100, vs average D
        "adj_d": model.intercept_ + coef[k:2 * k],       # points allowed /100 (lower = better)
    })
    out["adj_em"] = out.adj_o - out.adj_d                # efficiency margin
    return out, float(coef[-1])


def _keyed(tg: pd.DataFrame, d1: pd.DataFrame) -> pd.DataFrame:
    """Add team_key / opp_key, with non-D1 teams mapped to NON_D1."""
    d1_set = set(map(tuple, d1[["season", "team_id"]].to_numpy()))
    tg = tg.copy()
    is_d1 = [(s, t) in d1_set for s, t in zip(tg.season, tg.team_id)]
    opp_d1 = [(s, t) in d1_set for s, t in zip(tg.season, tg.opp_id)]
    tg["team_key"] = np.where(is_d1, tg.team_id, NON_D1)
    tg["opp_key"] = np.where(opp_d1, tg.opp_id, NON_D1)
    return tg


def _fit_as_of(cur, prev, rating_date, alpha, prior_weight, prior_halflife_games):
    """One ratings fit using this season's games before `rating_date` + faded last season."""
    past = cur[cur.game_date < rating_date]
    n_teams = max(past.team_key.nunique(), 1)
    avg_games = len(past) / n_teams
    # before any games this season, last season is all we have: give it full weight
    w_prev = 1.0 if len(past) == 0 else prior_weight * 0.5 ** (avg_games / prior_halflife_games)

    parts, weights = [past], [np.ones(len(past))]
    if len(prev) and w_prev > 0.01:
        parts.append(prev)
        weights.append(np.full(len(prev), w_prev))
    fit_df = pd.concat(parts, ignore_index=True)
    if len(fit_df) < 100:
        return None
    return fit_ratings(fit_df, alpha=alpha, weights=np.concatenate(weights))


def ratings_as_of(tg: pd.DataFrame, d1: pd.DataFrame, season: int, date,
                  alpha: float = 1.0, prior_weight: float = 0.6,
                  prior_halflife_games: float = 4.0) -> tuple[pd.DataFrame, float]:
    """Current ratings for live predictions: every game of `season` played before `date`."""
    tg = _keyed(tg[tg.season.isin([season, season - 1])], d1).dropna(subset=["off_eff"])
    r, hca = _fit_as_of(tg[tg.season == season], tg[tg.season == season - 1],
                        pd.Timestamp(date), alpha, prior_weight, prior_halflife_games)
    return r.rename(columns={"team_key": "team_id"}), hca


def rolling_ratings(tg: pd.DataFrame, d1: pd.DataFrame, alpha: float = 1.0,
                    prior_weight: float = 0.6, prior_halflife_games: float = 4.0,
                    freq: str = "W-MON") -> pd.DataFrame:
    """Refit ratings every week of every season, using only games before that week.

    Early-season fix: last season's games are included too, down-weighted. Their weight
    starts at `prior_weight` and halves every `prior_halflife_games` games the average
    team has played this season, so by mid-December the ratings are almost entirely
    this season's data. (Rosters change a lot year to year — hence the small weight.)

    Returns one row per (season, rating_date, team_id).
    """
    tg = _keyed(tg, d1)
    tg = tg.dropna(subset=["off_eff"])
    results = []
    seasons = sorted(tg.season.unique())

    for season in seasons:
        cur = tg[tg.season == season]
        prev = tg[tg.season == season - 1]
        # start a week before the first game so opening-week games get a (prior-only) rating
        start = cur.game_date.min() - pd.Timedelta(days=7)
        end = cur.game_date.max() + pd.Timedelta(days=7)
        for rating_date in pd.date_range(start, end, freq=freq):
            fit = _fit_as_of(cur, prev, rating_date, alpha, prior_weight, prior_halflife_games)
            if fit is None:
                continue
            r, hca = fit
            r["season"], r["rating_date"], r["hca"] = season, rating_date, hca
            results.append(r)

    out = pd.concat(results, ignore_index=True)
    return out.rename(columns={"team_key": "team_id"})


def attach_ratings(model_df: pd.DataFrame, ratings: pd.DataFrame, d1: pd.DataFrame) -> pd.DataFrame:
    """Give each game the most recent ratings fit *before* the game (merge_asof backward)."""
    df = model_df.copy()
    d1_set = set(map(tuple, d1[["season", "team_id"]].to_numpy()))
    r = ratings.sort_values("rating_date")[["season", "rating_date", "team_id",
                                             "adj_o", "adj_d", "adj_em"]].copy()
    r["team_id"] = r["team_id"].astype("int64")
    r["season"] = r["season"].astype("int64")
    for side in ("home", "away"):
        key = np.where([(s, t) in d1_set for s, t in zip(df.season, df[f"{side}_team_id"])],
                       df[f"{side}_team_id"], NON_D1)
        left = df[["game_id", "season", "game_date"]].assign(team_id=key.astype("int64"))
        left["season"] = left["season"].astype("int64")
        left["game_date"] = left["game_date"].astype(r["rating_date"].dtype)
        left = left.sort_values("game_date")
        m = pd.merge_asof(left, r, left_on="game_date", right_on="rating_date",
                          by=["season", "team_id"], direction="backward",
                          allow_exact_matches=True)   # rating_date uses games strictly before it
        m = m[["game_id", "adj_o", "adj_d", "adj_em"]].rename(
            columns={c: f"{side}_{c}" for c in ["adj_o", "adj_d", "adj_em"]})
        df = df.merge(m, on="game_id", how="left")

    # A team with no games yet AND no previous season (new to D1, or sat out the 2020-21
    # COVID season, like the Ivy League) has no rating for its first week. Use the median
    # D1 team that season until it has played.
    for c in ["adj_o", "adj_d", "adj_em"]:
        med = r[r.team_id != NON_D1].groupby("season")[c].median()
        for side in ("home", "away"):
            df[f"{side}_{c}"] = df[f"{side}_{c}"].fillna(df.season.map(med))
    for c in ["adj_o", "adj_d", "adj_em"]:
        df[f"diff_{c}"] = df[f"home_{c}"] - df[f"away_{c}"]
    return df
