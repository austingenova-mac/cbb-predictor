"""Daily update: refresh data, retrain, predict upcoming games, write the dashboard's JSON.

Usage:  python scripts/update.py            (run from the repo root)
Output: site/data/predictions.json          (everything the dashboard shows)
        data/predictions_log.csv            (every prediction made before tip-off, kept forever)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cbb import data, elo, evaluate, model, ratings  # noqa: E402

ET = ZoneInfo("America/New_York")
NOW = datetime.now(ET)
TODAY = pd.Timestamp(NOW.date())
CURRENT = NOW.year + 1 if NOW.month >= 8 else NOW.year   # 2026-27 season -> 2027
FIRST = 2010
UPCOMING_DAYS = 7
OUT_JSON = ROOT / "site" / "data" / "predictions.json"
LOG_CSV = ROOT / "data" / "predictions_log.csv"


def clean(o):
    """Recursively turn NaN/NaT into None so the JSON is valid for browsers."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if o is None or (isinstance(o, float) and np.isnan(o)) or o is pd.NaT:
        return None
    return o


def r(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def main():
    # 1. Data ------------------------------------------------------------------------
    data.download(range(FIRST, CURRENT))           # history: only if missing
    data.download([CURRENT], force=True)           # live season: always refresh
    seasons = range(FIRST, CURRENT + 1)
    h = model.build_history(seasons)
    games, schedule, d1, tg, df = h["games"], h["schedule"], h["d1"], h["tg"], h["df"]
    print(f"{len(df)} games loaded; latest {games.game_date.max().date()}")

    # 2. Honest backtest: train 2011-2023, test 2024-2026 (seasons the model never saw) -----
    tr = df[df.season.between(2011, 2023)]
    te = df[df.season.between(2024, 2026)]
    bt_model = model.fit(tr)
    bt_pred = model.predict(bt_model, te)
    backtest = evaluate.compare(te.home_win, {
        "Home team always wins": np.full(len(te), tr.home_win.mean()),
        "Elo": te.elo_prob,
        "This model": bt_pred.home_win_prob,
    }).reset_index().to_dict("records")

    # 3. This season so far: model trained only on past seasons, pre-game features only ----
    past_model = model.fit(df[df.season.between(2011, CURRENT - 1)])
    cur = df[df.season == CURRENT].copy()
    cur[["prob", "pred_margin"]] = model.predict(past_model, cur).to_numpy()
    season_scores = evaluate.compare(cur.home_win, {"Elo": cur.elo_prob, "This model": cur.prob})
    cal = evaluate.calibration_table(cur.home_win, cur.prob, bins=10)
    cur["fav_prob"] = np.maximum(cur.prob, 1 - cur.prob)
    cur["correct"] = (cur.prob > 0.5) == (cur.home_win == 1)
    cur["week"] = cur.game_date.dt.to_period("W-SUN").dt.start_time
    weekly = (cur.groupby("week")
                 .agg(games=("correct", "size"), correct=("correct", "sum"))
                 .reset_index())
    d1_cur = set(d1[d1.season == CURRENT].team_id)
    recent = cur[(cur.game_date >= cur.game_date.max() - pd.Timedelta(days=2))
                 & cur.home_team_id.isin(d1_cur) & cur.away_team_id.isin(d1_cur)]   # D1 vs D1 only
    recent = recent.sort_values(["game_date", "fav_prob"], ascending=[False, True])  # newest, closest first

    # 4. Live model: trained on everything up to today ------------------------------------
    live_model = model.fit(df[df.season >= 2011])

    # Current ratings (all games through yesterday) and last week's for rank movement
    adj_now, hca = ratings.ratings_as_of(tg, d1, CURRENT, TODAY, alpha=model.ALPHA)
    adj_prev, _ = ratings.ratings_as_of(tg, d1, CURRENT, TODAY - pd.Timedelta(days=7), alpha=model.ALPHA)
    elo_now = elo.current_elo(games, CURRENT)

    # Team info (names, logos, colors) from this season's schedule
    sch = schedule[schedule.season == CURRENT]
    info = pd.concat([
        sch[[f"{s}_id", f"{s}_display_name", f"{s}_short_display_name", f"{s}_abbreviation",
             f"{s}_logo", f"{s}_color"]].set_axis(
            ["team_id", "name", "short", "abbr", "logo", "color"], axis=1)
        for s in ("home", "away")]).drop_duplicates("team_id").set_index("team_id")

    # Records this season
    g_cur = games[games.season == CURRENT]
    wins = pd.concat([g_cur.loc[g_cur.margin > 0, "home_team_id"], g_cur.loc[g_cur.margin < 0, "away_team_id"]]).value_counts()
    losses = pd.concat([g_cur.loc[g_cur.margin < 0, "home_team_id"], g_cur.loc[g_cur.margin > 0, "away_team_id"]]).value_counts()

    # 5. Power rankings (D1 only) ------------------------------------------------------
    d1_now = set(d1[d1.season == CURRENT].team_id)
    rk = adj_now[adj_now.team_id.isin(d1_now)].set_index("team_id")
    rk["rank"] = rk.adj_em.rank(ascending=False, method="first").astype(int)
    rk["o_rank"] = rk.adj_o.rank(ascending=False, method="first").astype(int)
    rk["d_rank"] = rk.adj_d.rank(ascending=True, method="first").astype(int)
    prev = adj_prev[adj_prev.team_id.isin(d1_now)].set_index("team_id").adj_em.rank(ascending=False, method="first")
    rk["change"] = (prev.reindex(rk.index) - rk["rank"]).fillna(0).astype(int)
    rk = rk.join(info).sort_values("rank")
    rankings = [{
        "rank": int(t["rank"]), "change": int(t["change"]), "team_id": int(tid), "name": t.short,
        "logo": t.logo, "record": f"{int(wins.get(tid, 0))}-{int(losses.get(tid, 0))}",
        "adj_em": r(t.adj_em, 1), "adj_o": r(t.adj_o, 1), "adj_d": r(t.adj_d, 1),
        "o_rank": int(t.o_rank), "d_rank": int(t.d_rank), "elo": int(round(elo_now.get(tid, 1500))),
    } for tid, t in rk.iterrows()]
    rank_of = rk["rank"].to_dict()

    # 6. Upcoming games ------------------------------------------------------------------
    up = data.load_upcoming(CURRENT)
    up = up[(up.game_date >= TODAY) & (up.game_date < TODAY + pd.Timedelta(days=UPCOMING_DAYS))].copy()
    em = adj_now.set_index("team_id").adj_em
    median_em = em.drop(ratings.NON_D1, errors="ignore").median()

    def team_em(tid):
        key = tid if tid in d1_now else ratings.NON_D1
        return em.get(key, median_em)

    up["home_court"] = (~up.neutral.astype(bool)).astype(int)
    up["diff_adj_em"] = up.home_team_id.map(team_em) - up.away_team_id.map(team_em)
    up["diff_elo"] = (up.home_team_id.map(lambda t: elo_now.get(t, 1300))
                      - up.away_team_id.map(lambda t: elo_now.get(t, 1300)))
    up[["prob", "margin"]] = model.predict(live_model, up).to_numpy()

    def side(tid):
        i = info.loc[tid] if tid in info.index else None
        return {"id": int(tid), "name": None if i is None else i.short,
                "logo": None if i is None else i.logo, "rank": rank_of.get(tid),
                "record": f"{int(wins.get(tid, 0))}-{int(losses.get(tid, 0))}"}

    upcoming = [{
        "game_id": int(g.game_id), "date": g.game_date.strftime("%Y-%m-%d"),
        "tipoff": None if pd.isna(g.game_date_time) else pd.Timestamp(g.game_date_time).isoformat(),
        "neutral": bool(g.neutral), "home": side(g.home_team_id), "away": side(g.away_team_id),
        "home_win_prob": r(g.prob), "home_margin": r(g.margin, 1),
    } for g in up.itertuples()]

    # 7. Log every live prediction once (first prediction made before the game wins) ------
    log_rows = pd.DataFrame([{
        "game_id": u["game_id"], "date": u["date"], "predicted_at": NOW.isoformat(timespec="minutes"),
        "home": u["home"]["name"], "away": u["away"]["name"],
        "home_win_prob": u["home_win_prob"], "home_margin": u["home_margin"]} for u in upcoming])
    if LOG_CSV.exists():
        old = pd.read_csv(LOG_CSV)
        log_rows = pd.concat([old, log_rows]).drop_duplicates("game_id", keep="first")
    log_rows.to_csv(LOG_CSV, index=False)

    # 8. Write the JSON -------------------------------------------------------------------
    s_model, s_elo = season_scores.loc["This model"], season_scores.loc["Elo"]
    out = {
        "updated_at": NOW.isoformat(timespec="minutes"),
        "season": f"{CURRENT - 1}-{str(CURRENT)[2:]}",
        "data_through": games.game_date.max().strftime("%Y-%m-%d"),
        "home_court_pts_per_100": r(hca * 2, 1),
        "model": {"features": model.FEATURES, "trained_games": int((df.season >= 2011).sum())},
        "backtest": [{k: (r(v, 4) if isinstance(v, float) else v) for k, v in row.items()} for row in backtest],
        "season_so_far": {
            "games": int(s_model.games), "correct": int(cur.correct.sum()),
            "accuracy": r(s_model.accuracy, 4), "log_loss": r(s_model.log_loss, 4),
            "elo_accuracy": r(s_elo.accuracy, 4), "elo_log_loss": r(s_elo.log_loss, 4),
            "calibration": [{"predicted": r(a), "actual": r(b)} for a, b in zip(cal.predicted, cal.actual)],
            "weekly": [{"week": w.week.strftime("%Y-%m-%d"), "games": int(w.games), "correct": int(w.correct)}
                       for w in weekly.itertuples()],
        },
        "recent_results": [{
            "date": g.game_date.strftime("%Y-%m-%d"),
            "home": info.short.get(g.home_team_id, g.home_team_display_name),
            "away": info.short.get(g.away_team_id, g.away_team_display_name),
            "home_score": int(games.loc[games.game_id == g.game_id, "home_score"].iloc[0]),
            "away_score": int(games.loc[games.game_id == g.game_id, "away_score"].iloc[0]),
            "home_win_prob": r(g.prob), "correct": bool(g.correct),
        } for g in recent.itertuples()],
        "rankings": rankings,
        "upcoming": upcoming,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(clean(out), separators=(",", ":"), allow_nan=False))
    print(f"wrote {OUT_JSON.relative_to(ROOT)}: {len(upcoming)} upcoming games, "
          f"season so far {int(cur.correct.sum())}/{len(cur)} correct")


if __name__ == "__main__":
    main()
