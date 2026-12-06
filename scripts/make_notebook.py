"""Builds notebooks/01_explore_and_baseline.ipynb (run once; then edit the notebook directly)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# 01 — Explore the data and build the Elo baseline\n\n"
       "**Goal of this notebook:** load ~100k men's college basketball games (2010–today), "
       "understand what's in them, and build the baseline every model has to beat.\n\n"
       "Season naming: `season=2027` is the **2026–27** season."),
    code("import sys; sys.path.insert(0, '..')\n"
         "import pandas as pd, matplotlib.pyplot as plt\n"
         "from cbb import data, features, elo, evaluate\n\n"
         "SEASONS = range(2010, 2028)\n"
         "data.download(SEASONS)            # skips files you already have\n"
         "games = data.load_games(SEASONS)\n"
         "games.shape"),
    code("games[['game_date','home_team_display_name','away_team_display_name',\n"
         "       'home_score','away_score','neutral','margin']].tail(10)"),
    md("## 1. How big is home-court advantage?\n"
       "Look at non-neutral games only. In college it's large — bigger than the NFL or NBA."),
    code("non_neutral = games[~games.neutral]\n"
         "print(f\"Home teams win {non_neutral.home_win.mean():.1%} of non-neutral games\")\n"
         "print(f\"Average home margin: {non_neutral.margin.mean():+.1f} points\")\n"
         "non_neutral.groupby('season').home_win.mean().plot(marker='o', title='Home win % by season')\n"
         "plt.axvline(2021, ls='--', c='grey'); plt.text(2021.2, 0.6, 'COVID season\\n(empty arenas)'); plt.show()"),
    md("**Question for you:** what happens in 2021, and why? That's a nice detail for your write-up."),
    md("## 2. Distribution of margins\nHow often are games close?"),
    code("games.margin.clip(-50, 50).hist(bins=101); plt.title('Home margin'); plt.show()\n"
         "print(f\"Games decided by 5 or fewer: {(games.margin.abs() <= 5).mean():.1%}\")"),
    md("## 3. Per-game efficiency and the four factors\n"
       "`team_game_table` turns each game into two rows (one per team) and computes:\n"
       "- **possessions** ≈ FGA − ORB + TOV + 0.475·FTA\n"
       "- **offensive / defensive efficiency** = points scored / allowed per 100 possessions\n"
       "- **four factors**: effective FG%, turnover rate, offensive rebound rate, free-throw rate"),
    code("tg = features.team_game_table(games)\n"
         "tg[['off_eff','def_eff','tempo','efg','tov_rate','orb_rate','ft_rate']].describe().round(3)"),
    md("## 4. The Elo baseline\n"
       "Read `cbb/elo.py` — it's short. Ratings are stored *before* each game, so they never use "
       "the game's own result. Parameters were tuned on 2013–2023; we test on 2024–2026, "
       "seasons the tuning never saw."),
    code("elo_games, final_ratings = elo.run_elo(games)\n"
         "model_df = features.build_model_table(games, elo_games)\n\n"
         "test = model_df[model_df.season.between(2024, 2026)]\n"
         "evaluate.compare(test.home_win, {\n"
         "    'home team always wins': [0.67] * len(test),\n"
         "    'elo': test.elo_prob,\n"
         "})"),
    md("### Is Elo calibrated?\nIf the points sit on the diagonal, the probabilities mean what they say."),
    code("cal = evaluate.calibration_table(test.home_win, test.elo_prob)\n"
         "plt.plot([0,1],[0,1],'--',c='grey'); plt.plot(cal.predicted, cal.actual, 'o-')\n"
         "plt.xlabel('predicted home win prob'); plt.ylabel('actual home win rate'); plt.title('Elo calibration'); plt.show()"),
    md("### Current top 25 by Elo (2026–27, as of the latest data)"),
    code("names = (games[games.season == 2027][['home_team_id','home_team_display_name']]\n"
         "         .drop_duplicates().set_index('home_team_id').home_team_display_name)\n"
         "top = pd.Series(final_ratings).rename('elo').to_frame().join(names, how='inner')\n"
         "top.sort_values('elo', ascending=False).head(25).round(0)"),
    md("**Sanity check:** does this list look like a reasonable top 25? If a random small school "
       "is #3, something's broken."),
    md("---\n## 5. YOUR TURN — first scikit-learn model (Day 3)\n\n"
       "`model_df` already has leakage-safe features for every game (`diff_` = home minus away):\n"
       "`diff_elo`, `home_court`, `diff_pre_net_eff`, `diff_pre_off_eff`, `diff_pre_def_eff`, "
       "`diff_pre_efg`, `diff_pre_tov_rate`, `diff_pre_orb_rate`, `diff_pre_ft_rate`, "
       "`diff_pre_opp_efg`, … and `diff_pre_tempo`.\n\n"
       "Steps:\n"
       "1. Split by **season**: train = 2011–2023, test = 2024–2026. (Why not `train_test_split`?)\n"
       "2. Build `make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))`\n"
       "3. `.fit(X_train, y_train)`, then `.predict_proba(X_test)[:, 1]`\n"
       "4. Add it to the `evaluate.compare` table. Does it beat Elo?\n"
       "5. Look at `pipeline[-1].coef_` — which features matter most?\n\n"
       "Target to beat: Elo's test log loss."),
    code("from sklearn.pipeline import make_pipeline\n"
         "from sklearn.preprocessing import StandardScaler\n"
         "from sklearn.linear_model import LogisticRegression\n\n"
         "FEATURES = ['diff_elo', 'home_court', 'diff_pre_net_eff']  # start small, then add more\n\n"
         "# your code here\n"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/01_explore_and_baseline.ipynb")
print("wrote notebooks/01_explore_and_baseline.ipynb")
