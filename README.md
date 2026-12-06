# 🏀 College Hoops Model

A machine learning model that predicts every men's college basketball game. It rates all 365
Division I teams adjusted for strength of schedule, turns those ratings into win probabilities
and projected margins, and republishes everything every morning.

**Live dashboard:** [austingenova.com/hoopsdashboard](https://austingenova.com/hoopsdashboard)

## Results

**Backtest:** trained on 2011–2023, tested on every game of the 2023-24, 2024-25 and 2025-26
seasons (18,825 games the model never saw):

| Model | Accuracy | Log loss ↓ | Brier ↓ |
|---|---|---|---|
| Home team always wins | 66.8% | 0.635 | 0.222 |
| Elo (margin-adjusted) | 73.6% | 0.520 | 0.175 |
| Logistic regression, Elo + raw efficiency | 73.8% | 0.517 | 0.173 |
| **Final model**: adjusted ratings + Elo + home court | **74.0%** | **0.497** | **0.168** |
| Gradient boosting, 15 features | 74.0% | 0.495 | 0.167 |

**2026-27 season so far** (pre-game predictions, through Dec 5): 78.3% of 1,951 games correct,
log loss 0.409 vs. Elo's 0.454.

### What I learned
- **Schedule adjustment is everything.** One opponent-adjusted rating improved log loss more than
  eleven raw "four factors" features combined. The gain is biggest in November, when every team
  has played a different mix of opponents (log loss 0.447 → 0.399).
- **Simple beat fancy.** Gradient boosting on 15 features was only 0.002 better than logistic
  regression on 3, so the final model stays simple, fast and explainable.
- **Leakage is easy to miss.** Rating games with end-of-season ratings gives log loss 0.449 vs.
  the honest 0.495. That would have been a very impressive, completely fake result.
- **Early-season predictions run a little overconfident** (calibration slope ~0.94 in November).
  An early-season adjustment helped by only 0.0008, so it isn't in the final model.

## How it works

1. **Data**: about 100,000 games since 2010 (ESPN box scores via the
   [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data)), refreshed daily.
2. **Tempo-free stats**: possessions, points per 100 possessions, and Dean Oliver's four factors.
3. **Elo**: margin-of-victory multiplier, home-court advantage, regression to the mean between seasons.
4. **Opponent-adjusted ratings (KenPom-style)**: each team-game is one equation:
   `points per 100 ≈ avg + OFFENSE[team] + DEFENSE[opponent] + home`. All teams are solved at
   once with **ridge regression** on a sparse matrix, refit weekly using only past games. Early
   in the season, last season's games are blended in with a fading weight. Non-D1 opponents
   share a single rating. The ridge strength (alpha) was tuned on a 2020–23 validation set.
5. **Prediction model**: logistic regression on `diff_adj_em`, `diff_elo` and `home_court`,
   for the win probability; linear regression on the same features for the projected margin.
6. **No leakage**: every feature uses only games played before tip-off, and evaluation is on
   whole seasons the model never trained on.
7. **Automation**: a GitHub Action runs `scripts/update.py` every morning. It refreshes the data,
   retrains, predicts the next 7 days, and commits `site/data/predictions.json`, which the
   dashboard reads. Every prediction is also logged to `data/predictions_log.csv` before tip-off,
   which builds a true live track record over time.

## Project layout

```
cbb/
  data.py        download + load games (one row per game, home vs away)
  features.py    possessions, efficiency, four factors, leakage-safe pre-game averages
  elo.py         Elo ratings
  ratings.py     opponent-adjusted offense/defense ratings (ridge regression)
  model.py       final model: feature table, training, predictions
  evaluate.py    log loss / Brier / accuracy / calibration
notebooks/
  01_explore_and_baseline.ipynb   data exploration, Elo baseline, first logistic regression
  02_adjusted_ratings.ipynb       adjusted ratings, model comparison, alpha tuning
scripts/
  update.py      daily pipeline → site/data/predictions.json
  download_data.py
site/
  index.html     the dashboard (one static page, no build step)
  data/predictions.json
.github/workflows/daily-update.yml
```

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/update.py                      # ~25 MB download the first time, then ~15 s
cd site && python -m http.server 8000         # open http://localhost:8000
```

## Roadmap

- [x] Data pipeline, Elo baseline, logistic regression
- [x] Opponent-adjusted ratings with early-season priors
- [x] Daily predictions, dashboard, GitHub Actions automation
- [ ] Vegas spread benchmark
- [ ] Player availability (injuries, transfers)
- [ ] March: bracket simulation (10,000 tournaments) and a Kaggle March Machine Learning Mania entry

*For fun and learning. Not betting advice.*
