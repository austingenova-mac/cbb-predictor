"""How good are the probabilities? Accuracy alone isn't enough.

- log loss: punishes confident wrong answers hard. Lower is better. 0.693 = coin flip.
- Brier score: mean squared error of the probability. Lower is better. 0.25 = coin flip.
- calibration: when the model says 70%, does the home team win ~70% of the time?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss


def score(y_true, p, name: str = "model") -> dict:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "model": name,
        "games": len(p),
        "accuracy": accuracy_score(y_true, p > 0.5),
        "log_loss": log_loss(y_true, p, labels=[0, 1]),
        "brier": brier_score_loss(y_true, p),
    }


def compare(y_true, preds: dict) -> pd.DataFrame:
    """preds = {"name": probabilities, ...} -> one tidy comparison table."""
    return pd.DataFrame([score(y_true, p, n) for n, p in preds.items()]).set_index("model").round(4)


def calibration_table(y_true, p, bins: int = 10) -> pd.DataFrame:
    frac_pos, mean_pred = calibration_curve(y_true, p, n_bins=bins)
    return pd.DataFrame({"predicted": mean_pred, "actual": frac_pos}).round(3)
