"""Fit and evaluate Ridge regression models for NFL game scores."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forest_classifier import FEATURE_COLUMNS


def _make_model(alpha):
    """Create a scaled Ridge model for total points and home margin."""
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _add_score_predictions(data, predictions):
    """Add constrained game totals, margins, scores, and predicted winners."""
    totals = np.maximum(predictions[:, 0], 0)
    margins = np.clip(predictions[:, 1], -totals, totals)
    result = data.copy()
    result["predicted_total_points"] = totals
    result["predicted_result"] = margins
    result["predicted_home_score"] = (totals + margins) / 2
    result["predicted_away_score"] = (totals - margins) / 2
    result["predicted_winner"] = np.where(
        margins > 0,
        result["home_team"],
        np.where(margins < 0, result["away_team"], "Tie")
    )
    return result


def analyze_games(games, alpha=1.0):
    """Evaluate chronologically and predict any games without final scores."""
    if alpha <= 0:
        raise ValueError("alpha must be greater than zero")

    completed = games.dropna(subset=["home_score", "away_score"]).copy()
    dates = completed["gameday"].drop_duplicates().sort_values().tolist()
    if len(dates) < 2:
        raise ValueError("At least two completed game dates are required")

    split_index = min(max(int(len(dates) * 0.8), 1), len(dates) - 1)
    cutoff = dates[split_index]
    training = completed.loc[completed["gameday"] < cutoff]
    holdout = completed.loc[completed["gameday"] >= cutoff].copy()
    if training.empty or holdout.empty:
        raise ValueError("Unable to create a chronological train/holdout split")

    model = _make_model(alpha)
    model.fit(training[FEATURE_COLUMNS], training[["total_points", "result"]])
    holdout = _add_score_predictions(
        holdout,
        model.predict(holdout[FEATURE_COLUMNS])
    )
    holdout["baseline_total_points"] = training["total_points"].mean()
    holdout["baseline_result"] = training["result"].mean()

    metrics = {
        "cutoff_date": cutoff,
        "training_games": len(training),
        "holdout_games": len(holdout),
        "total_points_mae": mean_absolute_error(
            holdout["total_points"], holdout["predicted_total_points"]
        ),
        "result_mae": mean_absolute_error(
            holdout["result"], holdout["predicted_result"]
        ),
        "baseline_total_points_mae": mean_absolute_error(
            holdout["total_points"], holdout["baseline_total_points"]
        ),
        "baseline_result_mae": mean_absolute_error(
            holdout["result"], holdout["baseline_result"]
        ),
    }

    final_model = _make_model(alpha)
    final_model.fit(
        completed[FEATURE_COLUMNS],
        completed[["total_points", "result"]]
    )
    upcoming = games.loc[
        games["home_score"].isna() | games["away_score"].isna()
    ].copy()
    if not upcoming.empty:
        upcoming = _add_score_predictions(
            upcoming,
            final_model.predict(upcoming[FEATURE_COLUMNS])
        )

    coefficients = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "total_points": final_model.named_steps["ridge"].coef_[0],
        "home_margin": final_model.named_steps["ridge"].coef_[1],
    })
    return metrics, holdout.reset_index(drop=True), upcoming, coefficients
