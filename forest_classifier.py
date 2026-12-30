"""Train walk-forward NFL score and game-outcome models from schedule history."""

import joblib
import nflreadpy as nfl
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error


FEATURE_COLUMNS = [
    "week",
    "neutral_site",
    "home_points_for_avg",
    "home_points_against_avg",
    "home_total_points_avg",
    "home_result_avg",
    "home_games_played",
    "away_points_for_avg",
    "away_points_against_avg",
    "away_total_points_avg",
    "away_result_avg",
    "away_games_played",
]
OUTCOME_LABELS = ("away_win", "tie", "home_win")


def load_schedule(seasons=(2024, 2025, 2026)):
    """Fetch NFL schedule rows for the requested seasons."""
    return nfl.load_schedules(list(seasons)).to_pandas()


def build_game_features(schedule):
    """Build per-game features only from completed games on earlier dates."""
    required = {
        "game_id", "season", "week", "gameday", "home_team", "away_team",
        "home_score", "away_score",
    }
    missing = required.difference(schedule.columns)
    if missing:
        raise ValueError(
            f"Schedule is missing required columns: {', '.join(sorted(missing))}"
        )

    games = schedule.copy()
    games["gameday"] = pd.to_datetime(games["gameday"], errors="coerce")
    if games["gameday"].isna().any():
        raise ValueError("Schedule contains missing or invalid game dates")
    games = games.sort_values(
        ["gameday", "season", "week", "game_id"]
    ).reset_index(drop=True)

    team_history = {}
    league_points_total = 0.0
    league_score_count = 0
    feature_rows = []

    for _, same_day in games.groupby("gameday", sort=True):
        league_average = (
            league_points_total / league_score_count
            if league_score_count else 21.5
        )

        def team_summary(team):
            previous_games = team_history.get(team, [])
            if not previous_games:
                return {
                    "points_for_avg": league_average,
                    "points_against_avg": league_average,
                    "total_points_avg": 2 * league_average,
                    "result_avg": 0.0,
                    "games_played": 0,
                }

            history = np.asarray(previous_games, dtype=float)
            points_for = history[:, 0]
            points_against = history[:, 1]
            return {
                "points_for_avg": float(points_for.mean()),
                "points_against_avg": float(points_against.mean()),
                "total_points_avg": float((points_for + points_against).mean()),
                "result_avg": float((points_for - points_against).mean()),
                "games_played": len(previous_games),
            }

        for game in same_day.itertuples(index=False):
            home = team_summary(game.home_team)
            away = team_summary(game.away_team)
            feature_rows.append({
                "game_id": game.game_id,
                "season": game.season,
                "week": game.week,
                "gameday": game.gameday,
                "home_team": game.home_team,
                "away_team": game.away_team,
                "home_score": game.home_score,
                "away_score": game.away_score,
                "total_points": (
                    game.home_score + game.away_score
                    if pd.notna(game.home_score) and pd.notna(game.away_score)
                    else np.nan
                ),
                "result": (
                    game.home_score - game.away_score
                    if pd.notna(game.home_score) and pd.notna(game.away_score)
                    else np.nan
                ),
                "outcome": (
                    "home_win" if game.home_score > game.away_score
                    else "away_win" if game.home_score < game.away_score
                    else "tie"
                ) if pd.notna(game.home_score) and pd.notna(game.away_score)
                else np.nan,
                "neutral_site": int(
                    getattr(game, "location", "Home") == "Neutral"
                ),
                "home_points_for_avg": home["points_for_avg"],
                "home_points_against_avg": home["points_against_avg"],
                "home_total_points_avg": home["total_points_avg"],
                "home_result_avg": home["result_avg"],
                "home_games_played": home["games_played"],
                "away_points_for_avg": away["points_for_avg"],
                "away_points_against_avg": away["points_against_avg"],
                "away_total_points_avg": away["total_points_avg"],
                "away_result_avg": away["result_avg"],
                "away_games_played": away["games_played"],
            })

        # Update team histories only after every game on the date has features.
        for game in same_day.itertuples(index=False):
            if pd.isna(game.home_score) or pd.isna(game.away_score):
                continue
            home_score = float(game.home_score)
            away_score = float(game.away_score)
            team_history.setdefault(game.home_team, []).append(
                (home_score, away_score)
            )
            team_history.setdefault(game.away_team, []).append(
                (away_score, home_score)
            )
            league_points_total += home_score + away_score
            league_score_count += 2

    return pd.DataFrame(feature_rows)


def make_regressor():
    """Create a model for combined points and home point margin."""
    return RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )


def make_classifier():
    """Create the home/away/tie outcome model."""
    return RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def fit_models(training_games):
    """Fit total-points, game-result, and win/tie/loss models."""
    regressor = make_regressor()
    classifier = make_classifier()
    features = training_games[FEATURE_COLUMNS]
    regression_targets = training_games[["total_points", "result"]]
    regressor.fit(features, regression_targets)
    classifier.fit(features, training_games["outcome"])
    return {"regressor": regressor, "classifier": classifier}


def evaluate_holdout(games, include_predictions=False):
    """Evaluate the latest chronological portion against earlier games."""
    completed = games.dropna(subset=["home_score", "away_score"]).copy()
    dates = completed["gameday"].drop_duplicates().sort_values().tolist()
    if len(dates) < 2:
        raise ValueError("At least two game dates are required for evaluation")

    split_index = min(max(int(len(dates) * 0.8), 1), len(dates) - 1)
    cutoff = dates[split_index]
    training = completed.loc[completed["gameday"] < cutoff]
    holdout = completed.loc[completed["gameday"] >= cutoff]
    if training.empty or holdout.empty:
        raise ValueError("Unable to create a chronological train/holdout split")

    models = fit_models(training)
    predicted_total_result = models["regressor"].predict(
        holdout[FEATURE_COLUMNS]
    )
    predicted_totals = np.maximum(predicted_total_result[:, 0], 0)
    predicted_results = np.clip(
        predicted_total_result[:, 1],
        -predicted_totals,
        predicted_totals
    )
    predicted_home_scores = (predicted_totals + predicted_results) / 2
    predicted_away_scores = (predicted_totals - predicted_results) / 2
    predicted_outcomes = models["classifier"].predict(
        holdout[FEATURE_COLUMNS]
    )
    predicted_probabilities = models["classifier"].predict_proba(
        holdout[FEATURE_COLUMNS]
    )
    actual_scores = holdout[["home_score", "away_score"]].to_numpy()
    actual_total = actual_scores.sum(axis=1)
    actual_result = actual_scores[:, 0] - actual_scores[:, 1]
    baseline_total = np.full(
        len(holdout), training["total_points"].mean()
    )
    baseline_result = np.full(len(holdout), training["result"].mean())
    baseline_outcome = training["outcome"].mode().iloc[0]

    metrics = {
        "cutoff_date": cutoff,
        "training_games": len(training),
        "holdout_games": len(holdout),
        "home_score_mae": mean_absolute_error(
            actual_scores[:, 0], predicted_home_scores
        ),
        "away_score_mae": mean_absolute_error(
            actual_scores[:, 1], predicted_away_scores
        ),
        "total_points_mae": mean_absolute_error(
            actual_total, predicted_totals
        ),
        "result_mae": mean_absolute_error(
            actual_result, predicted_results
        ),
        "outcome_accuracy": accuracy_score(
            holdout["outcome"], predicted_outcomes
        ),
        "baseline_total_points_mae": mean_absolute_error(
            actual_total, baseline_total
        ),
        "baseline_result_mae": mean_absolute_error(
            actual_result, baseline_result
        ),
        "baseline_outcome_accuracy": accuracy_score(
            holdout["outcome"],
            np.full(len(holdout), baseline_outcome)
        ),
    }
    if include_predictions:
        holdout_predictions = holdout[
            [
                "game_id", "season", "week", "gameday",
                "home_team", "away_team", "home_score", "away_score",
                "total_points", "result", "outcome",
            ]
        ].copy()
        holdout_predictions["predicted_home_score"] = predicted_home_scores
        holdout_predictions["predicted_away_score"] = predicted_away_scores
        holdout_predictions["predicted_total_points"] = predicted_totals
        holdout_predictions["predicted_result"] = predicted_results
        holdout_predictions["predicted_outcome"] = predicted_outcomes
        for label in OUTCOME_LABELS:
            holdout_predictions[f"{label}_probability"] = 0.0
        for index, label in enumerate(models["classifier"].classes_):
            holdout_predictions[f"{label}_probability"] = predicted_probabilities[
                :, index
            ]
        holdout_predictions["baseline_total_points"] = baseline_total
        holdout_predictions["baseline_result"] = baseline_result
        holdout_predictions["baseline_outcome"] = baseline_outcome
        metrics["holdout_predictions"] = holdout_predictions.reset_index(
            drop=True
        )
    return metrics


def predict_future_games(games, models):
    """Predict scores and outcomes for schedule rows without final scores."""
    future = games.loc[
        games["home_score"].isna() | games["away_score"].isna()
    ].copy()
    if future.empty:
        return future

    future_features = future[FEATURE_COLUMNS]
    total_result = models["regressor"].predict(future_features)
    predicted_totals = np.maximum(total_result[:, 0], 0)
    predicted_results = np.clip(
        total_result[:, 1],
        -predicted_totals,
        predicted_totals
    )
    home_scores = (predicted_totals + predicted_results) / 2
    away_scores = (predicted_totals - predicted_results) / 2
    probabilities = models["classifier"].predict_proba(future_features)
    predicted_outcomes = models["classifier"].predict(future_features)
    for label in OUTCOME_LABELS:
        future[f"{label}_probability"] = 0.0
    for index, label in enumerate(models["classifier"].classes_):
        future[f"{label}_probability"] = probabilities[:, index]

    future["predicted_home_score"] = home_scores
    future["predicted_away_score"] = away_scores
    future["predicted_total_points"] = predicted_totals
    future["predicted_result"] = predicted_results
    future["predicted_outcome"] = predicted_outcomes
    future["predicted_winner"] = np.where(
        future["predicted_outcome"].eq("home_win"),
        future["home_team"],
        np.where(future["predicted_outcome"].eq("away_win"),
                 future["away_team"], "Tie")
    )
    return future


def main():
    """Train, evaluate, and save predictions for upcoming schedule games."""
    schedule = load_schedule()
    games = build_game_features(schedule)
    evaluation = evaluate_holdout(games)

    print("Chronological holdout evaluation")
    print(f"Holdout begins: {evaluation['cutoff_date']}")
    print(
        f"Games: train={evaluation['training_games']}, "
        f"holdout={evaluation['holdout_games']}"
    )
    print(f"Home score MAE: {evaluation['home_score_mae']:.2f}")
    print(f"Away score MAE: {evaluation['away_score_mae']:.2f}")
    print(f"Total points MAE: {evaluation['total_points_mae']:.2f}")
    print(f"Result (home margin) MAE: {evaluation['result_mae']:.2f}")
    print(f"Outcome accuracy: {evaluation['outcome_accuracy']:.1%}")
    print(
        "Training-average baselines: "
        f"total MAE={evaluation['baseline_total_points_mae']:.2f}, "
        f"result MAE={evaluation['baseline_result_mae']:.2f}, "
        f"outcome accuracy={evaluation['baseline_outcome_accuracy']:.1%}"
    )

    completed = games.dropna(subset=["home_score", "away_score"])
    models = fit_models(completed)
    model_bundle = {
        **models,
        "feature_columns": FEATURE_COLUMNS,
        "outcome_labels": OUTCOME_LABELS,
        "evaluation": evaluation,
    }
    joblib.dump(model_bundle, "future_performance_model.pkl")

    predictions = predict_future_games(games, models)
    prediction_columns = [
        "game_id", "season", "week", "gameday", "away_team", "home_team",
        "predicted_away_score", "predicted_home_score",
        "predicted_total_points", "predicted_result", "predicted_winner",
    ]
    probability_columns = [
        f"{label}_probability"
        for label in models["classifier"].classes_
    ]
    if predictions.empty:
        print("No future games are present in the loaded schedule.")
    else:
        print("\nUpcoming game predictions")
        print(predictions[prediction_columns + probability_columns].to_string(index=False))
        predictions[prediction_columns + probability_columns].to_csv(
            "future_game_predictions.csv",
            index=False
        )
        print("Predictions saved to future_game_predictions.csv")
    print("Model saved to future_performance_model.pkl")


if __name__ == "__main__":
    main()
