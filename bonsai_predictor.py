"""Simulate NFL game outcomes using schedule data and team strength ratings."""

import pandas as pd
import numpy as np
import nflreadpy as nfl


def load_schedule(seasons=(2024, 2025, 2026)):
    """Fetch NFL schedule data without loading it as an import side effect."""
    return nfl.load_schedules(list(seasons)).to_pandas()


def preprocess_schedule(schedule_df: pd.DataFrame):
    """Preprocess data to ensure required columns exist."""
    required_columns = [
        'game_id', 'season', 'week', 'home_team', 'away_team',
        'gameday', 'home_score', 'away_score'
    ]
    missing_columns = set(required_columns).difference(schedule_df.columns)
    if missing_columns:
        raise ValueError(
            f"Schedule is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )

    optional_columns = [
        'game_type', 'location', 'spread_line', 'total_line',
        'home_moneyline', 'away_moneyline'
    ]
    cols_to_keep = required_columns + [
        column for column in optional_columns if column in schedule_df.columns
    ]
    df_temp = schedule_df[cols_to_keep].copy()
    df_temp['gameday'] = pd.to_datetime(df_temp['gameday'], errors='coerce')
    if df_temp['gameday'].isna().any():
        raise ValueError("Schedule contains missing or invalid game dates")
    return df_temp


def calculate_team_strength(schedule_df):
    """
    Calculate each team's shrunk points-for/against rates and net rating.
    """
    rating_columns = [
        'team', 'points_for', 'points_against', 'games_played',
        'strength_rating'
    ]
    completed = schedule_df.dropna(
        subset=['home_team', 'away_team', 'home_score', 'away_score']
    )
    if completed.empty:
        return pd.DataFrame(columns=rating_columns)

    league_points = pd.concat(
        [completed['home_score'], completed['away_score']],
        ignore_index=True
    ).mean()
    home_games = pd.DataFrame({
        'team': completed['home_team'],
        'points_for': completed['home_score'],
        'points_against': completed['away_score']
    })
    away_games = pd.DataFrame({
        'team': completed['away_team'],
        'points_for': completed['away_score'],
        'points_against': completed['home_score']
    })
    team_games = pd.concat([home_games, away_games], ignore_index=True)
    ratings = team_games.groupby('team').agg(
        points_for=('points_for', 'mean'),
        points_against=('points_against', 'mean'),
        games_played=('points_for', 'size')
    )

    shrinkage = ratings['games_played'] / (ratings['games_played'] + 5)
    ratings['points_for'] = (
        league_points
        + shrinkage * (ratings['points_for'] - league_points)
    )
    ratings['points_against'] = (
        league_points
        + shrinkage * (ratings['points_against'] - league_points)
    )
    ratings['strength_rating'] = (
        ratings['points_for'] - ratings['points_against']
    )
    return ratings.reset_index()

def predict_game_outcome(
    home_team,
    away_team,
    schedule_df,
    num_simulations=1000,
    random_seed=None,
    include_samples=False
):
    """
    Simulate a matchup using only the supplied completed-game history.
    """
    if num_simulations <= 0:
        raise ValueError("num_simulations must be greater than zero")

    completed = schedule_df.dropna(
        subset=['home_team', 'away_team', 'home_score', 'away_score']
    )
    rng = np.random.default_rng(random_seed)
    if completed.empty:
        simulated_home = np.maximum(
            0, np.rint(rng.normal(21.5, 10.0, size=num_simulations))
        )
        simulated_away = np.maximum(
            0, np.rint(rng.normal(21.5, 10.0, size=num_simulations))
        )
        home_score = float(simulated_home.mean())
        away_score = float(simulated_away.mean())
        result = {
            'home_team': home_team,
            'away_team': away_team,
            'home_strength_rating': 0.0,
            'away_strength_rating': 0.0,
            'home_score': home_score,
            'away_score': away_score,
            'predicted_score': home_score + away_score,
            'predicted_spread': home_score - away_score,
            'win_probability': float(np.mean(simulated_home > simulated_away)),
            'away_win_probability': float(np.mean(simulated_away > simulated_home)),
            'tie_probability': float(np.mean(simulated_home == simulated_away))
        }
        if include_samples:
            result.update({
                'simulated_home_scores': simulated_home,
                'simulated_away_scores': simulated_away
            })
        return result

    team_ratings = calculate_team_strength(completed).set_index('team')
    league_points = pd.concat(
        [completed['home_score'], completed['away_score']],
        ignore_index=True
    ).mean()
    league_home_points = completed['home_score'].mean()
    league_away_points = completed['away_score'].mean()
    home_rating = (
        team_ratings.loc[home_team]
        if home_team in team_ratings.index else pd.Series({
            'points_for': league_points,
            'points_against': league_points,
            'strength_rating': 0.0
        })
    )
    away_rating = (
        team_ratings.loc[away_team]
        if away_team in team_ratings.index else pd.Series({
            'points_for': league_points,
            'points_against': league_points,
            'strength_rating': 0.0
        })
    )

    home_base = max(
        0.0,
        league_home_points
        + (home_rating['points_for'] - league_points)
        + (away_rating['points_against'] - league_points)
    )
    away_base = max(
        0.0,
        league_away_points
        + (away_rating['points_for'] - league_points)
        + (home_rating['points_against'] - league_points)
    )

    score_residuals = (
        completed[['home_score', 'away_score']].to_numpy(dtype=float)
        - np.array([league_home_points, league_away_points])
    )
    sampled_residuals = score_residuals[
        rng.integers(len(score_residuals), size=num_simulations)
    ]
    simulated_scores = np.maximum(
        0,
        np.rint(sampled_residuals + np.array([home_base, away_base]))
    )
    simulated_home = simulated_scores[:, 0]
    simulated_away = simulated_scores[:, 1]
    home_score = float(simulated_home.mean())
    away_score = float(simulated_away.mean())
    win_prob = float(np.mean(simulated_home > simulated_away))
    result = {
        'home_team': home_team,
        'away_team': away_team,
        'home_strength_rating': home_rating['strength_rating'],
        'away_strength_rating': away_rating['strength_rating'],
        'home_score': home_score,
        'away_score': away_score,
        'predicted_score': home_score + away_score,
        'predicted_spread': home_score - away_score,
        'win_probability': win_prob,
        'away_win_probability': float(np.mean(simulated_away > simulated_home)),
        'tie_probability': float(np.mean(simulated_home == simulated_away))
    }
    if include_samples:
        result.update({
            'simulated_home_scores': simulated_home,
            'simulated_away_scores': simulated_away
        })
    return result


def predict_schedule(schedule_df, num_simulations=1000, random_seed=2026):
    """Create pregame predictions for each schedule row using prior games only."""
    schedule = preprocess_schedule(schedule_df).sort_values(
        ['gameday', 'season', 'week', 'game_id']
    ).reset_index(drop=True)
    predictions = []

    for game_number, (_, game) in enumerate(schedule.iterrows()):
        history = schedule.loc[schedule['gameday'] < game['gameday']]
        prediction = predict_game_outcome(
            game['home_team'],
            game['away_team'],
            history,
            num_simulations=num_simulations,
            random_seed=random_seed + game_number
        )
        home_score = game['home_score']
        away_score = game['away_score']
        is_completed = pd.notna(home_score) and pd.notna(away_score)
        actual_winner = None
        if is_completed:
            actual_winner = (
                game['home_team'] if home_score > away_score
                else game['away_team'] if away_score > home_score
                else 'Tie'
            )
        model_pick = (
            game['home_team']
            if prediction['win_probability'] >= prediction['away_win_probability']
            else game['away_team']
        )

        predictions.append({
            'game_id': game['game_id'],
            'season': game['season'],
            'week': game['week'],
            'game_type': game.get('game_type'),
            'gameday': game['gameday'],
            'home_team': game['home_team'],
            'away_team': game['away_team'],
            'location': game.get('location'),
            'home_strength': prediction['home_strength_rating'],
            'away_strength': prediction['away_strength_rating'],
            'predicted_home_score': prediction['home_score'],
            'predicted_away_score': prediction['away_score'],
            'predicted_score': prediction['predicted_score'],
            'predicted_spread': prediction['predicted_spread'],
            'win_prob': prediction['win_probability'],
            'away_win_prob': prediction['away_win_probability'],
            'tie_prob': prediction['tie_probability'],
            'actual_home_score': home_score,
            'actual_away_score': away_score,
            'actual_total': home_score + away_score if is_completed else np.nan,
            'actual_spread': home_score - away_score if is_completed else np.nan,
            'actual_winner': actual_winner,
            'winner': model_pick,
            'model_pick': model_pick,
            'is_completed': is_completed,
            'spread_line': game.get('spread_line', np.nan),
            'total_line': game.get('total_line', np.nan)
        })
    return pd.DataFrame(predictions)


if __name__ == "__main__":
    result_df = predict_schedule(load_schedule())
    print("\n--- Top 5 Predictions ---")
    top_results = result_df.nlargest(5, 'win_prob')
    print(top_results[
        ['home_team', 'away_team', 'predicted_score', 'win_prob', 'model_pick']
    ].to_string(index=False))
    result_df.to_csv('nfl_simulation_with_strength.csv', index=False)
    print("\nResults saved to nfl_simulation_with_strength.csv")