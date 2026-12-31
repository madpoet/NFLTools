"""Streamlit dashboard for NFL penalties and penalty yards by team and game."""

import datetime

import nflreadpy as nfl
import numpy as np
import pandas as pd
import plotly.express as px
import polars as pl
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import brier_score_loss, mean_absolute_error

from team_display import (
    calculate_team_records,
    load_team_info,
    render_team_legend,
    team_color,
    team_label,
)


TEAM_FEATURE_COLUMNS = [
    "week",
    "is_home",
    "team_recent_penalties",
    "team_recent_yards",
    "team_games_played",
    "opponent_recent_penalties",
    "opponent_recent_yards",
    "opponent_games_played",
]
GAME_FEATURE_COLUMNS = [
    f"{side}_{feature}"
    for side in ("home", "away")
    for feature in TEAM_FEATURE_COLUMNS
]


st.set_page_config(
    page_title="NFL Penalty Dashboard",
    page_icon="🏈",
    layout="wide"
)


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading and summarizing play-by-play...")
def load_penalty_summary(seasons):
    """Aggregate penalty flags and yards by season, game, and penalized team."""
    pbp = nfl.load_pbp(list(seasons))
    required_columns = {
        "season",
        "week",
        "game_id",
        "home_team",
        "away_team",
        "penalty",
        "penalty_yards",
        "penalty_team",
    }
    missing_columns = required_columns.difference(pbp.columns)
    if missing_columns:
        raise ValueError(
            "Play-by-play data is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    play_columns = sorted(required_columns)
    games = (
        pbp.select(["season", "week", "game_id", "home_team", "away_team"])
        .filter(
            pl.col("game_id").is_not_null()
            & pl.col("home_team").is_not_null()
            & pl.col("away_team").is_not_null()
        )
        .unique(subset=["season", "game_id"], keep="first")
    )
    penalty_plays = pbp.select(play_columns).filter(
        pl.col("penalty").eq(1) & pl.col("penalty_team").is_not_null()
    )
    team_penalties = (
        penalty_plays
        .group_by(["season", "week", "game_id", "penalty_team"])
        .agg(
            pl.col("penalty").sum().alias("penalties"),
            pl.col("penalty_yards").sum().alias("penalty_yards"),
        )
        .rename({"penalty_team": "team"})
    )
    home_teams = games.select(
        "season",
        "week",
        "game_id",
        pl.col("home_team").alias("team"),
        pl.col("away_team").alias("opponent"),
    )
    away_teams = games.select(
        "season",
        "week",
        "game_id",
        pl.col("away_team").alias("team"),
        pl.col("home_team").alias("opponent"),
    )
    return (
        pl.concat([home_teams, away_teams])
        .join(
            team_penalties,
            on=["season", "week", "game_id", "team"],
            how="left"
        )
        .with_columns(
            pl.col("penalties").fill_null(0),
            pl.col("penalty_yards").fill_null(0),
        )
        .sort(["season", "week", "game_id", "team"])
        .to_pandas()
    )


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading NFL schedules...")
def load_schedule(seasons):
    """Load schedule dates, matchups, and completed-game status."""
    return nfl.load_schedules(list(seasons)).to_pandas()


def build_penalty_forecast_features(schedule, penalty_summary):
    """Build team- and game-level features using only earlier game dates."""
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
    games = games.drop_duplicates("game_id", keep="last")
    games["game_complete"] = (
        games["home_score"].notna() & games["away_score"].notna()
    )

    metadata = [
        "game_id", "season", "week", "gameday", "home_team", "away_team",
        "home_score", "away_score", "game_complete",
    ]
    home_sides = games[metadata].copy()
    home_sides["team"] = home_sides["home_team"]
    home_sides["opponent"] = home_sides["away_team"]
    home_sides["is_home"] = 1
    away_sides = games[metadata].copy()
    away_sides["team"] = away_sides["away_team"]
    away_sides["opponent"] = away_sides["home_team"]
    away_sides["is_home"] = 0
    sides = pd.concat([home_sides, away_sides], ignore_index=True)

    outcomes = penalty_summary[
        ["game_id", "team", "penalties", "penalty_yards"]
    ].drop_duplicates(["game_id", "team"])
    sides = sides.merge(
        outcomes,
        on=["game_id", "team"],
        how="left",
        validate="one_to_one",
    )

    team_history = {}
    league_penalties = 0.0
    league_yards = 0.0
    league_team_games = 0
    feature_rows = []
    for _, same_day in sides.groupby("gameday", sort=True):
        date_rows = []
        for row in same_day.itertuples(index=False):
            team_games = team_history.get(row.team, [])
            opponent_games = team_history.get(row.opponent, [])
            team_recent = np.asarray(team_games[-5:], dtype=float).reshape(-1, 2)
            opponent_recent = np.asarray(
                opponent_games[-5:],
                dtype=float,
            ).reshape(-1, 2)
            team_recent_penalties = (
                float(team_recent[:, 0].mean())
                if team_recent.size
                else (
                    league_penalties / league_team_games
                    if league_team_games else 6.0
                )
            )
            team_recent_yards = (
                float(team_recent[:, 1].mean())
                if team_recent.size
                else (
                    league_yards / league_team_games
                    if league_team_games else 48.0
                )
            )
            opponent_recent_penalties = (
                float(opponent_recent[:, 0].mean())
                if opponent_recent.size
                else (
                    league_penalties / league_team_games
                    if league_team_games else 6.0
                )
            )
            opponent_recent_yards = (
                float(opponent_recent[:, 1].mean())
                if opponent_recent.size
                else (
                    league_yards / league_team_games
                    if league_team_games else 48.0
                )
            )
            feature_row = {
                "game_id": row.game_id,
                "season": row.season,
                "week": row.week,
                "gameday": row.gameday,
                "team": row.team,
                "opponent": row.opponent,
                "is_home": row.is_home,
                "game_complete": row.game_complete,
                "penalties": row.penalties,
                "penalty_yards": row.penalty_yards,
                "team_recent_penalties": team_recent_penalties,
                "team_recent_yards": team_recent_yards,
                "team_games_played": len(team_games),
                "opponent_recent_penalties": opponent_recent_penalties,
                "opponent_recent_yards": opponent_recent_yards,
                "opponent_games_played": len(opponent_games),
            }
            feature_rows.append(feature_row)
            date_rows.append(row)

        # Do not let any outcome from a date influence another game on that date.
        for _, same_day_game in pd.DataFrame(date_rows).groupby(
            "game_id", sort=False
        ):
            if (
                not same_day_game["game_complete"].all()
                or same_day_game[["penalties", "penalty_yards"]].isna().any().any()
            ):
                continue
            for game_row in same_day_game.itertuples(index=False):
                team_history.setdefault(game_row.team, []).append(
                    (float(game_row.penalties), float(game_row.penalty_yards))
                )
                league_penalties += float(game_row.penalties)
                league_yards += float(game_row.penalty_yards)
                league_team_games += 1

    team_features = pd.DataFrame(feature_rows)
    game_metadata = games[metadata].copy()
    home_features = (
        team_features.loc[team_features["is_home"].eq(1)]
        .set_index("game_id")[TEAM_FEATURE_COLUMNS]
        .add_prefix("home_")
    )
    away_features = (
        team_features.loc[team_features["is_home"].eq(0)]
        .set_index("game_id")[TEAM_FEATURE_COLUMNS]
        .add_prefix("away_")
    )
    game_features = (
        game_metadata.set_index("game_id")
        .join(home_features)
        .join(away_features)
        .reset_index()
    )
    actual_totals = (
        team_features.dropna(subset=["penalties", "penalty_yards"])
        .groupby("game_id", as_index=False)
        .agg(
            total_penalties=("penalties", "sum"),
            total_penalty_yards=("penalty_yards", "sum"),
            team_sides=("team", "nunique"),
        )
    )
    game_features = game_features.merge(
        actual_totals.loc[actual_totals["team_sides"].eq(2)].drop(
            columns="team_sides"
        ),
        on="game_id",
        how="left",
        validate="one_to_one",
    )
    return team_features, game_features


def make_penalty_regressor():
    """Create a regularized random-forest regressor for team-game totals."""
    return RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )


def make_over_classifier():
    """Create a classifier for whether a game's penalties exceed the line."""
    return RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def fit_penalty_regressors(training_rows):
    """Fit count and yard regressors to completed team-game rows."""
    models = {}
    for target in ("penalties", "penalty_yards"):
        model = make_penalty_regressor()
        model.fit(training_rows[TEAM_FEATURE_COLUMNS], training_rows[target])
        models[target] = model
    return models


def evaluate_penalty_forecasts(team_features, game_features):
    """Evaluate predictions on a chronological, game-date holdout."""
    completed_teams = team_features.dropna(
        subset=["penalties", "penalty_yards"]
    ).copy()
    completed_games = game_features.dropna(
        subset=["total_penalties", "total_penalty_yards"]
    ).copy()
    dates = completed_games["gameday"].drop_duplicates().sort_values().tolist()
    if len(dates) < 2:
        raise ValueError("At least two completed game dates are required")

    split_index = min(max(int(len(dates) * 0.8), 1), len(dates) - 1)
    cutoff = dates[split_index]
    training_teams = completed_teams.loc[
        completed_teams["gameday"] < cutoff
    ]
    holdout_teams = completed_teams.loc[
        completed_teams["gameday"] >= cutoff
    ]
    training_games = completed_games.loc[
        completed_games["gameday"] < cutoff
    ]
    holdout_games = completed_games.loc[
        completed_games["gameday"] >= cutoff
    ]
    if training_teams.empty or holdout_teams.empty or training_games.empty:
        raise ValueError("Unable to create a chronological train/holdout split")

    regressors = fit_penalty_regressors(training_teams)
    predicted_penalties = np.maximum(
        regressors["penalties"].predict(holdout_teams[TEAM_FEATURE_COLUMNS]),
        0,
    )
    predicted_yards = np.maximum(
        regressors["penalty_yards"].predict(
            holdout_teams[TEAM_FEATURE_COLUMNS]
        ),
        0,
    )
    metrics = {
        "cutoff_date": cutoff,
        "training_games": len(training_games),
        "holdout_games": len(holdout_games),
        "penalties_mae": mean_absolute_error(
            holdout_teams["penalties"], predicted_penalties
        ),
        "penalties_baseline_mae": mean_absolute_error(
            holdout_teams["penalties"],
            holdout_teams["team_recent_penalties"],
        ),
        "yards_mae": mean_absolute_error(
            holdout_teams["penalty_yards"], predicted_yards
        ),
        "yards_baseline_mae": mean_absolute_error(
            holdout_teams["penalty_yards"],
            holdout_teams["team_recent_yards"],
        ),
    }

    over_line = float(training_games["total_penalties"].mean())
    over_target = training_games["total_penalties"].gt(over_line).astype(int)
    classifier = None
    if over_target.nunique() == 2:
        classifier = make_over_classifier()
        classifier.fit(training_games[GAME_FEATURE_COLUMNS], over_target)
        probabilities = classifier.predict_proba(
            holdout_games[GAME_FEATURE_COLUMNS]
        )[:, list(classifier.classes_).index(1)]
        baseline_probability = float(over_target.mean())
        actual_over = (
            holdout_games["total_penalties"].gt(over_line).astype(int)
        )
        metrics["over_line"] = over_line
        metrics["over_brier"] = brier_score_loss(actual_over, probabilities)
        metrics["over_baseline_brier"] = brier_score_loss(
            actual_over,
            np.full(len(actual_over), baseline_probability),
        )
    else:
        metrics["over_line"] = over_line
        metrics["over_brier"] = None
        metrics["over_baseline_brier"] = None

    metrics["over_classifier"] = classifier
    return metrics


def predict_upcoming_penalties(team_features, game_features, today):
    """Predict scheduled future game counts, yards, and over-line chances."""
    completed_teams = team_features.dropna(
        subset=["penalties", "penalty_yards"]
    )
    completed_games = game_features.dropna(subset=["total_penalties"])
    future = game_features.loc[
        game_features["total_penalties"].isna()
        & game_features["gameday"].ge(today)
    ].copy()
    if future.empty:
        return future
    regressors = fit_penalty_regressors(completed_teams)
    future_sides = team_features.loc[
        team_features["game_id"].isin(future["game_id"])
    ].copy()
    for target in ("penalties", "penalty_yards"):
        future_sides[f"predicted_{target}"] = np.maximum(
            regressors[target].predict(future_sides[TEAM_FEATURE_COLUMNS]),
            0,
        )
    side_predictions = future_sides.pivot(
        index="game_id",
        columns="is_home",
        values=["predicted_penalties", "predicted_penalty_yards"],
    )
    future["predicted_home_penalties"] = side_predictions[
        ("predicted_penalties", 1)
    ].reindex(future["game_id"]).to_numpy()
    future["predicted_away_penalties"] = side_predictions[
        ("predicted_penalties", 0)
    ].reindex(future["game_id"]).to_numpy()
    future["predicted_home_yards"] = side_predictions[
        ("predicted_penalty_yards", 1)
    ].reindex(future["game_id"]).to_numpy()
    future["predicted_away_yards"] = side_predictions[
        ("predicted_penalty_yards", 0)
    ].reindex(future["game_id"]).to_numpy()
    future["predicted_total_penalties"] = (
        future["predicted_home_penalties"]
        + future["predicted_away_penalties"]
    )
    future["predicted_total_yards"] = (
        future["predicted_home_yards"] + future["predicted_away_yards"]
    )

    over_line = float(completed_games["total_penalties"].mean())
    over_target = completed_games["total_penalties"].gt(over_line).astype(int)
    if over_target.nunique() == 2:
        classifier = make_over_classifier()
        classifier.fit(completed_games[GAME_FEATURE_COLUMNS], over_target)
        future["probability_over_line"] = classifier.predict_proba(
            future[GAME_FEATURE_COLUMNS]
        )[:, list(classifier.classes_).index(1)]
    else:
        future["probability_over_line"] = np.nan
    future["over_line"] = over_line
    return future


st.title("🏈 NFL Penalty Dashboard")
st.caption(
    "Explore penalty counts and penalty yards, summarized for each "
    "team in each game from nflreadpy play-by-play data."
)

current_year = datetime.datetime.now().year
available_seasons = list(range(1999, current_year + 1))
default_seasons = [
    season for season in (current_year - 2, current_year - 1, current_year)
    if season in available_seasons
]

with st.sidebar:
    st.header("Filters")
    selected_seasons = st.multiselect(
        "Seasons",
        available_seasons,
        default=default_seasons,
        key="penalty_seasons"
    )

if not selected_seasons:
    st.warning("Select at least one season to load play-by-play data.")
    st.stop()

penalty_summary = load_penalty_summary(tuple(sorted(selected_seasons)))
if penalty_summary.empty:
    st.warning("No penalty records were found for the selected seasons.")
    st.stop()

team_options = sorted(penalty_summary["team"].dropna().unique().tolist())
team_info = load_team_info()
schedule = load_schedule(tuple(sorted(selected_seasons)))
team_records = calculate_team_records(schedule)
week_options = sorted(
    penalty_summary["week"].dropna().astype(int).unique().tolist()
)
with st.sidebar:
    selected_teams = st.multiselect(
        "Teams",
        team_options,
        format_func=lambda team: team_label(team, team_info, team_records),
        help="Leave empty to include every team.",
        key="penalty_teams"
    )
    selected_weeks = st.multiselect(
        "Weeks",
        week_options,
        help="Leave empty to include every week.",
        key="penalty_weeks"
    )

filtered = penalty_summary.loc[
    penalty_summary["season"].isin(selected_seasons)
].copy()
if selected_teams:
    filtered = filtered.loc[filtered["team"].isin(selected_teams)]
if selected_weeks:
    filtered = filtered.loc[filtered["week"].isin(selected_weeks)]

if filtered.empty:
    st.warning("No penalty records match the selected filters.")
    st.stop()

displayed_teams = set(filtered["team"]) | set(filtered["opponent"])
render_team_legend(displayed_teams, team_info, team_records)
team_color_map = {
    team: team_color(team, team_info)
    for team in displayed_teams
}

total_penalties = int(filtered["penalties"].sum())
total_penalty_yards = int(filtered["penalty_yards"].sum())
game_team_rows = len(filtered)
games = filtered["game_id"].nunique()
yards_per_penalty = (
    total_penalty_yards / total_penalties if total_penalties else 0.0
)

metrics = st.columns(4)
metrics[0].metric("Penalties", f"{total_penalties:,}")
metrics[1].metric("Penalty yards", f"{total_penalty_yards:,}")
metrics[2].metric("Yards per penalty", f"{yards_per_penalty:.1f}")
metrics[3].metric("Games", f"{games:,}")
st.caption(
    f"Showing {game_team_rows:,} team-game summaries across "
    f"{len(selected_seasons)} selected season(s)."
)

team_totals = (
    filtered.groupby("team", as_index=False)
    .agg(
        penalties=("penalties", "sum"),
        penalty_yards=("penalty_yards", "sum"),
        team_games=("game_id", "nunique")
    )
)
team_totals["penalties_per_game"] = (
    team_totals["penalties"] / team_totals["team_games"]
)
team_totals["yards_per_game"] = (
    team_totals["penalty_yards"] / team_totals["team_games"]
)
team_totals = team_totals.sort_values("penalty_yards", ascending=False)

overview_tab, game_tab, comparison_tab, forecast_tab = st.tabs(
    ["Team overview", "Game detail", "Compare a game", "Forecast"]
)
with overview_tab:
    penalty_chart, yard_chart = st.columns(2)
    with penalty_chart:
        penalties_figure = px.bar(
            team_totals.sort_values("penalties", ascending=False),
            x="team",
            y="penalties",
            color="team",
            color_discrete_map=team_color_map,
            hover_data=["team_games", "penalties_per_game"],
            labels={
                "team": "Team",
                "penalties": "Penalties",
                "team_games": "Team-games",
                "penalties_per_game": "Penalties per game",
            },
            title="Total penalties by team"
        )
        penalties_figure.update_layout(
            template="plotly_white",
            showlegend=False,
            xaxis_title="Team",
            margin={"l": 25, "r": 15, "t": 60, "b": 35}
        )
        st.plotly_chart(penalties_figure, width="stretch")

    with yard_chart:
        yards_figure = px.bar(
            team_totals,
            x="team",
            y="penalty_yards",
            color="team",
            color_discrete_map=team_color_map,
            hover_data=["team_games", "yards_per_game"],
            labels={
                "team": "Team",
                "penalty_yards": "Penalty yards",
                "team_games": "Team-games",
                "yards_per_game": "Penalty yards per game",
            },
            title="Total penalty yards by team"
        )
        yards_figure.update_layout(
            template="plotly_white",
            showlegend=False,
            xaxis_title="Team",
            margin={"l": 25, "r": 15, "t": 60, "b": 35}
        )
        st.plotly_chart(yards_figure, width="stretch")

    st.subheader("Team totals and per-game rates")
    team_totals_display = team_totals.copy()
    team_totals_display["team"] = team_totals_display["team"].map(
        lambda team: team_label(team, team_info, team_records)
    )
    st.dataframe(
        team_totals_display.rename(columns={
            "team": "Team",
            "penalties": "Penalties",
            "penalty_yards": "Penalty yards",
            "team_games": "Team-games",
            "penalties_per_game": "Penalties per game",
            "yards_per_game": "Penalty yards per game",
        }),
        width="stretch",
        hide_index=True,
        column_config={
            "Penalties per game": st.column_config.NumberColumn(format="%.2f"),
            "Penalty yards per game": st.column_config.NumberColumn(format="%.2f"),
        }
    )

with game_tab:
    st.subheader("Weekly penalty totals")
    weekly_totals = (
        filtered.groupby(["season", "week"], as_index=False)
        .agg(
            penalties=("penalties", "sum"),
            penalty_yards=("penalty_yards", "sum")
        )
        .sort_values(["season", "week"])
    )
    metric_to_plot = st.selectbox(
        "Weekly metric",
        ["Penalties", "Penalty yards"],
        key="penalty_weekly_metric"
    )
    metric_column = (
        "penalties" if metric_to_plot == "Penalties" else "penalty_yards"
    )
    weekly_figure = px.line(
        weekly_totals,
        x="week",
        y=metric_column,
        color="season",
        markers=True,
        labels={
            "week": "Week",
            metric_column: metric_to_plot,
            "season": "Season"
        },
        title=f"{metric_to_plot} by week"
    )
    weekly_figure.update_layout(
        template="plotly_white",
        xaxis={"dtick": 1},
        margin={"l": 25, "r": 15, "t": 60, "b": 35}
    )
    st.plotly_chart(weekly_figure, width="stretch")

    st.subheader("Penalties by game and team")
    game_detail = filtered.sort_values(
        ["season", "week", "game_id", "team"],
        ascending=[False, True, True, True]
    ).rename(columns={
        "season": "Season",
        "week": "Week",
        "game_id": "Game",
        "team": "Team",
        "opponent": "Opponent",
        "penalties": "Penalties",
        "penalty_yards": "Penalty yards",
    })
    for column in ("Team", "Opponent"):
        game_detail[column] = game_detail[column].map(
            lambda team: team_label(team, team_info, team_records)
        )
    st.dataframe(
        game_detail[
            [
                "Season",
                "Week",
                "Game",
                "Team",
                "Opponent",
                "Penalties",
                "Penalty yards",
            ]
        ],
        width="stretch",
        hide_index=True
    )

with comparison_tab:
    comparison_games = penalty_summary.loc[
        penalty_summary["season"].isin(selected_seasons)
    ]
    if selected_weeks:
        comparison_games = comparison_games.loc[
            comparison_games["week"].isin(selected_weeks)
        ]
    if selected_teams:
        comparison_games = comparison_games.loc[
            comparison_games["team"].isin(selected_teams)
        ]
    game_options = (
        comparison_games[
            [
                "season",
                "week",
                "game_id",
                "team",
                "opponent",
            ]
        ]
        .drop_duplicates(subset=["game_id"])
        .copy()
    )
    game_labels = {
        row.game_id: (
            f"{int(row.season)} Week {int(row.week)}: "
            f"{team_label(row.team, team_info, team_records)} vs "
            f"{team_label(row.opponent, team_info, team_records)}"
        )
        for row in game_options.itertuples(index=False)
    }
    game_ids = list(game_labels)
    selected_game_id = st.selectbox(
        "Game",
        game_ids,
        format_func=game_labels.__getitem__,
        key="penalty_comparison_game"
    )
    matchup = penalty_summary.loc[
        penalty_summary["game_id"].eq(selected_game_id)
    ].sort_values("team")
    if len(matchup) != 2:
        st.error(
            f"Expected two team summaries for {game_labels[selected_game_id]}, "
            f"but found {len(matchup)}."
        )
        st.stop()

    first_team, second_team = matchup.iloc[0], matchup.iloc[1]
    first_team_label = team_label(
        first_team["team"], team_info, team_records
    )
    second_team_label = team_label(
        second_team["team"], team_info, team_records
    )
    comparison_penalties, comparison_yards = st.columns(2)
    with comparison_penalties:
        st.subheader("Penalties")
        first_delta = int(first_team["penalties"] - second_team["penalties"])
        second_delta = -first_delta
        st.metric(
            first_team_label,
            f"{int(first_team['penalties'])}",
            delta=f"{first_delta:+d} vs {second_team_label}",
            delta_color="inverse"
        )
        st.metric(
            second_team_label,
            f"{int(second_team['penalties'])}",
            delta=f"{second_delta:+d} vs {first_team_label}",
            delta_color="inverse"
        )
        penalty_comparison_figure = px.bar(
            matchup,
            x="penalties",
            y="team",
            color="team",
            color_discrete_map=team_color_map,
            orientation="h",
            text="penalties",
            labels={"penalties": "Penalties", "team": "Team"},
            title="Penalty count by team"
        )
        penalty_comparison_figure.update_layout(
            template="plotly_white",
            showlegend=False,
            margin={"l": 20, "r": 15, "t": 60, "b": 35}
        )
        st.plotly_chart(penalty_comparison_figure, width="stretch")

    with comparison_yards:
        st.subheader("Penalty yards")
        first_yard_delta = int(
            first_team["penalty_yards"] - second_team["penalty_yards"]
        )
        second_yard_delta = -first_yard_delta
        st.metric(
            first_team_label,
            f"{int(first_team['penalty_yards'])}",
            delta=f"{first_yard_delta:+d} vs {second_team_label}",
            delta_color="inverse"
        )
        st.metric(
            second_team_label,
            f"{int(second_team['penalty_yards'])}",
            delta=f"{second_yard_delta:+d} vs {first_team_label}",
            delta_color="inverse"
        )
        yard_comparison_figure = px.bar(
            matchup,
            x="penalty_yards",
            y="team",
            color="team",
            color_discrete_map=team_color_map,
            orientation="h",
            text="penalty_yards",
            labels={"penalty_yards": "Penalty yards", "team": "Team"},
            title="Penalty yards by team"
        )
        yard_comparison_figure.update_layout(
            template="plotly_white",
            showlegend=False,
            margin={"l": 20, "r": 15, "t": 60, "b": 35}
        )
        st.plotly_chart(yard_comparison_figure, width="stretch")

with forecast_tab:
    st.subheader("Upcoming-game penalty forecasts")
    st.caption(
        "Random Forest models use each team's and opponent's previous five "
        "games. Features are built in date order, with same-day results held "
        "back until all games that date have been represented."
    )
    team_features, game_features = build_penalty_forecast_features(
        schedule,
        penalty_summary,
    )
    completed_game_count = int(
        game_features["total_penalties"].notna().sum()
    )
    if completed_game_count < 50:
        st.info(
            f"The selected seasons contain {completed_game_count} completed "
            "games with penalty data. Select at least 50 to train and evaluate "
            "the forecast model."
        )
    else:
        evaluation = evaluate_penalty_forecasts(
            team_features,
            game_features,
        )
        penalty_col, yards_col = st.columns(2)
        penalty_col.metric(
            "Holdout team-penalties MAE",
            f"{evaluation['penalties_mae']:.2f}",
            delta=(
                f"{evaluation['penalties_mae'] - evaluation['penalties_baseline_mae']:+.2f} "
                "vs recent-average baseline"
            ),
            delta_color="inverse",
        )
        yards_col.metric(
            "Holdout team-penalty-yards MAE",
            f"{evaluation['yards_mae']:.2f}",
            delta=(
                f"{evaluation['yards_mae'] - evaluation['yards_baseline_mae']:+.2f} "
                "vs recent-average baseline"
            ),
            delta_color="inverse",
        )
        st.caption(
            f"Chronological holdout starts {evaluation['cutoff_date']:%Y-%m-%d}; "
            f"{evaluation['training_games']:,} training games and "
            f"{evaluation['holdout_games']:,} holdout games. "
            "Negative MAE deltas mean the model improves on the recent-average baseline."
        )
        if evaluation["over_brier"] is None:
            st.info(
                "A Brier score is unavailable because the training data has "
                "only one outcome class for the over-penalty event."
            )
        else:
            brier_col, line_col = st.columns(2)
            brier_col.metric(
                "Holdout over-line Brier score",
                f"{evaluation['over_brier']:.3f}",
                delta=(
                    f"{evaluation['over_brier'] - evaluation['over_baseline_brier']:+.3f} "
                    "vs frequency baseline"
                ),
                delta_color="inverse",
            )
            line_col.metric(
                "Over-penalty line",
                f"{evaluation['over_line']:.1f} combined penalties",
            )
            st.caption(
                "The over line is the training-period mean game penalty count. "
                "The Brier score compares predicted probabilities with the "
                "actual over/under result; lower is better."
            )

        today = pd.Timestamp.now().normalize()
        forecasts = predict_upcoming_penalties(
            team_features,
            game_features,
            today,
        )
        if selected_weeks:
            forecasts = forecasts.loc[forecasts["week"].isin(selected_weeks)]
        if selected_teams:
            forecasts = forecasts.loc[
                forecasts["home_team"].isin(selected_teams)
                | forecasts["away_team"].isin(selected_teams)
            ]
        if forecasts.empty:
            st.info(
                "No upcoming scheduled games match the selected seasons, "
                "teams, and weeks."
            )
        else:
            forecasts = forecasts.sort_values(["gameday", "week"]).copy()
            forecasts["matchup"] = (
                forecasts["away_team"].map(
                    lambda team: team_label(team, team_info, team_records)
                )
                + " at "
                + forecasts["home_team"].map(
                    lambda team: team_label(team, team_info, team_records)
                )
            )
            forecast_figure = px.bar(
                forecasts,
                x="predicted_total_penalties",
                y="matchup",
                color="probability_over_line",
                orientation="h",
                hover_data=[
                    "gameday",
                    "predicted_total_yards",
                    "probability_over_line",
                ],
                labels={
                    "predicted_total_penalties": "Expected total penalties",
                    "matchup": "Matchup",
                    "probability_over_line": "Probability over line",
                    "gameday": "Date",
                    "predicted_total_yards": "Expected penalty yards",
                },
                title="Expected penalties and over-line probability",
                color_continuous_scale="RdYlGn_r",
            )
            forecast_figure.update_layout(
                template="plotly_white",
                yaxis={"categoryorder": "total ascending"},
                margin={"l": 25, "r": 15, "t": 60, "b": 35},
            )
            st.plotly_chart(forecast_figure, width="stretch")

            forecast_table = forecasts[
                [
                    "gameday",
                    "week",
                    "away_team",
                    "home_team",
                    "predicted_away_penalties",
                    "predicted_home_penalties",
                    "predicted_total_penalties",
                    "predicted_total_yards",
                    "over_line",
                    "probability_over_line",
                ]
            ].rename(columns={
                "gameday": "Date",
                "week": "Week",
                "away_team": "Away",
                "home_team": "Home",
                "predicted_away_penalties": "Away penalties",
                "predicted_home_penalties": "Home penalties",
                "predicted_total_penalties": "Expected total penalties",
                "predicted_total_yards": "Expected total penalty yards",
                "over_line": "Over line",
                "probability_over_line": "Probability over line",
            })
            for column in ("Away", "Home"):
                forecast_table[column] = forecast_table[column].map(
                    lambda team: team_label(team, team_info, team_records)
                )
            st.dataframe(
                forecast_table,
                width="stretch",
                hide_index=True,
                column_config={
                    "Date": st.column_config.DateColumn(format="YYYY-MM-DD"),
                    "Away penalties": st.column_config.NumberColumn(
                        format="%.1f"
                    ),
                    "Home penalties": st.column_config.NumberColumn(
                        format="%.1f"
                    ),
                    "Expected total penalties": st.column_config.NumberColumn(
                        format="%.1f"
                    ),
                    "Expected total penalty yards": st.column_config.NumberColumn(
                        format="%.1f"
                    ),
                    "Over line": st.column_config.NumberColumn(format="%.1f"),
                    "Probability over line": st.column_config.NumberColumn(
                        format="percent"
                    ),
                },
            )
