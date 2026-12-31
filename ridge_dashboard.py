"""Streamlit dashboard for NFL Ridge regression projections."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import forest_classifier as predictor
import ridge_regression
from team_display import (
    calculate_team_records,
    load_team_info,
    render_team_legend,
    team_label,
)


st.set_page_config(
    page_title="NFL Ridge Predictor",
    page_icon="🏈",
    layout="wide"
)


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading NFL schedule data...")
def load_games(seasons):
    """Build history-only model features for the selected seasons."""
    return predictor.build_game_features(predictor.load_schedule(seasons))


@st.cache_data(show_spinner="Training and evaluating Ridge models...")
def analyze_games(seasons, alpha):
    """Return holdout evaluation and projections for the selected data."""
    games = load_games(seasons)
    metrics, holdout, upcoming, coefficients = ridge_regression.analyze_games(
        games,
        alpha
    )
    return games, metrics, holdout, upcoming, coefficients


def add_identity_line(fig, actual, predicted):
    """Add a y=x reference line to an actual-versus-predicted plot."""
    low = float(min(actual.min(), predicted.min()))
    high = float(max(actual.max(), predicted.max()))
    fig.add_shape(
        type="line",
        x0=low,
        y0=low,
        x1=high,
        y1=high,
        line={"color": "#f28e2b", "dash": "dash"}
    )
    return fig


def filter_games(data, weeks, teams):
    """Filter rows by the selected weeks and teams."""
    selected = data.copy()
    if weeks:
        selected = selected.loc[selected["week"].isin(weeks)]
    if teams:
        selected = selected.loc[
            selected["home_team"].isin(teams)
            | selected["away_team"].isin(teams)
        ]
    return selected


st.title("🏈 NFL Ridge Regression")
st.caption(
    "Regularized score projections from historical team performance, "
    "with chronological holdout validation."
)

available_seasons = list(range(2024, 2027))
with st.sidebar:
    st.header("Model settings")
    seasons = st.multiselect(
        "Seasons",
        available_seasons,
        default=available_seasons,
        key="ridge_seasons"
    )
    alpha = st.number_input(
        "Ridge regularization (alpha)",
        min_value=0.01,
        max_value=1000.0,
        value=1.0,
        step=0.5,
        help="Higher values shrink model coefficients more strongly."
    )

if not seasons:
    st.warning("Select at least one season to load model analysis.")
    st.stop()

try:
    games, metrics, holdout, upcoming, coefficients = analyze_games(
        tuple(sorted(seasons)),
        alpha
    )
except ValueError as exc:
    st.error(f"Unable to evaluate this selection: {exc}")
    st.stop()

team_info = load_team_info()
team_records = calculate_team_records(games.loc[games["season"].isin(seasons)])
with st.sidebar:
    selected_weeks = st.multiselect(
        "Weeks",
        sorted(
            games.loc[games["season"].isin(seasons), "week"]
            .dropna().astype(int).unique().tolist()
        ),
        key="ridge_weeks"
    )
    selected_teams = st.multiselect(
        "Teams",
        sorted(
            set(games["home_team"].dropna())
            | set(games["away_team"].dropna())
        ),
        format_func=lambda team: team_label(team, team_info, team_records),
        key="ridge_teams"
    )

holdout = filter_games(holdout, selected_weeks, selected_teams)
upcoming = filter_games(upcoming, selected_weeks, selected_teams)
completed = filter_games(
    games.dropna(subset=["home_score", "away_score"]),
    selected_weeks,
    selected_teams
)

if holdout.empty:
    selected_total_mae = selected_baseline_total_mae = np.nan
    selected_result_mae = selected_baseline_result_mae = np.nan
else:
    selected_total_mae = (
        holdout["total_points"] - holdout["predicted_total_points"]
    ).abs().mean()
    selected_baseline_total_mae = (
        holdout["total_points"] - holdout["baseline_total_points"]
    ).abs().mean()
    selected_result_mae = (
        holdout["result"] - holdout["predicted_result"]
    ).abs().mean()
    selected_baseline_result_mae = (
        holdout["result"] - holdout["baseline_result"]
    ).abs().mean()

displayed_teams = set()
for frame in (holdout, upcoming, completed):
    for column in ("home_team", "away_team"):
        if column in frame:
            displayed_teams.update(frame[column].dropna().unique())
render_team_legend(displayed_teams, team_info, team_records)

metric_columns = st.columns(5)
metric_columns[0].metric("Upcoming games", f"{len(upcoming):,}")
metric_columns[1].metric("Completed games", f"{len(completed):,}")
metric_columns[2].metric(
    "Holdout total MAE",
    f"{selected_total_mae:.2f}" if pd.notna(selected_total_mae) else "N/A"
)
metric_columns[3].metric(
    "Baseline total MAE",
    f"{selected_baseline_total_mae:.2f}"
    if pd.notna(selected_baseline_total_mae) else "N/A"
)
metric_columns[4].metric(
    "Holdout margin MAE",
    f"{selected_result_mae:.2f}" if pd.notna(selected_result_mae) else "N/A"
)
st.caption(
    f"Chronological holdout begins {metrics['cutoff_date']:%b %d, %Y}; "
    f"{metrics['training_games']:,} training games and "
    f"{metrics['holdout_games']:,} holdout games before filters."
)

slate_tab, validation_tab, coefficients_tab = st.tabs(
    ["Upcoming slate", "Model validation", "Ridge coefficients"]
)

with slate_tab:
    if upcoming.empty:
        st.info("There are no upcoming games in this selection.")
    else:
        slate = upcoming.copy()
        slate["matchup"] = (
            slate["away_team"].map(
                lambda team: team_label(team, team_info, team_records)
            )
            + " @ "
            + slate["home_team"].map(
                lambda team: team_label(team, team_info, team_records)
            )
        )
        fig = go.Figure()
        for column, label, color in (
            ("predicted_away_score", "Away projected points", "#f28e2b"),
            ("predicted_home_score", "Home projected points", "#35a878"),
        ):
            fig.add_trace(go.Bar(
                x=slate["matchup"],
                y=slate[column],
                name=label,
                marker_color=color
            ))
        fig.update_layout(
            barmode="group",
            title="Projected score by matchup",
            xaxis_title="Matchup",
            yaxis_title="Projected points",
            xaxis_tickangle=-45,
            template="plotly_dark"
        )
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displaylogo": False}
        )
        st.dataframe(
            slate[
                [
                    "gameday", "week", "away_team", "home_team",
                    "predicted_away_score", "predicted_home_score",
                    "predicted_total_points", "predicted_result",
                    "predicted_winner"
                ]
            ].sort_values(["gameday", "week"]).assign(
                away_team=lambda data: data["away_team"].map(
                    lambda team: team_label(team, team_info, team_records)
                ),
                home_team=lambda data: data["home_team"].map(
                    lambda team: team_label(team, team_info, team_records)
                ),
                predicted_winner=lambda data: data["predicted_winner"].map(
                    lambda team: (
                        team_label(team, team_info, team_records)
                        if team in team_info["team_abbr"].values else team
                    )
                ),
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "gameday": st.column_config.DateColumn("Date"),
                "predicted_away_score": st.column_config.NumberColumn(
                    "Away points", format="%.1f"
                ),
                "predicted_home_score": st.column_config.NumberColumn(
                    "Home points", format="%.1f"
                ),
                "predicted_total_points": st.column_config.NumberColumn(
                    "Projected total", format="%.1f"
                ),
                "predicted_result": st.column_config.NumberColumn(
                    "Home margin", format="%+.1f"
                ),
            }
        )

with validation_tab:
    if holdout.empty:
        st.info("No holdout games match the selected filters.")
    else:
        left, right = st.columns(2)
        for column, label, target in (
            (left, "Combined game points", "total_points"),
            (right, "Home point margin", "result"),
        ):
            prediction = (
                "predicted_total_points"
                if target == "total_points"
                else "predicted_result"
            )
            fig = px.scatter(
                holdout,
                x=target,
                y=prediction,
                color="season",
                hover_data=["week", "home_team", "away_team"],
                labels={
                    target: f"Actual {label.lower()}",
                    prediction: f"Predicted {label.lower()}"
                },
                title=f"Holdout: actual vs. predicted {label.lower()}"
            )
            add_identity_line(fig, holdout[target], holdout[prediction])
            fig.update_layout(template="plotly_dark")
            column.plotly_chart(
                fig,
                width="stretch",
                config={"displaylogo": False}
            )

        st.metric(
            "Baseline home-margin MAE",
            f"{selected_baseline_result_mae:.2f}"
            if pd.notna(selected_baseline_result_mae) else "N/A",
            help="Predicts the mean home margin from the training portion."
        )
        st.dataframe(
            holdout[
                [
                    "gameday", "week", "away_team", "home_team",
                    "total_points", "predicted_total_points",
                    "result", "predicted_result"
                ]
            ].sort_values(["gameday", "week"]).assign(
                away_team=lambda data: data["away_team"].map(
                    lambda team: team_label(team, team_info, team_records)
                ),
                home_team=lambda data: data["home_team"].map(
                    lambda team: team_label(team, team_info, team_records)
                ),
            ),
            width="stretch",
            hide_index=True
        )

with coefficients_tab:
    coefficient_fig = px.bar(
        coefficients.melt(
            id_vars="feature",
            var_name="target",
            value_name="coefficient"
        ),
        x="coefficient",
        y="feature",
        color="target",
        barmode="group",
        orientation="h",
        title="Standardized Ridge coefficients",
        labels={"feature": "Input feature", "target": "Target"}
    )
    coefficient_fig.update_layout(template="plotly_dark")
    st.plotly_chart(
        coefficient_fig,
        width="stretch",
        config={"displaylogo": False}
    )
    st.caption(
        "Coefficients are for standardized inputs; their sign indicates "
        "direction, and their size reflects association after regularization."
    )
