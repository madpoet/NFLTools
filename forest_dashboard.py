"""Streamlit dashboard for NFL historical results and future-game predictions."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import forest_classifier as predictor
from team_display import (
    calculate_team_records,
    load_team_info,
    render_team_legend,
    team_label,
)


st.set_page_config(
    page_title="NFL Forest Predictor",
    page_icon="🏈",
    layout="wide"
)


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading NFL schedule data...")
def load_schedule(seasons):
    """Fetch schedule rows for the selected seasons."""
    return predictor.load_schedule(seasons)


@st.cache_data(show_spinner="Building historical features and predictions...")
def analyze_schedule(seasons):
    """Build history-only features, holdout diagnostics, and future forecasts."""
    games = predictor.build_game_features(load_schedule(seasons))
    evaluation = predictor.evaluate_holdout(games, include_predictions=True)
    holdout = evaluation.pop("holdout_predictions")
    models = predictor.fit_models(
        games.dropna(subset=["home_score", "away_score"])
    )
    upcoming = predictor.predict_future_games(games, models)
    return games, holdout, upcoming, evaluation, models["regressor"].feature_importances_


def filter_games(data, seasons, weeks, teams):
    """Apply the dashboard's selected seasons, weeks, and teams."""
    selected = data.loc[data["season"].isin(seasons)].copy()
    if weeks:
        selected = selected.loc[selected["week"].isin(weeks)]
    if teams:
        selected = selected.loc[
            selected["home_team"].isin(teams)
            | selected["away_team"].isin(teams)
        ]
    return selected


def add_identity_line(fig, x_values, y_values):
    """Add a y=x reference line based on the displayed chart's values."""
    low = float(min(x_values.min(), y_values.min()))
    high = float(max(x_values.max(), y_values.max()))
    fig.add_shape(
        type="line",
        x0=low,
        y0=low,
        x1=high,
        y1=high,
        line={"color": "#f28e2b", "dash": "dash"}
    )
    return fig


st.title("🏈 NFL Forest Predictor")
st.caption(
    "Historical team scoring, walk-forward model evaluation, and upcoming "
    "game projections."
)

available_seasons = list(range(2024, 2027))
with st.sidebar:
    st.header("Filters")
    seasons = st.multiselect(
        "Seasons",
        available_seasons,
        default=available_seasons,
        key="forest_seasons"
    )

if not seasons:
    st.warning("Select at least one season to load the model analysis.")
    st.stop()

games, all_holdout, all_upcoming, all_evaluation, feature_importances = (
    analyze_schedule(tuple(sorted(seasons)))
)
team_info = load_team_info()
team_records = calculate_team_records(games.loc[games["season"].isin(seasons)])

with st.sidebar:
    selected_weeks = st.multiselect(
        "Weeks",
        sorted(
            games.loc[games["season"].isin(seasons), "week"]
            .dropna().astype(int).unique().tolist()
        ),
        key="forest_weeks"
    )
    selected_teams = st.multiselect(
        "Teams",
        sorted(
            set(games["home_team"].dropna())
            | set(games["away_team"].dropna())
        ),
        format_func=lambda team: team_label(team, team_info, team_records),
        key="forest_teams"
    )

holdout = filter_games(all_holdout, seasons, selected_weeks, selected_teams)
upcoming = filter_games(all_upcoming, seasons, selected_weeks, selected_teams)
historical = filter_games(games, seasons, selected_weeks, selected_teams)
completed = historical.dropna(subset=["home_score", "away_score"])

if not len(holdout) and not len(upcoming):
    st.warning("No games match the selected filters.")
    st.stop()

displayed_teams = set()
for frame in (holdout, upcoming, historical):
    for column in ("home_team", "away_team"):
        if column in frame:
            displayed_teams.update(frame[column].dropna().unique())
render_team_legend(displayed_teams, team_info, team_records)

if not holdout.empty:
    home_win = holdout["home_win_probability"]
    actual_home_win = holdout["outcome"].eq("home_win").astype(float)
    selected_total_mae = (
        holdout["predicted_total_points"] - holdout["total_points"]
    ).abs().mean()
    selected_result_mae = (
        holdout["predicted_result"] - holdout["result"]
    ).abs().mean()
    selected_accuracy = holdout["predicted_outcome"].eq(
        holdout["outcome"]
    ).mean()
    selected_brier = ((home_win - actual_home_win) ** 2).mean()
else:
    selected_total_mae = selected_result_mae = np.nan
    selected_accuracy = selected_brier = np.nan

metric_columns = st.columns(5)
metric_columns[0].metric("Upcoming games", f"{len(upcoming):,}")
metric_columns[1].metric("Completed games", f"{len(completed):,}")
metric_columns[2].metric(
    "Holdout total MAE",
    f"{selected_total_mae:.1f}" if pd.notna(selected_total_mae) else "N/A"
)
metric_columns[3].metric(
    "Holdout margin MAE",
    f"{selected_result_mae:.1f}" if pd.notna(selected_result_mae) else "N/A"
)
metric_columns[4].metric(
    "Holdout outcome accuracy",
    f"{selected_accuracy:.1%}" if pd.notna(selected_accuracy) else "N/A"
)

overview_tab, matchup_tab, validation_tab, team_tab = st.tabs(
    ["Upcoming slate", "Matchup explorer", "Model validation", "Team history"]
)

with overview_tab:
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
        probability_columns = [
            column for column in (
                "away_win_probability",
                "tie_probability",
                "home_win_probability"
            )
            if column in slate.columns
        ]
        slate = slate.sort_values("gameday")
        probability_plot = go.Figure()
        for column, label, color in (
            ("away_win_probability", "Away win", "#f28e2b"),
            ("tie_probability", "Tie", "#9aa7b4"),
            ("home_win_probability", "Home win", "#35a878"),
        ):
            if column in slate:
                probability_plot.add_trace(go.Bar(
                    x=slate[column],
                    y=slate["matchup"],
                    name=label,
                    orientation="h",
                    marker_color=color,
                    hovertemplate=f"{label}: %{{x:.1%}}<extra></extra>"
                ))
        probability_plot.update_layout(
            barmode="stack",
            title="Predicted game outcome probabilities",
            xaxis={"title": "Probability", "tickformat": ".0%", "range": [0, 1]},
            yaxis={"title": ""},
            template="plotly_dark",
            height=max(380, len(slate) * 28 + 120),
            margin={"l": 10, "r": 15, "t": 65, "b": 35},
            legend={"orientation": "h", "y": 1.08}
        )
        st.plotly_chart(
            probability_plot, width="stretch", config={"displaylogo": False}
        )

        score_plot = go.Figure()
        score_plot.add_trace(go.Bar(
            x=slate["matchup"],
            y=slate["predicted_away_score"],
            name="Away projected points",
            marker_color="#f28e2b"
        ))
        score_plot.add_trace(go.Bar(
            x=slate["matchup"],
            y=slate["predicted_home_score"],
            name="Home projected points",
            marker_color="#35a878"
        ))
        score_plot.update_layout(
            barmode="group",
            title="Projected score by matchup",
            xaxis_title="Matchup",
            yaxis_title="Projected points",
            template="plotly_dark",
            xaxis_tickangle=-45
        )
        st.plotly_chart(
            score_plot, width="stretch", config={"displaylogo": False}
        )

        st.dataframe(
            slate[
                [
                    "gameday", "week", "away_team", "home_team",
                    "predicted_away_score", "predicted_home_score",
                    "predicted_total_points", "predicted_result",
                    *probability_columns, "predicted_winner"
                ]
            ].assign(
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
                    "Projected home margin", format="%+.1f"
                ),
                "away_win_probability": st.column_config.NumberColumn(
                    "Away win", format="%.1%%"
                ),
                "tie_probability": st.column_config.NumberColumn(
                    "Tie", format="%.1%%"
                ),
                "home_win_probability": st.column_config.NumberColumn(
                    "Home win", format="%.1%%"
                )
            }
        )

with matchup_tab:
    if upcoming.empty:
        st.info("No upcoming matchups match these filters.")
    else:
        matchups = upcoming.reset_index(drop=True).copy()
        selected_game_index = st.selectbox(
            "Select matchup",
            matchups.index.tolist(),
            format_func=lambda index: (
                f"{matchups.iloc[index]['gameday']:%b %d, %Y} · "
                f"Week {matchups.iloc[index]['week']} · "
                f"{team_label(matchups.iloc[index]['away_team'], team_info, team_records)} @ "
                f"{team_label(matchups.iloc[index]['home_team'], team_info, team_records)}"
            )
        )
        game = matchups.iloc[selected_game_index]
        st.subheader(
            f"{team_label(game['away_team'], team_info, team_records)} @ "
            f"{team_label(game['home_team'], team_info, team_records)} "
            f"· {game['gameday']:%B %d, %Y}"
        )
        matchup_metrics = st.columns(4)
        matchup_metrics[0].metric(
            "Projected score",
            f"{team_label(game['away_team'], team_info, team_records)} "
            f"{game['predicted_away_score']:.1f} – "
            f"{team_label(game['home_team'], team_info, team_records)} "
            f"{game['predicted_home_score']:.1f}"
        )
        matchup_metrics[1].metric(
            "Away win",
            f"{game.get('away_win_probability', 0):.1%}"
        )
        matchup_metrics[2].metric(
            "Tie",
            f"{game.get('tie_probability', 0):.1%}"
        )
        matchup_metrics[3].metric(
            "Home win",
            f"{game.get('home_win_probability', 0):.1%}"
        )

        col_features, col_chance = st.columns(2)
        with col_features:
            comparison = pd.DataFrame({
                "Team": [
                    team_label(game["away_team"], team_info, team_records),
                    team_label(game["home_team"], team_info, team_records),
                ],
                "Points for / game": [
                    game["away_points_for_avg"],
                    game["home_points_for_avg"]
                ],
                "Points against / game": [
                    game["away_points_against_avg"],
                    game["home_points_against_avg"]
                ],
                "Historical total / game": [
                    game["away_total_points_avg"],
                    game["home_total_points_avg"]
                ],
                "Prior margin / game": [
                    game["away_result_avg"],
                    game["home_result_avg"]
                ],
                "Prior games": [
                    game["away_games_played"],
                    game["home_games_played"]
                ]
            })
            st.markdown("#### Historical team inputs")
            st.dataframe(comparison, hide_index=True, width="stretch")
        with col_chance:
            chances = pd.DataFrame({
                "Outcome": ["Away win", "Tie", "Home win"],
                "Probability": [
                    game.get("away_win_probability", 0),
                    game.get("tie_probability", 0),
                    game.get("home_win_probability", 0)
                ]
            })
            chance_plot = px.bar(
                chances,
                x="Outcome",
                y="Probability",
                color="Outcome",
                color_discrete_map={
                    "Away win": "#f28e2b",
                    "Tie": "#9aa7b4",
                    "Home win": "#35a878"
                },
                title="Model outcome probabilities"
            )
            chance_plot.update_yaxes(tickformat=".0%", range=[0, 1])
            chance_plot.update_layout(
                showlegend=False,
                template="plotly_dark"
            )
            st.plotly_chart(
                chance_plot, width="stretch", config={"displaylogo": False}
            )

with validation_tab:
    if holdout.empty:
        st.info("No completed holdout games match the selected filters.")
    else:
        st.caption(
            f"Chronological holdout begins {all_evaluation['cutoff_date']:%b %d, %Y}. "
            "Training uses earlier dates only."
        )
        scatter_col, confusion_col = st.columns(2)
        with scatter_col:
            total_plot = px.scatter(
                holdout,
                x="total_points",
                y="predicted_total_points",
                color="season",
                hover_name="away_team",
                hover_data=["home_team", "week", "gameday"],
                labels={
                    "total_points": "Actual game total",
                    "predicted_total_points": "Predicted game total"
                },
                title="Predicted vs. actual total points"
            )
            add_identity_line(
                total_plot,
                holdout["total_points"],
                holdout["predicted_total_points"]
            )
            total_plot.update_layout(template="plotly_dark")
            st.plotly_chart(
                total_plot, width="stretch", config={"displaylogo": False}
            )

            margin_plot = px.scatter(
                holdout,
                x="result",
                y="predicted_result",
                color="season",
                hover_data=["away_team", "home_team", "week"],
                labels={
                    "result": "Actual home margin",
                    "predicted_result": "Predicted home margin"
                },
                title="Predicted vs. actual game result"
            )
            add_identity_line(
                margin_plot,
                holdout["result"],
                holdout["predicted_result"]
            )
            margin_plot.update_layout(template="plotly_dark")
            st.plotly_chart(
                margin_plot, width="stretch", config={"displaylogo": False}
            )
        with confusion_col:
            outcome_order = ["away_win", "tie", "home_win"]
            confusion = pd.crosstab(
                holdout["outcome"],
                holdout["predicted_outcome"],
                normalize="index"
            ).reindex(
                index=outcome_order,
                columns=outcome_order,
                fill_value=0
            )
            confusion_plot = go.Figure(go.Heatmap(
                z=confusion.to_numpy(),
                x=["Away win", "Tie", "Home win"],
                y=["Actual away win", "Actual tie", "Actual home win"],
                text=np.round(confusion.to_numpy(), 2),
                texttemplate="%{text:.0%}",
                colorscale="Blues",
                zmin=0,
                zmax=1,
                colorbar={"title": "Share"}
            ))
            confusion_plot.update_layout(
                title="Outcome confusion matrix (row-normalized)",
                template="plotly_dark"
            )
            st.plotly_chart(
                confusion_plot,
                width="stretch",
                config={"displaylogo": False}
            )

            calibration = holdout.copy()
            calibration["probability_bin"] = pd.cut(
                calibration["home_win_probability"],
                bins=np.linspace(0, 1, 6),
                include_lowest=True,
                labels=False
            )
            calibration["actual_home_win"] = calibration["outcome"].eq(
                "home_win"
            ).astype(float)
            calibration = calibration.groupby(
                "probability_bin", observed=True
            ).agg(
                predicted=("home_win_probability", "mean"),
                observed=("actual_home_win", "mean"),
                games=("game_id", "size")
            ).reset_index()
            calibration_plot = px.scatter(
                calibration,
                x="predicted",
                y="observed",
                size="games",
                labels={
                    "predicted": "Mean predicted home-win probability",
                    "observed": "Observed home-win rate"
                },
                title="Home-win probability calibration"
            )
            calibration_plot.add_shape(
                type="line",
                x0=0,
                y0=0,
                x1=1,
                y1=1,
                line={"color": "#f28e2b", "dash": "dash"}
            )
            calibration_plot.update_layout(
                template="plotly_dark",
                xaxis={"tickformat": ".0%", "range": [0, 1]},
                yaxis={"tickformat": ".0%", "range": [0, 1]}
            )
            st.plotly_chart(
                calibration_plot,
                width="stretch",
                config={"displaylogo": False}
            )

        st.subheader("Model vs. simple training-average baseline")
        baseline_values = pd.DataFrame({
            "Metric": ["Total-points MAE", "Home-margin MAE", "Outcome accuracy"],
            "Model": [
                (holdout["predicted_total_points"] - holdout["total_points"]).abs().mean(),
                (holdout["predicted_result"] - holdout["result"]).abs().mean(),
                holdout["predicted_outcome"].eq(holdout["outcome"]).mean()
            ],
            "Baseline": [
                (holdout["baseline_total_points"] - holdout["total_points"]).abs().mean(),
                (holdout["baseline_result"] - holdout["result"]).abs().mean(),
                holdout["baseline_outcome"].eq(holdout["outcome"]).mean()
            ]
        })
        st.dataframe(
            baseline_values,
            hide_index=True,
            width="stretch",
            column_config={
                "Model": st.column_config.NumberColumn("Model", format="%.3f"),
                "Baseline": st.column_config.NumberColumn("Baseline", format="%.3f")
            }
        )
        st.dataframe(
            holdout[
                [
                    "gameday", "week", "away_team", "home_team",
                    "home_score", "predicted_home_score",
                    "away_score", "predicted_away_score",
                    "total_points", "predicted_total_points",
                    "result", "predicted_result",
                    "outcome", "predicted_outcome"
                ]
            ].sort_values("gameday", ascending=False),
            width="stretch",
            hide_index=True
        )

with team_tab:
    if completed.empty:
        st.info("No completed games match the selected filters.")
    else:
        team_games = pd.concat(
            [
                completed[
                    ["season", "week", "home_team", "home_score", "away_score"]
                ].rename(columns={
                    "home_team": "team",
                    "home_score": "points_for",
                    "away_score": "points_against"
                }),
                completed[
                    ["season", "week", "away_team", "away_score", "home_score"]
                ].rename(columns={
                    "away_team": "team",
                    "away_score": "points_for",
                    "home_score": "points_against"
                })
            ],
            ignore_index=True
        )
        team_games["total_points"] = (
            team_games["points_for"] + team_games["points_against"]
        )
        team_summary = team_games.groupby("team").agg(
            points_for=("points_for", "mean"),
            points_against=("points_against", "mean"),
            total_points=("total_points", "mean"),
            games=("points_for", "size")
        )
        team_summary["result"] = (
            team_summary["points_for"] - team_summary["points_against"]
        )
        team_summary_display = team_summary.reset_index()
        team_summary_display["team"] = team_summary_display["team"].map(
            lambda team: team_label(team, team_info, team_records)
        )
        team_plot = px.scatter(
            team_summary_display,
            x="points_for",
            y="points_against",
            size="games",
            color="result",
            text="team",
            color_continuous_scale="RdYlGn",
            labels={
                "points_for": "Average points for",
                "points_against": "Average points against",
                "result": "Average point margin",
                "games": "Team-games"
            },
            title="Team scoring profile in selected seasons"
        )
        team_plot.update_traces(textposition="top center")
        team_plot.update_layout(template="plotly_dark")
        st.plotly_chart(
            team_plot, width="stretch", config={"displaylogo": False}
        )

        total_plot = px.bar(
            team_summary_display.sort_values(
                "total_points", ascending=False
            ),
            x="team",
            y="total_points",
            color="result",
            color_continuous_scale="RdYlGn",
            labels={
                "total_points": "Average combined points per game",
                "result": "Average point margin"
            },
            title="Average total points in games involving each team"
        )
        total_plot.update_layout(template="plotly_dark")
        st.plotly_chart(
            total_plot, width="stretch", config={"displaylogo": False}
        )

with st.expander("Model feature importance"):
    importance_data = pd.DataFrame({
        "feature": predictor.FEATURE_COLUMNS,
        "importance": feature_importances
    }).sort_values("importance", ascending=True)
    importance_plot = px.bar(
        importance_data,
        x="importance",
        y="feature",
        orientation="h",
        title="Random Forest importance for total and margin prediction"
    )
    importance_plot.update_layout(template="plotly_dark")
    st.plotly_chart(
        importance_plot, width="stretch", config={"displaylogo": False}
    )
