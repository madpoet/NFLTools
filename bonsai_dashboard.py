"""Streamlit and Plotly dashboard for NFL schedule predictions."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import bonsai_predictor as predictor
from team_display import (
    calculate_team_records,
    load_team_info,
    render_team_legend,
    team_label,
)


st.set_page_config(
    page_title="🏈 Bonsai NFL Predictor",
    page_icon="🏈",
    layout="wide"
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.8rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #10243a, #173b57);
        border: 1px solid #264a65;
        padding: 1rem 1.2rem;
        border-radius: 12px;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        color: #f4f8fc;
    }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading NFL schedules...")
def load_schedule():
    """Fetch and normalize schedule data; cache it between Streamlit reruns."""
    return predictor.preprocess_schedule(predictor.load_schedule())


@st.cache_data(show_spinner="Simulating schedule...")
def get_predictions(schedule, simulation_count):
    """Cache walk-forward predictions for the selected simulation count."""
    return predictor.predict_schedule(
        schedule,
        num_simulations=simulation_count,
        random_seed=2026
    )


def probability_chart(data):
    """Plot home, away, and tie probabilities for the selected slate."""
    fig = go.Figure()
    for column, label, color in (
        ("away_win_prob", "Away win", "#f28e2b"),
        ("tie_prob", "Tie", "#9aa7b4"),
        ("win_prob", "Home win", "#35a878"),
    ):
        fig.add_trace(go.Bar(
            name=label,
            x=data[column],
            y=data["matchup"],
            orientation="h",
            marker_color=color,
            hovertemplate=f"{label}: %{{x:.1%}}<extra></extra>"
        ))
    fig.update_layout(
        barmode="stack",
        title="Simulated outcome probabilities",
        xaxis={
            "title": "Probability",
            "tickformat": ".0%",
            "range": [0, 1]
        },
        yaxis={"title": ""},
        template="plotly_dark",
        legend={"orientation": "h", "y": 1.08},
        margin={"l": 10, "r": 15, "t": 70, "b": 35},
        height=max(380, 28 * len(data) + 130)
    )
    return fig


def calibration_chart(completed):
    """Compare predicted home-win probabilities with observed outcomes."""
    non_tied_games = completed.loc[
        completed["actual_winner"].ne("Tie")
        & completed["actual_winner"].notna()
    ].copy()
    if non_tied_games.empty:
        return None

    non_tied_games["probability_bin"] = pd.cut(
        non_tied_games["win_prob"],
        bins=np.linspace(0, 1, 11),
        include_lowest=True,
        labels=False
    )
    calibration = non_tied_games.groupby(
        "probability_bin", observed=True
    ).agg(
        predicted=("win_prob", "mean"),
        observed=(
            "actual_winner",
            lambda winners: winners.eq(
                non_tied_games.loc[winners.index, "home_team"]
            ).mean()
        ),
        games=("game_id", "size")
    ).reset_index()
    fig = px.scatter(
        calibration,
        x="predicted",
        y="observed",
        size="games",
        hover_data={"games": True, "probability_bin": False},
        labels={
            "predicted": "Mean predicted home win probability",
            "observed": "Observed home win rate"
        },
        title="Win-probability calibration"
    )
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line={"color": "#f28e2b", "dash": "dash"}
    )
    fig.update_layout(
        template="plotly_dark",
        xaxis={"tickformat": ".0%", "range": [0, 1]},
        yaxis={"tickformat": ".0%", "range": [0, 1]},
        margin={"l": 20, "r": 15, "t": 60, "b": 45}
    )
    return fig


st.title("🏈 Bonsai NFL Predictor")
st.caption(
    "Walk-forward score simulations, matchup probabilities, market context, "
    "and model diagnostics."
)

with st.sidebar:
    st.header("Dashboard filters")
    simulation_count = st.slider(
        "Simulations per game",
        min_value=500,
        max_value=10000,
        value=2000,
        step=500
    )

schedule = load_schedule()
predictions = get_predictions(schedule, simulation_count)
seasons = sorted(predictions["season"].dropna().astype(int).unique().tolist())
teams = sorted(set(predictions["home_team"]).union(predictions["away_team"]))
team_info = load_team_info()

with st.sidebar:
    selected_seasons = st.multiselect(
        "Season",
        options=seasons,
        default=[seasons[-1]] if seasons else []
    )
    team_records = calculate_team_records(
        schedule.loc[schedule["season"].isin(selected_seasons)]
    )
    selected_weeks = st.multiselect(
        "Week",
        options=sorted(
            predictions.loc[
                predictions["season"].isin(selected_seasons), "week"
            ].dropna().astype(int).unique().tolist()
        ),
        help="Leave empty to include every week in the selected season."
    )
    selected_teams = st.multiselect(
        "Team",
        options=teams,
        format_func=lambda team: team_label(team, team_info, team_records),
        help="Leave empty to include every team."
    )
    status_filter = st.selectbox(
        "Game status",
        ["All games", "Scheduled", "Completed"]
    )

filtered = predictions.loc[
    predictions["season"].isin(selected_seasons)
].copy()
if selected_weeks:
    filtered = filtered.loc[filtered["week"].isin(selected_weeks)]
if selected_teams:
    filtered = filtered.loc[
        filtered["home_team"].isin(selected_teams)
        | filtered["away_team"].isin(selected_teams)
    ]
if status_filter == "Scheduled":
    filtered = filtered.loc[~filtered["is_completed"]]
elif status_filter == "Completed":
    filtered = filtered.loc[filtered["is_completed"]]

if filtered.empty:
    st.warning("No games match the selected filters.")
    st.stop()

displayed_teams = set(filtered["home_team"]) | set(filtered["away_team"])
render_team_legend(displayed_teams, team_info, team_records)
filtered["matchup"] = (
    filtered["away_team"].map(
        lambda team: team_label(team, team_info, team_records)
    )
    + " @ "
    + filtered["home_team"].map(
        lambda team: team_label(team, team_info, team_records)
    )
)
completed = filtered.loc[filtered["is_completed"]].copy()
decided = completed.loc[completed["actual_winner"].ne("Tie")]
pick_accuracy = (
    decided["model_pick"].eq(decided["actual_winner"]).mean()
    if not decided.empty else np.nan
)
total_mae = (
    (completed["predicted_score"] - completed["actual_total"]).abs().mean()
    if not completed.empty else np.nan
)
home_win_brier = (
    np.square(
        completed.loc[completed["actual_winner"].ne("Tie"), "win_prob"]
        - completed.loc[
            completed["actual_winner"].ne("Tie"), "actual_winner"
        ].eq(completed.loc[
            completed["actual_winner"].ne("Tie"), "home_team"
        ]).astype(float)
    ).mean()
    if not decided.empty else np.nan
)

metric_columns = st.columns(5)
metric_columns[0].metric("Games", f"{len(filtered):,}")
metric_columns[1].metric(
    "Mean projected total",
    f"{filtered['predicted_score'].mean():.1f}"
)
metric_columns[2].metric(
    "Mean home win chance",
    f"{filtered['win_prob'].mean():.1%}"
)
metric_columns[3].metric(
    "Pick accuracy",
    f"{pick_accuracy:.1%}" if pd.notna(pick_accuracy) else "N/A",
    help="Completed, non-tied games only."
)
metric_columns[4].metric(
    "Total-points MAE",
    f"{total_mae:.1f}" if pd.notna(total_mae) else "N/A",
    help="Mean absolute error on completed games."
)

overview_tab, evaluation_tab, matchup_tab = st.tabs(
    ["Slate overview", "Model evaluation", "Matchup explorer"]
)

with overview_tab:
    left, right = st.columns([1.25, 1])
    with left:
        decisive = filtered.assign(
            confidence=(filtered["win_prob"] - filtered["away_win_prob"]).abs()
        ).nlargest(16, "confidence").sort_values("win_prob")
        st.plotly_chart(
            probability_chart(decisive),
            width="stretch",
            config={"displaylogo": False}
        )
    with right:
        market_totals = filtered.dropna(subset=["total_line"])
        if market_totals.empty:
            st.info("No market total lines are available for this selection.")
        else:
            fig = px.scatter(
                market_totals,
                x="total_line",
                y="predicted_score",
                color="season",
                hover_name="matchup",
                hover_data=["week", "predicted_home_score", "predicted_away_score"],
                labels={
                    "total_line": "Market total",
                    "predicted_score": "Model projected total"
                },
                title="Model total vs. market total"
            )
            bounds = [
                float(min(market_totals["total_line"].min(), market_totals["predicted_score"].min())),
                float(max(market_totals["total_line"].max(), market_totals["predicted_score"].max()))
            ]
            fig.add_shape(
                type="line",
                x0=bounds[0],
                y0=bounds[0],
                x1=bounds[1],
                y1=bounds[1],
                line={"color": "#f28e2b", "dash": "dash"}
            )
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(
                fig,
                width="stretch",
                config={"displaylogo": False}
            )

    st.subheader("Game projections")
    display_columns = [
        "gameday", "week", "away_team", "home_team",
        "predicted_away_score", "predicted_home_score",
        "predicted_score", "predicted_spread", "away_win_prob",
        "win_prob", "tie_prob", "actual_total", "model_pick"
    ]
    projection_table = filtered.sort_values(
        ["gameday", "week"]
    )[display_columns].copy()
    for column in ("away_team", "home_team", "model_pick"):
        if column in projection_table:
            projection_table[column] = projection_table[column].map(
                lambda team: (
                    team_label(team, team_info, team_records)
                    if team in team_info["team_abbr"].values else team
                )
            )
    st.dataframe(
        projection_table,
        width="stretch",
        hide_index=True,
        column_config={
            "gameday": st.column_config.DateColumn("Date"),
            "predicted_away_score": st.column_config.NumberColumn(
                "Away pts", format="%.1f"
            ),
            "predicted_home_score": st.column_config.NumberColumn(
                "Home pts", format="%.1f"
            ),
            "predicted_score": st.column_config.NumberColumn(
                "Projected total", format="%.1f"
            ),
            "predicted_spread": st.column_config.NumberColumn(
                "Projected home margin", format="%+.1f"
            ),
            "away_win_prob": st.column_config.NumberColumn(
                "Away win", format="%.1%%"
            ),
            "win_prob": st.column_config.NumberColumn(
                "Home win", format="%.1%%"
            ),
            "tie_prob": st.column_config.NumberColumn(
                "Tie", format="%.1%%"
            )
        }
    )

with evaluation_tab:
    if completed.empty:
        st.info("Completed games are needed to show model diagnostics.")
    else:
        score_data = completed.melt(
            id_vars=["season", "week", "matchup"],
            value_vars=["actual_total", "predicted_score"],
            var_name="measure",
            value_name="points"
        )
        score_data["measure"] = score_data["measure"].map({
            "actual_total": "Actual total",
            "predicted_score": "Predicted total"
        })
        score_fig = px.scatter(
            score_data,
            x="week",
            y="points",
            color="measure",
            symbol="measure",
            facet_col="season",
            hover_name="matchup",
            labels={"points": "Combined points", "week": "Week"},
            title="Predicted vs. actual game totals"
        )
        score_fig.update_layout(template="plotly_dark")
        st.plotly_chart(
            score_fig,
            width="stretch",
            config={"displaylogo": False}
        )

        calibration, margin = st.columns(2)
        with calibration:
            fig = calibration_chart(completed)
            if fig is None:
                st.info("No decided completed games are available for calibration.")
            else:
                st.plotly_chart(
                    fig,
                    width="stretch",
                    config={"displaylogo": False}
                )
                st.metric(
                    "Home-win Brier score",
                    f"{home_win_brier:.3f}" if pd.notna(home_win_brier) else "N/A",
                    help="Lower is better; ties are excluded."
                )
        with margin:
            margin_fig = px.scatter(
                completed,
                x="predicted_spread",
                y="actual_spread",
                color="season",
                hover_name="matchup",
                hover_data=["week", "win_prob"],
                labels={
                    "predicted_spread": "Predicted home margin",
                    "actual_spread": "Actual home margin"
                },
                title="Predicted margin vs. actual margin"
            )
            margin_min = float(min(
                completed["predicted_spread"].min(),
                completed["actual_spread"].min()
            ))
            margin_max = float(max(
                completed["predicted_spread"].max(),
                completed["actual_spread"].max()
            ))
            margin_fig.add_shape(
                type="line",
                x0=margin_min,
                y0=margin_min,
                x1=margin_max,
                y1=margin_max,
                line={"color": "#f28e2b", "dash": "dash"}
            )
            margin_fig.update_layout(template="plotly_dark")
            st.plotly_chart(
                margin_fig,
                width="stretch",
                config={"displaylogo": False}
            )

    completed_history = schedule.loc[
        schedule["season"].isin(selected_seasons)
        & schedule["home_score"].notna()
        & schedule["away_score"].notna()
    ]
    if not completed_history.empty:
        ratings = predictor.calculate_team_strength(completed_history)
        ratings["team"] = ratings["team"].map(
            lambda team: team_label(team, team_info, team_records)
        )
        team_fig = px.scatter(
            ratings,
            x="points_for",
            y="points_against",
            size="games_played",
            color="strength_rating",
            text="team",
            color_continuous_scale="RdYlGn",
            labels={
                "points_for": "Shrunk points scored / game",
                "points_against": "Shrunk points allowed / game",
                "strength_rating": "Net points / game",
                "games_played": "Games"
            },
            title="Team offensive and defensive profile"
        )
        team_fig.update_yaxes(autorange="reversed")
        team_fig.update_traces(textposition="top center")
        team_fig.update_layout(template="plotly_dark")
        st.plotly_chart(
            team_fig,
            width="stretch",
            config={"displaylogo": False}
        )
        st.caption(
            "Team profiles summarize completed games in the selected seasons; "
            "they are retrospective and not pregame ratings."
        )

with matchup_tab:
    match_options = filtered.reset_index(drop=True)
    selected_index = st.selectbox(
        "Choose a matchup",
        options=match_options.index.tolist(),
        format_func=lambda index: (
            f"{match_options.iloc[index]['gameday']:%b %d, %Y} · "
            f"Week {match_options.iloc[index]['week']} · "
            f"{match_options.iloc[index]['away_team']} @ "
            f"{match_options.iloc[index]['home_team']}"
        )
    )
    game = match_options.iloc[selected_index]
    history = schedule.loc[schedule["gameday"] < game["gameday"]]
    ordered_schedule = schedule.sort_values(
        ["gameday", "season", "week", "game_id"]
    ).reset_index(drop=True)
    game_order = ordered_schedule.index[
        ordered_schedule["game_id"].eq(game["game_id"])
    ][0]
    game_seed = 2026 + int(game_order)
    simulation = predictor.predict_game_outcome(
        game["home_team"],
        game["away_team"],
        history,
        num_simulations=simulation_count,
        random_seed=game_seed,
        include_samples=True
    )
    home_samples = simulation["simulated_home_scores"]
    away_samples = simulation["simulated_away_scores"]

    st.markdown(
        f"### {game['away_team']} @ {game['home_team']} · "
        f"{game['gameday']:%B %d, %Y}"
    )
    matchup_metrics = st.columns(4)
    matchup_metrics[0].metric(
        "Projected score",
        f"{simulation['away_score']:.1f} – {simulation['home_score']:.1f}"
    )
    matchup_metrics[1].metric(
        "Home win",
        f"{simulation['win_probability']:.1%}"
    )
    matchup_metrics[2].metric(
        "Away win",
        f"{simulation['away_win_probability']:.1%}"
    )
    matchup_metrics[3].metric(
        "Tie",
        f"{simulation['tie_probability']:.1%}"
    )

    distribution, joint = st.columns(2)
    with distribution:
        score_fig = go.Figure()
        for values, name, color in (
            (away_samples, game["away_team"], "#f28e2b"),
            (home_samples, game["home_team"], "#35a878")
        ):
            score_fig.add_trace(go.Histogram(
                x=values,
                name=name,
                histnorm="probability density",
                opacity=0.58,
                marker_color=color
            ))
            score_fig.add_vline(
                x=float(np.mean(values)),
                line_dash="dash",
                line_color=color,
                annotation_text=f"{name} mean"
            )
        score_fig.update_layout(
            barmode="overlay",
            title="Simulated score distributions",
            xaxis_title="Points",
            yaxis_title="Probability density",
            template="plotly_dark"
        )
        st.plotly_chart(
            score_fig,
            width="stretch",
            config={"displaylogo": False}
        )
    with joint:
        sample_step = max(1, len(home_samples) // 2000)
        home_samples = home_samples[::sample_step]
        away_samples = away_samples[::sample_step]
        outcomes = np.where(
            home_samples > away_samples,
            "Home win",
            np.where(home_samples < away_samples, "Away win", "Tie")
        )
        joint_fig = px.scatter_3d(
            x=away_samples,
            y=home_samples,
            z=outcomes,
            color=outcomes,
            color_discrete_map={
                "Home win": "#35a878",
                "Away win": "#f28e2b",
                "Tie": "#9aa7b4"
            },
            labels={
                "x": f"{game['away_team']} points",
                "y": f"{game['home_team']} points",
                "color": "Outcome"
            },
            title="Joint simulated scores"
        )
        score_limit = float(max(home_samples.max(), away_samples.max()))
        joint_fig.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=score_limit,
            y1=score_limit,
            line={"color": "white", "dash": "dash"}
        )
        joint_fig.update_layout(template="plotly_dark")
        st.plotly_chart(
            joint_fig,
            width="stretch",
            config={"displaylogo": False}
        )

    margins = np.sort(
        simulation["simulated_home_scores"]
        - simulation["simulated_away_scores"]
    )
    cdf_fig = go.Figure(go.Scatter(
        x=margins,
        y=np.arange(1, len(margins) + 1) / len(margins),
        mode="lines",
        line={"color": "#71b7ff", "width": 2},
        name="Margin CDF"
    ))
    cdf_fig.add_vline(x=0, line_dash="dash", line_color="#f28e2b")
    cdf_fig.update_layout(
        title="Cumulative distribution of home point margin",
        xaxis_title="Home points minus away points",
        yaxis={"title": "Cumulative probability", "tickformat": ".0%"},
        template="plotly_dark"
    )
    st.plotly_chart(
        cdf_fig,
        width="stretch",
        config={"displaylogo": False}
    )
