"""Interactive player-versus-defense NFL prop analysis dashboard."""

import datetime

import nflreadpy as nfl
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from team_display import (
    load_team_info,
    load_team_records,
    render_team_legend,
    team_color as cached_team_color,
    team_label,
)


DEFAULT_SEASONS = (2023, 2024, 2025)
PREFERRED_STATS = [
    "fantasy_points_ppr",
    "fantasy_points",
    "receiving_yards",
    "rushing_yards",
    "passing_yards",
    "receptions",
    "targets",
    "passing_tds",
    "rushing_tds",
    "receiving_tds",
]
DEFAULT_STAT_BY_POSITION = {
    "QB": "passing_yards",
    "RB": "rushing_yards",
    "FB": "rushing_yards",
    "WR": "receiving_yards",
    "TE": "receiving_yards",
}


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading NFL player and team stats...")
def load_stats(seasons):
    """Load selected-season weekly player and team stats."""
    player_stats = nfl.load_player_stats(list(seasons)).to_pandas()
    team_stats = nfl.load_team_stats(list(seasons)).to_pandas()
    return player_stats, team_stats


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_teams():
    """Load team names and colors for matchup selection and chart styling."""
    return load_team_info()


def american_implied_probability(odds):
    """Convert American odds into the raw implied probability."""
    if odds == 0:
        return np.nan
    if odds < 0:
        return -odds / (-odds + 100)
    return 100 / (odds + 100)


def bootstrap_means(values, iterations, seed):
    """Return resampled means and a percentile confidence interval."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(iterations, len(values)), replace=True)
    means = samples.mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return means, float(lower), float(upper)


def historical_rates(values, threshold):
    """Return over, under, and push shares using a strict over threshold."""
    values = np.asarray(values, dtype=float)
    return {
        "over": float(np.mean(values > threshold)),
        "under": float(np.mean(values < threshold)),
        "push": float(np.mean(values == threshold)),
    }


def distribution_figure(player_values, defense_values, player_label,
                        defense_label, threshold, chart_style, bin_count,
                        player_color, defense_color, stat_label):
    """Build the selected player/defense distribution visualization."""
    frame = pd.concat(
        [
            pd.DataFrame({
                "value": player_values,
                "source": player_label
            }),
            pd.DataFrame({
                "value": defense_values,
                "source": f"{defense_label} allowed"
            }),
        ],
        ignore_index=True
    )
    colors = {
        player_label: player_color,
        f"{defense_label} allowed": defense_color
    }

    if chart_style == "Histogram":
        fig = px.histogram(
            frame,
            x="value",
            color="source",
            barmode="overlay",
            histnorm="probability density",
            nbins=bin_count,
            opacity=0.62,
            color_discrete_map=colors,
            labels={"value": stat_label, "source": ""},
            title=f"{stat_label}: player and defense distributions"
        )
        fig.update_yaxes(title="Probability density")
    elif chart_style == "Box plot":
        fig = px.box(
            frame,
            x="source",
            y="value",
            color="source",
            points="all",
            color_discrete_map=colors,
            labels={"value": stat_label, "source": ""},
            title=f"{stat_label}: game-by-game comparison"
        )
        fig.update_traces(jitter=0.3)
    else:
        fig = px.violin(
            frame,
            x="source",
            y="value",
            color="source",
            box=True,
            points="all",
            color_discrete_map=colors,
            labels={"value": stat_label, "source": ""},
            title=f"{stat_label}: game-by-game distribution"
        )
        fig.update_traces(jitter=0.3)

    threshold_line = {
        "color": "#f0c674",
        "dash": "dash",
        "width": 2
    }
    if chart_style == "Histogram":
        fig.add_vline(
            x=threshold,
            line=threshold_line,
            annotation_text=f"Over {threshold:g}",
            annotation_position="top"
        )
    else:
        fig.add_hline(
            y=threshold,
            line=threshold_line,
            annotation_text=f"Over {threshold:g}",
            annotation_position="top left"
        )
    fig.update_layout(
        template="plotly_dark",
        legend_title_text="",
        margin={"l": 25, "r": 20, "t": 65, "b": 45}
    )
    return fig


def cdf_figure(player_values, defense_values, player_label, defense_label,
               player_color, defense_color, threshold, stat_label):
    """Build empirical cumulative distributions with the current line."""
    fig = go.Figure()
    for values, label, color in (
        (player_values, player_label, player_color),
        (defense_values, f"{defense_label} allowed", defense_color),
    ):
        ordered = np.sort(np.asarray(values, dtype=float))
        fig.add_trace(go.Scatter(
            x=ordered,
            y=np.arange(1, len(ordered) + 1) / len(ordered),
            mode="lines",
            name=label,
            line={"color": color, "width": 3},
            hovertemplate=(
                f"{label}<br>{stat_label}: %{{x:.1f}}"
                "<br>Cumulative share: %{y:.1%}<extra></extra>"
            )
        ))
    fig.add_vline(
        x=threshold,
        line={"color": "#f0c674", "dash": "dash"},
        annotation_text=f"Line {threshold:g}"
    )
    fig.update_layout(
        title="Empirical cumulative distribution",
        xaxis_title=stat_label,
        yaxis={"title": "Cumulative share", "tickformat": ".0%", "range": [0, 1]},
        template="plotly_dark",
        margin={"l": 25, "r": 20, "t": 60, "b": 45}
    )
    return fig


def trend_figure(player_data, defense_data, stat, player_label, defense_label,
                 player_color, defense_color, threshold):
    """Show recent player performance and points allowed across games."""
    player_order = [
        column for column in ("season", "week", "game_id")
        if column in player_data.columns
    ]
    defense_order = [
        column for column in ("season", "week", "game_id")
        if column in defense_data.columns
    ]
    player_plot = (
        player_data.sort_values(player_order).copy()
        if player_order else player_data.copy()
    )
    defense_plot = (
        defense_data.sort_values(defense_order).copy()
        if defense_order else defense_data.copy()
    )
    player_plot["sample"] = np.arange(1, len(player_plot) + 1)
    defense_plot["sample"] = np.arange(1, len(defense_plot) + 1)
    player_plot["series"] = player_label
    defense_plot["series"] = f"{defense_label} allowed"
    combined = pd.concat(
        [
            player_plot[["sample", "season", "week", "opponent_team", stat, "series"]],
            defense_plot[["sample", "season", "week", "opponent_team", stat, "series"]],
        ],
        ignore_index=True
    )
    combined["rolling_average"] = combined.groupby("series")[stat].transform(
        lambda values: values.rolling(3, min_periods=1).mean()
    )
    fig = px.line(
        combined,
        x="sample",
        y="rolling_average",
        color="series",
        markers=True,
        hover_data=["season", "week", "opponent_team", stat],
        color_discrete_map={
            player_label: player_color,
            f"{defense_label} allowed": defense_color
        },
        labels={
            "sample": "Game sequence",
            "rolling_average": "3-game rolling average",
            "series": ""
        },
        title=f"Recent form: {stat.replace('_', ' ')}"
    )
    fig.add_hline(
        y=threshold,
        line={"color": "#f0c674", "dash": "dash"},
        annotation_text=f"Over line {threshold:g}"
    )
    fig.update_layout(
        template="plotly_dark",
        margin={"l": 25, "r": 20, "t": 60, "b": 45}
    )
    return fig


def threshold_curve(player_values, defense_values, player_label,
                    defense_label, player_color, defense_color, stat_label):
    """Show the historical over rate across a range of possible prop lines."""
    pooled = np.concatenate([player_values, defense_values])
    lower = float(np.floor(np.min(pooled)))
    upper = float(np.ceil(np.max(pooled)))
    if lower == upper:
        upper = lower + 1
    thresholds = np.linspace(lower, upper, 100)
    fig = go.Figure()
    for values, label, color in (
        (player_values, player_label, player_color),
        (defense_values, f"{defense_label} allowed", defense_color),
    ):
        values = np.asarray(values, dtype=float)
        hit_rates = np.mean(values[:, None] > thresholds[None, :], axis=0)
        fig.add_trace(go.Scatter(
            x=thresholds,
            y=hit_rates,
            mode="lines",
            name=label,
            line={"color": color, "width": 3}
        ))
    fig.update_layout(
        title=f"Historical over rate by {stat_label} threshold",
        xaxis_title=f"{stat_label} line",
        yaxis={"title": "Historical over rate", "tickformat": ".0%", "range": [0, 1]},
        template="plotly_dark",
        margin={"l": 25, "r": 20, "t": 60, "b": 45}
    )
    return fig


st.set_page_config(
    page_title="NFL Prop Odds Review",
    page_icon="🏈",
    layout="wide"
)
st.title("NFL Player Prop Review")
st.caption(
    "Compare a player's game log with production allowed by a selected defense. "
    "Controls update the charts immediately."
)

current_year = datetime.datetime.now().year
available_seasons = list(range(2000, current_year + 1))
default_seasons = [year for year in DEFAULT_SEASONS if year in available_seasons]
if not default_seasons:
    default_seasons = [current_year - 1]

with st.sidebar:
    st.header("Matchup and prop")
    seasons = st.multiselect(
        "Seasons",
        available_seasons,
        default=default_seasons,
        key="review_years"
    )

if not seasons:
    st.warning("Select at least one season to load player and team data.")
    st.stop()

player_stats, team_stats = load_stats(tuple(sorted(seasons)))
team_data = load_teams()
team_records = load_team_records(tuple(sorted(seasons)))
team_abbreviations = sorted(team_data["team_abbr"].dropna().unique().tolist())

with st.sidebar:
    positions = sorted(player_stats["position"].dropna().unique().tolist())
    position = st.selectbox(
        "Position",
        ["All"] + positions,
        index=positions.index("QB") + 1 if "QB" in positions else 0,
        key="review_position"
    )
    player_pool = player_stats
    if position != "All":
        player_pool = player_pool.loc[player_pool["position"].eq(position)]
    player_names = sorted(
        player_pool["player_display_name"].dropna().unique().tolist()
    )
    if not player_names:
        st.warning("No players with weekly stats for these filters.")
        st.stop()

    default_stat = DEFAULT_STAT_BY_POSITION.get(position, "receiving_yards")
    if default_stat in player_pool.columns:
        ranked_names = (
            player_pool.groupby("player_display_name")[default_stat]
            .sum(min_count=1)
            .sort_values(ascending=False)
        )
        ranked_names = ranked_names[ranked_names.gt(0)].index.tolist()
        ranked_set = set(ranked_names)
        player_names = ranked_names + [
            name for name in player_names if name not in ranked_set
        ]

    player = st.selectbox(
        "Player",
        player_names,
        key=f"review_player_{position}_{'-'.join(map(str, seasons))}"
    )
    player_rows = player_stats.loc[
        player_stats["player_display_name"].eq(player)
    ]
    player_teams = sorted(player_rows["team"].dropna().unique().tolist())
    selected_team = st.selectbox(
        "Player team",
        ["All teams"] + player_teams,
        format_func=lambda team: (
            team if team == "All teams"
            else team_label(team, team_data, team_records)
        ),
        key=f"review_team_{player}_{'-'.join(map(str, seasons))}"
    )
    defense = st.selectbox(
        "Defense to compare",
        team_abbreviations,
        index=team_abbreviations.index("KC") if "KC" in team_abbreviations else 0,
        format_func=lambda team: team_label(team, team_data, team_records),
        key="review_defense"
    )

    numeric_columns = player_stats.select_dtypes(include="number").columns
    stat_options = [
        stat for stat in PREFERRED_STATS
        if stat in numeric_columns and stat in team_stats.columns
    ]
    stat_options.extend(
        stat for stat in numeric_columns
        if stat in team_stats.columns
        and stat not in stat_options
        and stat not in {"season", "week"}
    )
    stat_type = st.selectbox(
        "Statistic",
        stat_options,
        index=stat_options.index(default_stat)
        if default_stat in stat_options else 0,
        key=f"review_stat_{player}"
    )

    player_values_for_line = player_rows[stat_type].dropna()
    initial_line = (
        float(player_values_for_line.mean())
        if not player_values_for_line.empty else 0.0
    )
    threshold = st.number_input(
        "Over/under line",
        value=round(initial_line, 1),
        step=1.0,
        key=f"review_line_{player}_{stat_type}"
    )
    col_over, col_under = st.columns(2)
    over_odds = col_over.number_input(
        "Over odds",
        value=-110,
        step=5,
        key="review_over_odds"
    )
    under_odds = col_under.number_input(
        "Under odds",
        value=-110,
        step=5,
        key="review_under_odds"
    )
    chart_style = st.selectbox(
        "Distribution chart",
        ["Histogram", "Box plot", "Violin plot"],
        key="review_chart_style"
    )
    bin_count = st.slider(
        "Histogram bins",
        min_value=5,
        max_value=60,
        value=25,
        key="review_hist_bins",
        disabled=chart_style != "Histogram"
    )
    bootstrap_iterations = st.slider(
        "Bootstrap samples for mean interval",
        min_value=500,
        max_value=10000,
        value=3000,
        step=500,
        key="review_bootstrap_count"
    )

if selected_team != "All teams":
    player_rows = player_rows.loc[player_rows["team"].eq(selected_team)]
render_team_legend(
    set(player_rows["team"].dropna()) | {defense},
    team_data,
    team_records,
)
player_rows = player_rows.dropna(subset=[stat_type]).copy()
defense_rows = team_stats.loc[
    team_stats["opponent_team"].eq(defense)
].dropna(subset=[stat_type]).copy()
player_values = player_rows[stat_type].to_numpy(dtype=float)
defense_values = defense_rows[stat_type].to_numpy(dtype=float)

if len(player_values) == 0:
    st.warning("No player game values are available for this player/stat selection.")
    st.stop()
if len(defense_values) == 0:
    st.warning("No defensive game values are available for this season/stat selection.")
    st.stop()

player_color = cached_team_color(
    player_rows["team"].iloc[-1], team_data, "team_color"
)
defense_color = cached_team_color(defense, team_data, "team_color2")
if not isinstance(player_color, str) or not player_color.startswith("#"):
    player_color = "#39a9db"
if not isinstance(defense_color, str) or not defense_color.startswith("#"):
    defense_color = "#ff8c42"

player_label = (
    f"{player} ({team_label(selected_team, team_data, team_records)})"
    if selected_team != "All teams" else player
)
player_rates = historical_rates(player_values, threshold)
defense_rates = historical_rates(defense_values, threshold)
over_implied = american_implied_probability(over_odds)
under_implied = american_implied_probability(under_odds)
no_vig_over = (
    over_implied / (over_implied + under_implied)
    if np.isfinite(over_implied) and np.isfinite(under_implied)
    and over_implied + under_implied > 0 else np.nan
)
bootstrap_samples, ci_lower, ci_upper = bootstrap_means(
    player_values,
    bootstrap_iterations,
    seed=67
)

summary_columns = st.columns(5)
summary_columns[0].metric("Player games", f"{len(player_values):,}")
summary_columns[1].metric(
    "Player average",
    f"{player_values.mean():.1f} {stat_type.replace('_', ' ')}"
)
summary_columns[2].metric("Player over rate", f"{player_rates['over']:.1%}")
summary_columns[3].metric(
    f"{team_label(defense, team_data, team_records)} allowed / game",
    f"{defense_values.mean():.1f}"
)
summary_columns[4].metric(
    "No-vig market over",
    f"{no_vig_over:.1%}" if np.isfinite(no_vig_over) else "N/A"
)

st.caption(
    f"At {threshold:g}: player under {player_rates['under']:.1%}, "
    f"push {player_rates['push']:.1%}; "
    f"{team_label(defense, team_data, team_records)} allowed over "
    f"{defense_rates['over']:.1%}. Market over odds imply "
    f"{over_implied:.1%} before removing vig. These historical rates are "
    "descriptive, not calibrated forecasts."
)

distribution_tab, trend_tab, probability_tab = st.tabs(
    ["Distributions", "Game trends", "Line and odds"]
)

with distribution_tab:
    st.plotly_chart(
        distribution_figure(
            player_values,
            defense_values,
            player_label,
            defense,
            threshold,
            chart_style,
            bin_count,
            player_color,
            defense_color,
            stat_type.replace("_", " ")
        ),
        width="stretch",
        config={"displaylogo": False}
    )

    cdf_col, bootstrap_col = st.columns(2)
    with cdf_col:
        st.plotly_chart(
            cdf_figure(
                player_values,
                defense_values,
                player_label,
                defense,
                player_color,
                defense_color,
                threshold,
                stat_type.replace("_", " ")
            ),
            width="stretch",
            config={"displaylogo": False}
        )
    with bootstrap_col:
        bootstrap_fig = px.histogram(
            x=bootstrap_samples,
            nbins=35,
            histnorm="probability density",
            labels={"x": "Resampled player mean"},
            title="Bootstrap distribution of player average"
        )
        bootstrap_fig.add_vline(
            x=player_values.mean(),
            line={"color": player_color, "dash": "dash"},
            annotation_text=f"Mean {player_values.mean():.1f}"
        )
        bootstrap_fig.add_vline(
            x=ci_lower,
            line={"color": "#f0c674", "dash": "dot"},
            annotation_text=f"95% CI {ci_lower:.1f}"
        )
        bootstrap_fig.add_vline(
            x=ci_upper,
            line={"color": "#f0c674", "dash": "dot"},
            annotation_text=f"{ci_upper:.1f}"
        )
        bootstrap_fig.update_layout(
            template="plotly_dark",
            yaxis_title="Probability density"
        )
        st.plotly_chart(
            bootstrap_fig,
            width="stretch",
            config={"displaylogo": False}
        )
        st.caption(
            f"Bootstrap 95% interval for the player's average: "
            f"{ci_lower:.1f}–{ci_upper:.1f}."
        )

with trend_tab:
    st.plotly_chart(
        trend_figure(
            player_rows,
            defense_rows,
            stat_type,
            player_label,
            defense,
            player_color,
            defense_color,
            threshold
        ),
        width="stretch",
        config={"displaylogo": False}
    )
    st.markdown("#### Player game log")
    game_log_columns = [
        column for column in (
            "season", "week", "team", "opponent_team", stat_type
        )
        if column in player_rows.columns
    ]
    game_log = player_rows[game_log_columns].sort_values(
            ["season", "week"], ascending=False
        ).copy()
    for column in ("team", "opponent_team"):
        if column in game_log:
            game_log[column] = game_log[column].map(
                lambda team: team_label(team, team_data, team_records)
            )
    st.dataframe(
        game_log,
        width="stretch",
        hide_index=True
    )

with probability_tab:
    line_plot, odds_plot = st.columns(2)
    with line_plot:
        st.plotly_chart(
            threshold_curve(
                player_values,
                defense_values,
                player_label,
                defense,
                player_color,
                defense_color,
                stat_type.replace("_", " ")
            ),
            width="stretch",
            config={"displaylogo": False}
        )
        st.caption(
            "Each curve is the fraction of historical game values strictly "
            "above each possible line."
        )
    with odds_plot:
        probability_data = pd.DataFrame({
            "Comparison": [
                f"{player_label} historical",
                f"{defense} allowed",
                "Over market (raw)",
                "Over market (no-vig)"
            ],
            "Probability": [
                player_rates["over"],
                defense_rates["over"],
                over_implied,
                no_vig_over
            ]
        }).dropna()
        probability_fig = px.bar(
            probability_data,
            x="Comparison",
            y="Probability",
            color="Comparison",
            title=f"Over {threshold:g}: historical rates and market",
            labels={"Probability": "Probability"}
        )
        probability_fig.update_yaxes(tickformat=".0%", range=[0, 1])
        probability_fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            xaxis_tickangle=-25
        )
        st.plotly_chart(
            probability_fig,
            width="stretch",
            config={"displaylogo": False}
        )
        st.dataframe(
            pd.DataFrame({
                "Side": ["Over", "Under"],
                "Odds": [int(over_odds), int(under_odds)],
                "Implied probability": [over_implied, under_implied]
            }),
            hide_index=True,
            width="stretch",
            column_config={
                "Implied probability": st.column_config.NumberColumn(
                    "Implied probability", format="%.1%%"
                )
            }
        )
