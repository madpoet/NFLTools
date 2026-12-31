"""Explore team performance metrics in interactive 3D charts."""

from datetime import datetime

import nflreadpy as nfl
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import metric as team_metrics
from team_display import (
    load_team_info,
    load_team_records,
    render_team_legend,
    team_color,
    team_label,
)


st.set_page_config(
    page_title="NFL Team Metrics",
    page_icon="🏈",
    layout="wide",
)

CURRENT_SEASON = datetime.now().year
METRIC_COLUMNS = {
    "Scripted-to-unscripted success drop": "SUSG",
    "Late-down EPA per play": "epa_per_play",
    "Late-down success rate": "success_rate",
    "Defensive pressure rate": "pressure_rate",
    "Pressure-to-turnover ratio": "ptcr",
    "Explosive plays over expected": "xepr",
    "Deep-pass QB hit rate": "hit_rate_on_deep",
    "Kick-return yards over expected": "ryoe",
    "Average QB time to throw (NGS)": "avg_time_to_throw",
}
SUPPORT_COLUMNS = [
    "scripted_plays",
    "unscripted_plays",
    "late_down_plays",
    "dropbacks",
    "pressures",
    "turnovers",
    "scrimmage_plays",
    "deep_pass_attempts",
    "qb_hits",
    "returns",
]
REQUIRED_PBP_COLUMNS = {
    "season", "game_id", "play_id", "posteam", "defteam", "epa",
    "pass_attempt", "rush_attempt", "pass", "rush", "down", "ydstogo",
    "yardline_100", "yards_gained", "qb_dropback", "sack", "qb_hit",
    "interception", "fumble_lost", "air_yards", "kickoff_attempt",
    "return_yards", "kick_distance", "return_team",
}


def require_columns(data, required, source):
    """Raise a readable error if an nflreadpy dataset lacks expected fields."""
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(
            f"{source} is missing required columns: {', '.join(missing)}"
        )


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading NFL play-by-play...")
def load_play_by_play(seasons):
    """Load selected seasons from nflverse through nflreadpy."""
    data = nfl.load_pbp(list(seasons)).to_pandas()
    require_columns(data, REQUIRED_PBP_COLUMNS, "Play-by-play data")
    if data.empty:
        raise ValueError("No play-by-play data was returned for those seasons.")
    return data


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading Next Gen Stats...")
def load_nextgen_stats(seasons):
    """Load passing Next Gen Stats for the selected seasons."""
    data = nfl.load_nextgen_stats(
        list(seasons),
        stat_type="passing",
    ).to_pandas()
    require_columns(
        data,
        {"season", "team_abbr", "avg_time_to_throw"},
        "Passing Next Gen Stats",
    )
    return data


st.title("🏈 NFL Team Performance Metrics")
st.caption(
    "Explore play-by-play and optional Next Gen Stats with interactive "
    "3D comparisons, team-season surfaces, and metric trends."
)

with st.sidebar:
    st.header("Data and chart settings")
    available_seasons = list(range(1999, CURRENT_SEASON + 1))
    default_seasons = list(
        range(max(1999, CURRENT_SEASON - 2), CURRENT_SEASON + 1)
    )
    seasons = st.multiselect(
        "Seasons",
        available_seasons,
        default=default_seasons,
        help=(
            "Play-by-play data is large. Start with a few seasons; older or "
            "larger selections take longer and use more memory."
        ),
        key="team_metrics_seasons",
    )
    include_ngs = st.checkbox(
        "Include Next Gen Stats",
        help="Adds the average team QB time-to-throw metric.",
    )
    chart_type = st.selectbox(
        "3D chart",
        [
            "Metric comparison",
            "Team-season surface",
            "Team metric trends",
        ],
    )

    chart_metrics = dict(METRIC_COLUMNS)
    if not include_ngs:
        chart_metrics.pop("Average QB time to throw (NGS)")
    if chart_type == "Metric comparison":
        selected_metric_labels = st.multiselect(
            "Choose exactly three metrics",
            list(chart_metrics),
            default=list(chart_metrics)[:3],
        )
        selected_metric = None
    else:
        selected_metric = st.selectbox(
            "Metric",
            list(chart_metrics),
        )
        selected_metric_labels = []

if not seasons:
    st.warning("Select at least one season to load team metrics.")
    st.stop()

play_by_play = None
nextgen_data = None
try:
    play_by_play = load_play_by_play(tuple(sorted(seasons)))
    nextgen_data = (
        load_nextgen_stats(tuple(sorted(seasons))) if include_ngs else None
    )
except ValueError as exc:
    st.error(f"Unable to load the selected data: {exc}")
    st.stop()

if play_by_play is None:
    st.stop()

team_season_metrics = team_metrics.build_team_metrics(
    play_by_play,
    nextgen_data,
)
if team_season_metrics.empty:
    st.info("No team metrics are available for the selected seasons.")
    st.stop()

available_teams = sorted(team_season_metrics["team"].dropna().unique())
team_info = load_team_info()
team_records = load_team_records(tuple(sorted(seasons)))
with st.sidebar:
    selected_teams = st.multiselect(
        "Teams",
        available_teams,
        default=available_teams,
        format_func=lambda team: team_label(team, team_info, team_records),
        key="team_metrics_teams",
    )

filtered = team_season_metrics.loc[
    team_season_metrics["team"].isin(selected_teams)
].copy()
if filtered.empty:
    st.info("Select at least one team with data for the chosen seasons.")
    st.stop()

render_team_legend(selected_teams, team_info, team_records)
team_color_map = {
    team: team_color(team, team_info)
    for team in selected_teams
}

summary_columns = st.columns(3)
summary_columns[0].metric("Team-season rows", f"{len(filtered):,}")
summary_columns[1].metric("Teams", f"{filtered['team'].nunique():,}")
summary_columns[2].metric("Seasons", f"{filtered['season'].nunique():,}")

if chart_type == "Metric comparison":
    if len(selected_metric_labels) != 3:
        st.info("Choose exactly three metrics to draw the 3D comparison.")
    else:
        fields = [chart_metrics[label] for label in selected_metric_labels]
        plot_data = filtered.dropna(subset=fields)
        if plot_data.empty:
            st.info("No team-season rows have values for all three metrics.")
        else:
            fig = px.scatter_3d(
                plot_data,
                x=fields[0],
                y=fields[1],
                z=fields[2],
                color="team",
                color_discrete_map=team_color_map,
                symbol="season",
                hover_name="team",
                hover_data={"season": True},
                labels={
                    fields[index]: selected_metric_labels[index]
                    for index in range(3)
                },
                title="Team-season comparison across three metrics",
                template="plotly_dark",
            )
            st.plotly_chart(
                fig,
                width="stretch",
                config={"displaylogo": False},
            )
elif selected_metric is not None:
    field = chart_metrics[selected_metric]
    metric_data = filtered.dropna(subset=[field])
    if metric_data.empty:
        st.info(f"No values are available for {selected_metric}.")
    elif chart_type == "Team-season surface":
        surface = metric_data.pivot_table(
            index="team",
            columns="season",
            values=field,
            aggfunc="mean",
        )
        season_values = sorted(surface.columns.tolist())
        team_values = surface.index.tolist()
        surface = surface.reindex(columns=season_values)
        fig = go.Figure(
            data=[
                go.Surface(
                    x=season_values,
                    y=list(range(len(team_values))),
                    z=surface.to_numpy(dtype=float),
                    colorscale="RdBu",
                    colorbar={"title": selected_metric},
                    connectgaps=False,
                )
            ]
        )
        fig.update_layout(
            title=f"{selected_metric} by team and season",
            template="plotly_dark",
            scene={
                "xaxis_title": "Season",
                "yaxis": {
                    "title": "Team",
                    "tickmode": "array",
                    "tickvals": list(range(len(team_values))),
                    "ticktext": [
                        team_label(team, team_info, team_records)
                        for team in team_values
                    ],
                },
                "zaxis_title": selected_metric,
            },
        )
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displaylogo": False},
        )
    else:
        trend_data = metric_data.sort_values(["team", "season"]).copy()
        team_values = sorted(trend_data["team"].unique())
        team_positions = {
            team: index for index, team in enumerate(team_values)
        }
        trend_data["team_position"] = trend_data["team"].map(team_positions)
        fig = px.line_3d(
            trend_data,
            x="season",
            y="team_position",
            z=field,
            color="team",
            color_discrete_map=team_color_map,
            markers=True,
            hover_data={
                "team": True,
                "season": True,
                "team_position": False,
                field: ":.3f",
            },
            labels={
                "team_position": "Team",
                field: selected_metric,
            },
            title=f"{selected_metric} trend by team",
            template="plotly_dark",
        )
        fig.update_layout(
            scene={
                "xaxis_title": "Season",
                "yaxis": {
                    "title": "Team",
                    "tickmode": "array",
                    "tickvals": list(team_positions.values()),
                    "ticktext": [
                        team_label(team, team_info, team_records)
                        for team in team_positions
                    ],
                },
                "zaxis_title": selected_metric,
            }
        )
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displaylogo": False},
        )

visible_metrics = [
    (label, field)
    for label, field in METRIC_COLUMNS.items()
    if field in filtered.columns
]
table_columns = ["season", "team"]
table_columns.extend(field for _, field in visible_metrics)
table_columns.extend(
    field for field in SUPPORT_COLUMNS if field in filtered.columns
)
table = filtered[table_columns].rename(
    columns={field: label for label, field in visible_metrics}
)
table["team"] = table["team"].map(
    lambda team: team_label(team, team_info, team_records)
)
st.subheader("Team-season metric data")
st.dataframe(
    table.sort_values(["season", "team"]),
    use_container_width=True,
    hide_index=True,
)

with st.expander("Metric definitions and caveats"):
    st.markdown(
        """
- **SUSG:** success rate on each team's first 15 offensive scrimmage plays
  minus its later-play success rate. Those first plays are a proxy; actual
  scripted play calls are not identified in play-by-play data.
- **Late downs:** average EPA and share of positive-EPA plays on third and
  fourth down.
- **Pressure rate:** sacks or QB hits per defensive dropback. With Next Gen
  Stats enabled, average QB time to throw is added as a separate team metric.
- **PTCR:** turnovers per recorded pressure; it can exceed 1 and is noisy
  when the number of pressures is small.
- **xEPR:** explosive pass/rush rate minus the same-season league rate for
  that down, distance, and field-position context.
- **Deep-pass QB hit rate:** QB hits per pass attempt with at least 15 air
  yards; sacks are excluded because they are not pass attempts.
- **Kick-return yards over expected:** return yards above the same-season
  average for that kickoff-distance bin, among recorded returns.

These are descriptive estimates, not calibrated forecasts. nflreadpy retrieves
the underlying nflverse data; availability and completeness vary by season.
"""
    )
