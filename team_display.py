"""Shared team names, colors, and selected-season records for dashboards."""

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_team_info():
    """Load the checked-in nflverse team metadata."""
    return pd.read_csv(Path(__file__).with_name("teamsCached.csv"))


def calculate_team_records(schedule):
    """Calculate W-L-T records from completed games in a schedule."""
    required = {
        "home_team", "away_team", "home_score", "away_score"
    }
    missing = required.difference(schedule.columns)
    if missing:
        raise ValueError(
            "Schedule is missing required columns: "
            + ", ".join(sorted(missing))
        )

    completed = schedule.dropna(
        subset=["home_score", "away_score"]
    )
    records = {}
    for row in completed.itertuples(index=False):
        home_score = row.home_score
        away_score = row.away_score
        home_team = row.home_team
        away_team = row.away_team
        if home_score > away_score:
            records.setdefault(home_team, [0, 0, 0])[0] += 1
            records.setdefault(away_team, [0, 0, 0])[1] += 1
        elif away_score > home_score:
            records.setdefault(away_team, [0, 0, 0])[0] += 1
            records.setdefault(home_team, [0, 0, 0])[1] += 1
        else:
            records.setdefault(home_team, [0, 0, 0])[2] += 1
            records.setdefault(away_team, [0, 0, 0])[2] += 1
    return {
        team: tuple(record)
        for team, record in records.items()
    }


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_team_records(seasons):
    """Load selected-season schedules and return each team's W-L-T record."""
    if not seasons:
        return {}
    import nflreadpy as nfl

    schedule = nfl.load_schedules(list(seasons)).to_pandas()
    return calculate_team_records(schedule)


def team_nickname(team, team_info):
    """Return a team's nickname, falling back to its abbreviation."""
    row = team_info.loc[team_info["team_abbr"].eq(team), "team_nick"]
    if row.empty or pd.isna(row.iloc[0]):
        return str(team)
    return str(row.iloc[0])


def team_record(team, records):
    """Format a selected-season W-L-T record."""
    wins, losses, ties = records.get(team, (0, 0, 0))
    return f"{wins}-{losses}-{ties}"


def team_label(team, team_info, records):
    """Return a readable team label with its nickname and selected record."""
    return f"{team_nickname(team, team_info)} ({team}) · {team_record(team, records)}"


def team_color(team, team_info, column="team_color"):
    """Return a team's requested color or a neutral fallback."""
    row = team_info.loc[team_info["team_abbr"].eq(team), column]
    if row.empty or not isinstance(row.iloc[0], str):
        return "#8993a4"
    color = row.iloc[0]
    return color if color.startswith("#") else "#8993a4"


def team_logo_url(team, team_info):
    """Return a team's ESPN logo URL with the squared logo as a fallback."""
    row = team_info.loc[team_info["team_abbr"].eq(team)]
    if row.empty:
        return ""
    for column in ("team_logo_espn", "team_logo_squared"):
        value = row.iloc[0].get(column)
        if isinstance(value, str) and value.startswith("https://"):
            return value
    return ""


def render_team_legend(teams, team_info, records):
    """Render selected teams as logo, color, nickname, and record badges."""
    badges = []
    for team in sorted(set(teams)):
        nickname = escape(team_nickname(team, team_info))
        abbreviation = escape(str(team))
        record = escape(team_record(team, records))
        color = escape(team_color(team, team_info))
        logo = team_logo_url(team, team_info)
        logo_html = (
            f'<img src="{escape(logo)}" alt="{nickname} logo" '
            f'width="28" height="28" style="object-fit:contain;'
            f'vertical-align:middle;margin-right:.4rem">'
            if logo else ""
        )
        badges.append(
            f'<span style="display:inline-flex;align-items:center;'
            f'margin:0 .45rem .45rem 0;padding:.3rem .6rem;'
            f'border-left:5px solid {color};'
            f'border-radius:4px;background:#f3f5f7;color:#17212b">'
            f'{logo_html}<span><strong>{nickname}</strong> '
            f'({abbreviation}) · {record}</span></span>'
        )
    if badges:
        with st.expander(
            "Team logos, nicknames, colors, and selected-season records"
        ):
            st.markdown(
                '<div style="line-height:2.2">'
                + "".join(badges)
                + "</div>",
                unsafe_allow_html=True,
            )
