"""Forecast NFL player prop events for each player's scheduled game."""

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
    team_label,
)


POSITIONS = ["QB", "RB", "WR", "TE"]
ANYTIME_TD = "anytime_td"
STATS_BY_POSITION = {
    "QB": [
        "passing_yards", "passing_tds", "completions", "attempts",
        "passing_interceptions", "rushing_yards", ANYTIME_TD,
    ],
    "RB": [
        "rushing_yards", "carries", "receiving_yards", "receptions",
        ANYTIME_TD,
    ],
    "WR": ["receiving_yards", "receptions", "targets", ANYTIME_TD],
    "TE": ["receiving_yards", "receptions", "targets", ANYTIME_TD],
}
HALF_LIFE_GAMES = 5
DEFENSE_WINDOW = 8
DEFENSE_PRIOR_GAMES = 4
NEIGHBORS = 200
MIN_REFERENCE = 100
HOLDOUT_WEEKS = 8


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading weekly player stats...")
def load_history(seasons):
    """Load one row per skill player and game."""
    stats = nfl.load_player_stats(list(seasons)).to_pandas()
    stats["position"] = stats["position"].replace({"FB": "RB"})
    stats = stats.loc[stats["position"].isin(POSITIONS)].copy()
    stats[ANYTIME_TD] = (
        stats["rushing_tds"].fillna(0) + stats["receiving_tds"].fillna(0)
    ).gt(0).astype(float)
    return stats


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading current rosters...")
def load_players():
    """Load each player's current team and roster status."""
    players = nfl.load_players().to_pandas()
    players["position"] = players["position"].replace({"FB": "RB"})
    return players[[
        "gsis_id", "display_name", "position", "latest_team", "status",
        "last_season",
    ]]


@st.cache_data(ttl=60 * 60, show_spinner="Loading the schedule...")
def load_schedule(season):
    """Load the schedule, including unplayed games."""
    return nfl.load_schedules([season]).to_pandas()


def team_games(schedule, week):
    """Return one row per team for a week, with opponent and betting context."""
    games = schedule.loc[schedule["week"].eq(week)]
    sides = []
    for side, other, sign in (("home", "away", 1), ("away", "home", -1)):
        frame = games.copy()
        frame["team"] = frame[f"{side}_team"]
        frame["opponent"] = frame[f"{other}_team"]
        frame["venue"] = "Home" if side == "home" else "Away"
        # nflverse spread_line is positive when the home team is favored.
        frame["favored_by"] = sign * frame["spread_line"]
        frame["implied_points"] = (
            frame["total_line"] + frame["favored_by"]
        ) / 2
        sides.append(frame)
    return pd.concat(sides, ignore_index=True)


def link_players_to_games(players, schedule, season, week, statuses):
    """Match players to the week's game through their current team."""
    roster = players.loc[
        players["last_season"].eq(season)
        & players["position"].isin(POSITIONS)
        & players["status"].isin(statuses)
    ]
    return roster.merge(
        team_games(schedule, week),
        left_on="latest_team",
        right_on="team",
        how="inner",
    )


def prior_games(history, season, week):
    """Keep only games played before the given season and week."""
    return history.loc[
        history["season"].lt(season)
        | (history["season"].eq(season) & history["week"].lt(week))
    ]


def defense_allowed(history, stat):
    """Total the stat each defense allowed to each position in each game."""
    return (
        history.groupby(
            ["position", "opponent_team", "season", "week"], as_index=False
        )[stat]
        .sum()
        .sort_values(["season", "week"])
    )


def add_features(history, stat, strength, upcoming=None):
    """Add projections that use only games before each row.

    Rows in ``upcoming`` need player_id, position, opponent_team, season, and
    week, and must be later than every row in ``history``.
    """
    rows = history[
        ["player_id", "position", "opponent_team", "season", "week", stat]
    ].copy()
    rows["upcoming"] = False
    if upcoming is not None:
        future = upcoming[
            ["player_id", "position", "opponent_team", "season", "week"]
        ].copy()
        future[stat] = np.nan
        future["upcoming"] = True
        rows = pd.concat([rows, future], ignore_index=True)
    rows = rows.sort_values(["season", "week"], kind="stable")

    rows["baseline"] = rows.groupby("player_id")[stat].transform(
        lambda values: values.shift().ewm(halflife=HALF_LIFE_GAMES).mean()
    )
    rows["games_played"] = rows.groupby("player_id").cumcount()

    keys = ["position", "opponent_team", "season", "week"]
    allowed = defense_allowed(rows, stat)
    # Upcoming-only games sum to zero but never precede a played game.
    by_defense = allowed.groupby(["position", "opponent_team"])[stat]
    allowed["recent_sum"] = by_defense.transform(
        lambda values: values.shift().rolling(DEFENSE_WINDOW, 1).sum()
    )
    allowed["recent_games"] = by_defense.transform(
        lambda values: values.shift().rolling(DEFENSE_WINDOW, 1).count()
    )
    league = (
        defense_allowed(history, stat)
        .groupby(["position", "season", "week"])[stat]
        .agg(["sum", "count"])
    )
    league = league.reindex(
        pd.MultiIndex.from_frame(
            allowed[["position", "season", "week"]].drop_duplicates()
        ),
        fill_value=0,
    ).sort_index()
    totals = league.groupby(level="position").cumsum() - league
    league_average = (totals["sum"] / totals["count"]).rename("league_average")
    allowed = allowed.join(league_average, on=["position", "season", "week"])

    shrunk = (
        allowed["recent_sum"].fillna(0)
        + DEFENSE_PRIOR_GAMES * allowed["league_average"]
    ) / (allowed["recent_games"].fillna(0) + DEFENSE_PRIOR_GAMES)
    allowed["opponent_factor"] = (
        shrunk / allowed["league_average"]
    ).replace([np.inf, -np.inf], np.nan).fillna(1.0)

    rows = rows.merge(
        allowed[keys + ["opponent_factor"]],
        on=keys,
        how="left",
    )
    rows["projection"] = (
        rows["baseline"] * rows["opponent_factor"].pow(strength)
    )
    return rows


def similar_outcomes(reference, stat, position, projection):
    """Return actual results from the games with the closest projections."""
    pool = reference.loc[reference["position"].eq(position)].dropna(
        subset=["projection", stat]
    )
    if len(pool) < MIN_REFERENCE or not np.isfinite(projection):
        return np.array([])
    nearest = (pool["projection"] - projection).abs().nsmallest(NEIGHBORS)
    return pool.loc[nearest.index, stat].to_numpy(dtype=float)


def event_probabilities(outcomes, line):
    """Return over, under, and push shares of the outcomes."""
    if len(outcomes) == 0:
        return {"over": np.nan, "under": np.nan, "push": np.nan}
    return {
        "over": float(np.mean(outcomes > line)),
        "under": float(np.mean(outcomes < line)),
        "push": float(np.mean(outcomes == line)),
    }


def default_line(stat, baseline):
    """Suggest a half-point line near the player's recent production."""
    if stat == ANYTIME_TD or not np.isfinite(baseline):
        return 0.5
    return max(float(np.floor(baseline)), 0.0) + 0.5


@st.cache_data(show_spinner="Backtesting probabilities...")
def backtest(features, stat, position):
    """Score recent weeks using only earlier weeks as the reference.

    Without historical prop lines, each game's line is derived from the
    player's recent average.
    """
    played = features.loc[
        features["position"].eq(position)
        & ~features["upcoming"]
        & features["games_played"].ge(4)
    ].dropna(subset=["projection", stat])
    periods = played[["season", "week"]].drop_duplicates()
    if len(periods) <= HOLDOUT_WEEKS:
        return pd.DataFrame()
    season, week = periods.iloc[-HOLDOUT_WEEKS]
    reference = prior_games(played, season, week)
    holdout = played.drop(reference.index)
    # Skip fringe players who would rarely have a posted prop.
    if stat != ANYTIME_TD:
        holdout = holdout.loc[
            holdout["baseline"].ge(reference["baseline"].median())
        ]

    results = []
    for row in holdout.itertuples():
        line = default_line(stat, row.baseline)
        outcomes = similar_outcomes(
            reference, stat, position, row.projection
        )
        if len(outcomes) == 0:
            continue
        earlier = played.loc[
            played["player_id"].eq(row.player_id)
            & (
                played["season"].lt(row.season)
                | (played["season"].eq(row.season) & played["week"].lt(row.week))
            ),
            stat,
        ]
        if earlier.empty:
            continue
        results.append({
            "probability": float(np.mean(outcomes > line)),
            "player_rate": float(np.mean(earlier > line)),
            "hit": float(getattr(row, stat) > line),
        })
    return pd.DataFrame(results)


def implied_probability(odds):
    """Convert American odds into the raw implied probability."""
    if odds == 0:
        return np.nan
    if odds < 0:
        return -odds / (-odds + 100)
    return 100 / (odds + 100)


def label(stat):
    """Format a stat column name for display."""
    return "Anytime TD" if stat == ANYTIME_TD else stat.replace("_", " ").title()


def format_number(value, suffix=""):
    """Format an optional number for a metric."""
    return f"{value:g}{suffix}" if pd.notna(value) else "N/A"


def show_forecast(player, stat, line, outcomes, over_odds, under_odds):
    """Show the selected event probability against the market."""
    chances = event_probabilities(outcomes, line)
    over_market = implied_probability(over_odds)
    under_market = implied_probability(under_odds)
    total_market = over_market + under_market
    no_vig = (
        over_market / total_market if np.isfinite(total_market) else np.nan
    )
    anytime = stat == ANYTIME_TD

    columns = st.columns(4)
    columns[0].metric(
        "Recent TD-game rate, adjusted" if anytime
        else "Recent form, adjusted",
        f"{player['projection']:.2f}" if anytime
        else f"{player['projection']:.1f}",
    )
    columns[1].metric(
        "Chance to score" if anytime else f"Over {line:g}",
        f"{chances['over']:.1%}",
    )
    columns[2].metric(
        "Does not score" if anytime else f"Under {line:g}",
        f"{chances['under']:.1%}",
    )
    # Pushes are refunded, so compare against the market without them.
    decided = chances["over"] + chances["under"]
    edge = chances["over"] / decided - no_vig if decided else np.nan
    columns[3].metric(
        "Edge vs no-vig market",
        f"{edge:+.1%}" if np.isfinite(edge) else "N/A",
    )
    if chances["push"]:
        st.caption(f"Chance of a push: {chances['push']:.1%}")
    if not anytime and len(outcomes):
        st.caption(
            f"Median result in comparable games: {np.median(outcomes):g}. "
            "Probabilities come from those results, not from recent form, "
            "which tends to overstate what high-end players do next."
        )

    context = st.columns(4)
    venue = "vs" if player["venue"] == "Home" else "@"
    context[0].metric("Game", f"{venue} {player['opponent']}")
    context[1].metric("Favored by", format_number(player["favored_by"]))
    context[2].metric("Game total", format_number(player["total_line"]))
    context[3].metric(
        "Team implied points", format_number(player["implied_points"])
    )
    conditions = [str(player["gameday"]), str(player["gametime"])]
    for column, suffix in (("roof", ""), ("temp", "°F"), ("wind", " mph wind")):
        if pd.notna(player[column]) and player[column] != "":
            conditions.append(f"{player[column]}{suffix}")
    st.caption(" · ".join(conditions))


def show_history(history, player, stat, line, outcomes):
    """Chart the player's game log and the forecast distribution."""
    log = history.loc[history["player_id"].eq(player["player_id"])].sort_values(
        ["season", "week"]
    ).tail(20).copy()
    log["game"] = (
        log["season"].astype(str) + " W" + log["week"].astype(str)
        + " " + log["opponent_team"]
    )
    log["result"] = np.where(log[stat] > line, "Over", "Not over")

    log_column, distribution_column = st.columns(2)
    with log_column:
        figure = px.bar(
            log,
            x="game",
            y=stat,
            color="result",
            color_discrete_map={"Over": "#2ca02c", "Not over": "#d62728"},
            category_orders={"game": log["game"].tolist()},
            title=f"Last {len(log)} games: {label(stat)}",
            labels={stat: label(stat), "game": ""},
        )
        figure.add_hline(y=line, line_dash="dash")
        st.plotly_chart(figure, width="stretch")
    with distribution_column:
        figure = px.histogram(
            x=outcomes,
            nbins=30,
            title=f"Results from {len(outcomes)} similar projections",
            labels={"x": label(stat)},
        )
        figure.add_vline(x=line, line_dash="dash", annotation_text=f"{line:g}")
        st.plotly_chart(figure, width="stretch")


def show_opponent(history, player, stat):
    """Analyze what the opponent has allowed to the player's position."""
    opponent = player["opponent"]
    position = player["position"]
    allowed = defense_allowed(
        history.loc[history["position"].eq(position)], stat
    )
    recent = allowed.groupby("opponent_team").tail(DEFENSE_WINDOW)
    ranking = (
        recent.groupby("opponent_team", as_index=False)[stat]
        .mean()
        .sort_values(stat, ascending=False)
        .reset_index(drop=True)
    )
    if opponent not in set(ranking["opponent_team"]):
        st.info("No games are available for this opponent.")
        return
    rank = ranking.index[ranking["opponent_team"].eq(opponent)][0] + 1
    opponent_average = ranking.loc[rank - 1, stat]
    league_average = ranking[stat].mean()
    unit = "TD-scoring players" if stat == ANYTIME_TD else label(stat).lower()

    columns = st.columns(3)
    columns[0].metric(
        f"{opponent} allows to {position}s / game",
        f"{opponent_average:.1f}",
        delta=f"{opponent_average - league_average:+.1f} vs league",
        delta_color="off",
    )
    columns[1].metric("Rank (1 = most allowed)", f"{rank} of {len(ranking)}")
    columns[2].metric(
        "Projection multiplier", f"{player['multiplier']:.2f}×"
    )

    ranking["team"] = np.where(
        ranking["opponent_team"].eq(opponent), opponent, "Other"
    )
    figure = px.bar(
        ranking,
        x="opponent_team",
        y=stat,
        color="team",
        color_discrete_map={opponent: "#d62728", "Other": "#9aa0a6"},
        category_orders={"opponent_team": ranking["opponent_team"].tolist()},
        title=(
            f"{unit.title()} allowed to {position}s per game "
            f"(last {DEFENSE_WINDOW})"
        ),
        labels={"opponent_team": "Defense", stat: unit.title()},
    )
    figure.add_hline(y=league_average, line_dash="dot")
    figure.update_layout(showlegend=False)
    st.plotly_chart(figure, width="stretch")

    trend = allowed.loc[allowed["opponent_team"].eq(opponent)].tail(16).copy()
    trend["game"] = (
        trend["season"].astype(str) + " W" + trend["week"].astype(str)
    )
    figure = go.Figure(go.Scatter(
        x=trend["game"], y=trend[stat], mode="lines+markers", name=opponent
    ))
    figure.add_hline(y=league_average, line_dash="dot")
    figure.update_layout(
        title=f"{opponent} trend against {position}s",
        yaxis_title=unit.title(),
    )
    st.plotly_chart(figure, width="stretch")

    columns_to_show = ["season", "week", "player_display_name", "team", stat]
    against = history.loc[
        history["opponent_team"].eq(opponent)
        & history["position"].eq(position)
    ].sort_values(["season", "week"], ascending=False)
    left, right = st.columns(2)
    left.markdown(f"#### Recent {position}s against {opponent}")
    left.dataframe(
        against[columns_to_show].head(15), width="stretch", hide_index=True
    )
    right.markdown(f"#### {player['display_name']} against {opponent}")
    head_to_head = against.loc[against["player_id"].eq(player["player_id"])]
    if head_to_head.empty:
        right.info("No meetings in the selected seasons.")
    else:
        right.dataframe(
            head_to_head[columns_to_show], width="stretch", hide_index=True
        )


def show_slate(linked, reference, stat):
    """List projections for every eligible player in the week's games."""
    st.caption(
        "Each line is a half point near the player's recent average, not a "
        "sportsbook line."
    )
    rows = []
    for player in linked.itertuples():
        if not np.isfinite(player.projection):
            continue
        line = default_line(stat, player.baseline)
        outcomes = similar_outcomes(
            reference, stat, player.position, player.projection
        )
        rows.append({
            "Date": player.gameday,
            "Game": f"{player.away_team} @ {player.home_team}",
            "Player": player.display_name,
            "Pos": player.position,
            "Team": player.team,
            "Opponent": player.opponent,
            "Games": player.games_played,
            "Recent form": player.projection,
            "Median outcome": (
                np.median(outcomes) if len(outcomes) else np.nan
            ),
            "Opponent multiplier": player.multiplier,
            "Line": line,
            "P(over)": 100 * event_probabilities(outcomes, line)["over"],
        })
    if not rows:
        st.info("No players have enough history for this statistic.")
        return
    st.dataframe(
        pd.DataFrame(rows).sort_values("Recent form", ascending=False),
        width="stretch",
        hide_index=True,
        column_config={
            "Recent form": st.column_config.NumberColumn(format="%.2f"),
            "Opponent multiplier": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "P(over)": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )


def show_accuracy(features, stat, position):
    """Report Brier scores and calibration for recent weeks."""
    results = backtest(features, stat, position)
    if results.empty:
        st.info("Select more seasons to backtest this statistic.")
        return
    model = np.mean((results["probability"] - results["hit"]) ** 2)
    player_rate = np.mean((results["player_rate"] - results["hit"]) ** 2)
    columns = st.columns(3)
    columns[0].metric("Model Brier score", f"{model:.3f}")
    columns[1].metric("Player hit-rate Brier score", f"{player_rate:.3f}")
    columns[2].metric("Backtested player-games", f"{len(results):,}")
    st.caption(
        f"Last {HOLDOUT_WEEKS} completed weeks, {position}s only. Lower is "
        "better. Lines are derived from recent averages, so this does not "
        "measure performance against sportsbook lines."
    )
    results["bucket"] = (results["probability"] * 10).round() / 10
    calibration = results.groupby("bucket", as_index=False).agg(
        predicted=("probability", "mean"),
        observed=("hit", "mean"),
        games=("hit", "size"),
    )
    figure = px.scatter(
        calibration,
        x="predicted",
        y="observed",
        size="games",
        hover_data=["games"],
        title="Calibration (points on the diagonal are well calibrated)",
        range_x=[0, 1],
        range_y=[0, 1],
    )
    figure.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash"}
    )
    st.plotly_chart(figure, width="stretch")


def main():
    """Render the player forecast dashboard."""
    st.set_page_config(
        page_title="NFL Player Forecast", page_icon="🏈", layout="wide"
    )
    st.title("🏈 NFL Player Event Forecast")

    season = nfl.get_current_season()
    schedule = load_schedule(season)
    open_weeks = sorted(
        schedule.loc[schedule["home_score"].isna(), "week"].unique().tolist()
    )
    if not open_weeks:
        st.info(f"The {season} schedule has no unplayed games.")
        return

    with st.sidebar:
        st.header("Game week")
        week = st.selectbox(f"{season} week", open_weeks, key="forecast_week")
        seasons = st.multiselect(
            "History seasons",
            list(range(season - 6, season + 1)),
            default=[season - 2, season - 1, season],
            key="forecast_seasons",
        )
        include_inactive = st.checkbox(
            "Include injured and practice-squad players",
            key="forecast_inactive",
        )
    if not seasons:
        st.warning("Select at least one history season.")
        return

    history = prior_games(load_history(tuple(sorted(seasons))), season, week)
    statuses = ["ACT", "RES", "PUP", "DEV"] if include_inactive else ["ACT"]
    linked = link_players_to_games(
        load_players(), schedule, season, week, statuses
    )
    # A game already played this week is not a forecast.
    linked = linked.loc[linked["home_score"].isna()]
    linked = linked.rename(columns={"gsis_id": "player_id"})
    if linked.empty or history.empty:
        st.warning("No players or history are available for this week.")
        return

    team_info = load_team_info()
    team_records = load_team_records(tuple(sorted(seasons)))
    displayed_teams = set(linked["away_team"]) | set(linked["home_team"])
    render_team_legend(displayed_teams, team_info, team_records)

    with st.sidebar:
        st.header("Player and event")
        matchups = sorted(
            (linked["away_team"] + " @ " + linked["home_team"]).unique()
        )
        matchup = st.selectbox(
            "Game",
            ["All games"] + matchups,
            format_func=lambda game: (
                "All games" if game == "All games" else " @ ".join(
                    team_label(team, team_info, team_records)
                    for team in game.split(" @ ")
                )
            ),
            key="forecast_game"
        )
        position = st.selectbox("Position", POSITIONS, key="forecast_position")
        stat = st.selectbox(
            "Event statistic",
            STATS_BY_POSITION[position],
            format_func=label,
            key=f"forecast_stat_{position}",
        )
        strength = st.slider(
            "Opponent adjustment strength", 0.0, 1.0, 0.5, 0.1,
            key="forecast_strength",
        )

    pool = linked.loc[linked["position"].eq(position)].copy()
    upcoming = pool.assign(
        opponent_team=pool["opponent"], season=season, week=week
    )
    features = add_features(history, stat, strength, upcoming)
    current = features.loc[features["upcoming"]].set_index("player_id")
    for column in ("baseline", "projection", "games_played"):
        pool[column] = pool["player_id"].map(current[column])
    pool["multiplier"] = pool["player_id"].map(
        current["opponent_factor"].pow(strength)
    )
    if matchup != "All games":
        pool = pool.loc[
            (pool["away_team"] + " @ " + pool["home_team"]).eq(matchup)
        ]
    pool = pool.sort_values("projection", ascending=False)
    eligible = pool.dropna(subset=["projection"])
    if eligible.empty:
        st.warning("No players with prior games match these filters.")
        return

    names = {
        row.player_id: (
            f"{row.display_name} "
            f"({team_label(row.team, team_info, team_records)} vs "
            f"{team_label(row.opponent, team_info, team_records)})"
        )
        for row in eligible.itertuples()
    }
    with st.sidebar:
        player_id = st.selectbox(
            "Player",
            list(names),
            format_func=names.__getitem__,
            key=f"forecast_player_{position}_{matchup}",
        )
        player = eligible.set_index("player_id", drop=False).loc[player_id]
        if stat == ANYTIME_TD:
            line = 0.5
        else:
            line = st.number_input(
                "Over/under line",
                min_value=0.0,
                value=default_line(stat, player["baseline"]),
                step=1.0,
                key=f"forecast_line_{player_id}_{stat}",
            )
        over_column, under_column = st.columns(2)
        over_odds = over_column.number_input(
            "Yes odds" if stat == ANYTIME_TD else "Over odds",
            value=-110, step=5, key="forecast_over_odds",
        )
        under_odds = under_column.number_input(
            "No odds" if stat == ANYTIME_TD else "Under odds",
            value=-110, step=5, key="forecast_under_odds",
        )

    reference = features.loc[~features["upcoming"]]
    outcomes = similar_outcomes(
        reference, stat, position, player["projection"]
    )
    st.subheader(f"{player['display_name']} · Week {week} · {label(stat)}")
    st.caption(
        "Forecasts assume the player plays a normal role; check injury reports."
    )
    if player["games_played"] < 4:
        st.warning(
            f"Only {int(player['games_played'])} prior game(s); treat this "
            "forecast with caution."
        )
    if len(outcomes) == 0:
        st.warning("Select more history seasons to estimate probabilities.")
        return

    forecast_tab, opponent_tab, slate_tab, accuracy_tab = st.tabs(
        ["Forecast", "Opponent analysis", "Week slate", "Model accuracy"]
    )
    with forecast_tab:
        show_forecast(player, stat, line, outcomes, over_odds, under_odds)
        show_history(history, player, stat, line, outcomes)
    with opponent_tab:
        show_opponent(history, player, stat)
    with slate_tab:
        show_slate(pool, reference, stat)
    with accuracy_tab:
        show_accuracy(features, stat, position)


if __name__ == "__main__":
    main()
