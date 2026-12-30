"""Team-performance metrics derived from NFL play-by-play data."""

import pandas as pd


def _scrimmage_plays(pbp):
    """Return offensive pass and rush attempts without modifying the input."""
    return pbp.loc[
        (pbp["pass_attempt"] == 1) | (pbp["rush_attempt"] == 1)
    ].copy()


def susg(pbp, n_scripted=15):
    """Estimate the success-rate drop after a team's first offensive plays."""
    plays = pbp.loc[
        (pbp["pass_attempt"] == 1)
        | (pbp["rush_attempt"] == 1)
        | (pbp["qb_dropback"] == 1)
    ].copy()
    plays = plays.dropna(
        subset=["season", "game_id", "play_id", "posteam", "epa"]
    ).sort_values(["game_id", "play_id"])
    plays["success"] = plays["epa"] > 0
    plays["off_play_idx"] = (
        plays.groupby(["game_id", "posteam"]).cumcount() + 1
    )

    scripted = plays[plays["off_play_idx"] <= n_scripted]
    unscripted = plays[plays["off_play_idx"] > n_scripted]
    keys = ["season", "posteam"]
    scripted_rate = scripted.groupby(keys)["success"].agg(
        scripted_success_rate="mean",
        scripted_plays="size",
    )
    unscripted_rate = unscripted.groupby(keys)["success"].agg(
        unscripted_success_rate="mean",
        unscripted_plays="size",
    )
    result = scripted_rate.join(unscripted_rate, how="inner").reset_index()
    result["SUSG"] = (
        result["scripted_success_rate"] - result["unscripted_success_rate"]
    )
    return result.rename(columns={"posteam": "team"})


def late_down_efficiency(pbp):
    """Summarize EPA and success rate on third and fourth down plays."""
    plays = pbp.loc[
        ((pbp["pass"] == 1) | (pbp["rush"] == 1))
        & pbp["down"].isin([3, 4])
        & pbp["epa"].notna()
    ].copy()
    plays["success"] = plays["epa"] > 0
    summary = plays.groupby(["season", "posteam"]).agg(
        late_down_plays=("play_id", "count"),
        epa_per_play=("epa", "mean"),
        success_rate=("success", "mean"),
    ).reset_index()
    return summary.rename(columns={"posteam": "team"})


def prwr(pbp, ngs_data=None):
    """Return defensive pressure rate, optionally with team QB time to throw."""
    dropbacks = pbp.loc[pbp["qb_dropback"] == 1].copy()
    dropbacks["pressure"] = (
        (dropbacks["sack"] == 1) | (dropbacks["qb_hit"] == 1)
    ).astype(int)
    pressure = dropbacks.groupby(["season", "defteam"]).agg(
        dropbacks=("pressure", "size"),
        pressure_rate=("pressure", "mean"),
    ).reset_index().rename(columns={"defteam": "team"})

    if ngs_data is None:
        return pressure

    time_to_throw = (
        ngs_data.dropna(subset=["season", "team_abbr", "avg_time_to_throw"])
        .groupby(["season", "team_abbr"])["avg_time_to_throw"]
        .mean()
        .rename("avg_time_to_throw")
        .reset_index()
        .rename(columns={"team_abbr": "team"})
    )
    return pressure.merge(time_to_throw, on=["season", "team"], how="left")


def ptcr(pbp):
    """Calculate defensive turnovers per recorded pressure by season."""
    dropbacks = pbp.loc[pbp["qb_dropback"] == 1].copy()
    dropbacks["turnover"] = (
        (dropbacks["interception"] == 1) | (dropbacks["fumble_lost"] == 1)
    ).astype(int)
    dropbacks["pressure"] = (
        (dropbacks["sack"] == 1) | (dropbacks["qb_hit"] == 1)
    ).astype(int)

    summary = dropbacks.groupby(["season", "defteam"]).agg(
        pressures=("pressure", "sum"),
        turnovers=("turnover", "sum"),
    ).reset_index()
    summary["ptcr"] = summary["turnovers"].div(
        summary["pressures"].where(summary["pressures"] != 0)
    )
    return summary.rename(columns={"defteam": "team"})


def xepr(pbp):
    """Calculate explosive-play rate above the season's situational baseline."""
    plays = _scrimmage_plays(pbp)
    context_columns = ["season", "down", "ytg_bin", "fld_bin"]
    plays = plays.dropna(
        subset=[
            "season", "posteam", "down", "ydstogo", "yardline_100",
            "yards_gained",
        ]
    ).copy()
    plays["explosive"] = (
        ((plays["rush_attempt"] == 1) & (plays["yards_gained"] >= 15))
        | ((plays["pass_attempt"] == 1) & (plays["yards_gained"] >= 20))
    ).astype(int)
    plays["ytg_bin"] = pd.cut(
        plays["ydstogo"],
        bins=[0, 3, 6, 10, 100],
        labels=["1-3", "4-6", "7-10", "11+"],
        include_lowest=True,
    )
    plays["fld_bin"] = pd.cut(
        plays["yardline_100"],
        bins=[0, 20, 40, 60, 80, 100],
        labels=["red", "40-21", "60-41", "80-61", "backed"],
        include_lowest=True,
    )
    plays = plays.dropna(subset=["ytg_bin", "fld_bin"])

    expected = plays.groupby(context_columns, observed=True)["explosive"].mean()
    plays["expected_explosive_rate"] = pd.MultiIndex.from_frame(
        plays[context_columns]
    ).map(expected)
    summary = plays.groupby(["season", "posteam"]).agg(
        scrimmage_plays=("explosive", "size"),
        actual_explosive_rate=("explosive", "mean"),
        expected_explosive_rate=("expected_explosive_rate", "mean"),
    ).reset_index()
    summary["xepr"] = (
        summary["actual_explosive_rate"] - summary["expected_explosive_rate"]
    )
    return summary.rename(columns={"posteam": "team"})


def pdt(pbp):
    """Calculate QB-hit rate on completed deep pass attempts (15+ air yards)."""
    deep = pbp.loc[
        (pbp["pass_attempt"] == 1) & (pbp["air_yards"] >= 15)
    ].copy()
    deep["qb_hit"] = deep["qb_hit"].fillna(0)
    summary = deep.groupby(["season", "defteam"]).agg(
        deep_pass_attempts=("play_id", "count"),
        qb_hits=("qb_hit", "sum"),
    ).reset_index()
    summary["hit_rate_on_deep"] = (
        summary["qb_hits"] / summary["deep_pass_attempts"]
    )
    return summary.rename(columns={"defteam": "team"})


def kryoe(pbp):
    """Calculate return yards above the season-specific distance-bin average."""
    returns = pbp.loc[
        (pbp["kickoff_attempt"] == 1)
        & pbp["return_yards"].notna()
        & pbp["kick_distance"].notna()
    ].copy()
    returns["dist_bin"] = pd.cut(
        returns["kick_distance"],
        bins=[0, 50, 60, 70, 80, 120],
        include_lowest=True,
    )
    returns = returns.dropna(subset=["dist_bin", "season", "return_team"])
    expected = returns.groupby(
        ["season", "dist_bin"], observed=True
    )["return_yards"].mean()
    returns["expected_return_yards"] = pd.MultiIndex.from_frame(
        returns[["season", "dist_bin"]]
    ).map(expected)
    returns["ryoe"] = returns["return_yards"] - returns["expected_return_yards"]
    summary = returns.groupby(["season", "return_team"]).agg(
        returns=("ryoe", "size"),
        ryoe=("ryoe", "mean"),
    ).reset_index()
    return summary.rename(columns={"return_team": "team"})


def build_team_metrics(pbp, ngs_data=None):
    """Merge metric summaries into one row per team and season."""
    summaries = [
        susg(pbp),
        late_down_efficiency(pbp),
        prwr(pbp, ngs_data),
        ptcr(pbp),
        xepr(pbp),
        pdt(pbp),
        kryoe(pbp),
    ]
    combined = summaries[0]
    for summary in summaries[1:]:
        combined = combined.merge(
            summary,
            on=["season", "team"],
            how="outer",
            validate="one_to_one",
        )
    return combined.sort_values(["season", "team"]).reset_index(drop=True)
