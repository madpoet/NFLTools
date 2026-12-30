import unittest

import pandas as pd

import metric


def make_play_by_play():
    rows = []
    team_plays = {
        "AAA": {
            "defteam": "BBB",
            "yards_gained": [25, 22],
            "epa": [1.0, -1.0],
            "qb_hit": [1, 0],
            "interception": [0, 0],
        },
        "BBB": {
            "defteam": "AAA",
            "yards_gained": [5, 1],
            "epa": [-1.0, 1.0],
            "qb_hit": [0, 0],
            "interception": [1, 0],
        },
    }
    for team, values in team_plays.items():
        for index, yards in enumerate(values["yards_gained"]):
            rows.append(
                {
                    "season": 2025,
                    "game_id": f"{team}-game",
                    "play_id": index + 1,
                    "posteam": team,
                    "defteam": values["defteam"],
                    "epa": values["epa"][index],
                    "pass_attempt": 1,
                    "rush_attempt": 0,
                    "pass": 1,
                    "rush": 0,
                    "down": 3,
                    "ydstogo": 5,
                    "yardline_100": 50,
                    "yards_gained": yards,
                    "qb_dropback": 1,
                    "sack": int(team == "AAA" and index == 0),
                    "qb_hit": values["qb_hit"][index],
                    "interception": values["interception"][index],
                    "fumble_lost": 0,
                    "air_yards": 16,
                    "kickoff_attempt": 0,
                    "return_yards": None,
                    "kick_distance": None,
                    "return_team": None,
                }
            )
        rows.append(
            {
                "season": 2025,
                "game_id": f"{team}-kickoff",
                "play_id": 3,
                "posteam": None,
                "defteam": None,
                "epa": None,
                "pass_attempt": 0,
                "rush_attempt": 0,
                "pass": 0,
                "rush": 0,
                "down": None,
                "ydstogo": None,
                "yardline_100": None,
                "yards_gained": None,
                "qb_dropback": 0,
                "sack": 0,
                "qb_hit": 0,
                "interception": 0,
                "fumble_lost": 0,
                "air_yards": None,
                "kickoff_attempt": 1,
                "return_yards": 10 if team == "AAA" else 20,
                "kick_distance": 60,
                "return_team": team,
            }
        )
    return pd.DataFrame(rows)


class TeamMetricTests(unittest.TestCase):
    def test_susg_counts_sacks_as_offensive_plays(self):
        pbp = make_play_by_play()
        sack = pbp.iloc[0].copy()
        sack["play_id"] = 0
        sack["pass_attempt"] = 0
        sack["qb_dropback"] = 1
        sack["sack"] = 1
        sack["epa"] = -1.0
        sack["return_yards"] = 0
        sack["kick_distance"] = 0
        sack["return_team"] = "AAA"
        pbp = pd.concat([pbp, sack.to_frame().T], ignore_index=True)

        result = metric.susg(pbp, n_scripted=1).set_index("team")

        self.assertEqual(result.loc["AAA", "scripted_plays"], 1)
        self.assertEqual(result.loc["AAA", "scripted_success_rate"], 0.0)

    def test_situational_explosive_rate_is_above_or_below_league_baseline(self):
        result = metric.xepr(make_play_by_play()).set_index("team")

        self.assertAlmostEqual(result.loc["AAA", "xepr"], 0.5)
        self.assertAlmostEqual(result.loc["BBB", "xepr"], -0.5)

    def test_zero_pressure_does_not_create_an_infinite_conversion_ratio(self):
        result = metric.ptcr(make_play_by_play()).set_index("team")

        self.assertTrue(pd.isna(result.loc["AAA", "ptcr"]))
        self.assertEqual(result.loc["AAA", "pressures"], 0)

    def test_summary_has_one_row_per_team_season_and_optional_ngs_metric(self):
        pbp = make_play_by_play()
        ngs_data = pd.DataFrame(
            {
                "season": [2025, 2025],
                "team_abbr": ["AAA", "BBB"],
                "avg_time_to_throw": [2.5, 2.8],
            }
        )
        result = metric.build_team_metrics(pbp, ngs_data)

        self.assertEqual(len(result), 2)
        self.assertEqual(
            result.set_index("team").loc["AAA", "avg_time_to_throw"],
            2.5,
        )
        susg = metric.susg(pbp, n_scripted=1).set_index("team")
        self.assertEqual(susg.loc["AAA", "SUSG"], 1.0)
        self.assertNotIn("success", pbp.columns)
        self.assertNotIn("off_play_idx", pbp.columns)


if __name__ == "__main__":
    unittest.main()
