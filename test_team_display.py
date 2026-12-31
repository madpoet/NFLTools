import unittest

import pandas as pd

from team_display import (
    calculate_team_records,
    team_color,
    team_label,
    team_logo_url,
)


class TeamDisplayTests(unittest.TestCase):
    def test_records_count_wins_losses_and_ties_for_completed_games(self):
        schedule = pd.DataFrame({
            "home_team": ["AAA", "BBB", "CCC"],
            "away_team": ["BBB", "CCC", "AAA"],
            "home_score": [24, 17, None],
            "away_score": [17, 17, None],
        })

        self.assertEqual(
            calculate_team_records(schedule),
            {"AAA": (1, 0, 0), "BBB": (0, 1, 1), "CCC": (0, 0, 1)},
        )

    def test_team_label_uses_csv_nickname_and_record(self):
        team_info = pd.DataFrame({
            "team_abbr": ["AAA"],
            "team_nick": ["Aces"],
            "team_color": ["#123456"],
            "team_logo_espn": ["https://example.com/aces.png"],
            "team_logo_squared": ["https://example.com/aces-square.png"],
        })

        self.assertEqual(
            team_label("AAA", team_info, {"AAA": (2, 1, 0)}),
            "Aces (AAA) · 2-1-0",
        )
        self.assertEqual(team_color("AAA", team_info), "#123456")
        self.assertEqual(
            team_logo_url("AAA", team_info),
            "https://example.com/aces.png",
        )

    def test_team_logo_uses_squared_logo_when_primary_is_missing(self):
        team_info = pd.DataFrame({
            "team_abbr": ["AAA"],
            "team_logo_espn": [None],
            "team_logo_squared": ["https://example.com/aces-square.png"],
        })

        self.assertEqual(
            team_logo_url("AAA", team_info),
            "https://example.com/aces-square.png",
        )


if __name__ == "__main__":
    unittest.main()
