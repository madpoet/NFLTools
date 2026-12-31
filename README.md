# NFL Tools

NFL Tools is a collection of Streamlit dashboards for exploring NFL games,
player statistics, and model forecasts. Use the sidebar to choose a page; this
README is also available under **Documents** in the app.

## Requirements

- Python 3.14, as used in the original project.
- Internet access for nflverse schedules, player and team statistics, and
  play-by-play data through `nflreadpy`. The first load, especially of
  play-by-play data, can take time and use substantial memory.
- The packages in `requirements.txt`: Streamlit, nflreadpy, NumPy, pandas,
  Plotly, Polars, PyArrow, scikit-learn, SciPy, and joblib. PyArrow supports
  conversion of nflreadpy's Polars data to pandas.

### Setup and launch

From a terminal, create an isolated environment with a pyenv-managed Python
3.14 interpreter and install the requirements:

```bash
cd ~/Documents/NFLTools
pyenv shell 3.14.0
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run NFLTools.py
```

Install the selected Python version with pyenv first if it is not already
available. Streamlit prints the local URL to open in a browser. Use
`python -m streamlit` to ensure that the Streamlit command uses the active
environment. You can also run an individual page with, for example,
`python -m streamlit run mcX.py`.

## Prediction pages

### Bonsai Predictor

Simulates game scores using historical team strength and walk-forward
predictions. Choose the simulations per game, seasons, weeks, teams, and game
status in the sidebar. **Slate overview** summarizes projections and market
totals where available; **Model evaluation** compares predictions with
completed results, including accuracy and calibration; **Matchup explorer**
shows score distributions and probabilities for an individual game.

### Forest Predictor

Builds Random Forest models from historical game features to project upcoming
outcomes, point totals, and margins. Filter by season, week, and team. The
**Upcoming slate** and **Matchup explorer** show projections and historical
inputs; **Model validation** presents chronological holdout errors and
comparisons to simple baselines; **Team history** shows past scoring profiles.
Feature importance is available below the tabs.

### Ridge Predictor

Uses standardized Ridge regression to project game totals and home margins
from history-only team features. Adjust the regularization strength, filter
seasons, weeks, and teams, compare upcoming projections, inspect chronological
holdout errors against training-average baselines, and explore standardized
model coefficients.

### Monte Carlo Predictor

Choose historical seasons, an away team, a home team, and a simulation count,
then select **Run simulation**. The simulator derives offensive and defensive
ratings from completed game scores and repeatedly samples matchup scores.
results include win and tie probabilities, cumulative and score distributions,
score differentials, and joint outcomes. Team identity badges across the
dashboards use logos, nicknames, and colors from the included
`teamsCached.csv` file; their W-L-T records aggregate completed games across
the currently selected seasons.

### Player Event Forecast

Select an upcoming week, history seasons, matchup, position, statistic, and
player. Adjust the opponent-strength weighting, line, and American odds; the
page also supports anytime-touchdown events. **Forecast** displays estimated
event probabilities and player history; **Opponent analysis** explores
historical production allowed; **Week slate** compares eligible players; and
**Model accuracy** backtests past forecasts. Players are associated with games
through their current team. Forecasts assume a normal role and do not account
for injuries or role changes; check current reports.

## Analysis pages

### Player Prop Analyzer

Select seasons, position, player, team, opposing defense, statistic, line, and
American odds. Compare the player's game values with production allowed by the
chosen defense. **Distributions** offers histogram, box, and violin views;
**Game trends** shows recent performance and the game log; **Line and odds**
compares historical over/under rates with implied odds. The bootstrap control
sets the number of resamples used for a mean interval.

### Player Research Console

Select one or more seasons, a position, and a player to explore weekly player
statistics and fantasy production. View biographical information when
available, totals and averages, and the game-by-game table. Sidebar chart
controls select one or more statistics and a line or bar visualization, with
seasons shown separately.

### Penalty Dashboard

Filter accepted penalty plays by season, team, and week. **Team overview**
summarizes counts, yards, per-game rates, and weekly trends; **Game detail**
lists team-game summaries; **Compare a game** compares penalties and yards for
the teams in a selected game. **Forecast** uses Random Forest models and
previous team and opponent games to estimate upcoming penalty counts and yards,
and reports chronological holdout errors and an over-line Brier score against
baselines when enough data is available.

### Team Performance Metrics

Explore team-season metrics derived from nflreadpy play-by-play data. Select
seasons and teams, then compare any three metrics in a 3D scatter plot or view
a team-by-season surface or 3D trend lines for one metric. Optional Next Gen
Stats adds average QB time to throw. The page reports sample sizes and explains
the metric definitions and limitations.

Some NFL data analysis calculations and functions from ARIEL CALISTA and the Substack article:
https://arielcalista.substack.com/p/optimizing-nfl-predictive-models-b72

## Data and limitations

The dashboards retrieve nflverse data via `nflreadpy`, so availability depends
on the upstream datasets and the selected seasons. Bonsai and Forest currently
use the 2024–2026 schedule range; the Research Console offers 2006–2026.
Forecasts and historical rates are estimates, not guarantees, and are intended
for research and entertainment rather than financial advice.

`bonsai_predictor.py` and `forest_classifier.py` provide the corresponding
dashboard models. When run directly, these scripts can write prediction or
model files to the current directory; the dashboards build their own results
and do not require those generated files.
