"""
    NFL Monte Carlo Game Simulator:
    Simulates NFL matchups using team ratings and displays
    results via a Plotly Dash dashboard. Rebuild of the PLotly app
    as Streamlit app. Run as streamlit run mcX.py
"""
import statistics

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from scipy.stats import norm
import nflreadpy as nfl
import datetime

from team_display import (
    load_team_info,
    load_team_records,
    render_team_legend,
    team_color,
    team_label,
)

# --- 1. Core Logic (Class Structure) ---
class Ratings:
    """Store average offensive and defensive performance ratings by team."""
    def __init__(self, df: pd.DataFrame):
        # Use the provided dataframe (df) directly for ratings
        self._ratings = df.groupby('team').mean()[['pf', 'pa']]
        self._avg_points = float(df['pf'].mean())
        self._std_points = float(df['pf'].std())
        if not np.isfinite(self._std_points) or self._std_points <= 0:
            self._std_points = 1.0

    @property
    def df(self):
        """Return the team offensive and defensive ratings dataframe."""
        return self._ratings

    @property
    def std_points(self):
        """Return the standard deviation of points scored."""
        return self._std_points

    @property
    def avg_points(self):
        """Return the average points scored across teams."""
        return self._avg_points

    def get_team_data(self, team):
        """Return the offensive and defensive ratings for a team."""
        return self._ratings.loc[team][['pf', 'pa']]

class Match:
    """Generate simulated scores from team offensive and defensive ratings."""
    def __init__(self, ratings: Ratings):
        self._ratings = ratings

    def compute_expected_points(self, t1, t2):
        """Return the expected points for each team in the matchup."""
        def compute_expected_points(off, opposing_def):
            return off * opposing_def / self._ratings.avg_points

        t1_pf, t1_pa = self._ratings.get_team_data(t1)
        t2_pf, t2_pa = self._ratings.get_team_data(t2)
        team1_mu = compute_expected_points(t1_pf, t2_pa)
        team2_mu = compute_expected_points(t2_pf, t1_pa)
        return team1_mu, team2_mu

    def generate_score(self, t1, t2) -> tuple[int, int]:
        """Generate an integer score for each team in the matchup."""
        team1_mu, team2_mu = self.compute_expected_points(t1, t2)
        team1_mu = max(0.0, float(team1_mu))
        team2_mu = max(0.0, float(team2_mu))
        
        # Generate scores using normal distribution based on mu and std
        score1 = norm.ppf(np.random.random(), team1_mu, self._ratings.std_points)
        score2 = norm.ppf(np.random.random(), team2_mu, self._ratings.std_points)
        
        # Ensure scores are integers for realism in the simulation
        return int(score1), int(score2)


class Simulator:
    """Run repeated matchup simulations and calculate win probabilities."""
    def __init__(self, match: Match, simulations=10000):
        self._match = match
        self._simulations = simulations

    def simulate(self, t1, t2):
        """Return simulated scores and outcome probabilities for a matchup."""
        scores = []
        for _ in range(self._simulations):
            score1, score2 = self._match.generate_score(t1, t2)
            scores.append((score1, score2))
        
        team1_scores = [score1 for score1, _ in scores]
        team2_scores = [score2 for _, score2 in scores]
        
        team1_wins = sum(1 for score1, score2 in scores if score1 > score2)
        team2_wins = sum(1 for score1, score2 in scores if score2 > score1)
        ties = sum(1 for score1, score2 in scores if score1 == score2)
        
        return {
            't1': team1_wins,
            't2': team2_wins,
            'tie': ties,
            'team1_scores': team1_scores,
            'team2_scores': team2_scores,
        }

# --- 2. Data Retrieval from NFL FastR schedule repository ---
# TODO: add the ability to select a range of years to build the model with

@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading NFL schedule data...")
def ratings_df(seasons):
    """Build a team-level schedule dataframe with points for and points against."""
    df = nfl.load_schedules(list(seasons)).to_pandas()
    home_games = df[
        ['season', 'week', 'home_team', 'home_score', 'away_score']
    ].rename(columns={
        'home_team': 'team',
        'home_score': 'pf',
        'away_score': 'pa'
    })
    away_games = df[
        ['season', 'week', 'away_team', 'home_score', 'away_score']
    ].rename(columns={
        'away_team': 'team',
        'home_score': 'pa',
        'away_score': 'pf'
    })
    return pd.concat(
        [home_games, away_games],
        ignore_index=True
    ).dropna().reset_index(drop=True)


# --- 3. Visualization Functions ---

def render_probability_figure(results):
    """Create a bar chart of win and tie probabilities for two teams."""
    t1_wins = results['t1']
    t2_wins = results['t2']
    ties = results['tie']
    fstyle = st.session_state.get('f_style')
    data = [st.session_state.get('team_one'), 'Tie', st.session_state.get('team_two')]
    probabilities = [t1_wins, ties, t2_wins]
    colors = [st.session_state.get('team1_color'), '#8993a4', st.session_state.get('team2_color')]
    
    fig = go.Figure(go.Bar(x=data,y=probabilities, marker_color=colors))
    fig.update_layout(
        title="Win Probability Distribution",
        xaxis_title="Team",
        yaxis_title="Probability",
        barmode='group',
        **fstyle
    )
    return fig

def plot_cdf(t1_score, t2_score):
    """Create an empirical cumulative distribution plot for two teams' scores."""
    cdf_figure = go.Figure()
    for team, team_scores, color in (
        (st.session_state.get('team_one'), t1_score, st.session_state.get('team1_color')),
        (st.session_state.get('team_two'), t2_score, st.session_state.get('team2_color')),
    ):
        sorted_scores = np.sort(team_scores)
        sample_indexes = np.linspace(
            0, len(sorted_scores) - 1, min(len(sorted_scores), 1000), dtype=int
        )
        cdf_figure.add_trace(
            go.Scatter(
                x=sorted_scores[sample_indexes],
                y=(sample_indexes + 1) / len(sorted_scores),
                mode="lines",
                name=team,
                line={"color": color, "width": 3},
                hovertemplate="Score: %{x:.1f}<br>Cumulative probability: %{y:.1%}<extra></extra>",
            )
        )
    cdf_figure.update_layout(
        title="Empirical cumulative score probability",
        xaxis_title="Points scored",
        yaxis={"title": "Cumulative probability", "tickformat": ".0%", "range": [0, 1]},
        template="plotly_white",
        margin={"l": 40, "r": 20, "t": 50, "b": 50},
    )
    return cdf_figure
    
# --- New Function: CDF Plotting ---
def render_cdf(scores, title, team_name):
    """Create a CDF plot for a single team's score distribution."""
    df = pd.DataFrame({'Score': scores})

    # Sort scores for better visualization of the cumulative function.
    df = df.sort_values(by='Score')

    # Calculate cumulative probabilities (empirical CDF).
    df['CDF'] = np.arange(1, len(df) + 1) / len(df)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['Score'],
        y=df['CDF'],
        mode='lines',
        name=team_name,
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Score",
        yaxis_title="Cumulative Probability",
        template="plotly_white",
        margin={'l': 40, 'r': 20, 't': 50, 'b': 50},
    )

    return fig


def render_score_distribution(team1_scores, team2_scores):
    """Create a histogram comparing score distributions for two teams."""
    # Since we need to plot density distributions side-by-side, we use subplots or a single plot strategy.
    # For simplicity in a standard Streamlit environment, we focus on individual visualizations or side-by-side comparison.
    # c_df = team_info()
    # color1 = c_df.query('team_abbr == @st.session_state.get("team_one")').reset_index(drop=True)['team_color'].at[0]
    # color2 = c_df.query('team_abbr == @st.session_state.get("team_two")').reset_index(drop=True)['team_color'].at[0]
    color1 = st.session_state.get('team1_color')
    color2 = st.session_state.get('team2_color')
    # Plot Team 1
    hist1 = go.Histogram(
        x=team1_scores,
        name=st.session_state.get('team_one'),
        marker_color=color1,
        opacity=0.6
    )
    # Plot Team 2
    hist2 = go.Histogram(
        x=team2_scores,
        name=st.session_state.get('team_two'),
        marker_color=color2,
        opacity=0.6
    )
    
    fig = go.Figure(data=[hist1, hist2], layout={"title": f"Score Distribution {st.session_state.get('team_one')} vs {st.session_state.get('team_two')}"})
    fig.update_layout(xaxis_title="Points Scored", yaxis_title="Density", showlegend=True)
    return fig

def render_differential_figure(team1_scores, team2_scores):
    """Create a histogram comparing the point differential between two teams."""
    score_diff = np.array(team1_scores) - np.array(team2_scores)
    
    # Calculate mean difference
    mean_diff = np.mean(score_diff)
    
    # Plot differential distribution
    fig = go.Figure(go.Histogram(
        x=score_diff,
        name="Score Difference",
        marker_color="#6c63c7",
        opacity=0.7
    ))
    title = (
        f"Point Differential: {st.session_state.get('team_one')} vs "
        f"{st.session_state.get('team_two')}"
    )
    fig.update_layout(title=title, xaxis_title="Points", yaxis_title="Density")
    
    # Add mean line for reference
    fig.add_hline(y=mean_diff, line_dash="dash", line_color="red", annotation_text=f"Mean: {mean_diff:.1f}")
    
    return fig

def render_scatter_plot(team1_scores, team2_scores):
    """Create a scatter plot of simulated scores for both teams."""
    scatter_step = max(1, len(team1_scores) // 5000)
    max_score = float(max(np.max(team1_scores), np.max(team2_scores)))
    joint_figure = go.Figure()
    joint_figure.add_trace(
        go.Scattergl(
            x=team1_scores[::scatter_step],
            y=team2_scores[::scatter_step],
            mode="markers",
            name="Simulated games",
            marker={"color": "#1769aa", "opacity": 0.28, "size": 6},
            hovertemplate=f"{st.session_state.get('team_one')}: %{{x:.1f}}<br>{st.session_state.get('team_two')}: %{{y:.1f}}<extra></extra>",
        )
    )
    joint_figure.add_trace(
        go.Scatter(
            x=[0, max_score],
            y=[0, max_score],
            mode="lines",
            name="Tie line",
            line={"color": "#e05a47", "dash": "dash"},
        )
    )
    joint_figure.update_layout(
        title="Joint score outcomes",
        xaxis_title=f"{st.session_state.get('team_one')} points",
        yaxis_title=f"{st.session_state.get('team_two')} points",
        template="plotly_white",
        margin={"l": 40, "r": 20, "t": 50, "b": 50},
    )
    return joint_figure
# --- 4. Streamlit Application ---

def initialize_app():
    """Initialize and render the Streamlit Monte Carlo game simulator."""
    st.set_page_config(page_title="Monte Carlo Game Sim", layout="wide")
    st.title("🏈 NFL Monte Carlo Predictor")
    st.caption(
        "Compare score distributions and win probabilities using selected "
        "historical seasons."
    )

    current_year = datetime.datetime.now().year
    available_seasons = list(range(1999, current_year + 1))
    default_seasons = [
        year for year in (current_year - 2, current_year - 1, current_year)
        if year in available_seasons
    ]
    with st.sidebar:
        st.header("Simulation setup")
        selected_seasons = st.multiselect(
            "Seasons",
            available_seasons,
            default=default_seasons,
            key="mcx_seasons"
        )

    if not selected_seasons:
        st.warning("Select at least one season to load team ratings.")
        st.stop()

    df_temp = ratings_df(tuple(sorted(selected_seasons)))
    if df_temp.empty:
        st.warning("No completed game scores are available for those seasons.")
        st.stop()
    ratings_obj = Ratings(df_temp)
    team_list = sorted(df_temp['team'].dropna().unique().tolist())
    teams_data = load_team_info()
    records = load_team_records(tuple(sorted(selected_seasons)))
    if not team_list:
        st.warning("No team ratings are available for those seasons.")
        st.stop()

    with st.sidebar:
        team1_default = "KC" if "KC" in team_list else team_list[0]
        team2_default = "SF" if "SF" in team_list else team_list[-1]
        team1_choice = st.selectbox(
            "Away",
            team_list,
            index=team_list.index(team1_default),
            format_func=lambda team: team_label(team, teams_data, records),
            key="mcx_team_one"
        )
        team2_choice = st.selectbox(
            "Home",
            team_list,
            index=team_list.index(team2_default),
            format_func=lambda team: team_label(team, teams_data, records),
            key="mcx_team_two"
        )
        simulation_count = st.slider(
            "Simulations",
            min_value=1000,
            max_value=50000,
            value=10000,
            step=1000,
            key="mcx_simulation_count"
        )
        run_simulation = st.button(
            "Run simulation",
            type="primary",
            use_container_width=True
        )

    if not run_simulation:
        st.info("Choose the matchup and settings in the sidebar, then run the simulation.")
        return
    if team1_choice == team2_choice:
        st.error("Select two different teams to run the simulation.")
        return

    with st.spinner(f"Simulating {simulation_count:,} matchups..."):
        match = Match(ratings_obj)
        simulator = Simulator(match, simulation_count)
        results = simulator.simulate(team1_choice, team2_choice)

    st.session_state['team_one'] = team1_choice
    st.session_state['team_two'] = team2_choice
    st.session_state['f_style'] = {
        "template": "plotly_white",
        "margin": {"l": 50, "r": 25, "t": 65, "b": 50},
    }
    st.session_state['team1_color'] = team_color(
        team1_choice, teams_data, "team_color"
    )
    st.session_state['team2_color'] = team_color(
        team2_choice, teams_data, "team_color"
    )

    render_team_legend([team1_choice, team2_choice], teams_data, records)
    st.header("Simulation results")
    metric_columns = st.columns(3)
    metric_columns[0].metric(
        f"{team_label(team1_choice, teams_data, records)} average",
        f"{statistics.mean(results['team1_scores']):.1f}"
    )
    metric_columns[1].metric(
        f"{team_label(team2_choice, teams_data, records)} average",
        f"{statistics.mean(results['team2_scores']):.1f}"
    )
    metric_columns[2].metric("Simulations", f"{simulation_count:,}")

    probability_tab, score_tab, matchup_tab = st.tabs(
        ["Outcome probabilities", "Score distributions", "Joint outcomes"]
    )
    with probability_tab:
        fig_prob = render_probability_figure(results)
        fig_prob.update_layout(**st.session_state['f_style'])
        st.plotly_chart(fig_prob, width='stretch')

        cdf_figure = plot_cdf(
            results['team1_scores'],
            results['team2_scores']
        )
        cdf_figure.update_layout(**st.session_state['f_style'])
        st.plotly_chart(cdf_figure, width='stretch')

    with score_tab:
        score_figure = render_score_distribution(
            results['team1_scores'],
            results['team2_scores']
        )
        score_figure.update_layout(**st.session_state['f_style'])
        st.plotly_chart(score_figure, width='stretch')

        differential_figure = render_differential_figure(
            results['team1_scores'],
            results['team2_scores']
        )
        differential_figure.update_layout(**st.session_state['f_style'])
        st.plotly_chart(differential_figure, width='stretch')

        box_figure = go.Figure(data=[
            go.Box(
                x=results['team1_scores'],
                name=team1_choice,
                fillcolor=st.session_state['team1_color']
            ),
            go.Box(
                x=results['team2_scores'],
                name=team2_choice,
                fillcolor=st.session_state['team2_color']
            )
        ])
        box_figure.update_layout(
            title="Score comparison",
            xaxis_title="Score",
            **st.session_state['f_style']
        )
        st.plotly_chart(box_figure, width='stretch')

    with matchup_tab:
        scatter_figure = render_scatter_plot(
            results['team1_scores'],
            results['team2_scores']
        )
        scatter_figure.update_layout(**st.session_state['f_style'])
        st.plotly_chart(scatter_figure, width='stretch')

    st.success("Simulation complete.")

if __name__ == "__main__":
    # Execute the Streamlit app only when this module is run directly.
    initialize_app()