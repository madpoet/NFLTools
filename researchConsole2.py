"""
Streamlit application for browsing NFL player data and fantasy statistics.

The module uses nflreadpy to load player records and Pandas DataFrames to
filter and summarize those records. Streamlit session state and widgets form
the user interface, while Plotly Express renders the charts.
"""

# TODO:
# - Convert games-played matrix values from NumPy objects to integers.
# - Count only games actually played for a better per-game average.
# - Select dropdown names from the player statistics table.
# 2026-12-16: Added a new cache called active_players which you pass the year to in instantiate
# It returns a two column dataframe of unique players display names and their position. 
# 2026m-12-16: Modified code to use only active players, though there are some bugs when 
# selecting players that don't appear exist, Aaron Rodgers being the prominent one
# it needs to be linked to player selection still. 
# - Add sekection of consecutive years. This may break the current season card...
# - Add the ability to click on a column in the datatable to update a chart to those values
# warnings allows the app to suppress third-party warnings at startup.
import warnings
# datetime supplies the current year used for season defaults.
import datetime
import plotly.express as px
# Pandas DataFrames hold and query the NFL player and weekly-stat records.
import pandas as pd
# nflreadpy loads the source player data and statistics from NFL datasets.
import nflreadpy as nfl
# Polars is currently unused; retained for compatibility with existing workflows.
# Streamlit provides the web widgets, session state, layout, and rendering.
import streamlit as st

from team_display import (
    load_team_info,
    load_team_records,
    render_team_legend,
    team_label,
)

# Suppress non-actionable warnings for a cleaner Streamlit output.
warnings.filterwarnings('ignore')

PLAYER_POSITIONS = ('QB', 'RB', 'WR', 'TE')

@st.cache_data
def load_players():
    """Load and cache player records, limited to selected draft years."""
    players = nfl.load_players().to_pandas()
    # Filtering by draft year keeps the roster options manageable.
    players = players[players['draft_year'].isin(
        [2026, 2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2016, 
         2015, 2014, 2013, 2012, 2011, 2010, 2009, 2008, 2007, 2006])]
    return players

@st.cache_data
def load_player_stats(years):
    """Load and cache weekly player statistics for one or more seasons."""
    stats = nfl.load_player_stats(years).to_pandas()
    return stats

@st.cache_data
def active_players(years) -> pd.DataFrame:
    """Load and return unique active player names and positions."""
    act_p = nfl.load_player_stats(years).to_pandas()
    return (
        act_p.loc[
            act_p['position'].isin(PLAYER_POSITIONS),
            ['player_display_name', 'position']
        ]
        .drop_duplicates()
    )

# --- HELPER METHODS ---

def get_player_score(
    player_stats: pd.DataFrame,
    player_name: str,
    position: str,
    season: int | list[int]
) -> tuple[pd.DataFrame, float, float, int]:
    """Return weekly PPR stats and season touchdown total for a player.

    The DataFrame and selected columns are position-specific because each
    position has relevant passing, rushing, receiving, and reception fields.
    """
    # Reject missing roster names, unknown seasons, or unsupported positions.
    seasons = [season] if isinstance(season, int) else list(season)
    if (
        player_name not in player_stats['player_display_name'].values
        or not set(seasons).intersection(player_stats['season'].unique())
    ):
        return pd.DataFrame(), 0.0, 0.0, 0

    player_score = player_stats[
        (player_stats['player_display_name'] == player_name)
        & (player_stats['season'].isin(seasons))
    ]

    # Quarterbacks use passing and rushing production in the score summary.
    if position == 'QB':
        player_score = player_score[['season', 'week', 'passing_yards', 'passing_tds',
         'sack_fumbles', 'rushing_fumbles', 'rushing_yards', 'rushing_tds', 'completions', 'attempts', 'passing_interceptions', 'fantasy_points_ppr', 'fumbles_lost_total']]
        total_tds: float = player_score['passing_tds'].sum() + player_score['rushing_tds'].sum()
        total_tos: float  = player_score['fumbles_lost_total'].sum() + player_score['passing_interceptions'].sum()
    # Running backs use both rushing and receiving production.
    elif position == 'RB':
        player_score = player_score[['season', 'week', 'rushing_yards', 'rushing_tds', 'carries', 'rushing_fumbles',
         'receiving_yards', 'receiving_tds', 'receptions', 'receiving_fumbles', 'fantasy_points_ppr', 'fumbles_lost_total']]
        total_tds: float = player_score['rushing_tds'].sum() + player_score['receiving_tds'].sum()
        total_tos: float = player_score['fumbles_lost_total'].sum()
    # Wide receivers and tight ends use receiving production.
    elif position == 'WR':
        player_score = player_score[['season', 'week', 'receiving_yards', 'receiving_tds', 'receptions', 'receiving_fumbles', 'fantasy_points_ppr', 'fumbles_lost_total']]
        total_tds: float = player_score['receiving_tds'].sum()
        total_tos: float = player_score['fumbles_lost_total'].sum()
    elif position == 'TE':
        player_score = player_score[['season', 'week', 'receiving_yards', 'receiving_tds', 'receptions', 'receiving_fumbles', 'fantasy_points_ppr', 'fumbles_lost_total']]
        total_tds: float = player_score['receiving_tds'].sum()
        total_tos: float = player_score['fumbles_lost_total'].sum()
    else:
        return pd.DataFrame(), 0.0, 0.0, 0
    games_played = int(len(player_score))
    return player_score.reset_index(drop=True), total_tds, total_tos, games_played

# --- STREAMLIT APP ENTRY POINT ---

def main() -> None:
    """Build the app layout, connect widgets to state, and render results."""
    # Configure the browser page and create the top-level Streamlit objects.
    st.set_page_config(page_title="NFL Fantasy Player Analyzer", layout="wide")
    st.title("NFL Fantasy Player Analyzer")
    
    # The session-state object stores UI choices and loaded DataFrames across reruns.
    if 'current_season' not in st.session_state:
        st.session_state['current_season'] = int(datetime.datetime.now().strftime('%Y'))
    # current_season = int(st.session_state['current_season'])
    st.session_state.setdefault('players', load_players())
    st.session_state.setdefault('stats', {})

    # ========== SECTION 1: YEAR SELECTION ==========
    available_seasons = list(range(2026, 2005, -1))
    default_seasons = [
        season for season in (2026, 2025, 2024)
        if season in available_seasons
    ]
    selected_years = st.multiselect(
        "Seasons",
        available_seasons,
        default=default_seasons,
        key="selected_seasons"
    )
    if not selected_years:
        st.warning("Select at least one season.")
        return

    selected_years = sorted(
        (int(year) for year in selected_years),
        reverse=True
    )
    active_season = selected_years[0]
    st.session_state['current_season'] = active_season
    st.session_state['years'] = selected_years

    player_list = active_players(selected_years)
    st.session_state['player_list'] = player_list

    # ========== SECTION 2: POSITION FILTER ==========
    position_filter = st.selectbox(
        "Filter by Position",
        ['All', *PLAYER_POSITIONS],
        key="position_filter"
    )
    if position_filter == 'All':
        filtered_players = player_list
    else:
        filtered_players = player_list[
            player_list['position'].eq(position_filter)
        ]

    print(
        f"Filtered players based on position: {len(filtered_players)} "
        f"players found for position {position_filter}"
    )

    # ========== SECTION 3: PLAYER SEARCH ==========
    if filtered_players.empty:
        st.warning("No players found for selected position")
        return

    player_options = (
        filtered_players['player_display_name'].dropna().sort_values().unique().tolist()
    )
    if not player_options:
        st.warning("No player names found")
        return

    selected_player = st.selectbox(
        "Search Player Name",
        player_options,
        key="player_search_0"
    )

    # ========== SECTION 4: LOAD YEARS AND STATS ==========
    # Load updated stats
    # The spinner is a Streamlit context manager that covers the data-load operation.
    with st.spinner("Loading player stats..."):
        
        # The cached loader returns a Pandas DataFrame and stores it in session state.
        recent_stats = load_player_stats(st.session_state['years'])
        st.session_state['stats'] = recent_stats
    # Use the current state season for filtering the loaded stats.
    active_season = int(st.session_state['current_season'])
    season_weeks = recent_stats.loc[
        recent_stats['season'].eq(active_season), 'week'
    ]
    current_week = int(season_weeks.max()) if not season_weeks.empty else 0
    
    # ========== SECTION 5: DISPLAY RESULTS ==========
    # Render the lookup heading and summary debug context.

     # get biographical data
    player_info = st.session_state['players'].query('display_name == @selected_player') if not st.session_state['players'].query('display_name == @selected_player').empty else pd.DataFrame()
    print(f"Player info for {selected_player}: {len(player_info)} rows")
    # Build a small HTML/CSS object for Streamlit's raw HTML renderer.
    bio_html = ""
    try:
        bio_data = player_info[['status', 'headshot', 'rookie_season', 'latest_team', 'height', 'weight', 'college_name', 'draft_team', 
                                'draft_year', 'draft_round', 'draft_pick', 'position', 'last_season']].copy()
        print(f"Biographical info for {selected_player}: {len(bio_data)} rows")
        # print(f"Biographical info columns: {bio_data.columns.tolist()}")
        # Identify fields that contain a non-null value for diagnostics.
        # header_row = [col for col in bio_data.columns.tolist() if not bio_data.iloc[0, bio_data.columns.get_loc(col)] is None]
        # print(f"Header row for biographical info: {header_row}")
        if not bio_data.empty:
            bio_html = f"""
            <style>
                /* Container for the bio card */
                .bio-card {{
                    border: 1px solid #ddd;
                    padding: 10px;
                    margin-bottom: 5px;
                    border-radius: 8px;
                    background-color: #f9f9f9;
                    font-family: sans-serif;
                    /* Explicitly remove margins to prevent spacing issues */
                    margin: 0; 
                }}
            
                /* Labels and values styling */
                .bio-label {{
                    font-weight: bold;
                    color: #333;
                    display: block;
                    margin-bottom: 5px;
                }}
            
                .bio-value {{
                    color: #555;
                }}
            
                /* Image styling */
                .bio-img {{
                    align-self: flex-start; /* Aligns image to the left column */
                    width: 350px;              /* Fixed width constraint */
                    height: auto;             /* Auto height */
                    max-width: 400x;         /* Fallback: won't exceed 100px if wider than 25% of container */
                    border-radius: 4px;       /* Rounded corners */
                    object-fit: cover;        /* Ensures image fills space nicely without stretching */
                }}
                .bio-result {{
                    display: flex;
                    flex-direction: column;
                    justify-content: flex-start;
                    align-items: flex-start;
                    padding: 5px;
                    color: #555;}}
            
                .container {{
                    display: flex;             /* Enables side-by-side layout */
                    justify-content: center;   /* Centers the columns horizontally */
                    align-items: stretch;      /* Makes columns equal height */
                    width: 100%;               /* Full width of container */
                }}
                
                /* Ensure text flows naturally within cards */
                .bio-card p, .bio-card span {{
                    line-height: 1.5;
                }}
            </style>
            
            <div class="container">
                <!-- LEFT COLUMN: IMAGE -->
                <div class="bio-card" style="text-align: left;">
                    <span class="bio-label">Headshot</span>
                    {f'<img src="{bio_data["headshot"].iloc[0]}" alt="Player Headshot" class="bio-img">'}
                    
                    <span class="bio-label">Status</span>
                    <span class="bio-value">{bio_data['status'].iloc[0]}</span>

                    <span class="bio-label">Rookie Season</span>
                    <span class="bio-value">{bio_data['rookie_season'].iloc[0]}</span>
                            
                    <span class="bio-label">Latest Team</span>
                    <span class="bio-value">{bio_data['latest_team'].iloc[0]}</span>

                     <span class="bio-label">Years Pro</span>
                    <span class="bio-value">{active_season - bio_data['rookie_season'].iloc[0] + 1}</span>
                    
                    
                </div>
            
                <!-- RIGHT COLUMN: TEXT INFO -->
                <div class="bio-card" style="text-align: right;">
                    <span class="bio-label">Height</span>
                    <span class="bio-value">{bio_data['height'].iloc[0]}</span>    
                    
                    <span class="bio-label">Weight</span>
                    <span class="bio-value">{bio_data['weight'].iloc[0]}</span>
                    
                    <span class="bio-label">College Name</span>
                    <span class="bio-value">{bio_data['college_name'].iloc[0]}</span>
                    
                    <span class="bio-label">Draft Team</span>
                    <span class="bio-value">{bio_data['draft_team'].iloc[0]}</span>
                    
                    <span class="bio-label">Draft Round</span>
                    <span class="bio-value">{bio_data['draft_round'].iloc[0]}</span>
                    
                    <span class="bio-label">Draft Pick</span>
                    <span class="bio-value">{bio_data['draft_pick'].iloc[0]}</span>
                    
                    <!-- Position (Keep it aligned right but slightly separated) -->
                    <div class="bio-card" style="text-align: right; margin-top: 10px;">
                        <span class="bio-label">Position</span>
                        <span class="bio-value">{bio_data['position'].iloc[0]}</span>
                    </div>
                </div>
            </div>
            """
            # print(f"Biographical info for {selected_player}:\n{bio_html}")
        # st.markdown("### Biographical Info")
        with st.expander("Biographical Info", expanded=False):
            st.html(bio_html)
    except KeyError as e:
        st.error(f"Could not render biographical info: {str(e)}")

    
    # st.markdown("### Lookup Player, Fantasy Points and Stats")
    # st.write(f"Years: {st.session_state['years']}")
    print(f"Active season: {active_season}, Selected player: {selected_player}")
    print(f"Years: {st.session_state['years']}")
    # print(st.session_state['stats'].head())
    if not active_season or len(st.session_state['years']) < 1:
        st.error("No valid season selected. Please select at least one year.")
        return
    
    # Resolve the player's position, then extract position-specific weekly stats.
    selected_position_rows = st.session_state['player_list'].loc[
        st.session_state['player_list']['player_display_name'].eq(selected_player),
        'position'
    ]
    selected_position = (
        str(selected_position_rows.iloc[0])
        if not selected_position_rows.empty else None
    )
    player_stats, total_tds, total_tos, games_played = get_player_score(
        st.session_state['stats'],
        selected_player,
        selected_position,
        st.session_state['years']
    )
    total_fps = player_stats['fantasy_points_ppr'].sum() if not player_stats.empty else 0
    avg_fps = player_stats['fantasy_points_ppr'].mean() if not player_stats.empty else 0
    print(f"Player stats for {selected_player} in season {active_season}: {len(player_stats)} rows")
    if player_stats.empty:
        with st.expander("Player Search Failed", expanded=False):
            st.warning(f"{' ' * 5}No stats found for {selected_player}")
    else:
        player_stats_ytd = player_stats.sort_values(by=['season', 'week'])
        team_info = load_team_info()
        team_records = load_team_records(tuple(sorted(selected_years)))
        displayed_teams = set()
        for column in ('team', 'opponent_team'):
            if column in player_stats_ytd:
                displayed_teams.update(
                    player_stats_ytd[column].dropna().unique()
                )
        render_team_legend(displayed_teams, team_info, team_records)
        chart_metrics = [
            column
            for column in player_stats_ytd.select_dtypes(include='number').columns
            if column not in {'season', 'week'}
        ]
        if chart_metrics:
            default_metrics = (
                ['fantasy_points_ppr']
                if 'fantasy_points_ppr' in chart_metrics
                else [chart_metrics[0]]
            )
            with st.sidebar:
                st.subheader("Player stat chart")
                selected_metrics = st.multiselect(
                    "Statistics to plot",
                    chart_metrics,
                    default=default_metrics,
                    key=(
                        f"metrics_{selected_player}_"
                        f"{'-'.join(map(str, selected_years))}"
                    )
                )
                chart_type = st.selectbox(
                    "Chart type",
                    ["Bar", "Line"],
                    key=f"chart_type_{selected_player}_{active_season}"
                )

            if not selected_metrics:
                st.info("Select at least one statistic to plot.")
            else:
                for selected_metric in selected_metrics:
                    fig_title = (
                        f"{selected_player}: "
                        f"{selected_metric.replace('_', ' ')} by week"
                    )
                    chart_options = {
                        "data_frame": player_stats_ytd,
                        "x": "week",
                        "y": selected_metric,
                        "color": "season",
                        "facet_col": "season",
                        "facet_col_wrap": min(3, len(selected_years)),
                        "labels": {
                            "y": selected_metric.replace("_", " ").title(),
                            "x": "Week",
                            "season": "Season"
                        },
                        "title": fig_title
                    }
                    if chart_type == "Line":
                        fig = px.line(**chart_options, markers=True)
                    else:
                        fig = px.bar(**chart_options, barmode="group")
                    st.plotly_chart(fig, width='stretch')
        # st.markdown(f'### {active_season} Totals')
        # totals for the current season
        season_label = (
            ", ".join(str(year) for year in st.session_state['years'])
            if len(st.session_state['years']) > 1
            else str(active_season)
        )
        with st.expander(f"{season_label} Totals", expanded=True):
            col1, col2 = st.columns(2)
            #add year to date summary of player stats
            with col1:
                st.metric('Total Touchdowns', total_tds)
            with col2:
                st.metric('Total Turnovers', total_tos)
            col_ab = True
            for col in player_stats_ytd.columns:
                if col not in ['season', 'week', 'player_display_name']:
                    total = player_stats_ytd[col].sum()
                    average_per_game = (
                        total / games_played if games_played else 0
                    )
                    if col_ab:
                        with col1:
                            st.metric(col.replace('_', ' '), total)
                            st.markdown(
                                f"*average per game {round(average_per_game, 2)} "
                                f"through week {current_week}*"
                            )
                        col_ab = False
                    else:
                        with col2:
                            st.metric(col.replace('_', ' '), total)
                            st.markdown(
                                f"*average per game {round(average_per_game, 2)} "
                                f"through week {current_week}*"
                            )
                        col_ab = True
                # st.write(f"Total {col} for {selected_player} in season {active_season}: {total}")
        # Query roster metadata separately from weekly performance records.
        # get biographical data
        # Render an additional summary object when the season column is available.
        # ========== SECTION 8: WEEKLY STATS DATAFRAME ==========
        if not player_stats.empty:
        #    st.markdown(f"### Weekly Player Stats Data for {selected_player}")
           # Copy the DataFrame before display so chart transformations do not mutate source data.
           df_display = player_stats.copy()
           for column in ('team', 'opponent_team'):
               if column in df_display:
                   df_display[column] = df_display[column].map(
                       lambda team: team_label(team, team_info, team_records)
                   )
           if 'week' not in df_display.columns:
               df_display = player_stats[['season', 'week']]
           # Streamlit renders the full DataFrame as an interactive table object.
           with st.expander(f"Data table for {season_label}", expanded=False):
                st.dataframe(
                    df_display,
                    width='stretch',
                    hide_index=True,
                    height=400,
                    column_config={"season": "Season", "week": "Week"}
                )
   
    # ========== SECTION 6: DEBUGGING OUTPUT ==========
    # Print the in-memory objects to the server console for debugging.
    print(f"Player stats for {selected_player}: {len(player_stats)} rows")
    print(f"Columns: {player_stats.columns.tolist()}")
    print(f"Total fantasy points: {total_fps}, Average fantasy points: {avg_fps}")
    print(f"Total touchdowns: {total_tds}, total turnovers: {total_tos}")     

if __name__ == "__main__":
    # Execute the Streamlit app only when this module is run directly.
    main()