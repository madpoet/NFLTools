"""Navigation for the NFL analysis and prediction dashboards."""

import streamlit as st


def run():
    """Run the selected Streamlit page."""
    st.set_page_config(
        page_title="NFL Tools",
        page_icon=":material/sports_football:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        st.markdown("## :material/sports_football: NFL Tools")
        st.caption("Predictions, player research, and game analysis")
        st.divider()

    pages = {
        "Predictions": [
            st.Page("bonsai_dashboard.py", title="Bonsai Predictor", icon=":material/insights:"),
            st.Page("forest_dashboard.py", title="Forest Predictor", icon=":material/forest:"),
            st.Page("ridge_dashboard.py", title="Ridge Predictor", icon=":material/show_chart:"),
            st.Page("mcX.py", title="Monte Carlo Predictor", icon=":material/casino:"),
            st.Page("playerForecast.py", title="Player Event Forecast", icon=":material/person_search:"),
        ],
        "Analysis": [
            st.Page("reviewOdds.py", title="Player Prop Analyzer", icon=":material/query_stats:"),
            st.Page("researchConsole2.py", title="Player Research Console", icon=":material/manage_search:"),
            st.Page("penalty_dashboard.py", title="Penalty Dashboard", icon=":material/flag:"),
            st.Page("metrics_dashboard.py", title="Team Performance Metrics", icon=":material/monitoring:"),
        ],
        "Documents": [
            st.Page("documentation.py", title="README", icon=":material/menu_book:"),
        ],
    }

    st.navigation(pages).run()


if __name__ == "__main__":
    run()
