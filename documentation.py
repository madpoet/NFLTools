"""Display the workspace README inside the app."""

from pathlib import Path

import streamlit as st


st.markdown(Path(__file__).with_name("README.md").read_text(encoding="utf-8"))
