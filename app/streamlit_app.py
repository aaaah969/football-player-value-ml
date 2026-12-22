"""Football player market value – Streamlit app entry point (navigation only).

Run from the repo root:  streamlit run app/streamlit_app.py
Pages: "Fair value check" (saved 2026 results; logic in fair_value.py and fv_charts.py), "Value predictor"
(what-if and new-player estimates from the saved model; logic in src/predictor.py, src/feature_inputs.py and
predictor_view.py) and "Data explorer" (EDA of the 2022-2025 data; logic in eda_view.py). Player photos are local files (player_images.py); nothing needs the internet.
Design: .streamlit/config.toml (colors, fonts) and ui_theme.py (cards, glow, player cards); flags: league_flags.py.
"""
from pathlib import Path

import streamlit as st

PAGES = Path(__file__).resolve().parent / "app_pages"

st.set_page_config(page_icon=":material/sports_soccer:", layout="wide")

# Fair value check: saved 2026 predictions (no model needed).
# Value predictor: hypothetical estimates from the saved LightGBM model (what-if and new player).
page = st.navigation([
    st.Page(PAGES / "fair_value_check.py", title="Fair value check", icon=":material/balance:",
            default=True),
    st.Page(PAGES / "value_predictor.py", title="Value predictor", icon=":material/calculate:"),
    st.Page(PAGES / "data_explorer.py", title="Data explorer", icon=":material/query_stats:"),
    # the course's first model (iteration 1), kept at its old address
    st.Page(PAGES / "estimate.py", title="Estimate a value", icon=":material/euro:", url_path="estimate"),
], position="top")
page.run()
