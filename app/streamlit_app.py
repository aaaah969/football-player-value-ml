"""Football player market value – Streamlit app entry point (navigation only).

Run from the repo root:  streamlit run app/streamlit_app.py
Pages live in app/app_pages/; their logic lives in tested modules (predictor.py, fair_value.py, fv_charts.py).
"""
from pathlib import Path

import streamlit as st

PAGES = Path(__file__).resolve().parent / "app_pages"

st.set_page_config(page_icon=":material/sports_soccer:", layout="wide")

page = st.navigation([
    st.Page(PAGES / "estimate.py", title="Estimate a value", icon=":material/euro:", default=True),
    st.Page(PAGES / "fair_value_check.py", title="Fair value check", icon=":material/balance:",
            url_path="fair-value"),
], position="top")
page.run()
