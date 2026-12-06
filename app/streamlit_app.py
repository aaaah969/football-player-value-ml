"""Football player market value – Streamlit app entry point (navigation only).

Run from the repo root:  streamlit run app/streamlit_app.py
Pages live in app/app_pages/; their logic lives in tested modules (predictor.py, fair_value.py, fv_charts.py).
"""
from pathlib import Path

import streamlit as st

PAGES = Path(__file__).resolve().parent / "app_pages"

st.set_page_config(page_icon=":material/sports_soccer:", layout="wide")

# Fair value check (iteration-3 model) opens first; the iteration-1 estimator is one click away.
page = st.navigation([
    st.Page(PAGES / "fair_value_check.py", title="Fair value check", icon=":material/balance:",
            default=True),
    st.Page(PAGES / "estimate.py", title="Estimate a value", icon=":material/euro:",
            url_path="estimate"),
], position="top")
page.run()
