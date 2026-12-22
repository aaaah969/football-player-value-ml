"""Page "Data explorer": the interactive side of the automated EDA report (2022-2025 development data).

Every number comes from files written by scripts/build_eda_report.py; this page fits nothing and never reads the
2026 test snapshot. Logic and chart options: app/eda_view.py (tested in tests/test_eda.py).
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eda_view as EV  # noqa: E402
import fair_value as FV  # noqa: E402
import ui_theme as UI  # noqa: E402

VIEWS = {"shape": ":material/bar_chart: Skewness and transforms", "pairs": ":material/grid_view: Pairplot",
         "groups": ":material/bubble_chart: PCA and groups"}


@st.cache_data(show_spinner=False)
def summary() -> dict:
    return EV.load_summary()


@st.cache_data(show_spinner=False)
def dots() -> pd.DataFrame:
    return EV.load_dots()


@st.cache_data(show_spinner=False)
def report_html() -> bytes:
    return EV.REPORT.read_bytes()


def card_header(title: str, caption: str) -> None:
    st.markdown(f"**{title}**")
    st.caption(caption)


S = summary()
PCA = S["pca"]
GROUPS = [g["name"] for g in PCA["clusters"]]

UI.apply()
UI.page_title("Exploratory data analysis · 2022–2025", "Data explorer")
st.markdown(f"What the model learned from: **{S['rows']:,} player rows** from four yearly snapshots. "
            "The 2026 test data are not used on this page.")
with st.container(horizontal=True, vertical_alignment="center"):
    view = st.segmented_control("View", list(VIEWS), format_func=VIEWS.get, default="shape", required=True,
                                key="eda_view", bind="query-params", label_visibility="collapsed")
    st.download_button("Full EDA report", report_html, file_name="eda_report.html", mime="text/html",
                       icon=":material/download:", on_click="ignore",
                       help="The automated report as one HTML file. It opens in any browser, also offline.")


def shape_view() -> None:
    cols = EV.usable_columns(S)
    names = S["transform_names"]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        col = st.selectbox("Column", list(cols), format_func=lambda c: cols[c]["label"], key="eda_col", width=340)
        c = cols[col]
        options = [k for k in names if k != "raw" and k in c["transforms"]]
        how = st.segmented_control("Transformation", options, format_func=names.get, required=True, key="eda_how",
                                   default="log1p" if "log1p" in options else options[0])
    if how not in options:                                       # the new column does not allow the old choice
        how = options[0]
    raw, new = c["transforms"]["raw"], c["transforms"][how]
    for side, stats, key, title, color in zip(
            st.columns(2, gap="medium"), (raw, new), ("raw", how), ("Before", f"After: {names[how]}"),
            (EV.MARKET, EV.MODEL)):
        with side, UI.card(f"eda-{'raw' if key == 'raw' else 'new'}"):
            card_header(title, f"This column is {EV.shape_words(stats['skew'])}.")
            with st.container(horizontal=True):
                change = {} if key == "raw" else {"delta_color": "off"}
                st.metric("Skewness", f"{stats['skew']:.2f}", border=True, help="0 = symmetric. Positive = a long tail "
                          "of high values.", **change)
                st.metric("Excess kurtosis", f"{stats['kurtosis']:.2f}", border=True,
                          help="0 = tails like a normal curve. High = many extreme values.", **change)
            axis = c["label"] if key == "raw" else f"{c['label']}, {names[key]}"
            st.echarts_chart(EV.histogram(c["histograms"][key], color, axis), height=260, key=f"eda_h_{key}_{col}",
                             alt=f"Histogram of {c['label']}, {title.lower()}, skewness {stats['skew']:.2f}")
    if c["zero_pct"] >= 40:
        st.info(f"{c['zero_pct']:.0f}% of the rows are 0 here. A transformation moves that spike but cannot spread it "
                "out, so the column stays skewed.", icon=":material/info:")

    left, right = st.columns([1.7, 1], gap="medium")
    with left, UI.card("eda-table"):
        card_header("Every column", "Market value first, then the most skewed inputs.")
        st.dataframe(EV.shape_table(S), hide_index=True, height=330, column_config={
            "Column": st.column_config.TextColumn(pinned=True),
            "Zeros": st.column_config.NumberColumn(format="percent"),
            "Missing": st.column_config.NumberColumn(format="percent")})
    with right, UI.card("eda-linear"):
        rows = {r["setup"]: r["median_error_pct"] for r in S["linear_check"]}
        card_header("Does the log help?", "Median error of a simple linear model, trained on 2022–2024 and checked on 2025.")
        st.echarts_chart(EV.linear_bars(S), height=170, key="eda_linear",
                         alt="; ".join(f"{k}: {v:.0f}%" for k, v in rows.items()))
        st.markdown("Taking the log of the **value** makes the big difference, so the final model predicts log value. "
                    "Its inputs stay unchanged: LightGBM only uses their order.")


def pair_view() -> None:
    cols = st.pills("Columns (pick 2 to 5)", list(EV.PAIR_LABELS), format_func=EV.PAIR_LABELS.get, key="eda_pairs",
                    selection_mode="multi", default=[EV.TARGET, "age", "games", "prev_log_value"])
    if not 2 <= len(cols) <= 5:
        st.info("Pick between 2 and 5 columns.", icon=":material/info:")
        return
    cols = [c for c in EV.PAIR_LABELS if c in cols]
    with UI.card("eda-pairs"):
        card_header("Every column against every other",
                    f"{len(dots()):,} random players of the 2025 snapshot, colored by the groups from the PCA view. "
                    "The diagonal shows each column's own distribution. Hover a dot for the name.")
        st.echarts_chart(EV.pairplot(dots(), cols, GROUPS), height=EV.pair_height(len(cols)),
                         key="eda_pair_" + "_".join(cols), alt="Pairplot of " + ", ".join(map(EV.pair_label, cols)))


def group_view() -> None:
    e = PCA["explained"]
    st.markdown(f"PCA squeezes {len(PCA['columns'])} columns into two numbers per player and still keeps "
                f"**{e[0] + e[1]:.0%} of the variance**. k-means then finds **{PCA['k']} groups**. Market value was not an "
                "input, yet the groups differ clearly in value.")
    with st.container(horizontal=True):
        for g in PCA["clusters"]:
            st.metric(f"{g['name']}, median value", FV.fmt_eur(g["median_value_eur"]), border=True)
    left, right = st.columns([1.5, 1], gap="medium")
    with left, UI.card("eda-pca", height="stretch"):
        card_header("Players on the first two components",
                    f"{len(dots()):,} of the {PCA['players']:,} players used. Hover a dot for the name and value.")
        st.echarts_chart(EV.pca_scatter(dots(), PCA), height=520, key="eda_pca_scatter",
                         alt="Players on two principal components, colored by group")
    with right:
        with UI.card("eda-load"):
            card_header("What the components mean", "PC1: playing time and output. PC2: age and past value.")
            st.echarts_chart(EV.loading_bars(PCA), height=290, key="eda_loadings", alt="Weights of each column on PC1 and PC2")
        with UI.card("eda-sil"):
            card_header("Why this number of groups", "A higher silhouette score means better separated groups.")
            st.echarts_chart(EV.silhouette_line(PCA), height=170, key="eda_silhouette",
                             alt=f"Silhouette score by number of groups, highest at {PCA['k']}")
    with UI.card("eda-groups"):
        card_header("The groups", "They describe the data. The value model does not use them.")
        t = pd.DataFrame(PCA["clusters"])
        st.dataframe(pd.DataFrame({"Group": t["name"], "Players": t["players"],
                                   "Median value": t["median_value_eur"].map(FV.fmt_eur), "Median age": t["age"],
                                   "Median games": t["games"], "Mean goals": t["goals"],
                                   "Mean int. cup minutes": t["intl_cup_minutes"]}), hide_index=True,
                     column_config={"Players": st.column_config.NumberColumn(format="localized")})


{"shape": shape_view, "pairs": pair_view, "groups": group_view}[view]()
UI.footer()
