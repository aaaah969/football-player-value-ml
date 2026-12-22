"""Page "Estimate a value" (iteration-1 model; plan item B-M6). The app's entry point is app/streamlit_app.py.

Run from the repo root:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predictor as P  # noqa: E402  (app/predictor.py)
import ui_theme as UI  # noqa: E402


# --------------------------------------------------------------------------- cached loading (once per server)
@st.cache_resource
def get_artifacts():
    return P.load_artifacts()


@st.cache_resource
def get_explainer():
    return P.Explainer(get_artifacts())


@st.cache_data
def get_players():
    return P.load_players()


@st.cache_data
def get_tables():
    m = P.MODELS
    return (pd.read_csv(m / "task3_cv_comparison.csv"), pd.read_csv(m / "task4_shap_global.csv"),
            pd.read_csv(m / "task4_bias_by_league.csv"), pd.read_csv(m / "task4_bias_by_country.csv"))


art = get_artifacts()
schema = art.schema
NUM, CAT, LABELS = schema["numeric"], schema["categories"], schema["labels"]
LEAGUE_NAMES = CAT["league_id"]["names"]


# --------------------------------------------------------------------------- shared result view
def push_chart(pushes: pd.Series, X: pd.DataFrame, n: int = 10) -> go.Figure:
    order = pushes.abs().sort_values(ascending=False).index
    top, rest = pushes[order[:n]], pushes[order[n:]].sum()
    names = [f"{LABELS.get(f, f)} = {_show(X.iloc[0][f], f)}" for f in top.index] + [f"{len(order) - n} other features"]
    vals = list(top.values) + [rest]
    fig = go.Figure(go.Bar(
        x=vals[::-1], y=names[::-1], orientation="h",
        marker_color=["#00a888" if v > 0 else "#eb6263" for v in vals[::-1]],
        text=[f"×{np.exp(v):.2f}" for v in vals[::-1]], textposition="outside",
        hovertemplate="%{y}<br>push on log value: %{x:.2f}<extra></extra>"))
    fig.add_vline(x=0, line_color="#71717A", line_width=1)
    pad = max(abs(min(vals)), abs(max(vals))) * 0.25
    fig.update_layout(height=40 * (n + 1) + 60, margin=dict(l=10, r=10, t=10, b=30),
                      xaxis=dict(title="push on log value (right = raises value)",
                                 range=[min(min(vals), 0) - pad, max(max(vals), 0) + pad]),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig


def _show(v, f):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "unknown"
        return f"{v:.0f}" if float(v).is_integer() or abs(v) >= 100 else f"{v:.2f}" if abs(v) < 1 else f"{v:.1f}"
    if f == "league_id":
        return LEAGUE_NAMES.get(v, v)
    return str(v)


def show_result(X: pd.DataFrame, warnings: list, actual: float | None = None, split: str | None = None):
    res = P.predict(art, X)
    c1, c2, c3 = st.columns([1.2, 1.4, 1.2])
    c1.metric("Estimated market value", P.fmt_eur(res["value"]),
              help="A model estimate of the Transfermarkt market value – not a transfer fee.", border=True)
    c2.metric(f"{res['coverage']:.0%} range", f"{P.fmt_eur(res['low'])} – {P.fmt_eur(res['high'])}",
              help=f"In cross-validation, {res['coverage']:.0%} of training players had their real value inside "
                   "a range built this way (it is wide because typical errors are ~46%).", border=True)
    if actual is not None:
        inside = res["low"] <= actual <= res["high"]
        c3.metric("Real Transfermarkt value", P.fmt_eur(actual),
                  delta=f"{(res['value'] - actual) / actual:+.0%} model vs real", delta_color="off", border=True)
        note = "inside" if inside else "**outside**"
        seen = ("This player was in the **test set**: the model never saw him while learning."
                if split == "test" else
                "This player was in the **training set**: the model has seen his value, so treat this as a "
                "best case, not a test.")
        st.caption(f"Real value is {note} the range. {seen}")
    for w in warnings:
        st.warning(w)

    base, pushes = get_explainer().explain(X)
    st.subheader("Why this value?")
    left, right = st.columns([1.15, 1])
    with left:
        st.plotly_chart(push_chart(pushes, X), width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown(f"The model starts from the **average player ({P.fmt_eur(np.expm1(base))})** and each feature "
                    "multiplies it up or down. The biggest effects:")
        for r in P.plain_reasons(pushes, X, LABELS):
            st.markdown("- " + r.replace("League = " + X.iloc[0]["league_id"],
                                         "League = " + LEAGUE_NAMES.get(X.iloc[0]["league_id"], X.iloc[0]["league_id"])))
        st.caption("Pushes are SHAP values on the log scale; ×1.50 means +50%, ×0.70 means −30%. "
                   "They multiply together to give the estimate.")


# --------------------------------------------------------------------------- what-if form state
def ensure_defaults():
    for col, spec in NUM.items():
        st.session_state.setdefault(f"in_{col}", float(spec["default"]))
    for col, v in schema["defaults"].items():
        st.session_state.setdefault(f"in_{col}", v)
    st.session_state.setdefault("in_caps_unknown", False)
    st.session_state.setdefault("in_contract_unknown", False)
    st.session_state.setdefault("mode", "Existing player")


def load_into_form(player: pd.Series):
    for k, v in P.inputs_from_player(player).items():
        st.session_state[f"in_{k}"] = v
    st.session_state["mode"] = "What-if player"


ensure_defaults()

# --------------------------------------------------------------------------- page
UI.apply()
UI.page_title("First model · iteration 1", "Estimate a value")
st.markdown("Estimate a player's **Transfermarkt market value** from his profile and last 12 months of matches, "
            "with an honest **range** and a plain explanation. Reference date: **12 June 2026**.")
st.caption("This is the course's first model. It does not see past values, so its typical error is about 46%. "
           "The later model on the other pages has a typical error of about 25%.")
tab_value, tab_model = st.tabs(["💶 Estimate a value", "📊 How the model works"])

with tab_value:
    mode = st.radio("Start from", ["Existing player", "What-if player"], horizontal=True, key="mode",
                    help="Pick a real player, or type your own player and change anything to see the effect.")

    if mode == "Existing player":
        players = get_players()
        pick = st.selectbox("Search a player (type a name)", players.index, index=None,
                            format_func=lambda i: players.at[i, "label"], placeholder="e.g. Bukayo Saka")
        if pick is None:
            st.info(f"{len(players):,} active players from 33 leagues. Type to search, or switch to **What-if player**.")
        else:
            p = players.loc[pick]
            st.button("✏️ Use this player as a what-if starting point", on_click=load_into_form, args=(p,))
            X = players.loc[[pick], art.features]            # the exact Task 2 features of this player
            _, warns = P.validate(P.inputs_from_player(p), schema)   # real data: show warnings only
            show_result(X, warns, actual=float(p["value_eur"]), split=p["split"])

    else:
        st.markdown("Change any input – the estimate updates at once.")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Profile**")
            pos = st.selectbox("Position", CAT["position"]["options"], key="in_position")
            subs = schema["sub_positions"][pos]
            if st.session_state.get("in_sub_position") not in subs:
                st.session_state["in_sub_position"] = subs[0]
            st.selectbox("Sub-position", subs, key="in_sub_position")
            st.selectbox("Foot", CAT["foot"]["options"], key="in_foot")
            for col in ("age", "height_in_cm"):
                s = NUM[col]
                st.number_input(s["label"], s["min_allowed"] * 1.0, s["max_allowed"] * 1.0, step=s["step"] * 1.0,
                                key=f"in_{col}")
        with c2:
            st.markdown("**Club & country**")
            st.selectbox("League", CAT["league_id"]["options"], key="in_league_id",
                          format_func=lambda c: LEAGUE_NAMES.get(c, c))
            st.selectbox("Nationality", CAT["country_of_citizenship"]["options"], key="in_country_of_citizenship")
            unknown_contract = st.checkbox("Contract end unknown", key="in_contract_unknown")
            s = NUM["contract_months_left"]
            st.number_input(s["label"], 0.0, s["max_allowed"] * 1.0, step=1.0, key="in_contract_months_left",
                            disabled=unknown_contract)
            unknown_caps = st.checkbox("Caps unknown", key="in_caps_unknown")
            for col in ("international_caps", "international_goals"):
                s = NUM[col]
                st.number_input(s["label"], 0.0, s["max_allowed"] * 1.0, step=1.0, key=f"in_{col}",
                                disabled=unknown_caps)
        with c3:
            st.markdown("**Last 12 months**")
            for col in ("games", "minutes", "goals", "assists", "yellow", "red"):
                s = NUM[col]
                st.number_input(s["label"], 0.0, s["max_allowed"] * 1.0, step=s["step"] * 1.0, key=f"in_{col}")

        inputs = {k[3:]: v for k, v in st.session_state.items() if k.startswith("in_")}
        if inputs.get("caps_unknown"):
            inputs["international_caps"] = inputs["international_goals"] = 0.0
        errors, warns = P.validate(inputs, schema)
        st.divider()
        if errors:
            for e in errors:
                st.error(e)
            st.info("Fix the inputs above to see an estimate.")   # no st.stop(): it would also blank the other tab
        else:
            show_result(P.build_features(inputs, art.features), warns)

with tab_model:
    cv, shap_global, bias_league, bias_country = get_tables()
    card, interval = art.card, art.interval
    st.subheader("The model")
    st.markdown(
        f"- **Algorithm:** Histogram Gradient Boosting (tuned), chosen over Ridge and Random Forest by 5-fold "
        f"cross-validation.\n"
        f"- **Data:** {card['train_rows']:,} training players; {card['test_rows']:,} test players held back and "
        f"used **once**.\n"
        f"- **Target:** log(1 + market value). Predictions are turned back into euros.")
    t = card["test_once"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test R² (log)", f"{t['R2 (log)']:.3f}", help="Share of the differences in value the model explains.", border=True)
    m2.metric("CV R² (log)", f"{card['cv_5fold_on_train']['R2 (log)']:.3f}", border=True)
    m3.metric("Typical error (test)", f"{t['median APE (%)']:.0f}%", help="Median absolute % error.", border=True)
    m4.metric("Range coverage (CV)", f"{interval['oof_coverage']['overall']:.0%}",
              help="Share of training players whose real value fell inside their 80% range (out-of-fold).", border=True)

    st.subheader("What drives value (SHAP, 3,000 training players)")
    sg = shap_global.rename(columns={shap_global.columns[0]: "feature"}).head(12)
    sg["feature"] = sg["feature"].map(lambda f: LABELS.get(f, f))
    fig = go.Figure(go.Bar(x=sg["share_of_abs_shap_pct"][::-1], y=sg["feature"][::-1], orientation="h",
                           marker_color=UI.PURPLE, text=sg["share_of_abs_shap_pct"][::-1].map(lambda v: f"{v:.1f}%"),
                           textposition="outside"))
    fig.update_layout(height=420, margin=dict(l=10, r=40, t=10, b=30), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis_title="share of all SHAP pushes (%)")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.subheader("Model comparison (5-fold CV on the training set)")
    st.dataframe(cv[["model", "stage", "CV R2 mean", "CV R2 std", "train R2", "median APE (%)", "fit time / fold (s)"]]
                 .round(3), hide_index=True, width="stretch")

    st.subheader("Fairness check: error and range honesty by league")
    bl = bias_league.assign(league=bias_league["league_id"].map(lambda c: LEAGUE_NAMES.get(c, c)))
    st.dataframe(bl[["league", "players", "median_error_pct", "median_abs_error_pct", "coverage_pct"]]
                 .rename(columns={"median_error_pct": "median error % (+ = too high)",
                                  "median_abs_error_pct": "typical error %", "coverage_pct": "range coverage %"})
                 .round(1), hide_index=True, width="stretch")
    st.caption("No league or nationality is off by more than ±20% on median. Ranges are least reliable for "
               "Argentina's league (63% coverage instead of 80%).")

    st.subheader("Limits – read before using")
    st.markdown(
        "- The typical error is **~46%**: good for comparing and ranking players, not for exact prices.\n"
        "- **Fame and potential are not in the data.** Young talents without match data are under-valued; "
        "famous veterans (e.g. 41-year-old stars) are under-valued too.\n"
        "- Match data covers the main competitions only. **No match data** is the model's weakest case.\n"
        "- League and nationality effects reflect *this dataset* (which players are tracked), not a judgement on "
        "any country.")

UI.footer()
