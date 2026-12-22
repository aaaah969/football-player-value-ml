"""Page "Value predictor": hypothetical estimates from the saved iteration-3 LightGBM model.

Two views:
  What-if   pick a player of the 2026 snapshot, change his recent numbers, see the model's new estimate next to
            his recorded values. The saved records are never changed.
  New player   a form for a player who is not in the data; the 41 model features are derived with the training
            pipeline's rules (src/feature_inputs.py).
Scoring, 80% range and SHAP: src/predictor.py. Photos: app/player_images.py (local files only).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP), str(APP.parent)]
import fair_value as FV  # noqa: E402
import fv_charts as FC  # noqa: E402
import league_flags as LF  # noqa: E402
import player_images as PI  # noqa: E402
import predictor_view as PV  # noqa: E402
import ui_theme as UI  # noqa: E402
from src import feature_inputs as FI  # noqa: E402

VIEWS = {"whatif": ":material/tune: What-if for a player", "new": ":material/person_add: New player"}


# --------------------------------------------------------------------------- data and model (cached per server)
@st.cache_data(show_spinner=False)
def players() -> pd.DataFrame:
    return FV.load_players()


@st.cache_data(show_spinner=False)
def snapshot_rows() -> pd.DataFrame:
    return PV.load_snapshot_rows()


@st.cache_data(show_spinner=False)
def league_names() -> dict[str, str]:
    return FV.load_league_names()


@st.cache_data(show_spinner=False)
def credits() -> dict:
    return PI.load_credits()


@st.cache_resource(show_spinner="Loading the model…")
def model():
    from src import predictor
    predictor.load()
    return predictor


try:
    MP = model()
except ImportError:
    st.error("The value predictor needs LightGBM. Install the app requirements once: "
             "`pip install -r app/requirements.txt`, then restart the app.", icon=":material/error:")
    st.stop()

P, ROWS, NAMES = players(), snapshot_rows(), league_names()
FLAGS = LF.flagged_names(NAMES)          # display only: the model and filters use the league codes


def show_checks(notes: list[str], check) -> None:
    msgs = check.messages(labels={k: v[0] for k, v in FV.FEATURES.items()})
    if msgs:
        st.warning("\n".join(f"- {m}" for m in msgs), icon=":material/warning:")
    if notes:
        with st.expander(f"How missing or changed inputs were handled ({len(notes)})", icon=":material/rule:"):
            st.markdown("\n".join(f"- {n}" for n in notes))


def show_reasons(row: pd.DataFrame, title: str, key: str) -> None:
    r = FV.reasons_for(MP.top_reasons(row).assign(player_id=-1), -1, FLAGS)
    _, base = MP.explain(row)
    card_header(title, f"It starts from a typical player ({FV.fmt_eur(np.expm1(base))}) and multiplies: "
                       "×1.50 = +50%, ×0.70 = −30%. The six biggest effects; smaller ones are left out. They explain "
                       "the model, not what causes value in football.")
    st.echarts_chart(FC.reason_bars(r), height=FC.reason_height(len(r)), key=key,
                     alt="Biggest reasons: " + "; ".join(r["text"].head(3)))


def card_header(title: str, caption: str | None = None) -> None:
    st.markdown(f"**{title}**")
    if caption:
        st.caption(caption)


# --------------------------------------------------------------------------- header
UI.apply()
UI.page_title("Hypothetical estimates · saved model", "Value predictor")
st.markdown(
    "Ask the iteration-3 model **what if**: change a player's recent numbers, or describe a player who is not in the "
    f"data. Every number here is a **hypothetical model estimate** of a Transfermarkt value on **{PV.SNAPSHOT_LABEL}**, "
    "not a player's actual market value. Saved player records are never changed.")
view = st.segmented_control("Mode", list(VIEWS), format_func=VIEWS.get, default="whatif", required=True,
                            key="vp_view", label_visibility="collapsed")


# =========================================================================== what-if
def whatif_view() -> None:
    ss = st.session_state
    if "vp_player" not in ss:
        pid = st.query_params.get("player")
        ss.vp_player = int(pid) if pid and pid.isdigit() and int(pid) in ROWS.index else None
    with st.container(horizontal=True, vertical_alignment="bottom"):
        query = st.text_input("Find a player", key="vp_query", type="search", width=360,
                              placeholder="Name or club, e.g. Saka or Napoli", icon=":material/search:")
        hits = FV.search(P, query or "")
        if len(hits):
            st.selectbox(f"{len(hits)} match{'es' if len(hits) != 1 else ''}", hits["player_id"].astype(int).tolist(),
                         index=None, key="vp_pick", width=420, placeholder="Pick a player",
                         format_func=lambda i: FV.player_label(P.loc[i], FLAGS),
                         on_change=lambda: ss.update(vp_player=ss.vp_pick))
        elif query:
            st.caption("No player or club matches that text.")

    pid = ss.vp_player
    if pid is None:
        st.info("Search for a player above, or open one from **Fair value check → Player view → Try a what-if**.",
                icon=":material/person_search:")
        return
    rec, base = P.loc[pid], ROWS.loc[pid]

    # ---- the player as recorded
    left, right = st.columns([1.2, 5], gap="large")
    with left:
        c = PI.credit_for(pid, credits())
        role = rec["sub_position"] if isinstance(rec["sub_position"], str) else rec["position"]
        UI.player_card(f"vp-{pid}", PI.image_for(pid), rec["name"], [role, f"{base['age']:.1f} years"],
                       stats=[("Market", FV.fmt_eur(rec["tm_value_eur"])), ("Model", FV.fmt_eur(rec["model_value_eur"]))],
                       credit=c.text() if c else None, credit_url=c.source_page if c else None)
    with right:
        st.header(rec["name"], anchor=False)
        with st.container(horizontal=True, gap="small"):
            st.badge(rec["club"], icon=":material/shield:", color="gray")
            st.badge(FLAGS.get(rec["league_id"], rec["league_id"]), color="violet")
            role = rec["sub_position"] if isinstance(rec["sub_position"], str) else rec["position"]
            st.badge(f"{role}, {base['age']:.1f} years", icon=":material/person:", color="gray")
        with st.container(horizontal=True):
            st.metric("Transfermarkt value (actual)", FV.fmt_eur(rec["tm_value_eur"]), border=True,
                      help=f"Transfermarkt's published value, latest up to {PV.SNAPSHOT_LABEL}.")
            st.metric("Model value (as recorded)", FV.fmt_eur(rec["model_value_eur"]), border=True,
                      help="The model's estimate from his real data, scored once for the 2026 test.")
            st.metric("80% range (as recorded)", f"{FV.fmt_eur(rec['low_eur'])} – {FV.fmt_eur(rec['high_eur'])}",
                      border=True)

    # ---- the what-if inputs
    with UI.card("vp1"):
        card_header("Change his numbers",
                    "Start values are his real numbers. Value history, club and profile stay as recorded. "
                    "Per-90 rates, share of games played and career totals are recomputed with the training rules.")
        edits = {}
        cols = st.columns(4)
        for i, (f, (label, step)) in enumerate(PV.WHATIF_LABELS.items()):
            v = float(base[f])
            with cols[i % 4]:
                edits[f] = st.number_input(label, min_value=15.0 if f == "age" else 0.0,
                                           max_value=46.0 if f == "age" else None, value=v, step=float(step),
                                           format="%.1f" if f == "age" else "%.0f", key=f"vp_{pid}_{f}")
        st.button("Back to his real numbers", icon=":material/restart_alt:", type="tertiary",
                  on_click=lambda: [st.session_state.pop(f"vp_{pid}_{f}", None) for f in PV.WHATIF_LABELS])

    try:
        row, notes = FI.whatif_row(base, edits)
    except FI.InputError as e:
        st.error(str(e), icon=":material/error:")
        return
    row.insert(0, "player_id", pid)
    out = MP.predict(row).iloc[0]
    _, check = MP.to_model_frame(row)
    ch = PV.value_change(rec["model_value_eur"], out["value_eur"])
    changed = PV.changed_inputs(base, edits)

    # ---- result
    with UI.card("vp2"):
        card_header("Hypothetical estimate",
                    "Compared with the model's own value for his real numbers, so the difference shows only the "
                    "effect of your changes. Transfermarkt's value is shown for context.")
        with st.container(horizontal=True):
            st.metric("Hypothetical model value", FV.fmt_eur(out["value_eur"]), border=True,
                      delta=f"{ch.pct:+.0f}% ({'+' if ch.diff_eur >= 0 else '−'}{FV.fmt_eur(abs(ch.diff_eur))})",
                      delta_color="normal" if abs(ch.pct) >= 0.5 else "off",
                      help="Change against the model value as recorded.")
            st.metric("Hypothetical 80% range", f"{FV.fmt_eur(out['low_eur'])} – {FV.fmt_eur(out['high_eur'])}",
                      border=True)
            tm = PV.value_change(rec["tm_value_eur"], out["value_eur"])
            st.metric("Against Transfermarkt", tm.words(), border=True,
                      help="Hypothetical model value ÷ Transfermarkt value − 1.")
        lanes = [{"name": "What-if", "value": out["value_eur"], "low": out["low_eur"], "high": out["high_eur"],
                  "hypothetical": True},
                 {"name": "Model, as recorded", "value": rec["model_value_eur"], "low": rec["low_eur"],
                  "high": rec["high_eur"]}]
        st.echarts_chart(FC.estimate_rail(lanes, rec["tm_value_eur"]), height=FC.estimate_height(2, True),
                         key=f"vp_rail_{pid}",
                         alt=f"What-if estimate {FV.fmt_eur(out['value_eur'])} against the recorded model value "
                             f"{FV.fmt_eur(rec['model_value_eur'])} and Transfermarkt {FV.fmt_eur(rec['tm_value_eur'])}")
        if changed.empty:
            st.caption("No input changed yet: the what-if equals the recorded model value.")
        else:
            st.dataframe(changed, hide_index=True, width="content",
                         column_config={"input": "Input", "original": st.column_config.NumberColumn("Real", format="%g"),
                                        "what-if": st.column_config.NumberColumn("What-if", format="%g")})
    show_checks(notes, check)
    with UI.card("vp3"):
        show_reasons(row, f"Why the model says {FV.fmt_eur(out['value_eur'])} in this what-if", f"vp_reasons_{pid}")
    st.caption("A what-if is a model estimate for numbers that did not happen. It is not his market value, and it "
               "cannot see injuries, contracts, potential or anything after the snapshot.")


# =========================================================================== new player
MATCH_LABELS = {"games": "games", "minutes": "minutes", "goals": "goals", "assists": "assists",
                "yellow": "yellow cards", "games_y2": "games 12–24 m", "minutes_y2": "minutes 12–24 m",
                "goals_y2": "goals 12–24 m", "assists_y2": "assists 12–24 m", "career_games": "career games",
                "career_minutes": "career minutes", "career_years": "years since first recorded game"}
VALUE_LABELS = {"last_value_eur": "last value", "last_value_date": "date of that value",
                "peak_value_eur": "career-high value", "n_valuations": "number of past valuations"}


def _need(values: dict) -> list[str]:
    return [k for k, v in values.items() if v is None]


def new_player_view() -> None:
    known = MP.load().categories
    st.caption("Fields marked * are required. Anything you leave out is handled the way the training data handled "
               "it, and listed under the estimate; nothing is filled in silently.")
    with UI.card("vp4"):
        card_header("Profile")
        c = st.columns(4)
        name = c[0].text_input("Name (for the display only)", key="np_name", placeholder="New player")
        age = c[1].number_input("Age at 12 June 2026 *", min_value=15.0, max_value=46.0, value=None, step=0.5,
                                format="%.1f", key="np_age")
        position = c[2].selectbox("Position *", FV.POSITIONS, index=None, key="np_position", placeholder="Choose")
        sub = c[3].selectbox("Role", PV.SUB_POSITIONS.get(position, []), index=None, key="np_sub",
                             placeholder="Unknown", disabled=position is None)
        c = st.columns(4)
        foot = c[0].selectbox("Foot", ["right", "left", "both"], index=None, key="np_foot", placeholder="Unknown")
        height = c[1].number_input("Height (cm)", min_value=150, max_value=215, value=None, step=1, key="np_height")
        country = c[2].selectbox("Nationality", [x for x in known["country_of_citizenship"] if x != "Unknown"],
                                 index=None, key="np_country", placeholder="Unknown")
        leagues = PV.league_options(NAMES, known["league_id"])
        league = c[3].selectbox("League *", leagues, index=None, key="np_league", placeholder="Choose",
                                format_func=lambda x: f"{LF.GLOBE} League not in the data" if x == FI.UNKNOWN_LEAGUE
                                else FLAGS.get(x, x))
        club = st.selectbox("Club (2026 snapshot)", FI.clubs_in(league) if league else [], index=None, key="np_club",
                            placeholder="Club not listed", disabled=league is None,
                            help="Sets the club-strength features (results and teammates' past value).")

    with UI.card("vp5"):
        has_matches = st.toggle("I have his match numbers for the last two years", key="np_has_matches")
        m = {}
        if has_matches:
            st.caption("Last 12 months (13 June 2025 – 12 June 2026)")
            c = st.columns(5)
            for i, (k, lab) in enumerate([("games", "Games *"), ("minutes", "Minutes *"), ("goals", "Goals *"),
                                          ("assists", "Assists *"), ("yellow", "Yellow cards *")]):
                m[k] = c[i].number_input(lab, min_value=0, value=None, step=1, key=f"np_{k}")
            st.caption("Minutes by competition, last 12 months: league minutes are the rest of the total.")
            c = st.columns(4)
            for i, (k, lab) in enumerate([("min_domestic_cup", "Domestic cup"),
                                          ("min_international_cup", "European / international club"),
                                          ("min_national_team", "National-team tournaments"), ("min_other", "Other")]):
                m[k] = c[i].number_input(lab, min_value=0, value=0, step=10, key=f"np_{k}")
            st.caption("12–24 months ago, and career totals in the data")
            c = st.columns(4)
            for i, (k, lab) in enumerate([("games_y2", "Games *"), ("minutes_y2", "Minutes *"), ("goals_y2", "Goals *"),
                                          ("assists_y2", "Assists *")]):
                m[k] = c[i].number_input(lab + " (12–24 m)", min_value=0, value=None, step=1, key=f"np_{k}")
            c = st.columns(3)
            m["career_games"] = c[0].number_input("Career games *", min_value=0, value=None, step=1, key="np_cg")
            m["career_minutes"] = c[1].number_input("Career minutes *", min_value=0, value=None, step=10, key="np_cm")
            m["career_years"] = c[2].number_input("Years since his first recorded game *", min_value=0.0,
                                                  value=None, step=0.5, key="np_cy")
        else:
            st.caption("Without match numbers every match feature is 0, which is how training stored players with no "
                       "games in the data. The estimate is then much less reliable.")

    with UI.card("vp6"):
        has_value = st.toggle(f"He had a Transfermarkt value on or before {FI.VALUE_CUT.date():%d %B %Y}",
                              key="np_has_value",
                              help="The model only uses values at least a year older than the snapshot; a newer "
                                   "value is the answer it estimates.")
        v = {}
        if has_value:
            c = st.columns(4)
            v["last_value_eur"] = c[0].number_input("Last value up to that date (€) *", min_value=10_000, value=None,
                                                    step=50_000, key="np_last")
            v["last_value_date"] = c[1].date_input("Date of that value *", value=None,
                                                   max_value=FI.VALUE_CUT.date(), key="np_last_date")
            v["peak_value_eur"] = c[2].number_input("Career-high value up to then (€) *", min_value=10_000,
                                                    value=None, step=50_000, key="np_peak")
            v["n_valuations"] = c[3].number_input("Number of past valuations *", min_value=1, value=None, step=1,
                                                  key="np_n")
            earlier = st.number_input(f"Value on or before {FI.BEFORE_CUT.date():%d %B %Y} (€), if any",
                                      min_value=10_000, value=None, step=50_000, key="np_before")

    required = {"Age": age, "Position": position, "League": league}
    if has_matches:
        required.update({label: m[k] for k, label in MATCH_LABELS.items()})
    if has_value:
        required.update({label: v[k] for k, label in VALUE_LABELS.items()})
    missing = _need(required)
    if missing:
        st.info(f"Fill in the required fields to see the estimate: {', '.join(missing)}.", icon=":material/edit:")
        return

    p = FI.NewPlayer(age=age, position=position, league_id=league, sub_position=sub, foot=foot, country=country,
                     height_cm=height, club=club, has_match_data=has_matches, has_value_history=has_value,
                     **({k: m[k] for k in m} if has_matches else {}),
                     **({**v, "value_year_before_eur": earlier} if has_value else {}))
    try:
        row, notes = FI.build_row(p)
    except FI.InputError as e:
        st.error(str(e), icon=":material/error:")
        return
    out = MP.predict(row).iloc[0]
    _, check = MP.to_model_frame(row)

    with UI.card("vp7"):
        card_header(f"Estimate for {name or 'the new player'}",
                    f"A model estimate of his Transfermarkt value on {PV.SNAPSHOT_LABEL}, not an actual value.")
        with st.container(horizontal=True):
            st.metric("Estimated value", FV.fmt_eur(out["value_eur"]), border=True)
            st.metric("80% range", f"{FV.fmt_eur(out['low_eur'])} – {FV.fmt_eur(out['high_eur'])}", border=True,
                      help="About 8 in 10 real players' values fell inside ranges like this on the 2026 test.")
            st.metric("Range group", {"rest": "Has value history", "no history": "No value history",
                                      "age <= 21": "21 or under"}[out["player_type"]], border=True)
        st.echarts_chart(FC.estimate_rail([{"name": "Estimate", "value": out["value_eur"], "low": out["low_eur"],
                                            "high": out["high_eur"], "hypothetical": True}]),
                         height=FC.estimate_height(1, False), key="np_rail",
                         alt=f"Estimate {FV.fmt_eur(out['value_eur'])}, range {FV.fmt_eur(out['low_eur'])} to "
                             f"{FV.fmt_eur(out['high_eur'])}")
        st.caption(PV.RELIABILITY[out["player_type"]])
    show_checks(notes, check)
    with UI.card("vp8"):
        show_reasons(row, f"Why the model says {FV.fmt_eur(out['value_eur'])}", "np_reasons")


{"whatif": whatif_view, "new": new_player_view}[view]()
UI.footer()
