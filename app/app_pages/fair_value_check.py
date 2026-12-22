"""Page "Fair value check": Transfermarkt's 2026 values against what each player's data says (iteration-3 model).

Every number comes from files written once by scripts/build_fair_value_data.py; this page scores nothing.
Logic and chart options live in app/fair_value.py and app/fv_charts.py (tested in tests/test_fair_value.py).
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fair_value as FV  # noqa: E402
import fv_charts as FC  # noqa: E402
import league_flags as LF  # noqa: E402
import player_images as PI  # noqa: E402
import ui_theme as UI  # noqa: E402

VIEWS = {"market": ":material/scatter_plot: Market board", "player": ":material/person_search: Player view",
         "trust": ":material/verified: Can you trust it?"}
BOARDS = {"below": ":material/arrow_downward: Biggest discounts", "above": ":material/arrow_upward: Biggest premiums",
          "all": ":material/star: Most valuable"}
VALUE_STEPS = [1e4, 1e5, 2.5e5, 5e5, 1e6, 2.5e6, 5e6, 1e7, 2.5e7, 5e7, 1e8, 2.5e8]
AGE_RANGE = (15, 46)
VALUE_RANGE = (VALUE_STEPS[0], VALUE_STEPS[-1])
VERDICT_TEXT = {"below": "↓ below range", "within": "= within range", "above": "↑ above range"}


# --------------------------------------------------------------------------- data (cached once per server)
@st.cache_data(show_spinner=False)
def players() -> pd.DataFrame:
    return FV.load_players()


@st.cache_data(show_spinner=False)
def reasons() -> pd.DataFrame:
    return FV.load_reasons()


@st.cache_data(show_spinner=False)
def history() -> pd.DataFrame:
    return FV.load_history()


@st.cache_data(show_spinner=False)
def honesty() -> dict:
    return FV.load_honesty()


@st.cache_data(show_spinner=False)
def league_names() -> dict[str, str]:
    return FV.load_league_names()


@st.cache_data(show_spinner=False)
def photo_credits() -> dict:
    return PI.load_credits()


P, NAMES = players(), league_names()
FLAGS = LF.flagged_names(NAMES)          # display only: league IDs and filters use the codes
LEAGUES_BY_SIZE = FV.league_table(P, NAMES)["league_id"].tolist()


# --------------------------------------------------------------------------- state and callbacks
def init_state() -> None:
    ss = st.session_state
    if "fv_player" not in ss:
        pid = st.query_params.get("player")
        ss.fv_player = int(pid) if pid and pid.isdigit() and int(pid) in P.index else None
    ss.setdefault("fv_leagues", [])
    ss.setdefault("fv_positions", [])
    ss.setdefault("fv_verdicts", [])


def open_player(pid: int | None) -> None:
    """Show one player in the player view (also used as a widget callback, so it may set widget keys)."""
    if pid is None or pid not in P.index:
        return
    st.session_state.fv_player = int(pid)
    st.session_state.fv_view = "player"
    st.query_params["player"] = str(int(pid))


def on_scatter_select() -> None:
    event = st.session_state.get("fv_scatter")
    src = st.session_state.get("_fv_scatter_src")
    if event is not None and src is not None:
        open_player(FC.selected_player(event.selection.selected, src))


def on_league_select() -> None:
    event = st.session_state.get("fv_league_chart")
    order = st.session_state.get("_fv_league_order", [])
    for group in (event.selection.selected if event is not None else []):
        for i in group.get("data_indices", []):
            if i < len(order):
                lid = order[i]
                st.session_state.fv_leagues = [] if st.session_state.fv_leagues == [lid] else [lid]
                return


def on_table_click(key: str, ids: list[int]) -> None:
    click = st.session_state.get(key)
    if click is not None and click.row < len(ids):
        open_player(ids[click.row])


def on_pick() -> None:
    open_player(st.session_state.get("fv_pick"))


def reset_filters() -> None:
    st.session_state.fv_leagues, st.session_state.fv_positions, st.session_state.fv_verdicts = [], [], []
    st.session_state.fv_age, st.session_state.fv_value = AGE_RANGE, VALUE_RANGE


def card_header(title: str, caption: str | None = None):
    """Bold title + optional caption on the left; returns a right-aligned slot for controls."""
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        with st.container(gap=None):
            st.markdown(f"**{title}**")
            if caption:
                st.caption(caption)
        return st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center",
                            width="content")


init_state()

# --------------------------------------------------------------------------- page header
UI.apply()
UI.page_title("Market value analytics · 2026", "Fair value check")
st.markdown(
    "Is a player's **Transfermarkt value** in line with what his data says? For all "
    f"**{len(P):,} players** valued in the year to **12 June 2026**, a model that learned only from 2022–2025 "
    "puts a fair value and an honest **80% range** next to Transfermarkt's number.")
view = st.segmented_control("View", list(VIEWS), format_func=VIEWS.get, default="market", required=True,
                            key="fv_view", bind="query-params", label_visibility="collapsed")


# =========================================================================== market board
def market_board() -> None:
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        st.multiselect("Leagues", LEAGUES_BY_SIZE, format_func=lambda c: FLAGS.get(c, c), key="fv_leagues",
                       placeholder="All leagues", width=300)
        st.pills("Position", FV.POSITIONS, selection_mode="multi", key="fv_positions")
        st.pills("Verdict", FV.VERDICT_ORDER, selection_mode="multi", key="fv_verdicts",
                 format_func=lambda k: FV.VERDICTS[k].label)
        with st.popover("Age and value", icon=":material/tune:"):
            st.slider("Age", *AGE_RANGE, value=AGE_RANGE, key="fv_age")
            st.select_slider("Transfermarkt value", VALUE_STEPS, value=VALUE_RANGE, key="fv_value",
                             format_func=FV.fmt_eur)
        st.button("Reset", icon=":material/restart_alt:", type="tertiary", on_click=reset_filters)

    ss = st.session_state
    f = FV.Filters(ss.fv_leagues, ss.fv_positions, ss.fv_verdicts, ss.fv_age, ss.fv_value)
    shown = FV.apply_filters(P, f)
    st.caption(f"Showing {len(shown):,} of {len(P):,} players: {f.describe(FLAGS)}.")
    if shown.empty:
        st.info("No player matches these filters. Widen the age or value range, or press **Reset**.",
                icon=":material/filter_alt_off:")
        return

    k = FV.kpis(shown)
    with st.container(horizontal=True):
        st.metric("Players", f"{k['players']:,}", border=True, icon=":material/groups:")
        st.metric("Inside their range", f"{k['share']['within']:.0%}", border=True, icon=":material/check:",
                  help="By design about 8 in 10 players sit inside their 80% range; the 2026 test gave 78.7%.")
        st.metric("Below range", f"{k['count']['below']:,} ({k['share']['below']:.0%})", border=True,
                  icon=":material/arrow_downward:",
                  help="Transfermarkt values them lower than the model's range: possible bargains.")
        st.metric("Above range", f"{k['count']['above']:,} ({k['share']['above']:.0%})", border=True,
                  icon=":material/arrow_upward:",
                  help="Transfermarkt values them higher than the model's range: a premium the data does not see.")
        st.metric("Typical gap", f"{k['median_gap_pct']:+.0f}%", border=True, icon=":material/balance:",
                  help="Median of Transfermarkt value ÷ model value − 1. Near 0% = no overall lean.")

    left, right = st.columns([1.55, 1], gap="medium")
    with left, UI.card("fv1"):
        card_header("Transfermarkt value against the model's fair value",
                    "Each dot is a player. On the dashed line both agree. Click a dot to open the player.")
        option, src = FC.market_scatter(shown)
        st.session_state["_fv_scatter_src"] = src
        st.echarts_chart(option, height=470, key="fv_scatter", on_select=on_scatter_select,
                         alt=f"Transfermarkt value against model value for {len(shown):,} players; "
                             f"{k['share']['below']:.0%} below and {k['share']['above']:.0%} above their range")
    with right, UI.card("fv2"):
        table = FV.league_table(shown, FLAGS)
        top = table.head(25)
        card_header("Leagues", "Share of players below, within and above their range, biggest leagues first. "
                               "Click a bar to filter on that league.")
        st.session_state["_fv_league_order"] = top["league_id"].iloc[::-1].tolist()
        st.echarts_chart(FC.league_bars(top), height=min(FC.league_height(len(top)), 470) if len(top) > 8 else
                         FC.league_height(len(top)), key="fv_league_chart", on_select=on_league_select,
                         alt="Share of players below, within and above their range in each league")

    with UI.card("fv3"):
        controls = card_header("Players", "Discounts and premiums: players worth €1M+ on either number, ranked by "
                                          "how far outside their range they sit. Gap = Transfermarkt value against "
                                          "the model value.")
        board = controls.segmented_control("List", list(BOARDS), format_func=BOARDS.get, default="below",
                                           required=True, key="fv_board", label_visibility="collapsed")
        rows = FV.ranked(shown, board, 100)
        if rows.empty:
            st.info(f"No player in this selection is {FV.VERDICTS[board].label.lower()}.", icon=":material/info:")
            return
        ids = rows["player_id"].astype(int).tolist()
        featured_cards(rows.head(6))
        view_df = pd.DataFrame({
            "open": ":material/open_in_new: Open", "player": rows["name"], "club": rows["club"],
            "league": rows["league_id"].map(lambda c: FLAGS.get(c, c)), "position": rows["position"],
            "age": rows["age"].round(0).astype(int), "transfermarkt": rows["tm_value_eur"],
            "model": rows["model_value_eur"], "low": rows["low_eur"], "high": rows["high_eur"],
            "gap": rows["gap_pct"] / 100, "verdict": rows["verdict"].map(VERDICT_TEXT),
        })
        if board != "all":
            view_df.insert(len(view_df.columns) - 1, "outside", FV.outside_factor(rows).round(2).to_numpy())
        st.dataframe(view_df, hide_index=True, height=420, key="fv_table_view",
                     column_config={
                         "open": st.column_config.ButtonColumn("", type="tertiary", pinned=True, key="fv_table_click",
                                                               on_click=on_table_click,
                                                               args=("fv_table_click", ids)),
                         "player": st.column_config.TextColumn("Player", pinned=True),
                         "club": "Club", "league": "League", "position": "Position", "age": "Age",
                         "transfermarkt": st.column_config.NumberColumn("Transfermarkt €", format="compact"),
                         "model": st.column_config.NumberColumn("Model €", format="compact"),
                         "low": st.column_config.NumberColumn("Range low €", format="compact"),
                         "high": st.column_config.NumberColumn("Range high €", format="compact"),
                         "gap": st.column_config.NumberColumn("Gap", format="percent"),
                         "outside": st.column_config.NumberColumn("Outside range", format="×%.1f",
                                                                  help="How far past the nearest range edge: "
                                                                       "×2.0 = twice."),
                         "verdict": "Verdict",
                     },
                     alt=f"{BOARDS[board].split(': ', 1)[-1]} among the filtered players, with their values and range")


def featured_cards(rows: pd.DataFrame) -> None:
    """The first players of the selected list as premium cards; "Open" shows the player view."""
    cols = st.columns(6, gap="small")
    for col, (_, r) in zip(cols, rows.iterrows()):
        pid = int(r["player_id"])
        with col:
            box = UI.player_card(f"mb-{pid}", PI.image_for(pid), r["name"],
                                 [f"{LF.league_flag(r['league_id'])} {r['club']}"],
                                 stats=[("Market", FV.fmt_eur(r["tm_value_eur"])),
                                        ("Model", FV.fmt_eur(r["model_value_eur"])),
                                        ("Gap", f"{r['gap_pct']:+.0f}%")])
            with box:
                st.button("Open", key=f"mb_open_{pid}", icon=":material/open_in_new:", type="tertiary",
                          width="stretch", on_click=open_player, args=(pid,))


# =========================================================================== player view
def player_view() -> None:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        query = st.text_input("Find a player", key="fv_query", live=True, type="search", width=360,
                              placeholder="Name or club, e.g. Saka or Napoli", icon=":material/search:")
        hits = FV.search(P, query or "")
        if len(hits):
            st.selectbox(f"{len(hits)} match{'es' if len(hits) != 1 else ''}", hits["player_id"].astype(int).tolist(),
                         index=None, key="fv_pick", on_change=on_pick, width=420,
                         format_func=lambda i: FV.player_label(P.loc[i], FLAGS), placeholder="Pick a player")
        elif query:
            st.caption("No player or club matches that text.")

    pid = st.session_state.fv_player
    if pid is None:
        st.info("Search above, click a dot on the **Market board**, or start with one of these.",
                icon=":material/person_search:")
        picks = pd.concat([FV.ranked(P, "all", 3), FV.ranked(P[P["tm_value_eur"] >= 5e6], "below", 2),
                           FV.ranked(P[P["tm_value_eur"] >= 5e6], "above", 2)])
        st.pills("Examples", picks["player_id"].astype(int).tolist(), key="fv_examples",
                 format_func=lambda i: P.at[i, "name"], label_visibility="collapsed",
                 on_change=lambda: open_player(st.session_state.get("fv_examples")))
        return

    row = P.loc[pid]
    v = FV.VERDICTS[row["verdict"]]
    photo, info = st.columns([1.2, 5], gap="large")
    with photo:
        credit = PI.credit_for(pid, photo_credits())
        role = row["sub_position"] if isinstance(row["sub_position"], str) else row["position"]
        UI.player_card(f"fv-{pid}", PI.image_for(pid), row["name"], [role, f"{row['age']:.0f} years"],
                       stats=[("Market", FV.fmt_eur(row["tm_value_eur"])), ("Model", FV.fmt_eur(row["model_value_eur"]))],
                       credit=credit.text() if credit else None, credit_url=credit.source_page if credit else None)
    with info:
        st.header(row["name"], anchor=False)
        with st.container(horizontal=True, gap="small"):
            st.badge(v.label, icon=f":material/{v.icon}:", color=v.color)
            st.badge(row["club"], icon=":material/shield:", color="gray")
            st.badge(FLAGS.get(row["league_id"], row["league_id"]), color="violet")
            role = row["sub_position"] if isinstance(row["sub_position"], str) else row["position"]
            st.badge(f"{role}, {row['age']:.0f} years", icon=":material/person:", color="gray")
            if isinstance(row["country"], str):
                st.badge(row["country"], icon=":material/flag:", color="gray")
        st.markdown(FV.player_story(row))
        if st.button("Try a what-if", icon=":material/tune:", key=f"fv_whatif_{pid}",
                     help="Open the Value predictor with this player and change his numbers."):
            st.session_state.vp_player = int(pid)
            st.session_state.vp_view = "whatif"
            st.switch_page("app_pages/value_predictor.py")

    with UI.card("fv4"):
        card_header("Where his value sits",
                    "The shaded band is the model's 80% range; the pin is Transfermarkt's value (log scale).")
        st.echarts_chart(FC.range_rail(row), height=210, key=f"fv_rail_{pid}",
                         alt=f"{row['name']}: Transfermarkt {FV.fmt_eur(row['tm_value_eur'])}, model "
                             f"{FV.fmt_eur(row['model_value_eur'])}, range {FV.fmt_eur(row['low_eur'])} to "
                             f"{FV.fmt_eur(row['high_eur'])}, {v.label.lower()}")

    with st.container(horizontal=True):
        st.metric("Transfermarkt value", FV.fmt_eur(row["tm_value_eur"]), border=True)
        st.metric("Model value", FV.fmt_eur(row["model_value_eur"]), border=True,
                  help="What players with his data were typically worth (the model's estimate).")
        st.metric("80% range", f"{FV.fmt_eur(row['low_eur'])} – {FV.fmt_eur(row['high_eur'])}", border=True)
        st.metric("Gap", f"{row['gap_pct']:+.0f}%", border=True,
                  help="Transfermarkt value ÷ model value − 1. Minus = Transfermarkt is lower.")

    left, right = st.columns(2, gap="medium")
    with left, UI.card("fv5", height="stretch"):
        r = FV.reasons_for(reasons(), pid, FLAGS)
        card_header(f"Why the model says {FV.fmt_eur(row['model_value_eur'])}",
                    f"It starts from a typical player ({FV.fmt_eur(FV.load_base_value())}) and multiplies: "
                    "×1.50 = +50%, ×0.70 = −30%. The six biggest effects; smaller ones are left out.")
        if len(r):
            st.echarts_chart(FC.reason_bars(r), height=FC.reason_height(len(r)), key=f"fv_reasons_{pid}",
                             alt="Biggest reasons: " + "; ".join(r["text"].head(3)))
    with right, UI.card("fv6", height="stretch"):
        card_header("Transfermarkt value over time",
                    "Valuations since 2018. The model only saw values up to the dashed line.")
        h = history()
        h = h[h["player_id"] == pid]
        if len(h):
            st.echarts_chart(FC.history_chart(h, row), height=300, key=f"fv_hist_{pid}",
                             alt=f"Transfermarkt value history of {row['name']} with the model's 2026 value and range")
        else:
            st.caption("No dated valuations for this player.")

    with UI.card("fv7"):
        card_header("The data behind it")
        prev = row["value_year_ago_eur"]
        st.table({
            ":material/sports_soccer: Last 12 months": f"{row['games_12m']:.0f} games, {row['minutes_12m']:,.0f} "
                                                       f"minutes, {row['goals_12m']:.0f} goals, "
                                                       f"{row['assists_12m']:.0f} assists",
            ":material/history: Value a year earlier": FV.fmt_eur(prev) if pd.notna(prev) else "none (new to the data)",
            ":material/category: Range group": {"rest": "experienced player with value history",
                                                "no history": "no value history",
                                                "age <= 21": "young player (21 or under)"}[row["player_type"]],
            f":material/{v.icon}: What the verdict means": v.meaning,
        }, border="horizontal", alt=f"Key facts about {row['name']}")
    st.caption("A gap is a question, not an answer: the model cannot see injuries, contracts, potential or "
               "anything after June 2025 in his value history. About 2 in 10 players fall outside their range "
               "by design.")


# =========================================================================== trust
def trust_view() -> None:
    h = honesty()
    res, comp = h["results"], h["comparison"]
    st.markdown("The model was trained on the 2022–2025 snapshots, tuned on 2024 and 2025, and scored **once** on "
                "the 2026 snapshot it had never seen. These are the numbers from that one look.")
    with st.container(horizontal=True):
        st.metric("Typical error, 2026", f"{res['median APE %']:.0f}%", border=True,
                  help="Median absolute % difference between the model value and Transfermarkt's value.")
        st.metric("Copying last year's value", f"{res['copy last year: median APE %']:.0f}%", border=True,
                  help="The simple rule the model must beat: assume this year's value equals last year's.")
        st.metric("Explained (R², log)", f"{res['R2 (log)']:.2f}", border=True,
                  help="Share of the differences in (log) value the model explains.")
        st.metric("Inside the 80% range", f"{res['80% range coverage %']:.1f}%", border=True,
                  help="Target 75–85% overall and for every player type.")

    left, right = st.columns(2, gap="medium")
    with left, UI.card("fv8", height="stretch"):
        card_header("Typical error, lower is better", "Median absolute % error on players the model had not seen.")
        st.echarts_chart(FC.error_bars(res, comp), height=220, key="fv_error_bars",
                         alt=f"Typical error: this model {res['median APE %']:.0f}% on 2026, against "
                             f"{res['copy last year: median APE %']:.0f}% for copying last year's value")
        types = res["coverage by player type %"]
        st.table({"Experienced players": f"{types['rest']:.1f}% inside", "No value history": f"{types['no history']:.1f}% inside",
                  "Young players (21 or under)": f"{types['age <= 21']:.1f}% inside"},
                 border="horizontal", alt="Share inside the 80% range for each player type")
    with right, UI.card("fv9"):
        by = h["by_league"]
        ok = int(((by["coverage_pct"] >= 75) & (by["coverage_pct"] <= 85)).sum())
        card_header("Range honesty per league",
                    f"{ok} of {len(by)} leagues (200+ players) land in 75–85%. Transfermarkt revalues each league at "
                    "its own time, so a league's lean moves from year to year.")
        st.echarts_chart(FC.coverage_bars(by, FLAGS), height=FC.league_height(len(by)), key="fv_cov_bars",
                         alt=f"Share of 2026 players inside their range per league; {ok} of {len(by)} in 75 to 85%")

    st.subheader("Limits", anchor=False)
    st.markdown(
        f"- **About 1 in 6 players is off by more than 2×** ({res['off by > 2x %']:.0f}% in 2026), mostly young "
        "breakouts and players without value history: the inputs cannot see talent or hype.\n"
        "- **A gap is not a mispricing.** Transfermarkt knows things this data lacks: injuries, contract length, "
        "potential, and anything that happened after June 2025.\n"
        "- **Per-league ranges are reported, not promised.** Overall and per player type the range is honest; "
        "some leagues sit a few points outside 75–85% in any one year.\n"
        "- The earlier model (iteration 1, typical error ~46%) is described in the project report "
        "(`report/project_report.pdf`) and runs on the page **Estimate a value**.")


{"market": market_board, "player": player_view, "trust": trust_view}[view]()
UI.footer()
