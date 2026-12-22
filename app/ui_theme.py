"""Modern Analytics look shared by every page: black page, charcoal cards, neon purple accents, soft glow.

Colors live in .streamlit/config.toml (theme); this module only adds what the theme cannot express: card
backgrounds with a subtle purple glow, the premium player card, and the footer with photo and flag credits.
Pure CSS, no external requests, no effect on any number the app shows.
"""
from __future__ import annotations

import streamlit as st

BLACK, CARD, CARD_2 = "#000000", "#111111", "#161616"
PURPLE, VIOLET = "#A855F7", "#7C3AED"
TEXT, SOFT, MUTED = "#F5F5F7", "#A1A1AA", "#71717A"

CSS = f"""
<style>
/* page */
.stApp {{ background:
    radial-gradient(1200px 520px at 85% -12%, rgba(124, 58, 237, 0.16), transparent 60%),
    radial-gradient(900px 420px at -10% 8%, rgba(168, 85, 247, 0.08), transparent 60%), {BLACK}; }}
header[data-testid="stHeader"] {{ background: rgba(0, 0, 0, 0.72); backdrop-filter: blur(10px);
    border-bottom: 1px solid #1c1c1f; }}
[data-testid="stTopNavLink"] {{ border-radius: 999px; }}
[data-testid="stTopNavLink"][aria-current="page"], [data-testid="stTopNavLink"]:has([aria-current="page"]) {{
    background: linear-gradient(135deg, rgba(168, 85, 247, 0.22), rgba(124, 58, 237, 0.22));
    box-shadow: 0 0 0 1px rgba(168, 85, 247, 0.45), 0 0 18px rgba(168, 85, 247, 0.25); }}

/* headings: white title with a violet-to-purple accent word line */
h1 {{ letter-spacing: 0.01em; }}
.ui-kicker {{ color: {PURPLE}; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase;
    font-size: 0.78rem; margin-bottom: -0.4rem; }}
.ui-gradient {{ background: linear-gradient(90deg, {PURPLE}, {VIOLET} 45%, #C084FC); -webkit-background-clip: text;
    background-clip: text; color: transparent; }}

/* cards: every bordered container made with ui_theme.card(), and every metric */
[class*="st-key-card-"], [data-testid="stMetric"] {{
    background: linear-gradient(180deg, {CARD_2}, {CARD}) !important;
    border: 1px solid #232326 !important; border-radius: 14px !important;
    box-shadow: 0 0 0 1px rgba(168, 85, 247, 0.06), 0 10px 30px -18px rgba(168, 85, 247, 0.45);
    transition: box-shadow 160ms ease, border-color 160ms ease; }}
[class*="st-key-card-"]:hover, [data-testid="stMetric"]:hover {{
    border-color: rgba(168, 85, 247, 0.45) !important;
    box-shadow: 0 0 0 1px rgba(168, 85, 247, 0.18), 0 12px 34px -14px rgba(168, 85, 247, 0.6); }}
[data-testid="stMetricLabel"] {{ color: {SOFT}; }}
[data-testid="stMetricValue"] {{ color: {TEXT}; }}

/* premium player card: photo on a purple halo, name, chips */
[class*="st-key-pcard-"] {{
    background: radial-gradient(140% 90% at 50% 0%, rgba(168, 85, 247, 0.30), rgba(124, 58, 237, 0.08) 55%,
                {CARD} 100%) !important;
    border: 1px solid rgba(168, 85, 247, 0.35) !important; border-radius: 18px !important;
    box-shadow: 0 0 24px -6px rgba(168, 85, 247, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    padding: 14px 12px 10px !important; transition: transform 160ms ease, box-shadow 160ms ease; }}
[class*="st-key-pcard-"]:hover {{ transform: translateY(-2px);
    box-shadow: 0 0 32px -4px rgba(168, 85, 247, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.08); }}
[class*="st-key-pcard-"] [data-testid="stImage"] img {{ border-radius: 12px; aspect-ratio: 5 / 6 !important;
    width: 100% !important; height: auto !important; object-fit: cover; object-position: 50% 15%;
    box-shadow: 0 8px 22px -10px rgba(0, 0, 0, 0.9); }}
.ui-pcard-name {{ font-family: 'Barlow Condensed', Barlow, sans-serif; font-weight: 700; font-size: 1.15rem;
    color: {TEXT}; line-height: 1.15; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.ui-pcard-sub {{ color: {SOFT}; font-size: 0.82rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.ui-pcard-stats {{ display: flex; justify-content: space-between; gap: 6px; margin-top: 6px;
    border-top: 1px solid rgba(168, 85, 247, 0.25); padding-top: 6px; }}
.ui-pcard-stats div {{ text-align: center; flex: 1; }}
.ui-pcard-stats span {{ display: block; font-size: 0.66rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: #C084FC; }}
.ui-pcard-stats b {{ font-size: 0.95rem; color: {TEXT}; font-weight: 600; }}

/* controls */
.stButton button[kind="primary"], [data-testid="stBaseButton-primary"] {{
    background: linear-gradient(135deg, {PURPLE}, {VIOLET}) !important; border: none !important;
    box-shadow: 0 0 18px -4px rgba(168, 85, 247, 0.7); }}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stPopoverButton"]:hover {{
    border-color: {PURPLE} !important; box-shadow: 0 0 14px -6px rgba(168, 85, 247, 0.8); }}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-testid="stNumberInputContainer"] {{
    background-color: {CARD} !important; }}
[data-baseweb="tag"] {{ background: rgba(168, 85, 247, 0.18) !important; border: 1px solid rgba(168, 85, 247, 0.45);
    color: {TEXT} !important; }}
[data-testid="stCaptionContainer"] {{ color: {SOFT}; }}
[data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; }}

/* footer */
.ui-footer {{ margin-top: 2.5rem; padding-top: 0.9rem; border-top: 1px solid #1c1c1f; color: {MUTED};
    font-size: 0.78rem; line-height: 1.5; }}
.ui-footer a {{ color: {SOFT}; }}
</style>
"""


def apply() -> None:
    """Inject the shared CSS (call once per page run; adds no visible element)."""
    st.html(CSS)


def card(name: str, **kwargs):
    """A bordered card with the charcoal background and purple glow. `name` must be unique on the page."""
    return st.container(border=True, key=f"card-{name}", **kwargs)


def page_title(kicker: str, title: str) -> None:
    """Small purple kicker line above the page title (the title itself stays a real heading)."""
    st.html(f'<div class="ui-kicker">{kicker}</div>')
    st.title(title, anchor=False)


def footer() -> None:
    from league_flags import FONT_CREDIT

    st.html(
        '<div class="ui-footer">Player photos: Wikimedia Commons, each under its own free licence, credited under '
        "the photo (full list in app/assets/players/attribution.csv). "
        f"{FONT_CREDIT}. Fonts: Barlow and Barlow Condensed (SIL Open Font License). "
        "Values: Transfermarkt; model estimates are not market values.</div>")


def player_card(key: str, image, name: str, lines: list[str], stats: list[tuple[str, str]] | None = None,
                credit: str | None = None, credit_url: str | None = None, **kwargs):
    """Premium player card: photo (or placeholder) on a purple halo, name, short lines and a stats row.

    Returns the card container, so a caller can add a button inside it. Text is escaped; `image` is what
    player_images.image_for() returns (a local file path or the placeholder SVG)."""
    from html import escape

    box = st.container(key=f"pcard-{key}", gap="small", **kwargs)
    with box:
        st.image(image, width="stretch")
        parts = [f'<div class="ui-pcard-name" title="{escape(name)}">{escape(name)}</div>']
        parts += [f'<div class="ui-pcard-sub">{escape(t)}</div>' for t in lines if t]
        if stats:
            parts.append('<div class="ui-pcard-stats">' + "".join(
                f"<div><span>{escape(k)}</span><b>{escape(v)}</b></div>" for k, v in stats) + "</div>")
        st.html("".join(parts))
        if credit:
            st.caption(f"[{credit}]({credit_url})" if credit_url else credit)
    return box
