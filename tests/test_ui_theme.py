"""The Modern Analytics theme: colors as specified, everything local (no external requests)."""
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import fv_charts as FC  # noqa: E402
import ui_theme as UI  # noqa: E402


def test_theme_colors():
    t = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    assert t["base"] == "dark"
    assert t["backgroundColor"].lower() == "#000000"
    assert t["secondaryBackgroundColor"].lower() == "#111111"
    assert t["primaryColor"].upper() == "#A855F7"
    assert "light" not in t                                        # one dark theme for everyone
    assert UI.PURPLE == "#A855F7" and UI.VIOLET == "#7C3AED" and UI.CARD == "#111111"


def test_css_makes_no_external_requests():
    assert not re.search(r"https?://|@import|url\((?!#)", UI.CSS)


def test_pages_use_the_shared_theme():
    for page in ("fair_value_check.py", "value_predictor.py", "data_explorer.py", "estimate.py"):
        src = (ROOT / "app" / "app_pages" / page).read_text(encoding="utf-8")
        assert "UI.apply()" in src and "UI.footer()" in src
        assert "st.container(border=True" not in src                # every card uses ui_theme.card()


def test_charts_use_dark_surface_rings_and_the_flag_font():
    assert FC.SURFACE == "#111111"
    assert FC.FONT.startswith("'Twemoji Country Flags'")
