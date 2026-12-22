"""League flags: every league gets its own country's flag, labels keep the league names, filters keep the IDs."""
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import fair_value as FV  # noqa: E402
import league_flags as LF  # noqa: E402

ENGLAND = "\U0001F3F4\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F"
SCOTLAND = "\U0001F3F4\U000E0067\U000E0062\U000E0073\U000E0063\U000E0074\U000E007F"


def test_every_league_in_the_app_has_a_country_flag():
    names = json.loads((ROOT / "models" / "app_schema.json").read_text())["categories"]["league_id"]["names"]
    leagues = set(FV.load_players()["league_id"]) | set(names)
    missing = sorted(lid for lid in leagues - {"UNKNOWN"} if lid not in LF.LEAGUE_COUNTRY)
    assert not missing, missing
    assert LF.league_flag("UNKNOWN") == LF.GLOBE


def test_england_and_scotland_have_their_own_flags_not_the_union_flag():
    assert LF.league_flag("GB1") == ENGLAND
    assert LF.league_flag("SC1") == SCOTLAND
    assert LF.flag_emoji("gb") not in (LF.league_flag("GB1"), LF.league_flag("SC1"))


def test_league_country_not_club_country():
    # spot checks: the league's country decides the flag
    assert LF.league_flag("L1") == LF.flag_emoji("de") and LF.league_flag("A1") == LF.flag_emoji("at")
    assert LF.league_flag("MLS1") == LF.flag_emoji("us")          # US league, also with Canadian clubs
    assert LF.league_flag("KR1") == LF.flag_emoji("hr") and LF.league_flag("RSK1") == LF.flag_emoji("kr")
    assert LF.flag_emoji("es") == "\U0001F1EA\U0001F1F8"


def test_labels_keep_names_and_ids():
    names = FV.load_league_names()
    flagged = LF.flagged_names(names)
    assert set(flagged) == set(names)                              # same IDs
    for lid, name in names.items():
        assert flagged[lid] == f"{LF.league_flag(lid)} {name}"     # same name, flag in front


def test_filtering_is_unchanged_by_flags():
    p = FV.load_players()
    f = FV.Filters(["GB1", "SC1"], [], [], (15, 46), (1e4, 2.5e8))
    assert set(FV.apply_filters(p, f)["league_id"]) == {"GB1", "SC1"}


def test_flag_font_is_bundled_and_configured_locally():
    font = ROOT / "app" / "static" / "fonts" / "TwemojiCountryFlags.woff2"
    assert font.is_file() and font.read_bytes()[:4] == b"wOF2"
    assert (ROOT / "app" / "static" / "fonts" / "LICENSE-TwemojiCountryFlags.md").is_file()
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    faces = [f for f in cfg["theme"]["fontFaces"] if f["family"] == LF.FONT_FAMILY]
    assert faces and faces[0]["url"] == "app/static/fonts/TwemojiCountryFlags.woff2"
    assert faces[0]["unicodeRange"] == LF.FONT_UNICODE_RANGE
    assert cfg["theme"]["font"].startswith(f"'{LF.FONT_FAMILY}'")
    assert all(not f["url"].startswith("http") for f in cfg["theme"]["fontFaces"])
