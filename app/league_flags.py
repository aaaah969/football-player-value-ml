"""Country flags for league names (display only: league IDs, names and filters are unchanged).

The flag is the league's country, not a club's: England and Scotland get their own flags, MLS (US league with some
Canadian clubs) the US flag. A league without a country ("UNKNOWN") gets a globe.

Flags are emoji characters, drawn by the bundled "Twemoji Country Flags" font (app/static/fonts/, served locally;
code MIT, flag art Twemoji CC BY 4.0). Windows has no flag emoji of its own, so without that font Chrome and Edge
there would show two letters instead of a flag.
"""
from __future__ import annotations

FONT_FAMILY = "Twemoji Country Flags"
FONT_CREDIT = ("Flags: Twemoji by Twitter, Inc. and other contributors, CC BY 4.0, via the "
               "Twemoji Country Flags font (MIT)")
# Characters the flag font covers; the font is used for nothing else.
FONT_UNICODE_RANGE = ("U+1F1E6-1F1FF, U+1F3F4, U+E0062-E0063, U+E0065, U+E0067, U+E006C, U+E006E, U+E0073-E0074, "
                      "U+E0077, U+E007F")
GLOBE = "\U0001F310"

# league_id -> flag code: ISO 3166-1 alpha-2, or a UK subdivision (gb-eng, gb-sct)
LEAGUE_COUNTRY: dict[str, str] = {
    "GB1": "gb-eng", "SC1": "gb-sct", "ES1": "es", "IT1": "it", "L1": "de", "FR1": "fr", "NL1": "nl", "PO1": "pt",
    "BE1": "be", "TR1": "tr", "RU1": "ru", "UKR1": "ua", "GR1": "gr", "DK1": "dk", "A1": "at", "C1": "ch",
    "SE1": "se", "NO1": "no", "PL1": "pl", "RO1": "ro", "SER1": "rs", "TS1": "cz", "KR1": "hr", "RSK1": "kr",
    "JAP1": "jp", "AUS1": "au", "SA1": "sa", "MLS1": "us", "MEX1": "mx", "BRA1": "br", "ARG1": "ar", "COL1": "co",
}


def flag_emoji(code: str) -> str:
    """'es' -> regional-indicator pair; 'gb-eng' -> black flag + tag sequence (England, Scotland, Wales)."""
    code = code.lower()
    if "-" in code:
        tags = code.replace("-", "")
        return "\U0001F3F4" + "".join(chr(0xE0000 + ord(c)) for c in tags) + "\U000E007F"
    if len(code) != 2 or not code.isalpha():
        raise ValueError(f"not a country code: {code!r}")
    return "".join(chr(0x1F1E6 + ord(c) - ord("a")) for c in code)


def league_flag(league_id: str) -> str:
    code = LEAGUE_COUNTRY.get(str(league_id))
    return flag_emoji(code) if code else GLOBE


def league_label(league_id: str, names: dict[str, str]) -> str:
    """The league's name as shown today, with its flag in front."""
    return f"{league_flag(league_id)} {names.get(league_id, league_id)}"


def flagged_names(names: dict[str, str]) -> dict[str, str]:
    """{league_id: flag + name} for every league in `names` (a drop-in for display-only uses)."""
    return {lid: league_label(lid, names) for lid in names}
