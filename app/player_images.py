"""Local player photos: look-up by player ID, placeholder, and photo credits. No network, no ML.

Files live in app/assets/players/<player_id>.<jpg|jpeg|png|webp>, written once by
scripts/download_player_images.py (Wikimedia Commons, free licences only). Credits are in
app/assets/players/attribution.csv. A player without a file gets app/assets/placeholder_player.svg.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
PHOTOS = ASSETS / "players"
PLACEHOLDER = ASSETS / "placeholder_player.svg"
ATTRIBUTION = PHOTOS / "attribution.csv"
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


@dataclass(frozen=True)
class Credit:
    artist: str
    license: str
    license_url: str
    source_page: str

    def text(self) -> str:
        who = self.artist or "unknown author"
        return f"Photo: {who}, {self.license}, via Wikimedia Commons"


def photo_path(player_id: int, folder: Path = PHOTOS) -> Path | None:
    """The player's local photo, or None when there is none."""
    for ext in EXTENSIONS:
        p = folder / f"{int(player_id)}{ext}"
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


@lru_cache(maxsize=1)
def placeholder_svg() -> str:
    return PLACEHOLDER.read_text(encoding="utf-8")


def image_for(player_id: int, folder: Path = PHOTOS) -> str | Path:
    """What to hand to st.image: the photo's path, or the placeholder SVG text."""
    return photo_path(player_id, folder) or placeholder_svg()


def load_credits(path: Path = ATTRIBUTION) -> dict[int, Credit]:
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8", newline="") as fh:
        return {int(r["player_id"]): Credit(r.get("artist", ""), r.get("license", ""), r.get("license_url", ""),
                                            r.get("source_page", ""))
                for r in csv.DictReader(fh) if r.get("player_id", "").isdigit()}


def credit_for(player_id: int, credits: dict[int, Credit], folder: Path = PHOTOS) -> Credit | None:
    """The credit line, only when the photo file is really there."""
    return credits.get(int(player_id)) if photo_path(player_id, folder) else None


def count_photos(folder: Path = PHOTOS) -> int:
    return sum(1 for p in folder.glob("*") if p.suffix.lower() in EXTENSIONS and p.stem.isdigit()) \
        if folder.is_dir() else 0
