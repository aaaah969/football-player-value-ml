"""Download freely licensed player photos for the app, once, so it can run offline afterwards.

Run from the repo root (needs internet and Pillow; the app itself needs neither):

    python scripts/download_player_images.py --all            # every player in the app (about 8,700 photos)
    python scripts/download_player_images.py                  # the 300 most valuable players
    python scripts/download_player_images.py --top 1000       # more players
    python scripts/download_player_images.py --dry-run        # show what would be downloaded
    python scripts/download_player_images.py --convert-only   # re-encode existing JPG/PNG photos as WebP
    python scripts/download_player_images.py --all --limit 500   # download in batches of 500 photos per run

Source and permissions
  - Players are matched by their stable Transfermarkt player ID (the project's player_id) through Wikidata property
    P2446 ("Transfermarkt player ID"), never by name. Wikidata data is CC0.
  - The photo is the player's Wikidata image (P18), a file on Wikimedia Commons. Only files whose Commons licence is
    CC0, public domain, CC BY or CC BY-SA (including country versions such as "CC BY-SA 3.0 de") are kept; anything
    else is skipped. Author, licence and source page are written to app/assets/players/attribution.csv and shown
    under the photo (CC BY / BY-SA require attribution).
  - Transfermarkt's own photo URLs (players.csv image_url) are NOT used: those photos are not openly licensed and
    Transfermarkt's terms do not allow re-use.
  - Commons' standard 250 px thumbnail is fetched one request at a time with a pause and a descriptive User-Agent,
    as the Wikimedia API etiquette asks, then stored as a 160 px wide WebP (about 7.5 KB each).

Resumable: a player counts as done when both the photo and its credit line exist, so a stopped run (rate limit,
network error, Ctrl+C) simply continues where it stopped; photos already done are never downloaded again.
Rate limits (HTTP 429/503) are waited out as the server asks (Retry-After, up to 15 minutes), and after a 429 the
pause between photos doubles (up to --max-pause) and shrinks back once downloads go well. Timeouts (Windows: WinError 10060),
reset connections and downloads cut off half-way are retried with growing back-off (10, 20, 40, 80 s, with a little
random jitter) and then skipped; a re-run retries them. If many photos fail in a row (--max-failures, default 10),
the script pauses (--cooldown, default 5 minutes) and tests the connection with the usual retries; only if that
fails --max-cooldowns times in a row (default 3), with no photo or server answer in between, does it stop
cleanly, so it does not run through thousands of photos with no network. Failed player IDs are listed at the
end and saved to scripts/.photo_cache/failed_downloads.txt. On a slow or unreliable connection, for example:

    python scripts/download_player_images.py --all --pause 2 --timeout 60 --retries 6
"""
from __future__ import annotations

import argparse
import csv
import html
import http.client
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import player_images as PI  # noqa: E402

SPARQL = "https://query.wikidata.org/sparql"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
THUMB_WIDTH = 250                      # a standard Commons thumbnail size (served from cache)
PHOTO_WIDTH, WEBP_QUALITY = 160, 80    # what is stored: 160 px wide WebP
BATCH_WIKIDATA, BATCH_COMMONS = 400, 40
CACHE_DIR = ROOT / "scripts" / ".photo_cache"     # look-up results, so a stopped run does not repeat them (not in Git)
FIELDS = ["player_id", "file", "wikidata", "commons_file", "artist", "license", "license_url", "source_page"]
TIMEOUT = 30.0                          # seconds to connect, and per read; --timeout changes it
RETRIES = 5                             # tries per request; --retries changes it
BACKOFF_BASE, MAX_WAIT = 10, 300        # back-off 10, 20, 40, 80, 160 s; no single wait longer than 5 minutes
MAX_RETRY_AFTER = 900                   # a rate limit's Retry-After is honoured up to 15 minutes
RATE_LIMITED = 0                        # rate-limit answers (HTTP 429) seen so far; main() slows down when it grows
# Errors worth retrying: timeouts (WinError 10060), refused/reset connections, DNS failures (all OSError,
# URLError included) and a response cut off mid-download (http.client.IncompleteRead and friends).
NETWORK_ERRORS = (OSError, http.client.HTTPException)
_FREE = re.compile(r"^(cc0|cc[- ]zero|public domain|pd\b|pd-|cc[- ]by(-sa)?(\s+\d[\w.]*)?(\s+[a-z]{2})?\s*$)", re.I)


# --------------------------------------------------------------------------- pure helpers (tested offline)
def sparql_query(player_ids: list[int]) -> str:
    values = " ".join(f'"{int(p)}"' for p in player_ids)
    return ("SELECT ?tm ?item ?image WHERE { VALUES ?tm { " + values + " } "
            "?item wdt:P2446 ?tm . ?item wdt:P18 ?image . }")


def parse_sparql(payload: dict) -> dict[int, tuple[str, str]]:
    """player_id -> (Wikidata item URL, Commons file title). First image wins."""
    out: dict[int, tuple[str, str]] = {}
    for b in payload.get("results", {}).get("bindings", []):
        tm = b.get("tm", {}).get("value", "")
        if not tm.isdigit() or int(tm) in out:
            continue
        img = b.get("image", {}).get("value", "")
        name = urllib.parse.unquote(img.rsplit("/", 1)[-1]).replace("_", " ")
        if name:
            out[int(tm)] = (b.get("item", {}).get("value", ""), "File:" + name)
    return out


def is_free_license(short_name: str) -> bool:
    return bool(_FREE.match((short_name or "").strip()))


def strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()


def parse_commons(payload: dict) -> dict[str, dict]:
    """Commons file title -> thumbnail URL and licence data, for freely licensed files only."""
    pages = payload.get("query", {}).get("pages", {})
    norm = {n["to"]: n["from"] for n in payload.get("query", {}).get("normalized", [])}
    out = {}
    for page in (pages.values() if isinstance(pages, dict) else pages):
        info = (page.get("imageinfo") or [None])[0]
        if not info:
            continue
        meta = info.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if not is_free_license(lic) or not info.get("thumburl"):
            continue
        title = page.get("title", "")
        out[norm.get(title, title)] = {
            "thumb": info["thumburl"], "license": strip_html(lic),
            "license_url": meta.get("LicenseUrl", {}).get("value", ""),
            "artist": strip_html(meta.get("Artist", {}).get("value", ""))[:200],
            "source_page": info.get("descriptionurl", "")}
    return out


def extension_of(url: str) -> str:
    ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
    return ".jpeg" if ext == ".jpeg" else ext if ext in PI.EXTENSIONS else ".jpg"


# --------------------------------------------------------------------------- network
def _rel(p: Path) -> Path:
    """Path relative to the repo root for messages (as is, if it lies elsewhere)."""
    try:
        return p.relative_to(ROOT)
    except ValueError:
        return p


def backoff(attempt: int) -> float:
    """Seconds to wait before retry number attempt+2: 10, 20, 40, 80, 160 ... (capped), with +-20% jitter."""
    return min(BACKOFF_BASE * 2 ** attempt, MAX_WAIT) * random.uniform(0.8, 1.2)


def _get(url: str, params: dict, agent: str, post: bool = False,
         timeout: float | None = None, retries: int | None = None) -> bytes:
    """Fetch url, retrying rate limits and network errors. timeout applies to connecting and to each read."""
    headers = {"User-Agent": agent, "Accept": "application/json, image/*"}
    if post:                                                       # long SPARQL queries go as a form POST
        accept = "application/sparql-results+json" if url == SPARQL else "application/json"
        req = urllib.request.Request(url, data=urllib.parse.urlencode(params).encode(),
                                     headers={**headers, "Accept": accept,
                                              "Content-Type": "application/x-www-form-urlencoded"})
    else:
        req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params) if params else url,
                                     headers=headers)
    global RATE_LIMITED
    retries = RETRIES if retries is None else max(1, retries)
    timeout = TIMEOUT if timeout is None else timeout
    for attempt in range(retries):
        last = attempt == retries - 1
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                RATE_LIMITED += 1
            if e.code in (429, 502, 503, 504) and not last:                # rate limited: wait as asked, then retry
                wait = (e.headers or {}).get("Retry-After", "")
                wait = min(max(int(wait), 5), MAX_RETRY_AFTER) if wait.isdigit() else min(max(backoff(attempt), 5),
                                                                                           MAX_WAIT)
                print(f"  rate limited ({e.code}), waiting {wait} s")
                time.sleep(wait)
                continue
            raise
        except NETWORK_ERRORS as e:          # timeout (WinError 10060), reset, cut-off download: back off, retry
            if last:
                raise
            wait = backoff(attempt)
            print(f"  network error ({e!r}), retry {attempt + 2} of {retries} in {wait:.0f} s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def select_players(top: int | None, min_value: float) -> list[int]:
    """App players by value, most valuable first; top=None means all of them."""
    import pandas as pd
    p = pd.read_csv(ROOT / "models" / "fv_players.csv.gz", usecols=["player_id", "tm_value_eur"])
    p = p[p["tm_value_eur"] >= min_value].sort_values("tm_value_eur", ascending=False)
    ids = p["player_id"].astype(int)
    return (ids if top is None else ids.head(top)).tolist()


def read_attribution(path: Path) -> dict[int, dict]:
    """Credits by player ID. Later lines win, so appended lines from a resumed run replace older ones."""
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8", newline="") as fh:
        return {int(r["player_id"]): r for r in csv.DictReader(fh) if (r.get("player_id") or "").isdigit()}


def write_attribution(path: Path, rows: dict[int, dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for pid in sorted(rows):
            w.writerow({k: rows[pid].get(k, "") for k in FIELDS})
    tmp.replace(path)


def append_attribution(path: Path, row: dict) -> None:
    """Add one credit line (cheap, so it can run after every photo)."""
    new = not path.is_file()
    with open(path, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def load_cache(name: str) -> dict:
    f = CACHE_DIR / name
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}


def save_cache(name: str, data: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_DIR / (name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CACHE_DIR / name)


def to_webp(data: bytes, width: int = PHOTO_WIDTH, quality: int = WEBP_QUALITY) -> bytes:
    """Re-encode an image as a WebP at most `width` px wide (keeps the aspect ratio)."""
    import io

    try:
        from PIL import Image
    except ImportError:                                               # pragma: no cover - message only
        raise SystemExit("Pillow is needed to store WebP photos: pip install pillow")
    im = Image.open(io.BytesIO(data))
    im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
    if im.width > width:
        im = im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "WEBP", quality=quality, method=6)
    return out.getvalue()


def save_photo(pid: int, data: bytes, folder: Path) -> Path:
    """Write <pid>.webp atomically and remove older JPG/PNG copies of the same player."""
    out = folder / f"{int(pid)}.webp"
    tmp = folder / f".{int(pid)}.webp.part"
    try:
        webp = to_webp(data)
    except SystemExit:
        raise
    except Exception as e:          # not a readable image (PIL raises OSError subclasses): a bad file, not an outage
        raise ValueError(f"not a readable image: {e!r}") from e
    tmp.write_bytes(webp)
    tmp.replace(out)
    for ext in PI.EXTENSIONS:
        old = folder / f"{int(pid)}{ext}"
        if ext != ".webp" and old.is_file():
            old.unlink()
    return out


def _local_photo(pid: int, folder: Path) -> Path | None:
    """PI.photo_path, but a file that vanishes while being checked (is_file() then stat(), e.g. on Windows while
    another program removes it) counts as missing instead of crashing the run."""
    try:
        return PI.photo_path(pid, folder)
    except FileNotFoundError:
        return None


def is_done(pid: int, credits: dict[int, dict], folder: Path) -> bool:
    """Done = a WebP photo and its credit line both exist."""
    p = _local_photo(pid, folder)
    return p is not None and p.suffix == ".webp" and pid in credits


def convert_existing(folder: Path, credits: dict[int, dict]) -> int:
    """Re-encode JPG/PNG photos already on disk as 160 px WebP and point their credits at the new file."""
    n = 0
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in PI.EXTENSIONS and p.suffix.lower() != ".webp" and p.stem.isdigit():
            pid = int(p.stem)
            out = save_photo(pid, p.read_bytes(), folder)
            if pid in credits:
                credits[pid]["file"] = out.name
            n += 1
    return n


def main(argv=None) -> int:
    global TIMEOUT, RETRIES                                           # set from --timeout / --retries
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--top", type=int, default=300, help="most valuable players to look up (default 300)")
    ap.add_argument("--all", action="store_true", help="look up every player in the app")
    ap.add_argument("--min-value", type=float, default=0, help="only players worth at least this many euros")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between requests (default 1)")
    ap.add_argument("--contact", default="", help="optional contact (URL or e-mail) added to the User-Agent")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--refresh-lookup", action="store_true", help="ignore cached Wikidata/Commons look-ups")
    ap.add_argument("--convert-only", action="store_true", help="only re-encode existing photos as WebP")
    ap.add_argument("--timeout", type=float, default=TIMEOUT,
                    help=f"seconds to wait to connect and for each read (default {TIMEOUT:g})")
    ap.add_argument("--retries", type=int, default=RETRIES, help=f"tries per request (default {RETRIES})")
    ap.add_argument("--max-failures", type=int, default=10,
                    help="photos failing in a row before the script pauses, tests the connection and stops "
                         "if it is still down (default 10; 0 = never stop)")
    ap.add_argument("--cooldown", type=float, default=300, help="seconds to pause before that test (default 300)")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after saving this many photos, to download in batches (default 0 = no limit)")
    ap.add_argument("--max-pause", type=float, default=10,
                    help="when Wikimedia answers 'too many requests', the pause between photos doubles up to this "
                         "many seconds, then shrinks back towards --pause while downloads go well (default 10)")
    ap.add_argument("--max-cooldowns", type=int, default=3,
                    help="pause-and-test rounds that must all fail before the script stops (default 3)")
    a = ap.parse_args(argv)
    TIMEOUT, RETRIES = a.timeout, max(1, a.retries)
    agent = "football-value-discussion-photo-fetcher/1.1 (offline photos for a student ML project" + \
        (f"; {a.contact}" if a.contact else "") + ")"
    PI.PHOTOS.mkdir(parents=True, exist_ok=True)
    credits = read_attribution(PI.ATTRIBUTION)

    if not a.dry_run:
        n = convert_existing(PI.PHOTOS, credits)
        if n:
            print(f"re-encoded {n} existing photos as {PHOTO_WIDTH} px WebP")
        write_attribution(PI.ATTRIBUTION, {p: r for p, r in credits.items() if _local_photo(p, PI.PHOTOS)})
    if a.convert_only:
        return 0

    wanted = [p for p in select_players(None if a.all else a.top, a.min_value) if not is_done(p, credits, PI.PHOTOS)]
    print(f"{len(wanted)} players without a local photo to look up")
    # 1) Wikidata: player ID -> (item, Commons file). Cached per player ("" = no image), so a resumed run skips it.
    lookup = {} if a.refresh_lookup else load_cache("wikidata_lookup.json")
    ask = [p for p in wanted if str(p) not in lookup]
    for i in range(0, len(ask), BATCH_WIKIDATA):
        batch = ask[i:i + BATCH_WIKIDATA]
        hits = parse_sparql(json.loads(_get(SPARQL, {"query": sparql_query(batch), "format": "json"}, agent, post=True)))
        lookup.update({str(p): list(hits[p]) if p in hits else "" for p in batch})
        save_cache("wikidata_lookup.json", lookup)
        print(f"  Wikidata: {min(i + BATCH_WIKIDATA, len(ask))} of {len(ask)} looked up", flush=True)
        time.sleep(a.pause)
    found: dict[int, tuple[str, str]] = {p: tuple(lookup[str(p)]) for p in wanted if lookup.get(str(p))}
    print(f"{len(found)} have a Wikidata image")

    # 2) Commons: licence and thumbnail per file. Cached per file title ("" = not freely licensed).
    meta = {} if a.refresh_lookup else load_cache("commons_files.json")
    titles = sorted({t for _, t in found.values()} - set(meta))
    for i in range(0, len(titles), BATCH_COMMONS):
        batch = titles[i:i + BATCH_COMMONS]
        params = {"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url|extmetadata",
                  "iiurlwidth": THUMB_WIDTH, "titles": "|".join(batch)}
        free = parse_commons(json.loads(_get(COMMONS_API, params, agent, post=True)))
        meta.update({t: free.get(t, "") for t in batch})
        save_cache("commons_files.json", meta)
        time.sleep(a.pause)
        if (i // BATCH_COMMONS) % 25 == 0:
            print(f"  licences checked: {min(i + BATCH_COMMONS, len(titles))} of {len(titles)}", flush=True)
    files = {t: m for t, m in meta.items() if m}
    todo = [(pid, item, title) for pid in wanted if pid in found
            for item, title in [found[pid]] if title in files]
    print(f"{len(todo)} with a free licence (CC0, PD, CC BY, CC BY-SA)", flush=True)
    saved, failed_ids, streak, cooldowns, stopped = 0, [], 0, 0, ""
    pause, calm = a.pause, 0                                            # adaptive pause between photos

    try:
        for k, (pid, item, title) in enumerate(todo, 1):
            f = files[title]
            if a.dry_run:
                print(f"would save {pid}.webp: {title} ({f['license']})")
                continue
            probe = a.max_failures > 0 and streak >= a.max_failures
            if probe:                                                   # many failures in a row: network down?
                cooldowns += 1
                print(f"  {streak} photos failed in a row; pause {cooldowns} of {a.max_cooldowns}: "
                      f"{a.cooldown:.0f} s, then testing the connection", flush=True)
                time.sleep(a.cooldown)
            limited_before = RATE_LIMITED
            try:
                out = save_photo(pid, _get(f["thumb"], {}, agent), PI.PHOTOS)   # full retries, also for the test
            except (*NETWORK_ERRORS, ValueError) as e:                  # skip one bad photo, keep going
                print(f"  skipped {pid}: {e!r}", flush=True)
                failed_ids.append(pid)
                if RATE_LIMITED > limited_before:
                    pause, calm = min(max(pause * 2, 1.0), max(a.max_pause, a.pause)), 0
                if isinstance(e, (urllib.error.HTTPError, ValueError)):  # the server answered: not an outage
                    streak = cooldowns = 0
                    continue
                streak += 1
                if probe and cooldowns >= a.max_cooldowns:
                    stopped = "Wikimedia is still unreachable"
                    break
                continue
            streak = cooldowns = 0
            if RATE_LIMITED > limited_before:                           # told to slow down: double the pause
                pause, calm = min(max(pause * 2, 1.0), max(a.max_pause, a.pause)), 0
                print(f"  rate limited: now pausing {pause:.1f} s between photos", flush=True)
            else:
                calm += 1
                if calm >= 50 and pause > a.pause:                      # 50 good photos in a row: speed up again
                    pause, calm = max(a.pause, pause / 1.5), 0
                    print(f"  going well: now pausing {pause:.1f} s between photos", flush=True)
            row = {"player_id": pid, "file": out.name, "wikidata": item, "commons_file": title, **f}
            credits[pid] = row
            append_attribution(PI.ATTRIBUTION, row)                  # saved as it goes: safe to stop any time
            saved += 1
            if a.limit and saved >= a.limit:
                stopped = f"batch limit of {a.limit} photos reached"
                break
            if k % 100 == 0:
                print(f"  {k} of {len(todo)} done", flush=True)
            time.sleep(pause)
    except KeyboardInterrupt:
        stopped = "stopped with Ctrl+C"
    if not a.dry_run:                                                   # tidy: one sorted line per photo
        write_attribution(PI.ATTRIBUTION, {p: r for p, r in credits.items() if _local_photo(p, PI.PHOTOS)})
    if failed_ids and not a.dry_run:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / "failed_downloads.txt").write_text("\n".join(map(str, failed_ids)) + "\n", encoding="utf-8")
    left = sum(1 for pid, _, _ in todo if not is_done(pid, credits, PI.PHOTOS))
    print(f"saved {saved} photos, {len(failed_ids)} failed, {left} still to download; "
          f"total {PI.count_photos(PI.PHOTOS)} in {_rel(PI.PHOTOS)}")
    if failed_ids:
        more = f" (+{len(failed_ids) - 20} more)" if len(failed_ids) > 20 else ""
        print(f"failed player IDs: {', '.join(map(str, failed_ids[:20]))}{more}; "
              f"full list in {_rel(CACHE_DIR / 'failed_downloads.txt')}")
    if stopped:
        print(f"{stopped}. Nothing is lost: run the same command again later to continue.")
    elif left and not a.dry_run:
        print("Run the same command again to retry the ones that failed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
