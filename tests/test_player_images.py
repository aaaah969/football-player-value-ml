"""Tests for local player photos (app/player_images.py) and the downloader's offline parts
(scripts/download_player_images.py). No network is used."""
import importlib.util
import sys

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import player_images as PI  # noqa: E402

spec = importlib.util.spec_from_file_location("dl", ROOT / "scripts" / "download_player_images.py")
DL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DL)


def test_missing_photo_falls_back_to_placeholder(tmp_path):
    assert PI.photo_path(123, tmp_path) is None
    img = PI.image_for(123, tmp_path)
    assert isinstance(img, str) and img.lstrip().startswith("<svg")
    assert PI.credit_for(123, {123: PI.Credit("A", "CC BY 4.0", "", "")}, tmp_path) is None


def test_photo_is_found_by_player_id(tmp_path):
    (tmp_path / "418560.png").write_bytes(b"\x89PNG fake")
    (tmp_path / "7.jpg").write_bytes(b"")                       # empty file = broken download, ignored
    assert PI.photo_path(418560, tmp_path).name == "418560.png"
    assert PI.photo_path(7, tmp_path) is None
    assert PI.count_photos(tmp_path) == 2


def test_credits_file(tmp_path):
    f = tmp_path / "attribution.csv"
    DL.write_attribution(f, {5: {"player_id": 5, "file": "5.jpg", "artist": "Jane Doe", "license": "CC BY-SA 4.0",
                                 "license_url": "https://creativecommons.org/licenses/by-sa/4.0",
                                 "source_page": "https://commons.wikimedia.org/wiki/File:X.jpg"}})
    c = PI.load_credits(f)[5]
    assert c.text() == "Photo: Jane Doe, CC BY-SA 4.0, via Wikimedia Commons"
    assert PI.load_credits(tmp_path / "none.csv") == {}


def test_sparql_matches_by_transfermarkt_id_property():
    q = DL.sparql_query([418560, 28003])
    assert "wdt:P2446" in q and '"418560"' in q and '"28003"' in q and "wdt:P18" in q


def test_parse_sparql_keeps_first_image_per_player():
    payload = {"results": {"bindings": [
        {"tm": {"value": "418560"}, "item": {"value": "http://www.wikidata.org/entity/Q1"},
         "image": {"value": "http://commons.wikimedia.org/wiki/Special:FilePath/Erling%20Haaland%202023.jpg"}},
        {"tm": {"value": "418560"}, "item": {"value": "http://www.wikidata.org/entity/Q1"},
         "image": {"value": "http://commons.wikimedia.org/wiki/Special:FilePath/Other.jpg"}},
        {"tm": {"value": "abc"}, "image": {"value": "x"}}]}}
    assert DL.parse_sparql(payload) == {418560: ("http://www.wikidata.org/entity/Q1", "File:Erling Haaland 2023.jpg")}


def test_only_free_licences_are_kept():
    for ok in ("CC BY-SA 4.0", "CC BY 2.0", "CC0", "Public domain", "PD-self"):
        assert DL.is_free_license(ok), ok
    for bad in ("Fair use", "All rights reserved", "", "CC BY-NC 2.0", "CC BY-ND 4.0"):
        assert not DL.is_free_license(bad), bad


def test_parse_commons_drops_non_free_and_strips_html():
    def page(title, lic):
        return {"title": title, "imageinfo": [{"thumburl": f"https://upload.wikimedia.org/{title}.jpg",
                                               "descriptionurl": "https://commons.wikimedia.org/wiki/" + title,
                                               "extmetadata": {"LicenseShortName": {"value": lic},
                                                               "Artist": {"value": "<a href='x'>Jane&nbsp;Doe</a>"}}}]}
    payload = {"query": {"pages": {"1": page("File:A.jpg", "CC BY-SA 3.0"), "2": page("File:B.jpg", "CC BY-NC 2.0"),
                                   "-1": {"title": "File:Missing.jpg"}}}}
    out = DL.parse_commons(payload)
    assert set(out) == {"File:A.jpg"} and out["File:A.jpg"]["artist"] == "Jane Doe"


def test_extension_of():
    assert DL.extension_of("https://u/x/250px-A.jpg") == ".jpg"
    assert DL.extension_of("https://u/x/250px-A.svg.png") == ".png"
    assert DL.extension_of("https://u/x/250px-A.tif") == ".jpg"


def test_shipped_photos_are_valid_and_credited():
    """Every photo in app/assets/players is a real image of the type its name says, named by a player ID
    that the app shows, with a credit line. Missing players use the placeholder by design."""
    import pandas as pd

    files = [p for p in PI.PHOTOS.iterdir() if p.suffix.lower() in PI.EXTENSIONS]
    if not files:
        pytest.skip("no photos downloaded")
    app_ids = set(pd.read_csv(ROOT / "models" / "fv_players.csv.gz", usecols=["player_id"])["player_id"].astype(int))
    credits = PI.load_credits()
    for p in files:
        assert p.stem.isdigit(), p.name
        head = p.read_bytes()[:12]
        if p.suffix.lower() == ".png":
            assert head.startswith(b"\x89PNG\r\n\x1a\n"), p.name
        elif p.suffix.lower() == ".webp":
            assert head[8:12] == b"WEBP", p.name
        else:
            assert head.startswith(b"\xff\xd8\xff"), p.name
        pid = int(p.stem)
        assert pid in app_ids, p.name
        assert PI.photo_path(pid) == p
        assert PI.credit_for(pid, credits) is not None, p.name
    rows = DL.read_attribution(PI.ATTRIBUTION)
    on_disk = {p.name for p in files}
    assert {r["file"] for r in rows.values()} == on_disk           # one credit line per photo, same file name
    for r in rows.values():
        assert DL.is_free_license(r["license"]) and r["source_page"].startswith("https://commons.wikimedia.org/")


def test_country_versions_of_free_licences_are_kept():
    for ok in ("CC BY-SA 3.0 de", "CC BY 3.0 br", "CC BY-SA 2.5 at"):
        assert DL.is_free_license(ok), ok
    for bad in ("CC BY-NC-SA 3.0 de", "GFDL 1.2", "Attribution"):
        assert not DL.is_free_license(bad), bad


def _jpeg(w=250, h=330):
    Image = pytest.importorskip("PIL.Image")
    import io
    b = io.BytesIO()
    Image.new("RGB", (w, h), (120, 30, 200)).save(b, "JPEG")
    return b.getvalue()


def test_photos_are_stored_as_160px_webp_and_replace_old_files(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    import io
    (tmp_path / "7.jpg").write_bytes(_jpeg())
    out = DL.save_photo(7, _jpeg(), tmp_path)
    assert out.name == "7.webp" and not (tmp_path / "7.jpg").exists()
    im = Image.open(io.BytesIO(out.read_bytes()))
    assert im.format == "WEBP" and im.width == DL.PHOTO_WIDTH and im.height == round(330 * 160 / 250)
    assert not list(tmp_path.glob(".*.part"))                     # written atomically


def test_resume_counts_a_player_as_done_only_with_photo_and_credit(tmp_path):
    pytest.importorskip("PIL.Image")
    att = tmp_path / "attribution.csv"
    DL.save_photo(1, _jpeg(), tmp_path)
    DL.save_photo(2, _jpeg(), tmp_path)
    DL.append_attribution(att, {"player_id": 1, "file": "1.webp", "license": "CC0"})
    credits = DL.read_attribution(att)
    assert DL.is_done(1, credits, tmp_path)
    assert not DL.is_done(2, credits, tmp_path)                    # photo without credit: download again
    assert not DL.is_done(3, credits, tmp_path)
    DL.append_attribution(att, {"player_id": 1, "file": "1.webp", "license": "CC BY 4.0"})
    assert DL.read_attribution(att)[1]["license"] == "CC BY 4.0"   # a later line wins


def test_existing_jpg_photos_are_converted_and_credits_follow(tmp_path):
    pytest.importorskip("PIL.Image")
    (tmp_path / "5.jpg").write_bytes(_jpeg())
    credits = {5: {"player_id": 5, "file": "5.jpg"}}
    assert DL.convert_existing(tmp_path, credits) == 1
    assert credits[5]["file"] == "5.webp" and PI.photo_path(5, tmp_path).name == "5.webp"


def test_lookup_cache_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(DL, "CACHE_DIR", tmp_path / "cache")
    assert DL.load_cache("x.json") == {}
    DL.save_cache("x.json", {"418560": ["Q1", "File:A.jpg"], "1": ""})
    assert DL.load_cache("x.json") == {"418560": ["Q1", "File:A.jpg"], "1": ""}


def test_rate_limit_is_waited_out(monkeypatch):
    import io
    import urllib.error
    calls, waits = [], []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "7"}, None)
        return Resp(b"ok")

    monkeypatch.setattr(DL.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(DL.time, "sleep", waits.append)
    assert DL._get("https://example.invalid/x", {}, "test") == b"ok"
    assert waits == [7, 7] and len(calls) == 3


# --- downloader: timeouts, retries and safe stop (no network: urlopen and the download are faked) ---

class _Resp:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.data


def test_backoff_grows_with_jitter_and_is_capped():
    for attempt, base in enumerate([10, 20, 40, 80, 160]):
        for _ in range(50):
            assert 0.8 * base <= DL.backoff(attempt) <= 1.2 * base
    assert DL.backoff(20) <= 1.2 * DL.MAX_WAIT


def test_timeouts_and_cut_off_downloads_are_retried(monkeypatch):
    import http.client
    import urllib.error
    calls, waits = [], []

    def fake_urlopen(req, timeout):
        calls.append(timeout)
        if len(calls) == 1:   # what WinError 10060 looks like through urllib
            raise urllib.error.URLError(TimeoutError(10060, "connection attempt failed"))
        if len(calls) == 2:
            raise http.client.IncompleteRead(b"half", 5000)
        if len(calls) == 3:
            raise ConnectionResetError(10054, "reset")
        return _Resp(b"ok")

    monkeypatch.setattr(DL.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(DL.time, "sleep", waits.append)
    assert DL._get("https://example.invalid/x", {}, "test", timeout=12) == b"ok"
    assert calls == [12, 12, 12, 12] and len(waits) == 3
    assert 8 <= waits[0] <= 12 and 16 <= waits[1] <= 24 and 32 <= waits[2] <= 48   # 10, 20, 40 s +-20%


def test_gives_up_after_the_configured_tries(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(1)
        raise TimeoutError("timed out")

    monkeypatch.setattr(DL.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(DL.time, "sleep", lambda s: None)
    with pytest.raises(TimeoutError):
        DL._get("https://example.invalid/x", {}, "test", retries=3)
    assert len(calls) == 3


def test_not_found_is_not_retried(monkeypatch):
    import urllib.error
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(DL.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(urllib.error.HTTPError):
        DL._get("https://example.invalid/x", {}, "test")
    assert len(calls) == 1


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """A tiny photo folder with one finished player (1) and four to download (2-5), all look-ups cached."""
    pytest.importorskip("PIL.Image")
    photos, cache = tmp_path / "players", tmp_path / "cache"
    photos.mkdir()
    DL.save_photo(1, _jpeg(), photos)
    att = photos / "attribution.csv"
    DL.write_attribution(att, {1: {"player_id": 1, "file": "1.webp", "wikidata": "Q1", "commons_file": "File:1.jpg",
                                   "artist": "A", "license": "CC0", "license_url": "", "source_page": "s1"}})
    monkeypatch.setattr(PI, "PHOTOS", photos)
    monkeypatch.setattr(PI, "ATTRIBUTION", att)
    monkeypatch.setattr(DL, "CACHE_DIR", cache)
    monkeypatch.setattr(DL, "select_players", lambda top, mv: [1, 2, 3, 4, 5])
    DL.save_cache("wikidata_lookup.json", {str(p): [f"Q{p}", f"File:{p}.jpg"] for p in range(1, 6)})
    DL.save_cache("commons_files.json", {f"File:{p}.jpg": {"thumb": f"https://thumb.invalid/{p}.jpg", "artist": "A",
                                         "license": "CC BY 4.0", "license_url": "", "source_page": f"s{p}"}
                                         for p in range(1, 6)})
    monkeypatch.setattr(DL.time, "sleep", lambda s: None)
    before = {f.name: f.read_bytes() for f in photos.iterdir()}
    return photos, att, cache, before


def test_resumed_run_skips_finished_players_and_keeps_their_files(fake_run, monkeypatch):
    photos, att, cache, before = fake_run
    asked = []

    def fake_get(url, params, agent, post=False, timeout=None, retries=None):
        asked.append(url)
        if url.endswith("/3.jpg"):
            raise TimeoutError("timed out")
        return _jpeg()

    monkeypatch.setattr(DL, "_get", fake_get)
    assert DL.main(["--all"]) == 0
    assert "https://thumb.invalid/1.jpg" not in asked                  # finished player not downloaded again
    assert (photos / "1.webp").read_bytes() == before["1.webp"]       # and its photo untouched
    credits = DL.read_attribution(att)
    assert sorted(credits) == [1, 2, 4, 5] and credits[1]["artist"] == "A" and credits[1]["license"] == "CC0"
    assert (cache / "failed_downloads.txt").read_text().split() == ["3"]
    asked.clear()
    assert DL.main(["--all"]) == 0                                     # the next run retries only the failure
    assert asked == ["https://thumb.invalid/3.jpg"]


def test_stops_cleanly_when_the_network_stays_down(fake_run, monkeypatch, capsys):
    photos, att, cache, before = fake_run
    asked = []

    def fake_get(url, params, agent, post=False, timeout=None, retries=None):
        asked.append((url, retries))
        raise TimeoutError("timed out")

    monkeypatch.setattr(DL, "_get", fake_get)
    assert DL.main(["--all", "--max-failures", "2", "--max-cooldowns", "1"]) == 0
    # two failures in a row, then one connection test (with the usual retries), then a clean stop: 5 never tried
    assert [u.rsplit("/", 1)[1] for u, _ in asked] == ["2.jpg", "3.jpg", "4.jpg"]
    assert all(r is None for _, r in asked)                              # None = the full --retries, test included
    assert "still unreachable" in capsys.readouterr().out
    assert {f.name: f.read_bytes() for f in photos.iterdir()} == before   # photos and credits unchanged


def _players(monkeypatch, n):
    monkeypatch.setattr(DL, "select_players", lambda top, mv: list(range(1, n + 1)))
    DL.save_cache("wikidata_lookup.json", {str(p): [f"Q{p}", f"File:{p}.jpg"] for p in range(1, n + 1)})
    DL.save_cache("commons_files.json", {f"File:{p}.jpg": {"thumb": f"https://thumb.invalid/{p}.jpg", "artist": "A",
                                         "license": "CC BY 4.0", "license_url": "", "source_page": f"s{p}"}
                                         for p in range(1, n + 1)})


def test_stops_only_after_the_set_number_of_failed_test_rounds(fake_run, monkeypatch, capsys):
    photos, att, cache, before = fake_run
    _players(monkeypatch, 12)
    asked, pauses = [], []

    def fake_get(url, params, agent, post=False, timeout=None, retries=None):
        asked.append(url)
        raise TimeoutError("timed out")

    monkeypatch.setattr(DL, "_get", fake_get)
    monkeypatch.setattr(DL.time, "sleep", pauses.append)
    assert DL.main(["--all", "--max-failures", "2", "--max-cooldowns", "3", "--cooldown", "99", "--pause", "0"]) == 0
    # players 2 and 3 fail, then three pause-and-test rounds (4, 5, 6) fail, then it stops: 7-12 never tried
    assert [u.rsplit("/", 1)[1] for u in asked] == ["2.jpg", "3.jpg", "4.jpg", "5.jpg", "6.jpg"]
    assert pauses.count(99) == 3
    out = capsys.readouterr().out
    assert "pause 3 of 3" in out and "still unreachable" in out
    assert {f.name: f.read_bytes() for f in photos.iterdir()} == before


def test_a_successful_test_resets_the_counters_and_the_run_continues(fake_run, monkeypatch, capsys):
    photos, att, cache, before = fake_run
    _players(monkeypatch, 8)
    pauses = []

    def fake_get(url, params, agent, post=False, timeout=None, retries=None):
        if url.rsplit("/", 1)[1] in ("2.jpg", "3.jpg", "4.jpg", "6.jpg", "7.jpg"):
            raise TimeoutError("timed out")
        return _jpeg()

    monkeypatch.setattr(DL, "_get", fake_get)
    monkeypatch.setattr(DL.time, "sleep", pauses.append)
    assert DL.main(["--all", "--max-failures", "2", "--max-cooldowns", "2", "--cooldown", "99", "--pause", "0"]) == 0
    # 2, 3 fail; test round 1 (4) fails; round 2 (5) succeeds and resets; 6, 7 fail; round 1 again (8) succeeds
    assert pauses.count(99) == 3
    out = capsys.readouterr().out
    assert "still unreachable" not in out and out.count("pause 1 of 2") == 2
    assert sorted(DL.read_attribution(att)) == [1, 5, 8]
    assert (cache / "failed_downloads.txt").read_text().split() == ["2", "3", "4", "6", "7"]
    assert (photos / "1.webp").read_bytes() == before["1.webp"]


@pytest.mark.parametrize("code", [404, 429])
def test_a_server_answer_resets_the_count_and_never_stops_the_run(fake_run, monkeypatch, capsys, code):
    import urllib.error
    photos, att, cache, before = fake_run
    _players(monkeypatch, 10)
    asked, pauses = [], []

    def fake_get(url, params, agent, post=False, timeout=None, retries=None):
        asked.append(url)
        n = int(url.rsplit("/", 1)[1].split(".")[0])
        if n % 2:     # odd players: the server answers with an error (404, or 429 after all retries)
            raise urllib.error.HTTPError(url, code, "error", {}, None)
        raise TimeoutError("timed out")

    monkeypatch.setattr(DL, "_get", fake_get)
    monkeypatch.setattr(DL.time, "sleep", pauses.append)
    assert DL.main(["--all", "--max-failures", "2", "--max-cooldowns", "1", "--cooldown", "99", "--pause", "0"]) == 0
    assert len(asked) == 9                                               # every pending player (2-10) was tried
    assert 99 not in pauses and "still unreachable" not in capsys.readouterr().out
    assert {f.name: f.read_bytes() for f in photos.iterdir()} == before


# --- a photo that vanishes between is_file() and stat() (seen on Windows): counts as missing, no crash ---

@pytest.fixture
def vanishing_png(monkeypatch):
    """Make <pid>.png for player 3 look present to is_file() but raise FileNotFoundError on stat()."""
    real_is_file, real_stat = Path.is_file, Path.stat

    def is_file(self):
        return True if self.name == "3.png" else real_is_file(self)

    def stat(self, *a, **k):
        if self.name == "3.png":
            raise FileNotFoundError(2, "The system cannot find the file specified", str(self))
        return real_stat(self, *a, **k)

    monkeypatch.setattr(Path, "is_file", is_file)
    monkeypatch.setattr(Path, "stat", stat)


def test_vanishing_photo_counts_as_not_done(tmp_path, vanishing_png):
    pytest.importorskip("PIL.Image")
    DL.save_photo(1, _jpeg(), tmp_path)
    credits = {1: {"player_id": 1, "file": "1.webp"}, 3: {"player_id": 3, "file": "3.webp"}}
    with pytest.raises(FileNotFoundError):
        PI.photo_path(3, tmp_path)                                     # the app helper itself is unchanged
    assert DL._local_photo(3, tmp_path) is None
    assert not DL.is_done(3, credits, tmp_path)
    assert DL.is_done(1, credits, tmp_path)


def test_other_os_errors_are_not_hidden(tmp_path, monkeypatch):
    def broken(pid, folder):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(DL.PI, "photo_path", broken)
    with pytest.raises(PermissionError):
        DL._local_photo(1, tmp_path)


def test_run_finishes_and_tidy_keeps_real_photos_when_a_file_vanishes(fake_run, monkeypatch, vanishing_png, capsys):
    photos, att, cache, before = fake_run

    def fake_get(url, params, agent, post=False, timeout=None, retries=None):
        if url.endswith("/3.jpg"):
            raise TimeoutError("timed out")
        return _jpeg()

    monkeypatch.setattr(DL, "_get", fake_get)
    assert DL.main(["--all"]) == 0                                     # no FileNotFoundError at the summary
    out = capsys.readouterr().out
    assert "saved 3 photos, 1 failed, 1 still to download" in out
    credits = DL.read_attribution(att)
    assert sorted(credits) == [1, 2, 4, 5]                             # every real photo keeps its credit
    assert credits[1]["artist"] == "A" and (photos / "1.webp").read_bytes() == before["1.webp"]


def test_limit_downloads_a_batch_and_the_next_run_continues(fake_run, monkeypatch, capsys):
    photos, att, cache, before = fake_run
    asked = []

    def fake_get(url, params, agent, post=False, timeout=None, retries=None):
        asked.append(url)
        return _jpeg()

    monkeypatch.setattr(DL, "_get", fake_get)
    assert DL.main(["--all", "--limit", "2"]) == 0
    assert len(asked) == 2 and sorted(DL.read_attribution(att)) == [1, 2, 3]
    assert "batch limit of 2 photos reached" in capsys.readouterr().out
    assert (photos / "1.webp").read_bytes() == before["1.webp"]
    asked.clear()
    assert DL.main(["--all", "--limit", "2"]) == 0                     # next batch picks up where it stopped
    assert asked == ["https://thumb.invalid/4.jpg", "https://thumb.invalid/5.jpg"]
    assert sorted(DL.read_attribution(att)) == [1, 2, 3, 4, 5]


def test_unreadable_image_is_a_bad_file_not_an_outage(fake_run, monkeypatch, capsys):
    photos, att, cache, before = fake_run
    monkeypatch.setattr(DL, "_get", lambda url, *a, **k: b"<html>not an image</html>")
    assert DL.main(["--all", "--max-failures", "2", "--max-cooldowns", "1"]) == 0
    out = capsys.readouterr().out
    assert "pause" not in out and "unreachable" not in out             # no cooldowns: the server did answer
    assert (cache / "failed_downloads.txt").read_text().split() == ["2", "3", "4", "5"]
    assert not list(photos.glob(".*.part")) and sorted(DL.read_attribution(att)) == [1]
    assert (photos / "1.webp").read_bytes() == before["1.webp"]


def test_rate_limit_honours_a_long_retry_after(monkeypatch):
    import urllib.error
    calls, waits = [], []

    def fake_urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "600"}, None)
        return _Resp(b"ok")

    monkeypatch.setattr(DL.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(DL.time, "sleep", waits.append)
    assert DL._get("https://example.invalid/x", {}, "test") == b"ok"
    assert waits == [600]                                              # as asked, not cut to MAX_WAIT


def test_rate_limits_slow_the_run_down_and_good_downloads_speed_it_up(fake_run, monkeypatch, capsys):
    photos, att, cache, before = fake_run
    _players(monkeypatch, 60)
    pauses = []

    def fake_get(url, params, agent, post=False, timeout=None, retries=None):
        if url.endswith("/2.jpg"):
            DL.RATE_LIMITED += 1                                       # _get waited out a 429, then succeeded
        return _jpeg()

    monkeypatch.setattr(DL, "_get", fake_get)
    monkeypatch.setattr(DL.time, "sleep", pauses.append)
    assert DL.main(["--all", "--pause", "1", "--max-pause", "8"]) == 0
    assert pauses[0] == 2 and pauses[1:50] == [2] * 49                 # doubled after the 429
    assert pauses[50] < 2 and min(pauses) >= 1                         # back towards --pause after 50 good ones
    assert len(DL.read_attribution(att)) == 60
    assert (photos / "1.webp").read_bytes() == before["1.webp"]
