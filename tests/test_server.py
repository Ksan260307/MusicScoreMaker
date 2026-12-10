"""Web UI server: API, security guards, jobs and the ``msm serve`` command (no network, no Claude API)."""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from msm.analysis.pipeline import AnalysisError, analyze  # noqa: E402
from msm.server import ServerSettings, create_app  # noqa: E402
from msm.server.app import coerce_analysis_options, safe_filename  # noqa: E402
from msm.server.jobs import MARKER, JobManager  # noqa: E402
from tests.test_arrange import FakeGenerator, piano_arrangement  # noqa: E402
from tests.test_pipeline import SCENARIOS, song_to_midi  # noqa: E402

H = {"X-MSM-Client": "1"}


@pytest.fixture
def midi(make_song, tmp_path) -> Path:
    return song_to_midi(make_song(**SCENARIOS["pop"]), tmp_path / "pop.mid")


@pytest.fixture
def generators():
    return []


def make_client(tmp_path, generators=None, replies=None, **kw) -> TestClient:
    def factory(opts):
        gen = FakeGenerator(*(replies or [piano_arrangement()]))
        if generators is not None:
            generators.append((opts, gen))
        return gen

    settings = ServerSettings(data_dir=tmp_path / "data", inline_jobs=True, generator_factory=factory, **kw)
    return TestClient(create_app(settings))


@pytest.fixture
def client(tmp_path, generators):
    with make_client(tmp_path, generators) as c:
        yield c


def upload(c, path: Path, name: str | None = None, options: dict | None = None):
    data = {"options": json.dumps(options)} if options is not None else {}
    return c.post("/api/jobs", files={"file": (name or path.name, path.read_bytes(), "application/octet-stream")},
                  data=data, headers=H)


@pytest.fixture
def analysed(client, midi):
    r = upload(client, midi)
    assert r.status_code == 200, r.text
    job = client.get(f"/api/jobs/{r.json()['id']}").json()
    assert job["status"] == "done", job
    return job


def build(c, job, **body):
    body.setdefault("parts", [p for p in job["parts"] if p["enabled"]])
    return c.post(f"/api/jobs/{job['id']}/scores", json=body, headers=H)


# ----------------------------------------------------------------------------- page + security
def test_index_page_with_preview(client):
    r = client.get("/")
    assert r.status_code == 200
    assert 'lang="ja"' in r.text
    # assets carry a content hash so an updated UI is never served from a stale cache
    assert re.search(r'src="/static/app\.js\?v=[0-9a-f]{12}"', r.text)
    # the MIDI player is loaded before the app that uses it
    player = re.search(r'src="/static/player\.js\?v=[0-9a-f]{12}"', r.text)
    assert player and player.start() < r.text.index('src="/static/app.js')
    editor = re.search(r'src="/static/editor\.js\?v=[0-9a-f]{12}"', r.text)  # the score editor, too
    assert editor and editor.start() < r.text.index('src="/static/app.js')
    assert re.search(r'href="/static/style\.css\?v=[0-9a-f]{12}"', r.text)
    assert "opensheetmusicdisplay@3.0.0" in r.text and 'integrity="sha256-' in r.text
    csp = r.headers["content-security-policy"]
    assert "script-src 'self' https://cdn.jsdelivr.net https://www.youtube.com;" in csp and "frame-ancestors 'none'" in csp
    assert "frame-src https://www.youtube-nocookie.com;" in csp  # only YouTube's privacy-enhanced player
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "no-referrer"


def test_index_page_without_preview(tmp_path):
    with make_client(tmp_path, osmd_url="") as c:
        r = c.get("/")
        assert "opensheetmusicdisplay" not in r.text and "<!--OSMD-->" not in r.text
        assert "script-src 'self' https://www.youtube.com;" in r.headers["content-security-policy"]
        assert c.get("/api/info").json()["preview"] is False


def test_index_page_without_youtube(tmp_path):
    with make_client(tmp_path, youtube=False) as c:
        csp = c.get("/").headers["content-security-policy"]
        assert "youtube" not in csp and "frame-src 'none';" in csp
        assert c.get("/api/info").json()["capture"] == {"max_seconds": 900, "youtube": False, "youtube_api": None,
                                                        "youtube_embed": None}


def test_static_assets(client):
    for name in ("app.js", "style.css", "index.html", "player.js", "editor.js"):
        assert client.get(f"/static/{name}").status_code == 200
    assert "javascript" in client.get("/static/player.js").headers["content-type"]
    assert "javascript" in client.get("/static/editor.js").headers["content-type"]
    assert client.get("/static/../app.py").status_code == 404
    assert client.get("/docs").status_code == 404 and client.get("/openapi.json").status_code == 404


def test_print_view(client):
    """Printing lays the score out on paper pages in #print-area, the only thing a printout shows."""
    html = client.get("/").text
    assert 'id="btn-print"' in html and 'id="print-area"' in html
    body = html[html.index("<body"):]
    assert body.index('id="print-area"') < body.index('<dialog id="dialog"')  # a direct child of <body>
    app = client.get("/static/app.js").text
    for fn in ("function printScore", "function layoutPrint", "function endPrint", "pageFormat: paper.value"):
        assert fn in app
    assert '"afterprint"' in app
    css = client.get("/static/style.css").text
    assert "@media print" in css and "body.printing-score > *:not(#print-area)" in css


def test_state_changes_require_client_header(client, analysed):
    jid = analysed["id"]
    assert client.post("/api/jobs").status_code == 403
    assert client.post(f"/api/jobs/{jid}/scores", json={"parts": []}).status_code == 403
    assert client.delete(f"/api/jobs/{jid}").status_code == 403
    assert client.post(f"/api/jobs/{jid}/arrange", json={}).status_code == 403
    assert client.post(f"/api/jobs/{jid}/arrange", json={}, headers={"X-MSM-Client": "0"}).status_code == 403
    assert client.get(f"/api/jobs/{jid}").status_code == 200  # reads need no header
    assert client.get(f"/api/jobs/{jid}").json()["status"] == "done"


def test_foreign_host_rejected(client):
    assert client.get("/api/info", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/", headers={"Host": "attacker.test:8000"}).status_code == 400
    for host in ("127.0.0.1:8000", "localhost:8000", "[::1]:8000"):
        assert client.get("/api/info", headers={"Host": host}).status_code == 200, host


def test_extra_allowed_host(tmp_path):
    with make_client(tmp_path, allowed_hosts=["127.0.0.1", "studio.lan"]) as c:
        assert c.get("/api/info", headers={"Host": "studio.lan:8000"}).status_code == 200
        assert c.get("/api/info", headers={"Host": "localhost:8000"}).status_code == 400


def test_info(client, monkeypatch):
    secret = "sk-ant-test-0123456789-never-shown"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    r = client.get("/api/info")
    assert secret not in r.text
    d = r.json()
    assert d["claude"]["api_key_env"] is True and d["claude"]["model"] == "claude-opus-5-5"
    assert "high" in d["claude"]["efforts"]
    guitar = next(i for i in d["instruments"] if i["id"] == "guitar")
    assert guitar["fretted"] and guitar["tunings"][0]["label"] == "E A D G B E"
    assert guitar["notation_labels"]["staff_tab"] == "五線譜＋TAB譜"
    assert set(d["difficulty"]) == {"1", "2", "3", "4", "5"}
    assert set(d["demucs"]) == {"installed", "weights_cached"}
    assert d["separation"] == ["auto", "demucs", "builtin", "none"]
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert client.get("/api/info").json()["claude"]["api_key_env"] is False


# ----------------------------------------------------------------------------- analysis jobs
def test_upload_midi_analysis(client, analysed, tmp_path):
    a = analysed["analysis"]
    assert analysed["title"] == "pop" and analysed["kind"] == "analysis"
    assert a["key"]["japanese"] == "ハ長調" and a["time_signature"] == "4/4" and a["tempo"] == 100.0
    assert a["measures"] == 8 and len(a["chords"]) == 8
    assert a["confidence"] == {"tempo": 1.0, "time_signature": 1.0, "key": 1.0}  # a MIDI file says them
    assert [c[1] for c in a["chords"][0]] == ["C"] and [c[1] for c in a["chords"][1]] == ["Am"]
    kinds = {t["name"]: t["kind"] for t in a["tracks"]}
    assert kinds == {"Melody": "melody", "Bass": "bass", "Piano": "harmony", "Drums": "drums"}
    assert {s["name"]: s["kind"] for s in analysed["sources"]} == {**kinds, "chords": "chords"}
    assert any(p["source"] == "chords" and p["notation"] == "chords" for p in analysed["parts"])
    assert any(p["enabled"] for p in analysed["parts"])
    assert all({"instrument_name", "notation_label", "reason"} <= set(p) for p in analysed["parts"])
    # the upload lives in the job's own folder
    job_dir = tmp_path / "data" / analysed["id"]
    assert (job_dir / "pop.mid").exists() and (job_dir / MARKER).exists()
    assert "path" not in json.dumps(a["source"]) and str(tmp_path) not in json.dumps(analysed)


def test_uploaded_name_is_sanitised(client, midi, tmp_path):
    r = upload(client, midi, name="../../evil:name.mid")
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    assert (tmp_path / "data" / jid / "evil_name.mid").exists()
    assert not (tmp_path / "evil_name.mid").exists() and not (tmp_path / "data" / "evil_name.mid").exists()


def test_analysis_json_download_and_reopen(client, analysed):
    r = client.get(f"/api/jobs/{analysed['id']}/analysis.json")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    assert r.json()["format"] == "msm-analysis/1"
    r2 = client.post("/api/jobs", files={"file": ("pop.analysis.json", r.content, "application/json")}, headers=H)
    assert r2.status_code == 200 and r2.json()["status"] == "done"
    job = client.get(f"/api/jobs/{r2.json()['id']}").json()
    assert job["analysis"]["measures"] == 8 and job["title"] == "pop"


@pytest.mark.parametrize("payload,needle", [
    (b"not json", "JSON として読めませんでした"),
    (b'{"format": "something/1"}', "msm-analysis/1"),
    (b'[1, 2]', "msm-analysis/1"),
    (b'{"format": "msm-analysis/1", "tracks": 5}', "解析結果 JSON を読み込めませんでした"),
])
def test_bad_json_upload(client, payload, needle):
    r = client.post("/api/jobs", files={"file": ("x.json", payload, "application/json")}, headers=H)
    assert r.status_code == 400 and needle in r.json()["detail"]


@pytest.mark.parametrize("payload,needle", [
    ({"format": "msm-arrangement/1", "parts": []}, "楽譜にできるパートがありません"),
    ({"format": "msm-arrangement/1", "meta": "oops"}, "編曲 JSON を読み込めませんでした"),
    ({"format": "msm-arrangement/2"}, "JSON ではありません"),
])
def test_bad_arrangement_upload(client, payload, needle):
    body = json.dumps(payload).encode()
    r = client.post("/api/jobs", files={"file": ("x.json", body, "application/json")}, headers=H)
    assert r.status_code == 400 and needle in r.json()["detail"], r.json()
    assert client.get("/api/jobs").json() == []


def test_hand_edited_arrangement_meta(client):
    d = {"format": "msm-arrangement/1", **piano_arrangement(),
         "meta": {"request": {"instruments": "piano", "difficulty": "hard"}, "usage": [1], "attempts": "x",
                  "source": "nope", "model": 5}}
    r = client.post("/api/jobs", files={"file": ("a.json", json.dumps(d).encode(), "application/json")}, headers=H)
    assert r.status_code == 200, r.text
    job = client.get(f"/api/jobs/{r.json()['id']}").json()
    assert job["title"] == "a（ピアノソロ）"
    assert job["arrangement"]["request"] == {"instruction": "", "style": "", "instruments": [], "difficulty": None,
                                             "max_measures": None}
    assert job["arrangement"]["usage"] == {} and job["arrangement"]["attempts"] is None
    assert job["arrangement"]["model"] == "5"
    assert build(client, job).status_code == 200


def test_upload_validation(client, tmp_path):
    def post(**kw):
        return client.post("/api/jobs", headers=H, **kw)

    assert "どちらか一方" in post().json()["detail"]
    assert "どちらか一方" in post(files={"file": ("a.mid", b"x", "audio/midi")},
                                 data={"url": "https://example.com/a"}).json()["detail"]
    r = post(files={"file": ("a.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400 and ".exe" in r.json()["detail"]
    r = post(files={"file": ("noext", b"abc", "application/octet-stream")})
    assert r.status_code == 400 and "拡張子なし" in r.json()["detail"]
    r = post(files={"file": ("a.wav", b"", "audio/wav")})
    assert r.status_code == 400 and "空" in r.json()["detail"]
    for opts, needle in [("{bad", "形式が不正"), ("[1]", "形式が不正"), ('{"rm": 1}', "未対応の解析オプション"),
                         ('{"separation": "magic"}', "音源分離の方式"), ('{"bpm": "fast"}', "数値"),
                         ('{"bpm": 999}', "20〜400"), ('{"time_signature": "x/y"}', "拍子"),
                         ('{"key": 5}', "key の指定が不正")]:
        r = post(files={"file": ("a.mid", b"MThd", "audio/midi")}, data={"options": opts})
        assert r.status_code == 400 and needle in r.json()["detail"], (opts, r.json())
    assert client.get("/api/jobs").json() == []  # nothing was started


def test_upload_size_limit(tmp_path):
    with make_client(tmp_path, max_upload_mb=1) as c:
        big = b"\0" * (1024 * 1024 + 10)
        r = c.post("/api/jobs", files={"file": ("big.wav", big, "audio/wav")}, headers=H)
        assert r.status_code == 413 and "1 MB" in r.json()["detail"]
        assert c.get("/api/jobs").json() == []
        assert not [d for d in (tmp_path / "data").iterdir() if d.is_dir()]


@pytest.mark.parametrize("url,needle", [
    ("http://127.0.0.1/a.mp3", "プライベート"),
    ("http://192.168.1.10/a.mp3", "プライベート"),
    ("ftp://example.com/a.mp3", ""),
    ("file:///etc/passwd", ""),
])
def test_url_validation(client, url, needle):
    r = client.post("/api/jobs", data={"url": url}, headers=H)
    assert r.status_code == 400 and needle in r.json()["detail"]


def test_url_job_and_options_passed_to_analyze(tmp_path, midi):
    calls = []
    result = analyze(midi)

    def fake_analyze(source, opts, progress, work_dir=None):
        calls.append((source, opts, Path(work_dir)))
        progress("ダウンロード中", 0.3)
        result.source = {"type": "url", "title": "My Song", "url": source}
        return result

    with make_client(tmp_path, analyze_fn=fake_analyze) as c:
        r = c.post("/api/jobs", data={"url": "https://example.com/watch?v=1",
                                      "options": json.dumps({"bpm": "96", "drums": False, "key": "",
                                                             "separation": "builtin", "offset": "1.5"})},
                   headers=H)
        assert r.status_code == 200, r.text
        job = c.get(f"/api/jobs/{r.json()['id']}").json()
    source, opts, work_dir = calls[0]
    assert source == "https://example.com/watch?v=1"
    assert opts.bpm == 96.0 and opts.drums is False and opts.key is None and opts.separation == "builtin"
    assert opts.offset == 1.5
    assert work_dir == (tmp_path / "data" / job["id"]).resolve()
    assert job["status"] == "done" and job["title"] == "My Song"
    assert job["analysis"]["source"] == {"type": "url", "title": "My Song", "url": "https://example.com/watch?v=1"}


def test_analysis_errors_are_reported(tmp_path, midi):
    def expected(source, opts, progress, work_dir=None):
        raise AnalysisError("この音源は解析できません")

    def unexpected(source, opts, progress, work_dir=None):
        raise RuntimeError("boom")

    for fn, needle in [(expected, "この音源は解析できません"), (unexpected, "予期しないエラー")]:
        with make_client(tmp_path / fn.__name__, analyze_fn=fn) as c:
            jid = upload(c, midi).json()["id"]
            job = c.get(f"/api/jobs/{jid}").json()
            assert job["status"] == "error" and needle in job["error"] and "analysis" not in job
            assert c.post(f"/api/jobs/{jid}/scores", json={"parts": []}, headers=H).status_code == 409
            assert c.get(f"/api/jobs/{jid}/analysis.json").status_code == 409


# ----------------------------------------------------------------------------- playback capture
CAPTURED = b"\x1aE\xdf\xa3 recorded in the browser"


def capture_upload(c, name="capture.webm", data=CAPTURED, **fields):
    return c.post("/api/jobs", files={"file": (name, data, "audio/webm")}, data={"origin": "capture", **fields},
                  headers=H)


def job_files(tmp_path, jid) -> set[str]:
    return {p.name for p in (tmp_path / "data" / jid).iterdir()}


def test_capture_info(client):
    assert client.get("/api/info").json()["capture"] == {
        "max_seconds": 900, "youtube": True, "youtube_api": "https://www.youtube.com/iframe_api",
        "youtube_embed": "https://www.youtube-nocookie.com"}


def test_playback_capture(tmp_path, midi):
    seen = []
    result = analyze(midi)

    def fake_analyze(source, opts, progress, work_dir=None):
        p = Path(source)
        seen.append((p.name, p.read_bytes(), opts.separation, opts.trim_silence))
        progress("解析中", 0.5)
        return result

    with make_client(tmp_path, analyze_fn=fake_analyze) as c:
        r = capture_upload(c, title="  My\tSong\x00  ", youtube_id="abcDEF12345",
                           options=json.dumps({"separation": "builtin"}))
        assert r.status_code == 200, r.text
        jid = r.json()["id"]
        job = c.get(f"/api/jobs/{jid}").json()
        assert seen == [("capture.webm", CAPTURED, "builtin", True)]  # silence around the song is trimmed
        assert job["status"] == "done" and job["title"] == "My Song"
        assert job["analysis"]["source"] == {"type": "capture", "name": "My Song", "title": "My Song",
                                             "url": "https://www.youtube.com/watch?v=abcDEF12345"}
        # the recording is only kept while it is analysed
        assert job_files(tmp_path, jid) == {MARKER}
        saved = c.get(f"/api/jobs/{jid}/analysis.json").json()
        assert saved["source"]["type"] == "capture"
        assert build(c, job).status_code == 200

        # another tab (no YouTube video, no title)
        r = capture_upload(c, name="capture.m4a")
        job = c.get(f"/api/jobs/{r.json()['id']}").json()
        assert job["title"] == "再生中の音"
        assert job["analysis"]["source"] == {"type": "capture", "name": "再生中の音"}


def test_capture_is_deleted_when_analysis_fails(tmp_path):
    def broken(source, opts, progress, work_dir=None):
        assert Path(source).exists()
        raise AnalysisError("音が短すぎます")

    with make_client(tmp_path, analyze_fn=broken) as c:
        jid = capture_upload(c).json()["id"]
        job = c.get(f"/api/jobs/{jid}").json()
        assert job["status"] == "error" and "音が短すぎます" in job["error"]
        assert job_files(tmp_path, jid) == {MARKER}


@pytest.mark.parametrize("fields, needle", [
    ({"origin": "stream"}, "origin"),
    ({"name": "capture.mp3"}, "形式に対応していません"),
    ({"name": "capture"}, "（拡張子なし）"),
    ({"youtube_id": "../../etc/x"}, "動画 ID"),
    ({"youtube_id": "abcDEF1234"}, "動画 ID"),
])
def test_capture_validation(client, tmp_path, fields, needle):
    r = capture_upload(client, **fields)
    assert r.status_code == 400 and needle in r.json()["detail"], r.text
    assert not list((tmp_path / "data").glob("*/capture*"))


def test_capture_needs_a_recording(client):
    r = client.post("/api/jobs", data={"origin": "capture", "url": "https://example.com/a"}, headers=H)
    assert r.status_code == 400 and "取り込んだ音声がありません" in r.json()["detail"]
    r = client.post("/api/jobs", files={"file": ("capture.webm", CAPTURED, "audio/webm")},
                    data={"origin": "capture", "url": "https://example.com/a"}, headers=H)
    assert r.status_code == 400 and "どちらか一方" in r.json()["detail"]


def test_capture_size_limit(tmp_path):
    with make_client(tmp_path, max_upload_mb=1) as c:
        r = capture_upload(c, data=b"\0" * (1024 * 1024 + 1))
        assert r.status_code == 413
        assert c.get("/api/jobs").json() == []


def test_run_cleanup_always_runs(tmp_path):
    m = JobManager(tmp_path / "jobs", inline=True)
    log = []
    cancelled = m.new_job("analysis", "a")
    m.cancel(cancelled.id)
    m.run(cancelled, lambda j: log.append("work"), cleanup=lambda: log.append("cleanup a"))
    failing = m.new_job("analysis", "b")
    m.run(failing, lambda j: (_ for _ in ()).throw(ValueError("bad")), (ValueError,), cleanup=lambda: log.append("cleanup b"))
    ok = m.new_job("analysis", "c")
    m.run(ok, lambda j: log.append("work c"), cleanup=lambda: log.append("cleanup c"))
    assert log == ["cleanup a", "cleanup b", "work c", "cleanup c"]
    assert (cancelled.status, failing.status, ok.status) == ("cancelled", "error", "done")


def test_unknown_job(client):
    assert client.get("/api/jobs/0123456789ab").status_code == 404
    assert "ジョブが見つかりません" in client.get("/api/jobs/nope").json()["detail"]
    assert client.delete("/api/jobs/0123456789ab", headers=H).status_code == 404
    assert client.post("/api/jobs/0123456789ab/cancel", headers=H).status_code == 404


def test_delete_job(client, analysed, tmp_path):
    jid = analysed["id"]
    assert (tmp_path / "data" / jid).is_dir()
    assert client.delete(f"/api/jobs/{jid}", headers=H).json() == {"deleted": jid}
    assert not (tmp_path / "data" / jid).exists()
    assert client.get(f"/api/jobs/{jid}").status_code == 404
    assert client.get("/api/jobs").json() == []


# ----------------------------------------------------------------------------- scores
def test_build_score_and_downloads(client, analysed):
    r = build(client, analysed, title="テスト曲", composer="作曲者", difficulty=2)
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["title"] == "テスト曲" and s["measures"] == 8 and s["key"] == "ハ長調" and s["time_signature"] == "4/4"
    assert s["musicxml"].startswith("<?xml") and "<work-title>テスト曲</work-title>" in s["musicxml"]
    assert all(p["difficulty"] == 2 for p in s["parts"])
    files = {}
    for fmt, url in s["downloads"].items():
        d = client.get(url)
        assert d.status_code == 200, fmt
        files[fmt] = d
    assert files["mxl"].content[:2] == b"PK"
    assert "score.musicxml" in zipfile.ZipFile(io.BytesIO(files["mxl"].content)).namelist()
    assert files["mid"].content[:4] == b"MThd"
    assert files["json"].json()["title"] == "テスト曲"
    assert files["musicxml"].content.decode("utf-8") == s["musicxml"]
    assert "filename*=utf-8''%e3%83%86" in files["musicxml"].headers["content-disposition"].lower()


def test_build_score_options(client, analysed):
    chart = {"source": "chords", "instrument": "guitar", "notation": "chords", "difficulty": 1}
    r = build(client, analysed, parts=[chart], auto_capo=True, transpose=2, chord_diagrams=True)
    assert r.status_code == 200, r.text
    assert "<harmony" in r.json()["musicxml"] and "<frame>" in r.json()["musicxml"]
    tab = {"source": "Piano", "instrument": "guitar", "notation": "tab", "octave_shift": -12}
    r = build(client, analysed, parts=[{**chart, "id": "same"}, {**tab, "id": "same"}], arranger="Claude")
    assert r.status_code == 200, r.text
    assert [p["id"] for p in r.json()["parts"]] == ["same", "same_2"]
    assert '<creator type="arranger">Claude</creator>' in r.json()["musicxml"]


@pytest.mark.parametrize("part,needle", [
    ({"source": "Melody", "instrument": "piano", "notation": "tab"}, "記譜法"),
    ({"source": "Melody", "instrument": "theremin", "notation": "staff"}, "theremin"),
    ({"source": "Nope", "instrument": "piano", "notation": "staff"}, "Nope"),
    ({"source": "Melody", "instrument": "guitar", "notation": "tab", "tuning": "weird"}, "weird"),
])
def test_build_score_errors(client, analysed, part, needle):
    r = build(client, analysed, parts=[part])
    assert r.status_code == 400 and needle in r.json()["detail"], r.json()


def test_build_solo_guitar_score(client, analysed):
    solo = [p for p in analysed["parts"] if p["notation"] == "solo"]
    assert len(solo) == 1 and not solo[0]["enabled"] and solo[0]["instrument"] == "guitar"
    assert solo[0]["notation_label"].startswith("ソロギター")
    part = {**solo[0], "enabled": True}
    r = build(client, analysed, parts=[part], difficulty=3)
    assert r.status_code == 200, r.text
    s = r.json()
    assert [(p["notation"], p["difficulty"]) for p in s["parts"]] == [("solo", 3)]
    assert "<staves>2</staves>" in s["musicxml"] and "<stem>down</stem>" in s["musicxml"]
    assert client.get(s["downloads"]["mid"]).content[:4] == b"MThd"
    for lower in (None, ""):  # chord roots instead of a bass track
        r = build(client, analysed, parts=[{**part, "lower_source": lower or None}])
        assert r.status_code == 200, r.text
    r = build(client, analysed, parts=[{**part, "lower_source": "Nope"}])
    assert r.status_code == 400 and "Nope" in r.json()["detail"]
    r = build(client, analysed, parts=[{**part, "notation": "staff_tab"}])
    assert r.status_code == 400 and "lower_source" in r.json()["detail"]


def test_build_score_validation(client, analysed):
    assert build(client, analysed, parts=[{"source": "Melody"}]).status_code == 422
    assert build(client, analysed, title="x" * 201).status_code == 422
    r = build(client, analysed, transpose=30)
    assert r.status_code == 400 and "移調" in r.json()["detail"]


def test_score_download_errors(client, analysed):
    sid = build(client, analysed).json()["id"]
    base = f"/api/jobs/{analysed['id']}/scores"
    assert client.get(f"{base}/{sid}/pdf").status_code == 404
    assert client.get(f"{base}/nope/musicxml").status_code == 404
    assert client.get(f"{base}/{sid}/musicxml").status_code == 200


# ----------------------------------------------------------------------------- score edits
def edit(c, job, sid, ops, headers=H):
    return c.post(f"/api/jobs/{job['id']}/scores/{sid}/edit", json={"ops": ops}, headers=headers)


def test_edit_score(client, analysed):
    s = build(client, analysed).json()
    assert s["base"] == s["id"] and s["edits"] == 0
    model = s["editor"]
    assert model["ticks_per_bar"] == 48 and model["measure_count"] == 8 and model["parts"]
    part = next(p for p in model["parts"] if p["voices"] and not p["percussion"] and p["voices"][0]["events"])
    tick, _, pitches = part["voices"][0]["events"][0][:3]
    ops = [{"op": "update_note", "part": part["id"], "tick": tick, "pitch": pitches[0], "to_pitch": pitches[0] + 1},
           {"op": "set_meta", "title": "編集した曲", "tempo": 90}]
    r = edit(client, analysed, s["id"], ops)
    assert r.status_code == 200, r.text
    e = r.json()
    assert e["base"] == s["id"] and e["id"] != s["id"] and e["edits"] == 2
    assert e["title"] == "編集した曲" and e["tempo"] == 90 and "<work-title>編集した曲</work-title>" in e["musicxml"]
    got = next(p for p in e["editor"]["parts"] if p["id"] == part["id"])["voices"][0]["events"][0]
    assert got[2][0] == pitches[0] + 1
    js = client.get(e["downloads"]["json"]).json()
    assert js["edits"] == ops and js["title"] == "編集した曲"
    assert client.get(e["downloads"]["mid"]).content[:4] == b"MThd"
    # one more edit replaces the edited version; undo = a shorter list; the built score is unchanged
    e2 = edit(client, analysed, s["id"], ops + [{"op": "set_meta", "title": "三つ目"}]).json()
    assert e2["edits"] == 3 and e2["title"] == "三つ目"
    assert client.get(e["downloads"]["json"]).status_code == 404  # the previous edited version is gone
    e3 = edit(client, analysed, s["id"], ops[:1]).json()
    assert e3["edits"] == 1 and e3["title"] == s["title"]
    e0 = edit(client, analysed, s["id"], []).json()
    assert e0["id"] == s["id"] and e0["edits"] == 0
    assert client.get(s["downloads"]["json"]).json().get("edits") is None


def test_edit_errors(client, analysed):
    s = build(client, analysed).json()
    r = edit(client, analysed, s["id"], [{"op": "set_meta", "title": "x"}, {"op": "set_chord", "tick": 0, "symbol": "Hm"}])
    assert r.status_code == 400 and r.json()["detail"].startswith("2 番目の編集") and "Hm" in r.json()["detail"]
    assert edit(client, analysed, "nope", []).status_code == 404
    e = edit(client, analysed, s["id"], [{"op": "set_meta", "title": "x"}]).json()
    assert edit(client, analysed, e["id"], []).status_code == 404  # edits always start from the built score
    assert edit(client, analysed, s["id"], [{"op": "set_meta"}] * 5001).status_code == 422
    assert edit(client, analysed, s["id"], [], headers={}).status_code == 403  # state-changing: needs the header


def test_edited_versions_are_replaced(tmp_path):
    jobs = JobManager(tmp_path, inline=True, max_scores=4)
    job = jobs.new_job("analysis", "x")
    base = jobs.store_score(job, object())
    first = jobs.store_score(job, object(), base=base)
    (job.dir / f"score-{first}.mid").write_bytes(b"x")
    second = jobs.store_score(job, object(), base=base)
    assert list(job.scores) == [base, second] and job.edited == {base: second}
    assert second.startswith(base + "-") and not (job.dir / f"score-{first}.mid").exists()
    for _ in range(4):
        jobs.store_score(job, object())
    assert base not in job.scores and job.edited == {}


def test_old_scores_are_dropped(tmp_path):
    jobs = JobManager(tmp_path, inline=True, max_scores=2)
    job = jobs.new_job("analysis", "x")
    sids = [jobs.store_score(job, object()) for _ in range(2)]
    (job.dir / f"score-{sids[0]}.mid").write_bytes(b"x")
    (job.dir / f"score-{sids[1]}.mid").write_bytes(b"x")
    sids.append(jobs.store_score(job, object()))
    assert list(job.scores) == sids[1:]
    assert not (job.dir / f"score-{sids[0]}.mid").exists() and (job.dir / f"score-{sids[1]}.mid").exists()


# ----------------------------------------------------------------------------- Claude arrangement
def test_arrange_prompt_makes_no_call(client, analysed, generators):
    r = client.post(f"/api/jobs/{analysed['id']}/arrange/prompt",
                    json={"instruction": "ピアノソロに", "instruments": ["piano"], "difficulty": 2}, headers=H)
    assert r.status_code == 200, r.text
    p = r.json()
    assert "ピアノソロに" in p["user"] and "| id | 楽器 |" in p["system"]
    assert generators == []


def test_arrange_flow(client, analysed, generators):
    r = client.post(f"/api/jobs/{analysed['id']}/arrange",
                    json={"instruction": "ピアノソロに", "instruments": ["piano"], "difficulty": 2, "effort": "medium",
                          "max_repairs": 0}, headers=H)
    assert r.status_code == 200, r.text
    assert r.json()["kind"] == "arrangement" and r.json()["parent"] == analysed["id"]
    (opts, gen), = generators
    assert opts.effort == "medium" and opts.max_repairs == 0 and opts.model == "claude-opus-5-5"
    assert "ピアノソロに" in json.dumps(gen.calls[0]["messages"], ensure_ascii=False)
    job = client.get(f"/api/jobs/{r.json()['id']}").json()
    assert job["status"] == "done" and job["title"] == "pop（ピアノソロ）"
    arr = job["arrangement"]
    assert arr["title"] == "ピアノソロ" and arr["model"] == "fake-model" and arr["attempts"] == 1
    assert arr["usage"]["output_tokens"] == 50 and arr["request"]["difficulty"] == 2
    (part,) = job["parts"]
    assert part["instrument"] == "piano" and part["notation"] == "grand" and part["as_written"]
    assert part["lower_source"] and part["difficulty"] == 2
    s = build(client, job, arranger="Claude")
    assert s.status_code == 200, s.text
    assert s.json()["parts"][0]["notation"] == "grand"
    d = client.get(f"/api/jobs/{job['id']}/arrangement.json")
    assert d.status_code == 200 and d.json()["format"] == "msm-arrangement/1"
    assert client.get(f"/api/jobs/{analysed['id']}/arrangement.json").status_code == 404

    # a saved arrangement opens again without Claude
    r2 = client.post("/api/jobs", files={"file": ("x.arrangement.json", d.content, "application/json")}, headers=H)
    assert r2.status_code == 200, r2.text
    job2 = client.get(f"/api/jobs/{r2.json()['id']}").json()
    assert job2["kind"] == "arrangement" and job2["arrangement"]["title"] == "ピアノソロ"
    assert job2["parts"][0]["lower_source"] and len(generators) == 1
    assert build(client, job2).status_code == 200


def test_arrange_failure_is_reported(tmp_path, midi):
    with make_client(tmp_path, replies=["これは JSON ではありません", "まだ違います"]) as c:
        jid = upload(c, midi).json()["id"]
        r = c.post(f"/api/jobs/{jid}/arrange", json={"max_repairs": 1}, headers=H)
        job = c.get(f"/api/jobs/{r.json()['id']}").json()
    assert job["status"] == "error" and job["error"] and "予期しない" not in job["error"]
    assert "parts" not in job


@pytest.mark.parametrize("body,status,needle", [
    ({"difficulty": 9}, 400, "難易度"),
    ({"instruments": ["theremin"]}, 400, "theremin"),
    ({"effort": "turbo"}, 400, "effort"),
    ({"max_repairs": 9}, 400, "修正"),
    ({"max_measures": 0}, 400, "小節数"),
    ({"instruction": "あ" * 2001}, 422, ""),
    ({"style": "x" * 201}, 422, ""),
])
def test_arrange_validation(client, analysed, generators, body, status, needle):
    for path in ("arrange", "arrange/prompt"):
        r = client.post(f"/api/jobs/{analysed['id']}/{path}", json=body, headers=H)
        assert r.status_code == status and needle in json.dumps(r.json(), ensure_ascii=False), r.json()
    assert generators == [] and len(client.get("/api/jobs").json()) == 1


# ----------------------------------------------------------------------------- job manager
def test_job_cancel_in_background(tmp_path):
    jobs = JobManager(tmp_path, workers=1)
    started, release = threading.Event(), threading.Event()

    def work(job):
        report = jobs.progress_fn(job)
        report("開始", 0.1)
        started.set()
        release.wait(5)
        report("続き", 0.5)  # raises JobCancelled
        job.message = "ここには来ない"

    job = jobs.run(jobs.new_job("analysis", "x"), work)
    queued = jobs.run(jobs.new_job("analysis", "y"), work)
    assert started.wait(5)
    assert job.status == "running" and job.progress == pytest.approx(0.1)
    jobs.cancel(queued.id)
    assert queued.status == "cancelled"  # never started
    jobs.cancel(job.id)
    release.set()
    for _ in range(100):
        if job.status != "running":
            break
        time.sleep(0.05)
    assert job.status == "cancelled" and job.message == "中止しました" and job.finished
    jobs.shutdown()


def test_job_eviction_and_folders(tmp_path):
    jobs = JobManager(tmp_path, inline=True, max_jobs=2)
    a = jobs.finish(jobs.new_job("analysis", "a"))
    time.sleep(0.01)
    b = jobs.finish(jobs.new_job("analysis", "b"))
    time.sleep(0.01)
    c = jobs.new_job("analysis", "c")
    assert [j.id for j in jobs.list()] == [c.id, b.id]
    assert not a.dir.exists() and b.dir.exists()
    assert jobs.get(a.id) is None


def make_old(d: Path, hours: float = 7.0) -> None:
    old = time.time() - hours * 3600
    for f in [*d.iterdir(), d]:
        os.utime(f, (old, old))


def test_cleanup_only_touches_own_folders(tmp_path):
    jobs = JobManager(tmp_path, inline=True)
    live = jobs.new_job("analysis", "live")
    make_old(live.dir)
    stale = tmp_path / "0123456789ab"
    stale.mkdir()
    (stale / MARKER).touch()
    (stale / "song.mp3").write_bytes(b"x")
    make_old(stale)
    recent = tmp_path / "0123456789cd"  # another running server's job: recently used
    recent.mkdir()
    (recent / MARKER).touch()
    (recent / "song.mp3").write_bytes(b"x")
    os.utime(recent / MARKER, (time.time() - 9 * 3600,) * 2)  # old marker, fresh content
    foreign = tmp_path / "abcdefabcdef"  # looks like a job id but has no marker
    foreign.mkdir()
    other = tmp_path / "my-files"
    other.mkdir()
    (other / MARKER).touch()
    make_old(other)
    assert jobs.cleanup_stale() == 1
    assert not stale.exists() and recent.exists() and foreign.exists() and other.exists() and live.dir.exists()
    assert jobs.cleanup_stale(min_age_hours=0) == 1 and not recent.exists()
    jobs._remove_dir(foreign)
    jobs._remove_dir(tmp_path.parent)
    assert foreign.exists() and tmp_path.exists()


def test_stale_job_folders_removed_at_startup(tmp_path):
    stale = tmp_path / "data" / "0123456789ab"
    stale.mkdir(parents=True)
    (stale / MARKER).touch()
    make_old(stale)
    recent = tmp_path / "data" / "0123456789cd"
    recent.mkdir()
    (recent / MARKER).touch()
    with make_client(tmp_path):
        assert not stale.exists() and recent.exists()


def test_score_download_after_folder_removed(client, analysed, tmp_path):
    import shutil

    s = build(client, analysed).json()
    shutil.rmtree(tmp_path / "data" / analysed["id"])
    r = client.get(s["downloads"]["mid"])
    assert r.status_code == 200 and r.content[:4] == b"MThd"
    assert (tmp_path / "data" / analysed["id"] / MARKER).exists()


# ----------------------------------------------------------------------------- helpers + CLI
@pytest.mark.parametrize("name,expected", [
    ("song.mp3", "song.mp3"),
    ("../../etc/passwd", "passwd"),
    ("C:\\Users\\me\\曲.wav", "曲.wav"),
    ('a<b>:c"d|e?f*.wav', "a_b__c_d_e_f_.wav"),
    ("", "upload"),
    (" . ", "upload"),
    ("x" * 300 + ".flac", "x" * 115 + ".flac"),
])
def test_safe_filename(name, expected):
    assert safe_filename(name) == expected
    assert len(safe_filename(name)) <= 120


def test_coerce_analysis_options():
    assert coerce_analysis_options({"bpm": "120", "offset": 0, "drums": "false", "key": " ", "duration": None,
                                    "separation": "none"}) == {"bpm": 120.0, "offset": 0.0, "drums": False,
                                                               "separation": "none"}
    with pytest.raises(ValueError):
        coerce_analysis_options({"duration": "long"})
    with pytest.raises(ValueError):
        coerce_analysis_options({"key": ["C"]})


def test_cli_serve(monkeypatch, tmp_path, capsys):
    import uvicorn

    from msm.cli import main

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    assert main(["serve", "--port", "8123", "--data-dir", str(tmp_path / "web"), "--no-preview"]) == 0
    app, kw = calls[-1]
    assert kw["host"] == "127.0.0.1" and kw["port"] == 8123
    s = app.state.settings
    assert s.osmd_url == "" and s.data_dir == tmp_path / "web" and "127.0.0.1" in s.allowed_hosts
    assert s.youtube is True
    out = capsys.readouterr()
    assert "http://127.0.0.1:8123/" in out.out and "注意" not in out.err

    assert main(["serve", "--host", "0.0.0.0", "--allow-host", "studio.lan", "--osmd-url",
                 "http://127.0.0.1:9000/osmd.js"]) == 0
    app, kw = calls[-1]
    s = app.state.settings
    assert kw["host"] == "0.0.0.0" and "studio.lan" in s.allowed_hosts
    assert s.osmd_url == "http://127.0.0.1:9000/osmd.js" and s.osmd_integrity is None
    assert "注意" in capsys.readouterr().err

    assert main(["serve", "--no-youtube"]) == 0
    assert calls[-1][0].state.settings.youtube is False

    assert main(["serve", "--port", "0"]) == 2
    assert main(["serve", "--workers", "0"]) == 2
