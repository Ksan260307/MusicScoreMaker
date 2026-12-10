"""Claude at the analysis' check points (msm.arrange.review, applied in msm.analysis.pipeline).

Nothing here reaches Claude: a fake generator answers.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from msm.analysis.pipeline import (AnalysisOptions, AnalysisResult, analyze, compute_stats, review_instruments,
                                   review_rhythm)
from msm.arrange import ArrangeError, Generation
from msm.arrange.review import (INSTRUMENTS_SCHEMA, RHYTHM_SCHEMA, ClaudeReviewer, ReviewOptions, chord_bars,
                                drum_pattern, instruments_message, rhythm_message)
from msm.audio.io import Audio, save_audio
from msm.model import DrumHit, NoteEvent, SourceTrack
from tests.test_pipeline import SCENARIOS


class Fake:
    model = "fake-model"

    def __init__(self, *replies, stop: str = "end_turn"):
        self.replies, self.stop, self.calls = list(replies), stop, []

    def generate(self, system, messages, schema, progress=None):
        self.calls.append({"system": system, "text": messages[0]["content"][0]["text"], "schema": schema})
        if progress:
            progress("考えています")
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return Generation(text=r if isinstance(r, str) else json.dumps(r, ensure_ascii=False), stop_reason=self.stop,
                          usage={"input_tokens": 100, "output_tokens": 20})


def inst_reply(*rows, song="", summary="確認しました"):
    return {"song": song, "summary": summary,
            "tracks": [{"track": t, "instrument": i, "confidence": c, "reason": f"{t} の理由"} for t, i, c in rows]}


def rhythm_reply(tempo="keep", ts="keep", confidence="high", song="", reason="理由"):
    return {"song": song, "tempo": tempo, "time_signature": ts, "confidence": confidence, "reason": reason}


def reviewer(*replies, **kw) -> tuple[ClaudeReviewer, Fake]:
    gen = Fake(*replies)
    return ClaudeReviewer(ReviewOptions(backend="off"), generator=gen, **kw), gen


def track(name, kind, pitches, poly=1, derived=False, stem=None, instrument="", info=None, label=""):
    notes = [NoteEvent(i * 0.5, i * 0.5 + 0.45, p + 4 * k, 90) for i, p in enumerate(pitches) for k in range(poly)]
    t = SourceTrack(name, kind, notes=notes, derived=derived, label=label or name, stem=stem or name,
                    instrument=instrument, instrument_info=dict(info or {}))
    t.stats = compute_stats(notes, len(pitches) * 0.5 + 1)
    return t


@pytest.fixture
def band():
    return [track("vocals", "melody", [64, 65, 67, 69], instrument="voice", info={"by": "stem"}, label="ボーカル"),
            track("bass", "bass", [36, 38, 40], instrument="bass", info={"by": "stem"}),
            track("other", "harmony", [52, 55, 57, 53], poly=3, label="その他（伴奏）", instrument="guitar",
                  info={"by": "model", "confidence": 0.5, "probs": {"guitar": 0.5, "keyboard": 0.4}, "notes": 12}),
            SourceTrack("drums", "drums", drum_hits=[DrumHit(i * 0.5, "kick", 100) for i in range(8)])]


# ----------------------------------------------------------------------------- what Claude reads
def test_instruments_message(band):
    msg = instruments_message(band, "My Song.mp3", "demucs", 192.0)
    assert "タイトル（ファイル名・動画のタイトル）: My Song.mp3" in msg and "長さ: 3 分 12 秒" in msg
    assert "Demucs" in msg and "- track: other — その他（伴奏） [伴奏（和音を含む）] 音源: other" in msg
    assert "音色からの推定: guitar 50%、keyboard 40%（12 音から）" in msg
    assert "楽器: ボーカル（分離された vocals のトラック）" in msg
    assert "drums" not in msg.split("# トラック")[1].split("# 依頼")[0]  # the drum track is not asked about
    props = INSTRUMENTS_SCHEMA["properties"]["tracks"]["items"]["properties"]
    assert set(props["instrument"]["enum"]) >= {"keyboard", "guitar", "voice", "bass", "keep"}


def test_rhythm_message(pop_result):
    res = pop_result
    msg = rhythm_message(res.grid, res.rhythm, res.tracks, res.chords, res.key, "pop", fixed=("tempo",))
    assert "テンポ: 100.0 BPM（1 拍 = 4 分音符）  拍子: 4/4" in msg and "調: C major" in msg
    assert "（テンポは利用者が指定したので keep にすること）" in msg
    assert "# コード（小節ごと）" in msg and "1:C | 2:Am | 3:F | 4:G" in msg
    assert set(RHYTHM_SCHEMA["properties"]["time_signature"]["enum"]) == {"keep", "2/4", "3/4", "4/4", "6/8", "12/8"}


def test_drum_pattern_and_chord_bars(pop_result):
    res = pop_result
    rows = drum_pattern(res.grid, res.tracks, bars=2)
    assert len(rows) == 2 and rows[0].startswith("小節 1: K ") and rows[0].count("|") == 3 * 3
    assert "x" in rows[0].split("S ")[1]  # snares are on the grid
    assert drum_pattern(res.grid, [t for t in res.tracks if t.kind != "drums"]) == []
    assert chord_bars(res.grid, res.chords, res.key, bars=2) == ["1:C | 2:Am"]


@pytest.fixture
def pop_result(make_song, tmp_path):
    """The synthetic pop song read from MIDI: 100 BPM, 4/4, C Am F G, drums."""
    from tests.test_pipeline import song_to_midi

    return analyze(str(song_to_midi(make_song(**SCENARIOS["pop"]), tmp_path / "pop.mid")))


# ----------------------------------------------------------------------------- the reviewer
def test_reviewer_asks_and_parses(band):
    rv, gen = reviewer(inst_reply(("other", "keyboard", "high")), rhythm_reply("half"), title="キャプチャした曲")
    said = []
    rv.progress = said.append
    ans = rv.instruments(band, source={"name": "x.wav"}, separation="demucs", duration=60)
    assert ans["tracks"][0]["instrument"] == "keyboard" and ans["summary"] == "確認しました"
    assert "キャプチャした曲" in gen.calls[0]["text"]  # the given title wins over the file name
    assert gen.calls[0]["schema"] is INSTRUMENTS_SCHEMA and "楽器" in said[0]
    assert rv.usage == {"input_tokens": 100, "output_tokens": 20} and rv.model == "fake-model"


@pytest.mark.parametrize("bad, error", [
    (ArrangeError("時間切れ"), "時間切れ"),
    ("not json", "読み取れませんでした"),
    ("[1, 2]", "読み取れませんでした"),
])
def test_reviewer_failures_leave_no_answer(band, bad, error):
    rv, _ = reviewer(bad)
    assert rv.instruments(band) is None and error in rv.error


def test_refusal(band):
    gen = Fake(inst_reply(), stop="refusal")
    rv = ClaudeReviewer(ReviewOptions(backend="off"), generator=gen)
    assert rv.instruments(band) is None and "応じませんでした" in rv.error


def test_unavailable_claude_is_asked_once(band):
    made = []

    def make():
        made.append(1)
        raise ArrangeError("Claude Code が見つかりません")

    rv = ClaudeReviewer(ReviewOptions(backend="off"), make=make)
    assert rv.instruments(band) is None and rv.instruments(band) is None
    assert made == [1] and "見つかりません" in rv.error and rv.unavailable


def test_options_choose_the_steps():
    rv = ClaudeReviewer(ReviewOptions(backend="off", rhythm=False))
    assert rv.wants("instruments") and not rv.wants("rhythm") and not rv.wants("other")
    with pytest.raises(ValueError):
        ReviewOptions(backend="off", effort="huge").validate()


# ----------------------------------------------------------------------------- applying the answers
def test_sure_instrument_answers_are_applied(band):
    rv, _ = reviewer(inst_reply(("other", "keyboard", "high"), ("vocals", "strings", "low"), ("bass", "keep", "high"),
                                ("nope", "guitar", "high"), ("drums", "keyboard", "high"), song="ある曲（バンド編成）"))
    step = review_instruments(rv, band, {"name": "x.wav"}, "demucs", 30.0)
    other, vocals = band[2], band[0]
    assert other.instrument == "keyboard" and other.instrument_info["by"] == "claude"
    assert other.instrument_info["before"]["instrument"] == "guitar" and "probs" in other.instrument_info
    assert vocals.instrument == "voice"  # Claude was not sure: kept
    assert step["state"] == "applied" and step["song"] == "ある曲（バンド編成）"
    assert [(c["track"], c["before"], c["after"], c["applied"]) for c in step["changes"]] == [
        ("other", "ギター", "ピアノ", True), ("vocals", "歌", "弦楽器", False)]


def test_instrument_check_failure_is_recorded(band):
    rv, _ = reviewer(ArrangeError("ログインしていません"))
    step = review_instruments(rv, band, {}, "none", 10.0)
    assert step == {"step": "instruments", "state": "failed", "error": "ログインしていません"}
    assert band[2].instrument == "guitar"


@pytest.mark.parametrize("answer, fixed, tempo, ts, state", [
    (rhythm_reply("half"), (), 50.0, "4/4", "applied"),
    (rhythm_reply("double", "keep"), (), 200.0, "4/4", "applied"),
    (rhythm_reply("keep", "3/4"), (), 100.0, "3/4", "applied"),
    (rhythm_reply("half", confidence="medium"), (), 100.0, "4/4", "unchanged"),  # not sure enough
    (rhythm_reply("half", "3/4"), ("tempo",), 100.0, "3/4", "applied"),  # the user set the tempo
    (rhythm_reply("keep", "4/4"), (), 100.0, "4/4", "unchanged"),
])
def test_rhythm_answers(pop_result, answer, fixed, tempo, ts, state):
    from msm.analysis.features import AudioFeatures
    from msm.analysis.rhythm import RhythmResult

    res = pop_result
    rv, _ = reviewer(answer)
    feats = AudioFeatures(np.zeros(22050 * 4, dtype=np.float32), 22050)
    rr = RhythmResult.__new__(RhythmResult)
    rr.to_dict = lambda: {"tempo_candidates": [], "meter_scores": {}}  # what the reviewer reads of it
    grid, step = review_rhythm(rv, res.grid, rr, res.tracks, res.chords, res.key, {"name": "pop"}, fixed, feats)
    assert step["state"] == state and grid.tempo == pytest.approx(tempo, rel=0.02) and str(grid.time_signature) == ts
    assert step["before"] == {"tempo": 100.0, "time_signature": "4/4"}
    assert step["after"]["time_signature"] == ts


# ----------------------------------------------------------------------------- the whole analysis
@pytest.fixture
def pop_wav(make_song, tmp_path):
    song = make_song(**SCENARIOS["pop"])
    return save_audio(tmp_path / "pop.wav", Audio(song.mix, song.sr))


def test_analysis_with_checkpoints(pop_wav):
    rv, gen = reviewer(inst_reply(("mix", "keyboard", "high"), ("bass_line", "bass", "high")),
                       rhythm_reply("keep", "keep", "high", song=""))
    res = analyze(str(pop_wav), AnalysisOptions(separation="none"), reviewer=rv)
    assert [c["schema"] for c in gen.calls] == [INSTRUMENTS_SCHEMA, RHYTHM_SCHEMA]
    assert "タイトル（ファイル名・動画のタイトル）: pop.wav" in gen.calls[0]["text"]
    mix = res.track("mix")
    assert mix.instrument == "keyboard" and mix.instrument_info["by"] == "claude"
    assert res.track("bass_line").instrument == "bass" and "merged_bass" not in mix.instrument_info
    melody = res.track("melody")
    assert melody is None or melody.instrument == "keyboard"  # the piano's top line
    assert [s["step"] for s in res.review["steps"]] == ["instruments", "rhythm"]
    assert res.review["model"] == "fake-model" and res.review["usage"]["input_tokens"] == 200
    back = AnalysisResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert back.review == res.review and back.track("mix").instrument == "keyboard"
    # the parts follow: one grand staff for the piano, no sung melody
    rec = [(s.part.source, s.part.instrument) for s in res.part_suggestions() if s.recommended]
    assert ("mix", "piano") in rec and not any(i == "voice" for _, i in rec)


def test_analysis_without_reviewer_or_instruments(pop_wav):
    res = analyze(str(pop_wav), AnalysisOptions(separation="none"))
    assert res.review == {} and "review" not in res.to_dict()
    assert res.track("mix").instrument  # the sound classifier always runs
    plain = analyze(str(pop_wav), AnalysisOptions(separation="none", instruments=False))
    assert all(not t.instrument for t in plain.tracks)


def test_midi_names_instruments_and_skips_claude(make_song, tmp_path):
    from tests.test_pipeline import song_to_midi

    midi = song_to_midi(make_song(**SCENARIOS["pop"]), tmp_path / "pop.mid")
    rv, gen = reviewer()
    res = analyze(str(midi), reviewer=rv)
    assert gen.calls == [] and res.review == {}
    insts = {t.name: t.instrument for t in res.tracks if t.kind != "drums"}
    assert insts["Bass"] == "bass" and insts["Piano"] == "keyboard"


def test_failed_checks_keep_the_analysis(pop_wav):
    def make():
        raise ArrangeError("Claude Code が見つかりません")

    rv = ClaudeReviewer(ReviewOptions(backend="off"), make=make)
    res = analyze(str(pop_wav), AnalysisOptions(separation="none"), reviewer=rv)
    assert [(s["step"], s["state"]) for s in res.review["steps"]] == [("instruments", "failed"), ("rhythm", "failed")]
    assert all("見つかりません" in s["error"] for s in res.review["steps"])
    assert res.tempo == pytest.approx(100, rel=0.02)


# ----------------------------------------------------------------------------- server and CLI
def test_server_runs_the_checkpoints(pop_wav, tmp_path):
    from tests.test_server import H, make_client

    generators = []
    replies = [inst_reply(("mix", "brass", "high"), song="テスト"), rhythm_reply()]
    with make_client(tmp_path, generators, replies=replies) as c:
        assert c.get("/api/info").json()["claude"]["review_default"] is True
        r = c.post("/api/jobs", files={"file": ("pop.wav", pop_wav.read_bytes(), "audio/wav")},
                   data={"options": json.dumps({"separation": "none", "claude_refine": False})}, headers=H)
        job = c.get(f"/api/jobs/{r.json()['id']}").json()
        assert job["status"] == "done", job
        a = job["analysis"]
        assert [s["step"] for s in a["review"]["steps"]] == ["instruments", "rhythm"]
        mix = next(t for t in a["tracks"] if t["name"] == "mix")
        assert mix["instrument"]["family"] == "brass" and mix["instrument"]["by"] == "claude"
        assert mix["instrument"]["name"] == "金管楽器"
        assert len(generators) == 1  # one generator for both checks
        rec = [(p["source"], p["instrument"]) for p in job["parts"] if p["enabled"]]
        assert ("mix", "piano") in rec  # a brass section's chords: a piano reduction
        # turned off: Claude is not asked
        r = c.post("/api/jobs", files={"file": ("pop.wav", pop_wav.read_bytes(), "audio/wav")},
                   data={"options": json.dumps({"separation": "none", "claude_refine": False,
                                                "claude_review": False})}, headers=H)
        job = c.get(f"/api/jobs/{r.json()['id']}").json()
        assert "review" not in job["analysis"] and len(generators) == 1


def test_server_notes_when_claude_is_off(pop_wav, tmp_path):
    from fastapi.testclient import TestClient

    from msm.server import ServerSettings, create_app
    from tests.test_server import H

    settings = ServerSettings(data_dir=tmp_path / "data", inline_jobs=True)  # no stand-in: the real backend (off)
    with TestClient(create_app(settings)) as c:
        r = c.post("/api/jobs", files={"file": ("pop.wav", pop_wav.read_bytes(), "audio/wav")},
                   data={"options": json.dumps({"separation": "none", "claude_refine": False})}, headers=H)
        job = c.get(f"/api/jobs/{r.json()['id']}").json()
        assert job["analysis"]["review"] == {"steps": [], "skipped": "Claude は無効になっています（MSM_CLAUDE_BACKEND=off）"}


def test_cli_prints_the_checks(pop_wav, tmp_path, monkeypatch, capsys):
    import msm.cli as cli

    made = []

    def fake_reviewer(args):
        rv, _ = reviewer(inst_reply(("mix", "keyboard", "high"), summary="ピアノ曲"), rhythm_reply("double"))
        made.append(rv)
        return rv

    monkeypatch.setattr(cli, "_claude_reviewer", fake_reviewer)
    monkeypatch.setattr(cli, "_claude_refine", lambda res, args: res)
    out = tmp_path / "r.json"
    assert cli.main(["analyze", str(pop_wav), "-o", str(out), "--separation", "none"]) == 0
    err = capsys.readouterr().err
    assert re.search(r"Claude の確認（楽器）: 全体（ミックス）: \S+ → ピアノ — ピアノ曲", err)
    m = re.search(r"Claude の確認（テンポ・拍子）: ([\d.]+) BPM 4/4 → ([\d.]+) BPM 4/4 — 理由", err)
    assert m and float(m[2]) == pytest.approx(2 * float(m[1]), abs=0.2)
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["review"]["steps"][0]["step"] == "instruments"
    assert cli.main(["analyze", str(pop_wav), "-o", str(out), "-q", "--separation", "none", "--no-claude-review"]) == 0
    assert len(made) == 1 and "review" not in json.loads(out.read_text(encoding="utf-8"))
    assert cli.main(["analyze", str(pop_wav), "-o", str(out), "-q", "--separation", "none", "--no-claude"]) == 0
    assert len(made) == 1
