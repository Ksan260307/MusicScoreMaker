"""End-to-end analysis: audio / MIDI / URL -> AnalysisResult (rhythm, key, chords, tracks, quantization, parts)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import mido
import numpy as np
import pytest

from msm.analysis import pipeline as pl
from msm.analysis.pipeline import (RESULT_FORMAT, AnalysisError, AnalysisOptions, AnalysisResult, analyze,
                                   analyze_audio, analyze_midi, compute_stats, is_url)
from msm.analysis.quantize import QuantizeParams
from msm.audio.fetch import FetchedAudio
from msm.audio.io import Audio, AudioLoadError, save_audio
from msm.evaluation import chord_accuracy, drum_prf, note_prf, tempo_match
from msm.model import DRUM_GM_NOTES, NoteEvent
from msm.theory import Key, TimeSignature
from tests.conftest import requires_demucs

# ---------------------------------------------------------------------------
# scenarios (synthetic songs with exact ground truth)
# ---------------------------------------------------------------------------

SCENARIOS = {
    "pop": dict(tempo=100, chords=["C", "Am", "F", "G"], repeats=2, comp="block", bass="root5"),
    "waltz": dict(tempo=90, time_signature=TimeSignature(3, 4), key=Key(5, "major"), chords=["F", "Bb", "C", "F"],
                  repeats=2),
    "minor_nodrums": dict(tempo=110, key=Key(9, "minor"), chords=["Am", "Dm", "E", "Am"], drums=None, repeats=2),
    "compound": dict(tempo=60, time_signature=TimeSignature(6, 8), key=Key(7, "major"), chords=["G", "C", "D", "G"],
                     repeats=2),
}
EXPECTED = {
    "pop": dict(ts="4/4", key="C major"),
    "waltz": dict(ts="3/4", key="F major"),
    "minor_nodrums": dict(ts="4/4", key="A minor"),
    "compound": dict(ts="6/8", key="G major"),
}

_RESULTS: dict[str, tuple] = {}


@pytest.fixture(scope="session")
def analysed(make_song):
    """analysed(name, separation="builtin", **option_overrides) -> (song, result, progress_events)."""

    def run(name: str, separation: str = "builtin", **opts):
        key = repr((name, separation, sorted(opts.items())))
        if key not in _RESULTS:
            song = make_song(**SCENARIOS[name])
            events: list[tuple[str, float]] = []
            res = analyze_audio(Audio(song.mix, song.sr), AnalysisOptions(separation=separation, **opts),
                                progress=lambda m, f: events.append((m, f)))
            _RESULTS[key] = (song, res, events)
        return _RESULTS[key]

    return run


def merged_chart(chords: list[str], repeats: int) -> list[str]:
    seq = chords * repeats
    return [c for i, c in enumerate(seq) if i == 0 or c != seq[i - 1]]


def track_f(song, track, kind: str) -> float:
    ref = song.notes["melody" if kind == "melody" else "bass" if kind == "bass" else "comp"]
    if kind == "harmony":  # without vocal separation the accompaniment part also holds the melody
        ref = sorted(song.notes["comp"] + song.notes["melody"], key=lambda n: (n.start, n.pitch))
    return note_prf(ref, track.notes).f1


# ---------------------------------------------------------------------------
# builtin separation, end to end
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(SCENARIOS))
class TestEndToEndBuiltin:
    def test_rhythm_and_meter(self, analysed, name):
        song, res, _ = analysed(name)
        assert tempo_match(res.tempo, SCENARIOS[name]["tempo"], tol=0.04)
        assert str(res.time_signature) == EXPECTED[name]["ts"]
        # measure 1 starts on the song's first downbeat
        assert abs(res.grid.downbeat_times()[0] - song.downbeat_times[0]) < 0.06
        assert res.grid.measure_count in (len(song.downbeat_times), len(song.downbeat_times) + 1)

    def test_key(self, analysed, name):
        _, res, _ = analysed(name)
        assert res.key.name == EXPECTED[name]["key"]
        assert 0.0 < res.key_confidence <= 1.0
        assert res.key_candidates[0][0] == res.key.name

    def test_chords(self, analysed, name):
        song, res, _ = analysed(name)
        assert chord_accuracy(song.chords, res.chords) >= 0.9
        labels = [c.label(res.key) for c in res.chord_chart if c.chord is not None]
        spec = SCENARIOS[name]
        assert labels == merged_chart(spec["chords"], spec["repeats"])

    def test_melody_track(self, analysed, name):
        song, res, _ = analysed(name)
        mel = res.tracks_of_kind("melody")
        assert len(mel) == 1 and mel[0].derived
        assert track_f(song, mel[0], "melody") >= 0.85

    def test_bass_track(self, analysed, name):
        song, res, _ = analysed(name)
        bass = res.tracks_of_kind("bass")
        assert len(bass) == 1
        assert track_f(song, bass[0], "bass") >= 0.65

    def test_harmony_track(self, analysed, name):
        song, res, _ = analysed(name)
        harm = res.tracks_of_kind("harmony")
        assert len(harm) == 1 and harm[0].stats.mean_polyphony > 1.3
        assert track_f(song, harm[0], "harmony") >= 0.55

    def test_drums_track(self, analysed, name):
        song, res, _ = analysed(name)
        drums = res.tracks_of_kind("drums")
        if SCENARIOS[name].get("drums", "auto") is None:
            assert drums == []
            return
        assert len(drums) == 1
        prf = drum_prf(song.drum_hits, drums[0].drum_hits)
        assert prf["kick"].f1 >= 0.7 and prf["snare"].f1 >= 0.9
        assert prf["hihat"].f1 >= (0.4 if name == "waltz" else 0.9)
        assert drums[0].q_drum_hits

    def test_quantized_tracks(self, analysed, name):
        _, res, _ = analysed(name)
        end_tick = res.grid.measure_count * res.grid.ticks_per_bar
        for t in res.tracks:
            if t.kind == "drums":
                assert all(0 <= h.tick <= end_tick for h in t.q_drum_hits)
                continue
            assert t.q_notes and len(t.q_notes) <= len(t.notes)
            assert all(0 <= n.tick and n.dur > 0 and n.end <= end_tick + res.grid.ticks_per_bar for n in t.q_notes)
            assert t.quantize_report["n_events"] == len(t.notes)
            assert t.quantize_report["mean_abs_error_ms"] < 40

    def test_metadata(self, analysed, name):
        song, res, _ = analysed(name)
        assert res.separation["engine"] == "builtin-hpss" and res.separation["approximate"]
        assert any("Demucs" in w for w in res.warnings)
        assert res.duration == pytest.approx(song.duration, abs=0.01)
        assert set(res.timings) <= set(pl._Progress.STAGES) and sum(res.timings.values()) > 0
        assert res.source["type"] == "audio"
        assert res.stems == {}

    def test_part_suggestions(self, analysed, name):
        _, res, _ = analysed(name)
        rec = [(s.part.instrument, s.part.notation) for s in res.part_suggestions() if s.recommended]
        expected = [("voice", "staff"), ("bass", "staff_tab"), ("piano", "grand")]
        if SCENARIOS[name].get("drums", "auto") is not None:
            expected.append(("drums", "percussion"))
        expected.append(("guitar", "chords"))
        assert rec == expected
        kinds = {t.name: t.kind for t in res.tracks}
        for s in res.part_suggestions():
            s.part.validate(kinds)


# ---------------------------------------------------------------------------
# serialisation and accessors
# ---------------------------------------------------------------------------

class TestSerialisation:
    def test_json_round_trip(self, analysed):
        _, res, _ = analysed("pop")
        d = res.to_dict()
        text = json.dumps(d, ensure_ascii=False)
        again = AnalysisResult.from_dict(json.loads(text))
        assert again.to_dict() == d

    def test_save_load(self, analysed, tmp_path):
        _, res, _ = analysed("waltz")
        p = res.save(tmp_path / "a.json")
        back = AnalysisResult.load(p)
        assert back.to_dict() == res.to_dict()
        assert back.tempo == pytest.approx(res.tempo) and back.time_signature == res.time_signature

    def test_dict_contents(self, analysed):
        _, res, _ = analysed("pop")
        d = res.to_dict()
        assert d["format"] == RESULT_FORMAT and d["key_name"] == "C major" and d["key_japanese"]
        assert d["time_signature"] == "4/4" and d["tempo"] > 0
        assert {t["name"] for t in d["tracks"]} == {t.name for t in res.tracks}
        assert d["part_suggestions"] and d["chord_chart"][0]["label"] == "C"
        assert d["options"]["separation"] == "builtin" and "quantize" in d["options"]

    def test_wrong_format_rejected(self, analysed):
        _, res, _ = analysed("pop")
        d = res.to_dict()
        d["format"] = "something-else/9"
        with pytest.raises(AnalysisError):
            AnalysisResult.from_dict(d)

    def test_accessors(self, analysed):
        _, res, _ = analysed("pop")
        assert res.track("melody").kind == "melody"
        assert res.track("nope") is None
        assert [t.kind for t in res.tracks_of_kind("drums")] == ["drums"]


# ---------------------------------------------------------------------------
# progress
# ---------------------------------------------------------------------------

class TestProgress:
    def test_monotonic_and_complete(self, analysed):
        _, _, events = analysed("pop")
        fracs = [f for _, f in events]
        assert fracs[0] >= 0.0 and all(b >= a - 1e-9 for a, b in zip(fracs, fracs[1:]))
        assert events[-1] == ("完了", 1.0)
        assert all(isinstance(m, str) and m for m, _ in events)

    def test_stage_messages(self, analysed):
        _, _, events = analysed("pop")
        text = " ".join(m for m, _ in events)
        for word in ("分離", "テンポ", "採譜", "ドラム", "コード"):
            assert word in text

    def test_progress_class(self):
        got = []
        p = pl._Progress(lambda m, f: got.append(f))
        p.start("load", "a")
        p.update("a", 0.5)
        p.start("separate", "b")
        p.update("b", 2.0)  # clamped
        p.close()
        assert got == sorted(got) and got[-1] == 1.0
        assert set(p.timings) == {"load", "separate"}


# ---------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------

class TestOptions:
    def test_defaults(self):
        o = AnalysisOptions()
        assert o.separation == "auto" and o.drums and o.quantize.allow_tuplets
        o.validate()

    def test_round_trip(self):
        o = AnalysisOptions(separation="builtin", key="F#m", time_signature="6/8", bpm=72.0, offset=1.5,
                            duration=30.0, quantize=QuantizeParams(min_step=6, swing="off"))
        back = AnalysisOptions.from_dict(json.loads(json.dumps(o.to_dict())))
        assert back == o

    def test_from_dict_ignores_unknown(self):
        o = AnalysisOptions.from_dict({"separation": "none", "colour": "red", "quantize": {"min_step": 6, "x": 1}})
        assert o.separation == "none" and o.quantize.min_step == 6

    def test_from_none(self):
        assert AnalysisOptions.from_dict(None) == AnalysisOptions()

    @pytest.mark.parametrize("kw,msg", [
        (dict(separation="spleeter"), "音源分離"),
        (dict(transcription="crepe"), "採譜エンジン"),
        (dict(melody_engine="crepe"), "メロディ"),
        (dict(chord_vocabulary="jazz"), "コードの語彙"),
        (dict(time_signature="4-4"), "拍子"),
        (dict(time_signature="5/3"), "拍子"),
        (dict(key="H major"), "調"),
        (dict(bpm=5.0), "テンポ"),
        (dict(bpm=1000.0), "テンポ"),
        (dict(offset=-1.0), "開始位置"),
        (dict(duration=0.0), "長さ"),
        (dict(max_duration=0.0), "最大長"),
        (dict(quantize=QuantizeParams(swing="maybe")), "スウィング"),
        (dict(quantize=QuantizeParams(min_step=0)), "min_step"),
    ])
    def test_invalid(self, kw, msg):
        with pytest.raises(AnalysisError, match=msg):
            AnalysisOptions(**kw).validate()

    def test_analyze_audio_validates_first(self, default_song):
        with pytest.raises(AnalysisError, match="音源分離"):
            analyze_audio(Audio(default_song.mix, default_song.sr), AnalysisOptions(separation="magic"))


# ---------------------------------------------------------------------------
# input errors
# ---------------------------------------------------------------------------

class TestErrors:
    def test_too_short(self):
        with pytest.raises(AnalysisError, match="短すぎ"):
            analyze_audio(Audio(np.random.default_rng(0).normal(0, 0.1, 22050).astype(np.float32), 22050))

    def test_silent(self):
        with pytest.raises(AnalysisError, match="無音"):
            analyze_audio(Audio(np.zeros(22050 * 5, np.float32), 22050))

    def test_excerpt_too_short(self, default_song):
        with pytest.raises(AnalysisError, match="短すぎ"):
            analyze_audio(Audio(default_song.mix, default_song.sr), AnalysisOptions(offset=5.0, duration=1.0))

    def test_missing_file(self, tmp_path):
        with pytest.raises(AudioLoadError):
            analyze(tmp_path / "nothing.wav")

    def test_corrupt_file(self, tmp_path):
        p = tmp_path / "broken.mp3"
        p.write_bytes(b"this is not audio" * 100)
        with pytest.raises(AudioLoadError):
            analyze(p)

    @pytest.mark.parametrize("s,expected", [("https://www.youtube.com/watch?v=x", True), ("http://a.b/c.mp3", True),
                                            ("www.example.com/x", True), ("C:\\music\\a.wav", False),
                                            ("/home/u/a.mp3", False), ("song.mid", False), ("  HTTPS://X.Y ", True)])
    def test_is_url(self, s, expected):
        assert is_url(s) is expected


# ---------------------------------------------------------------------------
# variants: excerpt, overrides, separation none, stems
# ---------------------------------------------------------------------------

class TestVariants:
    def test_excerpt(self, make_song):
        song = make_song(**SCENARIOS["pop"])
        res = analyze_audio(Audio(song.mix, song.sr), AnalysisOptions(separation="builtin", offset=4.8, duration=9.6))
        assert res.duration == pytest.approx(9.6, abs=0.02)
        assert tempo_match(res.tempo, 100, tol=0.04)
        # bars of the excerpt: F G C Am (starting at bar 3)
        labels = [c.label(res.key) for c in res.chord_chart if c.chord is not None]
        assert labels[:4] == ["F", "G", "C", "Am"]

    def test_key_override(self, analysed):
        _, res, _ = analysed("pop", key="Am")
        assert res.key == Key(9, "minor") and res.key_confidence == 1.0

    def test_meter_override(self, analysed):
        _, res, _ = analysed("pop", time_signature="2/4")
        assert str(res.time_signature) == "2/4" and res.grid.ticks_per_bar == 24

    def test_bpm_hint(self, analysed):
        _, res, _ = analysed("pop", bpm=100.0)
        assert tempo_match(res.tempo, 100, tol=0.02)

    def test_no_drums_option(self, analysed):
        _, res, _ = analysed("pop", drums=False)
        assert res.tracks_of_kind("drums") == []

    def test_separation_none(self, analysed):
        song, res, _ = analysed("pop", separation="none")
        assert res.separation["engine"] == "none" and not res.separation["approximate"]
        assert {t.name for t in res.tracks} == {"mix", "bass_line", "melody"}
        assert not any("Demucs" in w for w in res.warnings)
        assert chord_accuracy(song.chords, res.chords) >= 0.9
        assert track_f(song, res.track("melody"), "melody") >= 0.85

    def test_keep_stems(self, make_song):
        song = make_song(**SCENARIOS["minor_nodrums"])
        res = analyze_audio(Audio(song.mix, song.sr), AnalysisOptions(separation="builtin", keep_stems=True))
        assert set(res.stems) == {"drums", "bass", "other", "harmonic"}
        assert all(v.size == song.mix.size for v in res.stems.values())
        d = res.to_dict()
        assert "stems" not in d and d["separation"]["stems"] == sorted(res.stems)  # audio is never serialised
        assert len(json.dumps(d, ensure_ascii=False)) < 200_000

    def test_pyin_melody_engine_on_demucs_like_stems(self, make_song, monkeypatch):
        """With vocal/bass stems (as from Demucs), pYIN can transcribe the monophonic lines."""
        song = make_song(**SCENARIOS["pop"])
        n = song.mix.size

        def fake_separate(audio, method, model_name, progress=None):
            stems = {"vocals": song.stems["melody"], "bass": song.stems["bass"], "drums": song.stems["drums"],
                     "other": song.stems["comp"]}
            return pl.SeparationResult({k: v[:n] for k, v in stems.items()}, 22050, "demucs:fake")

        monkeypatch.setattr(pl, "separate", fake_separate)
        res = analyze_audio(Audio(song.mix, song.sr), AnalysisOptions(melody_engine="pyin"))
        assert res.track("vocals").engine == "pyin" and res.track("bass").engine == "pyin"
        assert track_f(song, res.track("vocals"), "melody") >= 0.85
        assert track_f(song, res.track("bass"), "bass") >= 0.85
        assert not res.track("vocals").derived
        assert note_prf(song.notes["comp"], res.track("other").notes).f1 >= 0.7
        assert drum_prf(song.drum_hits, res.track("drums").drum_hits)["kick"].f1 >= 0.95


# ---------------------------------------------------------------------------
# files, MIDI and URLs through analyze()
# ---------------------------------------------------------------------------

def song_to_midi(song, path: Path, key_sig: str | None = "C") -> Path:
    ppq = 480
    bpm = song.spec.tempo * song.spec.time_signature.beat_quarters
    mid = mido.MidiFile(type=1, ticks_per_beat=ppq)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    ts = song.spec.time_signature
    meta.append(mido.MetaMessage("time_signature", numerator=ts.numerator, denominator=ts.denominator, time=0))
    if key_sig:
        meta.append(mido.MetaMessage("key_signature", key=key_sig, time=0))
    mid.tracks.append(meta)

    def tick(t: float) -> int:
        return int(round(t * bpm / 60.0 * ppq))

    def add(name: str, notes: list[NoteEvent], program: int, channel: int):
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        tr.append(mido.Message("program_change", program=program, channel=channel, time=0))
        events = []
        for n in notes:
            events.append((tick(n.start), 1, n.pitch, n.velocity))
            events.append((tick(n.end), 0, n.pitch, 0))
        now = 0
        for t, on, p, v in sorted(events):
            tr.append(mido.Message("note_on" if on else "note_off", note=p, velocity=v, channel=channel,
                                   time=t - now))
            now = t
        mid.tracks.append(tr)

    add("Melody", song.notes["melody"], 73, 0)
    add("Bass", song.notes["bass"], 33, 1)
    add("Piano", song.notes["comp"], 0, 2)
    drums = [NoteEvent(h.time, h.time + 0.05, DRUM_GM_NOTES[h.instrument], h.velocity) for h in song.drum_hits]
    add("Drums", drums, 0, 9)
    mid.save(str(path))
    return path


class TestTrimSilence:
    """Playback captures start before the music and end after it: the silence is dropped."""

    def test_trim(self):
        sr = 22050
        tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr * 2) / sr)).astype(np.float32)
        quiet = np.concatenate([tone, 0.01 * tone, tone])  # -30 dB in the middle is music, not silence
        padded = np.concatenate([np.zeros(sr * 3, np.float32), quiet, np.zeros(sr * 4, np.float32)])
        out = pl.trim_silence(Audio(np.stack([padded, padded]), sr))
        assert out.channels == 2
        assert out.duration == pytest.approx(6.0 + 0.1 + 0.5, abs=0.03)
        audio = Audio(quiet, sr)
        assert pl.trim_silence(audio) is audio  # nothing to trim
        silent = Audio(np.zeros(sr, np.float32), sr)
        assert pl.trim_silence(silent) is silent

    def test_capture_with_silence(self, make_song):
        song = make_song(**SCENARIOS["pop"])
        pad = lambda sec: np.zeros(int(sec * song.sr), np.float32)  # noqa: E731
        captured = Audio(np.concatenate([pad(3.0), song.mix, pad(10.0)]), song.sr)
        res = analyze_audio(captured, AnalysisOptions(separation="builtin", trim_silence=True))
        song_seconds = song.mix.shape[-1] / song.sr
        assert song_seconds - 1.0 < res.duration < song_seconds + 0.7
        assert tempo_match(res.tempo, 100, tol=0.04) and res.key.name == "C major"
        assert res.grid.measure_count in (len(song.downbeat_times), len(song.downbeat_times) + 1)
        assert AnalysisOptions.from_dict(AnalysisOptions(trim_silence=True).to_dict()).trim_silence is True


class TestAnalyzeEntryPoint:
    def test_wav_file(self, make_song, tmp_path):
        song = make_song(**SCENARIOS["minor_nodrums"])
        p = save_audio(tmp_path / "曲.wav", Audio(np.stack([song.mix, song.mix]), song.sr))
        res = analyze(p, AnalysisOptions(separation="builtin"))
        assert res.source == {"type": "file", "name": "曲.wav"}
        assert res.key.name == "A minor" and str(res.time_signature) == "4/4"

    @pytest.mark.parametrize("name", ["pop", "waltz", "compound"])
    def test_midi_file(self, make_song, tmp_path, name):
        song = make_song(**SCENARIOS[name])
        key = SCENARIOS[name].get("key", Key(0, "major"))
        p = song_to_midi(song, tmp_path / f"{name}.mid", key_sig=Key(key.tonic, key.mode).name.split()[0]
                         + ("m" if key.mode == "minor" else ""))
        events = []
        res = analyze(p, progress=lambda m, f: events.append(f))
        assert res.source == {"type": "midi", "name": f"{name}.mid"}
        assert str(res.time_signature) == EXPECTED[name]["ts"] and res.key.name == EXPECTED[name]["key"]
        assert tempo_match(res.tempo, SCENARIOS[name]["tempo"], tol=0.01)
        kinds = {t.name: t.kind for t in res.tracks}
        assert kinds == {"Melody": "melody", "Bass": "bass", "Piano": "harmony", "Drums": "drums"}
        assert chord_accuracy(song.chords, res.chords) >= 0.95
        mel = res.track("Melody")
        assert mel.quantize_report["max_abs_error_ms"] < 5
        assert events == sorted(events) and events[-1] == 1.0
        AnalysisResult.from_dict(json.loads(json.dumps(res.to_dict(), ensure_ascii=False)))

    def test_midi_without_key_signature(self, make_song, tmp_path):
        song = make_song(**SCENARIOS["waltz"])
        res = analyze(song_to_midi(song, tmp_path / "nokey.mid", key_sig=None))
        assert res.key.name == "F major"

    def test_midi_meter_override(self, make_song, tmp_path):
        song = make_song(**SCENARIOS["pop"])
        res = analyze_midi(song_to_midi(song, tmp_path / "p.mid"), AnalysisOptions(time_signature="2/4"))
        assert str(res.time_signature) == "2/4"
        assert res.grid.measure_count >= 2 * (len(song.downbeat_times) - 1)

    def test_url_via_downloader(self, make_song, tmp_path, monkeypatch):
        song = make_song(**SCENARIOS["minor_nodrums"])
        src = save_audio(tmp_path / "src.wav", Audio(song.mix, song.sr))
        calls = {}

        def fake_download(url, out_dir, *, max_duration, progress=None):
            calls["url"], calls["dir"] = url, Path(out_dir)
            if progress:  # same call signature as the real downloader: (fraction, message)
                progress(0.5, "ダウンロード中")
                progress(1.0, "ダウンロード完了")
            dst = Path(out_dir) / "dl.wav"
            shutil.copyfile(src, dst)
            return FetchedAudio(dst, "テスト曲", url, song.duration, "someone", "generic")

        import msm.audio.fetch as fetch

        monkeypatch.setattr(fetch, "download_audio", fake_download)
        events = []
        res = analyze("https://example.com/watch?v=abc", AnalysisOptions(separation="builtin"),
                      progress=lambda m, f: events.append(f))
        assert calls["url"] == "https://example.com/watch?v=abc"
        assert not calls["dir"].exists()  # temporary download directory removed
        assert res.source["type"] == "url" and res.source["title"] == "テスト曲"
        assert res.source["extractor"] == "generic" and res.key.name == "A minor"
        assert events == sorted(events) and events[-1] == 1.0 and events[0] < 0.05

    def test_url_with_work_dir_kept(self, make_song, tmp_path, monkeypatch):
        song = make_song(**SCENARIOS["minor_nodrums"])
        src = save_audio(tmp_path / "src.wav", Audio(song.mix, song.sr))

        def fake_download(url, out_dir, *, max_duration, progress=None):
            dst = Path(out_dir) / "dl.wav"
            shutil.copyfile(src, dst)
            return FetchedAudio(dst, "t", url)

        import msm.audio.fetch as fetch

        monkeypatch.setattr(fetch, "download_audio", fake_download)
        work = tmp_path / "work"
        work.mkdir()
        analyze("https://example.com/a", AnalysisOptions(separation="none"), work_dir=work)
        assert (work / "dl.wav").exists()

    @pytest.mark.slow
    def test_url_local_http_server(self, make_song, http_server, ffmpeg):
        base, root = http_server
        song = make_song(**SCENARIOS["minor_nodrums"])
        save_audio(root / "song.wav", Audio(song.mix, song.sr))
        res = analyze(f"{base}/song.wav", AnalysisOptions(separation="builtin"))
        assert res.source["type"] == "url" and res.key.name == "A minor"


# ---------------------------------------------------------------------------
# Demucs end to end (only when installed with cached weights)
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.demucs
@requires_demucs
def test_end_to_end_demucs(make_song):
    song = make_song(**SCENARIOS["pop"])
    res = analyze_audio(Audio(song.mix, song.sr), AnalysisOptions(separation="demucs"))
    assert res.separation["engine"].startswith("demucs") and not res.separation["approximate"]
    assert chord_accuracy(song.chords, res.chords) >= 0.9
    bass = res.tracks_of_kind("bass")[0]
    assert note_prf(song.notes["bass"], bass.notes).f1 >= 0.85
    assert drum_prf(song.drum_hits, res.tracks_of_kind("drums")[0].drum_hits)["kick"].f1 >= 0.9


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

class TestComputeStats:
    def test_basic(self):
        notes = [NoteEvent(0, 1, 60), NoteEvent(0, 1, 64), NoteEvent(2, 3, 67)]
        st = compute_stats(notes, 4.0, rms_db=-20.0)
        assert st.active_ratio == pytest.approx(0.5)
        assert st.mean_polyphony == pytest.approx(1.5)
        assert (st.pitch_min, st.pitch_max, st.pitch_median) == (60, 67, 64.0)
        assert st.note_count == 3 and st.notes_per_second == pytest.approx(1.5) and st.rms_db == -20.0

    def test_overlapping_union(self):
        st = compute_stats([NoteEvent(0, 2, 60), NoteEvent(1, 3, 62)], 3.0)
        assert st.active_ratio == pytest.approx(1.0)

    def test_empty(self):
        st = compute_stats([], 10.0)
        assert st.note_count == 0 and st.pitch_min is None and st.active_ratio == 0.0
