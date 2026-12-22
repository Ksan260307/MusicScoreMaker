"""Input checks, option checks, optional stages and the round-6 fixes of the analysis (docs/analysis-improvements.md)."""

from __future__ import annotations

import random
import time

import numpy as np
import pytest

from msm.analysis import inputcheck as ic
from msm.analysis import pipeline as pl
from msm.analysis.pipeline import AnalysisError, AnalysisOptions, analyze_audio
from msm.analysis.rhythm import _near_count, regularize_beats, tempo_trend
from msm.analysis.transcribe import GHOST_INTERVALS, BasicPitchModel, remove_ghost_harmonics
from msm.audio.io import Audio
from msm.model import NoteEvent, SourceTrack

SR = 22050


def tone(freq: float, seconds: float, sr: int = SR, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * sum(np.sin(2 * np.pi * freq * k * t) / k for k in (1, 2, 3))).astype(np.float32)


# ----------------------------------------------------------------------------- input checks
class TestInputChecks:
    def test_dc_offset_is_removed(self):
        y = tone(220, 3) + 0.2
        out = ic.remove_dc(Audio(y, SR))
        assert abs(float(out.samples.mean())) < 1e-5

    def test_inverted_channel_is_turned_over(self):
        y = tone(220, 3)
        audio, flipped = ic.fix_phase(Audio(np.stack([y, -y]), SR))
        assert flipped and np.allclose(audio.samples[0], audio.samples[1])
        assert float(np.abs(audio.mono()).max()) > 0.2  # the mono mix no longer cancels

    def test_normal_stereo_and_mono_are_kept(self, rng):
        y = tone(220, 3)
        other = (0.5 * y + 0.1 * rng.normal(size=y.size)).astype(np.float32)
        for audio in (Audio(np.stack([y, other]), SR), Audio(y, SR), Audio(np.stack([y, rng.normal(size=y.size)]), SR)):
            assert ic.fix_phase(audio)[1] is False

    def test_clipping(self):
        y = np.clip(tone(220, 2, amp=2.0), -1.0, 1.0)
        assert ic.clipping_share(Audio(y, SR)) > ic.CLIP_SHARE
        assert ic.clipping_share(Audio(tone(220, 2, amp=0.3), SR)) == 0.0
        assert ic.clipping_share(Audio(0.95 * tone(220, 2, amp=0.3) / 0.55, SR)) < ic.CLIP_SHARE  # loud, not clipped

    def test_band_edge(self, rng):
        from scipy.signal import butter, sosfilt

        sr = 44100
        noise = rng.normal(size=sr * 4) * 0.1  # float64: a float32 filter adds its own rounding noise up high
        assert ic.upper_band_edge(noise, sr) > 18000
        low = sosfilt(butter(8, 4000, fs=sr, output="sos"), noise)
        assert ic.upper_band_edge(low, sr) < ic.NARROW_BAND_HZ

    def test_leading_silence(self):
        y = np.concatenate([np.zeros(4 * SR, np.float32), tone(220, 2)])
        assert ic.leading_silence(y, SR) == pytest.approx(4.0, abs=0.05)
        assert ic.leading_silence(tone(220, 2), SR) == 0.0

    def test_report(self, rng):
        y = np.concatenate([np.zeros(4 * SR, np.float32), np.clip(tone(220, 3, amp=2.0), -1, 1)])
        audio, rep = ic.check_input(Audio(np.stack([y, -y]), SR))
        text = " ".join(rep.warnings)
        assert "位相" in text and "クリッピング" in text and "無音" in text
        assert rep.info["phase_flipped"] and rep.info["leading_silence_s"] == pytest.approx(4.0, abs=0.05)
        _, rep = ic.check_input(Audio(y, SR), trimmed=True)
        assert "leading_silence_s" not in rep.info


# ----------------------------------------------------------------------------- options
class TestOptions:
    @pytest.mark.parametrize("kw,msg", [(dict(bpm="fast"), "テンポ"), (dict(offset="x"), "開始位置"),
                                        (dict(duration=float("nan")), "有限"), (dict(max_duration=[1]), "最大長")])
    def test_not_numbers(self, kw, msg):
        with pytest.raises(AnalysisError, match=msg):
            AnalysisOptions(**kw).validate()

    def test_numbers_as_text(self):
        o = AnalysisOptions(bpm="120", offset="1.5", duration="30")
        o.validate()
        assert (o.bpm, o.offset, o.duration) == (120.0, 1.5, 30.0)

    def test_offset_past_the_end(self):
        with pytest.raises(AnalysisError, match="開始位置.*超えて"):
            analyze_audio(Audio(tone(220, 5), SR), AnalysisOptions(offset=10.0))


# ----------------------------------------------------------------------------- optional stages
def test_a_failing_optional_stage_becomes_a_warning(default_song, monkeypatch):
    def broken(*a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(pl, "analyze_drums", broken)
    monkeypatch.setattr(pl, "refine_bar_lines", broken)
    res = analyze_audio(Audio(default_song.mix, default_song.sr), AnalysisOptions(separation="builtin"))
    assert not res.tracks_of_kind("drums") and res.tracks
    text = " ".join(res.warnings)
    assert "ドラムの採譜に失敗" in text and "小節線の見直しに失敗" in text and "boom" in text
    assert res.input.get("band_edge_hz")  # the input checks are on the result


# ----------------------------------------------------------------------------- speed-ups with the same results
def _ghosts_by_pairs(notes, ratio=0.65):
    keep = []
    for n in notes:
        if not any(m is not n and (n.pitch - m.pitch) in GHOST_INTERVALS
                   and min(n.end, m.end) - max(n.start, m.start) > 0.6 * n.duration
                   and n.start >= m.start - 0.03 and n.velocity < ratio * m.velocity for m in notes):
            keep.append(n)
    return keep


def test_ghost_harmonics_same_as_comparing_every_pair():
    rng = random.Random(7)
    for _ in range(200):
        notes = []
        for _ in range(rng.randint(2, 60)):
            s = rng.uniform(0, 4) if rng.random() < 0.7 else rng.choice([0.0, 1.0, 1.02])
            notes.append(NoteEvent(s, s + rng.choice([0.0, 0.05, rng.uniform(0.01, 3)]), rng.randint(40, 90),
                                   rng.randint(1, 127)))
        for ratio in (0.65, 1.15):
            assert [id(n) for n in remove_ghost_harmonics(notes, ratio)] == [id(n) for n in _ghosts_by_pairs(notes, ratio)]


def test_ghost_harmonics_of_a_long_piece_are_quick():
    rng = random.Random(1)
    notes = [NoteEvent(i * 0.05, i * 0.05 + rng.uniform(0.1, 2), rng.randint(30, 100), rng.randint(1, 127))
             for i in range(8000)]
    t0 = time.perf_counter()
    remove_ghost_harmonics(notes)
    assert time.perf_counter() - t0 < 2.0  # comparing every pair took ~30 s


def test_near_count_same_as_distance_table():
    rng = np.random.default_rng(3)
    for i in range(500):
        beats = np.sort(rng.uniform(-1, 20, rng.integers(1, 30)))
        times = np.concatenate([rng.uniform(-2, 22, rng.integers(0, 50)), beats, (beats[:-1] + beats[1:]) / 2])
        for tol in (0.05, 1.0):
            j = np.abs(times[:, None] - beats[None, :]).argmin(axis=1)
            want = np.zeros(beats.size)
            np.add.at(want, j[np.abs(times - beats[j]) < tol], 1.0)
            assert np.array_equal(_near_count(times, beats, tol), want), i


# ----------------------------------------------------------------------------- tempo changes
def accelerating_beats(start_bpm=90.0, end_bpm=120.0, n=64) -> np.ndarray:
    periods = 60.0 / np.linspace(start_bpm, end_bpm, n - 1)
    return np.concatenate([[0.5], 0.5 + np.cumsum(periods)])


def test_tempo_trend():
    a, b = tempo_trend(accelerating_beats())
    assert a == pytest.approx(90, rel=0.05) and b == pytest.approx(120, rel=0.05)
    assert tempo_trend(0.5 * np.arange(64)) is None


def test_regularize_beats_follows_a_moving_tempo():
    beats = accelerating_beats(80.0, 130.0)
    missing = np.delete(beats, [10, 50])  # a beat lost at each end
    out = regularize_beats(missing, float(np.median(np.diff(missing))))
    assert out.size == beats.size  # both gaps filled, none of the fast beats dropped
    assert np.max(np.abs(out - beats)) < 0.03
    steady = 0.5 * np.arange(40.0)
    assert np.array_equal(regularize_beats(steady, 0.5), steady)


# ----------------------------------------------------------------------------- quantization offset
def test_quantize_offset_ms():
    t = SourceTrack("x", "harmony", notes=[NoteEvent(0, 1, 60)])
    t.quantize_report = {"mean_abs_error_ms": 50.0, "n_events": 3}
    u = SourceTrack("y", "melody", notes=[NoteEvent(0, 1, 60)])
    u.quantize_report = {"mean_abs_error_ms": 10.0, "n_events": 1}
    d = SourceTrack("m", "melody", notes=[NoteEvent(0, 1, 60)], derived=True)
    d.quantize_report = {"mean_abs_error_ms": 500.0, "n_events": 9}
    assert pl.quantize_offset_ms([t, u, d]) == pytest.approx(40.0)
    assert pl.quantize_offset_ms([]) is None


# ----------------------------------------------------------------------------- tuning of the transcription
@pytest.mark.skipif(not BasicPitchModel.available(), reason="Basic Pitch がありません")
def test_detuned_recording_is_written_on_the_right_notes():
    from msm.analysis import transcribe as tr

    melody = [60, 62, 64, 65, 67, 69, 71, 72]
    cents = 42
    y = np.concatenate([tone(440 * 2 ** ((p - 69 + cents / 100) / 12), 0.45) * np.hanning(int(0.45 * SR))
                        for p in melody]).astype(np.float32)
    notes, _ = tr.transcribe_poly(y, SR, tr.SOLO_PARAMS)
    assert [n.pitch for n in sorted(notes, key=lambda n: n.start) if n.pitch >= 55][:8] == melody
    assert notes[0].start == pytest.approx(0.0, abs=0.06) and notes[-1].start == pytest.approx(7 * 0.45, abs=0.08)


# ----------------------------------------------------------------------------- MIDI excerpts
def test_midi_excerpt_keeps_the_bars(default_song, tmp_path):
    from tests.test_pipeline import song_to_midi

    path = song_to_midi(default_song, tmp_path / "song.mid")
    full = pl.analyze_midi(path)
    start, length = 2 * 2.4 + 0.3, 9.6  # from the middle of a beat in bar 3
    part = pl.analyze_midi(path, AnalysisOptions(offset=start, duration=length))
    assert part.duration == pytest.approx(length)
    assert part.grid.tempo == pytest.approx(full.grid.tempo, rel=1e-3)
    bars = full.grid.downbeat_times() - start
    bars = bars[(bars >= 0) & (bars <= length)]
    assert np.allclose(part.grid.downbeat_times()[:bars.size], bars, atol=1e-6)  # bar lines stay where they were
    for name in ("Melody", "Bass"):
        want = [(round(n.start - start, 4), n.pitch) for n in full.track(name).notes if start <= n.start < start + length]
        got = [(round(n.start, 4), n.pitch) for n in part.track(name).notes if n.start > 1e-6]
        assert got == want
        assert all(0 <= n.start < n.end <= length + 1e-6 for n in part.track(name).notes)
    with pytest.raises(AnalysisError, match="開始位置"):
        pl.analyze_midi(path, AnalysisOptions(offset=500.0))


# ----------------------------------------------------------------------------- confidences and doubts
def test_rhythm_confidences_follow_the_evidence():
    from msm.analysis.rhythm import meter_confidence, tempo_confidence
    from msm.theory import TimeSignature

    clear = [(110.0, 0.9, 0.9), (55.0, 0.3, 0.3)]
    close = [(110.0, 0.6, 0.6), (55.0, 0.55, 0.5)]
    assert tempo_confidence(clear, 110) > tempo_confidence(close, 110) > tempo_confidence(close, 220)
    assert 0 < tempo_confidence([], 100) < 1
    four, three = TimeSignature(4, 4), TimeSignature(3, 4)
    assert meter_confidence(four, 0.5, 0.2, 1.5, 0.5) > 0.9
    assert meter_confidence(three, 0.2, 1.4, 0.5, 1.3) < 0.5  # 0 of 30 such calls were right on real songs
    assert meter_confidence(four, 0.5, 1.2, 1.5, 0.5) > 0.9  # within 4/4 the accent margin predicted nothing
    assert meter_confidence(three, 0.2, 2.5, 0.5, 1.3) > meter_confidence(three, 0.2, 1.4, 0.5, 1.3)


def test_doubts_name_the_alternative(default_song):
    import copy

    res = analyze_audio(Audio(default_song.mix, default_song.sr), AnalysisOptions(separation="none"))
    assert res.confidence()["tempo"] > 0.5 and not any("確信が低め" in w for w in res.warnings)
    rh = pl.analyze_rhythm(pl.AudioFeatures(default_song.mix, default_song.sr))
    unsure = copy.copy(rh)
    unsure.tempo_confidence, unsure.meter_confidence = 0.2, 0.1
    unsure.level_scores = [(rh.tempo, 0.5, 0.5), (rh.tempo / 2, 0.45, 0.4)]
    text = " ".join(pl.rhythm_doubts(unsure, rh.grid, AnalysisOptions()))
    assert f"約 {rh.tempo / 2:.0f} BPM の可能性" in text and "拍子（4/4）は確信が低め" in text
    assert pl.rhythm_doubts(unsure, rh.grid, AnalysisOptions(bpm=100, time_signature="4/4")) == []
    d = res.to_dict()["confidence"]
    assert set(d) == {"tempo", "time_signature", "key"}
    assert pl.AnalysisResult.from_dict(res.to_dict()).confidence() == d


def test_drum_only_recording_has_no_key(make_song):
    song = make_song(tempo=110, melody=None, comp=None, bass=None)
    res = analyze_audio(Audio(song.mix, song.sr), AnalysisOptions(separation="builtin"))
    assert res.key_confidence == 0.0 and res.confidence()["key"] == 0.0
    assert any("音程のある楽器がほとんど" in w for w in res.warnings)


def test_a_speeding_up_song_is_reported(make_song):
    song = make_song(tempo=100, tempo_end=112, repeats=4)  # 90 -> 120 in 16 bars: the tracker takes eighths
    res = analyze_audio(Audio(song.mix, song.sr), AnalysisOptions(separation="builtin"))
    tempo_change = res.rhythm["tempo_change"]
    assert tempo_change["start"] < tempo_change["end"]
    assert any("テンポが徐々に速く" in w for w in res.warnings)


def test_detuned_recording_is_reported(make_song, default_song):
    song = make_song(tempo=100, tuning_cents=35)
    res = analyze_audio(Audio(song.mix, song.sr), AnalysisOptions(separation="none"))
    assert res.input["tuning_cents"] == pytest.approx(35, abs=8)
    assert any("セントずれていました" in w for w in res.warnings)
    res = analyze_audio(Audio(default_song.mix, default_song.sr), AnalysisOptions(separation="none"))
    assert abs(res.input["tuning_cents"]) < 10 and not any("セント" in w for w in res.warnings)


def test_drums_have_no_tuning_note(make_song):
    song = make_song(tempo=110, melody=None, comp=None, bass=None)
    res = analyze_audio(Audio(song.mix, song.sr), AnalysisOptions(separation="builtin"))
    assert "tuning_cents" in res.input and not any("セント" in w for w in res.warnings)


def test_tuning_is_only_trusted_when_the_peaks_agree(make_song):
    from msm.analysis.transcribe import TUNING_MIN_AGREEMENT, estimate_tuning, tuning_and_agreement

    y = np.concatenate([tone(440 * 2 ** ((p - 69 + 0.3) / 12), 0.5) for p in (57, 60, 64, 69)])
    t, agreement = tuning_and_agreement(y, SR)
    assert t == pytest.approx(0.3, abs=0.04) and agreement > 0.5
    assert estimate_tuning(y, SR) == pytest.approx(t)
    drums = make_song(tempo=110, melody=None, comp=None, bass=None)
    t, agreement = tuning_and_agreement(drums.mix, drums.sr)
    assert agreement < TUNING_MIN_AGREEMENT and estimate_tuning(drums.mix, drums.sr) == 0.0
