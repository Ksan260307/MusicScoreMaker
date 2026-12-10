"""Low-level features (onset alignment, tuning, chroma) and rhythm analysis
(tempo, beats, meter, downbeats) over a grid of synthetic songs."""

from __future__ import annotations

import numpy as np
import pytest

from msm.analysis.features import HOP, SR, AudioFeatures, peak_value_near, sync_segments
from msm.analysis.grid import BeatGrid
from msm.analysis.pipeline import refine_bar_lines, refine_tempo_level
from msm.analysis.rhythm import (analyze_rhythm, bar_novelty, downbeat_phase, refine_bpm, refine_downbeat,
                                 tempo_curve, track_beats)
from msm.evaluation import beat_f_measure, tempo_match
from msm.model import ChordSegment, DrumHit, NoteEvent, SourceTrack
from msm.synth import render_notes, tone
from msm.theory import TimeSignature

from .conftest import sine


def _clicks(times, duration=3.0, sr=SR, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(int(duration * sr), dtype=np.float32)
    for t in times:
        i = int(t * sr)
        n = int(0.01 * sr)
        y[i:i + n] += (rng.normal(0, 0.5, n) * np.exp(-np.arange(n) / (0.003 * sr))).astype(np.float32)
    return y


# ---------------------------------------------------------------- features
class TestOnsetAlignment:
    TIMES = [0.5, 1.0, 1.37, 2.0, 2.61]

    def test_full_band_peaks_at_onsets(self):
        f = AudioFeatures(_clicks(self.TIMES))
        env = f.onset_env
        fps = SR / HOP
        for t in self.TIMES:
            k = int(round(t * fps))
            window = env[k - 4:k + 5]
            peak = k - 4 + int(np.argmax(window))
            assert abs(peak / fps - t) <= 0.018, f"onset at {t}s found at {peak / fps:.3f}s"
            assert env[peak] > 0.3

    def test_band_envelopes_separate_low_and_high(self):
        y = np.zeros(int(2.0 * SR), dtype=np.float32)
        kick = tone(28, 0.3, SR, "sine")  # ~41 Hz thump
        y[int(0.5 * SR):int(0.5 * SR) + kick.size] += kick
        hat = _clicks([1.5], 2.0)
        hat = np.diff(np.diff(hat, prepend=0), prepend=0)  # emphasise highs
        y += hat.astype(np.float32) * 0.5
        f = AudioFeatures(y)
        fps = SR / HOP
        lo, hi = f.onset_low, f.onset_high
        assert peak_value_near(lo, int(0.5 * fps), 3) > 0.5
        assert peak_value_near(hi, int(1.5 * fps), 3) > 0.5
        assert peak_value_near(hi, int(0.5 * fps), 3) < 0.3
        assert peak_value_near(lo, int(1.5 * fps), 3) < 0.3

    def test_envelopes_normalised(self, default_song):
        f = AudioFeatures(default_song.mix)
        for env in (f.onset_env, f.onset_low, f.onset_mid, f.onset_high):
            assert env.max() == pytest.approx(1.0) and env.min() >= 0

    def test_resamples_input(self):
        f = AudioFeatures(sine(440, 1.0, 44100), sr=44100)
        assert f.sr == SR and f.duration == pytest.approx(1.0, abs=1e-3)


class TestTuningAndChroma:
    @pytest.mark.parametrize("cents", [-40, -20, 0, 15, 30, 45])
    def test_tuning_estimate(self, cents):
        notes = [NoteEvent(0.0, 2.0, p) for p in (57, 64, 69)]
        y = render_notes(notes, 2.0, SR, "organ", tuning_cents=cents)
        f = AudioFeatures(y)
        assert f.tuning_estimate == pytest.approx(cents / 100, abs=0.06)

    def test_explicit_tuning_overrides_estimate(self):
        f = AudioFeatures(sine(440, 1.0), tuning=0.25)
        assert f.tuning_estimate == 0.25

    @pytest.mark.parametrize("pitches,expected", [
        ((60, 64, 67), {0, 4, 7}), ((57, 60, 64), {9, 0, 4}), ((62, 66, 69), {2, 6, 9}),
        ((63, 67, 70), {3, 7, 10}), ((59, 62, 66), {11, 2, 6}),
    ])
    def test_triad_chroma(self, pitches, expected):
        y = render_notes([NoteEvent(0.0, 1.5, p) for p in pitches], 1.5, SR, "piano")
        f = AudioFeatures(y)
        c = f.chroma[:, 5:40].mean(axis=1)
        assert set(np.argsort(c)[-3:]) == expected

    @pytest.mark.parametrize("cents", [-35, 35])
    def test_triad_chroma_detuned(self, cents):
        y = render_notes([NoteEvent(0.0, 1.5, p) for p in (60, 64, 67)], 1.5, SR, "piano", tuning_cents=cents)
        c = AudioFeatures(y).chroma[:, 5:40].mean(axis=1)
        assert set(np.argsort(c)[-3:]) == {0, 4, 7}

    def test_bass_chroma_sees_low_notes_only(self):
        # D2 as a pure tone (no harmonics reaching the treble range) + C5 piano
        y = render_notes([NoteEvent(0, 1.5, 38)], 1.5, SR, "sine") + render_notes([NoteEvent(0, 1.5, 72)], 1.5, SR)
        f = AudioFeatures(y)
        assert int(np.argmax(f.chroma_bass[:, 5:40].mean(axis=1))) == 2
        assert int(np.argmax(f.chroma_treble[:, 5:40].mean(axis=1))) == 0

    def test_chroma_energy_tracks_silence(self):
        y = np.concatenate([np.zeros(SR, np.float32), render_notes([NoteEvent(0, 1, 60)], 1.0, SR)])
        f = AudioFeatures(y)
        e = f.chroma_energy
        t = f.chroma_frame_times
        assert e[t < 0.8].max() < 0.05 and e[(t > 1.1) & (t < 1.6)].max() > 0.3


class TestHelpers:
    def test_sync_segments_median_and_mean(self):
        feat = np.array([[1, 1, 5, 2, 2, 2.0]])
        times = np.arange(6) * 1.0
        assert np.allclose(sync_segments(feat, times, np.array([0, 3, 6.0])), [[1, 2]])
        assert np.allclose(sync_segments(feat, times, np.array([0, 3, 6.0]), agg="mean"), [[7 / 3, 2]])

    def test_sync_segments_empty_segment_uses_next_frame(self):
        feat = np.arange(5.0)[None, :]
        out = sync_segments(feat, np.arange(5.0), np.array([0.0, 0.2, 0.4]))
        assert out.shape == (1, 2)

    def test_peak_value_near(self):
        env = np.array([0, 1, 5, 2, 0.0])
        assert peak_value_near(env, 0, 2) == 5
        assert peak_value_near(env, 4, 1) == 2
        assert peak_value_near(np.array([]), 0) == 0.0


# ---------------------------------------------------------------- rhythm
RHYTHM_CASES = [
    # (id, SongSpec kwargs, expected meter, allow tempo octave)
    ("4/4@75", dict(tempo=75), "4/4", False),
    ("4/4@90", dict(tempo=90), "4/4", False),
    ("4/4@100", dict(tempo=100), "4/4", False),
    ("4/4@120", dict(tempo=120), "4/4", False),
    ("4/4@140", dict(tempo=140), "4/4", False),
    ("4/4@170", dict(tempo=170), "4/4", False),
    ("3/4@100", dict(tempo=100, time_signature=TimeSignature(3, 4), chords=["C", "F", "G", "C"]), "3/4", False),
    ("3/4@150", dict(tempo=150, time_signature=TimeSignature(3, 4), chords=["C", "F", "G", "C"]), "3/4", False),
    ("6/8@60", dict(tempo=60, time_signature=TimeSignature(6, 8), chords=["C", "Am", "F", "G"]), "6/8", False),
    ("12/8@80", dict(tempo=80, time_signature=TimeSignature(12, 8), chords=["C", "Am", "F", "G"]), "12/8", False),
    ("lead-in", dict(tempo=120, lead_in=1.3), "4/4", False),
    ("jitter12ms", dict(tempo=110, jitter_ms=12), "4/4", False),
    ("accelerando", dict(tempo=100, tempo_end=120), "4/4", False),
    ("no-drums-block", dict(tempo=120, drums=None), "4/4", False),
    ("no-drums-arp", dict(tempo=120, drums=None, comp="arp"), "4/4", False),
    ("pluck-melody", dict(tempo=96, melody_timbre="pluck", comp="pulse"), "4/4", False),
    ("strum-eighth-bass", dict(tempo=128, comp="strum", bass="eighth"), "4/4", False),
    ("noise", dict(tempo=105, noise_db=-30), "4/4", False),
    # 60 BPM in 4/4 is genuinely ambiguous with 120 BPM (same bars, half-note beats); accept octave
    ("4/4@60", dict(tempo=60), "4/4", True),
]


@pytest.fixture(scope="module")
def rhythm_results(make_song):
    cache = {}

    def get(case_id):
        if case_id not in cache:
            _, kwargs, _, _ = next(c for c in RHYTHM_CASES if c[0] == case_id)
            song = make_song(**kwargs)
            cache[case_id] = (song, analyze_rhythm(AudioFeatures(song.mix, song.sr)))
        return cache[case_id]

    return get


@pytest.mark.parametrize("case_id,kwargs,meter,octave_ok", RHYTHM_CASES, ids=[c[0] for c in RHYTHM_CASES])
class TestRhythmGrid:
    def test_tempo(self, rhythm_results, case_id, kwargs, meter, octave_ok):
        song, r = rhythm_results(case_id)
        ref = kwargs["tempo"] if "tempo_end" not in kwargs else (kwargs["tempo"] + kwargs["tempo_end"]) / 2
        tol = 0.04 if "tempo_end" not in kwargs else 0.12
        assert tempo_match(r.tempo, ref, tol=tol, allow_octave=octave_ok), f"tempo {r.tempo:.1f} vs {ref}"

    def test_meter(self, rhythm_results, case_id, kwargs, meter, octave_ok):
        song, r = rhythm_results(case_id)
        if octave_ok and not tempo_match(r.tempo, kwargs["tempo"]):
            pytest.skip("tempo octave error: meter not comparable")
        assert str(r.time_signature) == meter

    def test_beats(self, rhythm_results, case_id, kwargs, meter, octave_ok):
        song, r = rhythm_results(case_id)
        if octave_ok and not tempo_match(r.tempo, kwargs["tempo"]):
            pytest.skip("tempo octave error")
        f = beat_f_measure(song.beat_times, r.grid.beat_times, t_max=song.duration - 1)
        assert f.f1 >= 0.9, f

    def test_downbeats(self, rhythm_results, case_id, kwargs, meter, octave_ok):
        song, r = rhythm_results(case_id)
        if octave_ok and not tempo_match(r.tempo, kwargs["tempo"]):
            pytest.skip("tempo octave error")
        f = beat_f_measure(song.downbeat_times, r.grid.downbeat_times(), t_max=song.duration - 1)
        assert f.f1 >= 0.8, f

    def test_grid_covers_song(self, rhythm_results, case_id, kwargs, meter, octave_ok):
        song, r = rhythm_results(case_id)
        g = r.grid
        assert g.beat_times[0] <= 0 and g.beat_times[-1] >= song.duration - 1e-6
        assert g.tick_of_time(0.0) >= -1e-6
        d = r.to_dict()
        assert d["time_signature"] == str(r.time_signature) and d["grid"]["beats_per_bar"] == g.beats_per_bar


class TestRhythmOptions:
    def test_time_signature_override(self, make_song):
        song = make_song(tempo=100)
        r = analyze_rhythm(AudioFeatures(song.mix), time_signature=TimeSignature(3, 4))
        assert str(r.time_signature) == "3/4" and r.grid.beats_per_bar == 3
        assert r.meter_confidence == 1.0

    def test_bpm_hint_resolves_octave(self, make_song):
        song = make_song(tempo=60)
        r = analyze_rhythm(AudioFeatures(song.mix), bpm_hint=60)
        assert tempo_match(r.tempo, 60)
        f = beat_f_measure(song.beat_times, r.grid.beat_times, t_max=song.duration - 1)
        assert f.f1 >= 0.9

    def test_subdivision_ternary_for_compound(self, make_song):
        song = make_song(tempo=60, time_signature=TimeSignature(6, 8), chords=["C", "Am", "F", "G"])
        r = analyze_rhythm(AudioFeatures(song.mix))
        assert r.subdivision == "ternary"

    def test_subdivision_binary_for_rock(self, make_song):
        r = analyze_rhythm(AudioFeatures(make_song(tempo=100).mix))
        assert r.subdivision == "binary"

    def test_tempo_candidates_sorted(self, make_song):
        r = analyze_rhythm(AudioFeatures(make_song(tempo=100).mix))
        scores = [c.score for c in r.tempo_candidates]
        assert scores == sorted(scores, reverse=True)
        assert 0 <= r.tempo_confidence <= 1 and 0 <= r.meter_confidence <= 1

    @pytest.mark.parametrize("skip_beats", [1, 2, 3])
    def test_downbeats_when_the_excerpt_starts_mid_bar(self, make_song, skip_beats):
        song = make_song(tempo=100, chords=["C", "F", "G", "Am"])
        cut = float(song.beat_times[skip_beats]) - 0.05
        y = song.mix[int(cut * song.sr):]
        r = analyze_rhythm(AudioFeatures(y, song.sr))
        ref = song.downbeat_times[song.downbeat_times > cut] - cut
        f = beat_f_measure(ref, r.grid.downbeat_times(), t_max=song.duration - cut - 1)
        assert f.f1 >= 0.8, f

    def test_bar_novelty_peaks_at_bar_lines_of_a_walking_bass(self):
        # the bass moves every beat (root, third, fifth, octave) and the root changes every bar
        roots, fpb = [0, 5, 7, 2, 0, 5, 7, 2], 10
        cols = []
        for r in roots:
            for step in (0, 4, 7, 12):
                c = np.zeros(12)
                c[(r + step) % 12] = 1.0
                cols += [c] * fpb
        chroma = np.array(cols).T
        times = np.arange(chroma.shape[1]) / fpb
        beats = np.arange(len(roots) * 4, dtype=float)
        nov = bar_novelty(chroma, times, beats, 4)
        assert nov[0] == 0.0
        inner = np.arange(4, beats.size - 4)
        phase_means = [nov[inner[(inner - ph) % 4 == 0]].mean() for ph in range(4)]
        assert int(np.argmax(phase_means)) == 0
        assert phase_means[0] > max(phase_means[1:]) + 0.15

    def test_downbeat_phase_trivial_bars(self, make_song):
        feats = AudioFeatures(make_song(tempo=100).mix)
        assert downbeat_phase(feats, np.arange(8) * 0.6, 1) == 0
        assert downbeat_phase(feats, np.array([0.5]), 4) == 0

    def test_refine_downbeat_follows_kicks_and_chord_changes(self):
        # even clicks on every beat: the audio alone does not say where bars start
        beats = 0.25 + 0.5 * np.arange(16)
        feats = AudioFeatures(_clicks(beats, duration=8.5))
        grid = BeatGrid(beats, 4, 0, TimeSignature(4, 4), 8.5)
        bars = beats[1::4]
        idx = refine_downbeat(feats, grid, kick_times=bars, chord_starts=bars[1:])
        assert idx % 4 == 1
        # no events at all: falls back to the audio cues, and a one-beat bar keeps its grid
        assert 0 <= refine_downbeat(feats, grid) < 4
        one = BeatGrid(beats, 1, 0, TimeSignature(1, 4), 8.5)
        assert refine_downbeat(feats, one, kick_times=bars) == 0

    def test_refine_bar_lines_moves_measure_one(self):
        beats = 0.25 + 0.5 * np.arange(16)
        feats = AudioFeatures(_clicks(beats, duration=8.5))
        grid = BeatGrid(beats, 4, 0, TimeSignature(4, 4), 8.5)
        drums = SourceTrack("drums", "drums",
                            drum_hits=[DrumHit(float(t), "kick", 100) for t in beats[2::4]])
        bass = SourceTrack("bass", "bass",
                           notes=[NoteEvent(float(t), float(t) + 1.5, 40) for t in beats[2::4]])
        chords = [ChordSegment(0.0, float(beats[2]), None), *[ChordSegment(float(t), float(t) + 2.0, None)
                                                                for t in beats[2::4]]]
        moved = refine_bar_lines(feats, grid, [drums, bass], chords)
        assert moved is not grid
        assert moved.beat_in_bar(2) == 0 and moved.beat_in_bar(6) == 0
        assert np.allclose(moved.beat_times, grid.beat_times)
        assert refine_bar_lines(feats, moved, [drums, bass], chords) is moved

    @staticmethod
    def _drum_grid(bpm, snare_every, offset=0, n=96, ts=TimeSignature(4, 4)):
        period = 60.0 / bpm
        beats = period * np.arange(n)
        hits = [DrumHit(float(t), "hihat", 60) for t in beats]
        hits += [DrumHit(float(beats[i]), "kick", 100) for i in range(offset, n, 2 * snare_every)]
        hits += [DrumHit(float(beats[i]), "snare", 100) for i in range(offset + snare_every, n, 2 * snare_every)]
        grid = BeatGrid(beats, ts.beats_per_bar, 0, ts, float(beats[-1]) + period)
        return grid, [SourceTrack("drums", "drums", drum_hits=hits)]

    @pytest.mark.parametrize("offset", [0, 1])
    def test_refine_tempo_level_halves_a_double_time_backbeat(self, offset):
        # read at 160 BPM, the snare lands on every fourth beat: the groove is 80 BPM, snare on 2 and 4
        grid, tracks = self._drum_grid(160, 2, offset)
        half = refine_tempo_level(grid, tracks)
        assert half.tempo == pytest.approx(80.0, rel=0.01)
        assert half.beats_per_bar == 4 and str(half.time_signature) == "4/4"
        kept = half.beat_times[(half.beat_times >= 0) & (half.beat_times < grid.duration - 1)]
        target = grid.beat_times[offset::2]  # the half the kicks and snares are on
        assert kept.size >= 40 and np.abs(kept[:, None] - target[None, :]).min(axis=1).max() < 1e-6

    @pytest.mark.parametrize("case", ["backbeat", "slow", "no drums", "triple"])
    def test_refine_tempo_level_keeps_the_grid(self, case):
        if case == "backbeat":  # snare on 2 and 4 at 160 BPM is a fast tempo, not a double-time reading
            grid, tracks = self._drum_grid(160, 1)
        elif case == "slow":
            grid, tracks = self._drum_grid(120, 2)
        elif case == "no drums":
            grid, _ = self._drum_grid(160, 2)
            tracks = []
        else:
            grid, tracks = self._drum_grid(160, 2, ts=TimeSignature(3, 4))
        assert refine_tempo_level(grid, tracks) is grid

    def test_refine_bpm_sharpens_a_coarse_tempo(self):
        # the tempogram's nearest bin to 150 BPM is ~152; a stiff tracker needs the exact tempo
        beats = 0.2 + 0.4 * np.arange(50)
        feats = AudioFeatures(_clicks(beats, duration=20.5))
        assert refine_bpm(feats.onset_env, SR, 152.4) == pytest.approx(150.0, abs=0.3)
        assert refine_bpm(feats.onset_env[:40], SR, 152.4) == 152.4  # too short to refine
        tracked = track_beats(feats.onset_env, SR, refine_bpm(feats.onset_env, SR, 152.4))
        assert beat_f_measure(beats, tracked, t_max=20.0).f1 >= 0.95

    def test_tempo_curve_only_for_a_gradual_change(self):
        n = 60 * SR // HOP
        steady = 0.5 * np.arange(100)
        assert tempo_curve(steady, n, SR) is None
        slipped = np.concatenate([steady[:50], steady[50:] + 0.25])  # one off-beat slip, same tempo
        assert tempo_curve(slipped, n, SR) is None
        assert tempo_curve(steady[:10], n, SR) is None
        periods = np.linspace(0.6, 0.5, 100)  # 100 -> 120 BPM
        curve = tempo_curve(np.concatenate([[0.0], np.cumsum(periods)]), n, SR)
        assert curve is not None and curve.shape == (n,)
        assert curve[0] == pytest.approx(100.0, rel=0.03) and curve[-1] == pytest.approx(120.0, rel=0.03)

    def test_silence_and_short_input(self):
        r = analyze_rhythm(AudioFeatures(np.zeros(SR * 3, dtype=np.float32)))
        assert r.tempo == 120.0 and r.tempo_confidence == 0.0
        r = analyze_rhythm(AudioFeatures(np.zeros(SR // 2, dtype=np.float32)))
        assert r.grid.measure_count >= 1
