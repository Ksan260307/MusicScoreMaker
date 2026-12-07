"""Evaluation metrics (used as accuracy thresholds everywhere) and the synthetic song generator."""

from __future__ import annotations

import numpy as np
import pytest

from msm.evaluation import (
    beat_f_measure,
    chord_accuracy,
    drum_prf,
    event_prf,
    key_score,
    note_prf,
    tempo_match,
)
from msm.model import ChordSegment, DrumHit, NoteEvent
from msm.synth import SR, SongSpec, build_song, drum, render_drums, render_notes, tone
from msm.theory import Chord, Key, TimeSignature


def N(s, e, p):
    return NoteEvent(s, e, p)


# ---------------------------------------------------------------- metrics
class TestNotePRF:
    def test_perfect(self):
        ref = [N(0, 1, 60), N(1, 2, 62)]
        r = note_prf(ref, list(ref))
        assert (r.precision, r.recall, r.f1, r.matches) == (1.0, 1.0, 1.0, 2)

    def test_onset_tolerance(self):
        ref = [N(1.0, 2.0, 60)]
        assert note_prf(ref, [N(1.049, 2, 60)]).f1 == 1.0
        assert note_prf(ref, [N(1.051, 2, 60)]).f1 == 0.0
        assert note_prf(ref, [N(1.08, 2, 60)], onset_tol=0.1).f1 == 1.0

    def test_pitch_mismatch_and_tolerance(self):
        ref = [N(0, 1, 60)]
        assert note_prf(ref, [N(0, 1, 61)]).f1 == 0.0
        assert note_prf(ref, [N(0, 1, 61)], pitch_tol=1).f1 == 1.0

    def test_octave_invariant(self):
        ref = [N(0, 1, 60)]
        assert note_prf(ref, [N(0, 1, 72)]).f1 == 0.0
        assert note_prf(ref, [N(0, 1, 72)], octave_invariant=True).f1 == 1.0

    def test_offset_criterion(self):
        ref = [N(0, 1.0, 60)]
        assert note_prf(ref, [N(0, 1.15, 60)], offset_ratio=0.2).f1 == 1.0
        assert note_prf(ref, [N(0, 1.5, 60)], offset_ratio=0.2).f1 == 0.0

    def test_one_to_one_matching(self):
        ref = [N(0, 1, 60)]
        r = note_prf(ref, [N(0, 1, 60), N(0.01, 1, 60)])
        assert r.matches == 1 and r.precision == 0.5 and r.recall == 1.0

    def test_optimal_assignment(self):
        # greedy nearest matching would fail here; maximum matching must find 2 pairs
        ref = [N(0.00, 1, 60), N(0.06, 1, 60)]
        est = [N(0.03, 1, 60), N(0.10, 1, 60)]
        assert note_prf(ref, est).matches == 2

    def test_empty(self):
        assert note_prf([], []).f1 == 0.0 or note_prf([], []).precision == 1.0
        assert note_prf([N(0, 1, 60)], []).recall == 0.0
        assert note_prf([], [N(0, 1, 60)]).precision == 0.0

    def test_onset_error_reported(self):
        r = note_prf([N(1, 2, 60)], [N(1.02, 2, 60)])
        assert r.mean_abs_onset_error == pytest.approx(0.02)


class TestEventMetrics:
    def test_event_prf(self):
        r = event_prf([1, 2, 3], [1.01, 2.2, 3.0], tol=0.05)
        assert r.matches == 2 and r.precision == pytest.approx(2 / 3)

    def test_beat_f_measure_window(self):
        ref = np.arange(0, 10, 0.5)
        assert beat_f_measure(ref, ref + 0.06).f1 == 1.0
        assert beat_f_measure(ref, ref + 0.08).f1 == 0.0
        assert beat_f_measure(ref, ref[::2]).recall == pytest.approx(0.5)

    def test_beat_f_measure_range(self):
        ref = np.arange(0, 10, 0.5)
        est = ref[ref >= 5]
        assert beat_f_measure(ref, est, t_min=5).f1 == 1.0

    @pytest.mark.parametrize("est,ref,ok,ok_oct", [
        (120, 120, True, True), (123, 120, True, True), (126, 120, False, False), (60, 120, False, True),
        (240, 120, False, True), (40, 120, False, True), (90, 120, False, False),
    ])
    def test_tempo_match(self, est, ref, ok, ok_oct):
        assert tempo_match(est, ref) == ok
        assert tempo_match(est, ref, allow_octave=True) == ok_oct

    @pytest.mark.parametrize("est,score", [
        (Key(0, "major"), 1.0), (Key(7, "major"), 0.5), (Key(5, "major"), 0.5), (Key(9, "minor"), 0.3),
        (Key(0, "minor"), 0.2), (Key(2, "major"), 0.0), (Key(4, "minor"), 0.0),
    ])
    def test_key_score(self, est, score):
        assert key_score(est, Key(0, "major")) == score

    def test_drum_prf_merges_open_hat(self):
        ref = [DrumHit(0, "hihat"), DrumHit(0.5, "hihat_open"), DrumHit(0, "kick")]
        est = [DrumHit(0.01, "hihat_open"), DrumHit(0.5, "hihat"), DrumHit(0.02, "kick")]
        r = drum_prf(ref, est)
        assert r["hihat"].f1 == 1.0 and r["kick"].f1 == 1.0


class TestChordAccuracy:
    REF = [ChordSegment(0, 2, Chord.parse("C")), ChordSegment(2, 4, Chord.parse("G7")),
           ChordSegment(4, 6, Chord.parse("Am7")), ChordSegment(6, 8, None)]

    def test_perfect(self):
        for mode in ("root", "majmin", "triad", "sevenths", "exact"):
            assert chord_accuracy(self.REF, self.REF, mode) == pytest.approx(1.0)

    def test_majmin_ignores_sevenths(self):
        est = [ChordSegment(0, 2, Chord.parse("C")), ChordSegment(2, 4, Chord.parse("G")),
               ChordSegment(4, 6, Chord.parse("Am")), ChordSegment(6, 8, None)]
        assert chord_accuracy(self.REF, est, "majmin") == pytest.approx(1.0)
        assert chord_accuracy(self.REF, est, "sevenths") == pytest.approx(0.5, abs=0.01)

    def test_half_wrong(self):
        est = [ChordSegment(0, 4, Chord.parse("C")), ChordSegment(4, 8, Chord.parse("F"))]
        assert chord_accuracy(self.REF, est, "majmin") == pytest.approx(0.25, abs=0.01)

    def test_root_mode(self):
        est = [ChordSegment(0, 2, Chord.parse("Cm")), ChordSegment(2, 4, Chord.parse("Gsus4")),
               ChordSegment(4, 6, Chord.parse("A")), ChordSegment(6, 8, None)]
        assert chord_accuracy(self.REF, est, "root") == pytest.approx(1.0)
        assert chord_accuracy(self.REF, est, "majmin") < 0.6

    def test_exact_checks_bass(self):
        est = [ChordSegment(0, 2, Chord.parse("C/E"))] + self.REF[1:]
        assert chord_accuracy(self.REF, est, "exact") == pytest.approx(0.75, abs=0.01)
        assert chord_accuracy(self.REF, est, "majmin") == pytest.approx(1.0)

    def test_uncovered_estimate_counts_wrong(self):
        assert chord_accuracy(self.REF, []) == 0.0


# ---------------------------------------------------------------- synth
class TestSynth:
    @pytest.mark.parametrize("timbre", ["piano", "pluck", "bass", "organ", "saw", "voice", "sine", "epiano"])
    def test_tone_pitch(self, timbre):
        y = tone(57, 1.0, SR, timbre)  # A3 = 220 Hz
        assert y.dtype == np.float32 and y.size == SR
        assert np.max(np.abs(y)) <= 1.0 and np.max(np.abs(y)) > 0.01
        spec = np.abs(np.fft.rfft(y * np.hanning(y.size)))
        freqs = np.fft.rfftfreq(y.size, 1 / SR)
        band = (freqs > 100) & (freqs < 1000)
        peak = freqs[band][np.argmax(spec[band])]
        ratio = peak / 220.0  # the strongest partial is a harmonic of A3 (formants may favour an upper one)
        assert round(ratio) >= 1 and abs(ratio - round(ratio)) < 0.03 * round(ratio)

    def test_tuning_offset(self):
        y = tone(69, 1.0, SR, "sine", tuning_cents=50)
        spec = np.abs(np.fft.rfft(y * np.hanning(y.size)))
        peak = np.fft.rfftfreq(y.size, 1 / SR)[np.argmax(spec)]
        assert peak == pytest.approx(440 * 2 ** (50 / 1200), rel=0.004)

    @pytest.mark.parametrize("inst", ["kick", "snare", "hihat", "hihat_open", "crash", "tom_low", "tom_mid",
                                      "tom_high", "ride"])
    def test_drum_sounds(self, inst):
        y = drum(inst, SR)
        assert y.size > 0 and np.all(np.isfinite(y)) and np.max(np.abs(y)) > 0.05

    def test_render_notes_and_drums(self):
        y = render_notes([NoteEvent(0.5, 1.0, 60)], 2.0, SR)
        assert y.size == 2 * SR
        assert np.abs(y[: int(0.45 * SR)]).max() < 1e-4  # silent before the onset
        d = render_drums([DrumHit(-0.01, "kick"), DrumHit(1.0, "snare")], 2.0, SR)
        assert d.size == 2 * SR and np.abs(d).max() > 0.05

    def test_deterministic(self):
        a = build_song(SongSpec(seed=3, jitter_ms=5))
        b = build_song(SongSpec(seed=3, jitter_ms=5))
        assert np.array_equal(a.mix, b.mix)
        c = build_song(SongSpec(seed=4, jitter_ms=5))
        assert not np.array_equal(a.mix, c.mix)

    def test_song_ground_truth_consistent(self, default_song):
        s = default_song
        assert s.mix.size == pytest.approx(s.duration * s.sr)
        assert set(s.stems) >= {"melody", "comp", "bass", "drums"}
        assert np.max(np.abs(s.mix)) <= 1.0
        period = 60 / s.spec.tempo
        assert np.allclose(np.diff(s.beat_times[:8]), period, atol=1e-6)
        assert len(s.chords) == len(s.spec.chords) * s.spec.repeats
        for seg in s.chords:
            assert seg.end > seg.start
        for kind in ("melody", "bass", "comp"):
            for n in s.notes[kind]:
                assert 0 <= n.start < n.end <= s.duration + 1e-6

    def test_chords_follow_bars(self):
        s = build_song(SongSpec(tempo=120, chords=["C G/B", "Am"], repeats=1))
        labels = [c.chord.symbol() for c in s.chords]
        assert labels == ["C", "G/B", "Am"]
        assert s.chords[1].start == pytest.approx(1.0) and s.chords[2].start == pytest.approx(2.0)

    @pytest.mark.parametrize("ts,style", [((4, 4), "rock"), ((3, 4), "waltz"), ((6, 8), "compound")])
    def test_drum_patterns(self, ts, style):
        s = build_song(SongSpec(tempo=90, time_signature=TimeSignature(*ts), repeats=1))
        insts = {h.instrument for h in s.drum_hits}
        assert {"kick", "snare", "hihat"} <= insts
        kicks = np.array([h.time for h in s.drum_hits if h.instrument == "kick"])
        for db in s.downbeat_times[:-1]:  # every bar starts with a kick
            assert np.min(np.abs(kicks - db)) < 1e-6

    def test_lead_in_and_tempo_change(self):
        s = build_song(SongSpec(tempo=100, tempo_end=130, lead_in=1.0, repeats=1))
        assert s.beat_times[0] == pytest.approx(1.0)
        p = np.diff(s.beat_times)
        assert p[0] > p[-1]

    def test_no_drums_no_bass(self):
        s = build_song(SongSpec(drums=None, bass=None, melody=None))
        assert not s.drum_hits and not s.notes["bass"] and not s.notes["melody"]

    def test_noise(self):
        s = build_song(SongSpec(noise_db=-30, repeats=1))
        clean = build_song(SongSpec(repeats=1))
        assert not np.allclose(s.mix, clean.mix)
