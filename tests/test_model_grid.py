"""Data model serialisation and the beat grid (seconds <-> beats <-> ticks)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from msm.analysis.grid import TICKS_PER_QUARTER, BeatGrid, complete_beats
from msm.model import (
    DRUM_GM_NOTES,
    ChordSegment,
    DrumHit,
    NoteEvent,
    QChord,
    QDrumHit,
    QNote,
    SourceStats,
    SourceTrack,
    notes_to_array,
    sort_notes,
)
from msm.theory import Chord, Key, TimeSignature


# ---------------------------------------------------------------- model
class TestModel:
    def test_note_roundtrip(self):
        n = NoteEvent(1.23456, 2.5, 64, 99, 0.8765)
        m = NoteEvent.from_list(json.loads(json.dumps(n.to_list())))
        assert (m.start, m.end, m.pitch, m.velocity) == (pytest.approx(1.2346), 2.5, 64, 99)
        assert m.confidence == pytest.approx(0.8765, abs=1e-3)
        assert n.duration == pytest.approx(1.26544)

    def test_note_from_short_list(self):
        n = NoteEvent.from_list([0, 1, 60])
        assert n.velocity == 80 and n.confidence == 1.0

    def test_drum_hit_roundtrip(self):
        h = DrumHit(0.5, "snare", 100)
        assert DrumHit.from_list(h.to_list()) == h
        assert DrumHit.from_list([1.0, "kick"]).velocity == 90

    def test_gm_drum_map(self):
        assert DRUM_GM_NOTES["kick"] == 36 and DRUM_GM_NOTES["snare"] == 38 and DRUM_GM_NOTES["hihat"] == 42
        assert len(set(DRUM_GM_NOTES.values())) == len(DRUM_GM_NOTES)

    def test_chord_segment_roundtrip(self):
        seg = ChordSegment(0.0, 2.0, Chord(10, "maj7", 5), 0.75)
        d = json.loads(json.dumps(seg.to_dict(Key(5, "major"))))
        assert d["label"] == "Bbmaj7/F"
        back = ChordSegment.from_dict(d)
        assert back.chord == seg.chord and back.start == 0.0 and back.end == 2.0

    def test_no_chord_segment(self):
        seg = ChordSegment(1.0, 2.0, None)
        assert seg.label() == "N"
        assert ChordSegment.from_dict(seg.to_dict()).chord is None

    def test_quantized_roundtrips(self):
        q = QNote(12, 6, 60, 70)
        assert QNote.from_list(q.to_list()) == q and q.end == 18
        assert QNote.from_list([0, 3, 40]).velocity == 80
        d = QDrumHit(24, "hihat", 50)
        assert QDrumHit.from_list(d.to_list()) == d
        c = QChord(0, 48, Chord.parse("F#m7"))
        assert QChord.from_dict(json.loads(json.dumps(c.to_dict()))) == c
        assert QChord(0, 12, None).label() == "N.C."

    def test_source_track_roundtrip(self):
        t = SourceTrack("bass", "bass", notes=[NoteEvent(0, 1, 40)], label="ベース", stem="bass", engine="bp",
                        derived=True, q_notes=[QNote(0, 12, 40)], quantize_report={"swing": False})
        t.stats = SourceStats(active_ratio=0.5, note_count=1, pitch_min=40, pitch_max=40, pitch_median=40.0)
        d = json.loads(json.dumps(t.to_dict(), ensure_ascii=False))
        back = SourceTrack.from_dict(d)
        assert back.to_dict() == t.to_dict()
        assert back.derived and back.q_notes[0] == QNote(0, 12, 40)

    def test_drum_track_roundtrip(self):
        t = SourceTrack("drums", "drums", drum_hits=[DrumHit(0.0, "kick")], q_drum_hits=[QDrumHit(0, "kick")])
        assert SourceTrack.from_dict(t.to_dict()).q_drum_hits == t.q_drum_hits

    def test_notes_array_and_sort(self):
        notes = [NoteEvent(1, 2, 60), NoteEvent(0, 1, 64), NoteEvent(0, 0.5, 60)]
        arr = notes_to_array(notes)
        assert arr.shape == (3, 4)
        assert notes_to_array([]).shape == (0, 4)
        assert [(n.start, n.pitch) for n in sort_notes(notes)] == [(0, 60), (0, 64), (1, 60)]


# ---------------------------------------------------------------- complete_beats
class TestCompleteBeats:
    def test_extends_both_ends(self):
        beats = np.arange(1.0, 5.0, 0.5)
        out = complete_beats(beats, 7.0)
        assert out[0] <= 0 and out[-1] >= 7.0
        assert np.allclose(np.diff(out), 0.5)

    def test_already_covering(self):
        beats = np.arange(-0.5, 10.5, 0.5)
        out = complete_beats(beats, 10.0)
        assert out[0] == -0.5 and np.isclose(out[-1], 10.0)

    def test_uses_local_edge_period(self):
        beats = np.concatenate([np.arange(1.0, 3.0, 0.5), 3.0 + np.arange(1, 6) * 0.4])
        out = complete_beats(beats, 6.0)
        assert np.isclose(out[1] - out[0], 0.5)
        assert np.isclose(out[-1] - out[-2], 0.4)

    def test_dedupes_and_sorts(self):
        out = complete_beats(np.array([2.0, 1.0, 1.0, 1.5]), 2.5)
        assert np.all(np.diff(out) > 0)

    def test_needs_two_beats(self):
        with pytest.raises(ValueError):
            complete_beats(np.array([1.0]), 4.0)


# ---------------------------------------------------------------- BeatGrid
class TestBeatGrid:
    def test_constant_tempo_mapping(self):
        g = BeatGrid.from_tempo(120, 10.0)
        assert g.tempo == pytest.approx(120)
        assert g.ticks_per_beat == TICKS_PER_QUARTER
        assert g.tick_of_time(0.5) == pytest.approx(12)
        assert g.tick_of_time(2.0) == pytest.approx(48)
        assert g.time_of_tick(48) == pytest.approx(2.0)
        assert g.measure_count == 5
        assert np.allclose(g.downbeat_times(), [0, 2, 4, 6, 8, 10])

    @pytest.mark.parametrize("bpm", [60, 87.5, 120, 200])
    @pytest.mark.parametrize("ts", ["4/4", "3/4", "6/8", "2/2", "12/8"])
    def test_tick_time_inverse(self, bpm, ts):
        g = BeatGrid.from_tempo(bpm, 20.0, TimeSignature.parse(ts), offset=0.3)
        t = np.linspace(-0.5, 21.0, 200)
        assert np.allclose(g.time_of_tick(g.tick_of_time(t)), t)

    def test_offset_is_a_bar_line(self):
        g = BeatGrid.from_tempo(100, 10.0, offset=1.2)
        # the bar before the first downbeat is kept as measure 1 (pickup), so ticks stay >= 0
        assert g.tick_of_time(1.2) % g.ticks_per_bar == pytest.approx(0)
        assert g.tick_of_time(0.0) >= 0
        assert g.tick_of_time(1.2) - g.tick_of_time(0.6) == pytest.approx(12)
        g.trim_leading(1.2)
        assert g.tick_of_time(1.2) == pytest.approx(0)

    def test_compound_meter_ticks(self):
        g = BeatGrid.from_tempo(60, 12.0, TimeSignature(6, 8))  # dotted quarter = 1 s
        assert g.ticks_per_beat == 18 and g.ticks_per_bar == 36
        assert g.tick_of_time(1.0) == pytest.approx(18)
        assert g.quarter_tempo == pytest.approx(90)
        assert g.measure_count == 6

    def test_cut_time_ticks(self):
        g = BeatGrid.from_tempo(60, 8.0, TimeSignature(2, 2))
        assert g.ticks_per_beat == 24 and g.ticks_per_bar == 48

    def test_tempo_drift_follows_beats(self):
        # accelerando: periods shrink from 0.6 to 0.4 s
        periods = np.linspace(0.6, 0.4, 30)
        beats = np.concatenate([[0.0], np.cumsum(periods)])
        g = BeatGrid(beats, 4, 0, TimeSignature(), float(beats[-1]))
        for i in (3, 10, 25):
            assert g.tick_of_time(beats[i]) == pytest.approx(12 * i)
            mid = (beats[i] + beats[i + 1]) / 2
            assert g.tick_of_time(mid) == pytest.approx(12 * i + 6)
        assert 100 < g.tempo < 150

    def test_extrapolates_outside_beats(self):
        g = BeatGrid(np.array([1.0, 1.5, 2.0]), 4, 0, TimeSignature(), 3.0)
        assert g.beat_position(0.5) == pytest.approx(-1)
        assert g.beat_position(3.0) == pytest.approx(4)
        assert g.time_of_beat(-2) == pytest.approx(0.0)

    def test_downbeat_phase_sets_origin(self):
        beats = np.arange(0, 10, 0.5)
        g = BeatGrid(beats, 4, downbeat_index=2)
        assert g.origin_index == -2  # measure 1 starts two beats before the first beat (pickup)
        assert g.beat_in_bar(2) == 0 and g.beat_in_bar(3) == 1 and g.beat_in_bar(0) == 2

    def test_trim_leading(self):
        g = BeatGrid.from_tempo(120, 20.0)  # bars every 2 s
        g.trim_leading(4.5)
        assert g.tick_of_time(4.0) == pytest.approx(0)
        g2 = BeatGrid.from_tempo(120, 20.0)
        g2.trim_leading(3.97)  # within tolerance of the next bar line -> that bar is measure 1
        assert g2.tick_of_time(4.0) == pytest.approx(0)

    def test_with_meter(self):
        g = BeatGrid.from_tempo(120, 12.0)
        g3 = g.with_meter(TimeSignature(3, 4))
        assert g3.beats_per_bar == 3 and g3.ticks_per_bar == 36
        assert np.allclose(g3.beat_times, g.beat_times)

    def test_scaled_double_and_half(self):
        g = BeatGrid.from_tempo(60, 16.0)
        d = g.scaled(2)
        assert d.tempo == pytest.approx(120)
        assert np.allclose(d.beat_times[::2], g.beat_times)
        h = d.scaled(0.5)
        assert h.tempo == pytest.approx(60)
        assert h.beat_times[0] <= 0 and h.beat_times[-1] >= 16.0
        with pytest.raises(ValueError):
            g.scaled(3)

    def test_validation(self):
        with pytest.raises(ValueError):
            BeatGrid(np.array([0.0]))
        with pytest.raises(ValueError):
            BeatGrid(np.array([0.0, 1.0, 1.0]))

    def test_dict_roundtrip(self):
        g = BeatGrid.from_tempo(96, 15.0, TimeSignature(6, 8), offset=0.25)
        g.trim_leading(3.0)
        d = json.loads(json.dumps(g.to_dict()))
        back = BeatGrid.from_dict(d)
        assert back.origin_index == g.origin_index
        assert back.time_signature.numerator == 6
        t = np.linspace(0, 15, 50)
        assert np.allclose(back.tick_of_time(t), g.tick_of_time(t), atol=1e-3)
        assert d["measure_count"] == g.measure_count and d["ticks_per_beat"] == 18

    def test_measure_start_times_monotonic(self):
        g = BeatGrid.from_tempo(133, 30.0, TimeSignature(3, 4), offset=0.7)
        ms = g.measure_start_times()
        assert np.all(np.diff(ms) > 0)
        assert np.allclose(np.diff(ms), 3 * 60 / 133)
