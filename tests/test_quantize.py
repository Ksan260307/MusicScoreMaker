"""Quantization of performed timings onto the score grid (ticks; 12 per quarter note)."""

from __future__ import annotations

import numpy as np
import pytest

from msm.analysis.grid import TICKS_PER_QUARTER, BeatGrid
from msm.analysis.quantize import (NATURAL_STEP, QuantizeParams, QuantizeReport, choose_beat_steps, detect_swing,
                                   natural_step, quantize_chords, quantize_drums, quantize_notes, swing_warp,
                                   tuplet_step)
from msm.model import ChordSegment, DrumHit, NoteEvent, QChord, QNote
from msm.theory import Chord, TimeSignature

BPM = 120.0  # one beat = 0.5 s = 12 ticks -> 1 tick = 1/24 s


def g44(duration: float = 30.0, bpm: float = BPM) -> BeatGrid:
    return BeatGrid.from_tempo(bpm, duration)


def t_of(tick: float, bpm: float = BPM) -> float:
    return tick / TICKS_PER_QUARTER * 60.0 / bpm


def notes_at(ticks, dur_ticks=5, pitch=60, jitter_ms=0.0, rng=None, bpm=BPM) -> list[NoteEvent]:
    out = []
    for i, t in enumerate(ticks):
        j = (rng.normal(0, jitter_ms) / 1000.0) if rng is not None and jitter_ms else 0.0
        s = t_of(t, bpm) + j
        out.append(NoteEvent(max(0.0, s), s + t_of(dur_ticks, bpm), pitch + (i % 3), 90))
    return out


def ticks(qnotes) -> list[int]:
    return [n.tick for n in qnotes]


# ---------------------------------------------------------------------------
# grid steps
# ---------------------------------------------------------------------------

class TestSteps:
    def test_constants(self):
        assert TICKS_PER_QUARTER == 12 and NATURAL_STEP == 3

    @pytest.mark.parametrize("min_step,expected", [(3, 3), (6, 6), (12, 12), (5, 4), (1, 1), (24, 12)])
    def test_natural_step_simple(self, min_step, expected):
        assert natural_step(g44(), QuantizeParams(min_step=min_step)) == expected

    @pytest.mark.parametrize("min_step,expected", [(3, 3), (6, 6), (12, 9), (18, 18)])
    def test_natural_step_compound(self, min_step, expected):
        g = BeatGrid.from_tempo(60, 20, TimeSignature(6, 8))
        assert g.ticks_per_beat == 18
        assert natural_step(g, QuantizeParams(min_step=min_step)) == expected

    @pytest.mark.parametrize("ts,expected", [((4, 4), 4), ((3, 4), 4), ((2, 4), 4), ((6, 8), 9), ((12, 8), 9),
                                             ((9, 8), 9), ((2, 2), 8)])
    def test_tuplet_step(self, ts, expected):
        g = BeatGrid.from_tempo(80, 20, TimeSignature(*ts))
        assert tuplet_step(g) == expected


# ---------------------------------------------------------------------------
# straight material
# ---------------------------------------------------------------------------

class TestStraight:
    def test_eighths_and_sixteenths_exact(self):
        pos = [0, 6, 12, 15, 18, 21, 24, 30, 36, 39, 42, 48]
        q, rep = quantize_notes(notes_at(pos), g44())
        assert ticks(q) == pos
        assert rep.tuplet_beats == 0 and not rep.swing
        assert rep.max_abs_error_ms < 1.0

    @pytest.mark.parametrize("jitter", [5.0, 10.0, 15.0])
    def test_jittered_eighths(self, jitter, rng):
        pos = list(range(0, 96, 6))
        q, rep = quantize_notes(notes_at(pos, 4, jitter_ms=jitter, rng=rng), g44(), monophonic=True)
        assert ticks(q) == pos
        assert rep.tuplet_beats == 0
        assert rep.mean_abs_error_ms < 2.5 * jitter

    def test_durations_snapped(self):
        q, _ = quantize_notes([NoteEvent(0.0, t_of(11.4), 60), NoteEvent(t_of(12), t_of(12 + 5.2), 62)], g44(),
                              monophonic=False)
        assert [(n.tick, n.dur) for n in q] == [(0, 12), (12, 6)]

    def test_minimum_duration_is_one_step(self):
        q, _ = quantize_notes([NoteEvent(0.0, 0.01, 60)], g44())
        assert q[0].dur == NATURAL_STEP

    def test_coarser_min_step(self):
        q, rep = quantize_notes(notes_at([0, 3, 12, 21]), g44(), QuantizeParams(min_step=6))
        assert all(t % 6 == 0 for t in ticks(q)) and rep.tuplet_beats == 0

    def test_quarter_grid(self):
        q, _ = quantize_notes(notes_at([0, 5, 13, 30]), g44(), QuantizeParams(min_step=12))
        assert all(t % 12 == 0 for t in ticks(q))

    def test_negative_start_clamped(self):
        g = BeatGrid.from_tempo(BPM, 10, offset=1.0)  # measure 1 starts one bar earlier (pickup)
        q, _ = quantize_notes([NoteEvent(0.0, 0.2, 60)], g)
        assert q[0].tick >= 0

    def test_empty(self):
        q, rep = quantize_notes([], g44())
        assert q == [] and rep.n_events == 0

    def test_report_dict(self):
        _, rep = quantize_notes(notes_at([0, 6, 12]), g44())
        d = rep.to_dict()
        assert d["n_events"] == 3 and set(d) == {"n_events", "mean_abs_error_ms", "max_abs_error_ms",
                                                  "tuplet_beats", "swing"}
        assert isinstance(QuantizeReport().warnings, list)


# ---------------------------------------------------------------------------
# tuplets
# ---------------------------------------------------------------------------

class TestTuplets:
    def test_triplet_beat(self):
        pos = [0, 6, 12, 16, 20, 24, 30]
        q, rep = quantize_notes(notes_at(pos), g44(), monophonic=True)
        assert ticks(q) == pos and rep.tuplet_beats == 1

    def test_jittered_triplets(self, rng):
        pos = [0, 4, 8, 12, 16, 20, 24, 30, 36, 42]
        q, rep = quantize_notes(notes_at(pos, 3, jitter_ms=8, rng=rng), g44(), monophonic=True)
        assert ticks(q) == pos and rep.tuplet_beats == 2

    def test_lone_off_grid_onset_stays_natural(self):
        # a single onset at 1/3 of a beat inside straight material is more likely a late 16th
        q, rep = quantize_notes(notes_at([0, 6, 12, 16, 24, 30]), g44(), monophonic=True)
        assert 16 not in ticks(q) and 15 in ticks(q) and rep.tuplet_beats == 0

    def test_lone_onset_next_to_triplet_beat(self):
        # inside a triplet passage the same lone onset is read as a triplet
        q, rep = quantize_notes(notes_at([0, 4, 8, 12, 16, 24]), g44(), monophonic=True)
        assert ticks(q) == [0, 4, 8, 12, 16, 24] and rep.tuplet_beats == 2

    def test_ternary_feel_lowers_the_bar(self):
        notes = notes_at([0, 6, 12, 16, 24, 30])
        q_bin, _ = quantize_notes(notes, g44(), subdivision="binary", monophonic=True)
        q_ter, _ = quantize_notes(notes, g44(), subdivision="ternary", monophonic=True)
        assert 15 in ticks(q_bin) and 16 in ticks(q_ter)

    def test_tuplets_disabled(self):
        q, rep = quantize_notes(notes_at([0, 4, 8, 12]), g44(), QuantizeParams(allow_tuplets=False))
        assert all(t % 3 == 0 for t in ticks(q)) and rep.tuplet_beats == 0

    def test_triplet_note_min_duration_is_triplet_step(self):
        q, _ = quantize_notes(notes_at([0, 4, 8], dur_ticks=0.5), g44())
        assert [n.dur for n in q] == [4, 4, 4]

    def test_choose_beat_steps_direct(self):
        g = g44()
        steps = choose_beat_steps(np.array([0.0, 4.1, 7.9, 12.0, 18.0]), g)
        assert steps == {0: 4}
        assert choose_beat_steps(np.array([]), g) == {}

    def test_given_steps_are_used(self):
        q, rep = quantize_notes(notes_at([0, 6.5]), g44(), steps={0: 4})
        assert rep.tuplet_beats == 1 and ticks(q) == [0, 8]

    def test_run_of_lone_triplet_onsets(self):
        # quarter + eighth triplet (long-short) in consecutive beats: a triplet passage
        pos = [0, 8, 12, 20, 24, 32, 36, 44]
        q, rep = quantize_notes(notes_at(pos), g44(), QuantizeParams(swing="off"), monophonic=True)
        assert ticks(q) == pos and rep.tuplet_beats == 4


# ---------------------------------------------------------------------------
# swing
# ---------------------------------------------------------------------------

def swung(n_beats: int = 8, ratio: float = 2 / 3) -> list[NoteEvent]:
    out = []
    for b in range(n_beats):
        out.append(NoteEvent(t_of(12 * b), t_of(12 * b + 7), 60, 90))
        out.append(NoteEvent(t_of(12 * b + 12 * ratio), t_of(12 * b + 11.5), 62, 80))
    return out


class TestSwing:
    def test_swung_eighths_written_straight(self):
        q, rep = quantize_notes(swung(), g44(), monophonic=True)
        assert rep.swing
        assert ticks(q) == [6 * k for k in range(16)]
        assert rep.tuplet_beats == 0

    def test_swing_off_keeps_triplet_positions(self):
        q, rep = quantize_notes(swung(), g44(), QuantizeParams(swing="off"), monophonic=True)
        assert not rep.swing
        assert ticks(q)[:4] == [0, 8, 12, 20]

    def test_light_swing_ratio(self):
        q, rep = quantize_notes(swung(ratio=0.64), g44(), monophonic=True)
        assert rep.swing and ticks(q) == [6 * k for k in range(16)]

    def test_straight_eighths_not_swing(self):
        assert not detect_swing(np.arange(0, 96, 6, dtype=float), g44())

    def test_too_few_swung_notes(self):
        assert not detect_swing(np.array([0, 8, 12, 20.0]), g44())

    def test_triplets_are_not_swing(self):
        assert not detect_swing(np.array([b * 12 + o for b in range(8) for o in (0, 4, 8)], dtype=float), g44())

    def test_compound_meter_never_swings(self):
        g = BeatGrid.from_tempo(60, 20, TimeSignature(6, 8))
        assert not detect_swing(np.array([b * 18 + o for b in range(8) for o in (0, 12)], dtype=float), g)

    @pytest.mark.parametrize("r,expected", [(0, 0), (8, 6), (12, 12), (4, 3), (10, 9), (20, 18), (24, 24)])
    def test_swing_warp(self, r, expected):
        assert swing_warp(np.array([float(r)]), 12)[0] == pytest.approx(expected)

    def test_drums_swing(self):
        hits = [DrumHit(t_of(12 * b + o), "hihat", 80) for b in range(8) for o in (0, 8)]
        q, rep = quantize_drums(hits, g44())
        assert rep.swing and [h.tick for h in q] == [6 * k for k in range(16)]


# ---------------------------------------------------------------------------
# compound meter and tempo changes
# ---------------------------------------------------------------------------

class TestCompoundAndTempo:
    def test_six_eight_eighths(self, rng):
        g = BeatGrid.from_tempo(60, 20, TimeSignature(6, 8))  # felt beat = dotted quarter = 1 s
        notes = [NoteEvent(k / 3 + rng.normal(0, 0.01), k / 3 + 0.3, 60) for k in range(12)]
        q, rep = quantize_notes(notes, g, monophonic=True)
        assert ticks(q) == [6 * k for k in range(12)] and rep.tuplet_beats == 0

    def test_six_eight_duplets_as_dotted_eighths(self):
        # two notes per dotted-quarter beat fall on the 16th grid: written as dotted eighths
        g = BeatGrid.from_tempo(60, 20, TimeSignature(6, 8))
        notes = [NoteEvent(0.0, 0.45, 60), NoteEvent(0.5, 0.95, 62), NoteEvent(1.0, 1.3, 64), NoteEvent(1 + 1 / 3, 1.6, 65)]
        q, rep = quantize_notes(notes, g, monophonic=True)
        assert ticks(q) == [0, 9, 18, 24] and rep.tuplet_beats == 0

    def test_six_eight_duplets_on_eighth_grid(self):
        # with an eighth-note grid the same rhythm needs a duplet
        g = BeatGrid.from_tempo(60, 20, TimeSignature(6, 8))
        notes = [NoteEvent(0.0, 0.45, 60), NoteEvent(0.5, 0.95, 62), NoteEvent(1.0, 1.3, 64), NoteEvent(1 + 1 / 3, 1.6, 65)]
        q, rep = quantize_notes(notes, g, QuantizeParams(min_step=6), monophonic=True)
        assert ticks(q) == [0, 9, 18, 24] and rep.tuplet_beats == 1

    def test_three_four(self):
        g = BeatGrid.from_tempo(90, 20, TimeSignature(3, 4))
        pos = [0, 12, 24, 36, 42, 48]
        q, _ = quantize_notes(notes_at(pos, bpm=90), g, monophonic=True)
        assert ticks(q) == pos

    def test_accelerando_grid(self):
        # beats get shorter: notes on the beats must still land on beat ticks
        periods = np.linspace(0.6, 0.4, 40)
        beats = np.concatenate([[0.0], np.cumsum(periods)])
        g = BeatGrid(beats, 4, 0, TimeSignature(4, 4), float(beats[-1]))
        notes = [NoteEvent(float(beats[i]) + 0.004, float(beats[i]) + 0.2, 60) for i in range(0, 36, 1)]
        notes += [NoteEvent(float((beats[i] + beats[i + 1]) / 2), float(beats[i + 1]) - 0.01, 64) for i in range(0, 36, 2)]
        q, rep = quantize_notes(notes, g)
        on_beats = sorted({n.tick for n in q if n.pitch == 60})
        offbeats = sorted({n.tick for n in q if n.pitch == 64})
        assert on_beats == [12 * i for i in range(36)]
        assert offbeats == [12 * i + 6 for i in range(0, 36, 2)]
        assert rep.max_abs_error_ms < 10

    def test_from_tempo_with_offset(self):
        g = BeatGrid.from_tempo(BPM, 20, offset=0.25)  # first downbeat at 0.25 s
        q, _ = quantize_notes([NoteEvent(0.25 + 2.0, 2.6, 60)], g)
        assert q[0].tick % g.ticks_per_bar == 0


# ---------------------------------------------------------------------------
# cleanup
# ---------------------------------------------------------------------------

class TestCleanup:
    def test_monophonic_overlaps_cut(self):
        notes = [NoteEvent(0.0, t_of(10), 60), NoteEvent(t_of(6), t_of(12), 62)]
        q, _ = quantize_notes(notes, g44(), monophonic=True)
        assert [(n.tick, n.dur) for n in q] == [(0, 6), (6, 6)]

    def test_monophonic_small_gaps_closed(self):
        notes = [NoteEvent(0.0, t_of(4.6), 60), NoteEvent(t_of(6), t_of(11), 62)]
        q, _ = quantize_notes(notes, g44(), monophonic=True)
        assert q[0].end == q[1].tick

    def test_monophonic_rests_kept(self):
        notes = [NoteEvent(0.0, t_of(3), 60), NoteEvent(t_of(12), t_of(15), 62)]
        q, _ = quantize_notes(notes, g44(), monophonic=True)
        assert q[0].end == 3 and q[1].tick == 12

    def test_legato_disabled(self):
        notes = [NoteEvent(0.0, t_of(3), 60), NoteEvent(t_of(6), t_of(9), 62)]
        q, _ = quantize_notes(notes, g44(), QuantizeParams(legato_steps=0), monophonic=True)
        assert q[0].end == 3

    def test_monophonic_simultaneous_keeps_loudest(self):
        notes = [NoteEvent(0.0, 0.4, 60, 50), NoteEvent(0.005, 0.4, 67, 100), NoteEvent(0.0, 0.4, 64, 70)]
        q, _ = quantize_notes(notes, g44(), monophonic=True)
        assert [n.pitch for n in q] == [67]

    def test_duplicates_merged(self):
        notes = [NoteEvent(0.0, t_of(6), 60, 70), NoteEvent(0.01, t_of(12), 60, 100)]
        q, _ = quantize_notes(notes, g44())
        assert len(q) == 1 and q[0].dur == 12 and q[0].velocity == 100

    def test_same_pitch_overlap_trimmed(self):
        notes = [NoteEvent(0.0, t_of(18), 60), NoteEvent(t_of(12), t_of(24), 60)]
        q, _ = quantize_notes(notes, g44())
        assert [(n.tick, n.dur) for n in q] == [(0, 12), (12, 12)]

    def test_chord_ends_aligned(self):
        notes = [NoteEvent(0.0, t_of(23), 60), NoteEvent(0.0, t_of(24), 64), NoteEvent(0.0, t_of(25.6), 67)]
        q, _ = quantize_notes(notes, g44())
        assert {n.end for n in q} == {24}

    def test_chord_ends_far_apart_kept(self):
        notes = [NoteEvent(0.0, t_of(12), 48), NoteEvent(0.0, t_of(48), 60), NoteEvent(0.0, t_of(48), 64)]
        q, _ = quantize_notes(notes, g44())
        assert sorted(n.end for n in q) == [12, 48, 48]

    def test_polyphonic_voices_independent(self):
        notes = [NoteEvent(0.0, t_of(24), 48), NoteEvent(0.0, t_of(6), 72), NoteEvent(t_of(6), t_of(12), 74)]
        q, _ = quantize_notes(notes, g44())
        assert [(n.tick, n.dur, n.pitch) for n in q] == [(0, 24, 48), (0, 6, 72), (6, 6, 74)]

    def test_output_sorted(self, rng):
        notes = [NoteEvent(float(s), float(s) + 0.3, int(p)) for s, p in zip(rng.uniform(0, 10, 50), rng.integers(40, 80, 50))]
        q, _ = quantize_notes(notes, g44())
        assert [(n.tick, n.pitch) for n in q] == sorted((n.tick, n.pitch) for n in q)
        assert all(n.dur >= 1 for n in q)


# ---------------------------------------------------------------------------
# drums
# ---------------------------------------------------------------------------

class TestDrums:
    def test_rock_pattern(self, rng):
        hits = []
        for k in range(32):
            t = t_of(6 * k) + rng.normal(0, 0.006)
            hits.append(DrumHit(max(0.0, t), "hihat", 70))
            if k % 4 == 0:
                hits.append(DrumHit(max(0.0, t), "kick", 110))
            if k % 4 == 2:
                hits.append(DrumHit(max(0.0, t), "snare", 100))
        q, rep = quantize_drums(hits, g44())
        assert [h.tick for h in q if h.instrument == "hihat"] == [6 * k for k in range(32)]
        assert [h.tick for h in q if h.instrument == "kick"] == [24 * k for k in range(8)]
        assert [h.tick for h in q if h.instrument == "snare"] == [24 * k + 12 for k in range(8)]
        assert rep.n_events == len(hits) and not rep.swing

    def test_flam_deduplicated_loudest_kept(self):
        q, _ = quantize_drums([DrumHit(0.0, "snare", 60), DrumHit(0.012, "snare", 110)], g44())
        assert len(q) == 1 and q[0].velocity == 110

    def test_different_instruments_same_tick(self):
        q, _ = quantize_drums([DrumHit(0.0, "kick", 100), DrumHit(0.0, "crash", 100)], g44())
        assert sorted(h.instrument for h in q) == ["crash", "kick"]

    def test_sixteenth_triplet_fill(self):
        hits = [DrumHit(t_of(24 + 2 * k), "snare", 90) for k in range(6)]  # sextuplet? -> natural/tuplet grid
        q, _ = quantize_drums(hits, g44())
        assert len(q) >= 4 and all(h.tick >= 24 for h in q)

    def test_drum_triplets(self):
        hits = [DrumHit(t_of(t), "tom_mid", 90) for t in (0, 4, 8, 12, 16, 20)]
        q, rep = quantize_drums(hits, g44())
        assert [h.tick for h in q] == [0, 4, 8, 12, 16, 20] and rep.tuplet_beats == 2

    def test_empty(self):
        q, rep = quantize_drums([], g44())
        assert q == [] and rep.n_events == 0


# ---------------------------------------------------------------------------
# chords
# ---------------------------------------------------------------------------

def seg(a, b, sym):
    return ChordSegment(a, b, None if sym is None else Chord.parse(sym))


class TestChords:
    def test_boundaries_snapped_to_beats(self):
        q = quantize_chords([seg(0, 2.03, "C"), seg(2.03, 3.98, "G")], g44())
        assert [(c.tick, c.dur, c.label()) for c in q] == [(0, 48, "C"), (48, 48, "G")]

    def test_short_segment_absorbed(self):
        q = quantize_chords([seg(0, 2.02, "C"), seg(2.02, 2.2, "G"), seg(2.2, 4.0, "Am")], g44())
        labels = [c.label() for c in q]
        assert "G" not in labels and labels[0] == "C" and labels[-1] == "Am"
        assert sum(c.dur for c in q) == 96

    def test_identical_neighbours_merged(self):
        q = quantize_chords([seg(0, 1, "C"), seg(1, 2, "C"), seg(2, 3, "F")], g44())
        assert [(c.label(), c.dur) for c in q] == [("C", 48), ("F", 24)]

    def test_gap_filled_by_previous(self):
        q = quantize_chords([seg(0, 1.0, "C"), seg(2.0, 3.0, "F")], g44())
        assert [(c.tick, c.dur) for c in q] == [(0, 48), (48, 24)]

    def test_no_chord_segments(self):
        q = quantize_chords([seg(0, 2, None), seg(2, 4, "C")], g44())
        assert [c.label() for c in q] == ["N.C.", "C"]

    def test_contiguous_and_sorted(self, rng):
        cuts = np.sort(rng.uniform(0, 20, 30))
        syms = ["C", "G", "Am", "F", "Dm", "E7"]
        segs = [seg(float(a), float(b), syms[i % 6]) for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))]
        q = quantize_chords(segs, g44())
        for a, b in zip(q[:-1], q[1:]):
            assert a.tick + a.dur == b.tick and a.label() != b.label()
        assert all(c.tick % 12 == 0 and c.dur >= 12 for c in q[1:])

    def test_min_beats(self):
        q1 = quantize_chords([seg(0, 2, "C"), seg(2, 2.9, "G"), seg(2.9, 4, "F")], g44(), min_beats=1)
        q2 = quantize_chords([seg(0, 2, "C"), seg(2, 2.9, "G"), seg(2.9, 4, "F")], g44(), min_beats=3)
        assert "G" in [c.label() for c in q1] and "G" not in [c.label() for c in q2]

    def test_clipped_to_song(self):
        g = g44(duration=4.0)
        q = quantize_chords([seg(0, 10, "C")], g)
        assert q[-1].tick + q[-1].dur <= g.measure_count * g.ticks_per_bar

    def test_empty(self):
        assert quantize_chords([], g44()) == []

    def test_round_trip_dict(self):
        q = quantize_chords([seg(0, 2, "Cmaj7"), seg(2, 4, None)], g44())
        assert [QChord.from_dict(c.to_dict()).label() for c in q] == ["Cmaj7", "N.C."]


def test_qnote_end_and_list():
    n = QNote(12, 6, 60, 90)
    assert n.end == 18 and QNote.from_list(n.to_list()) == n
