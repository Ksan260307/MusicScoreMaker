"""Engraving rules: note values, metrical splitting, ties, tuplets, rests, beams, spelling, accidentals."""

from __future__ import annotations

import numpy as np
import pytest

from msm.score.model import Event
from msm.score.notation import (AccidentalState, MeterContext, chord_root_spelling, key_signature_alters,
                                layout_voice, natural_value, normalize_events, spell_pitch)
from msm.theory import Chord, Key, TimeSignature


def ctx(ts: str) -> MeterContext:
    return MeterContext.of(TimeSignature.parse(ts))


def lay(events, ts="4/4", measures=1, fill=True):
    return layout_voice(events, ctx(ts), measures, fill_empty=fill)


def summary(measure):
    """[(start, dur, 'N'|'R', type, dots, tuplet?)]"""
    return [(p.start, p.dur, "R" if p.is_rest else "N", p.type, p.dots, bool(p.tuplet)) for p in measure]


# ----------------------------------------------------------------------------- values and levels
@pytest.mark.parametrize("dur,expected", [
    (48, ("whole", 0)), (72, ("whole", 1)), (24, ("half", 0)), (36, ("half", 1)), (12, ("quarter", 0)),
    (18, ("quarter", 1)), (6, ("eighth", 0)), (9, ("eighth", 1)), (3, ("16th", 0)), (96, ("breve", 0)),
    (5, None), (30, None), (4, None), (15, None), (60, None),
])
def test_natural_value(dur, expected):
    assert natural_value(dur) == expected


@pytest.mark.parametrize("ts,levels", [
    ("4/4", {0: 0, 24: 1, 12: 2, 36: 2, 6: 3, 3: 4, 4: 5}),
    ("3/4", {0: 0, 12: 2, 24: 2, 6: 3, 9: 4}),
    ("6/8", {0: 0, 18: 2, 6: 3, 12: 3, 24: 3, 3: 4}),
    ("12/8", {0: 0, 36: 1, 18: 2, 54: 2, 6: 3}),
    ("2/2", {0: 0, 24: 2, 12: 3, 6: 4}),
    ("2/4", {0: 0, 12: 2, 6: 3}),
])
def test_metrical_levels(ts, levels):
    c = ctx(ts)
    for offset, level in levels.items():
        assert c.level(offset) == level, (ts, offset)


def test_meter_properties():
    assert ctx("4/4").bar == 48 and ctx("3/4").bar == 36 and ctx("6/8").bar == 36 and ctx("12/8").bar == 72
    assert ctx("4/4").triplet_unit == 4 and ctx("6/8").triplet_unit is None and ctx("3/8").triplet_unit == 2
    assert ctx("2/2").triplet_unit == 8
    assert ctx("4/4").half_bar == 24 and ctx("3/4").half_bar is None and ctx("12/8").half_bar == 36
    assert ctx("3/8").beam_group == 18 and ctx("6/8").beam_group == 18 and ctx("4/4").beam_group == 12


# ----------------------------------------------------------------------------- splitting
LAYOUT_CASES = [
    # 4/4
    ("4/4", [(0, 48)], [(0, 48, "N", "whole", 0, False)]),
    ("4/4", [(0, 36)], [(0, 36, "N", "half", 1, False), (36, 12, "R", "quarter", 0, False)]),
    ("4/4", [(12, 24)], [(0, 12, "R", "quarter", 0, False), (12, 12, "N", "quarter", 0, False),
                         (24, 12, "N", "quarter", 0, False), (36, 12, "R", "quarter", 0, False)]),
    ("4/4", [(24, 24)], [(0, 24, "R", "half", 0, False), (24, 24, "N", "half", 0, False)]),
    ("4/4", [(0, 18), (18, 6)], [(0, 18, "N", "quarter", 1, False), (18, 6, "N", "eighth", 0, False),
                                 (24, 24, "R", "half", 0, False)]),
    ("4/4", [(6, 12), (18, 6)], [(0, 6, "R", "eighth", 0, False), (6, 12, "N", "quarter", 0, False),
                                 (18, 6, "N", "eighth", 0, False), (24, 24, "R", "half", 0, False)]),
    ("4/4", [(18, 12)], [(0, 12, "R", "quarter", 0, False), (12, 6, "R", "eighth", 0, False),
                         (18, 6, "N", "eighth", 0, False), (24, 6, "N", "eighth", 0, False),
                         (30, 6, "R", "eighth", 0, False), (36, 12, "R", "quarter", 0, False)]),
    ("4/4", [(0, 3), (3, 6), (9, 3), (12, 9), (21, 3)],
     [(0, 3, "N", "16th", 0, False), (3, 6, "N", "eighth", 0, False), (9, 3, "N", "16th", 0, False),
      (12, 9, "N", "eighth", 1, False), (21, 3, "N", "16th", 0, False), (24, 24, "R", "half", 0, False)]),
    ("4/4", [(0, 4), (4, 4), (8, 4)], [(0, 4, "N", "eighth", 0, True), (4, 4, "N", "eighth", 0, True),
                                       (8, 4, "N", "eighth", 0, True), (12, 12, "R", "quarter", 0, False),
                                       (24, 24, "R", "half", 0, False)]),
    ("4/4", [(0, 8), (8, 4)], [(0, 8, "N", "quarter", 0, True), (8, 4, "N", "eighth", 0, True),
                               (12, 12, "R", "quarter", 0, False), (24, 24, "R", "half", 0, False)]),
    ("4/4", [(30, 6)], [(0, 24, "R", "half", 0, False), (24, 6, "R", "eighth", 0, False),
                        (30, 6, "N", "eighth", 0, False), (36, 12, "R", "quarter", 0, False)]),
    ("4/4", [(3, 3)], [(0, 3, "R", "16th", 0, False), (3, 3, "N", "16th", 0, False),
                       (6, 6, "R", "eighth", 0, False), (12, 12, "R", "quarter", 0, False),
                       (24, 24, "R", "half", 0, False)]),
    # 3/4
    ("3/4", [(0, 36)], [(0, 36, "N", "half", 1, False)]),
    ("3/4", [(12, 24)], [(0, 12, "R", "quarter", 0, False), (12, 24, "N", "half", 0, False)]),
    ("3/4", [(24, 12)], [(0, 12, "R", "quarter", 0, False), (12, 12, "R", "quarter", 0, False),
                         (24, 12, "N", "quarter", 0, False)]),
    # 6/8
    ("6/8", [(0, 36)], [(0, 36, "N", "half", 1, False)]),
    ("6/8", [(0, 24)], [(0, 18, "N", "quarter", 1, False), (18, 6, "N", "eighth", 0, False),
                        (24, 12, "R", "quarter", 0, False)]),
    ("6/8", [(12, 12)], [(0, 12, "R", "quarter", 0, False), (12, 6, "N", "eighth", 0, False),
                         (18, 6, "N", "eighth", 0, False), (24, 12, "R", "quarter", 0, False)]),
    ("6/8", [(0, 9), (9, 9)], [(0, 9, "N", "eighth", 1, False), (9, 9, "N", "eighth", 1, False),
                               (18, 18, "R", "quarter", 1, False)]),
    ("6/8", [(0, 12), (12, 6), (18, 18)], [(0, 12, "N", "quarter", 0, False), (12, 6, "N", "eighth", 0, False),
                                           (18, 18, "N", "quarter", 1, False)]),
    # 12/8
    ("12/8", [(0, 36), (36, 36)], [(0, 36, "N", "half", 1, False), (36, 36, "N", "half", 1, False)]),
    ("12/8", [(18, 36)], [(0, 18, "R", "quarter", 1, False), (18, 18, "N", "quarter", 1, False),
                          (36, 18, "N", "quarter", 1, False), (54, 18, "R", "quarter", 1, False)]),
    # 2/2 and 3/8
    ("2/2", [(0, 48)], [(0, 48, "N", "whole", 0, False)]),
    ("2/2", [(0, 8), (8, 8), (16, 8)], [(0, 8, "N", "quarter", 0, True), (8, 8, "N", "quarter", 0, True),
                                        (16, 8, "N", "quarter", 0, True), (24, 24, "R", "half", 0, False)]),
    ("3/8", [(0, 6), (6, 6), (12, 6)], [(0, 6, "N", "eighth", 0, False), (6, 6, "N", "eighth", 0, False),
                                        (12, 6, "N", "eighth", 0, False)]),
    ("3/8", [(0, 18)], [(0, 18, "N", "quarter", 1, False)]),
]


@pytest.mark.parametrize("ts,spans,expected", LAYOUT_CASES)
def test_layout_cases(ts, spans, expected):
    measures = lay([Event(a, d, (60,)) for a, d in spans], ts)
    assert summary(measures[0]) == expected


def test_ties_inside_and_across_bars():
    m = lay([Event(36, 24, (60,))], measures=2)
    pieces = [p for meas in m for p in meas if not p.is_rest]
    assert [(p.start, p.dur, p.tie_start, p.tie_stop) for p in pieces] == [(36, 12, True, False),
                                                                          (48, 12, False, True)]
    m = lay([Event(6, 24, (60,))])
    notes = [p for p in m[0] if not p.is_rest]
    assert [(p.start, p.dur) for p in notes] == [(6, 6), (12, 12), (24, 6)]
    assert [(p.tie_start, p.tie_stop) for p in notes] == [(True, False), (True, True), (False, True)]


def test_long_note_over_several_bars():
    m = lay([Event(0, 48 * 3, (60,))], measures=3)
    assert [summary(x) for x in m] == [[(i * 48, 48, "N", "whole", 0, False)] for i in range(3)]
    assert m[0][0].tie_start and m[1][0].tie_stop and m[1][0].tie_start and not m[2][0].tie_start


def test_measure_rests():
    m = lay([Event(48, 12, (60,))], measures=3)
    assert m[0][0].measure_rest and m[0][0].dur == 48 and m[0][0].type == "whole"
    assert m[2][0].measure_rest
    m = lay([], ts="3/4", measures=2)
    assert all(len(x) == 1 and x[0].measure_rest and x[0].type is None for x in m)
    m = lay([Event(48, 12, (60,))], measures=3, fill=False)
    assert m[0] == [] and m[2] == [] and [p.dur for p in m[1]] == [12, 12, 24]


def test_tuplet_brackets():
    m = lay([Event(0, 4, (60,)), Event(4, 4, (62,)), Event(8, 4, (64,)), Event(16, 4, (65,))])
    trip = [p for p in m[0] if p.tuplet]
    assert trip[0].tuplet_start and trip[2].tuplet_stop and not trip[1].tuplet_start
    second = [p for p in trip if p.start >= 12]
    assert second[0].start == 12 and second[0].is_rest and second[0].tuplet_start
    assert second[-1].tuplet_stop and second[-1].start == 20 and second[-1].is_rest
    assert all(p.tuplet == (3, 2) for p in trip)


def test_normalize_mixed_triplet_beat():
    # a 16th position (3) inside a triplet beat is snapped to the triplet grid
    evs, trip = normalize_events([Event(0, 3, (60,)), Event(3, 1, (62,)), Event(4, 4, (64,)), Event(8, 4, (65,))],
                                 ctx("4/4"))
    assert trip == {0}
    assert all(e.tick % 4 == 0 and e.end % 4 == 0 for e in evs)
    assert all(e.dur > 0 for e in evs)
    for a, b in zip(evs[:-1], evs[1:]):
        assert a.end <= b.tick


def test_off_grid_in_compound_meter_snaps_to_sixteenths():
    evs, trip = normalize_events([Event(4, 8, (60,))], ctx("6/8"))
    assert trip == set() and evs[0].tick % 3 == 0 and evs[0].end % 3 == 0


@pytest.mark.parametrize("ts", ["4/4", "3/4", "6/8", "12/8", "2/4", "2/2", "3/8", "5/4", "9/8"])
@pytest.mark.parametrize("seed", range(6))
def test_layout_random_events_are_well_formed(ts, seed):
    rng = np.random.default_rng(seed)
    c = ctx(ts)
    measures = 4
    total = c.bar * measures
    events, t = [], 0
    while t < total:
        d = int(rng.choice([1, 2, 3, 4, 6, 8, 9, 12, 18, 24, 30, 36, 48]))
        if rng.random() < 0.7:
            events.append(Event(t, min(d, total - t), (60,)))
        t += d + int(rng.choice([0, 0, 3, 5]))
    layout = layout_voice(events, c, measures)
    norm, _ = normalize_events(events, c)
    rebuilt, cur = [], None
    for mi, meas in enumerate(layout):
        assert sum(p.dur for p in meas) == c.bar, (ts, mi)
        pos = mi * c.bar
        for p in meas:
            assert p.start == pos
            pos = p.end
            if p.measure_rest:
                continue
            val = {"breve": 96, "whole": 48, "half": 24, "quarter": 12, "eighth": 6, "16th": 3}[p.type]
            val = val * (1.5 if p.dots else 1)
            if p.tuplet:
                val = val * 2 / 3
            assert abs(val - p.dur) < 1e-9
            if p.event is not None:
                if p.tie_stop:
                    assert cur is not None and cur[0] + cur[1] == p.start
                    cur[1] += p.dur
                else:
                    cur = [p.start, p.dur]
                if not p.tie_start:
                    rebuilt.append(tuple(cur))
                    cur = None
    assert rebuilt == [(e.tick, e.dur) for e in norm]


# ----------------------------------------------------------------------------- beams
def test_beams_eighths_and_sixteenths():
    m = lay([Event(i * 6, 6, (60,)) for i in range(8)])
    beams = [p.beams for p in m[0]]
    assert beams[0] == [(1, "begin")] and beams[1] == [(1, "end")] and beams[2] == [(1, "begin")]
    m = lay([Event(i * 3, 3, (60,)) for i in range(4)] + [Event(12, 9, (60,)), Event(21, 3, (60,))])
    b = [p.beams for p in m[0] if not p.is_rest]
    assert b[0] == [(1, "begin"), (2, "begin")] and b[3] == [(1, "end"), (2, "end")]
    assert b[4] == [(1, "begin")] and b[5] == [(1, "end"), (2, "backward hook")]
    m = lay([Event(0, 3, (60,)), Event(3, 9, (60,))])
    b = [p.beams for p in m[0] if not p.is_rest]
    assert b[0] == [(1, "begin"), (2, "forward hook")] and b[1] == [(1, "end")]


def test_rests_break_beams_and_compound_groups():
    m = lay([Event(0, 6, (60,)), Event(12, 6, (60,)), Event(18, 6, (60,))])
    notes = [p for p in m[0] if not p.is_rest]
    assert notes[0].beams == [] and notes[1].beams == [(1, "begin")] and notes[2].beams == [(1, "end")]
    m = lay([Event(i * 6, 6, (60,)) for i in range(6)], "6/8")
    assert [p.beams[0][1] for p in m[0]] == ["begin", "continue", "end", "begin", "continue", "end"]


def test_slashes_are_never_beamed():
    m = lay([Event(i * 6, 6, (71,), slash=True) for i in range(8)])
    assert all(p.beams == [] for p in m[0])


# ----------------------------------------------------------------------------- spelling
@pytest.mark.parametrize("key,midi,expected", [
    ("C", 61, ("D", -1, 4)), ("C", 66, ("F", 1, 4)), ("C", 70, ("B", -1, 4)), ("G", 66, ("F", 1, 4)),
    ("F", 70, ("B", -1, 4)), ("Am", 68, ("G", 1, 4)), ("Eb", 63, ("E", -1, 4)), ("E", 68, ("G", 1, 4)),
    ("Db", 61, ("D", -1, 4)), ("F#", 65, ("E", 1, 4)), ("C", 60, ("C", 0, 4)), ("C", 59, ("B", 0, 3)),
    ("C#m", 72, ("B", 1, 4)), ("Gb", 70, ("A", 1, 4)),  # Gb is written as F# major
])
def test_spell_in_key(key, midi, expected):
    assert spell_pitch(midi, Key.parse(key)) == expected


@pytest.mark.parametrize("key,chord,midi,expected", [
    ("C", "E7", 68, ("G", 1, 4)), ("C", "A7", 61, ("C", 1, 4)), ("C", "D7", 66, ("F", 1, 4)),
    ("C", "Bb", 70, ("B", -1, 4)), ("C", "Fm", 68, ("A", -1, 4)), ("C", "Bdim7", 68, ("A", -1, 4)),
    ("C", "Caug", 68, ("G", 1, 4)), ("G", "B7", 63, ("D", 1, 4)), ("Am", "E", 68, ("G", 1, 4)),
    ("F", "Db", 65, ("F", 0, 4)), ("C", "C#dim", 64, ("E", 0, 4)), ("C", "C#dim", 61, ("C", 1, 4)),
    ("C", "F#m7b5", 72, ("C", 0, 5)), ("C", "Ebdim7", 72, ("C", 0, 5)),
])
def test_chord_aware_spelling(key, chord, midi, expected):
    assert spell_pitch(midi, Key.parse(key), Chord.parse(chord)) == expected


def test_spelling_keeps_pitch():
    for key in ("C", "G", "F#", "Db", "Am", "Ebm", "B", "Gb"):
        k = Key.parse(key)
        for midi in range(36, 96):
            for chord in (None, Chord(midi % 12, "7"), Chord((midi + 4) % 12, "dim7"), Chord((midi + 8) % 12, "aug")):
                step, alter, octave = spell_pitch(midi, k, chord)
                assert (octave + 1) * 12 + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[step] + alter == midi


@pytest.mark.parametrize("key,chord,expected", [
    ("C", "C#dim", ("C", 1)), ("C", "Dbmaj7", ("D", -1)), ("C", "Bb", ("B", -1)), ("C", "F#m", ("F", 1)),
    ("F", "Db", ("D", -1)), ("C", "Ab", ("A", -1)), ("G", "D#dim", ("D", 1)), ("C", "E", ("E", 0)),
])
def test_chord_root_spelling(key, chord, expected):
    assert chord_root_spelling(Chord.parse(chord), Key.parse(key)) == expected


# ----------------------------------------------------------------------------- accidentals
@pytest.mark.parametrize("fifths,expected", [
    (0, {}), (1, {"F": 1}), (3, {"F": 1, "C": 1, "G": 1}), (-2, {"B": -1, "E": -1}), (-6, dict.fromkeys("BEADGC", -1)),
])
def test_key_signature_alters(fifths, expected):
    assert key_signature_alters(fifths) == expected


def test_accidental_state():
    st = AccidentalState(Key.parse("G"))
    assert st.accidental("F", 1, 4) is None  # in the key signature
    assert st.accidental("F", 0, 4) == "natural"
    assert st.accidental("F", 0, 4) is None  # still in force in the measure
    assert st.accidental("F", 1, 4) == "sharp"
    assert st.accidental("F", 0, 5) == "natural"  # other octave
    assert st.accidental("C", 1, 4) == "sharp"
    assert st.accidental("C", 1, 4, tied=False) is None
    st.reset()
    assert st.accidental("C", 1, 4) == "sharp"
    st.reset()
    assert st.accidental("C", 1, 4, tied=True) is None  # tied continuation: no sign
    assert st.accidental("C", 1, 4) is None
    fl = AccidentalState(Key.parse("F"))
    assert fl.accidental("B", -1, 4) is None and fl.accidental("B", 0, 4) == "natural"
    assert fl.accidental("E", -1, 4) == "flat"
