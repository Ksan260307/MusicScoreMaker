"""Difficulty levels 1-5 for lines, accompaniment, drums and chord symbols."""

from __future__ import annotations

import numpy as np
import pytest

from msm.model import QChord, QDrumHit, QNote
from msm.score.difficulty import (basic_beat, chord_root_line, harmony_rhythm, limit_polyphony, line_grid,
                                  reduce_line, remove_tuplets, simplify_chart, simplify_drums, simplify_harmony,
                                  simplify_line, snap_poly)
from msm.score.notation import MeterContext
from msm.theory import Chord, TimeSignature

from .score_util import basic_drums, random_song


def ctx(ts="4/4") -> MeterContext:
    return MeterContext.of(TimeSignature.parse(ts))


def busy_melody() -> list[QNote]:
    pitches = [60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 72, 71, 69, 67, 65]
    out, t = [], 0
    durs = [3, 3, 6, 9, 3, 4, 4, 4, 12, 6, 6, 18, 6, 12, 24, 24]
    for p, d in zip(pitches, durs):
        out.append(QNote(t, d, p, 60 + p % 7 * 5))
        t += d
    return out


def assert_monophonic(notes):
    notes = sorted(notes, key=lambda n: n.tick)
    for a, b in zip(notes[:-1], notes[1:]):
        assert a.end <= b.tick


@pytest.mark.parametrize("ts,level,grid", [("4/4", 5, 3), ("4/4", 4, 3), ("4/4", 3, 6), ("4/4", 2, 12),
                                           ("4/4", 1, 24), ("3/4", 1, 36), ("6/8", 3, 6), ("6/8", 2, 18),
                                           ("6/8", 1, 36), ("12/8", 1, 36), ("2/4", 1, 24)])
def test_line_grid(ts, level, grid):
    assert line_grid(level, ctx(ts)) == grid


def test_simplify_line_levels():
    mel = busy_melody()
    c = ctx()
    l5 = simplify_line(mel, 5, c)
    assert [(n.tick, n.pitch) for n in l5] == [(n.tick, n.pitch) for n in mel]
    l4 = simplify_line(mel, 4, c)
    assert all(n.tick % 3 == 0 and n.dur % 3 == 0 for n in l4)
    counts = [len(simplify_line(mel, lv, c)) for lv in (5, 4, 3, 2, 1)]
    assert counts == sorted(counts, reverse=True) and counts[-1] < counts[0]
    for lv, g in ((3, 6), (2, 12), (1, 24)):
        notes = simplify_line(mel, lv, c)
        assert_monophonic(notes)
        assert all(n.tick % g == 0 and n.dur % g == 0 for n in notes), lv
        assert {n.pitch for n in notes} <= {n.pitch for n in mel}


def test_reduce_line_picks_longest_note_and_merges():
    notes = [QNote(0, 3, 60), QNote(3, 9, 64), QNote(12, 24, 67), QNote(36, 2, 70)]
    out = reduce_line(notes, 12)
    assert [(n.tick, n.dur, n.pitch) for n in out] == [(0, 12, 64), (12, 24, 67)]  # 70 is too short to keep
    # two separate notes of the same pitch are re-struck, one long note is merged
    out = reduce_line([QNote(0, 12, 60), QNote(12, 12, 60)], 12)
    assert len(out) == 2


def test_remove_tuplets():
    out = remove_tuplets([QNote(0, 4, 60), QNote(4, 4, 62), QNote(8, 4, 64), QNote(12, 1, 65)])
    assert all(n.tick % 3 == 0 and n.dur >= 3 for n in out)
    assert 65 not in [n.pitch for n in out]


def test_chord_root_line():
    chart = [QChord(0, 48, Chord.parse("C")), QChord(48, 72, Chord.parse("G/B")), QChord(120, 24, None),
             QChord(144, 48, Chord.parse("Am"))]
    line = chord_root_line(chart, ctx(), center=40, lo=28, hi=52)
    assert [(n.tick, n.dur, n.pitch % 12) for n in line] == [(0, 48, 0), (48, 48, 11), (96, 24, 11), (144, 48, 9)]
    assert all(28 <= n.pitch <= 52 for n in line)
    assert abs(line[0].pitch - 40) <= 6


def test_limit_polyphony_keeps_outer_voices():
    notes = [QNote(0, 12, p, v) for p, v in ((40, 80), (48, 30), (52, 90), (55, 50), (60, 40), (64, 70), (72, 80))]
    out = limit_polyphony(notes, 4)
    assert [n.pitch for n in out] == [40, 52, 64, 72]


def test_snap_poly_has_no_same_pitch_overlap():
    rng = np.random.default_rng(0)
    notes = [QNote(int(t), int(d), int(p)) for t, d, p in zip(rng.integers(0, 200, 300), rng.integers(1, 30, 300),
                                                              rng.integers(50, 60, 300))]
    out = snap_poly(notes, 6)
    assert all(n.tick % 6 == 0 and n.dur > 0 for n in out)
    by_pitch = {}
    for n in out:
        by_pitch.setdefault(n.pitch, []).append(n)
    for seq in by_pitch.values():
        seq.sort(key=lambda n: n.tick)
        for a, b in zip(seq[:-1], seq[1:]):
            assert a.end <= b.tick


@pytest.mark.parametrize("level", [5, 4, 3])
def test_simplify_harmony(level):
    song = random_song(np.random.default_rng(3), "4/4", 6)
    harm = song["harmony"][1]
    out = simplify_harmony(harm, level, ctx())
    groups = {}
    for n in out:
        groups.setdefault(n.tick, []).append(n)
    max_notes = {5: 99, 4: 5, 3: 4}[level]
    assert all(len(g) <= max_notes for g in groups.values())
    if level == 3:
        assert all(t % 6 == 0 for t in groups)


def test_harmony_rhythm():
    chart = [QChord(0, 96, Chord.parse("C")), QChord(96, 48, Chord.parse("G")), QChord(144, 48, None)]
    assert harmony_rhythm(chart, 2, ctx()) == [(0, 24, Chord.parse("C")), (24, 24, Chord.parse("C")),
                                               (48, 24, Chord.parse("C")), (72, 24, Chord.parse("C")),
                                               (96, 24, Chord.parse("G")), (120, 24, Chord.parse("G"))]
    assert harmony_rhythm(chart, 1, ctx()) == [(0, 48, Chord.parse("C")), (48, 48, Chord.parse("C")),
                                               (96, 48, Chord.parse("G"))]
    assert [d for _, d, _ in harmony_rhythm(chart[:1], 2, ctx("3/4"))] == [36, 36, 24]


# ----------------------------------------------------------------------------- drums
def test_drums_level_5_is_unchanged():
    hits = basic_drums(2, ghost=True)
    assert simplify_drums(hits, 5, ctx()) == hits


def test_drums_level_4_removes_ghosts():
    out = simplify_drums(basic_drums(2, ghost=True), 4, ctx())
    assert not any(h.instrument == "snare" and h.velocity < 50 for h in out)
    assert sum(h.instrument == "hihat" for h in out) == 16


def test_drums_level_3_hats_in_eighths():
    hits = [QDrumHit(t, "hihat", 80) for t in range(0, 48, 3)] + [QDrumHit(0, "kick", 100)]
    out = simplify_drums(hits, 3, ctx())
    assert sorted(h.tick for h in out if h.instrument == "hihat") == list(range(0, 48, 6))


def test_drums_level_2():
    hits = basic_drums(2) + [QDrumHit(30, "tom_high", 90), QDrumHit(42, "hihat_open", 90), QDrumHit(60, "crash", 100),
                             QDrumHit(15, "kick", 90)]
    out = simplify_drums(hits, 2, ctx())
    insts = {h.instrument for h in out}
    assert not insts & {"tom_high", "tom_mid", "tom_low", "hihat_open"}
    assert all(h.tick % 12 == 0 for h in out if h.instrument in ("hihat", "ride"))
    assert all(h.tick % 48 == 0 for h in out if h.instrument == "crash")
    assert all(h.tick % 6 == 0 for h in out if h.instrument in ("kick", "snare"))
    assert not any(h.tick == 60 and h.instrument == "crash" for h in out)


@pytest.mark.parametrize("ts,kick_beats,snare_beats", [("4/4", [0, 2], [1, 3]), ("3/4", [0], [1, 2]),
                                                       ("6/8", [0], [1]), ("12/8", [0, 2], [1, 3])])
def test_basic_beat(ts, kick_beats, snare_beats):
    c = ctx(ts)
    hits = [QDrumHit(0, "kick", 90), QDrumHit(c.bar + 3, "snare", 90), QDrumHit(0, "crash", 100)]
    out = simplify_drums(hits, 1, c)
    for bar in (0, 1):
        k = sorted((h.tick - bar * c.bar) // c.ticks_per_beat for h in out
                   if h.instrument == "kick" and h.tick // c.bar == bar)
        s = sorted((h.tick - bar * c.bar) // c.ticks_per_beat for h in out
                   if h.instrument == "snare" and h.tick // c.bar == bar)
        assert k == kick_beats and s == snare_beats
    assert any(h.instrument == "crash" and h.tick == 0 for h in out)
    assert basic_beat([], c) == []


# ----------------------------------------------------------------------------- chord symbols
def test_simplify_chart_levels():
    chart = [QChord(0, 24, Chord.parse("Cadd9")), QChord(24, 24, Chord.parse("C")), QChord(48, 6, Chord.parse("Dm7")),
             QChord(54, 42, Chord.parse("G7sus4")), QChord(96, 48, Chord.parse("C/E"))]
    assert [c.label() for c in simplify_chart(chart, 5, ctx())] == ["Cadd9", "C", "Dm7", "G7sus4", "C/E"]
    l3 = simplify_chart(chart, 3, ctx())
    assert [c.label() for c in l3] == ["C", "Dm7", "G", "C/E"] and l3[0].dur == 48
    l2 = simplify_chart(chart, 2, ctx())
    assert [c.label() for c in l2] == ["C", "Dm", "G", "C"]
    l1 = simplify_chart(chart, 1, ctx())
    assert all(c.tick % 24 == 0 and c.dur % 24 == 0 for c in l1)
    assert [c.label() for c in l1] == ["C", "G", "C"]
    assert sum(c.dur for c in l1) == sum(c.dur for c in chart)
