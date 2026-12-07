"""TAB fingering, chord diagrams and capo suggestions."""

from __future__ import annotations

import numpy as np
import pytest

from msm.instruments import (BARITONE_UKULELE_TUNINGS, BASS4_TUNINGS, BASS5_TUNINGS, GUITAR_TUNINGS,
                             UKULELE_TUNINGS, get_instrument)
from msm.score.fretboard import (FingeringParams, Fretboard, ShapeParams, assign_frets, best_shape, chord_shapes,
                                 playable_subset, shape_fingering, suggest_capo)
from msm.score.model import Event
from msm.theory import CHORD_QUALITIES, Chord

GUITAR = Fretboard(GUITAR_TUNINGS[0], 0, 22)
UKE = Fretboard(UKULELE_TUNINGS[0], 0, 15)
BASS = Fretboard(BASS4_TUNINGS[0], 0, 21)


def tuning(tunings, tid):
    return next(t for t in tunings if t.id == tid)


# ----------------------------------------------------------------------------- the board
def test_board_geometry():
    assert GUITAR.n_strings == 6 and GUITAR.open_pitch(1) == 64 and GUITAR.open_pitch(6) == 40
    assert UKE.open_pitch(4) == 67 and UKE.open_pitch(1) == 69 and UKE.reentrant and not GUITAR.reentrant
    assert GUITAR.positions(64) == [(1, 0), (2, 5), (3, 9), (4, 14), (5, 19)]
    assert GUITAR.positions(39) == [] and GUITAR.lowest == 40 and GUITAR.highest == 86
    capo = Fretboard(GUITAR_TUNINGS[0], 3, 22)
    assert capo.open_pitch(6) == 43 and capo.max_fret == 19 and capo.positions(43) == [(6, 0)]
    assert GUITAR.fold(28) == 40 and GUITAR.fold(100) == 76 and GUITAR.fold(60) == 60
    assert GUITAR.pitch_at(2, 1) == 60


# ----------------------------------------------------------------------------- chord shapes
GUITAR_CLASSICS = {
    "C": "x32010", "G": "320003", "D": "xx0232", "E": "022100", "A": "x02220", "Am": "x02210", "Em": "022000",
    "Dm": "xx0231", "F": "133211", "B7": "x21202", "C7": "x32310", "G7": "320001", "Bm": "x24432",
    "E7": "020100", "A7": "x02020", "D7": "xx0212", "Cmaj7": "x32000", "Am7": "x02010", "Dm7": "xx0211",
    "Fmaj7": "xx3210", "Bb": "x13331", "F#m": "244222", "C#m": "x46654", "G/B": "x20003", "D/F#": "200232",
    "C/G": "332010", "Asus4": "x02230", "Dsus4": "xx0233", "Cadd9": "x32033", "Gm": "355333", "Cm": "x35543",
}
UKULELE_CLASSICS = {
    "C": "0003", "G": "0232", "Am": "2000", "F": "2010", "D": "2220", "Em": "0432", "G7": "0212", "Dm": "2210",
    "A": "2100", "E7": "1202", "A7": "0100", "C7": "0001", "Bb": "3211", "B7": "2322", "Bm": "4222", "E": "1402",
}


@pytest.mark.parametrize("symbol,expected", sorted(GUITAR_CLASSICS.items()))
def test_guitar_classic_shapes(symbol, expected):
    assert best_shape(Chord.parse(symbol), GUITAR, 4).text() == expected


@pytest.mark.parametrize("symbol,expected", sorted(UKULELE_CLASSICS.items()))
def test_ukulele_classic_shapes(symbol, expected):
    assert best_shape(Chord.parse(symbol), UKE, 3).text() == expected


@pytest.mark.parametrize("symbol,level,expected", [("F", 2, "xx3211"), ("F", 1, "xx3211"), ("F", 4, "133211"),
                                                   ("F#m", 2, "xx4222"), ("Em7", 2, "020000")])
def test_easy_shapes(symbol, level, expected):
    assert best_shape(Chord.parse(symbol), GUITAR, level).text() == expected


def _check_shape(shape, chord: Chord, board: Fretboard, bass_rule: bool):
    n = board.n_strings
    sounding = [i for i, f in enumerate(shape.frets) if f >= 0]
    pitches = [board.open_pitch(n - i) + shape.frets[i] for i in sounding]
    allowed = set(chord.pitch_classes) | ({chord.bass} if chord.bass is not None else set())
    assert {p % 12 for p in pitches} <= allowed
    assert chord.root in {p % 12 for p in pitches}
    third = [iv for iv in chord.info.intervals if iv in (3, 4, 2, 5)]
    if third:
        assert (chord.root + third[0]) % 12 in {p % 12 for p in pitches}
    if bass_rule:
        assert min(pitches) % 12 == (chord.bass if chord.bass is not None else chord.root)
        assert sounding == list(range(sounding[0], n))  # mutes only on the bass side
    fretted = [f for f in shape.frets if f > 0]
    if fretted:
        assert max(fretted) - min(fretted) <= 3
    assert sorted(pitches) == list(shape.pitches)


@pytest.mark.parametrize("quality", ["maj", "min", "7", "maj7", "min7", "sus4", "dim", "aug", "6", "min6",
                                     "hdim7", "dim7", "sus2", "7sus4", "add9", "minmaj7"])
@pytest.mark.parametrize("root", range(12))
def test_guitar_search_finds_valid_shapes(root, quality):
    chord = Chord(root, quality)
    shapes = chord_shapes(chord, GUITAR, ShapeParams.for_difficulty(4))
    assert shapes, chord.symbol()
    for s in shapes:
        _check_shape(s, chord, GUITAR, True)
    best = best_shape(chord, GUITAR, 4)
    _check_shape(best, chord, GUITAR, True)


@pytest.mark.parametrize("quality", ["maj", "min", "7", "maj7", "min7", "dim", "aug", "sus4"])
@pytest.mark.parametrize("root", range(12))
def test_ukulele_search_finds_valid_shapes(root, quality):
    chord = Chord(root, quality)
    best = best_shape(chord, UKE, 3)
    assert best is not None
    _check_shape(best, chord, UKE, False)
    assert all(f >= 0 for f in best.frets)  # no muted strings on ukulele


@pytest.mark.parametrize("symbol", ["C/E", "G/B", "D/F#", "Am/G", "F/C", "C/Bb"])
def test_slash_chords_have_their_bass_lowest(symbol):
    chord = Chord.parse(symbol)
    s = best_shape(chord, GUITAR, 4)
    pitches = [GUITAR.open_pitch(6 - i) + f for i, f in enumerate(s.frets) if f >= 0]
    assert min(pitches) % 12 == chord.bass


def test_shape_with_capo_and_other_tunings():
    capo2 = Fretboard(GUITAR_TUNINGS[0], 2, 22)
    assert best_shape(Chord.parse("A"), capo2, 3).text() == "320003"  # G shape
    assert best_shape(Chord.parse("E"), capo2, 3).text() == "xx0232"  # D shape
    drop = Fretboard(tuning(GUITAR_TUNINGS, "drop_d"), 0, 22)
    s = best_shape(Chord.parse("D"), drop, 3)
    assert s.frets[0] == 0  # the low D string rings
    _check_shape(s, Chord.parse("D"), drop, True)
    bari = Fretboard(BARITONE_UKULELE_TUNINGS[0], 0, 18)
    s = best_shape(Chord.parse("G"), bari, 3)
    _check_shape(s, Chord.parse("G"), bari, False)
    low_g = Fretboard(tuning(UKULELE_TUNINGS, "low_g"), 0, 15)
    assert best_shape(Chord.parse("C"), low_g, 3).text() == "0003"


def test_shape_fallback_and_barre_and_fingering():
    s = best_shape(Chord.parse("F"), GUITAR, 4)
    assert s.barre == (1, 6, 1)
    pitches, fing = shape_fingering(s, GUITAR)
    assert list(pitches) == sorted(pitches) and len(fing) == 6
    assert all(GUITAR.pitch_at(st, f) == p for p, (st, f) in zip(pitches, fing))
    # exotic chords on the ukulele fall back to something playable
    assert best_shape(Chord.parse("C7sus4"), UKE, 1) is not None
    assert best_shape(Chord.parse("Bbm6"), UKE, 1) is not None


def test_shape_params_by_difficulty():
    assert ShapeParams.for_difficulty(1).barre_cost > ShapeParams.for_difficulty(5).barre_cost
    assert ShapeParams.for_difficulty(2, 4).allow_mutes is False
    assert ShapeParams.for_difficulty(1).max_position < ShapeParams.for_difficulty(4).max_position


@pytest.mark.parametrize("prog,expected", [
    (["Bb", "Eb", "F", "Gm"], 3), (["A", "D", "E", "F#m"], 2), (["C", "G", "Am", "F"], 0),
    (["E", "A", "B7"], 0), (["Ab", "Db", "Eb"], 1),
])
def test_suggest_capo(prog, expected):
    capo, cost = suggest_capo([(Chord.parse(c), 48) for c in prog], GUITAR_TUNINGS[0], 22, 2)
    assert capo == expected and cost > 0


# ----------------------------------------------------------------------------- note fingering
def _check_fingered(events, board: Fretboard, params: FingeringParams):
    for e in events:
        assert e.frets is not None and len(e.frets) == len(e.pitches)
        strings = [s for s, _ in e.frets]
        assert len(set(strings)) == len(strings)
        for p, (s, f) in zip(e.pitches, e.frets):
            assert 0 <= f <= board.max_fret
            assert board.pitch_at(s, f) == p
        fretted = [f for _, f in e.frets if f > 0]
        if fretted:
            assert max(fretted) - min(fretted) <= params.max_span


def _shifts(events) -> int:
    pos = None
    shifts = 0
    for e in events:
        fretted = [f for _, f in e.frets if f > 0]
        if not fretted:
            continue
        lo, hi = min(fretted), max(fretted)
        if pos is None or not (pos <= lo and hi <= pos + 3):
            if pos is not None:
                shifts += 1
            pos = max(1, hi - 3) if pos is None or hi > pos + 3 else lo
    return shifts


@pytest.mark.parametrize("level", [1, 3, 5])
def test_scale_fingering_is_valid_and_stays_in_position(level):
    seq = [67, 69, 71, 72, 74, 72, 71, 69, 67, 66, 67]  # G major around position 7
    events, dropped = assign_frets([Event(i * 6, 6, (p,)) for i, p in enumerate(seq)], GUITAR, level)
    assert dropped == 0 and [e.pitches[0] for e in events] == seq
    _check_fingered(events, GUITAR, FingeringParams.for_difficulty(level))
    if level >= 3:
        assert _shifts(events) <= 2  # played in one or two positions
    else:
        assert max(f for e in events for _, f in e.frets) <= 10  # beginners stay low on the neck


def test_low_notes_use_low_strings_and_folding():
    events, dropped = assign_frets([Event(0, 12, (40,)), Event(12, 12, (30,)), Event(24, 12, (100,))], GUITAR)
    assert events[0].frets == ((6, 0),)
    assert events[1].pitches == (42,) and events[2].pitches == (88,) or events[2].pitches[0] <= GUITAR.highest
    assert dropped == 0


def test_chords_are_reduced_to_playable_subsets():
    p = FingeringParams.for_difficulty(3)
    pitches, cands = playable_subset((40, 52, 59, 64, 67, 71, 76), GUITAR, p)
    assert len(pitches) <= 6 and cands and 40 in pitches and 76 in pitches
    pitches, cands = playable_subset((60, 61, 62, 63, 64), GUITAR, p)  # cluster: cannot all be played
    assert cands and len(pitches) < 5 and 60 in pitches or 64 in pitches
    events, dropped = assign_frets([Event(0, 12, (48, 52, 55, 60, 64)), Event(12, 12, (43, 47, 50, 55, 59, 67))],
                                   GUITAR, 3)
    assert dropped == 0
    _check_fingered(events, GUITAR, p)
    assert events[0].frets == ((5, 3), (4, 2), (3, 0), (2, 1), (1, 0))  # open C chord


def test_fixed_frets_are_kept():
    fixed = Event(0, 48, (48, 52, 55, 60, 64), frets=((5, 3), (4, 2), (3, 0), (2, 1), (1, 0)))
    events, _ = assign_frets([fixed, Event(48, 12, (60,))], GUITAR, 3)
    assert events[0].frets == fixed.frets


@pytest.mark.parametrize("board", [GUITAR, UKE, BASS, Fretboard(BASS5_TUNINGS[0], 0, 21),
                                   Fretboard(GUITAR_TUNINGS[0], 4, 22),
                                   Fretboard(tuning(GUITAR_TUNINGS, "dadgad"), 0, 22)],
                         ids=["guitar", "ukulele", "bass", "bass5", "guitar_capo4", "dadgad"])
@pytest.mark.parametrize("level", [1, 3, 5])
def test_random_material_is_fingered_validly(board, level):
    rng = np.random.default_rng(level)
    lo, hi = board.lowest, min(board.highest, board.lowest + 36)
    events = []
    for i in range(120):
        n = int(rng.integers(1, min(5, board.n_strings) + 1))
        pitches = tuple(sorted(set(int(x) for x in rng.integers(lo - 6, hi + 6, n))))
        events.append(Event(i * 6, 6, pitches))
    out, dropped = assign_frets(events, board, level)
    p = FingeringParams.for_difficulty(level)
    _check_fingered(out, board, p)
    assert len(out) >= 100
    total = sum(len(set(board.fold(x) for x in e.pitches)) for e in events)
    assert dropped < total * 0.5  # random clusters over three octaves are often unplayable


def test_bass_line_prefers_low_positions():
    line = [28, 28, 33, 35, 36, 31, 40, 43, 45, 43, 40, 38]
    out, _ = assign_frets([Event(i * 12, 12, (p,)) for i, p in enumerate(line)], BASS, 3)
    assert max(f for e in out for _, f in e.frets) <= 7


def test_instrument_catalog_boards():
    for iid in ("guitar", "bass", "bass5", "ukulele", "baritone_ukulele"):
        inst = get_instrument(iid)
        for t in inst.tunings:
            b = Fretboard(t, 0, inst.frets)
            assert b.highest - b.lowest >= 24 and all(b.positions(b.lowest + k) for k in range(0, 20))
    assert all(q in CHORD_QUALITIES for q in ("maj", "min", "7"))


# ----------------------------------------------------------------------------- regressions (GuitarSet evaluation)
def test_open_strings_do_not_reset_the_hand_position():
    """An open string between fretted notes keeps the hand where it was (no free jump to 2nd fret and back)."""
    board = Fretboard(GUITAR_TUNINGS[0])
    seq = [71, 69, 66, 64, 66, 64, 66, 69, 71]  # B A F# E F# E F# A B around the 5th position
    out, dropped = assign_frets([Event(i * 6, 6, (p,)) for i, p in enumerate(seq)], board, 3)
    assert dropped == 0
    frets = [e.frets[0] for e in out]
    assert frets[2] == frets[4] == frets[6] == (2, 7)
    assert frets[3] == frets[5] == (1, 0)  # level 3 still likes the open E


def test_level5_prefers_fretted_notes_in_position():
    """As played (level 5): experienced players stay in position instead of using open strings."""
    board = Fretboard(GUITAR_TUNINGS[0])
    seq = [71, 69, 66, 64, 66, 69, 71]
    out, _ = assign_frets([Event(i * 6, 6, (p,)) for i, p in enumerate(seq)], board, 5)
    frets = [e.frets[0] for e in out]
    assert all(f > 0 for _, f in frets)
    assert max(f for _, f in frets) - min(f for _, f in frets) <= 3  # one hand position
    easy, _ = assign_frets([Event(i * 6, 6, (p,)) for i, p in enumerate([64, 67, 69, 67, 64])], board, 1)
    assert (1, 0) in [e.frets[0] for e in easy]  # beginners still get the open string
