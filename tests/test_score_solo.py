"""Solo (fingerstyle) guitar: arrangement, fingering, notation, MIDI and part settings."""

from __future__ import annotations

import io

import numpy as np
import pytest

from msm.analysis.parts import PartConfig, suggest_parts
from msm.instruments import get_instrument
from msm.model import QChord, QNote
from msm.score.builder import ScoreOptions, build_score
from msm.score.fretboard import FingeringParams, Fretboard
from msm.score.midi_export import score_to_midi
from msm.score.musicxml import to_musicxml
from msm.score.notation import MeterContext
from msm.score.solo import MELODY_RANGE, SoloNote, arrange_solo, fret_texture, melody_shift
from msm.score.verify import verify_musicxml
from msm.theory import Chord, TimeSignature

from .score_util import make_result, random_chart, random_song
from .test_score_build import CHART, part, pop_result, roundtrip_errors

GUITAR = get_instrument("guitar")
BOARD = Fretboard(GUITAR.tuning(), 0, GUITAR.frets)
METER = MeterContext.of(TimeSignature(4, 4))


def solo(lower="bass", **kw) -> PartConfig:
    return part("s", "vocals", "guitar", "solo", lower_source=lower, **kw)


def notes_of(sp):
    """(tick, end, pitch, string, fret, voice) of every played note on the staff."""
    out = []
    for v in sp.voices:
        if v.staff != 1:
            continue
        for e in v.events:
            for q, (s, f) in zip(e.pitches, e.frets):
                out.append((e.tick, e.end, q, s, f, v.number))
    return out


def check_playable(sp, level):
    """Notes sounding together use different strings and fit the hand (open strings excepted)."""
    span = FingeringParams.for_difficulty(level).max_span
    notes = notes_of(sp)
    for t in sorted({n[0] for n in notes}):
        sounding = [n for n in notes if n[0] <= t < n[1]]
        strings = [n[3] for n in sounding]
        assert len(strings) == len(set(strings)), f"string used twice at {t}: {sounding}"
        fretted = [n[4] for n in sounding if n[4] > 0]
        if fretted:
            assert max(fretted) - min(fretted) <= span, f"stretch at {t}: {sounding}"
        for n in sounding:
            assert BOARD.pitch_at(n[3], n[4]) == n[2]


def check_melody_on_top(sp):
    mel = next(v for v in sp.voices if v.number == 1)
    acc = [v for v in sp.voices if v.number == 2]
    for e in mel.events:
        for v in acc:
            for a in v.events:
                if a.tick < e.end and e.tick < a.end:
                    assert max(a.pitches) < e.pitches[0], (e, a)


@pytest.mark.parametrize("level", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("lower", [None, "bass"])
def test_solo_part_round_trip_and_playable(level, lower):
    res = pop_result()
    score = build_score(res, [solo(lower)], ScoreOptions(difficulty=level))
    sp = score.parts[0]
    assert sp.notation == "solo"
    assert [st.kind for st in sp.staves] == ["treble_8vb", "tab"]
    numbers = {v.number: v for v in sp.voices}
    assert numbers[1].staff == 1 and numbers[1].stem == "up"
    assert numbers[2].staff == 1 and numbers[2].stem == "down"
    assert numbers[5].staff == 2 and numbers[5].stem is None
    rep = verify_musicxml(to_musicxml(score))
    assert rep.errors == []
    assert roundtrip_errors(score, rep) == []
    check_playable(sp, level)
    check_melody_on_top(sp)
    assert sp.warnings == []  # the melody and the bass of this song all fit
    assert sp.stats["bass"] == ("track" if lower and level >= 3 else "chords")
    # TAB carries every note of the staff, in onset order
    staff_notes = sorted((n[0], n[2]) for n in notes_of(sp))
    tab_notes = sorted((e.tick, q) for e in numbers[5].events for q in e.pitches)
    assert staff_notes == tab_notes


def test_density_grows_with_the_level():
    res = pop_result()
    counts = {}
    for level in (1, 3, 5):
        sp = build_score(res, [solo(None)], ScoreOptions(difficulty=level)).parts[0]
        acc = next(v for v in sp.voices if v.number == 2)
        counts[level] = (len(next(v for v in sp.voices if v.number == 1).events), len(acc.events),
                         max(len(e.pitches) for e in acc.events))
        if level == 1:  # roots only, one per chord and bar; half notes in the melody at most
            assert all(len(e.pitches) == 1 for e in acc.events)
            assert all(e.tick % 24 == 0 for e in acc.events)
    assert counts[1][0] < counts[3][0] <= counts[5][0]
    assert counts[1][1] < counts[3][1] <= counts[5][1]
    assert counts[1][2] == 1 and counts[5][2] >= 2  # chord tones over the bass at level 5


def test_bass_follows_the_chords():
    res = pop_result()
    sp = build_score(res, [solo(None)], ScoreOptions(difficulty=2)).parts[0]
    acc = next(v for v in sp.voices if v.number == 2)
    chords = {c.tick: c.chord for c in sp.chords if c.chord}
    starts = sorted(chords)
    for e in acc.events:
        t = max(s for s in starts if s <= e.tick)
        ch = chords[t]
        root = ch.bass if ch.bass is not None else ch.root
        assert min(e.pitches) % 12 == root
        assert BOARD.lowest <= min(e.pitches) < BOARD.lowest + 16


def test_alternating_bass_at_level_4():
    chart = [QChord(0, 96, Chord.parse("C")), QChord(96, 96, Chord.parse("G"))]
    melody = [QNote(i * 24, 24, 72 + (i % 3), 80) for i in range(8)]
    arr = arrange_solo(melody, None, chart, METER, 4, BOARD)
    bass = [min(e.pitches) for e in arr.accompaniment]
    assert bass[:4] == [48, 43, 48, 43]  # C: root, fifth (G below), root, fifth
    assert bass[8] % 12 == 7 and bass[9] % 12 == 2  # G: root, fifth


def test_melody_register_and_octave_setting():
    high = [QNote(i * 12, 12, 84 + (i % 5), 80) for i in range(16)]
    for level in (1, 3, 5):
        arr = arrange_solo(high, None, [], METER, level, BOARD)
        lo, hi = MELODY_RANGE[level]
        assert all(lo <= e.pitches[0] <= hi for e in arr.melody), level
        assert arr.melody_shift < 0
    up = arrange_solo(high, None, [], METER, 3, BOARD, octave=12)
    base = arrange_solo(high, None, [], METER, 3, BOARD)
    assert [e.pitches[0] for e in up.melody] == [e.pitches[0] + 12 for e in base.melody]
    assert melody_shift([], 3, BOARD) == 0


def test_melody_only_without_chords_or_bass():
    res = make_result({"vocals": ("melody", [QNote(i * 12, 12, 64 + i % 4, 80) for i in range(16)])}, [],
                      measures=4)
    sp = build_score(res, [solo(None)]).parts[0]
    assert [v.number for v in sp.voices] == [1, 5]
    assert sp.voices[0].stem is None
    assert any("メロディだけ" in w for w in sp.warnings)


def test_capo_and_tuning():
    res = pop_result()
    score = build_score(res, [solo(tuning="drop_d", capo=2)], ScoreOptions(difficulty=3))
    sp = score.parts[0]
    board = Fretboard(GUITAR.tuning("drop_d"), 2, GUITAR.frets)
    for e in sp.voices[0].events:
        for q, (s, f) in zip(e.pitches, e.frets):
            assert board.pitch_at(s, f) == q
    assert (0, "Capo 2") in sp.directions
    assert verify_musicxml(to_musicxml(score)).errors == []


def test_fret_texture_releases_and_drops():
    # a held low bass under a melody far up the neck cannot ring: it is released, never re-fingered
    notes = [SoloNote(0, 48, 41, 80, "bass"), SoloNote(0, 12, 60, 80, "melody"), SoloNote(12, 12, 79, 80, "melody")]
    dropped, released = fret_texture(notes, BOARD, FingeringParams.for_difficulty(3))
    assert dropped == 0 and released == 1
    assert notes[0].dur == 12
    # unplayable chord tones leave silently, melody and bass stay
    crowd = [SoloNote(0, 12, p, 80, "fill") for p in (50, 51, 52, 53, 54, 55, 56)]
    crowd += [SoloNote(0, 12, 40, 80, "bass"), SoloNote(0, 12, 77, 80, "melody")]
    dropped, _ = fret_texture(crowd, BOARD, FingeringParams.for_difficulty(1))
    assert dropped == 0
    kept = [n for n in crowd if n.dur > 0]
    assert {n.role for n in kept} >= {"bass", "melody"} and len(kept) <= 6


def test_same_pitch_struck_again_cuts_the_ringing_note():
    notes = [SoloNote(0, 48, 52, 80, "fill"), SoloNote(24, 24, 52, 80, "melody")]
    fret_texture(notes, BOARD, FingeringParams.for_difficulty(3))
    assert notes[0].dur == 24 and notes[1].dur == 24


@pytest.mark.parametrize("ts", ["4/4", "3/4", "6/8", "5/4"])
@pytest.mark.parametrize("level", [1, 3, 5])
def test_random_songs(ts, level):
    rng = np.random.default_rng(level * 7 + len(ts))
    tracks = random_song(rng, ts, measures=5)
    res = make_result(tracks, None, ts=ts, measures=5)
    res.chord_chart = make_result({}, random_chart(rng, res.grid.ticks_per_bar, 5), ts=ts, measures=5).chord_chart
    parts = [part("s1", "melody", "guitar", "solo", lower_source="bass"),
             part("s2", "harmony", "guitar", "solo")]
    score = build_score(res, parts, ScoreOptions(difficulty=level))
    rep = verify_musicxml(to_musicxml(score))
    assert rep.errors == []
    assert roundtrip_errors(score, rep) == []
    for sp in score.parts:
        check_playable(sp, level)
        check_melody_on_top(sp)


def test_midi_plays_the_staff_only(tmp_path):
    mido = pytest.importorskip("mido")
    score = build_score(pop_result(), [solo()], ScoreOptions(difficulty=4))
    sp = score.parts[0]
    path = score_to_midi(score, tmp_path / "solo.mid")
    mid = mido.MidiFile(str(path))
    ons = [m for m in mid.tracks[1] if m.type == "note_on" and m.velocity > 0]
    assert len(ons) == sum(len(e.pitches) for v in sp.voices if v.staff == 1 for e in v.events)
    assert [m.program for m in mid.tracks[1] if m.type == "program_change"] == [GUITAR.gm_program]


def test_staff_tab_midi_unchanged(tmp_path):
    mido = pytest.importorskip("mido")
    score = build_score(pop_result(), [part("g", "vocals", "guitar", "staff_tab")], ScoreOptions(difficulty=3))
    mid = mido.MidiFile(str(score_to_midi(score, tmp_path / "g.mid")))
    ons = [m for m in mid.tracks[1] if m.type == "note_on" and m.velocity > 0]
    assert len(ons) == sum(len(e.pitches) for e in score.parts[0].voices[0].events)


# ----------------------------------------------------------------------------- settings
def test_part_config_lower_source():
    kinds = {"vocals": "melody", "bass": "bass", "drums": "drums"}
    PartConfig("a", "vocals", "guitar", "solo", lower_source="bass").validate(kinds)
    PartConfig("a", "vocals", "guitar", "solo").validate(kinds)
    with pytest.raises(ValueError, match="lower_source"):
        PartConfig("a", "vocals", "guitar", "staff_tab", lower_source="bass").validate(kinds)
    with pytest.raises(ValueError, match="ドラム"):
        PartConfig("a", "vocals", "guitar", "solo", lower_source="drums").validate(kinds)
    with pytest.raises(ValueError, match="存在しない"):
        PartConfig("a", "vocals", "guitar", "solo", lower_source="nope").validate(kinds)
    with pytest.raises(ValueError, match="記譜法"):
        PartConfig("a", "vocals", "bass", "solo").validate(kinds)


def test_solo_is_suggested_not_recommended():
    res = pop_result()
    sugg = [s for s in suggest_parts(res.tracks) if s.part.notation == "solo"]
    assert len(sugg) == 1
    s = sugg[0]
    assert s.part.source == "vocals" and s.part.lower_source == "bass" and s.part.instrument == "guitar"
    assert not s.recommended and not s.part.enabled
    assert "ソロギター" in s.to_dict()["notation_label"]
    # an instrumental: the accompaniment carries the tune
    inst = make_result({"piano": ("harmony", [QNote(0, 48, 60, 80), QNote(0, 48, 64, 80)])}, CHART, measures=4)
    sugg = [s for s in suggest_parts(inst.tracks) if s.part.notation == "solo"]
    assert [(s.part.source, s.part.lower_source) for s in sugg] == [("piano", None)]


def test_solo_is_not_offered_to_claude():
    from msm.arrange.prompt import _instrument_table

    assert "solo" in GUITAR.notations and "solo" not in GUITAR.arrangement_notations
    row = next(r for r in _instrument_table().splitlines() if r.startswith("| guitar |"))
    assert "solo" not in row and "staff_tab" in row


def test_cli_part_spec_lower():
    from msm.cli import parse_part_spec

    p = parse_part_spec("source=vocals,instrument=guitar,notation=solo,lower=bass", 0)
    assert (p.notation, p.lower_source) == ("solo", "bass")
    p = parse_part_spec("source=vocals,instrument=guitar,notation=solo,lower_source=bass", 0)
    assert p.lower_source == "bass"
    assert parse_part_spec("source=vocals,instrument=guitar", 0).lower_source is None


def test_score_json_keeps_the_part(tmp_path):
    import json

    score = build_score(pop_result(), [solo()], ScoreOptions(difficulty=3))
    d = json.loads(json.dumps(score.to_dict(), ensure_ascii=False))
    p = d["parts"][0]
    assert p["notation"] == "solo" and p["config"]["lower_source"] == "bass"
    buf = io.StringIO(to_musicxml(score))
    assert "<staves>2</staves>" in buf.getvalue()
