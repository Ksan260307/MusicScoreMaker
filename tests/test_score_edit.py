"""Manual score edits (msm.score.edit): every operation, its rules and its effect on MusicXML / MIDI / TAB."""

from __future__ import annotations

import json
import random

import pytest

from msm.analysis.parts import PartConfig
from msm.score import ScoreOptions, build_score, score_to_midi, to_musicxml
from msm.score.edit import (DRUMS, EditError, MAX_OPS, apply_edits, editable_voices, editor_view, is_derived,
                            paint_chart)
from msm.score.fretboard import Fretboard
from msm.score.verify import verify_musicxml
from msm.model import QChord
from msm.theory import Chord

from .test_score_build import ALL_PARTS, part, pop_result, roundtrip_errors

SOLO = part("p21", "vocals", "guitar", "solo", lower_source="bass")


def build(parts=None, level=4, **opts):
    parts = parts if parts is not None else ALL_PARTS + [SOLO]
    return build_score(pop_result(), [PartConfig(**p.to_dict()) for p in parts], ScoreOptions(difficulty=level, **opts))


@pytest.fixture(scope="module")
def score():
    return build()


def check(score):
    """The edited score is valid, round-trips through MusicXML and every TAB note is playable."""
    score.validate()
    rep = verify_musicxml(to_musicxml(score))
    assert rep.errors == []
    assert roundtrip_errors(score, rep) == []
    for p in score.parts:
        if p.tuning is None or p.notation not in ("tab", "staff_tab", "solo"):
            continue
        board = Fretboard(p.tuning, p.capo, p.instrument.frets)
        for v in p.voices:
            for e in v.events:
                assert e.frets is not None and len(e.frets) == len(e.pitches), (p.id, e)
                for q, (s, f) in zip(e.pitches, e.frets):
                    assert board.pitch_at(s, f) == q and 0 <= f <= board.max_fret
                if is_derived(p, v) or p.notation == "tab":
                    strings = [s for s, _ in e.frets]
                    assert len(strings) == len(set(strings)), (p.id, e)
        derived = [v for v in p.voices if is_derived(p, v)]
        if derived:  # the TAB plays exactly the staff's notes
            staff = sorted((e.tick, q) for v in editable_voices(p) for e in v.events for q in e.pitches)
            tab = sorted((e.tick, q) for e in derived[0].events for q in e.pitches)
            assert sorted(set(staff)) == tab, p.id


def events(score, pid, voice=None):
    p = score.part(pid)
    vs = editable_voices(p) if voice is None else [v for v in p.voices if v.number == voice]
    return [(e.tick, e.dur, e.pitches or e.drums) for v in vs for e in v.events]


# ----------------------------------------------------------------------------- notes
def test_original_score_is_not_changed(score):
    before = json.dumps(score.to_dict())
    apply_edits(score, [{"op": "delete_note", "part": "p1", "tick": 0}])
    assert json.dumps(score.to_dict()) == before


def test_add_update_delete_on_a_staff(score):
    first = events(score, "p1")[0]
    s = apply_edits(score, [
        {"op": "update_note", "part": "p1", "tick": 0, "pitch": first[2][0], "to_pitch": first[2][0] + 2},
        {"op": "delete_note", "part": "p1", "tick": 6, "pitch": events(score, "p1")[1][2][0]},
        {"op": "add_note", "part": "p1", "tick": 6, "dur": 6, "pitch": 70, "velocity": 100},
    ])
    ev = events(s, "p1")
    assert ev[0] == (0, first[1], (first[2][0] + 2,))
    assert ev[1] == (6, 6, (70,))
    assert s.part("p1").voices[0].events[1].velocity == 100
    assert s.edits[0]["op"] == "update_note" and s.to_dict()["edits"] == s.edits
    check(s)


def test_moving_a_note_shortens_what_it_overlaps(score):
    # p7 (cello) plays quarter notes: put one at the second eighth of the first quarter
    s = apply_edits(score, [{"op": "update_note", "part": "p7", "tick": 12, "pitch": events(score, "p7")[1][2][0],
                             "to_tick": 6}])
    ev = events(s, "p7")
    assert ev[0][:2] == (0, 6)  # the first note now ends where the moved one starts
    assert ev[1][:2] == (6, 12)
    assert all(a[0] + a[1] <= b[0] for a, b in zip(ev, ev[1:]))
    check(s)


def test_a_long_note_stops_at_the_next_one(score):
    s = apply_edits(score, [{"op": "update_note", "part": "p7", "tick": 0, "pitch": events(score, "p7")[0][2][0],
                             "dur": 48}])
    assert events(s, "p7")[0][1] == 12  # the next note starts on beat 2


def test_same_onset_joins_the_chord_or_replaces_a_single_line(score):
    q = events(score, "p8", 1)[0]
    s = apply_edits(score, [{"op": "add_note", "part": "p8", "voice": 1, "tick": q[0], "dur": 3, "pitch": 88}])
    ev = events(s, "p8", 1)[0]
    assert ev[2] == tuple(sorted(q[2] + (88,))) and ev[1] == q[1]  # joins and takes the chord's length
    s = apply_edits(score, [{"op": "add_note", "part": "p1", "tick": 0, "dur": 6, "pitch": 60}])
    assert events(s, "p1")[0][2] == (60,)  # a voice part sings one note at a time
    check(s)


def test_polyphony_limit(score):
    ops = [{"op": "add_note", "part": "p6", "tick": 0, "dur": 12, "pitch": p} for p in (40, 43, 47)]
    with pytest.raises(EditError, match="2 音まで"):
        apply_edits(score, ops)


def test_delete_whole_event_and_chord_member(score):
    q = next(e for e in events(score, "p8", 5) if len(e[2]) > 1)  # left-hand chords
    s = apply_edits(score, [{"op": "delete_note", "part": "p8", "voice": 5, "tick": q[0], "pitch": q[2][0]}])
    assert next(e for e in events(s, "p8", 5) if e[0] == q[0])[2] == q[2][1:]
    s = apply_edits(score, [{"op": "delete_note", "part": "p8", "voice": 5, "tick": q[0]}])
    assert all(e[0] != q[0] for e in events(s, "p8", 5))


def test_moving_between_hands(score):
    rh = events(score, "p8", 1)[0]
    s = apply_edits(score, [{"op": "update_note", "part": "p8", "voice": 1, "tick": rh[0], "pitch": rh[2][-1],
                             "to_voice": 5}])
    assert rh[2][-1] in events(s, "p8", 5)[0][2]
    assert all(e[0] != rh[0] for e in events(s, "p8", 1))  # its only note moved to the left hand
    check(s)


def test_triplets_keep_notation_and_midi_in_step(score):
    s = apply_edits(score, [{"op": "add_note", "part": "p7", "tick": 4, "dur": 4, "pitch": 50}])
    ev = events(s, "p7")
    assert [e[:2] for e in ev[:2]] == [(0, 4), (4, 4)]  # the beat became a triplet beat
    check(s)


def test_notes_past_the_end_are_clipped(score):
    end = score.total_ticks
    s = apply_edits(score, [{"op": "delete_note", "part": "p7", "tick": end - 12},
                            {"op": "add_note", "part": "p7", "tick": end - 3, "dur": 48, "pitch": 48}])
    assert events(s, "p7")[-1][:2] == (end - 3, 3)
    check(s)


# ----------------------------------------------------------------------------- TAB
def test_tab_copy_follows_the_staff(score):
    g = score.part("p2")
    e0 = g.voices[0].events[0]
    s = apply_edits(score, [
        {"op": "update_note", "part": "p2", "tick": 0, "pitch": e0.pitches[0], "to_pitch": e0.pitches[0] + 1},
        {"op": "add_note", "part": "p2", "tick": 6, "dur": 3, "pitch": 52},
    ])
    g2 = s.part("p2")
    assert g2.voices[0].events[0].frets[0][0] == e0.frets[0][0]  # a nudged note stays on its string
    untouched = {(e.tick, e.pitches): e.frets for e in g.voices[0].events[3:]}
    assert all(untouched[(e.tick, e.pitches)] == e.frets for e in g2.voices[0].events[3:])
    check(s)


def test_set_fret_and_its_rules(score):
    e0 = score.part("p2").voices[0].events[0]
    pitch = e0.pitches[0]  # E4 (64)
    board = Fretboard(score.part("p2").tuning, 0, 22)
    other = next(st for st, _ in board.positions(pitch) if st != e0.frets[0][0])
    s = apply_edits(score, [{"op": "set_fret", "part": "p2", "tick": 0, "pitch": pitch, "string": other}])
    assert s.part("p2").voices[0].events[0].frets[0][0] == other
    assert s.part("p2").voices[1].events[0].frets[0][0] == other  # the TAB staff shows it
    check(s)
    with pytest.raises(EditError, match="6 弦では弾けません"):  # E4 is 24 frets up the low E string
        apply_edits(score, [{"op": "set_fret", "part": "p2", "tick": 0, "pitch": pitch, "string": 6}])
    with pytest.raises(EditError, match="1〜6"):
        apply_edits(score, [{"op": "set_fret", "part": "p2", "tick": 0, "pitch": pitch, "string": 9}])
    with pytest.raises(EditError, match="TAB 譜がありません"):
        apply_edits(score, [{"op": "set_fret", "part": "p1", "tick": 0, "pitch": 64, "string": 1}])


def test_two_notes_cannot_share_a_string(score):
    pitch = score.part("p2").voices[0].events[0].pitches[0]  # E4 on the open first string
    s = apply_edits(score, [{"op": "add_note", "part": "p2", "tick": 0, "dur": 6, "pitch": pitch + 5}])
    e = s.part("p2").voices[0].events[0]
    assert len({st for st, _ in e.frets}) == 2
    taken = dict(zip(e.pitches, e.frets))[pitch][0]
    with pytest.raises(EditError, match="使っています"):
        apply_edits(s, [{"op": "set_fret", "part": "p2", "tick": 0, "pitch": pitch + 5, "string": taken}])


def test_unplayable_pitch_is_refused(score):
    with pytest.raises(EditError, match="弾けない高さ"):
        apply_edits(score, [{"op": "add_note", "part": "p3", "tick": 0, "dur": 6, "pitch": 40}])
    with pytest.raises(EditError, match="6 音まで"):
        apply_edits(score, [{"op": "add_note", "part": "p2", "tick": 0, "dur": 6, "pitch": p} for p in
                            (40, 45, 50, 55, 59, 64, 69)])
    with pytest.raises(EditError, match="6 本の弦"):  # two notes only the first string can play
        apply_edits(score, [{"op": "add_note", "part": "p2", "tick": 0, "dur": 6, "pitch": p} for p in (85, 86)])


def test_solo_guitar_voices_and_merged_tab(score):
    sp = score.part("p21")
    mel = sp.voices[0].events[0]
    s = apply_edits(score, [
        {"op": "add_note", "part": "p21", "voice": 2, "tick": 6, "dur": 6, "pitch": 45},
        {"op": "update_note", "part": "p21", "voice": 1, "tick": mel.tick, "pitch": mel.pitches[0],
         "to_pitch": mel.pitches[0] + 2},
    ])
    tab = next(v for v in s.part("p21").voices if is_derived(s.part("p21"), v))
    assert any(e.tick == 6 and 45 in e.pitches for e in tab.events)
    check(s)


def test_solo_without_accompaniment_gets_one(score):
    melody_only = build([part("s1", "vocals", "guitar", "solo")], level=1, chord_symbols="none")
    sp = melody_only.part("s1")
    had_acc = any(v.number == 2 for v in sp.voices)
    s = apply_edits(melody_only, [{"op": "add_note", "part": "s1", "voice": 2, "tick": 0, "dur": 12, "pitch": 40}])
    voices = {v.number: v for v in s.part("s1").voices}
    assert 2 in voices and voices[1].stem == "up" and voices[2].stem == "down"
    assert had_acc or len(voices[2].events) == 1
    assert any(v["number"] == 2 for v in editor_view(melody_only)["parts"][0]["voices"])
    check(s)


# ----------------------------------------------------------------------------- drums
def test_drum_hits_and_feet_voice(score):
    hands = events(score, "p11", 1)
    snare = next(e for e in hands if "snare" in e[2])
    s = apply_edits(score, [
        {"op": "add_note", "part": "p11", "tick": 3, "dur": 3, "drum": "kick"},
        {"op": "update_note", "part": "p11", "tick": snare[0], "drum": "snare", "to_drum": "tom_high"},
        {"op": "delete_note", "part": "p11", "voice": 1, "tick": 0, "drum": "crash"},
    ])
    assert (3, 3, ("kick",)) in events(s, "p11", 2)
    moved = next(e for e in events(s, "p11", 1) if e[0] == snare[0])
    assert "tom_high" in moved[2] and "snare" not in moved[2]
    assert "crash" not in next(e for e in events(s, "p11", 1) if e[0] == 0)[2]
    assert s.part("p11").stats["hits"] > 0
    check(s)
    with pytest.raises(EditError, match="ドラムの種類"):
        apply_edits(score, [{"op": "add_note", "part": "p11", "tick": 0, "dur": 3, "drum": "cowbell"}])


# ----------------------------------------------------------------------------- chords / key / meta
def test_paint_chart():
    C, G, F = (Chord.parse(x) for x in "C G F".split())
    chart = [QChord(0, 48, C), QChord(48, 48, G)]
    assert [(c.tick, c.dur, c.chord) for c in paint_chart(chart, 24, 48, F)] == [(0, 24, C), (24, 24, F), (48, 48, G)]
    assert [(c.tick, c.dur, c.chord) for c in paint_chart(chart, 48, 96, C)] == [(0, 96, C)]  # merges
    assert [(c.tick, c.dur) for c in paint_chart([], 0, 12, None)] == [(0, 12)]


def test_set_chord_changes_every_chord_part(score):
    s = apply_edits(score, [{"op": "set_chord", "tick": 24, "symbol": "Dm7"}])
    assert [(c.tick, c.label()) for c in s.chords[:3]] == [(0, "C"), (24, "Dm7"), (48, "Am")]
    gch = s.part("p12")
    assert any(c.tick == 24 and c.chord == Chord.parse("Dm7") for c in gch.chords)
    assert "Dm7" in gch.shapes  # a diagram for the new chord
    slashes = [e.tick for e in gch.voices[0].events]
    assert 24 in slashes
    check(s)
    xml = to_musicxml(s)
    assert "minor-seventh" in xml


def test_remove_and_no_chord(score):
    s = apply_edits(score, [{"op": "set_chord", "tick": 48, "symbol": ""}])
    assert [(c.tick, c.label()) for c in s.chords[:2]] == [(0, "C"), (96, "F")]
    s = apply_edits(score, [{"op": "set_chord", "tick": 48, "symbol": "N.C."}])
    assert s.chords[1].chord is None
    assert not any(e.tick == 48 for e in s.part("p12").voices[0].events)  # no slashes without a chord
    with pytest.raises(EditError, match="変わり目がありません"):
        apply_edits(score, [{"op": "set_chord", "tick": 12, "symbol": ""}])
    with pytest.raises(EditError, match="読み取れません"):
        apply_edits(score, [{"op": "set_chord", "tick": 0, "symbol": "Hm"}])


def test_chords_follow_part_transposition():
    s = build([part("a", "vocals", "voice", "staff"), part("b", "chords", "guitar", "chords", transpose=2)],
              chord_symbols="all")
    s2 = apply_edits(s, [{"op": "set_chord", "tick": 0, "symbol": "F"}])
    assert s2.part("a").chords[0].chord == Chord.parse("F")
    assert s2.part("b").chords[0].chord == Chord.parse("G")


def test_set_key_meta_and_rename(score):
    s = apply_edits(score, [{"op": "set_key", "key": "Am"}, {"op": "set_meta", "title": " 新しい  曲 ", "tempo": 88.5,
                                                             "composer": "作曲者", "arranger": "編曲者"},
                            {"op": "rename_part", "part": "p1", "name": "うた"}])
    assert s.key.name == "A minor" and s.part("p1").key.name == "A minor"
    assert s.part("p5").key == s.key  # concert key; the writer transposes for B♭
    assert (s.title, s.tempo, s.composer, s.arranger) == ("新しい 曲", 88.5, "作曲者", "編曲者")
    assert s.part("p1").name == "うた"
    xml = to_musicxml(s)
    assert "新しい 曲" in xml and "うた" in xml and "<fifths>0</fifths>" in xml
    check(s)
    for bad, msg in [({"op": "set_key", "key": "X"}, "調"), ({"op": "set_meta", "tempo": 5}, "テンポ"),
                     ({"op": "rename_part", "part": "p1", "name": " "}, "パート名"),
                     ({"op": "set_meta", "title": "x" * 201}, "200")]:
        with pytest.raises(EditError, match=msg):
            apply_edits(score, [bad])


def test_set_key_keeps_chord_diagrams():
    s = build([part("g", "chords", "guitar", "chords")])
    s2 = apply_edits(s, [{"op": "set_key", "key": "Eb"}, {"op": "set_chord", "tick": 0, "symbol": "Db"}])
    sym = s2.part("g").chords[0].chord.symbol(s2.part("g").key)
    assert sym == "D♭" or sym == "Db"
    assert sym in s2.part("g").shapes


def test_transpose_range_and_part(score):
    before = events(score, "p1")
    s = apply_edits(score, [{"op": "transpose", "part": "p1", "semitones": 12, "from_tick": 48, "to_tick": 96}])
    after = events(s, "p1")
    for a, b in zip(before, after):
        assert b[2] == tuple(q + (12 if 48 <= a[0] < 96 else 0) for q in a[2])
    small = build([part("a", "vocals", "voice", "staff"), part("b", "bass", "cello", "staff"),
                   part("d", "drums", "drums", "percussion")])
    s = apply_edits(small, [{"op": "transpose", "semitones": -1}])
    assert events(s, "b")[0][2][0] == events(small, "b")[0][2][0] - 1
    assert events(s, "a")[0][2][0] == events(small, "a")[0][2][0] - 1
    assert events(s, "d") == events(small, "d")  # drums are not transposed
    check(s)
    with pytest.raises(EditError, match="弾けない高さ"):  # the ukulele part cannot go below C4
        apply_edits(score, [{"op": "transpose", "semitones": -12}])
    with pytest.raises(EditError, match="移調"):
        apply_edits(score, [{"op": "transpose", "semitones": 0}])


# ----------------------------------------------------------------------------- errors / incremental
@pytest.mark.parametrize("op,msg", [
    ({"op": "nope"}, "不明な操作"),
    ("text", "不明な操作"),
    ({"op": "add_note", "part": "zz", "tick": 0, "dur": 3, "pitch": 60}, "パート 'zz'"),
    ({"op": "add_note", "part": "p12", "tick": 0, "dur": 3, "pitch": 60}, "コード譜"),
    ({"op": "add_note", "part": "p1", "voice": 7, "tick": 0, "dur": 3, "pitch": 60}, "声部 7"),
    ({"op": "add_note", "part": "p1", "tick": -1, "dur": 3, "pitch": 60}, "範囲外"),
    ({"op": "add_note", "part": "p1", "tick": 10 ** 6, "dur": 3, "pitch": 60}, "範囲外"),
    ({"op": "add_note", "part": "p1", "tick": 1.5, "dur": 3, "pitch": 60}, "整数"),
    ({"op": "add_note", "part": "p1", "tick": True, "dur": 3, "pitch": 60}, "整数"),
    ({"op": "add_note", "part": "p1", "tick": 0, "dur": 0, "pitch": 60}, "長さ"),
    ({"op": "add_note", "part": "p1", "tick": 0, "dur": 3, "pitch": 200}, "0〜127"),
    ({"op": "add_note", "part": "p1", "tick": 0, "dur": 3}, "pitch を指定"),
    ({"op": "add_note", "part": "p1", "tick": 0, "dur": 3, "pitch": 60, "velocity": 0}, "強さ"),
    ({"op": "add_note", "part": "p1", "tick": 0, "dur": 3, "drum": "snare"}, "ドラム譜ではありません"),
    ({"op": "update_note", "part": "p1", "tick": 0, "pitch": 30}, "見つかりません"),
    ({"op": "delete_note", "part": "p1", "tick": 1}, "見つかりません"),
    ({"op": "transpose", "part": "p11", "semitones": 2}, "ドラム譜"),
])
def test_errors_name_the_operation(score, op, msg):
    with pytest.raises(EditError) as e:
        apply_edits(score, [{"op": "set_meta", "title": "ok"}, op])
    assert str(e.value).startswith("2 番目の編集") and msg in str(e.value)


def test_limits(score):
    with pytest.raises(EditError, match="リスト"):
        apply_edits(score, {"op": "set_meta"})
    with pytest.raises(EditError, match=str(MAX_OPS)):
        apply_edits(score, [{"op": "set_meta", "title": "x"}] * (MAX_OPS + 1))


def test_incremental_application_matches_a_full_replay(score):
    ops = [{"op": "add_note", "part": "p1", "tick": 3, "dur": 3, "pitch": 66},
           {"op": "set_chord", "tick": 12, "symbol": "G7"},
           {"op": "update_note", "part": "p7", "tick": 0, "pitch": events(score, "p7")[0][2][0], "to_pitch": 40}]
    full = apply_edits(score, ops)
    step = apply_edits(apply_edits(score, ops[:2]), ops, start=2)
    assert full.to_dict() == step.to_dict()


def test_midi_follows_the_edits(score, tmp_path):
    mido = pytest.importorskip("mido")
    s = apply_edits(score, [{"op": "set_meta", "tempo": 60}, {"op": "add_note", "part": "p7", "tick": 4, "dur": 4,
                                                              "pitch": 50}])
    mid = mido.MidiFile(str(score_to_midi(s, tmp_path / "e.mid")))
    tempos = [m.tempo for m in mid.tracks[0] if m.type == "set_tempo"]
    assert tempos and abs(mido.tempo2bpm(tempos[0]) - 60) < 0.01
    assert any(m.type == "note_on" and m.note == 50 and m.velocity for t in mid.tracks for m in t)


def test_editor_view(score):
    v = editor_view(score)
    assert v["ticks_per_bar"] == 48 and v["measure_count"] == 4 and v["triplets"] is True
    by = {p["id"]: p for p in v["parts"]}
    assert by["p12"]["chart"] and by["p12"]["voices"] == []
    assert [x["number"] for x in by["p2"]["voices"]] == [1]  # the TAB copy is not edited directly
    assert by["p2"]["fretted"] and len(by["p2"]["strings"]) == 6 and by["p2"]["strings"][0] == 64
    assert [x["label"] for x in by["p8"]["voices"]] == ["右手", "左手"]
    assert by["p11"]["percussion"] and set(by["p11"]["drums"]) == set(DRUMS)
    assert [x["label"] for x in by["p21"]["voices"]][:2] == ["メロディ", "伴奏（ベース・和音）"]
    assert v["chords"][0] == [0, 48, "C"]
    json.dumps(v)


@pytest.mark.parametrize("seed", range(6))
def test_random_edit_sessions_stay_valid(score, seed):
    """Random sequences of edits on every part keep the score valid and playable (or fail cleanly)."""
    rng = random.Random(seed)
    s = score
    applied = []
    for _ in range(40):
        p = rng.choice([p for p in s.parts if p.notation != "chords"])
        voices = editable_voices(p)
        v = rng.choice(voices)
        tick = rng.randrange(0, s.total_ticks // 3) * 3
        kind = rng.random()
        if p.is_percussion:
            op = {"op": "add_note", "part": p.id, "tick": tick, "dur": 3, "drum": rng.choice(DRUMS)}
        elif kind < 0.4 or not v.events:
            lo, hi = p.instrument.range
            op = {"op": "add_note", "part": p.id, "voice": v.number, "tick": tick, "dur": rng.choice([3, 4, 6, 12, 24]),
                  "pitch": rng.randint(max(lo, 40), min(hi, 84))}
        else:
            e = rng.choice(v.events)
            q = rng.choice(e.pitches)
            if kind < 0.6:
                op = {"op": "delete_note", "part": p.id, "voice": v.number, "tick": e.tick, "pitch": q}
            elif kind < 0.8:
                op = {"op": "update_note", "part": p.id, "voice": v.number, "tick": e.tick, "pitch": q,
                      "to_tick": tick, "to_pitch": q + rng.choice([-2, -1, 1, 2])}
            else:
                op = {"op": "update_note", "part": p.id, "voice": v.number, "tick": e.tick, "pitch": q,
                      "dur": rng.choice([3, 6, 9, 12, 18, 24])}
        try:
            s = apply_edits(s, applied + [op], start=len(applied))
            applied.append(op)
        except EditError:
            continue
    assert len(applied) > 20
    check(s)
    assert apply_edits(score, applied).to_dict() == s.to_dict()
