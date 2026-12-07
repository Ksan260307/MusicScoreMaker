"""Score building and MusicXML / MIDI export: every notation, difficulty and meter round-trips."""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from msm.analysis.parts import PartConfig
from msm.audio.midi_io import load_midi
from msm.model import QNote
from msm.score import ScoreError, ScoreOptions, build_score, score_to_midi, to_musicxml, write_musicxml
from msm.score.musicxml import written_shift
from msm.score.verify import verify_musicxml

from .score_util import basic_drums, block_harmony, make_result, random_chart, random_song, scale_melody

CHART = [(0, 48, "C"), (48, 48, "Am"), (96, 24, "F"), (120, 24, "G7"), (144, 48, "C")]


def pop_result(**kw):
    tracks = {
        "vocals": ("melody", scale_melody(64, 32, 6)),
        "bass": ("bass", [QNote(i * 12, 12, [36, 33, 29, 31][(i // 4) % 4], 90) for i in range(16)]),
        "piano": ("harmony", block_harmony(CHART)),
        "drums": ("drums", basic_drums(4, ghost=True)),
    }
    return make_result(tracks, CHART, measures=4, **kw)


def part(pid, source, instrument, notation, **kw) -> PartConfig:
    return PartConfig(id=pid, source=source, instrument=instrument, notation=notation, **kw)


ALL_PARTS = [
    part("p1", "vocals", "voice", "staff"),
    part("p2", "vocals", "guitar", "staff_tab"),
    part("p3", "vocals", "ukulele", "tab"),
    part("p4", "vocals", "alto_sax", "staff"),
    part("p5", "vocals", "tenor_sax", "staff"),
    part("p6", "bass", "bass", "staff_tab"),
    part("p7", "bass", "cello", "staff"),
    part("p8", "piano", "piano", "grand"),
    part("p9", "piano", "guitar", "staff_tab"),
    part("p10", "piano", "ukulele", "tab"),
    part("p11", "drums", "drums", "percussion"),
    part("p12", "chords", "guitar", "chords"),
    part("p13", "chords", "ukulele", "chords"),
    part("p14", "chords", "piano", "chords"),
    part("p15", "piano", "guitar", "staff", tuning="drop_d", capo=2),
    part("p16", "vocals", "flute", "staff", octave_shift=12),
    part("p17", "bass", "bass5", "tab"),
    part("p18", "vocals", "baritone_ukulele", "staff_tab"),
    part("p19", "vocals", "clarinet", "staff"),
    part("p20", "vocals", "trumpet", "staff"),
]


def roundtrip_errors(score, rep) -> list[str]:
    """Notes read back from MusicXML must equal the score's events (written pitch)."""
    errs = []
    for i, p in enumerate(score.parts):
        pid = f"P{i + 1}"
        if p.is_percussion or p.notation == "chords":
            continue
        sh = written_shift(p)
        for st in range(1, len(p.staves) + 1):
            exp = sorted((e.tick, e.dur, q + sh) for v in p.voices if v.staff == st for e in v.events
                         for q in e.pitches)
            got = rep.events(pid, st)
            if exp != got:
                errs.append(f"{p.name} staff {st}: {len(exp)} vs {len(got)}")
    return errs


@pytest.mark.parametrize("level", [1, 2, 3, 4, 5])
def test_all_notations_round_trip(level):
    res = pop_result()
    score = build_score(res, [PartConfig(**p.to_dict()) for p in ALL_PARTS], ScoreOptions(difficulty=level))
    xml = to_musicxml(score)
    rep = verify_musicxml(xml)
    assert rep.errors == []
    assert roundtrip_errors(score, rep) == []
    assert len(rep.parts) == len(ALL_PARTS) and all(p.measures == 4 for p in rep.parts.values())


@pytest.mark.parametrize("ts", ["4/4", "3/4", "6/8", "12/8", "2/4", "2/2", "3/8", "5/4"])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("level", [1, 3, 5])
def test_random_songs_in_every_meter(ts, seed, level):
    rng = np.random.default_rng(seed * 100 + level)
    tracks = random_song(rng, ts, measures=5)
    res = make_result(tracks, None, ts=ts, measures=5)
    bar = res.grid.ticks_per_bar
    res.chord_chart = make_result({}, random_chart(rng, bar, 5), ts=ts, measures=5).chord_chart
    parts = [part("m", "melody", "voice", "staff"), part("g", "melody", "guitar", "staff_tab"),
             part("b", "bass", "bass", "staff_tab"), part("h", "harmony", "piano", "grand"),
             part("hg", "harmony", "guitar", "tab"), part("d", "drums", "drums", "percussion"),
             part("c", "chords", "guitar", "chords"), part("u", "chords", "ukulele", "chords")]
    score = build_score(res, parts, ScoreOptions(difficulty=level))
    rep = verify_musicxml(to_musicxml(score))
    assert rep.errors == []
    assert roundtrip_errors(score, rep) == []


def test_default_parts_and_metadata():
    res = pop_result()
    score = build_score(res, options=ScoreOptions(title="テスト", composer="作曲者"))
    names = [p.notation for p in score.parts]
    assert "percussion" in names and "chords" in names and "grand" in names
    xml = to_musicxml(score)
    root = ET.fromstring(xml.encode("utf-8"))
    assert root.findtext("work/work-title") == "テスト"
    assert root.findtext("identification/creator") == "作曲者"
    assert root.find("part/measure/direction/direction-type/metronome/per-minute").text == "120"
    assert xml.startswith('<?xml version="1.0" encoding="UTF-8"') and "<!DOCTYPE score-partwise" in xml
    assert root.findall("part")[0].findall("measure")[-1].find("barline/bar-style").text == "light-heavy"


def _part_el(xml: str, index: int) -> ET.Element:
    return ET.fromstring(xml.encode("utf-8")).findall("part")[index]


def test_guitar_staff_tab_encoding():
    res = pop_result()
    score = build_score(res, [part("g", "vocals", "guitar", "staff_tab", difficulty=5)])
    xml = to_musicxml(score)
    p = _part_el(xml, 0)
    attrs = p.find("measure/attributes")
    assert attrs.findtext("staves") == "2"
    clefs = attrs.findall("clef")
    assert clefs[0].findtext("sign") == "G" and clefs[0].findtext("clef-octave-change") == "-1"
    assert clefs[1].findtext("sign") == "TAB"
    sd = attrs.find("staff-details")
    assert sd.get("number") == "2" and sd.findtext("staff-lines") == "6"
    tunings = [(t.findtext("tuning-step"), t.findtext("tuning-octave")) for t in sd.findall("staff-tuning")]
    assert tunings == [("E", "2"), ("A", "2"), ("D", "3"), ("G", "3"), ("B", "3"), ("E", "4")]
    rep = verify_musicxml(xml)
    tab_notes = [n for n in rep.parts["P1"].notes if n.staff == 2 and not n.rest]
    assert tab_notes and all(n.string_fret is not None for n in tab_notes)
    open_pitch = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
    assert all(open_pitch[n.string_fret[0]] + n.string_fret[1] == n.pitch for n in tab_notes)
    assert p.find("measure/backup") is not None


def test_capo_and_tuning_in_tab():
    res = pop_result()
    score = build_score(res, [part("g", "piano", "guitar", "tab", capo=3, tuning="drop_d", difficulty=5)])
    xml = to_musicxml(score)
    sd = _part_el(xml, 0).find("measure/attributes/staff-details")
    assert sd.findtext("capo") == "3"
    assert sd.find("staff-tuning").findtext("tuning-step") == "D"
    rep = verify_musicxml(xml)
    open_pitch = {6: 38, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
    notes = [n for n in rep.parts["P1"].notes if not n.rest]
    assert all(open_pitch[n.string_fret[0]] + 3 + n.string_fret[1] == n.pitch for n in notes)
    assert any("Capo 3" == w.text for w in _part_el(xml, 0).iter("words"))


@pytest.mark.parametrize("instrument,shift,fifths,chromatic", [("clarinet", 2, 2, -2), ("trumpet", 2, 2, -2),
                                                                ("alto_sax", 9, 3, -9), ("tenor_sax", 14, 2, -2)])
def test_transposing_instruments(instrument, shift, fifths, chromatic):
    res = pop_result()
    score = build_score(res, [part("x", "vocals", instrument, "staff", difficulty=5)])
    xml = to_musicxml(score)
    attrs = _part_el(xml, 0).find("measure/attributes")
    assert attrs.findtext("key/fifths") == str(fifths)
    assert attrs.findtext("transpose/chromatic") == str(chromatic)
    if shift >= 12:
        assert attrs.findtext("transpose/octave-change") == "-1"
    rep = verify_musicxml(xml)
    sounding = sorted(p for e in score.parts[0].voices[0].events for p in e.pitches)
    written = sorted(n.pitch for n in rep.parts["P1"].notes if not n.rest and not n.tie_stop)
    assert written == [p + shift for p in sounding]
    assert rep.parts["P1"].transpose_chromatic == -shift


def test_drum_part_encoding():
    res = pop_result()
    score = build_score(res, [part("d", "drums", "drums", "percussion", difficulty=5)])
    xml = to_musicxml(score)
    root = ET.fromstring(xml.encode("utf-8"))
    sp = root.find("part-list/score-part")
    assert {mi.findtext("midi-unpitched") for mi in sp.findall("midi-instrument")} == {"37", "39", "43", "50"}
    assert all(mi.findtext("midi-channel") == "10" for mi in sp.findall("midi-instrument"))
    p = root.find("part")
    assert p.find("measure/attributes/clef/sign").text == "percussion"
    assert p.find("measure/attributes/key") is None
    notes = [n for n in p.iter("note") if n.find("unpitched") is not None]
    kick = [n for n in notes if n.find("instrument").get("id") == "P1-I37"]
    assert kick and all(n.findtext("unpitched/display-step") == "F" and n.findtext("stem") == "down" for n in kick)
    hats = [n for n in notes if n.find("instrument").get("id") == "P1-I43"]
    assert hats and all(n.findtext("notehead") == "x" and n.findtext("stem") == "up" for n in hats)
    ghosts = [n for n in notes if n.find("notehead") is not None and n.find("notehead").get("parentheses") == "yes"]
    assert len(ghosts) == 16  # one ghost note per beat
    assert verify_musicxml(xml).errors == []


def test_drum_ghosts_removed_at_level_4():
    score = build_score(pop_result(), [part("d", "drums", "drums", "percussion", difficulty=4)])
    assert "parentheses=\"yes\"" not in to_musicxml(score)


def test_chord_chart_with_diagrams():
    res = pop_result()
    score = build_score(res, [part("c", "chords", "guitar", "chords", difficulty=3),
                              part("u", "chords", "ukulele", "chords", difficulty=3),
                              part("k", "chords", "piano", "chords", difficulty=3)])
    xml = to_musicxml(score)
    rep = verify_musicxml(xml)
    assert rep.errors == []
    g = rep.parts["P1"]
    assert [(t, r) for t, r, _, _ in g.harmonies] == [(0, "C"), (48, "A"), (96, "F"), (120, "G"), (144, "C")]
    assert all(frame for *_, frame in g.harmonies)
    assert not any(frame for *_, frame in rep.parts["P3"].harmonies)  # piano: no diagrams
    slashes = [n for n in g.notes if n.slash]
    assert len(slashes) == 16 and all(n.dur == 12 for n in slashes)
    root = ET.fromstring(xml.encode("utf-8"))
    frame = root.find("part/measure/harmony/frame")
    notes = {(fn.findtext("string"), fn.findtext("fret")) for fn in frame.findall("frame-note")}
    assert notes == {("5", "3"), ("4", "2"), ("3", "0"), ("2", "1"), ("1", "0")}  # C = x32010
    uframe = root.findall("part")[1].find("measure/harmony/frame")
    assert uframe.findtext("frame-strings") == "4"
    kinds = [h.find("kind").get("text") for h in root.find("part").iter("harmony")]
    assert kinds[1] == "m" and kinds[3] == "7"


def test_chord_chart_barre_and_first_fret():
    res = make_result({}, [(0, 48, "F"), (48, 48, "B"), (96, 48, "C#m")], measures=3)
    score = build_score(res, [part("c", "chords", "guitar", "chords", difficulty=4)])
    root = ET.fromstring(to_musicxml(score).encode("utf-8"))
    frames = [h.find("frame") for h in root.iter("harmony")]
    barre = [fn.find("barre").get("type") for fn in frames[0].findall("frame-note") if fn.find("barre") is not None]
    assert barre == ["start", "stop"]
    assert frames[2].findtext("first-fret") == "4"  # C#m x46654


def test_chord_chart_capo_shows_shapes():
    res = make_result({}, [(0, 48, "A"), (48, 48, "D"), (96, 48, "E")], key="A", measures=3)
    score = build_score(res, [part("c", "chords", "guitar", "chords", difficulty=2)],
                        ScoreOptions(auto_capo=False))
    assert score.parts[0].capo == 0
    score = build_score(res, [part("c", "chords", "guitar", "chords", difficulty=2, capo=2)])
    shapes = score.parts[0].shapes
    assert shapes["A"].text() == "320003" and shapes["D"].text() == "x32010" and shapes["E"].text() == "xx0232"
    res2 = make_result({}, [(0, 48, "Bb"), (48, 48, "Eb"), (96, 48, "F"), (144, 48, "Gm")], key="Bb", measures=4)
    score = build_score(res2, [part("c", "chords", "guitar", "chords", difficulty=2)], ScoreOptions(auto_capo=True))
    assert score.parts[0].capo == 3


def test_global_transpose_and_part_transpose():
    res = pop_result()
    score = build_score(res, [part("v", "vocals", "voice", "staff", difficulty=5),
                              part("c", "chords", "guitar", "chords", difficulty=5)], ScoreOptions(transpose=2))
    assert score.key.tonic == 2
    src = sorted(n.pitch for n in res.track("vocals").q_notes)
    got = sorted(p for e in score.parts[0].voices[0].events for p in e.pitches)
    assert got == [p + 2 for p in src]
    assert [c.chord.symbol() for c in score.parts[1].chords] == ["D", "Bm", "G", "A7", "D"]
    score = build_score(res, [part("v", "vocals", "voice", "staff", difficulty=5, transpose=-3)])
    assert score.parts[0].key.tonic == 9
    xml = to_musicxml(score)
    assert _part_el(xml, 0).findtext("measure/attributes/key/fifths") == "3"


def test_octave_shift_and_range_warnings():
    res = pop_result()
    score = build_score(res, [part("f", "vocals", "flute", "staff", difficulty=5, octave_shift=-24)])
    assert any("音域外" in w for w in score.warnings)
    score = build_score(res, [part("g", "vocals", "guitar", "tab", difficulty=5, octave_shift=24)])
    assert all(e.pitches[0] <= 86 for e in score.parts[0].voices[0].events)  # folded into the guitar range


def test_grand_staff_split():
    res = pop_result()
    score = build_score(res, [part("p", "piano", "piano", "grand", difficulty=5)])
    rh, lh = score.parts[0].voices
    assert all(p >= 60 for e in rh.events for p in e.pitches) and all(p < 60 for e in lh.events for p in e.pitches)
    assert (rh.number, rh.staff, lh.number, lh.staff) == (1, 1, 5, 2)
    xml = to_musicxml(score)
    clefs = [c.findtext("sign") for c in _part_el(xml, 0).find("measure/attributes").findall("clef")]
    assert clefs == ["G", "F"]


@pytest.mark.parametrize("level", [1, 2])
def test_easy_accompaniment_uses_block_chords(level):
    res = pop_result()
    score = build_score(res, [part("p", "piano", "piano", "grand", difficulty=level),
                              part("g", "piano", "guitar", "staff_tab", difficulty=level),
                              part("b", "bass", "bass", "staff_tab", difficulty=level)])
    piano, guitar, bass = score.parts
    assert all(e.tick % 24 == 0 for v in piano.voices for e in v.events)  # at most one chord per half bar
    expected_ticks = [0, 48, 96, 120, 144] if level == 1 else [0, 24, 48, 72, 96, 120, 144, 168]
    assert [e.tick for e in piano.voices[0].events] == expected_ticks
    first = guitar.voices[0].events[0]
    assert first.frets == ((5, 3), (4, 2), (3, 0), (2, 1), (1, 0))  # open C shape
    if level == 1:
        roots = [e.pitches[0] % 12 for e in bass.voices[0].events]
        assert roots == [0, 9, 5, 7, 0]


def test_melody_gets_chord_symbols_by_default():
    res = pop_result()
    score = build_score(res, [part("v", "vocals", "voice", "staff"), part("b", "bass", "bass", "staff_tab"),
                              part("d", "drums", "drums", "percussion")])
    assert score.parts[0].chords and not score.parts[1].chords and not score.parts[2].chords
    score = build_score(res, [part("v", "vocals", "voice", "staff"), part("b", "bass", "bass", "staff_tab")],
                        ScoreOptions(chord_symbols="all"))
    assert score.parts[1].chords
    score = build_score(res, [part("v", "vocals", "voice", "staff")], ScoreOptions(chord_symbols="none"))
    assert not score.parts[0].chords


def test_swing_marking_and_compound_tempo():
    res = pop_result(swing=True)
    xml = to_musicxml(build_score(res, [part("v", "vocals", "voice", "staff")]))
    assert any(w.text == "Swing" for w in ET.fromstring(xml.encode("utf-8")).iter("words"))
    res = make_result({"m": ("melody", scale_melody(64, 12, 6))}, ts="6/8", bpm=80, measures=2)
    root = ET.fromstring(to_musicxml(build_score(res, [part("v", "m", "voice", "staff")])).encode("utf-8"))
    met = root.find("part/measure/direction/direction-type/metronome")
    assert met.find("beat-unit-dot") is not None and met.findtext("per-minute") == "80"


def test_accidentals_and_chord_spelling_in_xml():
    notes = [QNote(0, 12, 68), QNote(12, 12, 68), QNote(24, 12, 67), QNote(36, 12, 68), QNote(48, 12, 61)]
    res = make_result({"m": ("melody", notes)}, [(0, 48, "E7"), (48, 48, "A7")], measures=2)
    xml = to_musicxml(build_score(res, [part("v", "m", "voice", "staff", difficulty=5)]))
    root = ET.fromstring(xml.encode("utf-8"))
    pitched = [n for n in root.iter("note") if n.find("pitch") is not None]
    spelled = [(n.findtext("pitch/step"), n.findtext("pitch/alter"), n.findtext("accidental")) for n in pitched]
    assert spelled == [("G", "1", "sharp"), ("G", "1", None), ("G", None, "natural"), ("G", "1", "sharp"),
                       ("C", "1", "sharp")]


def test_mxl_container_and_midi_export(tmp_path):
    res = pop_result()
    score = build_score(res, options=ScoreOptions(difficulty=5))
    path = write_musicxml(score, tmp_path / "song.mxl")
    with zipfile.ZipFile(path) as z:
        assert z.namelist()[0] == "mimetype"
        container = z.read("META-INF/container.xml").decode()
        assert 'full-path="score.musicxml"' in container
        assert verify_musicxml(z.read("score.musicxml")).errors == []
    plain = write_musicxml(score, tmp_path / "song.musicxml")
    assert verify_musicxml(plain.read_bytes()).errors == []
    mid = score_to_midi(score, tmp_path / "song.mid")
    imp = load_midi(mid)
    assert abs(imp.tempo - 120) < 0.01
    voc = next(t for t in imp.tracks if not t.is_drum and t.notes and t.notes[0].pitch >= 60)
    exp = [(e.tick / 24.0, e.pitches[0]) for e in score.parts[0].voices[0].events]  # 12 ticks = 0.5 s at 120
    got = [(round(n.start, 3), n.pitch) for n in voc.notes]
    assert got == [(round(a, 3), p) for a, p in exp]
    drums = next(t for t in imp.tracks if t.is_drum)
    assert {h.instrument for h in drums.drum_hits} >= {"kick", "snare", "hihat"}


def test_score_json_is_serialisable():
    d = build_score(pop_result()).to_dict()
    s = json.dumps(d, ensure_ascii=False)
    assert d["format"] == "msm-score/1" and "parts" in json.loads(s)


@pytest.mark.parametrize("opts,msg", [
    (ScoreOptions(transpose=30), "移調"), (ScoreOptions(difficulty=0), "難易度"),
    (ScoreOptions(chord_symbols="x"), "コード表示"), (ScoreOptions(max_measures=0), "max_measures"),
])
def test_invalid_options(opts, msg):
    with pytest.raises(ScoreError, match=msg):
        build_score(pop_result(), options=opts)


def test_invalid_parts():
    res = pop_result()
    with pytest.raises(ScoreError, match="存在しない"):
        build_score(res, [part("x", "nope", "voice", "staff")])
    with pytest.raises(ScoreError, match="ドラム"):
        build_score(res, [part("x", "drums", "voice", "staff")])
    with pytest.raises(ScoreError, match="パートがありません"):
        build_score(res, [part("x", "vocals", "voice", "staff", enabled=False)])
    no_chords = make_result({"m": ("melody", scale_melody())}, [], measures=2)
    with pytest.raises(ScoreError, match="コード"):
        build_score(no_chords, [part("c", "chords", "guitar", "chords")])


def test_max_measures_and_empty_tracks():
    res = pop_result()
    score = build_score(res, options=ScoreOptions(max_measures=2))
    assert score.measure_count == 2
    rep = verify_musicxml(to_musicxml(score))
    assert rep.errors == [] and all(p.measures == 2 for p in rep.parts.values())
    empty = make_result({"m": ("melody", [])}, [(0, 48, "C")], measures=2)
    rep = verify_musicxml(to_musicxml(build_score(empty, [part("v", "m", "voice", "staff")])))
    assert rep.errors == []


def test_triplets_survive_to_musicxml():
    notes = [QNote(0, 4, 60), QNote(4, 4, 62), QNote(8, 4, 64), QNote(12, 12, 65)]
    res = make_result({"m": ("melody", notes)}, measures=1)
    xml = to_musicxml(build_score(res, [part("v", "m", "voice", "staff", difficulty=5)]))
    root = ET.fromstring(xml.encode("utf-8"))
    tm = [n.find("time-modification") for n in root.iter("note") if n.find("pitch") is not None]
    assert sum(t is not None for t in tm) == 3
    assert [t.get("type") for t in root.iter("tuplet")] == ["start", "stop"]
    xml4 = to_musicxml(build_score(res, [part("v", "m", "voice", "staff", difficulty=4)]))
    assert "time-modification" not in xml4


def test_large_score_performance():
    import time

    rng = np.random.default_rng(7)
    tracks = random_song(rng, "4/4", measures=120)
    res = make_result(tracks, random_chart(rng, 48, 120), measures=120)
    t0 = time.perf_counter()
    score = build_score(res, [p for p in [part("m", "melody", "voice", "staff"),
                                          part("g", "harmony", "guitar", "staff_tab", difficulty=5),
                                          part("d", "drums", "drums", "percussion"),
                                          part("c", "chords", "guitar", "chords")]])
    xml = to_musicxml(score)
    elapsed = time.perf_counter() - t0
    assert verify_musicxml(xml).errors == []
    assert elapsed < 20, elapsed


def test_verify_detects_broken_files():
    res = pop_result()
    xml = to_musicxml(build_score(res, [part("v", "vocals", "voice", "staff", difficulty=5)]))
    broken = xml.replace("<duration>6</duration>", "<duration>7</duration>", 1)
    assert verify_musicxml(broken).errors
    root = ET.fromstring(xml.encode("utf-8"))
    for t in root.iter("tie"):
        if t.get("type") == "stop":
            t.set("type", "start")
            break
    buf = io.BytesIO()
    ET.ElementTree(root).write(buf, encoding="utf-8")
    assert verify_musicxml(buf.getvalue()).errors or "tie" not in xml


# ----------------------------------------------------------------------------- regressions (dataset evaluation)
@pytest.mark.parametrize("level", [1, 2, 3, 4, 5])
def test_simplification_never_runs_past_the_last_bar(level):
    """Snapping to the 8th grid used to push notes near the end beyond the last measure (GuitarSet)."""
    harm = [QNote(0, 12, p) for p in (48, 52, 55)] + [QNote(42, 3, p) for p in (50, 53, 57)] + \
        [QNote(45, 3, p) for p in (48, 52, 55, 60)]
    res = make_result({"harmony": ("harmony", harm), "melody": ("melody", [QNote(45, 3, 72)])}, [(0, 48, "C")],
                      measures=1)
    parts = [part("h", "harmony", "piano", "grand"), part("g", "harmony", "guitar", "staff_tab"),
             part("m", "melody", "voice", "staff")]
    score = build_score(res, parts, ScoreOptions(difficulty=level))
    assert score.measure_count == 1
    assert all(e.tick + e.dur <= 48 for p in score.parts for v in p.voices for e in v.events)
    rep = verify_musicxml(to_musicxml(score))
    assert rep.errors == [] and roundtrip_errors(score, rep) == []


def test_all_no_chord_chart_has_no_chord_part():
    res = make_result({"melody": ("melody", scale_melody(2))}, [(0, 96, None)], measures=2)
    from msm.analysis.parts import default_parts

    assert not any(s.part.source == "chords" for s in res.part_suggestions() if s.recommended)
    score = build_score(res)  # default parts must not include a chord chart
    assert all(p.notation != "chords" for p in score.parts)
    assert not any(p.source == "chords" for p in default_parts(res.tracks, False))
