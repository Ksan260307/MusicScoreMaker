"""Key estimation and chord recognition (audio and symbolic)."""

from __future__ import annotations

import numpy as np
import pytest

from msm.analysis.features import AudioFeatures
from msm.analysis.grid import BeatGrid
from msm.analysis.rhythm import analyze_rhythm
from msm.analysis.tonal import (
    ChordParams,
    chords_per_measure,
    estimate_key,
    recognize_chords,
    recognize_chords_from_notes,
)
from msm.analysis.transcribe import monophonize, transcribe_poly
from msm.evaluation import chord_accuracy, key_score
from msm.model import ChordSegment, NoteEvent
from msm.theory import ALL_KEYS, Chord, Key, TimeSignature


def _progression_for(key: Key) -> list[str]:
    base = ["C", "F", "G7", "C"] if key.mode == "major" else ["Am", "Dm", "E7", "Am"]
    shift = key.tonic - (0 if key.mode == "major" else 9)
    return [Chord.parse(c).transpose(shift).symbol(key) for c in base]


@pytest.fixture(scope="module")
def analysed(make_song):
    """analysed(**spec) -> (song, grid, harmonic features) with a cache."""
    cache = {}

    def get(**kwargs):
        k = repr(sorted(kwargs.items()))
        if k not in cache:
            song = make_song(**kwargs)
            grid = analyze_rhythm(AudioFeatures(song.mix, song.sr)).grid
            harm = AudioFeatures(song.mix - song.stems.get("drums", 0), song.sr)
            cache[k] = (song, grid, harm)
        return cache[k]

    return get


# ---------------------------------------------------------------- keys
@pytest.mark.parametrize("key", ALL_KEYS, ids=lambda k: k.name)
def test_key_all_24(analysed, key):
    song, grid, harm = analysed(tempo=100, key=key, chords=_progression_for(key), repeats=2)
    k1 = estimate_key(harm)
    assert k1.key == key, f"chroma-only: {k1.key.name}"
    chords = recognize_chords(harm, grid, k1.key)
    assert chord_accuracy(song.chords, chords) >= 0.9
    k2 = estimate_key(harm, chords=chords)
    assert k2.key == key, f"with chords: {k2.key.name}"


def test_key_from_notes_only(make_song):
    song = make_song(tempo=100, key=Key(2, "major"), chords=["D", "G", "A7", "D"])
    res = estimate_key(notes=song.notes["melody"] + song.notes["comp"])
    assert key_score(res.key, Key(2, "major")) >= 0.5


def test_key_result_shape(analysed):
    _, _, harm = analysed(tempo=100)
    res = estimate_key(harm)
    assert 0 <= res.confidence <= 1
    assert len(res.candidates) == 8 and res.candidates[0][0] == res.key
    d = res.to_dict()
    assert d["name"] == res.key.name and len(d["candidates"]) == 5


def test_key_of_silence_does_not_crash():
    res = estimate_key(AudioFeatures(np.zeros(22050 * 2, dtype=np.float32)))
    assert isinstance(res.key, Key)


def test_relative_minor_is_close(analysed):
    # i-VI-III-VII in G# minor is notoriously close to B major; accept the relative key
    song, grid, harm = analysed(tempo=100, key=Key(8, "minor"), chords=["G#m", "E", "B", "F#"])
    res = estimate_key(harm, chords=recognize_chords(harm, grid))
    assert key_score(res.key, Key(8, "minor")) >= 0.3


# ---------------------------------------------------------------- chord progressions
PROGRESSIONS = [
    # id, SongSpec kwargs, min majmin accuracy
    ("C-G-Am-F", dict(key=Key(0, "major"), chords=["C", "G", "Am", "F"]), 0.95),
    ("Am-Dm-E-Am", dict(key=Key(9, "minor"), chords=["Am", "Dm", "E", "Am"]), 0.9),
    # the melody holds B over the second half of each D7 bar, so that half sounds as Bm7/D; the beat where B
    # enters (half F#, half B) goes either way with a few ms of beat timing (0.84 / 0.87)
    ("G-Em-C-D7 arp", dict(key=Key(7, "major"), chords=["G", "Em", "C", "D7"], comp="arp"), 0.82),
    ("Dm-Bb-C-A7 strum", dict(key=Key(2, "minor"), chords=["Dm", "Bb", "C", "A7"], comp="strum"), 0.95),
    ("Eb jazz 7ths", dict(key=Key(3, "major"), chords=["Eb", "Cm7", "Abmaj7", "Bb7"]), 0.95),
    ("E +30 cents", dict(key=Key(4, "major"), chords=["E", "C#m", "A", "B"], tuning_cents=30), 0.95),
    ("F 7ths pulse no drums", dict(key=Key(5, "major"), chords=["F", "Dm7", "Gm7", "C7"], comp="pulse", drums=None),
     0.95),
    ("Bm-G-D-F#", dict(key=Key(11, "minor"), chords=["Bm", "G", "D", "F#"]), 0.95),
    ("two chords per bar", dict(key=Key(0, "major"), chords=["C G/B", "Am", "F G", "C"]), 0.85),
    ("F# no melody", dict(key=Key(6, "major"), chords=["F#", "D#m", "B", "C#7"], melody=None), 0.95),
    ("Db arp saw", dict(key=Key(1, "major"), chords=["Db", "Bbm", "Gb", "Ab"], comp="arp", melody_timbre="saw"),
     0.95),
    ("G#m noise", dict(key=Key(8, "minor"), chords=["G#m", "E", "B", "F#"], noise_db=-35), 0.9),
    ("root-fifth bass", dict(key=Key(0, "major"), chords=["C", "Am", "F", "G"], bass="root5"), 0.9),
    ("eighth bass strum", dict(key=Key(9, "minor"), chords=["Am", "F", "C", "G"], bass="eighth", comp="strum"), 0.9),
    ("quarter bass", dict(key=Key(2, "major"), chords=["D", "Bm", "G", "A"], bass="quarter"), 0.95),
    ("3/4 waltz", dict(key=Key(7, "major"), chords=["G", "C", "D7", "G"], time_signature=TimeSignature(3, 4)), 0.9),
    ("6/8", dict(key=Key(0, "major"), chords=["C", "Am", "F", "G"], time_signature=TimeSignature(6, 8), tempo=60),
     0.9),
    ("fast 160", dict(key=Key(4, "minor"), chords=["Em", "C", "G", "D"], tempo=160), 0.9),
    ("epiano comp", dict(key=Key(10, "major"), chords=["Bb", "Gm", "Eb", "F"], comp_timbre="epiano"), 0.9),
]


@pytest.mark.parametrize("case_id,kwargs,threshold", PROGRESSIONS, ids=[p[0] for p in PROGRESSIONS])
def test_progression_accuracy(analysed, case_id, kwargs, threshold):
    spec = {"tempo": 100, **kwargs}
    song, grid, harm = analysed(**spec)
    key = estimate_key(harm).key
    chords = recognize_chords(harm, grid, key)
    acc = chord_accuracy(song.chords, chords, "majmin")
    assert acc >= threshold, f"{case_id}: majmin={acc:.3f} :: {' '.join(c.label() for c in chords)}"
    assert chord_accuracy(song.chords, chords, "root") >= threshold - 0.02


def test_progression_suite_mean(analysed):
    accs = []
    for _, kwargs, _ in PROGRESSIONS:
        song, grid, harm = analysed(**{"tempo": 100, **kwargs})
        accs.append(chord_accuracy(song.chords, recognize_chords(harm, grid, estimate_key(harm).key)))
    assert np.mean(accs) >= 0.95, accs


def test_seventh_qualities(analysed):
    song, grid, harm = analysed(tempo=100, key=Key(5, "major"), chords=["F", "Dm7", "Gm7", "C7"], comp="pulse",
                                drums=None)
    chords = recognize_chords(harm, grid, Key(5, "major"))
    assert chord_accuracy(song.chords, chords, "sevenths") >= 0.9


def test_basic_vocabulary_only_triads(analysed):
    song, grid, harm = analysed(tempo=100, key=Key(3, "major"), chords=["Eb", "Cm7", "Abmaj7", "Bb7"])
    chords = recognize_chords(harm, grid, params=ChordParams(vocabulary="basic"))
    assert {c.chord.quality for c in chords if c.chord} <= {"maj", "min"}
    assert chord_accuracy(song.chords, chords, "majmin") >= 0.9


def test_segments_are_contiguous_and_beat_aligned(analysed):
    song, grid, harm = analysed(tempo=100)
    chords = recognize_chords(harm, grid)
    assert chords[0].start == 0.0
    assert chords[-1].end == pytest.approx(harm.duration)
    for a, b in zip(chords[:-1], chords[1:]):
        assert a.end == pytest.approx(b.start)
        assert a.chord != b.chord
        assert np.min(np.abs(grid.beat_times - b.start)) < 1e-6
    assert all(0 <= c.confidence <= 1 for c in chords)


def test_no_chord_in_silence(make_song):
    song = make_song(tempo=100, drums=None, repeats=1)
    pad = np.zeros(int(3 * song.sr), dtype=np.float32)
    y = np.concatenate([pad, song.mix, pad])
    feats = AudioFeatures(y, song.sr)
    grid = BeatGrid.from_tempo(100, feats.duration)
    chords = recognize_chords(feats, grid)
    assert chords[0].chord is None and chords[0].end >= 2.0
    assert chords[-1].chord is None and chords[-1].start <= feats.duration - 2.0


@pytest.mark.parametrize("chords,first_slash", [
    (["C/E", "F", "G", "C"], Chord(0, "maj", 4)),
    (["C", "G/B", "Am", "F/A"], Chord(7, "maj", 11)),
    (["Am", "Am/G", "D/F#", "F"], Chord(2, "maj", 6)),
])
def test_slash_chords_with_separated_bass(make_song, chords, first_slash):
    """Accompaniment without bass + bass stem (as after source separation) -> inversions."""
    song = make_song(tempo=90, chords=chords, bass="root", repeats=2)
    grid = analyze_rhythm(AudioFeatures(song.mix, song.sr)).grid
    acc = AudioFeatures(song.stems["comp"] + song.stems["melody"], song.sr)
    est = recognize_chords(acc, grid, Key(0, "major"), bass_notes=song.notes["bass"],
                           bass_feats=AudioFeatures(song.stems["bass"], song.sr))
    assert first_slash in [c.chord for c in est]
    assert chord_accuracy(song.chords, est, "exact") >= 0.7
    assert chord_accuracy(song.chords, est, "majmin") >= 0.85


def test_melody_attenuation_helps_on_embedded_melody(analysed):
    # the melody (non-chord tones) is inside the analysed signal; telling the recogniser improves labels
    accs_plain, accs_att = [], []
    for kwargs in (dict(key=Key(0, "major"), chords=["C", "Am", "F", "G"], bass="root5"),
                   dict(key=Key(7, "major"), chords=["G", "Em", "C", "D7"], comp="arp")):
        song, grid, harm = analysed(tempo=100, **kwargs)
        notes, _ = transcribe_poly(song.mix - song.stems["drums"], song.sr)
        top = monophonize([n for n in notes if n.pitch >= 55], "top")
        key = estimate_key(harm).key
        accs_plain.append(chord_accuracy(song.chords, recognize_chords(harm, grid, key)))
        accs_att.append(chord_accuracy(song.chords, recognize_chords(harm, grid, key, melody_notes=top)))
    assert np.mean(accs_att) >= np.mean(accs_plain)
    assert min(accs_att) >= 0.9


# ---------------------------------------------------------------- symbolic chords
@pytest.mark.parametrize("chords,key", [
    (["C", "G", "Am", "F"], Key(0, "major")),
    (["Dm7", "G7", "Cmaj7", "A7"], Key(0, "major")),
    (["F#m", "D", "A", "E"], Key(9, "major")),
    (["Gm", "Eb", "Bb", "F"], Key(7, "minor")),
])
def test_chords_from_notes(make_song, chords, key):
    song = make_song(tempo=110, chords=chords, key=key, repeats=2)
    grid = BeatGrid(song.beat_times, song.spec.time_signature.beats_per_bar, 0, song.spec.time_signature,
                    song.duration)
    est = recognize_chords_from_notes(song.notes["comp"] + song.notes["bass"] + song.notes["melody"], grid,
                                      song.duration, key, bass_notes=song.notes["bass"])
    assert chord_accuracy(song.chords, est, "majmin") >= 0.95
    assert chord_accuracy(song.chords, est, "sevenths") >= 0.9


def test_chords_from_notes_empty():
    grid = BeatGrid.from_tempo(120, 4.0)
    assert recognize_chords_from_notes([], grid, 4.0) == []


def test_chords_from_notes_lowest_note_gives_inversion():
    grid = BeatGrid.from_tempo(60, 4.0)
    notes = [NoteEvent(0, 4, p) for p in (52, 60, 67, 72)]  # E3 C4 G4 C5 = C/E
    est = recognize_chords_from_notes(notes, grid, 4.0)
    assert est[0].chord == Chord(0, "maj", 4)


# ---------------------------------------------------------------- chart
def test_chords_per_measure():
    grid = BeatGrid.from_tempo(120, 8.0)  # 2 s bars
    segs = [ChordSegment(0, 2, Chord.parse("C")), ChordSegment(2, 3, Chord.parse("F")),
            ChordSegment(3, 4, Chord.parse("G")), ChordSegment(4, 8, Chord.parse("Am"))]
    chart = chords_per_measure(segs, grid)
    assert chart[0] == [(0.0, "C")]
    assert chart[1] == [(0.0, "F"), (2.0, "G")]
    assert chart[2] == [(0.0, "Am")] and chart[3] == [(0.0, "Am")]


def test_chords_per_measure_limits_changes():
    grid = BeatGrid.from_tempo(120, 2.0)
    segs = [ChordSegment(i * 0.5, (i + 1) * 0.5, Chord(i * 2)) for i in range(4)]
    chart = chords_per_measure(segs, grid, max_per_measure=2)
    assert len(chart[0]) == 2
