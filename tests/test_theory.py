"""Music theory primitives: pitch names, keys, spelling, chords, meters."""

from __future__ import annotations

import pytest

from msm.theory import (
    ALL_KEYS,
    CHORD_QUALITIES,
    Chord,
    Key,
    TimeSignature,
    chord_vocabulary,
    hz_to_midi,
    midi_to_hz,
    note_name,
    parse_note_name,
    parse_pitch_class,
    pitch_class_name,
)


# ---------------------------------------------------------------- pitch
class TestPitch:
    def test_a4_is_440(self):
        assert midi_to_hz(69) == pytest.approx(440.0)
        assert hz_to_midi(440.0) == pytest.approx(69.0)

    @pytest.mark.parametrize("midi", range(0, 128, 7))
    def test_hz_roundtrip(self, midi):
        assert hz_to_midi(midi_to_hz(midi)) == pytest.approx(midi)

    def test_custom_reference(self):
        assert midi_to_hz(69, a4=442.0) == pytest.approx(442.0)
        assert hz_to_midi(442.0, a4=442.0) == pytest.approx(69.0)

    def test_octave_doubles_frequency(self):
        assert midi_to_hz(81) == pytest.approx(2 * midi_to_hz(69))

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_hz_to_midi_rejects_non_positive(self, bad):
        with pytest.raises(ValueError):
            hz_to_midi(bad)

    @pytest.mark.parametrize("midi,name", [(60, "C4"), (61, "C#4"), (69, "A4"), (21, "A0"), (108, "C8"),
                                           (0, "C-1"), (127, "G9"), (59, "B3")])
    def test_note_name(self, midi, name):
        assert note_name(midi) == name

    def test_note_name_flats(self):
        assert note_name(61, prefer_flats=True) == "Db4"
        assert note_name(70, prefer_flats=True) == "Bb4"

    @pytest.mark.parametrize("midi", range(0, 128))
    def test_note_name_roundtrip_all(self, midi):
        assert parse_note_name(note_name(midi)) == midi
        assert parse_note_name(note_name(midi, prefer_flats=True)) == midi

    @pytest.mark.parametrize("name,midi", [
        ("C4", 60), ("c4", 60), ("C#4", 61), ("Db4", 61), ("E♭3", 51), ("F♯2", 42), ("B#3", 60), ("Cb4", 59),
        ("Fx2", 43), ("Bbb3", 57), ("C##4", 62), ("A-1", 9), (" G5 ", 79),
    ])
    def test_parse_note_name(self, name, midi):
        assert parse_note_name(name) == midi

    @pytest.mark.parametrize("bad", ["H4", "C", "4", "", "Cq4", "C#"])
    def test_parse_note_name_rejects(self, bad):
        with pytest.raises(ValueError):
            parse_note_name(bad)

    @pytest.mark.parametrize("name,pc", [("C", 0), ("C#", 1), ("Db", 1), ("E♭", 3), ("B#", 0), ("Cb", 11),
                                         ("Fx", 7), ("bb", 10), ("g", 7)])
    def test_parse_pitch_class(self, name, pc):
        assert parse_pitch_class(name) == pc

    @pytest.mark.parametrize("bad", ["", "H", "C?", "1"])
    def test_parse_pitch_class_rejects(self, bad):
        with pytest.raises(ValueError):
            parse_pitch_class(bad)

    def test_pitch_class_name_wraps(self):
        assert pitch_class_name(13) == "C#"
        assert pitch_class_name(-1) == "B"


# ---------------------------------------------------------------- keys
KEY_SIGNATURES = {
    ("C", "major"): 0, ("G", "major"): 1, ("D", "major"): 2, ("A", "major"): 3, ("E", "major"): 4,
    ("B", "major"): 5, ("F#", "major"): 6, ("Db", "major"): -5, ("Ab", "major"): -4, ("Eb", "major"): -3,
    ("Bb", "major"): -2, ("F", "major"): -1,
    ("A", "minor"): 0, ("E", "minor"): 1, ("B", "minor"): 2, ("F#", "minor"): 3, ("C#", "minor"): 4,
    ("G#", "minor"): 5, ("Eb", "minor"): -6, ("Bb", "minor"): -5, ("F", "minor"): -4, ("C", "minor"): -3,
    ("G", "minor"): -2, ("D", "minor"): -1,
}


class TestKey:
    @pytest.mark.parametrize("tonic,mode", list(KEY_SIGNATURES))
    def test_signature_and_name(self, tonic, mode):
        key = Key(parse_pitch_class(tonic), mode)
        assert key.fifths == KEY_SIGNATURES[(tonic, mode)]
        assert key.tonic_name == tonic
        assert key.name == f"{tonic} {mode}"

    def test_all_keys_complete(self):
        assert len(ALL_KEYS) == 24
        assert len(set(ALL_KEYS)) == 24

    @pytest.mark.parametrize("key", ALL_KEYS, ids=lambda k: k.name)
    def test_scale_is_diatonic(self, key):
        scale = key.scale
        assert len(set(scale)) == 7
        assert scale[0] == key.tonic
        # every scale tone is spelled with a distinct letter, accidentals match the signature
        letters = [key.spell(pc)[0] for pc in scale]
        assert len(set(letters)) == 7
        alters = [key.spell(pc)[1] for pc in scale]
        if key.fifths > 0:
            assert sum(a == 1 for a in alters) == key.fifths and all(a >= 0 for a in alters)
        elif key.fifths < 0:
            assert sum(a == -1 for a in alters) == -key.fifths and all(a <= 0 for a in alters)
        else:
            assert all(a == 0 for a in alters)

    @pytest.mark.parametrize("key", ALL_KEYS, ids=lambda k: k.name)
    def test_relative_and_parallel(self, key):
        rel = key.relative()
        assert rel.mode != key.mode
        assert rel.relative() == key
        assert set(rel.scale) == set(key.scale)
        assert rel.fifths == key.fifths or {key.tonic, rel.tonic} & {3, 6}  # Eb minor / F# major edge
        assert key.parallel().tonic == key.tonic and key.parallel().parallel() == key

    @pytest.mark.parametrize("semitones", range(-12, 13))
    def test_transpose(self, semitones):
        k = Key(0, "major").transpose(semitones)
        assert k.tonic == semitones % 12 and k.mode == "major"

    @pytest.mark.parametrize("key,japanese", [
        (Key(0, "major"), "ハ長調"), (Key(9, "minor"), "イ短調"), (Key(6, "major"), "嬰ヘ長調"),
        (Key(10, "major"), "変ロ長調"), (Key(3, "minor"), "変ホ短調"), (Key(1, "minor"), "嬰ハ短調"),
        (Key(8, "major"), "変イ長調"), (Key(11, "major"), "ロ長調"),
    ])
    def test_japanese_name(self, key, japanese):
        assert key.japanese_name == japanese

    @pytest.mark.parametrize("text,key", [
        ("C", Key(0, "major")), ("Am", Key(9, "minor")), ("F# minor", Key(6, "minor")),
        ("Bb major", Key(10, "major")), ("ebm", Key(3, "minor")), ("C#m", Key(1, "minor")),
        ("E♭", Key(3, "major")), ("Dmin", Key(2, "minor")), ("GM", Key(7, "major")), ("a minor", Key(9, "minor")),
    ])
    def test_parse(self, text, key):
        assert Key.parse(text) == key

    @pytest.mark.parametrize("bad", ["", "H", "C dorian", "Cmm", "major"])
    def test_parse_rejects(self, bad):
        with pytest.raises(ValueError):
            Key.parse(bad)

    def test_invalid_mode(self):
        with pytest.raises(ValueError):
            Key(0, "dorian")

    def test_tonic_wraps(self):
        assert Key(14, "major").tonic == 2

    @pytest.mark.parametrize("key", ALL_KEYS, ids=lambda k: k.name)
    def test_dict_roundtrip(self, key):
        d = key.to_dict()
        assert Key.from_dict(d) == key
        assert d["fifths"] == key.fifths and d["japanese"] == key.japanese_name


class TestSpelling:
    def test_c_major_chromatic(self):
        k = Key(0, "major")
        assert [k.spell_name(pc) for pc in range(12)] == ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A",
                                                          "Bb", "B"]

    def test_a_minor_leading_tone(self):
        k = Key(9, "minor")
        assert k.spell_name(8) == "G#"  # raised 7th
        assert k.spell_name(6) == "F#"  # raised 6th (melodic minor)
        assert k.spell_name(1) == "C#"  # picardy third

    def test_flat_keys_use_flats(self):
        k = Key(5, "major")  # F major
        assert k.spell_name(10) == "Bb"
        k = Key(3, "major")  # Eb major
        assert [k.spell_name(pc) for pc in k.scale] == ["Eb", "F", "G", "Ab", "Bb", "C", "D"]

    def test_sharp_keys_use_sharps(self):
        k = Key(6, "major")  # F# major has E#
        assert [k.spell_name(pc) for pc in k.scale] == ["F#", "G#", "A#", "B", "C#", "D#", "E#"]

    def test_gb_minor_scale_eb_minor(self):
        k = Key(3, "minor")
        assert [k.spell_name(pc) for pc in k.scale] == ["Eb", "F", "Gb", "Ab", "Bb", "Cb", "Db"]

    @pytest.mark.parametrize("key", ALL_KEYS, ids=lambda k: k.name)
    def test_no_double_accidentals(self, key):
        for pc in range(12):
            _, alter = key.spell(pc)
            assert abs(alter) <= 1

    @pytest.mark.parametrize("key", ALL_KEYS, ids=lambda k: k.name)
    def test_spell_midi_consistent(self, key):
        letter_pc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
        for midi in range(24, 109):
            step, alter, octave = key.spell_midi(midi)
            assert (octave + 1) * 12 + letter_pc[step] + alter == midi

    def test_spell_midi_b_sharp_octave(self):
        # B#3 sounds as C4 (midi 60) but belongs to octave 3
        k = Key(1, "minor")  # C# minor: B# is the leading tone
        assert k.spell_midi(60) == ("B", 1, 3)

    def test_spell_midi_c_flat_octave(self):
        k = Key(3, "minor")  # Eb minor has Cb
        assert k.spell_midi(59) == ("C", -1, 4)


class TestDiatonic:
    def test_major(self):
        names = [c.symbol() for c in Key(0, "major").diatonic_chords()]
        assert names == ["C", "Dm", "Em", "F", "G", "Am", "Bdim"]

    def test_minor_includes_harmonic_dominant(self):
        names = [c.symbol() for c in Key(9, "minor").diatonic_chords()]
        assert names[:7] == ["Am", "Bdim", "C", "Dm", "Em", "F", "G"]
        assert {"E", "E7", "G#dim"} <= set(names)


# ---------------------------------------------------------------- chords
class TestChord:
    @pytest.mark.parametrize("quality", list(CHORD_QUALITIES))
    @pytest.mark.parametrize("root", range(12))
    def test_symbol_parse_roundtrip(self, root, quality):
        c = Chord(root, quality)
        assert Chord.parse(c.symbol()) == c
        assert c.pitch_classes[0] == root
        assert len(set(c.pitch_classes)) == len(c.pitch_classes)

    @pytest.mark.parametrize("text,root,quality,bass", [
        ("C", 0, "maj", None), ("Am", 9, "min", None), ("F#m7", 6, "min7", None), ("Bbmaj7", 10, "maj7", None),
        ("G7", 7, "7", None), ("Bm7b5", 11, "hdim7", None), ("Bø", 11, "hdim7", None), ("Co7", 0, "dim7", None),
        ("Ddim", 2, "dim", None), ("E+", 4, "aug", None), ("Dsus", 2, "sus4", None), ("Asus2", 9, "sus2", None),
        ("C6", 0, "6", None), ("Em6", 4, "min6", None), ("G7sus4", 7, "7sus4", None), ("Cadd9", 0, "add9", None),
        ("CmM7", 0, "minmaj7", None), ("CΔ7", 0, "maj7", None), ("C-7", 0, "min7", None),
        ("C/G", 0, "maj", 7), ("C#m7/G#", 1, "min7", 8), ("D/F#", 2, "maj", 6), ("E♭/B♭", 3, "maj", 10),
    ])
    def test_parse(self, text, root, quality, bass):
        c = Chord.parse(text)
        assert (c.root, c.quality, c.bass) == (root, quality, bass)

    @pytest.mark.parametrize("bad", ["", "H", "Cxyz", "C/H", "m7"])
    def test_parse_rejects(self, bad):
        with pytest.raises(ValueError):
            Chord.parse(bad)

    def test_bass_equal_to_root_is_dropped(self):
        assert Chord(0, "maj", 0).bass is None
        assert Chord.parse("C/C").bass is None

    def test_unknown_quality(self):
        with pytest.raises(ValueError):
            Chord(0, "13b9")

    def test_symbol_spelled_in_key(self):
        assert Chord(3, "maj").symbol(Key(3, "major")) == "Eb"
        assert Chord(3, "maj").symbol(Key(4, "major")) == "D#"
        assert Chord(10, "min7", 5).symbol(Key(5, "major")) == "Bbm7/F"

    @pytest.mark.parametrize("quality,triad", [("7", "maj"), ("maj7", "maj"), ("min7", "min"), ("hdim7", "dim"),
                                               ("dim7", "dim"), ("sus4", "maj"), ("add9", "maj"), ("min6", "min")])
    def test_simplify_triad(self, quality, triad):
        s = Chord(2, quality, 9).simplify("triad")
        assert s.quality == triad and s.root == 2 and s.bass is None

    def test_simplify_seventh(self):
        assert Chord(0, "7").simplify("seventh").quality == "7"
        assert Chord(0, "6").simplify("seventh").quality == "maj"
        assert Chord(0, "add9", 7).simplify("seventh").bass == 7

    @pytest.mark.parametrize("n", range(-12, 13))
    def test_transpose(self, n):
        c = Chord(0, "min7", 7).transpose(n)
        assert c.root == n % 12 and c.bass == (7 + n) % 12 and c.quality == "min7"

    def test_dict_roundtrip(self):
        c = Chord(6, "hdim7", 0)
        d = c.to_dict(Key(7, "major"))
        assert Chord.from_dict(d) == c
        assert d["symbol"] == "F#m7b5/C"

    def test_vocabulary_sizes(self):
        assert len(chord_vocabulary("basic")) == 24
        assert len(chord_vocabulary("standard")) == 12 * 9
        assert len(chord_vocabulary("extended")) == 12 * len(CHORD_QUALITIES)
        with pytest.raises(KeyError):
            chord_vocabulary("huge")

    def test_chords_are_hashable(self):
        assert len({Chord(0), Chord(0, "maj"), Chord.parse("C")}) == 1


# ---------------------------------------------------------------- meter
class TestTimeSignature:
    @pytest.mark.parametrize("text,beats,compound,bq,qpb", [
        ("4/4", 4, False, 1.0, 4.0), ("3/4", 3, False, 1.0, 3.0), ("2/4", 2, False, 1.0, 2.0),
        ("6/8", 2, True, 1.5, 3.0), ("9/8", 3, True, 1.5, 4.5), ("12/8", 4, True, 1.5, 6.0),
        ("2/2", 2, False, 2.0, 4.0), ("3/8", 3, False, 0.5, 1.5), ("5/4", 5, False, 1.0, 5.0),
        ("7/8", 7, False, 0.5, 3.5),
    ])
    def test_properties(self, text, beats, compound, bq, qpb):
        ts = TimeSignature.parse(text)
        assert str(ts) == text
        assert ts.beats_per_bar == beats
        assert ts.is_compound == compound
        assert ts.beat_quarters == bq
        assert ts.quarters_per_bar == qpb
        assert ts.beats_per_bar * ts.beat_quarters == pytest.approx(qpb)

    @pytest.mark.parametrize("bad", ["4", "4/3", "0/4", "x/4", "4/0"])
    def test_parse_rejects(self, bad):
        with pytest.raises((ValueError, ZeroDivisionError)):
            TimeSignature.parse(bad)

    def test_to_dict(self):
        assert TimeSignature(6, 8).to_dict() == {"numerator": 6, "denominator": 8}
