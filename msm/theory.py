"""Music theory primitives: pitches, keys, spelling, chords.

Pitch numbers are MIDI note numbers (C4 = 60, A4 = 69 = 440 Hz).
Pitch classes are integers 0..11 with C = 0.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

LETTERS = "CDEFGAB"
LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
NATURAL_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
HARMONIC_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 11)


# ---------------------------------------------------------------------------
# Pitch <-> frequency / names
# ---------------------------------------------------------------------------

def midi_to_hz(midi: float, a4: float = 440.0) -> float:
    return a4 * 2.0 ** ((midi - 69.0) / 12.0)


def hz_to_midi(hz: float, a4: float = 440.0) -> float:
    if hz <= 0:
        raise ValueError("frequency must be positive")
    return 69.0 + 12.0 * math.log2(hz / a4)


def _alter_symbol(alter: int) -> str:
    return {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}[alter]


def pitch_class_name(pc: int, prefer_flats: bool = False) -> str:
    return (FLAT_NAMES if prefer_flats else SHARP_NAMES)[pc % 12]


def note_name(midi: int, prefer_flats: bool = False) -> str:
    """MIDI number -> scientific pitch name, e.g. 61 -> 'C#4' (or 'Db4')."""
    midi = int(midi)
    return f"{pitch_class_name(midi, prefer_flats)}{midi // 12 - 1}"


_NOTE_RE = re.compile(r"^\s*([A-Ga-g])([#♯]{1,2}|[b♭]{1,2}|x)?\s*(-?\d+)\s*$")


def parse_note_name(name: str) -> int:
    """Scientific pitch name -> MIDI number. Accepts C4, C#4, Db4, E♭3, B#3, Cb4, Fx2, Bbb3."""
    m = _NOTE_RE.match(name)
    if not m:
        raise ValueError(f"invalid note name: {name!r}")
    letter, acc, octave = m.group(1).upper(), m.group(2) or "", int(m.group(3))
    alter = 0
    if acc == "x":
        alter = 2
    elif acc:
        alter = len(acc) if acc[0] in "#♯" else -len(acc)
    # Octave belongs to the letter, so B#3 = C4 and Cb4 = B3.
    return (octave + 1) * 12 + LETTER_PC[letter] + alter


def parse_pitch_class(name: str) -> int:
    """'C#' / 'Db' / 'E♭' / 'Bb' -> pitch class."""
    s = name.strip()
    if not s or s[0].upper() not in LETTER_PC:
        raise ValueError(f"invalid pitch class: {name!r}")
    pc = LETTER_PC[s[0].upper()]
    for ch in s[1:]:
        if ch in "#♯":
            pc += 1
        elif ch in "b♭":
            pc -= 1
        elif ch == "x":
            pc += 2
        else:
            raise ValueError(f"invalid pitch class: {name!r}")
    return pc % 12


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------

# Pitch class of a major key tonic -> number of sharps (+) / flats (-).
# Enharmonic choices follow common practice: Db rather than C#, F# rather than Gb.
_MAJOR_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}

_JP_LETTER = {"C": "ハ", "D": "ニ", "E": "ホ", "F": "ヘ", "G": "ト", "A": "イ", "B": "ロ"}


def _fifths_to_major_tonic(fifths: int) -> tuple[str, int]:
    """Number of sharps/flats -> (letter, alter) of the major tonic."""
    # Circle of fifths walking from C.
    letter_idx, alter = 0, 0
    pc = 0
    step = 1 if fifths >= 0 else -1
    for _ in range(abs(fifths)):
        letter_idx = (letter_idx + (4 if step > 0 else 3)) % 7
        pc = (pc + (7 if step > 0 else 5)) % 12
        natural = LETTER_PC[LETTERS[letter_idx]]
        alter = ((pc - natural + 6) % 12) - 6
    return LETTERS[letter_idx], alter


@dataclass(frozen=True)
class Key:
    tonic: int  # pitch class 0..11
    mode: str = "major"  # "major" | "minor"

    def __post_init__(self):
        object.__setattr__(self, "tonic", int(self.tonic) % 12)
        if self.mode not in ("major", "minor"):
            raise ValueError(f"invalid mode: {self.mode}")

    # -- derived ---------------------------------------------------------
    @property
    def fifths(self) -> int:
        """Key signature: positive = sharps, negative = flats (MusicXML <fifths>)."""
        if self.mode == "minor":
            if self.tonic == 3:  # Eb minor (6 flats) is more common than D# minor (6 sharps)
                return -6
            return _MAJOR_FIFTHS[(self.tonic + 3) % 12]
        return _MAJOR_FIFTHS[self.tonic]

    @property
    def prefer_flats(self) -> bool:
        return self.fifths < 0

    @property
    def scale(self) -> tuple[int, ...]:
        steps = MAJOR_SCALE if self.mode == "major" else NATURAL_MINOR_SCALE
        return tuple((self.tonic + s) % 12 for s in steps)

    @property
    def tonic_spelling(self) -> tuple[str, int]:
        major_letter, major_alter = _fifths_to_major_tonic(self.fifths)
        if self.mode == "major":
            return major_letter, major_alter
        # Relative minor tonic is a minor third (= 2 letters) below the major tonic.
        letter = LETTERS[(LETTERS.index(major_letter) + 5) % 7]
        alter = ((self.tonic - LETTER_PC[letter] + 6) % 12) - 6
        return letter, alter

    @property
    def tonic_name(self) -> str:
        letter, alter = self.tonic_spelling
        return letter + _alter_symbol(alter)

    @property
    def name(self) -> str:
        return f"{self.tonic_name} {self.mode}"

    @property
    def short_name(self) -> str:
        return self.tonic_name + ("m" if self.mode == "minor" else "")

    @property
    def japanese_name(self) -> str:
        letter, alter = self.tonic_spelling
        prefix = {1: "嬰", -1: "変", 0: "", 2: "重嬰", -2: "重変"}[alter]
        return f"{prefix}{_JP_LETTER[letter]}{'長調' if self.mode == 'major' else '短調'}"

    def relative(self) -> "Key":
        if self.mode == "major":
            return Key((self.tonic + 9) % 12, "minor")
        return Key((self.tonic + 3) % 12, "major")

    def parallel(self) -> "Key":
        return Key(self.tonic, "minor" if self.mode == "major" else "major")

    def transpose(self, semitones: int) -> "Key":
        return Key((self.tonic + semitones) % 12, self.mode)

    # -- spelling ---------------------------------------------------------
    def spell(self, pc: int) -> tuple[str, int]:
        """Spell a pitch class in this key -> (letter, alter).

        Diatonic notes use the key's letters. Chromatic notes are spelled as
        altered scale degrees (b2, b3/#3, #4, b6/#6, b7/#7) so that, e.g., the
        leading tone of A minor is G# and the blue third in C major is Eb.
        """
        pc %= 12
        rel = (pc - self.tonic) % 12
        if self.mode == "major":
            degree_of = {0: 0, 2: 1, 4: 2, 5: 3, 7: 4, 9: 5, 11: 6,
                         1: 1, 3: 2, 6: 3, 8: 5, 10: 6}  # b2 b3 #4 b6 b7
        else:
            degree_of = {0: 0, 2: 1, 3: 2, 5: 3, 7: 4, 8: 5, 10: 6,
                         1: 1, 4: 2, 6: 3, 9: 5, 11: 6}  # b2 #3 #4 #6 #7
        tonic_letter, _ = self.tonic_spelling
        letter = LETTERS[(LETTERS.index(tonic_letter) + degree_of[rel]) % 7]
        alter = ((pc - LETTER_PC[letter] + 6) % 12) - 6
        if abs(alter) > 1:
            # Avoid double accidentals for remote chromatic notes.
            name = pitch_class_name(pc, self.prefer_flats)
            letter, alter = name[0], (0 if len(name) == 1 else (1 if name[1] == "#" else -1))
        return letter, alter

    def spell_name(self, pc: int) -> str:
        letter, alter = self.spell(pc)
        return letter + _alter_symbol(alter)

    def spell_midi(self, midi: int) -> tuple[str, int, int]:
        """MIDI pitch -> (step, alter, octave) as used by MusicXML."""
        letter, alter = self.spell(midi % 12)
        octave = (midi - alter - LETTER_PC[letter]) // 12 - 1
        return letter, alter, octave

    def diatonic_chords(self) -> list["Chord"]:
        """Triads built on each scale degree (harmonic minor V for minor keys)."""
        if self.mode == "major":
            qualities = ["maj", "min", "min", "maj", "maj", "min", "dim"]
            scale = MAJOR_SCALE
        else:
            qualities = ["min", "dim", "maj", "min", "min", "maj", "maj"]  # i ii° III iv v VI VII
            scale = NATURAL_MINOR_SCALE
        chords = [Chord((self.tonic + s) % 12, q) for s, q in zip(scale, qualities)]
        if self.mode == "minor":
            chords.append(Chord((self.tonic + 7) % 12, "maj"))   # V (harmonic minor)
            chords.append(Chord((self.tonic + 7) % 12, "7"))     # V7
            chords.append(Chord((self.tonic + 11) % 12, "dim"))  # vii°
        return chords

    # -- serialization -----------------------------------------------------
    def to_dict(self) -> dict:
        return {"tonic": self.tonic, "mode": self.mode, "name": self.name,
                "fifths": self.fifths, "japanese": self.japanese_name}

    @classmethod
    def from_dict(cls, d: dict) -> "Key":
        return cls(d["tonic"], d["mode"])

    @classmethod
    def parse(cls, text: str) -> "Key":
        """'C', 'Am', 'F# minor', 'Bb major', 'ebm', 'C#m'."""
        s = text.strip()
        m = re.match(r"^([A-Ga-g](?:[#♯]|[b♭])?)\s*(major|minor|maj|min|m|M)?$", s)
        if not m:
            raise ValueError(f"invalid key: {text!r}")
        tonic = parse_pitch_class(m.group(1))
        suffix = (m.group(2) or "").lower()
        mode = "minor" if suffix in ("m", "min", "minor") and m.group(2) != "M" else "major"
        return cls(tonic, mode)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.name


ALL_KEYS: list[Key] = [Key(pc, mode) for mode in ("major", "minor") for pc in range(12)]


# ---------------------------------------------------------------------------
# Chords
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChordQuality:
    id: str
    intervals: tuple[int, ...]
    suffix: str
    musicxml_kind: str
    triad: str  # quality id of the simplified triad


CHORD_QUALITIES: dict[str, ChordQuality] = {q.id: q for q in [
    ChordQuality("maj", (0, 4, 7), "", "major", "maj"),
    ChordQuality("min", (0, 3, 7), "m", "minor", "min"),
    ChordQuality("dim", (0, 3, 6), "dim", "diminished", "dim"),
    ChordQuality("aug", (0, 4, 8), "aug", "augmented", "aug"),
    ChordQuality("sus2", (0, 2, 7), "sus2", "suspended-second", "maj"),
    ChordQuality("sus4", (0, 5, 7), "sus4", "suspended-fourth", "maj"),
    ChordQuality("7", (0, 4, 7, 10), "7", "dominant", "maj"),
    ChordQuality("maj7", (0, 4, 7, 11), "maj7", "major-seventh", "maj"),
    ChordQuality("min7", (0, 3, 7, 10), "m7", "minor-seventh", "min"),
    ChordQuality("hdim7", (0, 3, 6, 10), "m7b5", "half-diminished", "dim"),
    ChordQuality("dim7", (0, 3, 6, 9), "dim7", "diminished-seventh", "dim"),
    ChordQuality("6", (0, 4, 7, 9), "6", "major-sixth", "maj"),
    ChordQuality("min6", (0, 3, 7, 9), "m6", "minor-sixth", "min"),
    ChordQuality("7sus4", (0, 5, 7, 10), "7sus4", "suspended-fourth", "maj"),
    ChordQuality("add9", (0, 2, 4, 7), "add9", "major", "maj"),
    ChordQuality("minmaj7", (0, 3, 7, 11), "mM7", "major-minor", "min"),
]}

# Suffix aliases accepted by Chord.parse (longest first when matching).
_SUFFIX_ALIASES = {
    "": "maj", "M": "maj", "maj": "maj", "major": "maj",
    "m": "min", "min": "min", "-": "min", "minor": "min",
    "dim": "dim", "o": "dim", "°": "dim",
    "aug": "aug", "+": "aug",
    "sus2": "sus2", "sus4": "sus4", "sus": "sus4",
    "7": "7", "dom7": "7",
    "maj7": "maj7", "M7": "maj7", "Δ7": "maj7", "Δ": "maj7", "△7": "maj7",
    "m7": "min7", "min7": "min7", "-7": "min7",
    "m7b5": "hdim7", "m7-5": "hdim7", "ø": "hdim7", "ø7": "hdim7",
    "dim7": "dim7", "o7": "dim7", "°7": "dim7",
    "6": "6", "m6": "min6", "min6": "min6",
    "7sus4": "7sus4", "7sus": "7sus4",
    "add9": "add9", "add2": "add9",
    "mM7": "minmaj7", "m(maj7)": "minmaj7", "mmaj7": "minmaj7",
}


@dataclass(frozen=True)
class Chord:
    root: int
    quality: str = "maj"
    bass: int | None = None  # pitch class of the bass when it differs from the root

    def __post_init__(self):
        object.__setattr__(self, "root", int(self.root) % 12)
        if self.quality not in CHORD_QUALITIES:
            raise ValueError(f"unknown chord quality: {self.quality}")
        if self.bass is not None:
            b = int(self.bass) % 12
            object.__setattr__(self, "bass", None if b == self.root else b)

    @property
    def info(self) -> ChordQuality:
        return CHORD_QUALITIES[self.quality]

    @property
    def pitch_classes(self) -> tuple[int, ...]:
        return tuple((self.root + i) % 12 for i in self.info.intervals)

    def symbol(self, key: Key | None = None) -> str:
        spell = (lambda pc: key.spell_name(pc)) if key else (lambda pc: pitch_class_name(pc))
        s = spell(self.root) + self.info.suffix
        if self.bass is not None:
            s += "/" + spell(self.bass)
        return s

    def simplify(self, level: str = "triad") -> "Chord":
        """'triad' -> plain maj/min/dim/aug (no slash); 'seventh' -> keep 7ths, drop exotic."""
        if level == "triad":
            return Chord(self.root, self.info.triad)
        if level == "seventh":
            keep = {"maj", "min", "dim", "aug", "7", "maj7", "min7", "hdim7", "dim7", "sus4"}
            q = self.quality if self.quality in keep else self.info.triad
            return Chord(self.root, q, self.bass)
        return self

    def transpose(self, semitones: int) -> "Chord":
        return Chord(self.root + semitones, self.quality,
                     None if self.bass is None else self.bass + semitones)

    def to_dict(self, key: Key | None = None) -> dict:
        return {"root": self.root, "quality": self.quality, "bass": self.bass,
                "symbol": self.symbol(key)}

    @classmethod
    def from_dict(cls, d: dict) -> "Chord":
        return cls(d["root"], d["quality"], d.get("bass"))

    @classmethod
    def parse(cls, text: str) -> "Chord":
        s = text.strip()
        m = re.match(r"^([A-Ga-g](?:[#♯]|[b♭])?)(.*?)(?:/([A-Ga-g](?:[#♯]|[b♭])?))?$", s)
        if not m:
            raise ValueError(f"invalid chord: {text!r}")
        root = parse_pitch_class(m.group(1))
        suffix = m.group(2).strip()
        if suffix not in _SUFFIX_ALIASES:
            raise ValueError(f"unknown chord suffix {suffix!r} in {text!r}")
        bass = parse_pitch_class(m.group(3)) if m.group(3) else None
        return cls(root, _SUFFIX_ALIASES[suffix], bass)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.symbol()


def chord_vocabulary(level: str = "standard") -> list[Chord]:
    """Candidate chords used by the recognizer.

    basic:    maj, min
    standard: + 7, maj7, min7, dim, aug, sus4, hdim7
    extended: + sus2, dim7, 6, min6, 7sus4, add9, minmaj7
    """
    qualities = {
        "basic": ["maj", "min"],
        "standard": ["maj", "min", "7", "maj7", "min7", "dim", "aug", "sus4", "hdim7"],
        "extended": list(CHORD_QUALITIES),
    }[level]
    return [Chord(r, q) for q in qualities for r in range(12)]


# ---------------------------------------------------------------------------
# Key profiles (used by key detection)
# ---------------------------------------------------------------------------

# Krumhansl & Kessler (1982)
KK_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
KK_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
# Temperley (2007, Kostka-Payne corpus)
TEMPERLEY_MAJOR = (0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400)
TEMPERLEY_MINOR = (0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330)
# Albrecht & Shanahan (2013)
AS_MAJOR = (0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081)
AS_MINOR = (0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052)


@dataclass
class TimeSignature:
    numerator: int = 4
    denominator: int = 4

    @property
    def is_compound(self) -> bool:
        return self.denominator == 8 and self.numerator % 3 == 0 and self.numerator > 3

    @property
    def beats_per_bar(self) -> int:
        """Number of felt beats (dotted quarters in compound meters)."""
        return self.numerator // 3 if self.is_compound else self.numerator

    @property
    def quarters_per_bar(self) -> float:
        return self.numerator * 4.0 / self.denominator

    @property
    def beat_quarters(self) -> float:
        """Length of one felt beat in quarter notes (1.5 for compound meters)."""
        return 1.5 if self.is_compound else 4.0 / self.denominator

    def __str__(self) -> str:
        return f"{self.numerator}/{self.denominator}"

    def to_dict(self) -> dict:
        return {"numerator": self.numerator, "denominator": self.denominator}

    @classmethod
    def parse(cls, text: str) -> "TimeSignature":
        n, d = text.split("/")
        ts = cls(int(n), int(d))
        if ts.numerator <= 0 or ts.denominator not in (1, 2, 4, 8, 16):
            raise ValueError(f"invalid time signature: {text!r}")
        return ts
