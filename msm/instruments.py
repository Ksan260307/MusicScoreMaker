"""Instrument catalog: ranges, clefs, transpositions and string tunings.

Pitches are MIDI note numbers (sounding pitch). ``written_offset`` is the
interval (semitones) added to the sounding pitch for notation, e.g. guitar is
written an octave higher (+12) than it sounds, a B-flat trumpet a major second
higher (+2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .theory import pitch_class_name


@dataclass(frozen=True)
class Tuning:
    id: str
    name: str  # Japanese display name
    strings: tuple[int, ...]  # open-string pitches, lowest string first

    def label(self) -> str:
        return " ".join(pitch_class_name(p) for p in self.strings)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "strings": list(self.strings), "label": self.label()}


@dataclass(frozen=True)
class Instrument:
    id: str
    name: str  # Japanese display name
    family: str  # keyboard | guitar | bass | ukulele | voice | strings | wind | brass | drums
    range: tuple[int, int]  # practical sounding range
    clef: str  # treble | bass | grand | treble_8vb | bass_8vb | percussion | alto
    notations: tuple[str, ...]  # supported: staff, tab, staff_tab, grand, percussion, chords, solo
    default_notation: str
    written_offset: int = 0
    tunings: tuple[Tuning, ...] = field(default_factory=tuple)
    frets: int = 0
    max_polyphony: int = 1
    gm_program: int = 0
    transposition_name: str = ""  # e.g. "in B♭"

    @property
    def is_fretted(self) -> bool:
        return bool(self.tunings)

    @property
    def arrangement_notations(self) -> tuple[str, ...]:
        """Notations for parts written out note by note (Claude arrangements): no generated textures."""
        return tuple(n for n in self.notations if n not in GENERATED_NOTATIONS)

    def tuning(self, tuning_id: str | None = None) -> Tuning | None:
        if not self.tunings:
            return None
        if tuning_id is None:
            return self.tunings[0]
        for t in self.tunings:
            if t.id == tuning_id:
                return t
        raise KeyError(f"unknown tuning {tuning_id!r} for {self.id}")

    def playable_range(self, tuning_id: str | None = None, capo: int = 0) -> tuple[int, int]:
        t = self.tuning(tuning_id)
        if t is None:
            return self.range
        return (min(t.strings) + capo, max(t.strings) + self.frets)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "family": self.family, "range": list(self.range),
                "clef": self.clef, "notations": list(self.notations), "default_notation": self.default_notation,
                "written_offset": self.written_offset, "frets": self.frets, "max_polyphony": self.max_polyphony,
                "gm_program": self.gm_program, "transposition_name": self.transposition_name,
                "tunings": [t.to_dict() for t in self.tunings]}


GUITAR_TUNINGS = (
    Tuning("standard", "レギュラー", (40, 45, 50, 55, 59, 64)),
    Tuning("half_down", "半音下げ", (39, 44, 49, 54, 58, 63)),
    Tuning("whole_down", "全音下げ", (38, 43, 48, 53, 57, 62)),
    Tuning("drop_d", "ドロップD", (38, 45, 50, 55, 59, 64)),
    Tuning("dadgad", "DADGAD", (38, 45, 50, 55, 57, 62)),
    Tuning("open_g", "オープンG", (38, 43, 50, 55, 59, 62)),
    Tuning("open_d", "オープンD", (38, 45, 50, 54, 57, 62)),
    Tuning("open_e", "オープンE", (40, 47, 52, 56, 59, 64)),
)
BASS4_TUNINGS = (
    Tuning("standard", "レギュラー", (28, 33, 38, 43)),
    Tuning("half_down", "半音下げ", (27, 32, 37, 42)),
    Tuning("drop_d", "ドロップD", (26, 33, 38, 43)),
)
BASS5_TUNINGS = (
    Tuning("standard", "レギュラー (Low B)", (23, 28, 33, 38, 43)),
)
UKULELE_TUNINGS = (
    Tuning("standard", "レギュラー (High G)", (67, 60, 64, 69)),
    Tuning("low_g", "Low G", (55, 60, 64, 69)),
)
BARITONE_UKULELE_TUNINGS = (
    Tuning("standard", "バリトン (DGBE)", (50, 55, 59, 64)),
)

INSTRUMENTS: dict[str, Instrument] = {i.id: i for i in [
    Instrument("piano", "ピアノ", "keyboard", (21, 108), "grand", ("grand", "staff", "chords"), "grand",
               max_polyphony=10, gm_program=0),
    Instrument("voice", "ボーカル（メロディ）", "voice", (48, 84), "treble", ("staff", "chords"), "staff",
               gm_program=53),
    Instrument("guitar", "アコースティック/エレキギター", "guitar", (40, 88), "treble_8vb",
               ("staff_tab", "tab", "staff", "solo", "chords"), "staff_tab", written_offset=12,
               tunings=GUITAR_TUNINGS, frets=22, max_polyphony=6, gm_program=25),
    Instrument("bass", "エレキベース（4弦）", "bass", (28, 67), "bass_8vb", ("staff_tab", "tab", "staff"),
               "staff_tab", written_offset=12, tunings=BASS4_TUNINGS, frets=21, max_polyphony=2, gm_program=33),
    Instrument("bass5", "エレキベース（5弦）", "bass", (23, 67), "bass_8vb", ("staff_tab", "tab", "staff"),
               "staff_tab", written_offset=12, tunings=BASS5_TUNINGS, frets=21, max_polyphony=2, gm_program=33),
    Instrument("ukulele", "ウクレレ", "ukulele", (60, 81), "treble", ("tab", "staff_tab", "staff", "chords"),
               "staff_tab", tunings=UKULELE_TUNINGS, frets=15, max_polyphony=4, gm_program=24),
    Instrument("baritone_ukulele", "バリトンウクレレ", "ukulele", (50, 76), "treble_8vb",
               ("tab", "staff_tab", "staff", "chords"), "staff_tab", written_offset=12,
               tunings=BARITONE_UKULELE_TUNINGS, frets=18, max_polyphony=4, gm_program=24),
    Instrument("violin", "バイオリン", "strings", (55, 100), "treble", ("staff",), "staff", max_polyphony=2,
               gm_program=40),
    Instrument("cello", "チェロ", "strings", (36, 76), "bass", ("staff",), "staff", max_polyphony=2,
               gm_program=42),
    Instrument("flute", "フルート", "wind", (60, 96), "treble", ("staff",), "staff", gm_program=73),
    Instrument("clarinet", "クラリネット (B♭)", "wind", (50, 91), "treble", ("staff",), "staff", written_offset=2,
               gm_program=71, transposition_name="in B♭"),
    Instrument("alto_sax", "アルトサックス (E♭)", "wind", (49, 81), "treble", ("staff",), "staff",
               written_offset=9, gm_program=65, transposition_name="in E♭"),
    Instrument("tenor_sax", "テナーサックス (B♭)", "wind", (44, 76), "treble", ("staff",), "staff",
               written_offset=14, gm_program=66, transposition_name="in B♭"),
    Instrument("trumpet", "トランペット (B♭)", "brass", (54, 82), "treble", ("staff",), "staff", written_offset=2,
               gm_program=56, transposition_name="in B♭"),
    Instrument("drums", "ドラムセット", "drums", (35, 81), "percussion", ("percussion",), "percussion",
               max_polyphony=4, gm_program=0),
]}

NOTATION_LABELS = {
    "staff": "五線譜", "tab": "TAB譜", "staff_tab": "五線譜＋TAB譜", "grand": "大譜表（ピアノ譜）",
    "percussion": "ドラム譜", "chords": "コード譜", "solo": "ソロギター（五線譜＋TAB譜）",
}
GENERATED_NOTATIONS = ("solo",)  # textures arranged from several tracks (melody + bass + chords)


def get_instrument(instrument_id: str) -> Instrument:
    try:
        return INSTRUMENTS[instrument_id]
    except KeyError:
        raise KeyError(f"unknown instrument {instrument_id!r}; available: {', '.join(INSTRUMENTS)}") from None


def instruments_for_family(*families: str) -> list[Instrument]:
    return [i for i in INSTRUMENTS.values() if i.family in families]


def range_fit(pitches: list[int], lo: int, hi: int) -> float:
    """Fraction of pitches inside [lo, hi]."""
    if not pitches:
        return 1.0
    return sum(lo <= p <= hi for p in pitches) / len(pitches)


def best_octave_shift(pitches: list[int], lo: int, hi: int, max_octaves: int = 3) -> tuple[int, float]:
    """Octave transposition (in semitones, multiple of 12) maximising the in-range fraction.

    Ties prefer the smallest shift, then shifting up (keeps lines audible).
    """
    best = (0, range_fit(pitches, lo, hi))
    for k in sorted(range(-max_octaves, max_octaves + 1), key=lambda k: (abs(k), -k)):
        fit = range_fit([p + 12 * k for p in pitches], lo, hi)
        if fit > best[1] + 1e-9:
            best = (12 * k, fit)
    return best
