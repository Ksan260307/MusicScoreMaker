"""Score data model: parts, staves, voices and timed events in ticks.

A :class:`Score` is the notation-ready form of an analysis: every part holds
one or more *voices*, each a sequence of non-overlapping events (single notes,
chords, drum strokes or chord-chart slashes) on the common tick grid
(``TICKS_PER_QUARTER`` per quarter note, tick 0 = start of measure 1).
Rests are implicit (gaps between events); the exporters fill them in.

Pitches are always *sounding* MIDI numbers. Written pitch, clefs and
transpositions are decided by the exporters from the part's instrument.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..analysis.grid import TICKS_PER_QUARTER
from ..analysis.parts import PartConfig
from ..instruments import Instrument, Tuning
from ..model import QChord
from ..theory import Key, TimeSignature


@dataclass
class Event:
    tick: int
    dur: int
    pitches: tuple[int, ...] = ()  # sounding MIDI pitches, ascending
    velocity: int = 80
    frets: tuple[tuple[int, int], ...] | None = None  # (string 1=highest, fret above capo) per pitch
    drums: tuple[str, ...] = ()  # drum instrument ids (percussion voices)
    slash: bool = False  # chord-chart slash (rhythm only)

    @property
    def end(self) -> int:
        return self.tick + self.dur

    def to_dict(self) -> dict:
        d = {"tick": self.tick, "dur": self.dur}
        if self.pitches:
            d["pitches"] = list(self.pitches)
            d["velocity"] = self.velocity
        if self.frets is not None:
            d["frets"] = [list(f) for f in self.frets]
        if self.drums:
            d["drums"] = list(self.drums)
            d["velocity"] = self.velocity
        if self.slash:
            d["slash"] = True
        return d


@dataclass
class Voice:
    number: int  # MusicXML voice number (1-4 on staff 1, 5-8 on staff 2)
    staff: int = 1  # 1-based staff index within the part
    events: list[Event] = field(default_factory=list)
    stem: str | None = None  # force "up" / "down" (drum voices)

    def validate(self) -> None:
        prev_end = 0
        for e in self.events:
            if e.dur <= 0:
                raise ValueError(f"voice {self.number}: event at {e.tick} has no duration")
            if e.tick < prev_end:
                raise ValueError(f"voice {self.number}: events overlap at tick {e.tick}")
            if e.frets is not None and len(e.frets) != len(e.pitches):
                raise ValueError(f"voice {self.number}: frets do not match pitches at tick {e.tick}")
            prev_end = e.end


@dataclass
class Staff:
    kind: str  # treble | bass | treble_8vb | bass_8vb | alto | percussion | tab | slash
    lines: int = 5


@dataclass
class ChordShape:
    """A chord diagram: one fret per string (lowest string first), -1 = muted."""

    frets: tuple[int, ...]
    pitches: tuple[int, ...]  # sounding pitches of the voicing, ascending
    cost: float = 0.0
    barre: tuple[int, int, int] | None = None  # (fret, from string no., to string no.), 1 = highest

    @property
    def base_fret(self) -> int:
        fretted = [f for f in self.frets if f > 0]
        return min(fretted) if fretted else 0

    def text(self) -> str:
        """Compact notation, e.g. 'x32010' (two-digit frets separated by dashes)."""
        if any(f > 9 for f in self.frets):
            return "-".join("x" if f < 0 else str(f) for f in self.frets)
        return "".join("x" if f < 0 else str(f) for f in self.frets)

    def to_dict(self) -> dict:
        return {"frets": list(self.frets), "text": self.text(), "pitches": list(self.pitches),
                "barre": list(self.barre) if self.barre else None}


@dataclass
class ScorePart:
    id: str
    name: str
    config: PartConfig
    instrument: Instrument
    notation: str
    staves: list[Staff]
    voices: list[Voice]
    key: Key  # sounding key of the part (concert key + part transposition)
    tuning: Tuning | None = None
    capo: int = 0
    chords: list[QChord] = field(default_factory=list)  # chord symbols shown on this part (sounding)
    shapes: dict[str, ChordShape] = field(default_factory=dict)  # chord symbol -> diagram
    show_diagrams: bool = False
    directions: list[tuple[int, str]] = field(default_factory=list)  # (tick, text) shown above the staff
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    lyrics: dict[int, str] = field(default_factory=dict)  # tick -> syllable under the note starting there

    @property
    def is_percussion(self) -> bool:
        return self.notation == "percussion"

    def notes(self, staff: int | None = None) -> list[Event]:
        return [e for v in self.voices if staff is None or v.staff == staff for e in v.events]

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "config": self.config.to_dict(),
                "instrument": self.instrument.id, "notation": self.notation,
                "staves": [s.kind for s in self.staves], "key": self.key.to_dict(),
                "tuning": self.tuning.to_dict() if self.tuning else None, "capo": self.capo,
                "voices": [{"number": v.number, "staff": v.staff, "stem": v.stem,
                            "events": [e.to_dict() for e in v.events]} for v in self.voices],
                "chords": [c.to_dict(self.key) for c in self.chords],
                "shapes": {k: s.to_dict() for k, s in self.shapes.items()},
                "directions": [list(d) for d in self.directions],
                "warnings": self.warnings, "stats": self.stats,
                **({"lyrics": [[t, s] for t, s in sorted(self.lyrics.items())]} if self.lyrics else {})}


@dataclass
class ScoreSection:
    """A section of the piece: a rehearsal mark (its name) and the dynamic from there on."""

    tick: int
    name: str = ""
    dynamic: str = ""  # pp | p | mp | mf | f | ff | "" (unchanged)

    def to_dict(self) -> dict:
        return {"tick": self.tick, "name": self.name, "dynamic": self.dynamic}


@dataclass
class Score:
    title: str
    composer: str
    key: Key  # concert key
    time_signature: TimeSignature
    tempo: float  # quarter notes per minute
    ticks_per_bar: int
    measure_count: int
    parts: list[ScorePart]
    swing: bool = False
    chords: list[QChord] = field(default_factory=list)  # concert chord chart
    warnings: list[str] = field(default_factory=list)
    source: dict = field(default_factory=dict)
    arranger: str = ""
    edits: list[dict] = field(default_factory=list)  # manual edits applied after building (msm.score.edit)
    sections: list[ScoreSection] = field(default_factory=list)  # rehearsal marks and dynamics

    @property
    def ticks_per_beat(self) -> int:
        return int(round(TICKS_PER_QUARTER * self.time_signature.beat_quarters))

    @property
    def total_ticks(self) -> int:
        return self.measure_count * self.ticks_per_bar

    def part(self, part_id: str) -> ScorePart | None:
        return next((p for p in self.parts if p.id == part_id), None)

    def validate(self) -> None:
        for p in self.parts:
            for v in p.voices:
                v.validate()
                if v.events and v.events[-1].end > self.total_ticks:
                    raise ValueError(f"{p.id}: events extend beyond the last measure")

    def to_dict(self) -> dict:
        return {"format": "msm-score/1", "title": self.title, "composer": self.composer, "arranger": self.arranger,
                "key": self.key.to_dict(), "time_signature": self.time_signature.to_dict(),
                "tempo": round(self.tempo, 3), "ticks_per_quarter": TICKS_PER_QUARTER,
                "ticks_per_bar": self.ticks_per_bar, "measure_count": self.measure_count,
                "swing": self.swing, "chords": [c.to_dict(self.key) for c in self.chords],
                "parts": [p.to_dict() for p in self.parts], "warnings": self.warnings, "source": self.source,
                **({"sections": [s.to_dict() for s in self.sections]} if self.sections else {}),
                **({"edits": self.edits} if self.edits else {})}
