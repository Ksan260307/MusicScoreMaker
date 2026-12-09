"""Core data types shared by analysis, scoring and arrangement."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .theory import Chord, Key

# Drum instrument ids -> General MIDI percussion note numbers.
DRUM_GM_NOTES = {
    "kick": 36,
    "snare": 38,
    "hihat": 42,       # closed hi-hat
    "hihat_open": 46,
    "tom_low": 45,
    "tom_mid": 47,
    "tom_high": 50,
    "crash": 49,
    "ride": 51,
}


@dataclass
class NoteEvent:
    """A transcribed or imported note in seconds."""

    start: float
    end: float
    pitch: int  # MIDI note number
    velocity: int = 80  # 1..127
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_list(self) -> list:
        return [round(self.start, 4), round(self.end, 4), int(self.pitch), int(self.velocity),
                round(float(self.confidence), 3)]

    @classmethod
    def from_list(cls, v: list) -> "NoteEvent":
        return cls(float(v[0]), float(v[1]), int(v[2]), int(v[3]) if len(v) > 3 else 80,
                   float(v[4]) if len(v) > 4 else 1.0)


@dataclass
class DrumHit:
    time: float
    instrument: str  # key of DRUM_GM_NOTES
    velocity: int = 90

    def to_list(self) -> list:
        return [round(self.time, 4), self.instrument, int(self.velocity)]

    @classmethod
    def from_list(cls, v: list) -> "DrumHit":
        return cls(float(v[0]), str(v[1]), int(v[2]) if len(v) > 2 else 90)


@dataclass
class ChordSegment:
    start: float
    end: float
    chord: Chord | None  # None = no chord ("N")
    confidence: float = 1.0

    def label(self, key: Key | None = None) -> str:
        return "N" if self.chord is None else self.chord.symbol(key)

    def to_dict(self, key: Key | None = None) -> dict:
        return {"start": round(self.start, 4), "end": round(self.end, 4),
                "chord": None if self.chord is None else self.chord.to_dict(key),
                "label": self.label(key), "confidence": round(float(self.confidence), 3)}

    @classmethod
    def from_dict(cls, d: dict) -> "ChordSegment":
        return cls(d["start"], d["end"], None if d.get("chord") is None else Chord.from_dict(d["chord"]),
                   d.get("confidence", 1.0))


@dataclass
class SourceStats:
    """Summary statistics of one analysed source (stem / derived line)."""

    active_ratio: float = 0.0  # fraction of the song where the source plays
    note_count: int = 0
    notes_per_second: float = 0.0
    mean_polyphony: float = 0.0  # mean number of simultaneous notes while active
    pitch_min: int | None = None
    pitch_max: int | None = None
    pitch_median: float | None = None
    rms_db: float | None = None

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "SourceStats":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


@dataclass
class SourceTrack:
    """Notes extracted from one source: a separated stem or a derived line.

    kind:
      "melody"  — monophonic lead (vocals / lead instrument)
      "bass"    — monophonic bass line
      "harmony" — polyphonic accompaniment (guitar / piano / other)
      "drums"   — drum hits
    """

    name: str
    kind: str
    notes: list[NoteEvent] = field(default_factory=list)
    drum_hits: list[DrumHit] = field(default_factory=list)
    stats: SourceStats = field(default_factory=SourceStats)
    label: str = ""  # human-readable (Japanese) label
    stem: str | None = None  # name of the audio stem it was derived from
    engine: str = ""
    derived: bool = False  # True for lines extracted from another track (e.g. top line of the accompaniment)
    instrument: str = ""  # family that plays it (msm.analysis.timbre.FAMILIES, "voice"); "" = unknown
    instrument_info: dict = field(default_factory=dict)  # by (stem / model / claude), confidence, probs
    q_notes: list["QNote"] = field(default_factory=list)  # quantized notes (ticks)
    q_drum_hits: list["QDrumHit"] = field(default_factory=list)
    quantize_report: dict = field(default_factory=dict)
    lyrics: dict[int, str] = field(default_factory=dict)  # tick of a q_note onset -> sung syllable

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "label": self.label, "stem": self.stem,
                "engine": self.engine, "derived": self.derived, "stats": self.stats.to_dict(),
                **({"instrument": self.instrument, "instrument_info": self.instrument_info} if self.instrument else {}),
                "notes": [n.to_list() for n in self.notes],
                "drum_hits": [h.to_list() for h in self.drum_hits],
                "q_notes": [n.to_list() for n in self.q_notes],
                "q_drum_hits": [h.to_list() for h in self.q_drum_hits],
                "quantize_report": self.quantize_report,
                **({"lyrics": [[t, s] for t, s in sorted(self.lyrics.items())]} if self.lyrics else {})}

    @classmethod
    def from_dict(cls, d: dict) -> "SourceTrack":
        return cls(name=d["name"], kind=d["kind"], label=d.get("label", ""), stem=d.get("stem"),
                   engine=d.get("engine", ""), derived=bool(d.get("derived", False)),
                   instrument=d.get("instrument") or "", instrument_info=dict(d.get("instrument_info") or {}),
                   stats=SourceStats.from_dict(d.get("stats", {})),
                   notes=[NoteEvent.from_list(v) for v in d.get("notes", [])],
                   drum_hits=[DrumHit.from_list(v) for v in d.get("drum_hits", [])],
                   q_notes=[QNote.from_list(v) for v in d.get("q_notes", [])],
                   q_drum_hits=[QDrumHit.from_list(v) for v in d.get("q_drum_hits", [])],
                   quantize_report=dict(d.get("quantize_report", {})),
                   lyrics={int(t): str(s) for t, s in (d.get("lyrics") or [])})


def notes_to_array(notes: list[NoteEvent]) -> np.ndarray:
    """(n, 4) array of start, end, pitch, velocity."""
    if not notes:
        return np.zeros((0, 4))
    return np.array([[n.start, n.end, n.pitch, n.velocity] for n in notes], dtype=float)


def sort_notes(notes: list[NoteEvent]) -> list[NoteEvent]:
    return sorted(notes, key=lambda n: (n.start, n.pitch, n.end))


# ---------------------------------------------------------------------------
# Quantized (musical-time) events. Ticks count from the start of measure 1,
# TICKS_PER_QUARTER (= 12) per quarter note.
# ---------------------------------------------------------------------------
@dataclass
class QNote:
    tick: int
    dur: int
    pitch: int
    velocity: int = 80

    @property
    def end(self) -> int:
        return self.tick + self.dur

    def to_list(self) -> list:
        return [int(self.tick), int(self.dur), int(self.pitch), int(self.velocity)]

    @classmethod
    def from_list(cls, v: list) -> "QNote":
        return cls(int(v[0]), int(v[1]), int(v[2]), int(v[3]) if len(v) > 3 else 80)


@dataclass
class QDrumHit:
    tick: int
    instrument: str
    velocity: int = 90

    def to_list(self) -> list:
        return [int(self.tick), self.instrument, int(self.velocity)]

    @classmethod
    def from_list(cls, v: list) -> "QDrumHit":
        return cls(int(v[0]), str(v[1]), int(v[2]) if len(v) > 2 else 90)


@dataclass
class QChord:
    tick: int
    dur: int
    chord: Chord | None  # None = no chord (N.C.)

    def label(self, key: Key | None = None) -> str:
        return "N.C." if self.chord is None else self.chord.symbol(key)

    def to_dict(self, key: Key | None = None) -> dict:
        return {"tick": int(self.tick), "dur": int(self.dur), "label": self.label(key),
                "chord": None if self.chord is None else self.chord.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> "QChord":
        return cls(int(d["tick"]), int(d["dur"]), None if d.get("chord") is None else Chord.from_dict(d["chord"]))
