"""Score generation: notation model, difficulty levels, TAB fingering, MusicXML / MIDI export."""

from .builder import ScoreError, ScoreOptions, build_score
from .midi_export import score_to_midi
from .model import ChordShape, Event, Score, ScorePart, Staff, Voice
from .musicxml import to_musicxml, write_musicxml

__all__ = ["ScoreError", "ScoreOptions", "build_score", "score_to_midi", "ChordShape", "Event", "Score",
           "ScorePart", "Staff", "Voice", "to_musicxml", "write_musicxml"]
