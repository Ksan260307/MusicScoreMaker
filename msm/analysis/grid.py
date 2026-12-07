"""Beat grid: mapping between audio time (seconds) and musical time (beats / ticks).

The grid stores the detected beat times (which may drift with the performer's
tempo) plus meter information. Musical positions are expressed in *ticks*:
``TICKS_PER_QUARTER`` per quarter note, which represents 16th notes (3),
8th-note triplets (4) and 16th-note triplets (2) exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..theory import TimeSignature

TICKS_PER_QUARTER = 12


def complete_beats(beats: np.ndarray, duration: float, edge_beats: int = 4) -> np.ndarray:
    """Extrapolate beats so that the grid covers [0, duration].

    The local period at each edge (median of the ``edge_beats`` nearest intervals)
    is used to extend the grid backwards to a beat <= 0 and forwards to a beat >= duration.
    """
    beats = np.asarray(beats, dtype=float)
    beats = np.unique(beats)
    if beats.size < 2:
        raise ValueError("at least two beats are required")
    ibi = np.diff(beats)
    p_start = float(np.median(ibi[:edge_beats]))
    p_end = float(np.median(ibi[-edge_beats:]))
    head = []
    t = beats[0]
    while t > 1e-9:
        t -= p_start
        head.append(t)
    tail = []
    t = beats[-1]
    while t < duration - 1e-9:
        t += p_end
        tail.append(t)
    return np.concatenate([np.array(head[::-1]), beats, np.array(tail)])


@dataclass
class BeatGrid:
    beat_times: np.ndarray  # ascending, covers [0, duration]
    beats_per_bar: int = 4
    downbeat_index: int = 0  # index into beat_times of any downbeat (bar line)
    time_signature: TimeSignature = field(default_factory=TimeSignature)
    duration: float = 0.0
    origin_index: int | None = None  # beat index where measure 1 starts (may be negative)

    def __post_init__(self):
        self.beat_times = np.asarray(self.beat_times, dtype=float)
        if self.beat_times.size < 2:
            raise ValueError("BeatGrid needs at least two beats")
        if np.any(np.diff(self.beat_times) <= 0):
            raise ValueError("beat times must be strictly increasing")
        if self.origin_index is None:
            phase = self.downbeat_index % self.beats_per_bar
            self.origin_index = phase - self.beats_per_bar if phase > 0 else 0

    # ------------------------------------------------------------------ basics
    @property
    def ticks_per_beat(self) -> int:
        return int(round(TICKS_PER_QUARTER * self.time_signature.beat_quarters))

    @property
    def ticks_per_bar(self) -> int:
        return self.ticks_per_beat * self.beats_per_bar

    @property
    def periods(self) -> np.ndarray:
        return np.diff(self.beat_times)

    @property
    def tempo(self) -> float:
        """Representative tempo in felt beats per minute (robust slope of beat times)."""
        idx = np.arange(self.beat_times.size)
        inner = (self.beat_times >= 0) & (self.beat_times <= max(self.duration, self.beat_times[1]))
        if inner.sum() >= 3:
            idx, times = idx[inner], self.beat_times[inner]
        else:
            times = self.beat_times
        slope = np.polyfit(idx, times, 1)[0]
        return 60.0 / float(slope)

    @property
    def quarter_tempo(self) -> float:
        """Tempo expressed in quarter notes per minute."""
        return self.tempo * self.time_signature.beat_quarters

    def local_tempo(self) -> np.ndarray:
        return 60.0 / self.periods

    # ------------------------------------------------------------------ mapping
    def beat_position(self, t) -> np.ndarray | float:
        """Fractional beat index (index into beat_times) for time(s) t; linear extrapolation."""
        bt = self.beat_times
        t_arr = np.asarray(t, dtype=float)
        idx = np.arange(bt.size, dtype=float)
        pos = np.interp(t_arr, bt, idx)
        p0, p1 = bt[1] - bt[0], bt[-1] - bt[-2]
        pos = np.where(t_arr < bt[0], (t_arr - bt[0]) / p0, pos)
        pos = np.where(t_arr > bt[-1], bt.size - 1 + (t_arr - bt[-1]) / p1, pos)
        return float(pos) if np.ndim(t) == 0 else pos

    def time_of_beat(self, b) -> np.ndarray | float:
        bt = self.beat_times
        b_arr = np.asarray(b, dtype=float)
        idx = np.arange(bt.size, dtype=float)
        t = np.interp(b_arr, idx, bt)
        p0, p1 = bt[1] - bt[0], bt[-1] - bt[-2]
        t = np.where(b_arr < 0, bt[0] + b_arr * p0, t)
        t = np.where(b_arr > bt.size - 1, bt[-1] + (b_arr - (bt.size - 1)) * p1, t)
        return float(t) if np.ndim(b) == 0 else t

    def tick_of_time(self, t) -> np.ndarray | float:
        """Musical position in (fractional) ticks from the start of measure 1."""
        return (self.beat_position(t) - self.origin_index) * self.ticks_per_beat

    def time_of_tick(self, tick) -> np.ndarray | float:
        b = np.asarray(tick, dtype=float) / self.ticks_per_beat + self.origin_index
        return self.time_of_beat(b if np.ndim(tick) else float(b))

    @property
    def measure_count(self) -> int:
        end_tick = self.tick_of_time(self.duration)
        return max(1, int(math.ceil(end_tick / self.ticks_per_bar - 1e-6)))

    def measure_start_times(self) -> np.ndarray:
        return np.asarray(self.time_of_tick(np.arange(self.measure_count + 1) * self.ticks_per_bar))

    def downbeat_times(self) -> np.ndarray:
        """Downbeats that fall inside [0, duration]."""
        times = self.measure_start_times()
        return times[(times >= -1e-6) & (times <= self.duration + 1e-6)]

    def beat_in_bar(self, beat_index: int) -> int:
        """0-based position of beat_index within its bar."""
        return (beat_index - self.origin_index) % self.beats_per_bar

    # ------------------------------------------------------------------ edits
    def trim_leading(self, first_event_time: float, tolerance: float = 0.05) -> None:
        """Move measure 1 forward so that it is the bar containing the first event."""
        while True:
            next_bar_start = self.time_of_beat(self.origin_index + self.beats_per_bar)
            if next_bar_start <= first_event_time + tolerance:
                self.origin_index += self.beats_per_bar
            else:
                break

    def with_meter(self, time_signature: TimeSignature, downbeat_index: int | None = None) -> "BeatGrid":
        """Same beats, different meter (user override)."""
        bpb = time_signature.beats_per_bar
        db = self.downbeat_index if downbeat_index is None else downbeat_index
        return BeatGrid(self.beat_times.copy(), bpb, db, time_signature, self.duration)

    def scaled(self, factor: float) -> "BeatGrid":
        """Double (factor=2) or halve (factor=0.5) the beat rate (fixes tempo octave errors).

        The number of beats per bar is kept, so bars become half / twice as long.
        """
        bt = self.beat_times
        if factor == 2:
            new = np.empty(bt.size * 2 - 1)
            new[0::2], new[1::2] = bt, (bt[:-1] + bt[1:]) / 2
            return BeatGrid(new, self.beats_per_bar, self.downbeat_index * 2, self.time_signature,
                            self.duration)
        if factor == 0.5:
            start = self.downbeat_index % 2
            new = bt[start::2]
            if new.size < 3:
                raise ValueError("not enough beats to halve the tempo")
            db = (self.downbeat_index - start) // 2
            completed = complete_beats(new, self.duration)
            db += int(np.searchsorted(completed, new[0] - 1e-9))
            return BeatGrid(completed, self.beats_per_bar, db, self.time_signature, self.duration)
        raise ValueError("factor must be 2 or 0.5")

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return {"beat_times": [round(float(t), 5) for t in self.beat_times],
                "beats_per_bar": self.beats_per_bar, "downbeat_index": int(self.downbeat_index),
                "origin_index": int(self.origin_index), "time_signature": self.time_signature.to_dict(),
                "duration": round(float(self.duration), 4), "tempo": round(self.tempo, 3),
                "ticks_per_beat": self.ticks_per_beat, "measure_count": self.measure_count}

    @classmethod
    def from_dict(cls, d: dict) -> "BeatGrid":
        ts = TimeSignature(**d["time_signature"])
        return cls(np.array(d["beat_times"]), d["beats_per_bar"], d["downbeat_index"], ts,
                   d.get("duration", 0.0), d.get("origin_index"))

    @classmethod
    def from_tempo(cls, bpm: float, duration: float, time_signature: TimeSignature | None = None,
                   offset: float = 0.0) -> "BeatGrid":
        """Constant-tempo grid whose first downbeat is at ``offset`` seconds."""
        ts = time_signature or TimeSignature()
        period = 60.0 / bpm
        n_before = int(math.ceil(offset / period)) if offset > 0 else 0
        start = offset - n_before * period
        n = int(math.ceil((duration - start) / period)) + 2
        beats = start + period * np.arange(n)
        return cls(beats, ts.beats_per_bar, n_before, ts, duration)
