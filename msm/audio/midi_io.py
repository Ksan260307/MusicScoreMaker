"""Standard MIDI File import (bypasses audio transcription)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..model import DrumHit, NoteEvent
from ..theory import Key, TimeSignature

# GM percussion note -> our drum instrument ids
_GM_TO_DRUM = {
    35: "kick", 36: "kick",
    37: "snare", 38: "snare", 39: "snare", 40: "snare",
    42: "hihat", 44: "hihat", 46: "hihat_open",
    41: "tom_low", 43: "tom_low", 45: "tom_low", 47: "tom_mid", 48: "tom_mid", 50: "tom_high",
    49: "crash", 52: "crash", 55: "crash", 57: "crash",
    51: "ride", 53: "ride", 59: "ride",
}


class MidiLoadError(Exception):
    pass


@dataclass
class MidiTrack:
    name: str
    program: int  # GM program 0..127
    channel: int
    is_drum: bool
    notes: list[NoteEvent] = field(default_factory=list)
    drum_hits: list[DrumHit] = field(default_factory=list)


@dataclass
class MidiImport:
    tracks: list[MidiTrack]
    tempo_changes: list[tuple[float, float]]  # (seconds, bpm)
    time_signature: TimeSignature
    key: Key | None
    duration: float
    beat_times: np.ndarray  # felt beats (dotted quarters in compound meters) from the tempo map
    downbeat_times: np.ndarray

    @property
    def tempo(self) -> float:
        return self.tempo_changes[0][1] if self.tempo_changes else 120.0


def _tick_to_seconds_fn(tempo_events: list[tuple[int, int]], tpq: int):
    """tempo_events: sorted (tick, microseconds_per_quarter)."""
    if not tempo_events or tempo_events[0][0] != 0:
        tempo_events = [(0, 500000)] + tempo_events
    ticks = np.array([t for t, _ in tempo_events], dtype=float)
    tempos = np.array([u for _, u in tempo_events], dtype=float)
    secs = np.zeros(len(ticks))
    for i in range(1, len(ticks)):
        secs[i] = secs[i - 1] + (ticks[i] - ticks[i - 1]) * tempos[i - 1] / 1e6 / tpq

    def f(tick):
        tick = np.asarray(tick, dtype=float)
        idx = np.clip(np.searchsorted(ticks, tick, side="right") - 1, 0, len(ticks) - 1)
        return secs[idx] + (tick - ticks[idx]) * tempos[idx] / 1e6 / tpq

    return f, list(zip(secs.tolist(), (60e6 / tempos).tolist()))


def load_midi(path: str | Path) -> MidiImport:
    import mido

    try:
        mid = mido.MidiFile(str(path))
    except Exception as e:
        raise MidiLoadError(f"MIDI ファイルを読み込めませんでした: {str(e) or 'ファイルが壊れているか途中で切れています'}"
                            ) from e
    if mid.type == 2:
        raise MidiLoadError("SMF Type 2 には対応していません。")
    tpq = mid.ticks_per_beat

    tempo_events: list[tuple[int, int]] = []
    ts_events: list[tuple[int, int, int]] = []
    key_sig: str | None = None
    raw_tracks = []
    for track in mid.tracks:
        abs_t = 0
        events = []
        for msg in track:
            abs_t += msg.time
            if msg.type == "set_tempo":
                tempo_events.append((abs_t, msg.tempo))
            elif msg.type == "time_signature":
                ts_events.append((abs_t, msg.numerator, msg.denominator))
            elif msg.type == "key_signature" and key_sig is None:
                key_sig = msg.key
            events.append((abs_t, msg))
        raw_tracks.append((track.name, events))
    tempo_events.sort()
    to_sec, tempo_changes = _tick_to_seconds_fn(tempo_events, tpq)

    out_tracks: dict[tuple[int, int], MidiTrack] = {}
    max_tick = 0
    for t_index, (tname, events) in enumerate(raw_tracks):
        program = {ch: 0 for ch in range(16)}
        active: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for abs_t, msg in events:
            max_tick = max(max_tick, abs_t)
            if msg.type == "program_change":
                program[msg.channel] = msg.program
                continue
            if msg.type not in ("note_on", "note_off"):
                continue
            ch = msg.channel
            k = (t_index, ch)
            if k not in out_tracks:
                out_tracks[k] = MidiTrack(name=tname or f"Track {t_index + 1}", program=program[ch], channel=ch,
                                          is_drum=(ch == 9))
            tr = out_tracks[k]
            tr.program = program[ch]
            if msg.type == "note_on" and msg.velocity > 0:
                if tr.is_drum:
                    inst = _GM_TO_DRUM.get(msg.note)
                    if inst:
                        tr.drum_hits.append(DrumHit(float(to_sec(abs_t)), inst, msg.velocity))
                else:
                    active.setdefault((ch, msg.note), []).append((abs_t, msg.velocity))
            else:
                stack = active.get((ch, msg.note))
                if stack:
                    on_t, vel = stack.pop(0)
                    if abs_t > on_t:
                        out_tracks[(t_index, ch)].notes.append(
                            NoteEvent(float(to_sec(on_t)), float(to_sec(abs_t)), msg.note, vel))
        # close hanging notes at the end of the track
        for (ch, note), stack in active.items():
            for on_t, vel in stack:
                end = max(on_t + tpq, max_tick)
                out_tracks[(t_index, ch)].notes.append(NoteEvent(float(to_sec(on_t)), float(to_sec(end)), note, vel))

    tracks = [t for t in out_tracks.values() if t.notes or t.drum_hits]
    for t in tracks:
        t.notes.sort(key=lambda n: (n.start, n.pitch))
        t.drum_hits.sort(key=lambda h: h.time)
    if not tracks:
        raise MidiLoadError("MIDI ファイルにノートがありません。")

    ts = TimeSignature(ts_events[0][1], ts_events[0][2]) if ts_events else TimeSignature(4, 4)
    key = None
    if key_sig:
        try:
            key = Key.parse(key_sig)
        except ValueError:
            key = None
    duration = float(to_sec(max_tick))
    end_time = max([duration] + [n.end for t in tracks for n in t.notes] + [h.time for t in tracks for h in t.drum_hits])

    # Beat grid from the tempo map: one beat per felt beat.
    beat_ticks = int(tpq * ts.beat_quarters)
    n_beats = int(np.ceil(max_tick / beat_ticks)) + 2
    beat_times = np.asarray(to_sec(np.arange(n_beats) * beat_ticks), dtype=float)
    bar_ticks = int(tpq * ts.quarters_per_bar)
    n_bars = int(np.ceil(max_tick / bar_ticks)) + 1
    downbeats = np.asarray(to_sec(np.arange(n_bars) * bar_ticks), dtype=float)
    return MidiImport(tracks, tempo_changes, ts, key, end_time, beat_times, downbeats)


def gm_program_family(program: int) -> str:
    """Coarse GM family name used for part suggestions."""
    families = ["piano", "chromatic", "organ", "guitar", "bass", "strings", "ensemble", "brass",
                "reed", "pipe", "synth_lead", "synth_pad", "synth_fx", "ethnic", "percussive", "sfx"]
    return families[max(0, min(127, program)) // 8]
