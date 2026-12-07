"""Quantization of performed events (seconds) onto the musical grid (ticks).

Positions are mapped through the beat grid (which follows tempo drift), then
snapped per beat to either the *natural* subdivision of the beat (16th notes:
3 ticks) or a *tuplet* grid (8th-note triplets in simple meters, duplets in
compound meters) when that explains the onsets clearly better. A swung
(long-short) feel is detected and written as straight eighths, as is usual in
lead sheets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..model import ChordSegment, DrumHit, NoteEvent, QChord, QDrumHit, QNote
from .grid import TICKS_PER_QUARTER, BeatGrid

NATURAL_STEP = TICKS_PER_QUARTER // 4  # 16th note = 3 ticks


@dataclass
class QuantizeParams:
    allow_tuplets: bool = True
    tuplet_penalty: float = 0.6  # extra cost (ticks per beat, for a quarter beat) of choosing a tuplet grid
    swing: str = "auto"  # auto | on | off
    legato_steps: float = 1.0  # monophonic lines: close gaps up to this many 16ths
    min_step: int = NATURAL_STEP  # coarsest grid for onsets (3 = 16th, 6 = 8th, 12 = quarter)
    chord_end_tolerance: float = 0.5  # beats; notes sharing an onset get a common end within this


@dataclass
class QuantizeReport:
    n_events: int = 0
    mean_abs_error_ms: float = 0.0
    max_abs_error_ms: float = 0.0
    tuplet_beats: int = 0
    swing: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"n_events": self.n_events, "mean_abs_error_ms": round(self.mean_abs_error_ms, 2),
                "max_abs_error_ms": round(self.max_abs_error_ms, 2), "tuplet_beats": self.tuplet_beats,
                "swing": self.swing}


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------
def natural_step(grid: BeatGrid, params: QuantizeParams | None = None) -> int:
    params = params or QuantizeParams()
    tpb = grid.ticks_per_beat
    step = max(1, min(params.min_step, tpb))
    while tpb % step:  # keep the step a divisor of the beat
        step -= 1
    return step


def tuplet_step(grid: BeatGrid) -> int | None:
    """Tuplet grid step of one beat: triplets in simple meters, duplets in compound meters."""
    tpb = grid.ticks_per_beat
    if grid.time_signature.is_compound:
        return tpb // 2 if tpb % 2 == 0 else None
    return tpb // 3 if tpb % 3 == 0 and tpb // 3 >= 2 else None


def _snap(rel: np.ndarray, step: int) -> np.ndarray:
    return np.round(rel / step) * step


def detect_swing(ticks: np.ndarray, grid: BeatGrid) -> bool:
    """True if off-beat eighths are played long-short (at ~2/3 of the beat) consistently."""
    if grid.time_signature.is_compound:
        return False
    tpb = grid.ticks_per_beat
    rel = np.mod(ticks, tpb) / tpb
    straight = np.sum(np.abs(rel - 0.5) < 0.07)
    swung = np.sum(np.abs(rel - 2 / 3) < 0.07)
    triplet_first = np.sum(np.abs(rel - 1 / 3) < 0.07)
    beats_with_onsets = np.unique(np.floor(ticks / tpb)).size
    return bool(swung >= 6 and swung >= 0.3 * beats_with_onsets and swung >= 3 * max(1, straight)
                and swung >= 2 * triplet_first)


def swing_warp(ticks: np.ndarray, tpb: int) -> np.ndarray:
    """Map a 2:1 swung beat onto straight eighths (2/3 of the beat -> 1/2)."""
    beat = np.floor(ticks / tpb)
    r = ticks - beat * tpb
    two_thirds = 2 * tpb / 3
    warped = np.where(r <= two_thirds, r * (tpb / 2) / two_thirds, tpb / 2 + (r - two_thirds) * (tpb / 2) / (tpb / 3))
    return beat * tpb + warped


def choose_beat_steps(ticks: np.ndarray, grid: BeatGrid, params: QuantizeParams | None = None,
                      subdivision: str = "binary") -> dict[int, int]:
    """Grid step per beat index (beats not listed use the natural step)."""
    params = params or QuantizeParams()
    nat = natural_step(grid, params)
    tup = tuplet_step(grid)
    steps: dict[int, int] = {}
    # tuplets compete only with a binary grid at least as fine (a coarse min_step simplifies to it)
    if not params.allow_tuplets or tup is None or ticks.size == 0 or tup < nat:
        return steps
    tpb = grid.ticks_per_beat
    penalty = params.tuplet_penalty * tpb / TICKS_PER_QUARTER
    if subdivision == "ternary" and not grid.time_signature.is_compound:
        penalty *= 0.5
    beat_idx = np.floor((ticks + 0.25 * nat) / tpb).astype(int)
    single: dict[int, tuple[float, float]] = {}  # beats with one inner onset: (cost_nat, cost_tup)
    for b in np.unique(beat_idx):
        rel = ticks[beat_idx == b] - b * tpb
        inner = rel[(rel > 0.5) & (rel < tpb - 0.5)]
        if inner.size == 0:
            continue
        cost_nat = np.abs(rel - _snap(rel, nat)).sum()
        cost_tup = np.abs(rel - _snap(rel, tup)).sum()
        snapped_tup = _snap(inner, tup)
        if not np.any(np.mod(snapped_tup, nat) != 0):  # nothing the natural grid cannot express
            continue
        if np.unique(np.round(inner)).size == 1:
            single[int(b)] = (cost_nat, cost_tup)  # a lone off-grid onset is weak evidence
        elif cost_tup + penalty < cost_nat:
            steps[int(b)] = tup
    # lone off-grid onsets become tuplets only with clear evidence or inside a tuplet passage
    # (next to a tuplet beat, or a run of beats whose lone onsets all sit on the tuplet grid)
    leaning = {b for b, (cn, ct) in single.items() if ct < cn}
    for b, (cost_nat, cost_tup) in single.items():
        in_passage = (b - 1) in steps or (b + 1) in steps \
            or (b in leaning and ((b - 1) in leaning or (b + 1) in leaning))
        if cost_tup + penalty * (1.0 if in_passage else 2.0) < cost_nat:
            steps[b] = tup
    return steps


def snap_ticks(ticks: np.ndarray, grid: BeatGrid, steps: dict[int, int], nat: int) -> np.ndarray:
    tpb = grid.ticks_per_beat
    out = np.empty_like(ticks)
    for i, t in enumerate(ticks):
        b = int(np.floor((t + 0.25 * nat) / tpb))
        step = steps.get(b, nat)
        out[i] = b * tpb + round((t - b * tpb) / step) * step
    return out


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------
def quantize_notes(notes: list[NoteEvent], grid: BeatGrid, params: QuantizeParams | None = None, *,
                   monophonic: bool = False, subdivision: str = "binary",
                   steps: dict[int, int] | None = None) -> tuple[list[QNote], QuantizeReport]:
    params = params or QuantizeParams()
    report = QuantizeReport()
    if not notes:
        return [], report
    nat = natural_step(grid, params)
    tpb = grid.ticks_per_beat
    starts = np.asarray(grid.tick_of_time(np.array([n.start for n in notes])), dtype=float)
    ends = np.asarray(grid.tick_of_time(np.array([n.end for n in notes])), dtype=float)

    swing = params.swing == "on" or (params.swing == "auto" and detect_swing(starts, grid))
    if swing and not grid.time_signature.is_compound:
        starts, ends = swing_warp(starts, tpb), swing_warp(ends, tpb)
        report.swing = True
        if subdivision == "ternary":
            subdivision = "binary"
    if steps is None:
        steps = choose_beat_steps(starts, grid, params, subdivision)
    report.tuplet_beats = len(steps)

    q_start = np.maximum(0, snap_ticks(starts, grid, steps, nat))
    q_end = snap_ticks(ends, grid, steps, nat)
    out: list[QNote] = []
    for i, n in enumerate(notes):
        b = int(np.floor((q_start[i] + 1e-6) / tpb))
        min_dur = steps.get(b, nat)
        dur = int(max(min_dur, q_end[i] - q_start[i]))
        out.append(QNote(int(q_start[i]), dur, int(n.pitch), int(n.velocity)))

    # onset timing error (not meaningful for swung material, whose notation is straight)
    report.n_events = len(notes)
    if not swing:
        err = np.abs(np.asarray(grid.time_of_tick(q_start)) - np.array([n.start for n in notes])) * 1000.0
        report.mean_abs_error_ms, report.max_abs_error_ms = float(err.mean()), float(err.max())

    out = _dedupe(out)
    out = _fix_same_pitch_overlaps(out)
    if monophonic:
        out = _monophonic_cleanup(out, int(round(params.legato_steps * nat)))
    else:
        out = _align_chord_ends(out, int(round(params.chord_end_tolerance * tpb)))
    return out, report


def _dedupe(notes: list[QNote]) -> list[QNote]:
    best: dict[tuple[int, int], QNote] = {}
    for n in notes:
        k = (n.tick, n.pitch)
        if k not in best or n.dur > best[k].dur:
            best[k] = QNote(n.tick, n.dur, n.pitch, max(n.velocity, best[k].velocity if k in best else 0))
    return sorted(best.values(), key=lambda n: (n.tick, n.pitch))


def _fix_same_pitch_overlaps(notes: list[QNote]) -> list[QNote]:
    by_pitch: dict[int, list[QNote]] = {}
    for n in notes:
        by_pitch.setdefault(n.pitch, []).append(n)
    for seq in by_pitch.values():
        seq.sort(key=lambda n: n.tick)
        for a, b in zip(seq[:-1], seq[1:]):
            if a.end > b.tick:
                a.dur = max(1, b.tick - a.tick)
    return sorted(notes, key=lambda n: (n.tick, n.pitch))


def _monophonic_cleanup(notes: list[QNote], legato_gap: int) -> list[QNote]:
    """One note at a time: overlapping notes are cut, tiny gaps are closed."""
    if not notes:
        return notes
    # keep the highest-velocity note per onset (then the higher pitch)
    by_tick: dict[int, QNote] = {}
    for n in notes:
        cur = by_tick.get(n.tick)
        if cur is None or (n.velocity, n.pitch) > (cur.velocity, cur.pitch):
            by_tick[n.tick] = n
    seq = [by_tick[t] for t in sorted(by_tick)]
    for a, b in zip(seq[:-1], seq[1:]):
        gap = b.tick - a.end
        if gap < 0 or 0 < gap <= legato_gap:
            a.dur = b.tick - a.tick
    return seq


def _align_chord_ends(notes: list[QNote], tolerance: int) -> list[QNote]:
    """Notes struck together whose ends differ slightly get a common (most common) end."""
    groups: dict[int, list[QNote]] = {}
    for n in notes:
        groups.setdefault(n.tick, []).append(n)
    for g in groups.values():
        if len(g) < 2:
            continue
        ends = np.array([n.end for n in g])
        vals, counts = np.unique(ends, return_counts=True)
        common = int(vals[np.argmax(counts)])
        for n in g:
            if abs(n.end - common) <= tolerance:
                n.dur = max(1, common - n.tick)
    return _fix_same_pitch_overlaps(notes)


# ---------------------------------------------------------------------------
# Drums and chords
# ---------------------------------------------------------------------------
def quantize_drums(hits: list[DrumHit], grid: BeatGrid, params: QuantizeParams | None = None,
                   subdivision: str = "binary") -> tuple[list[QDrumHit], QuantizeReport]:
    params = params or QuantizeParams()
    report = QuantizeReport()
    if not hits:
        return [], report
    nat = natural_step(grid, params)
    ticks = np.asarray(grid.tick_of_time(np.array([h.time for h in hits])), dtype=float)
    swing = params.swing == "on" or (params.swing == "auto" and detect_swing(np.unique(np.round(ticks, 1)), grid))
    if swing and not grid.time_signature.is_compound:
        ticks = swing_warp(ticks, grid.ticks_per_beat)
        report.swing = True
        subdivision = "binary"
    steps = choose_beat_steps(np.unique(np.round(ticks, 2)), grid, params, subdivision)
    report.tuplet_beats = len(steps)
    q = np.maximum(0, snap_ticks(ticks, grid, steps, nat))
    if not swing:
        err = np.abs(np.asarray(grid.time_of_tick(q)) - np.array([h.time for h in hits])) * 1000.0
        report.mean_abs_error_ms, report.max_abs_error_ms = float(err.mean()), float(err.max())
    report.n_events = len(hits)
    best: dict[tuple[int, str], QDrumHit] = {}
    for h, t in zip(hits, q):
        k = (int(t), h.instrument)
        if k not in best or h.velocity > best[k].velocity:
            best[k] = QDrumHit(int(t), h.instrument, int(h.velocity))
    return sorted(best.values(), key=lambda h: (h.tick, h.instrument)), report


def quantize_chords(segments: list[ChordSegment], grid: BeatGrid, min_beats: float = 1.0) -> list[QChord]:
    """Snap chord boundaries to beats, merge repeats and absorb too-short segments."""
    tpb = grid.ticks_per_beat
    total = grid.measure_count * grid.ticks_per_bar
    items: list[QChord] = []
    for s in segments:
        a = int(round(float(grid.tick_of_time(s.start)) / tpb) * tpb)
        b = int(round(float(grid.tick_of_time(s.end)) / tpb) * tpb)
        a, b = max(0, a), min(total, b)
        if b <= a:
            continue
        items.append(QChord(a, b - a, s.chord))
    # make contiguous and merge identical neighbours
    merged: list[QChord] = []
    for c in sorted(items, key=lambda c: c.tick):
        if merged:
            prev = merged[-1]
            prev_end = prev.tick + prev.dur
            if c.tick < prev_end:  # overlap after rounding
                c = QChord(prev_end, c.tick + c.dur - prev_end, c.chord)
                if c.dur <= 0:
                    continue
            elif c.tick > prev_end:  # gap -> extend the previous chord
                prev.dur = c.tick - prev.tick
            if c.chord == prev.chord:
                prev.dur = c.tick + c.dur - prev.tick
                continue
        merged.append(QChord(c.tick, c.dur, c.chord))
    # absorb segments shorter than min_beats into the previous one
    min_ticks = int(round(min_beats * tpb))
    out: list[QChord] = []
    for c in merged:
        if out and c.dur < min_ticks:
            out[-1].dur += c.dur
            continue
        if out and c.chord == out[-1].chord:
            out[-1].dur += c.dur
            continue
        out.append(c)
    return out
