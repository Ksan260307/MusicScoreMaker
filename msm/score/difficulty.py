"""Difficulty levels: 5 = as played (transcription), 1 = easiest.

=====  ===========================  =====================================  ===============================
level  melody / bass                harmony (accompaniment)                drums
=====  ===========================  =====================================  ===============================
5      as transcribed               as transcribed                         as transcribed
4      no tuplets, >= 16ths         <= 5 notes per chord                   no ghost notes
3      8th-note rhythm              8th-note rhythm, <= 4 notes            + hi-hat in 8ths
2      one note per beat            block chords per half bar (chart)      + quarter hats, no toms, crash on 1
1      one note per half bar;       one block chord per chord change       basic beat
       bass plays chord roots
=====  ===========================  =====================================  ===============================

Chord symbols: 5/4 as recognised, 3 sevenths at most, 2/1 triads (no slash chords),
and at level 1 at most one change per half bar.
"""

from __future__ import annotations

from ..model import QChord, QDrumHit, QNote
from ..theory import Chord
from .notation import NATURAL_STEP, MeterContext

GHOST_VELOCITY = 50


def line_grid(level: int, ctx: MeterContext) -> int:
    if level >= 4:
        return NATURAL_STEP
    if level == 3:
        return max(NATURAL_STEP, ctx.sub_beat if ctx.compound else ctx.ticks_per_beat // 2)
    if level == 2:
        return ctx.ticks_per_beat
    if ctx.beats_per_bar >= 4 and ctx.beats_per_bar % 2 == 0:
        return ctx.bar // 2
    return ctx.bar


def reduce_line(notes: list[QNote], grid: int) -> list[QNote]:
    """Monophonic reduction onto a grid: each slot takes the note sounding longest in it."""
    if not notes:
        return []
    notes = sorted(notes, key=lambda n: n.tick)
    end = max(n.end for n in notes)
    n_slots = (end + grid - 1) // grid
    chosen: list[int | None] = [None] * n_slots
    j0 = 0
    for k in range(n_slots):
        a, b = k * grid, (k + 1) * grid
        while j0 < len(notes) and notes[j0].end <= a:
            j0 += 1
        best, best_key = None, None
        j = j0
        while j < len(notes) and notes[j].tick < b:
            n = notes[j]
            ov = min(n.end, b) - max(n.tick, a)
            if ov > 0:
                key = (ov, n.tick >= a, n.velocity, n.pitch)
                if best_key is None or key > best_key:
                    best, best_key = j, key
            j += 1
        if best is not None and best_key[0] * 4 >= grid:
            chosen[k] = best
    out: list[QNote] = []
    k = 0
    while k < n_slots:
        idx = chosen[k]
        if idx is None:
            k += 1
            continue
        m = k
        while m + 1 < n_slots and chosen[m + 1] == idx:
            m += 1
        src = notes[idx]
        out.append(QNote(k * grid, (m - k + 1) * grid, src.pitch, src.velocity))
        k = m + 1
    return out


def remove_tuplets(notes: list[QNote]) -> list[QNote]:
    """Re-snap onsets/ends to 16ths and drop what becomes shorter than a 16th."""
    out: dict[tuple[int, int], QNote] = {}
    for n in notes:
        a = int(round(n.tick / NATURAL_STEP)) * NATURAL_STEP
        b = int(round(n.end / NATURAL_STEP)) * NATURAL_STEP
        if b - a < NATURAL_STEP:
            if n.dur < NATURAL_STEP:
                continue
            b = a + NATURAL_STEP
        k = (a, n.pitch)
        if k not in out or b - a > out[k].dur:
            out[k] = QNote(a, b - a, n.pitch, n.velocity)
    return sorted(out.values(), key=lambda n: (n.tick, n.pitch))


def _monophonic(notes: list[QNote]) -> list[QNote]:
    seq = sorted(notes, key=lambda n: (n.tick, -n.pitch))
    out: list[QNote] = []
    for n in seq:
        if out and out[-1].tick == n.tick:
            continue
        if out and out[-1].end > n.tick:
            out[-1] = QNote(out[-1].tick, n.tick - out[-1].tick, out[-1].pitch, out[-1].velocity)
        out.append(QNote(n.tick, n.dur, n.pitch, n.velocity))
    return out


def simplify_line(notes: list[QNote], level: int, ctx: MeterContext) -> list[QNote]:
    """Melody / bass lines (monophonic)."""
    if level >= 5 or not notes:
        return _monophonic(notes)
    notes = remove_tuplets(notes)
    if level == 4:
        return _monophonic(notes)
    return reduce_line(_monophonic(notes), line_grid(level, ctx))


def chord_root_line(chart: list[QChord], ctx: MeterContext, center: float, lo: int, hi: int,
                    split_bars: bool = True) -> list[QNote]:
    """Bass line of chord roots (slash bass when given), one note per chord and bar."""
    out: list[QNote] = []
    for c in chart:
        if c.chord is None:
            continue
        pc = c.chord.bass if c.chord.bass is not None else c.chord.root
        pitch = _nearest_octave(pc, center, lo, hi)
        t, end = c.tick, c.tick + c.dur
        while t < end:
            nxt = min(end, (t // ctx.bar + 1) * ctx.bar) if split_bars else end
            out.append(QNote(t, nxt - t, pitch, 80))
            t = nxt
    return out


def _nearest_octave(pc: int, center: float, lo: int, hi: int) -> int:
    cands = [p for p in range(lo, hi + 1) if p % 12 == pc % 12]
    if not cands:
        cands = [p for p in range(0, 128) if p % 12 == pc % 12]
    return min(cands, key=lambda p: (abs(p - center), p))


def limit_polyphony(notes: list[QNote], max_notes: int) -> list[QNote]:
    """Keep at most ``max_notes`` per onset: top and bottom first, then the loudest inner notes."""
    groups: dict[int, list[QNote]] = {}
    for n in notes:
        groups.setdefault(n.tick, []).append(n)
    out: list[QNote] = []
    for t, g in groups.items():
        g = sorted(g, key=lambda n: n.pitch)
        if len(g) > max_notes:
            inner = sorted(g[1:-1], key=lambda n: (-n.velocity, -n.pitch))[:max(0, max_notes - 2)]
            g = sorted([g[0], g[-1]] + inner, key=lambda n: n.pitch)
        out.extend(g)
    return sorted(out, key=lambda n: (n.tick, n.pitch))


def snap_poly(notes: list[QNote], grid: int) -> list[QNote]:
    out: dict[tuple[int, int], QNote] = {}
    for n in notes:
        a = int(round(n.tick / grid)) * grid
        b = max(a + grid, int(round(n.end / grid)) * grid)
        k = (a, n.pitch)
        if k not in out or b - a > out[k].dur:
            out[k] = QNote(a, b - a, n.pitch, max(n.velocity, out[k].velocity if k in out else 0))
    # same pitch must not overlap
    res = sorted(out.values(), key=lambda n: (n.pitch, n.tick))
    for a, b in zip(res[:-1], res[1:]):
        if a.pitch == b.pitch and a.end > b.tick:
            a.dur = b.tick - a.tick
    return sorted(res, key=lambda n: (n.tick, n.pitch))


def simplify_harmony(notes: list[QNote], level: int, ctx: MeterContext) -> list[QNote]:
    """Levels 5..3 of an accompaniment transcription (2 and 1 are built from the chord chart)."""
    if level >= 5:
        return list(notes)
    if level == 4:
        return limit_polyphony(remove_tuplets(notes), 5)
    return limit_polyphony(snap_poly(remove_tuplets(notes), line_grid(3, ctx)), 4)


def harmony_rhythm(chart: list[QChord], level: int, ctx: MeterContext) -> list[tuple[int, int, Chord]]:
    """(tick, dur, chord) block-chord slots: level 2 restrikes every half bar, level 1 once per bar."""
    unit = ctx.bar if level <= 1 else (ctx.bar // 2 if ctx.beats_per_bar % 2 == 0 else ctx.bar)
    out = []
    for c in chart:
        if c.chord is None:
            continue
        t, end = c.tick, c.tick + c.dur
        while t < end:
            nxt = min(end, (t // unit + 1) * unit)
            out.append((t, nxt - t, c.chord))
            t = nxt
    return out


# ----------------------------------------------------------------------------- drums
def simplify_drums(hits: list[QDrumHit], level: int, ctx: MeterContext) -> list[QDrumHit]:
    if level >= 5 or not hits:
        return list(hits)
    tpb, eighth = ctx.ticks_per_beat, (ctx.sub_beat if ctx.compound else ctx.ticks_per_beat // 2)
    out = [h for h in hits if not (h.instrument == "snare" and h.velocity < GHOST_VELOCITY)]
    out = [QDrumHit(int(round(h.tick / NATURAL_STEP)) * NATURAL_STEP, h.instrument, h.velocity) for h in out]
    if level <= 3:
        out = [h for h in out if h.instrument not in ("hihat", "hihat_open", "ride") or h.tick % eighth == 0]
    if level <= 2:
        conv = {"tom_low": None, "tom_mid": None, "tom_high": None, "hihat_open": "hihat"}
        res = []
        for h in out:
            inst = conv.get(h.instrument, h.instrument)
            if inst is None:
                continue
            if inst in ("hihat", "ride") and h.tick % tpb:
                continue
            if inst == "crash" and h.tick % ctx.bar:
                inst = "hihat" if h.tick % tpb == 0 else None
                if inst is None:
                    continue
            if inst in ("kick", "snare") and h.tick % eighth:
                continue
            res.append(QDrumHit(h.tick, inst, h.velocity))
        out = res
    if level <= 1:
        out = basic_beat(hits, ctx)  # every bar that has drums at all gets the basic beat
    best: dict[tuple[int, str], QDrumHit] = {}
    for h in out:
        k = (h.tick, h.instrument)
        if k not in best or h.velocity > best[k].velocity:
            best[k] = h
    # a closed and an open hi-hat at once: keep the open one
    for (t, inst) in list(best):
        if inst == "hihat" and (t, "hihat_open") in best:
            del best[(t, inst)]
    return sorted(best.values(), key=lambda h: (h.tick, h.instrument))


def basic_beat(hits: list[QDrumHit], ctx: MeterContext) -> list[QDrumHit]:
    """A plain beat in every bar that has drums: kick on 1 (and 3), snare on the backbeats, hats on beats."""
    bars = sorted({h.tick // ctx.bar for h in hits})
    tpb, n = ctx.ticks_per_beat, ctx.beats_per_bar
    cymbal = "ride" if sum(h.instrument == "ride" for h in hits) > sum(h.instrument == "hihat" for h in hits) else "hihat"
    out = []
    for b in bars:
        start = b * ctx.bar
        for beat in range(n):
            t = start + beat * tpb
            out.append(QDrumHit(t, cymbal, 80))
            if n == 4:
                inst = "kick" if beat in (0, 2) else "snare"
            elif n == 3:
                inst = "kick" if beat == 0 else "snare"
            elif n == 2:
                inst = "kick" if beat == 0 else "snare"
            else:
                inst = "kick" if beat % 2 == 0 else "snare"
            out.append(QDrumHit(t, inst, 90))
        if any(h.instrument == "crash" and h.tick == start for h in hits):
            out = [h for h in out if not (h.tick == start and h.instrument == cymbal)]
            out.append(QDrumHit(start, "crash", 100))
    return out


# ----------------------------------------------------------------------------- chord symbols
def simplify_chart(chart: list[QChord], level: int, ctx: MeterContext) -> list[QChord]:
    if level >= 4:
        return [QChord(c.tick, c.dur, c.chord) for c in chart]
    mode = "seventh" if level == 3 else "triad"
    out: list[QChord] = []
    for c in chart:
        ch = None if c.chord is None else c.chord.simplify(mode)
        if out and out[-1].chord == ch and out[-1].tick + out[-1].dur == c.tick:
            out[-1].dur += c.dur
        else:
            out.append(QChord(c.tick, c.dur, ch))
    if level <= 1:
        out = _one_per_half_bar(out, ctx)
    return out


def _one_per_half_bar(chart: list[QChord], ctx: MeterContext) -> list[QChord]:
    unit = ctx.bar // 2 if ctx.beats_per_bar % 2 == 0 else ctx.bar
    if not chart:
        return []
    end = max(c.tick + c.dur for c in chart)
    start = min(c.tick for c in chart)
    out: list[QChord] = []
    t = (start // unit) * unit
    while t < end:
        a, b = t, t + unit
        best, best_ov = None, 0
        for c in chart:
            ov = min(b, c.tick + c.dur) - max(a, c.tick)
            if ov > best_ov:
                best, best_ov = c, ov
        if best is not None:
            a2 = max(a, start)
            if out and out[-1].chord == best.chord and out[-1].tick + out[-1].dur == a2:
                out[-1].dur += min(b, end) - a2
            else:
                out.append(QChord(a2, min(b, end) - a2, best.chord))
        t = b
    return out
