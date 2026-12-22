"""Solo (fingerstyle) guitar: melody, bass and chord tones arranged for one guitar.

The melody stays on top (voice 1, stems up). Under it a bass line (voice 2,
stems down) — the analysed bass track, or the roots of the chord progression —
is filled out with chord tones, more of them at higher difficulty levels:

======  ==========================================  ===========================
level   bass                                        chord tones
======  ==========================================  ===========================
1       the root once per chord and bar             —
2       roots every half bar                        —
3       roots on every beat (or the bass track)     one at every chord change
4       alternating root / fifth (or the bass)      one on the strong beats
5       alternating bass (or the bass as played)    two on every bass note
======  ==========================================  ===========================

The melody is moved by octaves into the register the level is comfortable in
(the part's octave setting shifts it further). Fingering is chosen for the
whole texture at once: every onset is fretted together with the notes still
ringing from earlier onsets (Viterbi, with the constraint that a ringing note
keeps its string and fret). Ringing notes that cannot be held are released
early; notes that cannot be played at all are dropped — chord tones first, then
the bass, the melody last.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from ..model import QChord, QNote
from ..theory import Chord
from .difficulty import simplify_line
from .fretboard import Fingering, FingeringParams, Fretboard, _candidates
from .model import Event
from .notation import NATURAL_STEP, MeterContext

MELODY_RANGE = {1: (55, 72), 2: (55, 74), 3: (55, 76), 4: (55, 79), 5: (55, 86)}  # sounding pitches
BASS_SPAN = 15  # the bass stays within the lowest 15 semitones (strings 6-4 in standard tuning)
FILL_TOP = 64  # chord tones stay below E4 while the melody rests
FILL_MIN_ABOVE_BASS = 3
FILLS = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2}
BASS_LINE_LEVEL = {3: 2, 4: 3}  # simplification of an analysed bass line (5: as played)
INCONSISTENT = 25.0  # Viterbi penalty when a ringing note would have to change string or fret
# what gives way first when an onset cannot be fingered: (role, struck at this onset)
VICTIM_ORDER = {("fill", False): 0, ("fill", True): 1, ("bass", False): 2, ("melody", False): 3,
                ("bass", True): 4, ("melody", True): 5}
ROLE_RANK = {"fill": 0, "bass": 1, "melody": 2}


@dataclass(eq=False)
class SoloNote:
    tick: int
    dur: int
    pitch: int
    velocity: int
    role: str  # melody | bass | fill
    fret: tuple[int, int] | None = None  # (string, fret) once fingered

    @property
    def end(self) -> int:
        return self.tick + self.dur


@dataclass
class SoloArrangement:
    melody: list[Event]  # voice 1 (single notes)
    accompaniment: list[Event]  # voice 2: bass with its chord tones
    tab: list[Event]  # every onset as one chord, for the TAB staff
    dropped: int = 0  # notes that could not be played
    released: int = 0  # ringing notes cut short to free a string or the hand
    melody_shift: int = 0  # octave shift applied to the melody (semitones)
    bass_source: str = "none"  # track | chords | none


# ----------------------------------------------------------------------------- lines
def _top_line(notes: list[QNote]) -> list[QNote]:
    best: dict[int, QNote] = {}
    for n in notes:
        if n.tick not in best or n.pitch > best[n.tick].pitch:
            best[n.tick] = n
    return [best[t] for t in sorted(best)]


def _bottom_line(notes: list[QNote]) -> list[QNote]:
    best: dict[int, QNote] = {}
    for n in notes:
        if n.tick not in best or n.pitch < best[n.tick].pitch:
            best[n.tick] = n
    return [best[t] for t in sorted(best)]


def _no_overlap(notes: list[QNote]) -> list[QNote]:
    out: list[QNote] = []
    for i, n in enumerate(notes):
        dur = n.dur if i + 1 == len(notes) else min(n.dur, notes[i + 1].tick - n.tick)
        if dur > 0:
            out.append(QNote(n.tick, dur, n.pitch, n.velocity))
    return out


def melody_register(level: int, board: Fretboard) -> tuple[int, int]:
    """Sounding range of the melody: above the bass strings, within reach for the level."""
    lo, hi = MELODY_RANGE[max(1, min(5, level))]
    lo = max(lo, board.lowest + 12)
    return lo, max(lo + 12, min(hi, board.highest))


def melody_shift(pitches: list[int], level: int, board: Fretboard) -> int:
    """Octave shift (semitones) that puts a melody in the solo-guitar register for the level."""
    if not pitches:
        return 0
    lo, hi = melody_register(level, board)
    med = sorted(pitches)[len(pitches) // 2]

    def cost(k: int) -> tuple[int, float]:
        s = 12 * k
        outside = sum(max(0, lo - (p + s)) + max(0, (p + s) - hi) for p in pitches)
        return outside, abs(med + s - (lo + hi) / 2)

    return 12 * min(range(-4, 5), key=cost)


def _into(pitch: int, lo: int, hi: int) -> int:
    """Fold a pitch by octaves into [lo, hi] (a range of at least an octave)."""
    while pitch < lo:
        pitch += 12
    while pitch > hi:
        pitch -= 12
    return pitch


def _root_pc(chord: Chord) -> int:
    return chord.bass if chord.bass is not None else chord.root


def _alternate_pc(chord: Chord) -> int:
    pcs = chord.pitch_classes
    for iv in (7, 6, 8):
        if (chord.root + iv) % 12 in pcs:
            return (chord.root + iv) % 12
    return pcs[1] if len(pcs) > 1 else chord.root


def _low(pc: int, lowest: int) -> int:
    return lowest + (pc - lowest) % 12


def _near(pc: int, center: int, lowest: int) -> int:
    cands = [p for p in range(lowest, lowest + BASS_SPAN + 1) if p % 12 == pc % 12 and p != center]
    return min(cands, key=lambda p: (abs(p - center), p)) if cands else center


def pattern_bass(chart: list[QChord], level: int, meter: MeterContext, lowest: int) -> list[QNote]:
    """Bass from the chord progression: roots, and an alternating bass at levels 4-5."""
    if level <= 1:
        unit = meter.bar
    elif level == 2:
        unit = meter.half_bar or meter.bar
    else:
        unit = meter.ticks_per_beat
    out: list[QNote] = []
    for c in chart:
        if c.chord is None:
            continue
        root = _low(_root_pc(c.chord), lowest)
        alt = _near(_alternate_pc(c.chord), root, lowest)
        t, end = c.tick, c.tick + c.dur
        while t < end:
            nxt = min(end, (t // unit + 1) * unit)
            beat = (t % meter.bar) // unit
            pitch = alt if level >= 4 and beat % 2 == 1 else root
            out.append(QNote(t, nxt - t, pitch, 78 if t % meter.bar == 0 else 70))
            t = nxt
    return out


def track_bass(notes: list[QNote], level: int, meter: MeterContext, lowest: int) -> list[QNote]:
    """An analysed bass line, simplified for the level and folded into the guitar's bass strings."""
    line = simplify_line(_bottom_line(notes), BASS_LINE_LEVEL.get(level, 5), meter)
    hi = lowest + BASS_SPAN
    out = []
    for n in _no_overlap(sorted(line, key=lambda x: x.tick)):
        p = n.pitch
        while p < lowest:
            p += 12
        while p > hi:
            p -= 12
        out.append(QNote(n.tick, n.dur, p, min(n.velocity, 90)))
    return out


def share_grid(melody: list[SoloNote], line: list[QNote], meter: MeterContext) -> list[QNote]:
    """Put ``line`` on the melody's grid (16ths or triplets) in every beat where the melody moves.

    One staff shows both voices and the TAB merges them, so a beat may not mix triplets with 16ths:
    notes released early end where another voice strikes, and the TAB has one voice.
    """
    tpb, unit = meter.ticks_per_beat, meter.triplet_unit
    if unit is None:  # compound meters have no triplet grid
        return line

    def grids(ticks) -> dict[int, bool]:  # beat -> triplet grid?
        out: dict[int, bool] = {}
        for t in ticks:
            b, o = divmod(t, tpb)
            if o:
                out[b] = out.get(b, False) or bool(o % NATURAL_STEP)
        return out

    lead = grids(t for m in melody for t in (m.tick, m.end))
    own = grids(t for n in line for t in (n.tick, n.end))

    def snap(t: int) -> int:
        b, o = divmod(t, tpb)
        if not o:
            return t
        step = unit if lead.get(b, own.get(b, False)) else NATURAL_STEP
        return b * tpb + min(tpb, int(o / step + 0.5) * step)

    out: list[QNote] = []
    for n in sorted(line, key=lambda x: x.tick):
        a, e = snap(n.tick), snap(n.end)
        if out and a < out[-1].end:
            prev = out.pop()
            if a > prev.tick:
                out.append(QNote(prev.tick, a - prev.tick, prev.pitch, prev.velocity))
        if e > a:
            out.append(QNote(a, e - a, n.pitch, n.velocity))
    return out


def _chord_at(chart: list[QChord], starts: list[int], t: int) -> QChord | None:
    i = bisect.bisect_right(starts, t) - 1
    if i >= 0 and chart[i].tick <= t < chart[i].tick + chart[i].dur:
        return chart[i]
    return None


def _fill_pcs(chord: Chord, avoid: set[int]) -> list[int]:
    """Chord tones by usefulness as an inner voice: third, seventh/sixth, added notes, fifth, root."""
    rank = {3: 0, 4: 0, 10: 1, 11: 1, 9: 1, 2: 2, 5: 2, 1: 2, 7: 3, 6: 3, 8: 3, 0: 4}
    pcs = [pc for pc in dict.fromkeys(chord.pitch_classes) if pc not in avoid]
    return sorted(pcs, key=lambda pc: rank.get((pc - chord.root) % 12, 5))


# ----------------------------------------------------------------------------- arrangement
def arrange_solo(melody: list[QNote], bass: list[QNote] | None, chart: list[QChord], meter: MeterContext,
                 level: int, board: Fretboard, octave: int = 0, params: FingeringParams | None = None
                 ) -> SoloArrangement:
    """``melody`` / ``bass``: sounding notes (the bass track is optional; the chart supplies roots).

    ``level`` (1-5) sets the density of the texture, ``params`` the fingering limits
    (default: those of ``level``); ``octave`` shifts the melody after automatic placement.
    """
    level = max(1, min(5, int(level)))
    params = params or FingeringParams.for_difficulty(level)
    lowest = board.lowest

    line = _no_overlap(simplify_line(_top_line(melody), level, meter))
    shift = melody_shift([n.pitch for n in line], level, board) + octave
    lo, hi = melody_register(level, board)
    lo, hi = lo + min(0, octave), hi + max(0, octave)  # the octave setting may leave the register
    mel = [SoloNote(n.tick, n.dur, board.fold(_into(n.pitch + shift, lo, hi)), n.velocity, "melody") for n in line]

    chart = [c for c in chart if c.chord is not None]
    if bass and level >= 3:
        bass_notes, source = track_bass(bass, level, meter, lowest), "track"
    elif chart:
        bass_notes, source = pattern_bass(chart, level, meter, lowest), "chords"
    elif bass:
        bass_notes, source = track_bass(bass, 3, meter, lowest), "track"
    else:
        bass_notes, source = [], "none"

    bass_notes = share_grid(mel, bass_notes, meter)
    starts = [m.tick for m in mel]
    dropped = 0

    def melody_during(t0: int, t1: int) -> list[SoloNote]:
        i = max(0, bisect.bisect_right(starts, t0) - 1)
        out = []
        while i < len(mel) and mel[i].tick < t1:
            if mel[i].end > t0:
                out.append(mel[i])
            i += 1
        return out

    low: list[SoloNote] = []
    for b in bass_notes:
        over = melody_during(b.tick, b.tick + b.dur)
        ceiling = min((m.pitch for m in over), default=128) - 1
        pitch = b.pitch
        if pitch > ceiling and pitch - 12 >= lowest:
            pitch -= 12
        if pitch > ceiling:
            dropped += 1
            continue
        low.append(SoloNote(b.tick, b.dur, pitch, b.velocity, "bass"))

    fills = FILLS[level]
    chord_starts = {c.tick for c in chart}
    cstarts = [c.tick for c in chart]
    fill_notes: list[SoloNote] = []
    if fills and chart:
        strong = meter.half_bar or meter.bar
        for b in low:
            if level == 3 and b.tick not in chord_starts:
                continue
            if level == 4 and b.tick not in chord_starts and b.tick % strong:
                continue
            qc = _chord_at(chart, cstarts, b.tick)
            if qc is None:
                continue
            over = melody_during(b.tick, b.tick + b.dur)
            top = min((m.pitch for m in over), default=FILL_TOP + 1) - 1
            bottom = max(b.pitch + FILL_MIN_ABOVE_BASS, lowest + 10)
            avoid = {m.pitch % 12 for m in over} | {b.pitch % 12}
            used: set[int] = set()
            for pc in _fill_pcs(qc.chord, avoid)[:fills]:
                cands = [p for p in range(bottom, top + 1) if p % 12 == pc and p not in used]
                if cands:
                    used.add(max(cands))
            for p in sorted(used):
                fill_notes.append(SoloNote(b.tick, b.dur, p, max(40, b.velocity - 15), "fill"))

    notes = mel + low + fill_notes
    d, released = fret_texture(notes, board, params)
    dropped += d
    return _events(notes, dropped, released, shift, source)


# ----------------------------------------------------------------------------- fingering
def fret_texture(notes: list[SoloNote], board: Fretboard, params: FingeringParams) -> tuple[int, int]:
    """Finger every note in place (``fret`` / ``dur`` are updated; dropped notes get ``dur`` 0).

    Returns (dropped melody and bass notes, released notes). Chord tones are optional and
    leave silently when they do not fit.
    """
    for n in notes:
        n.pitch = board.fold(n.pitch)
    melody = [n for n in notes if n.role == "melody"]
    by_tick: dict[int, list[SoloNote]] = {}
    for n in notes:
        by_tick.setdefault(n.tick, []).append(n)
    dropped = released = 0
    alive: list[SoloNote] = []
    slots: list[tuple[int, list[SoloNote], list[tuple[float, Fingering]]]] = []
    for t in sorted(by_tick):
        struck: dict[int, SoloNote] = {}
        for n in sorted(by_tick[t], key=lambda x: -ROLE_RANK[x.role]):
            if n.pitch in struck:  # the same pitch twice: keep the more important role
                n.dur = 0
            else:
                struck[n.pitch] = n
        alive = [n for n in alive if n.end > t and n.dur > 0]
        held = []
        for n in alive:
            if n.pitch in struck:
                n.dur = t - n.tick  # struck again
            else:
                held.append(n)
        members = list(struck.values()) + held
        cands: list[tuple[float, Fingering]] = []
        while members:
            if len(members) <= board.n_strings:
                cands = _candidates(tuple(sorted(n.pitch for n in members)), board, params)
                if cands:
                    break
            victim = min(members, key=lambda n: (VICTIM_ORDER[(n.role, n.tick == t)], n.pitch))
            if victim.role == "bass" and victim.tick == t and victim.pitch < board.lowest + 12:
                above = victim.pitch + 12  # up the neck the bass may fit an octave higher
                tops = [m.pitch for m in melody if m.dur > 0 and m.tick < victim.end and victim.tick < m.end]
                if above < min(tops, default=FILL_TOP + 1) and above not in struck and                         all(n.pitch != above for n in members):
                    struck.pop(victim.pitch, None)
                    victim.pitch = above
                    struck[above] = victim
                    continue
            members.remove(victim)
            if victim.tick == t:
                victim.dur = 0
                if victim.role != "fill":  # chord tones are optional: not counted
                    dropped += 1
            else:
                victim.dur = t - victim.tick
                released += 1
        alive = [n for n in alive if n.end > t] + [n for n in struck.values() if n.dur > 0]
        if members:
            slots.append((t, sorted(members, key=lambda n: n.pitch), cands))
    if not slots:
        return dropped, released

    choice = _viterbi(slots, params)
    for (t, members, _), fing in zip(slots, choice):
        for n, sf in zip(members, fing):
            if n.tick == t:
                n.fret = sf
            elif n.end > t and n.fret != sf:  # cannot keep ringing on its string and fret
                n.dur = t - n.tick
                released += 1
    return dropped, released


def _states(cands: list[tuple[float, Fingering]], prev_positions: list[int | None], p: FingeringParams
            ) -> list[tuple[float, Fingering, int | None]]:
    out: list[tuple[float, Fingering, int | None]] = []
    for c, fing in cands:
        fretted = [f for _, f in fing if f > 0]
        if not fretted:  # open strings: the hand stays where it was
            out.extend((c, fing, q) for q in prev_positions)
            continue
        lo, hi = min(fretted), max(fretted)
        for pos in range(max(1, hi - 3), lo + 1) or [lo]:
            out.append((c + p.position_weight * pos, fing, pos))
        if hi - 3 > lo:
            out.append((c + p.position_weight * lo + 0.5, fing, lo))  # stretch
    return out


def _viterbi(slots: list[tuple[int, list[SoloNote], list[tuple[float, Fingering]]]], p: FingeringParams
             ) -> list[Fingering]:
    st = [_states(slots[0][2], [None], p)]
    costs = [[s[0] for s in st[0]]]
    back: list[list[int]] = [[-1] * len(st[0])]
    for i in range(1, len(slots)):
        t, members, cands = slots[i]
        prev_members = slots[i - 1][1]
        index = {id(n): k for k, n in enumerate(prev_members)}
        ringing = [(index[id(n)], k) for k, n in enumerate(members) if n.tick < t and id(n) in index]
        st.append(_states(cands, sorted({s[2] for s in st[i - 1]}, key=lambda q: -1 if q is None else q), p))
        gap = t - max((n.end for n in prev_members), default=t)
        scale = 0.5 if gap >= 12 else 1.0
        row, brow = [], []
        for c, fing, pos in st[i]:
            best, arg = float("inf"), 0
            for j, (_, pf, ppos) in enumerate(st[i - 1]):
                move = 0.0 if pos is None or ppos is None else abs(pos - ppos)
                cost = costs[i - 1][j]
                if move:
                    cost += scale * (p.shift_cost + p.move_weight * move + (1.0 if move > 4 else 0.0))
                if any(pf[a] != fing[b] for a, b in ringing):
                    cost += INCONSISTENT
                if len(fing) == 1 and len(pf) == 1:
                    cost += p.string_weight * abs(fing[0][0] - pf[0][0])
                if cost < best:
                    best, arg = cost, j
            row.append(best + c)
            brow.append(arg)
        costs.append(row)
        back.append(brow)
    k = min(range(len(costs[-1])), key=lambda j: costs[-1][j])
    out: list[Fingering] = [()] * len(slots)
    for i in range(len(slots) - 1, -1, -1):
        out[i] = st[i][k][1]
        k = back[i][k]
    return out


# ----------------------------------------------------------------------------- events
def _events(notes: list[SoloNote], dropped: int, released: int, shift: int, source: str) -> SoloArrangement:
    kept = [n for n in notes if n.dur > 0 and n.fret is not None]
    melody = [Event(n.tick, n.dur, (n.pitch,), n.velocity, (n.fret,))
              for n in sorted((n for n in kept if n.role == "melody"), key=lambda n: n.tick)]
    groups: dict[int, list[SoloNote]] = {}
    for n in kept:
        if n.role != "melody":
            groups.setdefault(n.tick, []).append(n)
    acc = []
    for t in sorted(groups):
        g = sorted(groups[t], key=lambda n: n.pitch)
        acc.append(Event(t, min(n.dur for n in g), tuple(n.pitch for n in g), max(n.velocity for n in g),
                         tuple(n.fret for n in g)))
    acc = _clip(acc)
    onsets: dict[int, list[SoloNote]] = {}
    for n in kept:
        onsets.setdefault(n.tick, []).append(n)
    ticks = sorted(onsets)
    tab = []
    for i, t in enumerate(ticks):
        g = sorted(onsets[t], key=lambda n: n.pitch)
        end = max(n.end for n in g)
        if i + 1 < len(ticks):
            end = min(end, ticks[i + 1])
        tab.append(Event(t, end - t, tuple(n.pitch for n in g), max(n.velocity for n in g), tuple(n.fret for n in g)))
    return SoloArrangement(melody, acc, tab, dropped, released, shift, source)


def _clip(events: list[Event]) -> list[Event]:
    out = []
    for i, e in enumerate(events):
        if i + 1 < len(events) and e.end > events[i + 1].tick:
            e = Event(e.tick, events[i + 1].tick - e.tick, e.pitches, e.velocity, e.frets)
        if e.dur > 0:
            out.append(e)
    return out
