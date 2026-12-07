"""Engraving rules: splitting events into notated pieces, ties, tuplets, beams, spelling.

``layout_voice`` turns a voice (non-overlapping events in ticks) into measures
of *pieces*: notes or rests with a single notated value (type + dots, optionally
inside a triplet), tied across bar lines and across metrical boundaries that
should stay visible (beat 3 in 4/4, the beats of compound meters, ...).

Metrical levels of a position inside a measure:
  0 bar line, 1 half bar (bars of 4 or 6 beats), 2 beat, 3 sub-beat
  (8th in simple / compound meters), 4 16th, 5 anything else.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..analysis.grid import TICKS_PER_QUARTER
from ..theory import LETTER_PC, Chord, Key, TimeSignature
from .model import Event

Q = TICKS_PER_QUARTER  # 12
NATURAL_STEP = Q // 4  # 16th = 3 ticks

# undotted note values in ticks
BASE_TYPES = {Q * 8: "breve", Q * 4: "whole", Q * 2: "half", Q: "quarter", Q // 2: "eighth", Q // 4: "16th"}
TYPE_TICKS = {v: k for k, v in BASE_TYPES.items()}
BEAM_COUNT = {"eighth": 1, "16th": 2, "32nd": 3}


def natural_value(dur: int) -> tuple[str, int] | None:
    """Undotted / dotted note value of a duration in ticks, e.g. 18 -> ('quarter', 1)."""
    if dur in BASE_TYPES:
        return BASE_TYPES[dur], 0
    if dur * 2 % 3 == 0 and dur * 2 // 3 in BASE_TYPES and dur * 2 // 3 >= Q // 2:
        return BASE_TYPES[dur * 2 // 3], 1  # dotted (no dotted 16ths: 4.5 ticks is not representable)
    return None


@dataclass
class MeterContext:
    time_signature: TimeSignature
    ticks_per_beat: int
    beats_per_bar: int

    @classmethod
    def of(cls, ts: TimeSignature) -> "MeterContext":
        return cls(ts, int(round(Q * ts.beat_quarters)), ts.beats_per_bar)

    @property
    def bar(self) -> int:
        return self.ticks_per_beat * self.beats_per_bar

    @property
    def compound(self) -> bool:
        return self.time_signature.is_compound

    @property
    def sub_beat(self) -> int:
        tpb = self.ticks_per_beat
        return tpb // 3 if self.compound else max(NATURAL_STEP, tpb // 2)

    @property
    def triplet_unit(self) -> int | None:
        """Tick length of one triplet unit of a beat (simple meters only)."""
        tpb = self.ticks_per_beat
        if self.compound or tpb % 3 or tpb // 3 < 2:
            return None
        return tpb // 3

    @property
    def half_bar(self) -> int | None:
        if self.beats_per_bar >= 4 and self.beats_per_bar % 2 == 0:
            return self.bar // 2
        return None

    @property
    def beam_group(self) -> int:
        """Beam 8ths per beat; per bar in simple x/8 meters (3/8: one group of three)."""
        ts = self.time_signature
        if ts.denominator == 8 and not self.compound:
            return self.bar
        return self.ticks_per_beat

    def level(self, offset: int) -> int:
        if offset % self.bar == 0:
            return 0
        o = offset % self.bar
        if self.half_bar and o == self.half_bar:
            return 1
        if o % self.ticks_per_beat == 0:
            return 2
        if o % self.sub_beat == 0:
            return 3
        if o % NATURAL_STEP == 0:
            return 4
        return 5


@dataclass
class Piece:
    start: int  # absolute tick
    dur: int
    event: Event | None  # None = rest
    type: str | None  # None for a whole-measure rest of a bar that is not 4/4
    dots: int = 0
    tuplet: tuple[int, int] | None = None  # (actual, normal), e.g. (3, 2)
    tuplet_start: bool = False
    tuplet_stop: bool = False
    tie_start: bool = False
    tie_stop: bool = False
    measure_rest: bool = False
    beams: list[tuple[int, str]] = field(default_factory=list)  # (beam number, begin|continue|end|forward hook|backward hook)

    @property
    def is_rest(self) -> bool:
        return self.event is None

    @property
    def end(self) -> int:
        return self.start + self.dur


# ----------------------------------------------------------------------------- tuplet normalisation
def triplet_beats(events: list[Event], ctx: MeterContext) -> set[int]:
    """Beats (absolute beat indices) whose inner boundaries need a triplet grid."""
    tpb = ctx.ticks_per_beat
    out: set[int] = set()
    if ctx.triplet_unit is None:
        return out
    for e in events:
        for t in (e.tick, e.end):
            if t % tpb and (t % tpb) % NATURAL_STEP:
                out.add(t // tpb)
    return out


def normalize_events(events: list[Event], ctx: MeterContext) -> tuple[list[Event], set[int]]:
    """Snap every boundary to a notatable grid.

    Beats with off-grid boundaries become triplet beats (all their inner boundaries
    snapped to thirds of the beat); everything else is snapped to 16ths. Events that
    collapse are dropped and overlaps created by snapping are trimmed.
    """
    tpb = ctx.ticks_per_beat
    trip = triplet_beats(events, ctx)
    unit = ctx.triplet_unit

    def snap(t: int) -> int:
        b, o = divmod(t, tpb)
        if o == 0:
            return t
        step = unit if (b in trip and unit) else NATURAL_STEP
        return b * tpb + min(tpb, int(round(o / step)) * step)

    out: list[Event] = []
    for e in sorted(events, key=lambda e: e.tick):
        a, b = snap(e.tick), snap(e.end)
        if out and a < out[-1].end:
            prev = out[-1]
            prev.dur = a - prev.tick
            if prev.dur <= 0:
                out.pop()
        if b <= a:
            continue
        out.append(Event(a, b - a, e.pitches, e.velocity, e.frets, e.drums, e.slash))
    return out, triplet_beats(out, ctx)


# ----------------------------------------------------------------------------- splitting
def _inner_boundaries(a: int, b: int, ctx: MeterContext) -> list[int]:
    """Candidate split points strictly inside (a, b) on the 16th / triplet grid."""
    pts = set()
    tpb = ctx.ticks_per_beat
    unit = ctx.triplet_unit
    t = (a // NATURAL_STEP + 1) * NATURAL_STEP
    while t < b:
        pts.add(t)
        t += NATURAL_STEP
    if unit:
        t = (a // unit + 1) * unit
        while t < b:
            pts.add(t)
            t += unit
    t = (a // tpb + 1) * tpb
    while t < b:
        pts.add(t)
        t += tpb
    return sorted(pts)


def _strongest(a: int, b: int, ctx: MeterContext) -> int:
    pts = _inner_boundaries(a, b, ctx)
    if not pts:
        raise ValueError(f"cannot split [{a}, {b})")
    return min(pts, key=lambda t: (ctx.level(t), t))


def _crosses_level(a: int, b: int, max_level: int, ctx: MeterContext) -> bool:
    """Does (a, b) contain a boundary of level <= max_level strictly inside?"""
    tpb = ctx.ticks_per_beat
    t = (a // tpb + 1) * tpb
    while t < b:
        if ctx.level(t) <= max_level:
            return True
        t += tpb
    return False


def _within_beat_ok(a: int, d: int, ctx: MeterContext, triplet: bool, rest: bool) -> bool:
    tpb = ctx.ticks_per_beat
    o = a % tpb
    if triplet:
        unit = ctx.triplet_unit
        return d in (unit, 2 * unit) and o % unit == 0 and o + d <= tpb
    val = natural_value(d)
    if val is None:
        return False
    if rest:
        if val[1] and not (ctx.compound and d == tpb):
            return False  # no dotted rests inside a beat (except the whole compound beat)
        if ctx.compound and d == Q:
            return o in (0, tpb // 3)  # quarter rest on the 1st or 2nd 8th of a compound beat
        return o % d == 0 or (ctx.compound and d == tpb)
    if ctx.compound and d == Q and o not in (0, tpb // 3):
        return False
    return True


def piece_ok(a: int, b: int, ctx: MeterContext, trip: set[int], rest: bool) -> bool:
    """May the span [a, b) (inside one measure) be written as a single note/rest value?"""
    tpb = ctx.ticks_per_beat
    d = b - a
    first_beat, last_beat = a // tpb, (b - 1) // tpb
    if first_beat == last_beat:
        return _within_beat_ok(a, d, ctx, first_beat in trip, rest)
    if any(bt in trip for bt in range(first_beat, last_beat + 1)):
        return False
    la = ctx.level(a)
    if rest:
        if la > 1 or ctx.level(b) > 1 and b % ctx.bar:
            return False
        return natural_value(d) is not None and (not natural_value(d)[1] or d % tpb == 0)
    if la > 2:
        # syncopation: an off-beat 8th-position note one beat long (8th-quarter-8th)
        return (not ctx.compound and la == 3 and d == tpb and a % (tpb // 2) == 0
                and not _crosses_level(a, b, 1, ctx))
    if ctx.compound and d % tpb:
        return False
    if _crosses_level(a, b, la - 1, ctx):
        return False
    return natural_value(d) is not None


def split_span(a: int, b: int, ctx: MeterContext, trip: set[int], rest: bool) -> list[tuple[int, int]]:
    if piece_ok(a, b, ctx, trip, rest):
        return [(a, b)]
    m = _strongest(a, b, ctx)
    return split_span(a, m, ctx, trip, rest) + split_span(m, b, ctx, trip, rest)


def _value(a: int, d: int, ctx: MeterContext, trip: set[int]) -> tuple[str, int, tuple[int, int] | None]:
    beat = a // ctx.ticks_per_beat
    if beat in trip and d < ctx.ticks_per_beat:
        unit = ctx.triplet_unit
        normal = natural_value(unit * 3 // 2 * d // unit)
        if normal is None or normal[1]:
            raise ValueError(f"unsupported triplet value {d}")
        return normal[0], 0, (3, 2)
    val = natural_value(d)
    if val is None:
        raise ValueError(f"unsupported duration {d}")
    return val[0], val[1], None


def layout_voice(events: list[Event], ctx: MeterContext, measure_count: int, *,
                 fill_empty: bool = True) -> list[list[Piece]]:
    """Notated pieces per measure (rests included). Events must not overlap.

    ``fill_empty``: write a whole-measure rest in measures without events
    (primary voices); otherwise such measures are left empty (secondary voices).
    """
    events, trip = normalize_events(events, ctx)
    bar = ctx.bar
    measures: list[list[Piece]] = [[] for _ in range(measure_count)]

    def add_span(start: int, end: int, ev: Event | None):
        pieces: list[Piece] = []
        t = start
        while t < end:
            m = t // bar
            m_end = min(end, (m + 1) * bar)
            if m >= measure_count:
                break
            for a, b in split_span(t, m_end, ctx, trip, ev is None):
                typ, dots, tup = _value(a, b - a, ctx, trip)
                pieces.append(Piece(a, b - a, ev, typ, dots, tup))
            t = m_end
        if ev is not None:
            for i, p in enumerate(pieces):
                p.tie_start = i < len(pieces) - 1
                p.tie_stop = i > 0
        for p in pieces:
            measures[p.start // bar].append(p)

    # rests and notes, measure by measure
    by_measure: dict[int, list[Event]] = {}
    for e in events:
        by_measure.setdefault(e.tick // bar, []).append(e)
    t = 0
    for e in events:
        if e.tick >= measure_count * bar:
            break
        if e.tick > t:
            _add_rests(t, e.tick, ctx, measures, measure_count, fill_empty, by_measure, add_span)
        add_span(e.tick, min(e.end, measure_count * bar), e)
        t = max(t, e.end)
    if t < measure_count * bar:
        _add_rests(t, measure_count * bar, ctx, measures, measure_count, fill_empty, by_measure, add_span)

    for m, pieces in enumerate(measures):
        pieces.sort(key=lambda p: p.start)
        _mark_tuplets(pieces, ctx, trip)
        compute_beams(pieces, ctx)
    return measures


def _add_rests(a: int, b: int, ctx: MeterContext, measures, measure_count, fill_empty, by_measure, add_span):
    bar = ctx.bar
    t = a
    while t < b:
        m = t // bar
        m_end = min(b, (m + 1) * bar)
        if m >= measure_count:
            return
        sounding = m in by_measure or any(p.event is not None for p in measures[m])
        if t == m * bar and m_end == (m + 1) * bar and not sounding:
            if fill_empty:
                measures[m].append(Piece(t, bar, None, "whole" if bar == Q * 4 else None, measure_rest=True))
        else:
            add_span(t, m_end, None)
        t = m_end


def _mark_tuplets(pieces: list[Piece], ctx: MeterContext, trip: set[int]) -> None:
    tpb = ctx.ticks_per_beat
    groups: dict[int, list[Piece]] = {}
    for p in pieces:
        if p.tuplet:
            groups.setdefault(p.start // tpb, []).append(p)
    for g in groups.values():
        g[0].tuplet_start = True
        g[-1].tuplet_stop = True


def compute_beams(pieces: list[Piece], ctx: MeterContext) -> None:
    """Beam consecutive 8ths and shorter inside each beam group; rests break beams."""
    group = ctx.beam_group
    runs: list[list[Piece]] = []
    cur: list[Piece] = []
    cur_group = None
    for p in pieces:
        beamable = (not p.is_rest and p.type in BEAM_COUNT and not (p.event is not None and p.event.slash))
        g = p.start // group
        if not beamable or g != cur_group:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
            cur_group = g
        if beamable:
            cur.append(p)
    if len(cur) >= 2:
        runs.append(cur)
    for run in runs:
        n = len(run)
        for i, p in enumerate(run):
            p.beams = [(1, "begin" if i == 0 else "end" if i == n - 1 else "continue")]
        for level in (2, 3):
            i = 0
            while i < n:
                if BEAM_COUNT.get(run[i].type, 0) < level:
                    i += 1
                    continue
                j = i
                while j + 1 < n and BEAM_COUNT.get(run[j + 1].type, 0) >= level:
                    j += 1
                if j > i:
                    for k in range(i, j + 1):
                        run[k].beams.append((level, "begin" if k == i else "end" if k == j else "continue"))
                else:
                    run[i].beams.append((level, "forward hook" if i == 0 else "backward hook"))
                i = j + 1


# ----------------------------------------------------------------------------- spelling
_INTERVAL_LETTERS = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 4, 7: 4, 8: 5, 9: 5, 10: 6, 11: 6}


def _tone_letters(chord: Chord) -> list[tuple[int, int]]:
    """(interval, letter steps above the root) of each chord tone."""
    out = []
    q = chord.quality
    for iv in chord.info.intervals:
        steps = _INTERVAL_LETTERS[iv % 12]
        if iv == 6 and q in ("dim", "hdim7", "dim7"):
            steps = 4  # b5
        elif iv == 8 and q == "aug":
            steps = 4  # #5
        elif iv == 9 and q == "dim7":
            steps = 6  # bb7
        out.append((iv % 12, steps))
    return out


def chord_root_spelling(chord: Chord, key: Key) -> tuple[str, int]:
    """Root letter/alter giving the chord tones the fewest accidentals (C#dim, not Dbdim, in C)."""
    letter, alter = key.spell(chord.root)
    cands = [(letter, alter)]
    if alter:
        other = "CDEFGAB"[("CDEFGAB".index(letter) + (1 if alter > 0 else -1)) % 7]
        alt2 = ((chord.root - LETTER_PC[other] + 6) % 12) - 6
        if abs(alt2) <= 1:
            cands.append((other, alt2))

    def cost(c):
        total = abs(c[1])
        for iv, steps in _tone_letters(chord):
            lt = "CDEFGAB"[("CDEFGAB".index(c[0]) + steps) % 7]
            a = ((chord.root + iv - LETTER_PC[lt] + 6) % 12) - 6
            total += abs(a) + (5 if abs(a) > 1 else 0)
        return total

    return min(cands, key=cost)


def spell_pitch(midi: int, key: Key, chord: Chord | None = None) -> tuple[str, int, int]:
    """(step, alter, octave): chord tones are spelled from the chord root, others from the key."""
    pc = midi % 12
    letter = alter = None
    if chord is not None and pc in chord.pitch_classes:
        r_letter, r_alter = chord_root_spelling(chord, key)
        interval = (pc - chord.root) % 12
        steps = dict(_tone_letters(chord)).get(interval, _INTERVAL_LETTERS[interval])
        cand = "CDEFGAB"[("CDEFGAB".index(r_letter) + steps) % 7]
        alt = ((pc - LETTER_PC[cand] + 6) % 12) - 6
        if abs(alt) <= 1:
            letter, alter = cand, alt
    if letter is None:
        letter, alter = key.spell(pc)
    octave = (midi - alter - LETTER_PC[letter]) // 12 - 1
    return letter, alter, octave


def key_signature_alters(fifths: int) -> dict[str, int]:
    """Letters altered by a key signature, e.g. 2 -> {'F': 1, 'C': 1}."""
    order = "FCGDAEB" if fifths >= 0 else "BEADGCF"
    return {letter: (1 if fifths > 0 else -1) for letter in order[:abs(fifths)]}


class AccidentalState:
    """Tracks the alterations in force within a measure (per staff) to decide printed accidentals."""

    def __init__(self, key: Key):
        self.key = key
        self.reset()

    def reset(self) -> None:
        self.signature = key_signature_alters(self.key.fifths)
        self.current: dict[tuple[str, int], int] = {}

    def accidental(self, step: str, alter: int, octave: int, tied: bool = False) -> str | None:
        k = (step, octave)
        in_force = self.current.get(k, self.signature.get(step, 0))
        if tied:
            self.current[k] = alter
            return None
        self.current[k] = alter
        if alter == in_force:
            return None
        return {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}[alter]
