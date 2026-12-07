"""Fretted instruments: TAB fingering, chord diagrams and capo suggestions.

String numbers follow TAB convention: 1 = highest-pitched string. Frets are
counted from the capo (fret 0 = open string or capo).

* ``assign_frets``: chooses a (string, fret) for every note of a sequence of
  events with dynamic programming (Viterbi): each candidate fingering has a
  static cost (position, stretch, open strings, fingers) and moving the hand
  between events costs in proportion to the distance. Chords that cannot be
  played lose inner notes first.
* ``chord_shapes`` / ``best_shape``: searches playable voicings of a chord
  (the classic open shapes come out first in standard tunings).
* ``suggest_capo``: the capo position that makes a progression easiest.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from ..instruments import Tuning
from ..theory import Chord
from .model import ChordShape, Event


@dataclass(frozen=True)
class Fretboard:
    tuning: Tuning
    capo: int = 0
    frets: int = 22

    @property
    def n_strings(self) -> int:
        return len(self.tuning.strings)

    @property
    def max_fret(self) -> int:
        """Highest fret above the capo."""
        return self.frets - self.capo

    @property
    def reentrant(self) -> bool:
        s = self.tuning.strings
        return any(b < a for a, b in zip(s[:-1], s[1:]))

    def open_pitch(self, string: int) -> int:
        return self.tuning.strings[self.n_strings - string] + self.capo

    @property
    def lowest(self) -> int:
        return min(self.tuning.strings) + self.capo

    @property
    def highest(self) -> int:
        return max(self.tuning.strings) + self.capo + self.max_fret

    def positions(self, pitch: int) -> list[tuple[int, int]]:
        out = []
        for s in range(1, self.n_strings + 1):
            f = pitch - self.open_pitch(s)
            if 0 <= f <= self.max_fret:
                out.append((s, f))
        return out

    def pitch_at(self, string: int, fret: int) -> int:
        return self.open_pitch(string) + fret

    def fold(self, pitch: int) -> int:
        """Octave-shift a pitch into the playable range."""
        while pitch < self.lowest:
            pitch += 12
        while pitch > self.highest:
            pitch -= 12
        return pitch


# ----------------------------------------------------------------------------- note fingering
@dataclass(frozen=True)
class FingeringParams:
    max_span: int = 4  # frets between the lowest and highest fretted note of a chord
    position_weight: float = 0.25  # cost per fret of the mean fretted position
    open_bonus: float = 0.25  # bonus per open string (negative: a penalty)
    comfort_fret: int = 12  # frets above this cost extra
    move_weight: float = 0.3  # cost per fret of hand movement
    shift_cost: float = 1.0  # fixed cost of any position shift
    max_fingers: int = 4
    string_weight: float = 0.05  # cost per string crossed between consecutive single notes

    @classmethod
    def for_difficulty(cls, level: int) -> "FingeringParams":
        level = max(1, min(5, int(level)))
        # L4/L5 were fitted to GuitarSet (string agreement with the performers on held-out players):
        # experienced players stay on fretted notes in a position rather than reaching for open strings
        return cls(max_span={1: 3, 2: 3, 3: 4, 4: 4, 5: 5}[level],
                   position_weight={1: 0.3, 2: 0.2, 3: 0.1, 4: 0.03, 5: 0.01}[level],
                   open_bonus={1: 0.5, 2: 0.4, 3: 0.25, 4: 0.0, 5: -0.2}[level],
                   comfort_fret={1: 5, 2: 7, 3: 12, 4: 15, 5: 19}[level],
                   string_weight={1: 0.05, 2: 0.05, 3: 0.05, 4: 0.1, 5: 0.15}[level])


Fingering = tuple[tuple[int, int], ...]  # (string, fret) per pitch (ascending pitch order)


def _fingers(frets: list[int]) -> int:
    fretted = [f for f in frets if f > 0]
    if not fretted:
        return 0
    lo = min(fretted)
    at_lo = sum(f == lo for f in fretted)
    return len(fretted) - (at_lo - 1 if at_lo >= 2 else 0)  # notes on the lowest fret share a barre


def _static_cost(fing: Fingering, p: FingeringParams) -> float | None:
    frets = [f for _, f in fing]
    fretted = [f for f in frets if f > 0]
    if fretted and max(fretted) - min(fretted) > p.max_span:
        return None
    if _fingers(frets) > p.max_fingers:
        return None
    cost = 0.0
    if fretted:
        cost += 0.3 * (max(fretted) - min(fretted))
        cost += 0.4 * max(0, max(fretted) - p.comfort_fret)
    cost -= p.open_bonus * (len(frets) - len(fretted))
    return cost


def _candidates(pitches: tuple[int, ...], board: Fretboard, p: FingeringParams, limit: int = 16
                ) -> list[tuple[float, Fingering]]:
    """Fingerings of a chord; strings descend as pitches ascend (no crossing in chords)."""
    pos = [board.positions(x) for x in pitches]
    if any(not ps for ps in pos):
        return []
    out: list[tuple[float, Fingering]] = []
    if len(pitches) == 1:
        for sf in pos[0]:
            c = _static_cost((sf,), p)
            if c is not None:
                out.append((c, (sf,)))
    else:
        def rec(i: int, prev_string: int, chosen: list[tuple[int, int]], lo: int, hi: int):
            if i == len(pitches):
                fing = tuple(chosen)
                c = _static_cost(fing, p)
                if c is not None:
                    out.append((c, fing))
                return
            for s, f in pos[i]:
                if s >= prev_string:
                    continue
                nlo, nhi = (min(lo, f), max(hi, f)) if f > 0 else (lo, hi)
                if f > 0 and nhi - nlo > p.max_span:
                    continue
                chosen.append((s, f))
                rec(i + 1, s, chosen, nlo, nhi)
                chosen.pop()

        rec(0, board.n_strings + 1, [], 99, -1)
    out.sort(key=lambda t: t[0])
    return out[:limit]


def _hand(fing: Fingering) -> float | None:
    fretted = [f for _, f in fing if f > 0]
    return min(fretted) if fretted else None


def _drop_order(pitches: tuple[int, ...]) -> list[int]:
    """Indices to try dropping: inner octave duplicates, inner notes (from the top), bottom, top."""
    n = len(pitches)
    inner = list(range(n - 2, 0, -1))
    dup = [i for i in inner if any(pitches[j] % 12 == pitches[i] % 12 for j in range(n) if j != i)]
    rest = [i for i in inner if i not in dup]
    return dup + rest + ([0] if n > 1 else []) + [n - 1]


def playable_subset(pitches: tuple[int, ...], board: Fretboard, p: FingeringParams
                    ) -> tuple[tuple[int, ...], list[tuple[float, Fingering]]]:
    pitches = tuple(sorted(set(board.fold(x) for x in pitches)))
    while len(pitches) > board.n_strings:
        i = _drop_order(pitches)[0]
        pitches = pitches[:i] + pitches[i + 1:]
    while pitches:
        cands = _candidates(pitches, board, p)
        if cands:
            return pitches, cands
        i = _drop_order(pitches)[0]
        pitches = pitches[:i] + pitches[i + 1:]
    return (), []


def assign_frets(events: list[Event], board: Fretboard, difficulty: int = 3,
                 params: FingeringParams | None = None) -> tuple[list[Event], int]:
    """Fret every event (Viterbi over hand positions).

    Returns new events (pitches may be octave-folded or reduced to what is playable)
    and the number of notes that had to be dropped.
    """
    p = params or FingeringParams.for_difficulty(difficulty)
    prepared: list[tuple[Event, tuple[int, ...], list[tuple[float, Fingering]]]] = []
    dropped = 0
    for e in events:
        if e.frets is not None and len(e.frets) == len(e.pitches):
            prepared.append((e, e.pitches, [(0.0, tuple(e.frets))]))  # fixed (e.g. chord shape)
            continue
        pitches, cands = playable_subset(e.pitches, board, p)
        dropped += len(set(e.pitches)) - len(pitches)
        if cands:
            prepared.append((e, pitches, cands))
    if not prepared:
        return [], dropped

    # Viterbi over (fingering, hand position) states. The hand position is the fret of the
    # index finger; a position covers four frets, so notes inside it need no movement. Open
    # strings do not move the hand: their states inherit the positions of the previous event.
    def states(cands: list[tuple[float, Fingering]], prev_positions: list[int | None]
               ) -> list[tuple[float, Fingering, int | None]]:
        out_s = []
        for c, fing in cands:
            fretted = [f for _, f in fing if f > 0]
            if not fretted:
                out_s.extend((c, fing, q) for q in prev_positions)
                continue
            lo, hi = min(fretted), max(fretted)
            for pos in range(max(1, hi - 3), lo + 1) or [lo]:
                out_s.append((c + p.position_weight * pos, fing, pos))
            if hi - 3 > lo:
                out_s.append((c + p.position_weight * lo + 0.5, fing, lo))  # stretch
        return out_s

    st = [states(prepared[0][2], [None])]
    n = len(prepared)
    costs: list[list[float]] = [[s[0] for s in st[0]]]
    back: list[list[int]] = [[-1] * len(st[0])]
    for i in range(1, n):
        st.append(states(prepared[i][2], sorted({s[2] for s in st[i - 1]}, key=lambda q: -1 if q is None else q)))
        gap = prepared[i][0].tick - prepared[i - 1][0].end
        scale = 0.5 if gap >= 12 else 1.0
        row, brow = [], []
        for c, fing, pos in st[i]:
            best, arg = float("inf"), 0
            for j, (_, pf, ppos) in enumerate(st[i - 1]):
                move = 0.0 if pos is None or ppos is None else abs(pos - ppos)
                shift = (p.shift_cost + p.move_weight * move + (1.0 if move > 4 else 0.0)) if move else 0.0
                t = costs[i - 1][j] + scale * shift
                if len(fing) == 1 and len(pf) == 1:
                    t += p.string_weight * abs(fing[0][0] - pf[0][0])
                if t < best:
                    best, arg = t, j
            row.append(best + c)
            brow.append(arg)
        costs.append(row)
        back.append(brow)
    k = min(range(len(costs[-1])), key=lambda j: costs[-1][j])
    choice = [0] * n
    for i in range(n - 1, -1, -1):
        choice[i] = k
        k = back[i][k]
    out = []
    for (e, pitches, _), s, k in zip(prepared, st, choice):
        fing = s[k][1]
        out.append(Event(e.tick, e.dur, pitches, e.velocity, tuple(fing), e.drums, e.slash))
    return out, dropped


# ----------------------------------------------------------------------------- chord shapes
def _essential(chord: Chord) -> set[int]:
    pcs = set(chord.pitch_classes)
    if chord.quality in ("maj", "min", "7", "maj7", "min7", "6", "min6", "add9", "minmaj7", "sus2", "sus4",
                         "7sus4") and len(pcs) >= 4:
        pcs.discard((chord.root + 7) % 12)  # the perfect fifth may be omitted in four-note chords
    if chord.bass is not None:
        pcs.add(chord.bass)
    return pcs


def _barre(frets: tuple[int, ...]) -> tuple[int, int, int] | None:
    """(fret, from string, to string) if the lowest fret is barred across several strings."""
    fretted = [f for f in frets if f > 0]
    if not fretted:
        return None
    lo = min(fretted)
    idx = [i for i, f in enumerate(frets) if f == lo]
    if len(idx) < 2:
        return None
    a, b = idx[0], idx[-1]
    if any(frets[i] < lo for i in range(a, b + 1)):  # an open or muted string inside the barre
        return None
    n = len(frets)
    return lo, n - a, n - b


@dataclass(frozen=True)
class ShapeParams:
    max_span: int = 3
    max_position: int = 12
    min_strings: int = 4
    barre_cost: float = 1.5
    allow_mutes: bool = True

    @classmethod
    def for_difficulty(cls, level: int, n_strings: int = 6) -> "ShapeParams":
        level = max(1, min(5, int(level)))
        return cls(max_span=3,
                   max_position=7 if level <= 2 else 12,
                   min_strings=min(n_strings, 4 if n_strings >= 6 else n_strings),
                   barre_cost={1: 6.0, 2: 5.0, 3: 3.0, 4: 1.5, 5: 1.5}[level],
                   allow_mutes=n_strings >= 5)


def _shape_cost(frets: tuple[int, ...], pitches: list[int], sp: ShapeParams, reentrant: bool) -> float | None:
    fretted = [f for f in frets if f > 0]
    if fretted and max(fretted) - min(fretted) > sp.max_span:
        return None
    fingers = _fingers(list(frets))
    if fingers > 4:
        return None
    barre = _barre(frets)
    if barre is None and fingers < sum(f > 0 for f in frets):
        # notes on the lowest fret with an open string between them cannot share one finger
        fingers = sum(f > 0 for f in frets)
        if fingers > 4:
            return None
    cost = (min(fretted) if fretted else 0) * 1.0 + 0.5 * fingers
    cost += 1.0 * sum(f < 0 for f in frets) - 0.3 * sum(f == 0 for f in frets)
    if barre is not None:
        width = barre[1] - barre[2] + 1
        cost += sp.barre_cost if width >= 4 else 0.5
    if not reentrant:
        cost += 1.0 * (len(pitches) - len(set(pitches)))  # exact unisons waste a string
    cost += 0.01 * sum(fretted)
    return cost


def chord_shapes(chord: Chord, board: Fretboard, params: ShapeParams | None = None, limit: int = 8
                 ) -> list[ChordShape]:
    """Playable voicings of ``chord`` (best first). Muted strings only on the bass side."""
    sp = params or ShapeParams.for_difficulty(3, board.n_strings)
    pcs = set(chord.pitch_classes) | ({chord.bass} if chord.bass is not None else set())
    need = _essential(chord)
    bass_pc = chord.bass if chord.bass is not None else chord.root
    n = board.n_strings
    reentrant = board.reentrant
    bass_rule = n >= 6 and not reentrant  # guitars: the lowest note is the root (or the slash bass)
    seen: set[tuple[int, ...]] = set()
    found: list[ChordShape] = []
    # strings low -> high: index 0 = lowest string = string number n
    opens = [board.open_pitch(n - i) for i in range(n)]
    for w in range(0, min(sp.max_position, board.max_fret - 1) + 1):
        options = []
        for i in range(n):
            o = [f for f in range(max(1, w), min(board.max_fret, w + sp.max_span) + 1) if (opens[i] + f) % 12 in pcs]
            if opens[i] % 12 in pcs:
                o.append(0)
            if sp.allow_mutes:
                o.append(-1)
            options.append(o or [-1])
        for frets in itertools.product(*options):
            if frets in seen:
                continue
            seen.add(frets)
            sounding = [i for i, f in enumerate(frets) if f >= 0]
            if len(sounding) < sp.min_strings:
                continue
            if sounding != list(range(sounding[0], n)):
                continue  # mutes only below the lowest sounding string
            pitches = [opens[i] + frets[i] for i in sounding]
            if not need <= {x % 12 for x in pitches}:
                continue
            if bass_rule and min(pitches) % 12 != bass_pc:
                continue
            cost = _shape_cost(frets, pitches, sp, reentrant)
            if cost is None:
                continue
            found.append(ChordShape(tuple(frets), tuple(sorted(pitches)), round(cost, 3), _barre(frets)))
    found.sort(key=lambda s: (s.cost, s.frets))
    return found[:limit]


# Canonical shapes of the common chords in standard tunings ("normal", "easy" for difficulty <= 2).
# Strings are listed lowest first, x = muted. The search is used for everything else.
_GUITAR_STD = (40, 45, 50, 55, 59, 64)
_UKULELE_STD = (67, 60, 64, 69)
_PREFERRED_TEXT: dict[tuple[int, ...], dict[str, tuple[str, str | None]]] = {
    _GUITAR_STD: {
        "C": ("x32010", None), "C7": ("x32310", None), "Cmaj7": ("x32000", None), "Cm": ("x35543", None),
        "Cm7": ("x35343", None), "Cadd9": ("x32033", None), "Csus4": ("x33011", None),
        "D": ("xx0232", None), "D7": ("xx0212", None), "Dmaj7": ("xx0222", None), "Dm": ("xx0231", None),
        "Dm7": ("xx0211", None), "Dsus4": ("xx0233", None), "Dsus2": ("xx0230", None),
        "E": ("022100", None), "E7": ("020100", None), "Emaj7": ("021100", None), "Em": ("022000", None),
        "Em7": ("022030", "020000"), "Esus4": ("022200", None),
        "F": ("133211", "xx3211"), "F7": ("131211", None), "Fmaj7": ("xx3210", None), "Fm": ("133111", None),
        "G": ("320003", None), "G7": ("320001", None), "Gmaj7": ("320002", None), "Gm": ("355333", None),
        "A": ("x02220", None), "A7": ("x02020", None), "Amaj7": ("x02120", None), "Am": ("x02210", None),
        "Am7": ("x02010", None), "Asus4": ("x02230", None), "Asus2": ("x02200", None),
        "B": ("x24442", None), "B7": ("x21202", None), "Bm": ("x24432", None), "Bm7": ("x20202", None),
        "Bb": ("x13331", None), "F#m": ("244222", "xx4222"), "C#m": ("x46654", None), "G#m": ("466444", None),
        "Ab": ("466544", None), "Eb": ("xx1343", None), "D/F#": ("200232", None), "G/B": ("x20003", None),
        "C/G": ("332010", None), "C/E": ("032010", None),
    },
    _UKULELE_STD: {
        "C": ("0003", None), "C7": ("0001", None), "Cmaj7": ("0002", None), "Cm": ("0333", None),
        "Cm7": ("3333", None), "D": ("2220", None), "D7": ("2223", None), "Dm": ("2210", None),
        "Dm7": ("2213", None), "E": ("1402", None), "E7": ("1202", None), "Em": ("0432", None),
        "Em7": ("0202", None), "F": ("2010", None), "F7": ("2313", None), "Fm": ("1013", None),
        "G": ("0232", None), "G7": ("0212", None), "Gmaj7": ("0222", None), "Gm": ("0231", None),
        "Gm7": ("0211", None), "A": ("2100", None), "A7": ("0100", None), "Am": ("2000", None),
        "Am7": ("0000", None), "Amaj7": ("1100", None), "B": ("4322", None), "B7": ("2322", None),
        "Bm": ("4222", None), "Bm7": ("2222", None), "Bb": ("3211", None), "Bb7": ("1211", None),
        "Eb": ("0331", None),
    },
}


def _parse_shape(text: str) -> tuple[int, ...]:
    return tuple(-1 if ch == "x" else int(ch) for ch in text)


_PREFERRED: dict[tuple[int, ...], dict[Chord, tuple[tuple[int, ...], tuple[int, ...] | None]]] = {
    strings: {Chord.parse(sym): (_parse_shape(a), _parse_shape(b) if b else None) for sym, (a, b) in table.items()}
    for strings, table in _PREFERRED_TEXT.items()
}


def _preferred(chord: Chord, board: Fretboard, difficulty: int) -> ChordShape | None:
    table = _PREFERRED.get(tuple(board.tuning.strings))
    if not table:
        return None
    entry = table.get(chord.transpose(-board.capo))
    if entry is None:
        return None
    frets = entry[1] if (difficulty <= 2 and entry[1] is not None) else entry[0]
    n = board.n_strings
    pitches = [board.open_pitch(n - i) + f for i, f in enumerate(frets) if f >= 0]
    if any(f > board.max_fret for f in frets):
        return None
    sp = ShapeParams.for_difficulty(difficulty, n)
    cost = _shape_cost(frets, pitches, ShapeParams(max_span=5, barre_cost=sp.barre_cost), board.reentrant)
    return ChordShape(frets, tuple(sorted(pitches)), round(cost if cost is not None else 0.0, 3), _barre(frets))


def best_shape(chord: Chord, board: Fretboard, difficulty: int = 3) -> ChordShape | None:
    """Best voicing; falls back to simpler chords (seventh -> triad) when nothing fits."""
    sp = ShapeParams.for_difficulty(difficulty, board.n_strings)
    for c in (chord, chord.simplify("seventh"), Chord(chord.root, chord.info.triad, chord.bass),
              chord.simplify("triad")):
        pref = _preferred(c, board, difficulty)
        if pref is not None:
            return pref
        shapes = chord_shapes(c, board, sp, limit=1)
        if shapes:
            return shapes[0]
    return None


def shape_fingering(shape: ChordShape, board: Fretboard) -> tuple[tuple[int, ...], Fingering]:
    """(pitches ascending, (string, fret) per pitch) of a chord shape."""
    n = board.n_strings
    notes = sorted((board.open_pitch(n - i) + f, n - i, f) for i, f in enumerate(shape.frets) if f >= 0)
    # equal pitches on two strings: keep both (the Event's pitches stay aligned with frets)
    return tuple(p for p, _, _ in notes), tuple((s, f) for _, s, f in notes)


def suggest_capo(chords: list[tuple[Chord, int]], tuning: Tuning, frets: int = 22, difficulty: int = 2,
                 max_capo: int = 7) -> tuple[int, float]:
    """Capo position (0..max_capo) minimising the duration-weighted shape cost of a progression.

    ``chords``: (chord, duration in ticks). Returns (capo, mean cost per chord).
    """
    total = sum(d for _, d in chords) or 1
    best = (0, float("inf"))
    uniq: dict[Chord, int] = {}
    for c, d in chords:
        uniq[c] = uniq.get(c, 0) + d
    for capo in range(0, max_capo + 1):
        board = Fretboard(tuning, capo, frets)
        cost = 0.4 * capo
        for c, d in uniq.items():
            s = best_shape(c, board, difficulty)
            cost += (s.cost if s else 20.0) * d / total
        if cost < best[1] - 1e-9:
            best = (capo, cost)
    return best
