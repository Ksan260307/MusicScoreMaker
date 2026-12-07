"""Accuracy metrics (MIREX-style) used by the test-suite and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import ChordSegment, DrumHit, NoteEvent
from .theory import Chord, Key


@dataclass
class PRF:
    precision: float
    recall: float
    f1: float
    matches: int
    n_ref: int
    n_est: int
    mean_abs_onset_error: float | None = None

    def __repr__(self) -> str:
        return (f"PRF(P={self.precision:.3f}, R={self.recall:.3f}, F={self.f1:.3f}, "
                f"matched={self.matches}/{self.n_ref} ref, {self.n_est} est)")


def _prf(matches: int, n_ref: int, n_est: int, err: float | None = None) -> PRF:
    p = matches / n_est if n_est else (1.0 if n_ref == 0 else 0.0)
    r = matches / n_ref if n_ref else (1.0 if n_est == 0 else 0.0)
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return PRF(p, r, f, matches, n_ref, n_est, err)


def _max_matching(valid: np.ndarray, cost: np.ndarray) -> list[tuple[int, int]]:
    """Maximum-cardinality, minimum-cost bipartite matching over valid pairs."""
    from scipy.optimize import linear_sum_assignment

    if valid.size == 0 or not valid.any():
        return []
    big = 1e6
    c = np.where(valid, cost, big)
    rows, cols = linear_sum_assignment(c)
    return [(r, k) for r, k in zip(rows, cols) if valid[r, k]]


def note_prf(ref: list[NoteEvent], est: list[NoteEvent], onset_tol: float = 0.05, pitch_tol: int = 0,
             offset_ratio: float | None = None, offset_min: float = 0.05,
             octave_invariant: bool = False) -> PRF:
    """Note-level precision/recall/F1 (mir_eval.transcription semantics).

    A match requires |onset diff| <= onset_tol and pitch within pitch_tol semitones
    (pitch class only if octave_invariant). If offset_ratio is given the offset must
    also be within max(offset_min, offset_ratio * ref_duration).
    """
    if not ref or not est:
        return _prf(0, len(ref), len(est))
    r_on = np.array([n.start for n in ref])
    r_off = np.array([n.end for n in ref])
    r_p = np.array([n.pitch for n in ref])
    e_on = np.array([n.start for n in est])
    e_off = np.array([n.end for n in est])
    e_p = np.array([n.pitch for n in est])
    d_on = np.abs(r_on[:, None] - e_on[None, :])
    if octave_invariant:
        dp = np.abs(((r_p[:, None] - e_p[None, :]) + 6) % 12 - 6)
    else:
        dp = np.abs(r_p[:, None] - e_p[None, :])
    valid = (d_on <= onset_tol + 1e-9) & (dp <= pitch_tol)
    if offset_ratio is not None:
        tol = np.maximum(offset_min, offset_ratio * (r_off - r_on))[:, None]
        valid &= np.abs(r_off[:, None] - e_off[None, :]) <= tol + 1e-9
    pairs = _max_matching(valid, d_on)
    err = float(np.mean([d_on[i, j] for i, j in pairs])) if pairs else None
    return _prf(len(pairs), len(ref), len(est), err)


def event_prf(ref_times, est_times, tol: float = 0.07) -> PRF:
    """Generic onset/beat event matching (one-to-one)."""
    ref_t = np.asarray(ref_times, dtype=float)
    est_t = np.asarray(est_times, dtype=float)
    if ref_t.size == 0 or est_t.size == 0:
        return _prf(0, ref_t.size, est_t.size)
    d = np.abs(ref_t[:, None] - est_t[None, :])
    pairs = _max_matching(d <= tol, d)
    err = float(np.mean([d[i, j] for i, j in pairs])) if pairs else None
    return _prf(len(pairs), ref_t.size, est_t.size, err)


def beat_f_measure(ref_beats, est_beats, window: float = 0.07, t_min: float = 0.0, t_max: float | None = None) -> PRF:
    ref = np.asarray(ref_beats, dtype=float)
    est = np.asarray(est_beats, dtype=float)
    hi = np.inf if t_max is None else t_max
    ref = ref[(ref >= t_min) & (ref <= hi)]
    est = est[(est >= t_min - window) & (est <= hi + window)]
    return event_prf(ref, est, window)


def tempo_match(est: float, ref: float, tol: float = 0.04, allow_octave: bool = False) -> bool:
    factors = (1.0, 2.0, 0.5, 3.0, 1 / 3) if allow_octave else (1.0,)
    return any(abs(est - ref * f) <= tol * ref * f for f in factors)


def key_score(est: Key, ref: Key) -> float:
    """MIREX key score: 1 exact, 0.5 fifth, 0.3 relative, 0.2 parallel, else 0."""
    if est == ref:
        return 1.0
    if est.mode == ref.mode and (est.tonic - ref.tonic) % 12 in (5, 7):
        return 0.5
    if est == ref.relative():
        return 0.3
    if est == ref.parallel():
        return 0.2
    return 0.0


def _chord_at(segments: list[ChordSegment], times: np.ndarray) -> list[Chord | None | str]:
    out: list = ["X"] * times.size  # X = not covered
    starts = np.array([s.start for s in segments])
    ends = np.array([s.end for s in segments])
    for i, t in enumerate(times):
        idx = np.nonzero((starts <= t) & (t < ends))[0]
        if idx.size:
            out[i] = segments[idx[-1]].chord
    return out


def _reduce(ch: Chord | None, mode: str):
    if ch is None:
        return "N"
    if mode == "root":
        return ch.root
    if mode == "majmin":
        tri = ch.simplify("triad")
        if tri.quality not in ("maj", "min"):
            return ("other", tri.root, tri.quality)
        return (tri.root, tri.quality)
    if mode == "triad":
        tri = ch.simplify("triad")
        return (tri.root, tri.quality)
    if mode == "sevenths":
        s = ch.simplify("seventh")
        return (s.root, s.quality)
    if mode == "exact":
        return (ch.root, ch.quality, ch.bass)
    raise ValueError(mode)


def chord_accuracy(ref: list[ChordSegment], est: list[ChordSegment], mode: str = "majmin", hop: float = 0.02,
                   t_min: float | None = None, t_max: float | None = None) -> float:
    """Fraction of (reference-covered) time where the estimated chord matches.

    Modes: root, majmin (MIREX), triad, sevenths, exact (incl. bass).
    Regions where the reference chord falls outside the majmin vocabulary are
    skipped in 'majmin' mode, like MIREX.
    """
    if not ref:
        return 1.0 if not est else 0.0
    lo = ref[0].start if t_min is None else t_min
    hi = ref[-1].end if t_max is None else t_max
    times = np.arange(lo, hi, hop)
    r = _chord_at(ref, times)
    e = _chord_at(est, times) if est else ["X"] * times.size
    total = correct = 0
    for rc, ec in zip(r, e):
        if isinstance(rc, str):  # uncovered reference
            continue
        rr = _reduce(rc, mode)
        if mode == "majmin" and isinstance(rr, tuple) and rr[0] == "other":
            continue
        total += 1
        ee = "X" if isinstance(ec, str) else _reduce(ec, mode)
        if ee == rr:
            correct += 1
    return correct / total if total else 1.0


def drum_prf(ref: list[DrumHit], est: list[DrumHit], tol: float = 0.05,
             instruments: tuple[str, ...] | None = None) -> dict[str, PRF]:
    """Per-instrument onset F-measure (hihat_open counted as hihat)."""
    def norm(name: str) -> str:
        return "hihat" if name == "hihat_open" else name

    names = instruments or tuple(sorted({norm(h.instrument) for h in ref} | {norm(h.instrument) for h in est}))
    out = {}
    for name in names:
        rt = [h.time for h in ref if norm(h.instrument) == name]
        et = [h.time for h in est if norm(h.instrument) == name]
        out[name] = event_prf(rt, et, tol)
    return out
