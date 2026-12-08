"""Tuning, key and chord estimation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..model import ChordSegment, NoteEvent
from ..theory import (ALL_KEYS, AS_MAJOR, AS_MINOR, KK_MAJOR, KK_MINOR, TEMPERLEY_MAJOR, TEMPERLEY_MINOR, Chord,
                      Key, chord_vocabulary)
from .features import AudioFeatures, sync_segments
from .grid import BeatGrid

# ---------------------------------------------------------------------------
# Key
# ---------------------------------------------------------------------------


@dataclass
class KeyResult:
    key: Key
    confidence: float
    candidates: list[tuple[Key, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {**self.key.to_dict(), "confidence": round(self.confidence, 3),
                "candidates": [{"name": k.name, "score": round(s, 3)} for k, s in self.candidates[:5]]}


def _profile_scores(pcp: np.ndarray) -> np.ndarray:
    """Average z-scored correlation of a pitch-class profile with three key-profile sets."""
    pcp = np.asarray(pcp, dtype=float)
    if not np.any(pcp):
        return np.zeros(24)
    total = np.zeros(24)
    for maj, mnr in ((KK_MAJOR, KK_MINOR), (TEMPERLEY_MAJOR, TEMPERLEY_MINOR), (AS_MAJOR, AS_MINOR)):
        scores = np.zeros(24)
        for i, key in enumerate(ALL_KEYS):
            prof = np.roll(np.asarray(maj if key.mode == "major" else mnr), key.tonic)
            scores[i] = np.corrcoef(pcp, prof)[0, 1]
        scores = np.nan_to_num(scores)
        total += (scores - scores.mean()) / (scores.std() + 1e-9)
    return total / 3.0


def pitch_class_profile_from_notes(notes: list[NoteEvent]) -> np.ndarray:
    pcp = np.zeros(12)
    for n in notes:
        pcp[n.pitch % 12] += min(n.duration, 2.0) * (n.velocity / 127.0)
    return pcp


# chord_key_evidence: weights of the diatonic share, the tonic chord's share and the first / last chords,
# and how much tonic share counts as "all" (1 / TONIC_SHARE_FULL)
# (0.5, 0.3, 0.2) -> (0.6, 0.2, 0.2), key with the tonal stage re-run: GuitarSet 69.5 -> 70.7 %, BabySlakh 77.8 -> 78.6 %
KEY_EVIDENCE_WEIGHTS = (0.6, 0.2, 0.2)
TONIC_SHARE_FULL = 0.4
KEY_END_WEIGHTS = (0.4, 0.6)  # first chord, last chord


def chord_key_evidence(chords: list[ChordSegment], key: Key) -> float:
    """How well a chord sequence fits ``key`` (0..1): diatonic share, tonic share, final chord."""
    total = sum(c.end - c.start for c in chords if c.chord is not None)
    if total <= 0:
        return 0.0
    diatonic = {(c.root, c.quality) for c in key.diatonic_chords()}
    tonic_q = "maj" if key.mode == "major" else "min"
    dia = ton = 0.0
    for seg in chords:
        if seg.chord is None:
            continue
        tri = seg.chord.simplify("triad")
        d = seg.end - seg.start
        if (tri.root, tri.quality) in diatonic:
            dia += d
        if tri.root == key.tonic and tri.quality == tonic_q:
            ton += d
    voiced = [c for c in chords if c.chord is not None]
    first = voiced[0].chord.simplify("triad") if voiced else None
    last = voiced[-1].chord.simplify("triad") if voiced else None
    ends = 0.0
    for ch, w in zip((first, last), KEY_END_WEIGHTS):
        if ch is not None and ch.root == key.tonic and ch.quality == tonic_q:
            ends += w
    wd, wt, we = KEY_EVIDENCE_WEIGHTS
    return wd * dia / total + wt * min(1.0, ton / total / TONIC_SHARE_FULL) + we * ends


KEY_CHORD_WEIGHT = 2.5  # chord-sequence evidence (chord_key_evidence) against the profile correlations


def estimate_key(feats: AudioFeatures | None = None, notes: list[NoteEvent] | None = None,
                 chords: list[ChordSegment] | None = None) -> KeyResult:
    """Estimate the global key from audio chroma, transcribed notes and/or chords."""
    score = np.zeros(24)
    weight = 0.0
    if feats is not None:
        C = feats.chroma
        e = feats.chroma_energy
        if C.size and np.any(e > 0.05):
            pcp = (C * e[np.newaxis, :]).sum(axis=1)
            score += _profile_scores(pcp)
            weight += 1.0
    if notes:
        score += _profile_scores(pitch_class_profile_from_notes(notes))
        weight += 1.0
    if weight:
        score /= weight
    if chords:
        ev = np.array([chord_key_evidence(chords, k) for k in ALL_KEYS])
        score = score + KEY_CHORD_WEIGHT * (ev - ev.mean())
    order = np.argsort(-score)
    best = ALL_KEYS[int(order[0])]
    second = float(score[order[1]]) if score.size > 1 else 0.0
    conf = float(np.clip((score[order[0]] - second) / 1.0, 0.0, 1.0))
    return KeyResult(best, conf, [(ALL_KEYS[int(i)], float(score[i])) for i in order[:8]])


# ---------------------------------------------------------------------------
# Chords
# ---------------------------------------------------------------------------

# log-prior bonus per chord quality (applied to similarity before scaling)
QUALITY_PRIOR = {
    "maj": 0.0, "min": 0.0, "7": -0.012, "min7": -0.015, "maj7": -0.02, "sus4": -0.05, "dim": -0.06,
    "hdim7": -0.06, "aug": -0.08, "sus2": -0.06, "dim7": -0.08, "6": -0.06, "min6": -0.07, "7sus4": -0.07,
    "add9": -0.07, "minmaj7": -0.1,
}
TONE_WEIGHTS = (1.0, 0.9, 0.85, 0.75)  # root, 3rd, 5th, 7th/added tone


def chord_template(chord: Chord) -> np.ndarray:
    t = np.zeros(12)
    for i, iv in enumerate(chord.info.intervals):
        t[(chord.root + iv) % 12] = TONE_WEIGHTS[min(i, 3)]
    return t / np.linalg.norm(t)


@dataclass
class ChordParams:
    vocabulary: str = "standard"
    beta: float = 22.0  # emission sharpness
    bass_weight: float = 0.12
    key_bonus: float = 0.02
    p_change_downbeat: float = 0.45
    p_change_halfbar: float = 0.18
    p_change_other: float = 0.05
    no_chord_energy: float = 0.06  # relative energy below which "N" is favoured
    no_chord_similarity: float = 0.6  # best template similarity below which "N" wins
    no_chord_flatness: float = 0.8  # mean/max of the chroma above which a segment is noise
    slash_min_strength: float = 0.6
    bass_fifth_weight: float = 0.75  # bass evidence of a triad's fifth relative to its root
    bass_third_weight: float = 0.6
    melody_attenuation: float = 0.5  # see recognize_chords(melody_notes=...)
    # A single line (a solo, an arpeggio) spells its chord over a bar rather than within each beat:
    # below this mean polyphony the chord changes mostly on downbeats (see for_texture)
    sparse_polyphony: float = 1.4
    sparse_p_change_halfbar: float = 0.1
    sparse_p_change_other: float = 0.015
    sparse_melody_attenuation: float = 0.0

    def for_texture(self, polyphony: float) -> "ChordParams":
        """These settings adapted to the texture: ``polyphony`` = mean number of sounding notes."""
        if polyphony <= 0 or polyphony >= self.sparse_polyphony:
            return self
        from dataclasses import replace

        return replace(self, p_change_halfbar=self.sparse_p_change_halfbar,
                       p_change_other=self.sparse_p_change_other,
                       melody_attenuation=self.sparse_melody_attenuation)


def mean_polyphony(notes: list[NoteEvent]) -> float:
    """Mean number of notes sounding while any note sounds (0 without notes)."""
    if not notes:
        return 0.0
    edges = sorted([(n.start, 1) for n in notes] + [(n.end, -1) for n in notes])
    busy = total = 0.0
    depth = 0
    last = edges[0][0]
    for t, d in edges:
        if depth > 0:
            busy += t - last
            total += depth * (t - last)
        depth += d
        last = t
    return float(total / busy) if busy > 0 else 0.0


def _beat_boundaries(grid: BeatGrid, duration: float) -> tuple[np.ndarray, np.ndarray]:
    bt = grid.beat_times
    inner = bt[(bt > 1e-6) & (bt < duration - 1e-6)]
    bounds = np.concatenate([[0.0], inner, [duration]])
    # beat index (in grid) of each segment start
    start_idx = np.searchsorted(bt, bounds[:-1] - 1e-6)
    return bounds, start_idx


def recognize_chords(feats: AudioFeatures, grid: BeatGrid, key: Key | None = None,
                     params: ChordParams | None = None, bass_notes: list[NoteEvent] | None = None,
                     bass_feats: AudioFeatures | None = None,
                     melody_notes: list[NoteEvent] | None = None) -> list[ChordSegment]:
    """Beat-synchronous chord recognition with a meter-aware HMM.

    ``feats`` should preferably be computed on the harmonic part of the mix (drums removed).
    ``bass_notes`` / ``bass_feats`` (separated bass) improve root and inversion decisions.
    ``melody_notes``: a melody contained in ``feats`` (e.g. the top line of an instrumental);
    its pitch classes are attenuated so that non-chord tones of the melody weigh less.
    """
    params = params or ChordParams()
    duration = feats.duration
    bounds, start_idx = _beat_boundaries(grid, duration)
    n = bounds.size - 1
    if n <= 0:
        return []
    ct = feats.chroma_frame_times
    treble = sync_segments(feats.chroma_treble, ct, bounds)
    full = sync_segments(feats.chroma, ct, bounds)
    if melody_notes:
        presence = _notes_pc_presence(melody_notes, bounds)
        att = 1.0 - params.melody_attenuation * presence
        treble, full = treble * att, full * att
    energy = sync_segments(feats.chroma_energy[np.newaxis, :], ct, bounds)[0]
    if bass_feats is not None:
        bass = sync_segments(bass_feats.chroma_bass, bass_feats.chroma_frame_times, bounds)
    else:
        bass = sync_segments(feats.chroma_bass, ct, bounds)
    if bass_notes:
        bass = 0.5 * bass / (bass.max(axis=0, keepdims=True) + 1e-9) + 0.5 * _notes_bass_chroma(bass_notes, bounds)
    return decode_chords(treble, full, energy, bass, bounds, start_idx, grid, key, params)


def recognize_chords_from_notes(notes: list[NoteEvent], grid: BeatGrid, duration: float, key: Key | None = None,
                                params: ChordParams | None = None,
                                bass_notes: list[NoteEvent] | None = None) -> list[ChordSegment]:
    """Chord recognition from symbolic notes (MIDI import / transcribed parts)."""
    params = params or ChordParams()
    bounds, start_idx = _beat_boundaries(grid, duration)
    n = bounds.size - 1
    if n <= 0 or not notes:
        return []
    treble = np.zeros((12, n))
    full = np.zeros((12, n))
    energy = np.zeros(n)
    lowest = np.full(n, 999)
    for note in notes:
        a = max(0, int(np.searchsorted(bounds, note.start, side="right")) - 1)
        b = min(n, int(np.searchsorted(bounds, note.end, side="left")))
        for i in range(a, b):
            ov = min(note.end, bounds[i + 1]) - max(note.start, bounds[i])
            if ov <= 0:
                continue
            w = ov / (bounds[i + 1] - bounds[i]) * (0.5 + note.velocity / 254.0)
            full[note.pitch % 12, i] += w
            if note.pitch >= 48:
                treble[note.pitch % 12, i] += w
            energy[i] += w
            lowest[i] = min(lowest[i], note.pitch)
    treble = np.where(treble.sum(axis=0, keepdims=True) > 0, treble, full)
    bass = _notes_bass_chroma(bass_notes, bounds) if bass_notes else np.zeros((12, n))
    if not bass_notes:
        for i in range(n):  # lowest sounding note of each beat
            if lowest[i] < 999:
                bass[lowest[i] % 12, i] = 1.0
    return decode_chords(treble, full, energy, bass, bounds, start_idx, grid, key, params)


def decode_chords(treble: np.ndarray, full: np.ndarray, energy: np.ndarray, bass: np.ndarray,
                  bounds: np.ndarray, start_idx: np.ndarray, grid: BeatGrid, key: Key | None,
                  params: ChordParams) -> list[ChordSegment]:
    """Template scoring + meter-aware Viterbi over beat-synchronous chroma (12 x n)."""
    n = bounds.size - 1
    chroma = 0.7 * treble / (np.linalg.norm(treble, axis=0, keepdims=True) + 1e-9) + \
        0.3 * full / (np.linalg.norm(full, axis=0, keepdims=True) + 1e-9)
    # contrast enhancement: suppress the noise floor of each segment
    chroma = np.maximum(0.0, chroma - 0.25 * chroma.mean(axis=0, keepdims=True))
    chroma /= np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9
    bass_n = bass / (bass.max(axis=0, keepdims=True) + 1e-9)

    vocab = chord_vocabulary(params.vocabulary)
    T = np.stack([chord_template(c) for c in vocab])  # (S, 12)
    sim = T @ chroma  # (S, n)
    # Bass evidence: full bonus when the bass plays the root, partial when it plays
    # another chord tone (inversions), none otherwise.
    roots = np.array([c.root for c in vocab])
    # A fifth in the bass is usually an alternating (root-fifth) bass line rather than a
    # second inversion, so it keeps most of the bonus; thirds (first inversion) less.
    bass_ev = bass_n[roots, :].copy()
    for i, c in enumerate(vocab):
        triad = len(c.info.intervals) == 3
        for iv in c.info.intervals[1:]:
            if iv == 7:
                w = params.bass_fifth_weight if triad else params.bass_fifth_weight - 0.15
            elif iv in (3, 4):
                w = params.bass_third_weight if triad else 0.3
            else:
                w = 0.3
            bass_ev[i] = np.maximum(bass_ev[i], w * bass_n[(c.root + iv) % 12, :])
    bass_bonus = params.bass_weight * (bass_ev - bass_n.mean(axis=0, keepdims=True))
    prior = np.array([QUALITY_PRIOR.get(c.quality, -0.08) for c in vocab])[:, None]
    score = sim + bass_bonus + prior
    if key is not None:
        dia = {(c.root, c.quality) for c in key.diatonic_chords()}
        kb = np.array([params.key_bonus if (c.simplify("triad").root, c.simplify("triad").quality) in dia else 0.0
                       for c in vocab])[:, None]
        score = score + kb
    # A chord's root should actually sound (prevents e.g. Fmaj7 for an A-C-E triad).
    chroma_rel = chroma / (chroma.max(axis=0, keepdims=True) + 1e-9)
    score = score - 0.12 * (chroma_rel[roots, :] < 0.3)
    # no-chord state: silence (low energy) or noise (flat chroma)
    rel_energy = energy / (np.percentile(energy, 90) + 1e-9)
    flatness = treble.mean(axis=0) / (treble.max(axis=0) + 1e-9)
    silent = (rel_energy < params.no_chord_energy) | (flatness > params.no_chord_flatness)
    best_chord = score.max(axis=0)
    n_score = np.where(silent, best_chord + 1.5, params.no_chord_similarity)[None, :]
    emis = params.beta * np.vstack([score, n_score])  # (S+1, n)
    S = emis.shape[0]

    # meter-aware transitions
    bpb = grid.beats_per_bar
    pos = np.array([grid.beat_in_bar(int(i)) for i in start_idx])
    p_change = np.where(pos == 0, params.p_change_downbeat,
                        np.where((bpb % 2 == 0) & (pos == bpb // 2), params.p_change_halfbar, params.p_change_other))
    # first segment(s) before the first beat behave like 'other'
    path = _viterbi(emis, p_change)

    segments: list[ChordSegment] = []
    for i in range(n):
        st = path[i]
        chord = None if st == S - 1 else vocab[st]
        conf = float(1.0 / (1.0 + np.exp(-(emis[st, i] - np.sort(emis[:, i])[-2]))))
        if segments and segments[-1].chord == chord:
            seg = segments[-1]
            seg.end = float(bounds[i + 1])
            seg.confidence = (seg.confidence + conf) / 2
        else:
            segments.append(ChordSegment(float(bounds[i]), float(bounds[i + 1]), chord, conf))
    _assign_bass(segments, bass_n, bounds, params)
    return segments


def _viterbi(emis: np.ndarray, p_change: np.ndarray) -> np.ndarray:
    S, n = emis.shape
    delta = emis[:, 0].copy()
    psi = np.zeros((S, n), dtype=int)
    for t in range(1, n):
        pc = float(np.clip(p_change[t], 1e-4, 0.999))
        stay = np.log(1 - pc)
        move = np.log(pc / (S - 1))
        best_prev = int(np.argmax(delta))
        from_best = delta[best_prev] + move
        stay_v = delta + stay
        choose_stay = stay_v >= from_best
        new = np.where(choose_stay, stay_v, from_best)
        psi[:, t] = np.where(choose_stay, np.arange(S), best_prev)
        delta = new + emis[:, t]
    path = np.zeros(n, dtype=int)
    path[-1] = int(np.argmax(delta))
    for t in range(n - 1, 0, -1):
        path[t - 1] = psi[path[t], t]
    return path


def _notes_pc_presence(notes: list[NoteEvent], bounds: np.ndarray) -> np.ndarray:
    """(12, n) fraction of each segment during which a pitch class sounds in ``notes``."""
    out = np.zeros((12, bounds.size - 1))
    for n in notes:
        a = max(0, int(np.searchsorted(bounds, n.start, side="right")) - 1)
        b = min(bounds.size - 1, int(np.searchsorted(bounds, n.end, side="left")))
        for i in range(a, b):
            ov = min(n.end, bounds[i + 1]) - max(n.start, bounds[i])
            if ov > 0:
                out[n.pitch % 12, i] += ov / (bounds[i + 1] - bounds[i])
    return np.minimum(out, 1.0)


def _notes_bass_chroma(notes: list[NoteEvent], bounds: np.ndarray) -> np.ndarray:
    out = np.zeros((12, bounds.size - 1))
    for n in notes:
        a = np.searchsorted(bounds, n.start, side="right") - 1
        b = np.searchsorted(bounds, n.end, side="left")
        for i in range(max(a, 0), min(b, bounds.size - 1)):
            ov = min(n.end, bounds[i + 1]) - max(n.start, bounds[i])
            if ov > 0:
                out[n.pitch % 12, i] += ov
    return out / (out.max(axis=0, keepdims=True) + 1e-9)


def _assign_bass(segments: list[ChordSegment], bass_n: np.ndarray, bounds: np.ndarray, params: ChordParams) -> None:
    """Mark inversions (slash chords) when a non-root chord tone clearly dominates the bass."""
    mids = (bounds[:-1] + bounds[1:]) / 2
    for seg in segments:
        if seg.chord is None:
            continue
        sel = (mids >= seg.start) & (mids < seg.end)
        if not sel.any():
            continue
        b = bass_n[:, sel].mean(axis=1)
        top = int(np.argmax(b))
        if top == seg.chord.root or top not in seg.chord.pitch_classes:
            continue
        if b[top] >= params.slash_min_strength and b[seg.chord.root] < 0.6 * b[top]:
            seg.chord = Chord(seg.chord.root, seg.chord.quality, top)


def chords_per_measure(segments: list[ChordSegment], grid: BeatGrid, key: Key | None = None,
                       max_per_measure: int = 2) -> list[list[tuple[float, str]]]:
    """Chord chart: for each measure, list of (beat offset in measure, symbol)."""
    starts = grid.measure_start_times()
    tpb = grid.ticks_per_beat
    chart: list[list[tuple[float, str]]] = []
    for m in range(grid.measure_count):
        m0, m1 = starts[m], starts[m + 1]
        items: list[tuple[float, float, str]] = []  # (offset beats, duration, label)
        for s in segments:
            a, b = max(s.start, m0), min(s.end, m1)
            if b - a <= 1e-6:
                continue
            off = (grid.tick_of_time(a) - m * grid.ticks_per_bar) / tpb
            items.append((round(off * 2) / 2, b - a, s.label(key)))
        if len(items) > max_per_measure:
            items = sorted(sorted(items, key=lambda x: -x[1])[:max_per_measure], key=lambda x: x[0])
        merged: list[tuple[float, str]] = []
        for off, _, lab in items:
            if merged and merged[-1][1] == lab:
                continue
            merged.append((max(0.0, off), lab))
        if merged:
            merged[0] = (0.0, merged[0][1])
        chart.append(merged)
    return chart
