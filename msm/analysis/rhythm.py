"""Tempo, beat, meter and downbeat estimation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..theory import TimeSignature
from .features import HOP, AudioFeatures, peak_value_near, sync_segments
from .grid import BeatGrid, complete_beats

MIN_BPM, MAX_BPM = 40.0, 220.0


@dataclass
class TempoCandidate:
    bpm: float
    score: float


@dataclass
class RhythmResult:
    grid: BeatGrid
    tempo: float  # felt beats per minute
    tempo_confidence: float
    meter_confidence: float
    subdivision: str  # "binary" | "ternary"
    tempo_candidates: list[TempoCandidate] = field(default_factory=list)
    meter_scores: dict = field(default_factory=dict)
    raw_beats: np.ndarray | None = None
    debug: dict = field(default_factory=dict)

    @property
    def time_signature(self) -> TimeSignature:
        return self.grid.time_signature

    def to_dict(self) -> dict:
        return {"tempo": round(self.tempo, 3), "tempo_confidence": round(self.tempo_confidence, 3),
                "meter_confidence": round(self.meter_confidence, 3), "subdivision": self.subdivision,
                "time_signature": str(self.time_signature),
                "tempo_candidates": [{"bpm": round(c.bpm, 2), "score": round(c.score, 3)}
                                     for c in self.tempo_candidates[:5]],
                "meter_scores": {k: round(v, 3) for k, v in self.meter_scores.items()},
                "grid": self.grid.to_dict()}


# ---------------------------------------------------------------------------
# Tempo
# ---------------------------------------------------------------------------

# The prior that settles the octave (x2 / x1/2) between the chosen level and its relatives (select_tempo).
# Fitted on GuitarSet, Groove and BabySlakh (bench/run_eval.py, 539 recordings): the annotated tempo was
# picked in 72.5 % of them instead of 67.9 % (GuitarSet 63.1 -> 69.4, Groove 75.0 -> 77.5, BabySlakh -1).
# The 3:2 choice of compound meters (12/8 at 80 vs 3/4 at 120) keeps the broad prior: the recordings have
# almost no compound meter, and the narrower prior read synthetic 6/8 and 12/8 songs at the eighth note.
OCTAVE_PRIOR_CENTER = 120.0
OCTAVE_PRIOR_WIDTH = 0.8


def tempo_prior(bpm: np.ndarray, center: float = 110.0, width_octaves: float = 0.9) -> np.ndarray:
    return np.exp(-0.5 * (np.log2(np.maximum(bpm, 1e-6) / center) / width_octaves) ** 2)


def _autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Unbiased, normalised autocorrelation (FFT)."""
    x = x - np.mean(x)
    n = x.size
    if n == 0 or not np.any(x):
        return np.zeros(max(1, min(max_lag, n)))
    f = np.fft.rfft(x, n=2 * n)
    ac = np.fft.irfft(np.abs(f) ** 2)[: min(max_lag, n)]
    ac = ac / (ac[0] or 1.0)
    return ac * n / np.maximum(n - np.arange(ac.size), 1)


@dataclass
class TempoSalience:
    """Harmonic-comb enhanced autocorrelation of the onset envelope, as a function of lag."""

    fps: float
    lags: np.ndarray
    comb: np.ndarray

    def at(self, bpm: float) -> float:
        lag = self.fps * 60.0 / bpm
        if lag < self.lags[0] or lag > self.lags[-1]:
            return 0.0
        peak = float(np.max(self.comb)) or 1.0
        # local max within ±1 frame tolerates small tempo misestimates
        vals = np.interp([lag - 1, lag, lag + 1], self.lags, self.comb)
        return float(max(vals.max(), 0.0) / peak)


def tempo_salience(onset_env: np.ndarray, sr: int, hop: int = HOP) -> TempoSalience:
    fps = sr / hop
    max_lag = int(fps * 60.0 / MIN_BPM * 4) + 2
    ac = _autocorr(onset_env, max_lag)

    def ac_at(lag: np.ndarray) -> np.ndarray:
        return np.interp(lag, np.arange(ac.size), ac, right=0.0)

    min_lag = fps * 60.0 / MAX_BPM
    max_lag_t = fps * 60.0 / MIN_BPM
    lags = np.arange(int(np.floor(min_lag)), int(np.ceil(max_lag_t)) + 1, dtype=float)
    comb = sum(ac_at(lags * k) / k ** 0.5 for k in (1, 2, 3, 4))
    return TempoSalience(fps, lags, comb)


def estimate_tempo(onset_env: np.ndarray, sr: int, hop: int = HOP, prior_center: float = 110.0,
                   n_candidates: int = 5) -> list[TempoCandidate]:
    """Global tempo candidates from a harmonic-comb enhanced autocorrelation.

    The autocorrelation of the onset envelope is evaluated at lags L, 2L, 3L, 4L
    (a periodic signal is also periodic at multiples of its period), weighted by a
    log-normal tempo prior, and refined to sub-frame precision by parabolic
    interpolation.
    """
    if not np.any(onset_env - np.mean(onset_env)):
        return [TempoCandidate(120.0, 0.0)]
    sal = tempo_salience(onset_env, sr, hop)
    lags, comb, fps = sal.lags, sal.comb, sal.fps
    bpm = 60.0 * fps / lags
    score = np.maximum(comb, 0) * tempo_prior(bpm, prior_center)

    cands: list[TempoCandidate] = []
    peaks = [i for i in range(1, score.size - 1) if score[i] >= score[i - 1] and score[i] > score[i + 1]]
    peaks.sort(key=lambda i: score[i], reverse=True)
    for i in peaks[:n_candidates * 2]:
        # parabolic refinement of the raw (unweighted) comb peak
        a, b, c = comb[i - 1], comb[i], comb[i + 1]
        denom = a - 2 * b + c
        delta = 0.5 * (a - c) / denom if denom != 0 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        lag = lags[i] + delta
        cands.append(TempoCandidate(60.0 * fps / lag, float(score[i])))
    if not cands:
        i = int(np.argmax(score))
        cands = [TempoCandidate(float(bpm[i]), float(score[i]))]
    top = cands[0].score or 1.0
    for c in cands:
        c.score = c.score / top
    return cands[:n_candidates]


# ---------------------------------------------------------------------------
# Beats
# ---------------------------------------------------------------------------

def track_beats(onset_env: np.ndarray, sr: int, bpm: float, hop: int = HOP, tightness: float = 200.0) -> np.ndarray:
    import librosa

    _, frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop, bpm=bpm,
                                        tightness=tightness, trim=True, units="frames")
    frames = np.asarray(frames, dtype=float)
    # sub-frame refinement: snap to the local onset peak (within ±2 frames)
    refined = []
    for fr in frames.astype(int):
        a, b = max(0, fr - 2), min(onset_env.size, fr + 3)
        if b - a >= 3:
            k = a + int(np.argmax(onset_env[a:b]))
            if 0 < k < onset_env.size - 1 and onset_env[k] > 0.15:
                y0, y1, y2 = onset_env[k - 1], onset_env[k], onset_env[k + 1]
                den = y0 - 2 * y1 + y2
                d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
                refined.append(k + float(np.clip(d, -0.5, 0.5)))
                continue
        refined.append(float(fr))
    return np.array(refined) * hop / sr


def regularize_beats(beats: np.ndarray, period: float) -> np.ndarray:
    """Fill missing beats (gaps of ~2-4 periods) and drop spurious ones (< 0.6 period)."""
    if beats.size < 2:
        return beats
    out = [float(beats[0])]
    for t in beats[1:]:
        gap = t - out[-1]
        if gap < 0.6 * period:
            continue
        k = int(round(gap / period))
        if k >= 2 and abs(gap / k - period) < 0.15 * period:
            for _ in range(1, k):
                out.append(out[-1] + gap / k)
        out.append(float(t))
    return np.array(out)


# ---------------------------------------------------------------------------
# Metrical level selection (tempo octave errors)
# ---------------------------------------------------------------------------

def harmonic_rhythm_periods(feats: AudioFeatures, min_period: float = 0.6, max_period: float = 8.0,
                            n: int = 3) -> list[tuple[float, float]]:
    """Dominant periods (seconds, strength) of chord changes, from a chroma novelty curve."""
    from scipy.ndimage import uniform_filter1d

    C = feats.chroma
    if C.shape[1] < 20:
        return []
    fps = feats.sr / 512.0
    Cs = uniform_filter1d(C, size=5, axis=1)
    Cn = Cs / (np.linalg.norm(Cs, axis=0, keepdims=True) + 1e-9)
    k = 6
    nov = np.zeros(C.shape[1])
    nov[k:-k] = 1.0 - np.sum(Cn[:, : -2 * k] * Cn[:, 2 * k:], axis=0)
    nov *= np.minimum(1.0, feats.chroma_energy / 0.2)
    ac = _autocorr(nov, int(max_period * fps) + 2)
    lo = int(min_period * fps)
    peaks = [i for i in range(max(lo, 1), ac.size - 1) if ac[i] >= ac[i - 1] and ac[i] > ac[i + 1] and ac[i] > 0.05]
    peaks.sort(key=lambda i: ac[i], reverse=True)
    return [(i / fps, float(ac[i])) for i in peaks[:n]]


def metrical_consistency(bpm: float, periods: list[tuple[float, float]]) -> float:
    """How well the beat period divides the harmonic-rhythm period (bar / half-bar)."""
    if not periods or periods[0][1] < 0.1:
        return 1.0
    # The bar is usually the shortest strong period (longer ones are phrase repeats).
    top = max(s for _, s in periods)
    period = min(p for p, s in periods if s >= 0.8 * top)
    r = period * bpm / 60.0
    nearest = max(1, int(round(r)))
    if abs(r - nearest) / nearest > 0.07:
        return 0.5
    if nearest in (3, 4):
        return 1.0
    if nearest in (2, 6, 8):
        return 0.9
    if nearest in (12, 16):
        return 0.75
    return 0.6


def backbeat_score(feats: AudioFeatures, beats: np.ndarray) -> float:
    """Evidence that ``beats`` is the level at which kick and snare alternate.

    alternation: the low band (< 150 Hz, kick) is strong on every other beat.
    balance:     both beat phases carry similarly strong onsets (kick vs snare).

    At half tempo every beat holds a kick (no alternation); at double tempo one
    phase holds kick/snare and the other only weak hi-hats (no balance).
    """
    if beats.size < 8:
        return 0.0
    fps = feats.sr / HOP
    low_raw = feats.band_flux_raw(20, 150)
    frames = np.round(beats * fps).astype(int)
    lo = np.array([peak_value_near(low_raw, f) for f in frames])
    en = np.array([peak_value_near(feats.onset_env, f) for f in frames])
    on = np.arange(beats.size) % 2 == 0
    lo_a, lo_b = lo[on].mean(), lo[~on].mean()
    alt = abs(lo_a - lo_b) / (lo_a + lo_b + 1e-9)
    en_a, en_b = en[on].mean(), en[~on].mean()
    balance = min(en_a, en_b) / (max(en_a, en_b) + 1e-9)
    return float(alt * balance)


def _octave_related(a: float, b: float, tol: float = 0.04) -> bool:
    r = b / a
    return any(abs(r - t) / t < tol for t in (1.0, 2.0, 0.5))


def select_tempo(feats: AudioFeatures, cands: list[TempoCandidate], prior_center: float = 110.0) -> tuple[float, np.ndarray, dict]:
    """Choose the metrical level among tempo candidates and their octave relatives.

    First the level (including 3:2 relatives) with the broad prior, then the octave of that level with the
    fitted OCTAVE_PRIOR_* (see above).
    """
    env = feats.onset_env
    sal = tempo_salience(env, feats.sr, HOP)
    pool: list[float] = []
    for c in cands[:3]:
        pool.append(c.bpm)
    top = cands[0].bpm
    pool += [top * 2, top / 2, top * 3, top / 3, top * 1.5, top / 1.5]
    uniq: list[float] = []
    for b in pool:
        if MIN_BPM <= b <= MAX_BPM and all(abs(b - u) / u > 0.04 for u in uniq):
            uniq.append(b)
    periods = harmonic_rhythm_periods(feats)
    results = []
    for bpm in uniq:
        s = sal.at(bpm)
        if s < 0.25:
            continue
        p = float(tempo_prior(np.array([bpm]), prior_center)[0])
        po = float(tempo_prior(np.array([bpm]), OCTAVE_PRIOR_CENTER, OCTAVE_PRIOR_WIDTH)[0])
        k = metrical_consistency(bpm, periods)
        beats = track_beats(env, feats.sr, bpm)
        b = backbeat_score(feats, beats) if beats.size >= 8 else 0.0
        rest = s * k * (1.0 + 0.8 * b)
        results.append((rest * p, bpm, beats, {"salience": s, "prior": p, "consistency": k, "backbeat": b,
                                               "octave_score": rest * po}))
    if not results:
        beats = track_beats(env, feats.sr, top)
        return top, beats, {}
    results.sort(key=lambda r: r[0], reverse=True)
    level = results[0][1]
    best = max((r for r in results if _octave_related(level, r[1])), key=lambda r: r[3]["octave_score"])
    debug = {f"{r[1]:.1f}": {**r[3], "score": r[0]} for r in results}
    debug["harmonic_periods"] = periods
    return best[1], best[2], debug


# ---------------------------------------------------------------------------
# Meter / downbeats
# ---------------------------------------------------------------------------

def _zscore(x: np.ndarray) -> np.ndarray:
    s = np.std(x)
    return (x - np.mean(x)) / s if s > 1e-9 else np.zeros_like(x)


def beat_accent_features(feats: AudioFeatures, beats: np.ndarray) -> dict[str, np.ndarray]:
    """Per-beat accent features used to find bar lines."""
    frames = np.round(beats * feats.sr / HOP).astype(int)
    out: dict[str, np.ndarray] = {}
    out["low"] = np.array([peak_value_near(feats.onset_low, f) for f in frames])
    out["all"] = np.array([peak_value_near(feats.onset_env, f) for f in frames])
    # harmonic / bass change between consecutive beat segments
    bounds = np.concatenate([beats, [beats[-1] + (beats[-1] - beats[-2])]])
    ct = feats.chroma_frame_times
    for name, chroma in (("harm", feats.chroma_treble), ("bass", feats.chroma_bass)):
        seg = sync_segments(chroma, ct, bounds)
        norm = np.linalg.norm(seg, axis=0) + 1e-9
        segn = seg / norm
        change = np.zeros(beats.size)
        if beats.size > 1:
            change[1:] = 1.0 - np.sum(segn[:, 1:] * segn[:, :-1], axis=0)
        energy = norm / (norm.max() or 1.0)
        change = change * np.minimum(1.0, energy / 0.2)  # ignore changes in near-silence
        out[name] = change
    return out


_WEIGHTS = {"harm": 1.0, "bass": 0.8, "low": 0.6, "all": 0.25}


def meter_contrast(feat: dict[str, np.ndarray], m: int) -> tuple[float, int, np.ndarray]:
    """Best (contrast, phase) of accent periodicity m, plus per-phase scores."""
    combined = sum(_WEIGHTS[k] * _zscore(v) for k, v in feat.items())
    idx = np.arange(combined.size)
    scores = np.zeros(m)
    for phase in range(m):
        on = (idx - phase) % m == 0
        if on.sum() == 0 or (~on).sum() == 0:
            continue
        scores[phase] = combined[on].mean() - combined[~on].mean()
    best = int(np.argmax(scores))
    return float(scores[best]), best, scores


def bar_novelty(chroma: np.ndarray, chroma_times: np.ndarray, beats: np.ndarray, width: int) -> np.ndarray:
    """Chroma change at each beat between the ``width`` beats before it and the ``width`` beats from it:
    a bass line changes harmony at bar lines even when it moves every beat."""
    out = np.zeros(beats.size)
    if beats.size < 2:
        return out
    bounds = np.concatenate([beats, [beats[-1] + (beats[-1] - beats[-2])]])
    seg = sync_segments(chroma, chroma_times, bounds)
    energy = np.linalg.norm(seg, axis=0)
    energy = energy / (energy.max() or 1.0)
    for i in range(1, beats.size):
        a = seg[:, max(0, i - width):i].mean(axis=1)
        b = seg[:, i:i + width].mean(axis=1)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 1e-9 and nb > 1e-9:
            out[i] = (1.0 - float(a @ b) / (na * nb)) * min(1.0, energy[i] / 0.2)
    return out


# Bar-line phase, fitted on GuitarSet / Groove MIDI / BabySlakh (CC BY 4.0) excerpts: harmony changes, the
# bass's bar-to-bar change and low onsets mark the "one"; plain onset strength is a weak counter-cue
# (backbeats and pickups are loud).
_PHASE_WEIGHTS = {"harm": 1.0, "bass_bar": 1.0, "low": 1.0, "all": -0.5}


def downbeat_phase(feats: AudioFeatures, beats: np.ndarray, m: int,
                   feat: dict[str, np.ndarray] | None = None) -> int:
    """Index (0..m-1) of the first downbeat among ``beats`` for a bar of ``m`` beats."""
    if m <= 1 or beats.size < 2:
        return 0
    feat = dict(feat) if feat is not None else beat_accent_features(feats, beats)
    feat["bass_bar"] = bar_novelty(feats.chroma_bass, feats.chroma_frame_times, beats, m)
    combined = sum(w * _zscore(feat[k]) for k, w in _PHASE_WEIGHTS.items())
    idx = np.arange(beats.size)
    scores = np.full(m, -np.inf)
    for phase in range(m):
        on = (idx - phase) % m == 0
        if on.any() and (~on).any():
            scores[phase] = combined[on].mean() - combined[~on].mean()
    return int(np.argmax(scores)) if np.isfinite(scores).any() else 0


def subdivision_strengths(feats: AudioFeatures, beats: np.ndarray) -> tuple[float, float]:
    """Mean onset strength at binary (1/2, 1/4, 3/4) vs ternary (1/3, 2/3) beat positions."""
    env = feats.onset_env
    fps = feats.sr / HOP
    bin_vals, ter_vals = [], []
    for a, b in zip(beats[:-1], beats[1:]):
        def at(frac):
            return peak_value_near(env, int(round((a + frac * (b - a)) * fps)), radius=1)
        bin_vals.append(at(0.5) + 0.5 * (at(0.25) + at(0.75)) / 2)
        ter_vals.append((at(1 / 3) + at(2 / 3)) / 2)
    if not bin_vals:
        return 0.0, 0.0
    return float(np.mean(bin_vals)), float(np.mean(ter_vals))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def analyze_rhythm(feats: AudioFeatures, *, prior_center: float = 110.0,
                   time_signature: TimeSignature | None = None, bpm_hint: float | None = None) -> RhythmResult:
    """Estimate tempo, beats, meter and bar lines.

    ``time_signature`` / ``bpm_hint`` let the caller override automatic detection.
    """
    duration = feats.duration
    env = feats.onset_env
    if duration < 1.0 or not np.any(env > 0):
        grid = BeatGrid.from_tempo(120.0, max(duration, 1.0), time_signature or TimeSignature())
        return RhythmResult(grid, 120.0, 0.0, 0.0, "binary")

    cands = estimate_tempo(env, feats.sr, HOP, prior_center=prior_center)
    tempo_conf = 1.0 if len(cands) < 2 else float(1.0 - cands[1].score / (cands[0].score or 1.0) * 0.5)
    tempo_debug: dict = {}
    if bpm_hint:
        bpm0 = bpm_hint
        beats = track_beats(env, feats.sr, bpm0)
    else:
        bpm0, beats, tempo_debug = select_tempo(feats, cands, prior_center)
    if beats.size < 4:
        period = 60.0 / bpm0
        beats = np.arange(0, duration, period)
    period = float(np.median(np.diff(beats)))
    beats = regularize_beats(beats, period)
    raw_beats = beats.copy()

    # ---- meter
    feat = beat_accent_features(feats, beats)
    c3, p3, _ = meter_contrast(feat, 3)
    c4, p4, _ = meter_contrast(feat, 4)
    c2, p2, _ = meter_contrast(feat, 2)
    c6, p6, _ = meter_contrast(feat, 6)
    sub_bin, sub_ter = subdivision_strengths(feats, beats)
    ternary = sub_ter > 1.25 * sub_bin and sub_ter > 0.08
    meter_scores = {"2": c2, "3": c3, "4": c4, "6": c6, "sub_binary": sub_bin, "sub_ternary": sub_ter}
    tempo = 60.0 / float(np.polyfit(np.arange(beats.size), beats, 1)[0])

    if time_signature is not None:
        ts = time_signature
        m = ts.beats_per_bar
        _, phase, _ = meter_contrast(feat, m)
        meter_conf = 1.0
    else:
        if c3 > c4 + 0.15 and c3 > 0.2:
            # triple meter: a fast triple pulse grouped in pairs is really 6/8
            if tempo >= 150 and c6 > 0.6 * c3:
                group_phase = p6 % 3
                beats = beats[group_phase::3]
                feat = beat_accent_features(feats, beats)
                c2b, p2b, _ = meter_contrast(feat, 2)
                c4b, p4b, _ = meter_contrast(feat, 4)
                if c4b >= 0.85 * c2b:
                    ts, m, phase = TimeSignature(12, 8), 4, p4b
                else:
                    ts, m, phase = TimeSignature(6, 8), 2, p2b
                tempo /= 3.0
                meter_conf = float(np.clip(c6 / 2, 0, 1))
            else:
                ts = TimeSignature(9, 8) if ternary else TimeSignature(3, 4)
                m, phase = 3, p3
                meter_conf = float(np.clip((c3 - c4) / 1.5, 0, 1))
        else:
            if ternary:
                if c4 >= 0.85 * c2:
                    ts, m, phase = TimeSignature(12, 8), 4, p4
                else:
                    ts, m, phase = TimeSignature(6, 8), 2, p2
            else:
                ts, m, phase = TimeSignature(4, 4), 4, p4
            meter_conf = float(np.clip((max(c4, c2) - c3) / 1.5, 0, 1))
    # the meter comes from the accent periodicity above; the bar-line phase from its own cues
    phase = downbeat_phase(feats, beats, m, feat)

    completed = complete_beats(beats, duration)
    head = int(np.searchsorted(completed, beats[0] - 1e-9))
    downbeat_index = head + phase
    grid = BeatGrid(completed, m, downbeat_index, ts, duration)
    result = RhythmResult(grid, tempo, tempo_conf, meter_conf, "ternary" if ternary else "binary",
                          cands, meter_scores, raw_beats)
    result.debug = tempo_debug
    return result
