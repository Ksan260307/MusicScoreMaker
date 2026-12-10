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
    tempo_change: tuple[float, float] | None = None  # (BPM at the start, at the end) of a steadily moving tempo
    level_scores: list[tuple[float, float, float]] = field(default_factory=list)  # (bpm, level score, octave score)

    @property
    def time_signature(self) -> TimeSignature:
        return self.grid.time_signature

    def alternative_tempo(self, written: float) -> float | None:
        """The runner-up pulse level as a written tempo (``written`` is the tempo of the chosen level as written):
        when the tempo was wrong and unsure, it was the right one in 33 of 50 recordings (round 6)."""
        if len(self.level_scores) < 2 or self.raw_beats is None or self.raw_beats.size < 2:
            return None
        pulse = 60.0 / float(np.median(np.diff(self.raw_beats)))
        chosen = min(self.level_scores, key=lambda lv: abs(np.log(lv[0] / pulse)))
        other = next(lv for lv in self.level_scores if lv is not chosen)
        return written * other[0] / chosen[0]

    def to_dict(self) -> dict:
        return {"tempo": round(self.tempo, 3), "tempo_confidence": round(self.tempo_confidence, 3),
                "meter_confidence": round(self.meter_confidence, 3), "subdivision": self.subdivision,
                "time_signature": str(self.time_signature),
                "tempo_candidates": [{"bpm": round(c.bpm, 2), "score": round(c.score, 3)}
                                     for c in self.tempo_candidates[:5]],
                "meter_scores": {k: round(v, 3) for k, v in self.meter_scores.items()},
                **({"tempo_change": {"start": round(self.tempo_change[0], 1), "end": round(self.tempo_change[1], 1)}}
                   if self.tempo_change else {}),
                **({"levels": [{"bpm": round(b, 2), "score": round(s, 4), "octave_score": round(o, 4)}
                               for b, s, o in self.level_scores[:6]]} if self.level_scores else {}),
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

# Beat tracking (dynamic programming, librosa): a stiff tracker keeps one steady pulse instead of sliding onto
# the off-beat where the off-beat is played harder (guitar strums, syncopated parts); it runs on a 4x finer
# frame grid, since on the analysis frames (23 ms) a beat period is rarely a whole number of frames and a stiff
# tracker would rather drift than take the one longer step that keeps it in time. The low band (bass, kick,
# low strings) marks the beat more reliably than the full band. Chosen on GuitarSet / Groove / BabySlakh and
# their YouTube-like copies (bench/make_ytlike.py); beat F with tightness 200 on the analysis frames, full
# band -> these settings (with refine_bpm below): GuitarSet 54.4 -> 70.2 %, Groove 67.5 -> 76.1 %,
# BabySlakh 73.4 -> 72.9 %, the copies 49.8 / 63.2 / 71.6 -> 68.0 / 71.2 / 75.1 %. Stiffer still (25600)
# helped the two metronome-timed sets but cost BabySlakh 3 points (its copies 6). The metrical level is chosen
# with a looser tracker (LEVEL_TIGHTNESS on the analysis frames): the backbeat test needs the beats a level
# would get, not ones forced onto a grid.
# A stiff tracker keeps the tempo it is given, so that tempo has to be exact: refine_bpm sharpens the tempo
# candidate (tempogram bins are ~1.5 % apart) on the envelope's autocorrelation, and a song whose tempo moves
# (TEMPO_CHANGE_MIN or more over the excerpt, seen on the looser tracker's beats) gets a tempo curve.
BEAT_TIGHTNESS = 12800.0
LEVEL_TIGHTNESS = 800.0
BEAT_UPSAMPLE = 4
BEAT_LOW_WEIGHT = 0.5
BEAT_REFINE = True
TEMPO_CHANGE_MIN = 0.08


def beat_envelope(feats: AudioFeatures) -> np.ndarray:
    """Onset envelope the beat tracker follows: the full band plus BEAT_LOW_WEIGHT of the low band."""
    if not BEAT_LOW_WEIGHT:
        return feats.onset_env
    env = _zscore(feats.onset_env) + BEAT_LOW_WEIGHT * _zscore(feats.onset_low)
    env = np.maximum(env - np.median(env), 0.0)
    peak = float(env.max()) if env.size else 0.0
    return env / peak if peak > 0 else feats.onset_env


def refine_bpm(env: np.ndarray, sr: int, bpm: float, hop: int = HOP, span: float = 0.04) -> float:
    """The tempo within ``span`` of ``bpm`` whose beat lattice (1..8 periods) best fits the autocorrelation."""
    n = env.size
    fps = sr / hop
    p0 = 60.0 * fps / bpm
    k_max = int(min(8, (0.5 * n) // p0))
    if k_max < 2:
        return bpm
    x = env - env.mean()
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(spec * np.conj(spec), nfft)[:n]
    if ac[0] <= 0:
        return bpm
    periods = p0 * np.linspace(1 - span, 1 + span, 161)
    lags = np.arange(n, dtype=float)
    score = sum(np.interp(k * periods, lags, ac) for k in range(1, k_max + 1))
    return float(60.0 * fps / periods[int(np.argmax(score))])


def _tempo_trend_fit(beats: np.ndarray) -> tuple[float, float, np.ndarray] | None:
    """(slope, intercept, interval mid-points) of the beat period over time if it moves steadily, else None.

    A straight line through the running median of the beat intervals: tracker slips (a single long or short
    step) do not move a running median, a gradual tempo change does.
    """
    from scipy.ndimage import median_filter

    beats = np.asarray(beats, dtype=float)
    if beats.size < 16:
        return None
    ibi = np.diff(beats)
    med = median_filter(ibi, size=9, mode="nearest")
    mid = beats[:-1] + 0.5 * ibi
    slope, icpt = np.polyfit(mid, med, 1)
    first, last = icpt + slope * mid[0], icpt + slope * mid[-1]
    if first <= 0 or last <= 0 or abs(last / first - 1.0) < TEMPO_CHANGE_MIN:
        return None
    resid = med - (icpt + slope * mid)
    if np.std(resid) > 0.5 * abs(last - first):  # no clear trend: wandering, not a tempo change
        return None
    return float(slope), float(icpt), mid


def tempo_trend(beats: np.ndarray) -> tuple[float, float] | None:
    """(BPM at the start, BPM at the end) of a song that speeds up or slows down (TEMPO_CHANGE_MIN or more);
    None if the tempo is steady."""
    fit = _tempo_trend_fit(beats)
    if fit is None:
        return None
    slope, icpt, mid = fit
    return 60.0 / (icpt + slope * mid[0]), 60.0 / (icpt + slope * mid[-1])


def tempo_curve(beats: np.ndarray, n_frames: int, sr: int, hop: int = HOP) -> np.ndarray | None:
    """Per-frame tempo (BPM) of a song that speeds up or slows down, from a loose tracker's beats; None if steady."""
    fit = _tempo_trend_fit(beats)
    if fit is None:
        return None
    slope, icpt, mid = fit
    t = np.clip(np.arange(n_frames) * hop / sr, mid[0], mid[-1])
    return 60.0 / (icpt + slope * t)


def track_beats(onset_env: np.ndarray, sr: int, bpm: float | np.ndarray, hop: int = HOP,
                tightness: float | None = None, upsample: int | None = None) -> np.ndarray:
    """Beat times (s). ``bpm`` is one tempo, or one per envelope frame for a tempo that changes."""
    import librosa

    tightness = BEAT_TIGHTNESS if tightness is None else tightness
    upsample = BEAT_UPSAMPLE if upsample is None else upsample
    if upsample > 1 and onset_env.size > 1:
        n = onset_env.size
        x = np.arange(n * upsample) / upsample
        fine = np.interp(x, np.arange(n), onset_env)
        if np.ndim(bpm):
            bpm = np.interp(x, np.arange(n), bpm)
        fine_hop = hop / upsample
        _, frames = librosa.beat.beat_track(onset_envelope=fine, sr=sr, hop_length=int(round(fine_hop)), bpm=bpm,
                                            tightness=tightness, trim=True, units="frames")
        return np.asarray(frames, dtype=float) * fine_hop / sr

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


def final_beats(feats: AudioFeatures, env: np.ndarray, bpm: float, loose: np.ndarray | None = None) -> np.ndarray:
    """The stiff tracker's beats at the chosen level: an exact tempo, or a tempo curve if the song moves."""
    if not BEAT_REFINE:
        return track_beats(env, feats.sr, bpm)
    if loose is None:
        loose = track_beats(env, feats.sr, bpm, tightness=LEVEL_TIGHTNESS, upsample=1)
    curve = tempo_curve(loose, env.size, feats.sr)
    if curve is not None:
        return track_beats(env, feats.sr, curve)
    return track_beats(env, feats.sr, refine_bpm(env, feats.sr, bpm))


def regularize_beats(beats: np.ndarray, period: float) -> np.ndarray:
    """Fill missing beats (gaps of ~2-4 periods) and drop spurious ones (< 0.6 period).

    In a song whose tempo moves (tempo_trend) the period is the local one (running median of the intervals):
    the song's median period would drop the beats at its fast end as spurious and miss gaps at its slow end.
    """
    from scipy.ndimage import median_filter

    if beats.size < 2:
        return beats
    local = None
    if tempo_trend(beats) is not None:
        local = median_filter(np.diff(beats), size=9, mode="nearest")
        times = beats[:-1]
    out = [float(beats[0])]
    for t in beats[1:]:
        gap = t - out[-1]
        if local is not None:
            period = float(local[min(local.size - 1, max(0, int(np.searchsorted(times, out[-1], side="right")) - 1))])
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
    benv = beat_envelope(feats)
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
        beats = track_beats(benv, feats.sr, bpm, tightness=LEVEL_TIGHTNESS, upsample=1)
        b = backbeat_score(feats, beats) if beats.size >= 8 else 0.0
        rest = s * k * (1.0 + 0.8 * b)
        results.append((rest * p, bpm, beats, {"salience": s, "prior": p, "consistency": k, "backbeat": b,
                                               "octave_score": rest * po}))
    if not results:
        beats = final_beats(feats, benv, top)
        return top, beats, {}
    results.sort(key=lambda r: r[0], reverse=True)
    level = results[0][1]
    best = max((r for r in results if _octave_related(level, r[1])), key=lambda r: r[3]["octave_score"])
    debug = {f"{r[1]:.1f}": {**r[3], "score": r[0]} for r in results}
    debug["harmonic_periods"] = periods
    return best[1], final_beats(feats, benv, best[1], best[2]), debug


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

# How clear the evidence must be before leaving 4/4 (fitted on GuitarSet, Groove and BabySlakh, which are
# almost all in 4/4, while keeping every synthetic 3/4, 6/8, 12/8 and 9/8 test song right):
#   triple meter: the 3-beat accent contrast must beat the 4-beat one by this much (synthetic waltzes: > 1.3)
#   compound meter: onsets at 1/3 and 2/3 of the beat this many times stronger than at 1/2 and 1/4
#   (swung eighths reach 2-5 and are written in 4/4; the 6/8 drum takes of Groove: 6.5-8, synthetic: > 28)
# Meter accuracy: GuitarSet 80.3 -> 96.1 %, Groove 88 -> 95 %.
TRIPLE_MARGIN = 0.6
TERNARY_RATIO = 6.0
# a triple pulse faster than this, grouped in pairs, is the eighth-note pulse of 6/8 (150 itself stays 3/4)
COMPOUND_MIN_PULSE = 151.0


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


# Second pass, once notes, drums and chords are known (fitted on the same three datasets: the cue weights
# were chosen on two of them and checked on the third, each in turn; downbeat F with beats and meter as
# estimated, held-out set: BabySlakh 59.2 -> 62.5 %, Groove 26.2 -> 30.2 %, GuitarSet 24.2 -> 27.1 %).
# Kick and crash hits, low notes and chord changes start bars; the treble's half-bar change marks where
# the harmony moves. Audio cues alone did not carry over to the held-out set.
_BAR_WEIGHTS = {"harm": 1.5, "bass": -0.5, "low": 1.0, "all": -0.5, "bass_bar": 0.5, "harm_half": 2.0,
                "low_note": 1.5, "kick": 2.0, "crash": 2.0, "chord_change": 0.5}


def _near_count(times, beats: np.ndarray, tol: float) -> np.ndarray:
    """Number of event times within ``tol`` seconds of each beat (each event counts for its nearest beat)."""
    out = np.zeros(beats.size)
    times = np.asarray(list(times), dtype=float)
    if times.size == 0 or beats.size == 0:
        return out
    # the nearest beat by a sorted search (an events x beats distance table is large for a whole song);
    # on a tie the earlier beat, as argmin would pick
    k = np.clip(np.searchsorted(beats, times), 1, max(1, beats.size - 1))
    left = np.clip(k - 1, 0, beats.size - 1)
    right = np.clip(k, 0, beats.size - 1)
    j = np.where(np.abs(times - beats[right]) < np.abs(times - beats[left]), right, left)
    near = np.abs(times - beats[j]) < tol
    np.add.at(out, j[near], 1.0)
    return out


def refine_downbeat(feats: AudioFeatures, grid: BeatGrid, *, low_note_onsets=(), kick_times=(),
                    crash_times=(), chord_starts=()) -> int:
    """Downbeat index into ``grid.beat_times`` from audio cues plus the transcribed notes, drums and chords."""
    m = grid.beats_per_bar
    allb = np.asarray(grid.beat_times, dtype=float)
    inside = np.flatnonzero((allb >= 0) & (allb < feats.duration))
    if m <= 1 or inside.size < 2 * m:
        return grid.downbeat_index
    first = int(inside[0])
    beats = allb[inside]
    feat = beat_accent_features(feats, beats)
    feat["bass_bar"] = bar_novelty(feats.chroma_bass, feats.chroma_frame_times, beats, m)
    feat["harm_half"] = bar_novelty(feats.chroma_treble, feats.chroma_frame_times, beats, max(1, m // 2))
    feat["low_note"] = _near_count(low_note_onsets, beats, 0.05)
    feat["kick"] = _near_count(kick_times, beats, 0.05)
    feat["crash"] = _near_count(crash_times, beats, 0.05)
    feat["chord_change"] = _near_count(chord_starts, beats, 0.1)
    combined = sum(w * _zscore(feat[k]) for k, w in _BAR_WEIGHTS.items())
    idx = np.arange(beats.size)
    scores = np.array([combined[(idx - p) % m == 0].mean() - combined[(idx - p) % m != 0].mean()
                       for p in range(m)])
    return first + int(np.argmax(scores))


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

def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def tempo_confidence(levels: list[tuple[float, float, float]], tempo: float) -> float:
    """Chance that the tempo is right (not its double or half): from how far the chosen pulse level beats the next
    one and how close the tempo is to the usual ~110 BPM. A logistic fit on GuitarSet, Groove and BabySlakh:
    held-out AUROC 0.75-0.80, against 0.54-0.92 for the old ratio of the tempo candidates (round 6)."""
    if not levels:
        return 0.5
    margin = levels[0][1] - (levels[1][1] if len(levels) > 1 else 0.0)
    near = -abs(np.log2(max(tempo, 1e-6) / 110.0))
    return _sigmoid(1.33 + 0.552 * (margin - 0.253) / 0.185 + 0.806 * (near + 0.286) / 0.216)


def meter_confidence(ts: TimeSignature, c2: float, c3: float, c4: float, c6: float) -> float:
    """How sure the time signature is, in two bands. On GuitarSet, Groove and BabySlakh a 4/4 was right in 600 of
    609 recordings and anything else in 0 of 30 (those sets have few songs in 3 or 6), so 4/4 gets 0.95 and the
    rest 0-0.4 by their accent margin. AUROC 0.75-1.00 against 0.28-0.57 for the old margin, which was highest
    where it was wrong (round 6). Within 4/4 the margin said nothing (grading it by the margin: 0.64-1.00)."""
    if ts.numerator in (3, 9):
        margin = c3 - max(c4, c2)
    elif ts.numerator in (6, 12):
        margin = c6 / 2
    else:
        margin = max(c4, c2) - c3
    if (ts.numerator, ts.denominator) == (4, 4):
        return 0.95
    return 0.4 * float(np.clip(margin / 1.5, 0.0, 1.0))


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
        beats = final_beats(feats, beat_envelope(feats), bpm0)
        tempo_conf = 1.0  # the tempo was given
    else:
        bpm0, beats, tempo_debug = select_tempo(feats, cands, prior_center)
    levels = sorted(((float(k), float(v["score"]), float(v["octave_score"])) for k, v in tempo_debug.items()
                     if isinstance(v, dict) and "score" in v), key=lambda x: -x[1])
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
    ternary = sub_ter > TERNARY_RATIO * sub_bin and sub_ter > 0.08
    meter_scores = {"2": c2, "3": c3, "4": c4, "6": c6, "sub_binary": sub_bin, "sub_ternary": sub_ter}
    tempo = 60.0 / float(np.polyfit(np.arange(beats.size), beats, 1)[0])

    if time_signature is not None:
        ts = time_signature
        m = ts.beats_per_bar
        _, phase, _ = meter_contrast(feat, m)
        meter_conf = 1.0
    else:
        if c3 > c4 + TRIPLE_MARGIN and c3 > 0.2:
            # triple meter: a fast triple pulse grouped in pairs is really 6/8
            if tempo >= COMPOUND_MIN_PULSE and c6 > 0.6 * c3:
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
    if not bpm_hint:
        tempo_conf = tempo_confidence(levels, tempo)
    if time_signature is None:
        meter_conf = meter_confidence(ts, c2, c3, c4, c6)

    completed = complete_beats(beats, duration)
    head = int(np.searchsorted(completed, beats[0] - 1e-9))
    downbeat_index = head + phase
    grid = BeatGrid(completed, m, downbeat_index, ts, duration)
    result = RhythmResult(grid, tempo, tempo_conf, meter_conf, "ternary" if ternary else "binary",
                          cands, meter_scores, raw_beats)
    result.debug = tempo_debug
    result.level_scores = levels
    result.tempo_change = tempo_trend(raw_beats)
    return result
