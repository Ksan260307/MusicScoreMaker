"""Drum transcription: onset detection + per-onset spectral classification.

For each detected onset the energy *increase* (post-onset minus pre-onset) is
measured in five bands. The shape of that onset spectrum, the absolute band
levels and the decay time of the high band separate

  kick    — gain concentrated below 150 Hz
  snare   — broadband gain with a body (150-2000 Hz) and mid-weighted noise
  hi-hat  — gain concentrated above 6 kHz, fast decay
  open hi-hat / crash — hi-hat-like onsets whose high band keeps ringing
                        (decay time ~0.1-0.3 s / > 0.3 s)

Several instruments may be reported for one onset (kick + hi-hat). Hi-hats
masked by a snare are restored when the surrounding hi-hat pattern is regular.
Works best on a separated drum stem (Demucs or the HPSS percussive part).

By default the onsets are classified by a small neural network
(``models/drum_mlp.json``, trained by ``bench/train_drum_model.py`` on the
Groove MIDI Dataset and BabySlakh — both CC BY 4.0 — plus synthetic kits)
from the same per-onset measurements and a coarse onset spectrum; the
hand-written rules above remain available (``DrumParams(classifier="rules")``)
and are used when the model file is missing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..model import DrumHit
from .features import HOP, SR, AudioFeatures

BANDS = ((20, 150), (150, 400), (400, 2000), (2000, 6000), (6000, 11025))
LOW, BODY1, BODY2, PRES, HIGH = range(5)


@dataclass
class DrumParams:
    delta: float = 0.07  # peak-picking threshold on the normalised onset envelope
    min_gap: float = 0.045  # minimum time between onsets (s)
    kick_share: float = 0.30
    snare_body_share: float = 0.18
    tilt_snare: float = 0.42  # gain 2-6k / 6-11k above this -> snare-like noise
    hat_share: float = 0.45
    min_strength: float = 0.08  # ignore onsets weaker than this (relative to the loudest)
    min_rise_db: float = 6.0  # a band takes part in an onset if it rises this much ...
    band_range_db: float = 24.0  # ... and is within this range of the band's loud onsets
    floor_db: float = -55.0  # ... and above this level (relative to the global maximum)
    hat_on_kick_db: float = -28.0  # high band vs low band level for a hi-hat on a kick
    open_tau: float = 0.12  # high-band decay time constants (s): closed < open_tau <= open < crash_tau
    crash_tau: float = 0.32
    tom_min_hz: float = 80.0  # noise-free low/body onsets pitched above this are toms, below are kicks
    fill_hats: bool = True  # restore hi-hats masked by snares inside regular hi-hat patterns
    detect_toms: bool = True
    kick_range_db: float = 24.0  # kicks must be within this range of the loudest low-band onsets
    snare_on_kick_db: float = -31.0  # 2-6 kHz vs low band level for a snare played together with a kick
    snare_min_tau: float = 0.05  # ... whose noise decays slower than a beater click / closed hi-hat
    max_swell_db: float = 4.5  # onsets still growing by this much 60-110 ms later are fade-ins, not hits
    ride_max_gap: float = 0.75  # ringing cymbals repeated this closely (3+ in a row) are a ride pattern
    classifier: str = "model"  # model (learned from recorded kits, falls back to rules) | rules
    approximate: bool = False  # the input is a percussive part that still contains note attacks

    @classmethod
    def for_approximate_stem(cls) -> "DrumParams":
        """Settings for a percussive part that still contains note attacks (builtin HPSS)."""
        return cls(detect_toms=False, kick_range_db=12.0, approximate=True)


@dataclass
class _OnsetStats:
    frames: np.ndarray
    gains: np.ndarray  # (n, 5) linear amplitude gain
    level: np.ndarray  # (n, 5) post-onset level in dB re. global max
    rise: np.ndarray  # (n, 5) post - pre in dB
    tau: np.ndarray  # (n,) high-band decay time constant (s)
    pitch: np.ndarray  # (n,) dominant frequency 30-400 Hz shortly after the onset (Hz)
    strength: np.ndarray  # (n,) 0..1
    swell: np.ndarray | None = None  # (n,) dB the strongest rising band still grows 60-110 ms after the onset


def _onset_frames(feats: AudioFeatures, params: DrumParams) -> np.ndarray:
    import librosa

    env = np.maximum.reduce([feats.onset_env, feats.onset_low, feats.onset_high])
    wait = max(1, int(params.min_gap * feats.sr / HOP))
    if env.size < 8 or not np.any(env > 0):
        return np.zeros(0, dtype=int)
    return np.asarray(librosa.util.peak_pick(env, pre_max=2, post_max=2, pre_avg=6, post_avg=6,
                                             delta=params.delta, wait=wait), dtype=int)


def onset_stats(feats: AudioFeatures, params: DrumParams | None = None) -> _OnsetStats:
    params = params or DrumParams()
    fps = feats.sr / HOP
    S, freqs = feats.logmel
    amp = 10 ** (S / 20.0)
    n_frames = amp.shape[1]
    rows = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS]
    band_amp = np.stack([amp[r].mean(axis=0) for r in rows])  # (5, frames)
    frames = _onset_frames(feats, params)
    n = frames.size
    gains = np.zeros((n, 5))
    level = np.full((n, 5), -80.0)
    rise = np.zeros((n, 5))
    tau = np.zeros(n)
    pitch = np.zeros(n)
    swell = np.zeros(n)
    mag, sfreq = feats.stft_mag, feats.stft_freqs
    low_rows = (sfreq >= 30) & (sfreq <= 400)
    for i, f in enumerate(frames):
        # frames are centred (window +-4 frames): pre = windows ending before the onset
        a0, a1 = max(0, f - 6), max(0, f - 3)
        b0, b1 = f, min(n_frames, f + 3)
        pre = band_amp[:, a0:a1].mean(axis=1) if a1 > a0 else np.zeros(5)
        post = band_amp[:, b0:b1].mean(axis=1) if b1 > b0 else np.zeros(5)
        gains[i] = np.maximum(0.0, post - pre)
        level[i] = 20 * np.log10(post + 1e-4)
        rise[i] = 20 * np.log10((post + 1e-4) / (pre + 1e-4))
        # decay of the high band until just before the next onset (window is +-4 frames)
        nxt = frames[i + 1] if i + 1 < n else n_frames
        k = min(int(0.15 * fps), nxt - f - 5, n_frames - 1 - f)
        if k >= 3:
            peak = band_amp[HIGH, b0:b1].max()
            ratio = np.clip(band_amp[HIGH, f + k] / (peak + 1e-9), 1e-4, 0.999)
            tau[i] = (k / fps) / -np.log(ratio)
        # a percussive attack peaks at once; a fade-in keeps growing
        # (compared with the peak of the first ~50 ms: onsets are often found a little early)
        c0, c1 = f + 6, min(n_frames, f + 12, nxt - 2)
        if c1 - c0 >= 2:
            k_dom = int(np.argmax(gains[i]))
            attack = band_amp[k_dom, f:min(n_frames, f + 5, max(f + 1, nxt - 2))].max()
            swell[i] = 20 * np.log10((band_amp[k_dom, c0:c1].mean() + 1e-4) / (attack + 1e-4))
        seg = mag[low_rows, min(n_frames - 1, f + 4):min(n_frames, f + 9)]
        if seg.size:
            pitch[i] = float(sfreq[low_rows][np.argmax(seg.mean(axis=1))])
    env = np.maximum.reduce([feats.onset_env, feats.onset_low, feats.onset_high])
    strength = np.array([env[max(0, f - 1):f + 2].max() for f in frames]) if n else np.zeros(0)
    if n:
        strength = strength / (np.percentile(strength, 98) + 1e-9)
    return _OnsetStats(frames, gains, level, rise, tau, pitch, strength, swell)


def _regular_period(times: np.ndarray) -> float | None:
    if times.size < 4:
        return None
    ioi = np.diff(np.sort(times))
    ioi = ioi[(ioi > 0.07) & (ioi < 1.0)]
    if ioi.size < 3:
        return None
    p = float(np.median(ioi))
    return p if np.mean(np.abs(ioi - p) < 0.2 * p) >= 0.5 else None


N_FEATURE_BANDS = 16  # coarse onset spectrum: 128 mel bands averaged into 16 groups
MODEL_CLASSES = ("kick", "snare", "hihat", "tom", "cymbal")
MODEL_PATH = Path(__file__).with_name("models") / "drum_mlp.json"


def onset_features(feats: AudioFeatures, st: _OnsetStats, approximate: bool = False) -> np.ndarray:
    """(n_onsets, 68) feature matrix for the drum classifier.

    Per 16 mel groups: rise over the pre-onset level, level re. the group's loud frames and the decay
    60-130 ms later (dB); then the five-band rise / level / gain shares, log decay time, log low pitch,
    onset strength, swell and the approximate-stem flag.
    """
    S, _ = feats.logmel
    n_frames = S.shape[1]
    groups = np.array_split(np.arange(S.shape[0]), N_FEATURE_BANDS)
    G = np.stack([S[g].mean(axis=0) for g in groups])
    gmax = np.percentile(G, 99, axis=1) if n_frames else np.zeros(N_FEATURE_BANDS)
    rows = []
    for i, f in enumerate(st.frames):
        pre = G[:, max(0, f - 6):max(1, f - 3)].mean(axis=1)
        post = G[:, f:min(n_frames, f + 3)].mean(axis=1)
        late = G[:, min(n_frames - 1, f + 6):min(n_frames, f + 12)].mean(axis=1) if f + 7 < n_frames else post
        share = st.gains[i] / (st.gains[i].sum() + 1e-12)
        swell = st.swell[i] if st.swell is not None else 0.0
        rows.append(np.concatenate([post - pre, post - gmax, late - post, st.rise[i], st.level[i], share,
                                    [np.log(st.tau[i] + 1e-3), np.log(st.pitch[i] + 20.0), st.strength[i], swell,
                                     float(approximate)]]))
    return np.array(rows, dtype=np.float64).reshape(len(rows), 3 * N_FEATURE_BANDS + 20)


class DrumModel:
    """One-hidden-layer perceptron: features -> independent probabilities of the five classes."""

    def __init__(self, d: dict):
        self.classes = tuple(d["classes"])
        self.mean = np.asarray(d["mean"], dtype=np.float64)
        self.std = np.asarray(d["std"], dtype=np.float64)
        self.w1 = np.asarray(d["w1"], dtype=np.float64)
        self.b1 = np.asarray(d["b1"], dtype=np.float64)
        self.w2 = np.asarray(d["w2"], dtype=np.float64)
        self.b2 = np.asarray(d["b2"], dtype=np.float64)
        self.thresholds = np.asarray(d.get("thresholds", [0.5] * len(self.classes)), dtype=np.float64)
        self.info = {k: v for k, v in d.items() if k not in ("mean", "std", "w1", "b1", "w2", "b2")}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros((0, len(self.classes)))
        h = np.maximum(0.0, ((X - self.mean) / self.std) @ self.w1 + self.b1)
        z = np.clip(h @ self.w2 + self.b2, -40, 40)
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict:
        return {**self.info, "classes": list(self.classes), "mean": self.mean.tolist(), "std": self.std.tolist(),
                "w1": self.w1.tolist(), "b1": self.b1.tolist(), "w2": self.w2.tolist(), "b2": self.b2.tolist(),
                "thresholds": self.thresholds.tolist()}


@lru_cache(maxsize=1)
def drum_model() -> DrumModel | None:
    try:
        return DrumModel(json.loads(MODEL_PATH.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError):
        return None


def _band_activity(st: _OnsetStats, params: DrumParams, floor: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(active (n, 5), ref (5,)): a band takes part in an onset if it rises clearly and is not far
    below that band's loud onsets (and, with ``floor``, above an absolute level)."""
    ref = np.zeros(5)
    for k in range(5):
        cand = st.level[st.rise[:, k] >= params.min_rise_db, k]
        ref[k] = np.percentile(cand, 90) if cand.size else st.level[:, k].max()
    active = (st.rise >= params.min_rise_db) & (st.level >= ref - params.band_range_db)
    if floor:
        active &= st.level >= params.floor_db
    return active, ref


def _onset_gate(st: _OnsetStats, params: DrumParams, active: np.ndarray) -> np.ndarray:
    """Onsets worth classifying: strong enough, with a band that rises, and not a fade-in."""
    swell = st.swell if st.swell is not None else np.zeros(st.frames.size)
    return (st.strength >= params.min_strength) & active.any(axis=1) & (swell < params.max_swell_db)


HAT_ON_SNARE_PROB = 0.9  # a hi-hat on a kick / snare needs this much confidence, or a hi-hat pattern through it


def _model_labels(feats: AudioFeatures, st: _OnsetStats, params: DrumParams) -> list[set[str]]:
    model = drum_model()
    probs = model.predict_proba(onset_features(feats, st, params.approximate))
    # no absolute level floor: the model has learnt quiet recordings too (the floor keeps the rules
    # from reading noise as hits), while a band must still rise clearly against the loud hits
    active, _ = _band_activity(st, params, floor=False)
    gate = _onset_gate(st, params, active)
    fps = feats.sr / HOP
    labels: list[set[str]] = []
    prob: list[dict[str, float]] = []
    for i in range(st.frames.size):
        pr = dict(zip(model.classes, probs[i]))
        lab = {c for c, th in zip(model.classes, model.thresholds) if pr[c] >= th} if gate[i] else set()
        if not params.detect_toms:
            lab.discard("tom")
        if "hihat" in lab and st.tau[i] >= params.crash_tau:  # still ringing after 0.3 s: a cymbal
            lab.discard("hihat")
            lab.add("cymbal")
        labels.append(lab)
        prob.append(pr)
    _confirm_hats_on_hits(labels, prob, st.frames / fps)
    return labels


def _confirm_hats_on_hits(labels: list[set[str]], prob: list[dict[str, float]], times: np.ndarray) -> None:
    """Recorded grooves usually have a hi-hat on the kicks and snares, so the model leans towards adding
    one to every hit. Keep it only when it is certain or when a regular hi-hat pattern runs through it;
    and a hi-hat on the snares half-way between the pattern's hats (eighths over a backbeat, or a snare
    between off-beat hats) only when the kicks there carry one too: a kick and a hat are easy to tell
    apart, a snare's rattle and a hat are not."""
    hat_only = np.array([t for t, lab in zip(times, labels) if "hihat" in lab and not lab & {"snare", "kick"}])
    period = _regular_period(hat_only)
    if period is None:
        for lab, pr in zip(labels, prob):
            if "hihat" in lab and lab & {"snare", "kick"} and pr["hihat"] < HAT_ON_SNARE_PROB:
                lab.discard("hihat")
        return
    tol = max(0.035, 0.12 * period)

    def nearest(t: float) -> float:
        return float(np.min(np.abs(hat_only - t)))

    def on_grid(t: float) -> int:
        return sum(bool(np.any(np.abs(hat_only - (t + k * period)) < tol * abs(k))) for k in (-2, -1, 1, 2))

    def half_way(t: float) -> bool:
        return abs(nearest(t) - period / 2) < tol and on_grid(t + period / 2) >= 2

    kicks_between = [pr["hihat"] for t, lab, pr in zip(times, labels, prob)
                     if "kick" in lab and "snare" not in lab and half_way(t)]
    kicks_have_hats = bool(np.mean(np.array(kicks_between) >= 0.5) >= 0.5) if kicks_between else None
    for t, lab, pr in zip(times, labels, prob):
        if "hihat" not in lab or not lab & {"snare", "kick"}:
            continue
        if "snare" in lab and "kick" not in lab and kicks_have_hats is False and half_way(t):
            lab.discard("hihat")
        elif pr["hihat"] < HAT_ON_SNARE_PROB and on_grid(t) < 3:
            lab.discard("hihat")


def _rule_labels(st: _OnsetStats, params: DrumParams, fps: float) -> list[set[str]]:
    """Hand-written classifier (band shares, tilt, decay): labels kick / snare / hat / tom per onset."""
    n = st.frames.size
    active, ref = _band_activity(st, params)
    gate = _onset_gate(st, params, active)

    kick_ok = st.level[:, LOW] >= ref[LOW] - params.kick_range_db

    share = st.gains / (st.gains.sum(axis=1, keepdims=True) + 1e-12)
    tilt = st.gains[:, PRES] / (st.gains[:, HIGH] + 1e-12)
    labels: list[set[str]] = []
    for i in range(n):
        lab: set[str] = set()
        if gate[i]:
            sh = share[i]
            body = sh[BODY1] + sh[BODY2]
            ringing = st.tau[i] >= params.open_tau
            is_kick = sh[LOW] >= params.kick_share and active[i, LOW] and kick_ok[i]
            noise = sh[PRES] + sh[HIGH]
            is_snare = (body >= params.snare_body_share or sh[PRES] >= 0.25) and tilt[i] >= params.tilt_snare \
                and (body + sh[PRES]) >= 0.35 and noise >= 0.15 and active[i, BODY1:HIGH].any()
            is_tom = params.detect_toms and noise < 0.12 and sh[LOW] + body >= 0.8 and st.pitch[i] >= params.tom_min_hz \
                and active[i, LOW:PRES].any()
            if is_tom:
                is_kick = False
            if is_kick and is_snare and sh[LOW] > body + sh[PRES]:
                is_snare = False  # kick click, not a snare
            if is_snare and ringing and body < params.snare_body_share and sh[HIGH] + sh[PRES] >= 0.6:
                is_snare = False  # broadband ringing cymbal (crash / ride), not a snare
            # a cymbal struck again while still ringing rises only a little over its own wash
            high_active = active[i, HIGH] or (ringing and st.rise[i, HIGH] >= params.min_rise_db / 2
                                              and sh[HIGH] >= 0.6 and st.strength[i] >= 0.4
                                              and st.level[i, HIGH] >= ref[HIGH] - params.band_range_db)
            is_hat = (sh[HIGH] + (sh[PRES] if ringing else 0.0)) >= params.hat_share and not is_snare \
                and high_active and (tilt[i] < params.tilt_snare or ringing)
            if not (is_kick or is_tom or is_snare or is_hat) and noise >= 0.3 and sh[HIGH] >= 0.25 \
                    and active[i, HIGH] and tilt[i] >= 0.6 * params.tilt_snare:
                if body >= params.snare_body_share and st.tau[i] >= params.snare_min_tau:
                    # snare body and noise brighter than a snare's: a snare and a hi-hat together
                    is_snare = is_hat = True
                elif tilt[i] < params.tilt_snare and not ringing:
                    is_hat = True  # a closed hi-hat over a pitched attack
            if is_kick:
                lab.add("kick")
            if is_tom:
                lab.add("tom")
            if is_snare:
                lab.add("snare")
            if is_hat:
                lab.add("hat")
        labels.append(lab)

    # snares played together with a kick: a snare-tilted noise burst, loud relative to the kick, that
    # decays slower than the beater click
    for i, lab in enumerate(labels):
        if "kick" in lab and "snare" not in lab and active[i, PRES] and tilt[i] >= params.tilt_snare \
                and st.level[i, PRES] - st.level[i, LOW] >= params.snare_on_kick_db \
                and params.snare_min_tau <= st.tau[i] < params.open_tau:
            lab.add("snare")
            lab.discard("hat")

    # a crash struck together with a snare: the snare's noise dies quickly, so a long ringing high band
    # means a cymbal is there as well
    for i, lab in enumerate(labels):
        if "snare" in lab and "hat" not in lab and active[i, HIGH] and st.tau[i] >= params.crash_tau:
            lab.add("hat")

    # hi-hats played together with a kick: the high band must be loud relative to the kick
    hat_only = [i for i, lab in enumerate(labels) if lab == {"hat"}]
    hat_ref = float(np.median(st.level[hat_only, HIGH])) if hat_only else ref[HIGH]
    for i, lab in enumerate(labels):
        if lab == {"kick"} and active[i, HIGH] and st.level[i, HIGH] >= hat_ref - 12.0 \
                and st.level[i, HIGH] - st.level[i, LOW] >= params.hat_on_kick_db:
            lab.add("hat")

    # hi-hats masked by a snare: restore them inside a regular hi-hat pattern
    if params.fill_hats:
        hat_times = np.array([st.frames[i] / fps for i, lab in enumerate(labels) if "hat" in lab])
        period = _regular_period(hat_times)
        if period is not None:
            tol = max(0.035, 0.12 * period)
            for i, lab in enumerate(labels):
                if "snare" in lab and "hat" not in lab and active[i, HIGH]:
                    t = st.frames[i] / fps
                    # the pattern runs through the snare: 3 of the 4 neighbouring hi-hats are there
                    found = sum(bool(np.any(np.abs(hat_times - (t + k * period)) < tol * abs(k))) for k in (-2, -1, 1, 2))
                    if found >= 3:
                        lab.add("hat")

    return labels


def transcribe_drums(y: np.ndarray, sr: int = SR, params: DrumParams | None = None,
                     feats: AudioFeatures | None = None) -> list[DrumHit]:
    """Transcribe a drum stem (use ``DrumParams.for_approximate_stem()`` for an HPSS part)."""
    params = params or DrumParams()
    if feats is None:
        y = np.asarray(y, dtype=np.float32)
        if y.size:
            y = y - float(np.mean(y))  # a DC offset would turn the padding below into a step
        # pad so that a hit at t=0 can still be detected as an onset peak
        pad = int(0.1 * sr)
        y = np.concatenate([np.zeros(pad, dtype=np.float32), y])
        hits = transcribe_drums(y, sr, params, AudioFeatures(y, sr))
        offset = pad / sr
        return [DrumHit(max(0.0, h.time - offset), h.instrument, h.velocity) for h in hits]
    fps = feats.sr / HOP
    st = onset_stats(feats, params)
    n = st.frames.size
    if n == 0:
        return []

    if params.classifier == "model" and drum_model() is not None:
        labels = _model_labels(feats, st, params)
    else:
        labels = _rule_labels(st, params, fps)

    # velocity: level of the instrument's main band relative to that instrument's loud hits
    # (reference -> 100; -10 dB -> 46, +3 dB -> 126), so accents and ghost notes stand out
    band_of = {"kick": [LOW], "tom": [LOW, BODY1], "snare": [BODY1, PRES], "hat": [HIGH], "hihat": [HIGH],
               "cymbal": [PRES, HIGH]}
    inst_ref = {}
    for name, bands in band_of.items():
        lv = [st.level[i, bands].max() for i in range(n) if name in labels[i]]
        if lv:
            inst_ref[name] = float(np.percentile(lv, 90))

    def velocity(name: str, i: int) -> int:
        lvl = st.level[i, band_of[name]].max()
        return int(np.clip(round(100 * 10 ** ((lvl - inst_ref[name]) / 30.0)), 1, 127))

    hits: list[DrumHit] = []
    for i, f in enumerate(st.frames):
        if not labels[i]:
            continue
        t = float(f / fps)
        if "kick" in labels[i]:
            hits.append(DrumHit(t, "kick", velocity("kick", i)))
        if "tom" in labels[i]:
            p = st.pitch[i]
            inst = "tom_low" if p < 110 else ("tom_mid" if p < 155 else "tom_high")
            hits.append(DrumHit(t, inst, velocity("tom", i)))
        if "snare" in labels[i]:
            hits.append(DrumHit(t, "snare", velocity("snare", i)))
        if "hat" in labels[i]:
            if st.tau[i] >= params.crash_tau:
                inst = "crash"
            elif st.tau[i] >= params.open_tau:
                inst = "hihat_open"
            else:
                inst = "hihat"
            hits.append(DrumHit(t, inst, velocity("hat", i)))
        if "hihat" in labels[i]:  # model labels: hi-hat and cymbal are separate classes
            inst = "hihat_open" if st.tau[i] >= params.open_tau else "hihat"
            hits.append(DrumHit(t, inst, velocity("hihat", i)))
        if "cymbal" in labels[i]:
            hits.append(DrumHit(t, "crash", velocity("cymbal", i)))
    return _mark_ride_patterns(hits, params.ride_max_gap)


def _mark_ride_patterns(hits: list[DrumHit], max_gap: float, min_run: int = 3) -> list[DrumHit]:
    """Ringing cymbals struck in a quick regular run are a ride (or crash used as a ride) pattern."""
    idx = [i for i, h in enumerate(hits) if h.instrument == "crash"]
    run: list[int] = []

    def flush() -> None:
        if len(run) >= min_run:
            for j in run:
                hits[j] = DrumHit(hits[j].time, "ride", hits[j].velocity)

    for i in idx:
        if run and hits[i].time - hits[run[-1]].time > max_gap:
            flush()
            run = []
        run.append(i)
    flush()
    return hits
