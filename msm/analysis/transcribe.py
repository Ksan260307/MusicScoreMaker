"""Note transcription.

Engines
-------
``basic_pitch``  Polyphonic, instrument-agnostic neural model (Spotify basic-pitch,
                 Apache-2.0). Only its ONNX weights are used; windowing and note
                 decoding are re-implemented here (no TensorFlow dependency).
``pyin``         Monophonic f0 tracking (probabilistic YIN) + note segmentation.
                 Best for vocals, bass and lead lines.
``nmf``          Fallback polyphonic transcriber: CQT + fixed harmonic templates +
                 NMF activations + hysteresis note tracking. No model download needed.
"""

from __future__ import annotations

import importlib.util
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..model import NoteEvent
from ..theory import midi_to_hz
from .features import HOP, SR, AudioFeatures


@dataclass
class TranscribeParams:
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3  # frame posterior that keeps a note sounding
    min_note_s: float = 0.058
    min_pitch: int = 21
    max_pitch: int = 108
    melodia_trick: bool = True  # also take notes without a detected onset from the leftover frame energy
    energy_tol: int = 11


# Polyphonic parts (accompaniment stems, an unseparated recording): notes without an onset are mostly
# resonances and bleed there (note F: GuitarSet 77.1 -> 78.6 %, BabySlakh stems 36.0 -> 37.5 %). A melody
# or bass line keeps them: soft attacks (organ, voice) often have no onset peak.
HARMONY_PARAMS = TranscribeParams(melodia_trick=False)
# An unseparated recording (a solo guitar) is clean enough for a stricter frame threshold
# (GuitarSet 78.6 -> 79.9 %); separated stems are not (BabySlakh 37.5 -> 35.7 % at 0.4).
SOLO_PARAMS = TranscribeParams(melodia_trick=False, frame_threshold=0.4)


# ---------------------------------------------------------------------------
# basic-pitch (ONNX)
# ---------------------------------------------------------------------------

BP_SR = 22050
BP_HOP = 256
BP_WINDOW = BP_SR * 2 - BP_HOP  # 43844 samples
BP_OVERLAP_FRAMES = 30
BP_OVERLAP = BP_OVERLAP_FRAMES * BP_HOP  # 7680
BP_STEP = BP_WINDOW - BP_OVERLAP  # 36164
BP_FRAMES_PER_WINDOW = 172
BP_KEEP = BP_FRAMES_PER_WINDOW - BP_OVERLAP_FRAMES  # 142
BP_MIDI_OFFSET = 21


def basic_pitch_model_path() -> Path | None:
    spec = importlib.util.find_spec("basic_pitch")
    if spec is None or not spec.submodule_search_locations:
        return None
    p = Path(list(spec.submodule_search_locations)[0]) / "saved_models" / "icassp_2022" / "nmp.onnx"
    return p if p.exists() else None


class BasicPitchModel:
    _instance: "BasicPitchModel | None" = None
    _lock = threading.Lock()

    def __init__(self, path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        names = [o.name for o in self.session.get_outputs()]
        # basic-pitch output order: contour=:0, note=:1, onset=:2
        self.out_names = {"note": "StatefulPartitionedCall:1", "onset": "StatefulPartitionedCall:2",
                          "contour": "StatefulPartitionedCall:0"}
        if not all(v in names for v in self.out_names.values()):  # pragma: no cover - unexpected model
            raise RuntimeError(f"unexpected basic-pitch outputs: {names}")

    @classmethod
    def get(cls) -> "BasicPitchModel | None":
        with cls._lock:
            if cls._instance is None:
                path = basic_pitch_model_path()
                if path is None:
                    return None
                try:
                    cls._instance = cls(path)
                except Exception:  # pragma: no cover
                    return None
            return cls._instance

    @staticmethod
    def available() -> bool:
        if basic_pitch_model_path() is None:
            return False
        return importlib.util.find_spec("onnxruntime") is not None

    def infer(self, y: np.ndarray, batch: int = 8) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Run the model. Returns posteriors (frames x bins) and frame times (s)."""
        y = np.asarray(y, dtype=np.float32)
        n = y.size
        padded = np.concatenate([np.zeros(BP_OVERLAP // 2, dtype=np.float32), y])
        starts = list(range(0, padded.size, BP_STEP)) or [0]
        wins = np.zeros((len(starts), BP_WINDOW, 1), dtype=np.float32)
        for i, s in enumerate(starts):
            seg = padded[s:s + BP_WINDOW]
            wins[i, : seg.size, 0] = seg
        outs: dict[str, list[np.ndarray]] = {"note": [], "onset": [], "contour": []}
        keys = ["note", "onset", "contour"]
        for b in range(0, len(starts), batch):
            x = wins[b:b + batch]
            try:
                res = self.session.run([self.out_names[k] for k in keys], {self.input_name: x})
            except Exception:
                res = None
            if res is None:  # model without dynamic batch: one window at a time
                parts = [self.session.run([self.out_names[k] for k in keys], {self.input_name: x[i:i + 1]})
                         for i in range(x.shape[0])]
                res = [np.concatenate([p[j] for p in parts]) for j in range(3)]
            for k, r in zip(keys, res):
                outs[k].append(r)
        half = BP_OVERLAP_FRAMES // 2
        post = {k: np.concatenate(v)[:, half:-half, :].reshape(-1, np.concatenate(v).shape[-1]) for k, v in outs.items()}
        j = np.arange(post["note"].shape[0])
        times = ((j // BP_KEEP) * BP_STEP + (j % BP_KEEP) * BP_HOP) / BP_SR
        keep = times < n / BP_SR
        return {k: v[keep] for k, v in post.items()}, times[keep]


def _infer_onsets(onsets: np.ndarray, frames: np.ndarray, n_diff: int = 2) -> np.ndarray:
    diffs = []
    for k in range(1, n_diff + 1):
        app = np.concatenate([np.zeros((k, frames.shape[1])), frames])
        diffs.append(app[k:, :] - app[:-k, :])
    fd = np.min(diffs, axis=0)
    fd[fd < 0] = 0
    fd[:n_diff, :] = 0
    m = np.max(fd)
    if m > 0:
        fd = np.max(onsets) * fd / m
    return np.maximum(onsets, fd)


def decode_notes(frames: np.ndarray, onsets: np.ndarray, times: np.ndarray, params: TranscribeParams,
                 midi_offset: int = BP_MIDI_OFFSET) -> list[NoteEvent]:
    """Posteriorgrams -> notes (port of basic-pitch ``output_to_notes_polyphonic``)."""
    from scipy.signal import argrelmax

    frames = frames.copy()
    onsets = onsets.copy()
    n_frames, n_bins = frames.shape
    if n_frames < 3:
        return []
    lo = max(0, params.min_pitch - midi_offset)
    hi = min(n_bins, params.max_pitch - midi_offset + 1)
    frames[:, :lo] = 0
    onsets[:, :lo] = 0
    frames[:, hi:] = 0
    onsets[:, hi:] = 0
    onsets = _infer_onsets(onsets, frames)
    dt = float(np.median(np.diff(times))) if times.size > 1 else BP_HOP / BP_SR
    min_len = max(1, int(round(params.min_note_s / dt)))
    thr, ftr, tol = params.onset_threshold, params.frame_threshold, params.energy_tol

    peak = np.zeros_like(onsets)
    idx = argrelmax(onsets, axis=0)
    peak[idx] = onsets[idx]
    on_t, on_f = np.where(peak >= thr)
    order = np.argsort(-on_t, kind="stable")  # backwards in time
    remaining = frames.copy()
    events: list[tuple[int, int, int, float]] = []
    for t0, f in zip(on_t[order], on_f[order]):
        if t0 >= n_frames - 1:
            continue
        i, k = t0 + 1, 0
        while i < n_frames - 1 and k < tol:
            k = k + 1 if remaining[i, f] < ftr else 0
            i += 1
        i -= k
        if i - t0 <= min_len:
            continue
        remaining[t0:i, max(0, f - 1):f + 2] = 0
        events.append((int(t0), int(i), int(f + midi_offset), float(np.mean(frames[t0:i, f]))))

    if params.melodia_trick:
        while True:
            flat = int(np.argmax(remaining))
            t_mid, f = divmod(flat, n_bins)
            if remaining[t_mid, f] <= ftr:
                break
            remaining[t_mid, f] = 0
            i, k = t_mid + 1, 0
            while i < n_frames - 1 and k < tol:
                k = k + 1 if remaining[i, f] < ftr else 0
                remaining[i, max(0, f - 1):f + 2] = 0
                i += 1
            i_end = i - 1 - k
            i, k = t_mid - 1, 0
            while i > 0 and k < tol:
                k = k + 1 if remaining[i, f] < ftr else 0
                remaining[i, max(0, f - 1):f + 2] = 0
                i -= 1
            i_start = i + 1 + k
            if i_end - i_start <= min_len:
                continue
            events.append((int(i_start), int(i_end), int(f + midi_offset), float(np.mean(frames[i_start:i_end, f]))))

    notes = []
    for s, e, p, amp in events:
        e = min(e, n_frames - 1)
        notes.append(NoteEvent(float(times[s]), float(times[e]), p, int(np.clip(round(127 * amp), 1, 127)),
                               float(amp)))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


# Basic Pitch writes notes on the equal-tempered semitones of A = 440 Hz: a recording tuned this far away
# (in semitones; old recordings, tape speed, a band tuned by ear) is first moved onto them by resampling, as the
# chroma (AudioFeatures.cqt_mag) and pYIN already are
TUNING_CORRECTION_MIN = 0.15
TUNING_CORRECTION = True
# How much the spectral peaks agree on one tuning (the length of their mean phasor on the semitone circle,
# 0..1). The "tuning" of drums is noise: drum-only Groove copies 0.01-0.13, music with pitched instruments
# 0.24-0.90 (GuitarSet, BabySlakh; bench/make_ytlike.py copies). Below it the recording is taken as in tune:
# correcting a drum recording's noise moved the few notes found in its drums and with them a bar line.
TUNING_MIN_AGREEMENT = 0.2


def tuning_and_agreement(y: np.ndarray, sr: int) -> tuple[float, float]:
    """(deviation from A = 440 Hz in semitones, -0.5..0.5, as librosa.estimate_tuning; how much the spectral
    peaks agree on it, 0..1); (0, 0) when it cannot be measured."""
    import librosa

    try:
        pitch, mag = librosa.piptrack(y=np.asarray(y, dtype=np.float32), sr=sr, n_fft=2048)
        has = pitch > 0
        if not has.any():
            return 0.0, 0.0
        freqs = pitch[(mag >= np.median(mag[has])) & has]
        t = float(librosa.pitch_tuning(freqs, resolution=0.01, bins_per_octave=12))
        agreement = float(np.abs(np.mean(np.exp(2j * np.pi * 12 * np.log2(freqs / 440.0)))))
    except Exception:  # pragma: no cover - silent or too short input
        return 0.0, 0.0
    return (t, agreement) if np.isfinite(t) and np.isfinite(agreement) else (0.0, 0.0)


def estimate_tuning(y: np.ndarray, sr: int) -> float:
    """Deviation from A = 440 Hz in semitones (-0.5..0.5); 0 when it cannot be measured or the recording has
    no clear tuning (TUNING_MIN_AGREEMENT: drums)."""
    t, agreement = tuning_and_agreement(y, sr)
    return t if agreement >= TUNING_MIN_AGREEMENT else 0.0


def transcribe_basic_pitch(y: np.ndarray, sr: int = SR, params: TranscribeParams | None = None,
                           raw: bool = False, tuning: float | None = None) -> list[NoteEvent]:
    """basic-pitch transcription + ghost-harmonic removal + onset-aware fragment merging.

    ``tuning``: the recording's deviation from A = 440 Hz in semitones (None: estimated); see TUNING_CORRECTION.
    """
    import librosa

    params = params or TranscribeParams()
    model = BasicPitchModel.get()
    if model is None:
        raise RuntimeError("basic-pitch model is not available")
    y = np.asarray(y, dtype=np.float32)
    if sr != BP_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=BP_SR, res_type="soxr_hq")
    stretch = 1.0
    if TUNING_CORRECTION:
        t = estimate_tuning(y, BP_SR) if tuning is None else float(tuning)
        if abs(t) >= TUNING_CORRECTION_MIN:
            # played back slower by 2^(t/12), the recording sounds t semitones lower: on A = 440 Hz
            stretch = 2.0 ** (t / 12.0)
    if stretch != 1.0:
        post, times = model.infer(librosa.resample(y, orig_sr=BP_SR, target_sr=BP_SR * stretch, res_type="soxr_hq"))
        times = times / stretch
    else:
        post, times = model.infer(y)
    notes = decode_notes(post["note"], post["onset"], times, params)
    if raw:
        return notes
    notes = remove_ghost_harmonics(notes)
    onsets = detect_onsets(y, BP_SR)
    notes = merge_fragments(notes, onset_frames=set(onsets.tolist()))
    return refine_onsets(notes, onsets)


def refine_onsets(notes: list[NoteEvent], onsets: np.ndarray, snap: float = 0.03,
                  max_delay: float = 0.12) -> list[NoteEvent]:
    """Align note starts with audio onsets.

    A start within ``snap`` of an onset is moved onto it; a start with no onset
    nearby but one shortly after (within ``max_delay``) is moved forward — the
    pitch posteriorgram of low notes often rises before the actual attack.
    Notes without any onset nearby (legato, slides) are left unchanged.
    """
    if not notes or onsets.size == 0:
        return notes
    on = np.sort(np.asarray(onsets, dtype=float))
    out: list[NoteEvent] = []
    for n in notes:
        d = on - n.start
        near = np.abs(d) <= snap
        start = n.start
        if near.any():
            start = float(on[near][np.argmin(np.abs(d[near]))])
        else:
            later = (d > snap) & (d <= max_delay)
            if later.any():
                start = float(on[later][0])
        if start < n.end - 0.04:
            n = NoteEvent(start, n.end, n.pitch, n.velocity, n.confidence)
        out.append(n)
    out.sort(key=lambda x: (x.start, x.pitch))
    return out


# ---------------------------------------------------------------------------
# pYIN monophonic
# ---------------------------------------------------------------------------

@dataclass
class MonoParams:
    min_pitch: int = 36
    max_pitch: int = 84
    frame_length: int = 2048
    min_note_s: float = 0.06
    voiced_prob: float = 0.25
    silence_db: float = 45.0  # frames this far below the loudest frame are unvoiced
    change_semitones: float = 0.6
    change_frames: int = 3
    onset_split: bool = True


def transcribe_mono(y: np.ndarray, sr: int = SR, params: MonoParams | None = None,
                    feats: AudioFeatures | None = None, tuning: float | None = None) -> list[NoteEvent]:
    """Monophonic transcription with pYIN f0 + onset-aware segmentation."""
    import librosa
    from scipy.ndimage import median_filter

    params = params or MonoParams()
    y = np.asarray(y, dtype=np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
        sr = SR
    if y.size < params.frame_length or not np.any(y):
        return []
    feats = feats or AudioFeatures(y, sr)
    tuning = feats.tuning_estimate if tuning is None else tuning
    fmin = midi_to_hz(params.min_pitch - 0.5)
    fmax = midi_to_hz(params.max_pitch + 0.5)
    frame_length = params.frame_length
    # pYIN needs >= 2 periods of fmin in a frame
    while frame_length < 2.2 * sr / fmin and frame_length < 8192:
        frame_length *= 2
    f0, voiced, vprob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length, hop_length=HOP,
                                     center=True, fill_na=np.nan, resolution=0.1, max_transition_rate=40.0,
                                     n_thresholds=50)
    n = f0.size
    times = np.arange(n) * HOP / sr
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=HOP, center=True)[0][:n]
    rms_db = 20 * np.log10(np.maximum(rms, 1e-8))
    loud = rms_db > rms_db.max() - params.silence_db
    midi = 69 + 12 * np.log2(np.where(np.isfinite(f0), f0, 1.0) / 440.0) - tuning
    ok = voiced & (vprob >= params.voiced_prob) & loud & np.isfinite(f0)
    midi = np.where(ok, midi, np.nan)
    # nan-aware median smoothing (5 frames)
    filled = np.where(ok, midi, 0.0)
    sm = median_filter(filled, size=5, mode="nearest")
    midi_s = np.where(ok, np.where(np.abs(sm - midi) < 1.0, sm, midi), np.nan)

    onset_frames: set[int] = set()
    if params.onset_split:
        env = feats.onset_env
        pk = librosa.util.peak_pick(env, pre_max=2, post_max=2, pre_avg=8, post_avg=8, delta=0.07, wait=4)
        onset_frames = {int(p) for p in pk}

    notes: list[NoteEvent] = []
    min_frames = max(2, int(round(params.min_note_s * sr / HOP)))

    def close(start: int, end: int):
        if end - start < min_frames:
            return
        seg = midi_s[start:end]
        seg = seg[np.isfinite(seg)]
        if seg.size == 0:
            return
        pitch = int(round(float(np.median(seg))))
        if not (params.min_pitch <= pitch <= params.max_pitch):
            return
        vel = float(np.max(rms[start:end]))
        notes.append(NoteEvent(float(times[start]), float(times[min(end, n - 1)]), pitch,
                               int(np.clip(40 + 87 * vel / (rms.max() + 1e-9), 1, 127)),
                               float(np.nanmean(vprob[start:end]))))

    start = None
    center = None
    dev_count = 0
    t = 0
    while t < n:
        v = midi_s[t]
        if not np.isfinite(v):
            if start is not None:
                # tolerate a 1-frame dropout
                if t + 1 < n and np.isfinite(midi_s[t + 1]) and abs(midi_s[t + 1] - center) < params.change_semitones:
                    t += 1
                    continue
                close(start, t)
                start, center, dev_count = None, None, 0
            t += 1
            continue
        if start is None:
            start, center, dev_count = t, v, 0
            t += 1
            continue
        frames_in = t - start
        if abs(v - center) > params.change_semitones:
            dev_count += 1
            if dev_count >= params.change_frames:
                split = t - dev_count + 1
                close(start, split)
                start, center, dev_count = split, float(np.nanmedian(midi_s[split:t + 1])), 0
        else:
            dev_count = 0
            # running estimate of the note centre (robust to vibrato)
            center = float(np.nanmedian(midi_s[start:t + 1])) if frames_in < 40 else center
            if t in onset_frames and frames_in >= min_frames:
                close(start, t)
                start, center = t, v
        t += 1
    if start is not None:
        close(start, n)
    return merge_fragments(notes, onset_frames={times[i] for i in onset_frames if i < n} if onset_frames else set())


# ---------------------------------------------------------------------------
# NMF fallback (polyphonic)
# ---------------------------------------------------------------------------

def _harmonic_templates(n_bins: int, fmin_midi: float, bpo: int, pitches: np.ndarray, n_harm: int = 12) -> np.ndarray:
    W = np.zeros((n_bins, pitches.size))
    bins = np.arange(n_bins)
    for j, p in enumerate(pitches):
        for h in range(1, n_harm + 1):
            m = p + 12 * np.log2(h)
            b = (m - fmin_midi) * bpo / 12.0
            if b >= n_bins - 1:
                break
            W[:, j] += (1.0 / h ** 0.8) * np.exp(-0.5 * ((bins - b) / 0.7) ** 2)
    W /= np.linalg.norm(W, axis=0, keepdims=True) + 1e-9
    return W


def transcribe_nmf(y: np.ndarray, sr: int = SR, params: TranscribeParams | None = None,
                   iterations: int = 40) -> list[NoteEvent]:
    import librosa

    params = params or TranscribeParams()
    y = np.asarray(y, dtype=np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
        sr = SR
    feats = AudioFeatures(y, sr)
    tuning = feats.tuning_estimate
    bpo = 36
    fmin_midi = 21.0
    n_bins = 290
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP * 2, fmin=midi_to_hz(fmin_midi), n_bins=n_bins,
                           bins_per_octave=bpo, tuning=tuning * bpo / 12.0))
    V = C / (C.max() or 1.0) + 1e-9
    pitches = np.arange(max(21, params.min_pitch), min(108, params.max_pitch) + 1)
    W = _harmonic_templates(n_bins, fmin_midi, bpo, pitches)
    H = np.full((pitches.size, V.shape[1]), 0.1)
    lam = 0.02
    Wt1 = W.sum(axis=0)[:, None]
    for _ in range(iterations):  # KL-divergence multiplicative updates with L1 sparsity
        WH = W @ H + 1e-9
        H *= (W.T @ (V / WH)) / (Wt1 + lam)
    act = H / (H.max() or 1.0)
    times = np.arange(act.shape[1]) * HOP * 2 / sr
    # frame-wise relative threshold: keep pitches near the frame maximum
    frame_max = act.max(axis=0, keepdims=True)
    rel = act / (frame_max + 1e-9)
    on_mask = (act > 0.12) & (rel > 0.35)
    off_mask = (act > 0.06) & (rel > 0.2)
    notes: list[NoteEvent] = []
    min_frames = max(2, int(round(params.min_note_s * sr / (HOP * 2))))
    for j, p in enumerate(pitches):
        a = act[j]
        t = 0
        n = a.size
        while t < n:
            if on_mask[j, t]:
                s = t
                peak = a[t]
                t += 1
                while t < n and off_mask[j, t]:
                    # re-attack: a clear rise after a dip starts a new note
                    if a[t] > 1.6 * a[t - 1] and a[t] > 0.2 and t - s >= min_frames:
                        break
                    peak = max(peak, a[t])
                    t += 1
                if t - s >= min_frames:
                    notes.append(NoteEvent(float(times[s]), float(times[min(t, n - 1)]), int(p),
                                           int(np.clip(30 + 97 * peak, 1, 127)), float(peak)))
            else:
                t += 1
    notes.sort(key=lambda x: (x.start, x.pitch))
    return remove_ghost_harmonics(notes)


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------

def merge_fragments(notes: list[NoteEvent], gap: float = 0.05, onset_frames: set[float] | None = None,
                    onset_tol: float = 0.035, short: float = 0.09) -> list[NoteEvent]:
    """Join same-pitch notes separated by a tiny gap unless an audio onset re-articulates them.

    ``onset_frames`` are onset times (s) detected in the audio; when None every
    contiguous fragment is merged. Weak fragments shorter than ``short`` that
    touch a same-pitch note are treated as its smeared attack or release tail.
    """
    if not notes:
        return []
    notes = sorted(notes, key=lambda n: (n.pitch, n.start))
    out: list[NoteEvent] = []
    onset_times = np.array(sorted(onset_frames)) if onset_frames else np.array([])
    for n in notes:
        if out and out[-1].pitch == n.pitch and n.start - out[-1].end <= gap:
            prev = out[-1]
            overlapping = n.start < prev.end - 0.02  # duplicate detection of the same note
            has_onset = bool(onset_times.size) and bool(np.any(np.abs(onset_times - n.start) < onset_tol))
            weak_tail = n.duration < short and n.velocity < prev.velocity and prev.duration > 3 * n.duration
            weak_lead = prev.duration < short and prev.velocity < 0.7 * n.velocity
            if overlapping or not has_onset or weak_tail:
                prev.end = max(prev.end, n.end)
                prev.velocity = max(prev.velocity, n.velocity)
                continue
            if weak_lead:  # premature fragment before the real onset: drop it
                out[-1] = NoteEvent(n.start, n.end, n.pitch, n.velocity, n.confidence)
                continue
        out.append(NoteEvent(n.start, n.end, n.pitch, n.velocity, n.confidence))
    out.sort(key=lambda n: (n.start, n.pitch))
    return out


def detect_onsets(y: np.ndarray, sr: int = SR, feats: AudioFeatures | None = None, delta: float = 0.07) -> np.ndarray:
    """Onset times (s) from the aligned spectral-flux envelope."""
    import librosa

    feats = feats or AudioFeatures(y, sr)
    env = feats.onset_env
    pk = librosa.util.peak_pick(env, pre_max=2, post_max=2, pre_avg=8, post_avg=8, delta=delta, wait=3)
    return np.asarray(pk, dtype=float) * HOP / feats.sr


GHOST_INTERVALS = (12, 19, 24, 28, 31, 36)


def remove_ghost_harmonics(notes: list[NoteEvent], ratio: float = 0.65) -> list[NoteEvent]:
    """Drop quiet notes at harmonic intervals above a louder simultaneous note.

    Only the notes GHOST_INTERVALS below a note that start before it (+30 ms) and still sound when it starts
    can explain it: they are looked up per pitch in start order, with the running latest end telling where
    no earlier note can reach (a whole piece no longer compares every pair of notes).
    """
    import bisect

    if len(notes) < 2:
        return notes
    by_pitch: dict[int, list[NoteEvent]] = {}
    for m in sorted(notes, key=lambda m: m.start):
        by_pitch.setdefault(m.pitch, []).append(m)
    starts = {p: [m.start for m in seq] for p, seq in by_pitch.items()}
    reach = {p: np.maximum.accumulate([m.end for m in seq]) for p, seq in by_pitch.items()}

    def ghost(n: NoteEvent) -> bool:
        for iv in GHOST_INTERVALS:
            p = n.pitch - iv
            seq = by_pitch.get(p)
            if not seq:
                continue
            j = bisect.bisect_right(starts[p], n.start + 0.03) - 1
            while j >= 0 and reach[p][j] > n.start:
                m = seq[j]
                ov = min(n.end, m.end) - max(n.start, m.start)
                if m is not n and ov > 0.6 * n.duration and n.velocity < ratio * m.velocity:
                    return True
                j -= 1
        return False

    return [n for n in notes if not ghost(n)]


def clean_notes(notes: list[NoteEvent], min_duration: float = 0.05, min_velocity: int = 1) -> list[NoteEvent]:
    out = [n for n in notes if n.duration >= min_duration and n.velocity >= min_velocity]
    # resolve same-pitch overlaps (truncate the earlier note)
    out.sort(key=lambda n: (n.pitch, n.start))
    for a, b in zip(out, out[1:]):
        if a.pitch == b.pitch and a.end > b.start:
            a.end = max(a.start + 0.01, b.start)
    out.sort(key=lambda n: (n.start, n.pitch))
    return out


def monophonize(notes: list[NoteEvent], mode: str = "top", skip_inner: bool = True) -> list[NoteEvent]:
    """Reduce to one note at a time ("top" = melody, "bottom" = bass, "loud" = most salient).

    skip_inner: for polyphonic sources, ignore notes that start under a sustained outer
    note (inner voices). Use False for a source that is monophonic by nature (a separated
    vocal or bass stem), where a new onset always replaces the sounding note.
    """
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    out: list[NoteEvent] = []
    i = 0
    while i < len(ordered):
        group = [ordered[i]]
        j = i + 1
        while j < len(ordered) and ordered[j].start - ordered[i].start < 0.04:
            group.append(ordered[j])
            j += 1
        if mode == "top":
            pick = max(group, key=lambda n: (n.pitch, n.velocity))
        elif mode == "bottom":
            pick = min(group, key=lambda n: (n.pitch, -n.velocity))
        else:
            pick = max(group, key=lambda n: (n.velocity, n.duration))
        pick = NoteEvent(pick.start, pick.end, pick.pitch, pick.velocity, pick.confidence)
        if out and out[-1].end > pick.start:
            prev = out[-1]
            if skip_inner and mode == "top" and pick.pitch < prev.pitch and prev.end - pick.start > 0.5 * pick.duration:
                i = j  # inner note under a sustained melody note: skip
                continue
            if skip_inner and mode == "bottom" and pick.pitch > prev.pitch and prev.end - pick.start > 0.5 * pick.duration:
                i = j
                continue
            prev.end = max(prev.start + 0.02, pick.start)
        out.append(pick)
        i = j
    return out


def extract_line(notes: list[NoteEvent], mode: str = "top", monophonic_source: bool = True) -> list[NoteEvent]:
    """One melodic line (``mode`` top/bottom/loud) from transcribed notes.

    For a source that is monophonic by nature (a separated vocal or bass stem),
    simultaneous notes at harmonic intervals above a note can only be overtones,
    so they are removed even when they are almost as loud as the fundamental
    (organ-like or bright timbres). For lines derived from polyphonic material
    use ``monophonic_source=False``.
    """
    if monophonic_source:
        notes = remove_ghost_harmonics(notes, ratio=1.15)
    return monophonize(notes, mode)


def available_engines() -> dict[str, bool]:
    return {"basic_pitch": BasicPitchModel.available(), "pyin": True, "nmf": True}


def transcribe_poly(y: np.ndarray, sr: int = SR, params: TranscribeParams | None = None,
                    engine: str = "auto") -> tuple[list[NoteEvent], str]:
    """Polyphonic transcription with the best available engine. Returns (notes, engine)."""
    params = params or TranscribeParams()
    if engine in ("auto", "basic_pitch") and BasicPitchModel.available():
        try:
            return clean_notes(transcribe_basic_pitch(y, sr, params), params.min_note_s), "basic_pitch"
        except Exception:
            if engine == "basic_pitch":
                raise
    return clean_notes(transcribe_nmf(y, sr, params), params.min_note_s), "nmf"
