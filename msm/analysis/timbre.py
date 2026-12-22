"""Which instrument plays a track: timbre features of its notes and a small learned classifier.

The separated stems are not instruments (Demucs' "other" holds pianos, guitars, strings and pads alike;
without Demucs everything pitched is one "harmonic" part), so each transcribed note is looked at in the
audio it came from: the strengths of its partials (k · f0, k = 1..10) at the loudest moment, how fast it
starts and dies away (struck and plucked notes decay, bowed and blown ones hold), how the high partials
decay against the low ones, vibrato, inharmonicity (stiff piano strings stretch the partials) and the
noise of the attack, plus its pitch, length, loudness and how many notes sound with it.

``models/timbre_mlp.json`` (trained by ``bench/train_timbre_model.py`` on GuitarSet, MAESTRO and
BabySlakh) turns these into probabilities of :data:`FAMILIES`; a track's instrument is the family that
explains most of its notes. Without the model file nothing is estimated (the stem decides, as before).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..model import NoteEvent

MODEL_PATH = Path(__file__).with_name("models") / "timbre_mlp.json"
FAMILIES = ("keyboard", "organ", "guitar", "strings", "brass", "wind", "synth", "bass")
FAMILY_LABELS = {"keyboard": "ピアノ", "organ": "オルガン", "guitar": "ギター", "strings": "ストリングス",
                 "brass": "金管", "wind": "木管", "synth": "シンセ", "bass": "ベース", "voice": "ボーカル"}
# the catalog instrument a family is written for (msm/instruments.py)
FAMILY_INSTRUMENT = {"keyboard": "piano", "organ": "piano", "synth": "piano", "guitar": "guitar",
                     "strings": "violin", "brass": "trumpet", "wind": "flute", "bass": "bass", "voice": "voice"}

N_FFT = 4096
HOP = 512
PARTIALS = 10
MAX_NOTE_S = 1.0
MAX_NOTES = 400  # notes looked at per track (spread over the track)
# a bass line taken from an accompaniment is that instrument's own low notes when bass is this unlikely
# (derived bass lines of GuitarSet / MAESTRO 0.10-0.24, 10-90 %; of BabySlakh band mixes 0.23-0.39) and the
# accompaniment is clearly one instrument (GuitarSet / MAESTRO 0.57-0.88; band mixes 0.34-0.54)
OWN_BASS_MAX = 0.25
SOLO_MIN_CONFIDENCE = 0.55
FEATURE_NAMES = (
    *(f"p{k}_rel" for k in range(2, 9)), "centroid", "odd_even", "attack_s", "decay_db_s", "hf_decay_diff",
    "vibrato_cents", "inharm_cents", "onset_noise", "pitch", "log_dur", "polyphony", "level_rel", "short",
)


# ----------------------------------------------------------------------------- features
@dataclass
class Spectrum:
    """Magnitude STFT of a stem, computed for the frames a note needs (a whole song's would be large)."""

    y: np.ndarray
    sr: int

    @classmethod
    def of(cls, y: np.ndarray, sr: int) -> "Spectrum":
        y = np.asarray(y, dtype=np.float32)
        if y.size < N_FFT:
            y = np.pad(y, (0, N_FFT - y.size))
        return cls(y, sr)

    @property
    def n_frames(self) -> int:
        return 1 + (self.y.size - N_FFT) // HOP

    def block(self, a: int, b: int) -> np.ndarray:
        """Magnitudes of frames a..b-1: (N_FFT // 2 + 1, b - a)."""
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(a, b)[:, None]
        frames = self.y[idx] * _WINDOW[None, :]
        return np.abs(np.fft.rfft(frames, axis=1)).T.astype(np.float32)

    def frame(self, t: float) -> int:
        return int(round(t * self.sr / HOP))


_WINDOW = np.hanning(N_FFT).astype(np.float32)


def _db(x) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.asarray(x, dtype=np.float64), 1e-7))


def _slope(values_db: np.ndarray, dt: float) -> float:
    if values_db.size < 3:
        return 0.0
    t = np.arange(values_db.size) * dt
    return float(np.polyfit(t, values_db, 1)[0])


def note_features(spec: Spectrum, notes: list[NoteEvent], context: list[NoteEvent] | None = None) -> np.ndarray:
    """One row of :data:`FEATURE_NAMES` per note (notes whose fundamental is out of reach get NaN rows).

    ``context``: all the notes of the track (polyphony is counted among them), when ``notes`` is a sample.
    """
    out = np.full((len(notes), len(FEATURE_NAMES)), np.nan, dtype=np.float64)
    if not notes:
        return out
    sr = spec.sr
    n_bins, n_frames = N_FFT // 2 + 1, spec.n_frames
    bin_hz = sr / N_FFT
    dt = HOP / sr
    ctx = notes if context is None else context
    onsets = np.array([n.start for n in ctx])
    sorted_on = np.sort(onsets)
    ends = np.array([n.end for n in ctx])
    levels = []
    for i, n in enumerate(notes):
        f0 = 440.0 * 2 ** ((n.pitch - 69) / 12)
        if f0 < 25 or f0 > sr / 2 - 50:
            continue
        a = max(0, spec.frame(n.start) - 1)
        length = min(n.end - n.start, MAX_NOTE_S)
        b = min(n_frames, spec.frame(n.start + length) + 2)
        if b - a < 3:
            continue
        mag = spec.block(a, b)
        cols = np.arange(b - a)
        amps = np.zeros((PARTIALS, b - a))
        freqs = np.full((PARTIALS, b - a), np.nan)
        for k in range(1, PARTIALS + 1):
            c = k * f0 / bin_hz
            if c >= n_bins - 2:
                break
            w = max(2, int(round(0.03 * c)))
            lo, hi = max(1, int(c) - w), min(n_bins - 1, int(c) + w + 1)
            seg = mag[lo:hi]
            j = np.argmax(seg, axis=0)
            amps[k - 1] = seg[j, cols]
            # parabolic interpolation of the peak bin
            jj = lo + j
            left = mag[np.maximum(jj - 1, 0), cols]
            mid = mag[jj, cols]
            right = mag[np.minimum(jj + 1, n_bins - 1), cols]
            den = left - 2 * mid + right
            off = np.where(np.abs(den) > 1e-9, 0.5 * (left - right) / np.where(np.abs(den) > 1e-9, den, 1), 0.0)
            freqs[k - 1] = (jj + np.clip(off, -0.5, 0.5)) * bin_hz
        total = amps.sum(axis=0)
        if total.max() <= 1e-6:
            continue
        p = int(np.argmax(total))
        peak = amps[:, p]
        pdb = _db(peak)
        rel = np.clip(pdb[1:8] - pdb[0], -60.0, 30.0)
        ks = np.arange(1, PARTIALS + 1)
        centroid = float((ks * peak).sum() / max(peak.sum(), 1e-9))
        odd = peak[2::2].sum()  # k = 3, 5, 7, 9
        even = peak[1::2].sum()  # k = 2, 4, 6, 8, 10
        odd_even = float(np.clip(_db(odd) - _db(even), -30, 30))
        start_frame = max(0, spec.frame(n.start) - a)
        attack = max(0, p - start_frame) * dt
        tail = slice(p, None)
        decay = float(np.clip(_slope(_db(total[tail]), dt), -200, 60))
        lo_part = _db(amps[0:2, tail].sum(axis=0))
        hi_part = _db(amps[3:, tail].sum(axis=0))
        hf = float(np.clip(_slope(hi_part, dt) - _slope(lo_part, dt), -200, 200))
        # vibrato: the strongest low partial's frequency over the held part, in cents
        kk = int(np.argmax(peak[:3]))
        fr = freqs[kk, p:]
        fr = fr[np.isfinite(fr) & (fr > 0)]
        vib = float(np.std(1200 * np.log2(fr / np.median(fr)))) if fr.size >= 4 else 0.0
        # inharmonicity: how far partials 4..8 sit above k · f1 (cents)
        f1 = freqs[0, p]
        inh = []
        for k in range(4, 9):
            fk = freqs[k - 1, p]
            if np.isfinite(fk) and np.isfinite(f1) and f1 > 0 and fk > 0 and pdb[k - 1] > pdb.max() - 40:
                inh.append(1200 * np.log2(fk / (k * f1)))
        inharm = float(np.clip(np.median(inh), -60, 60)) if inh else 0.0
        # attack noise: energy at the onset frame outside the partials (100 Hz .. 8 kHz)
        band = mag[int(100 / bin_hz):int(8000 / bin_hz), min(start_frame, b - a - 1)]
        frame_e = float((band ** 2).sum())
        harm_e = float((amps[:, min(start_frame, b - a - 1)] ** 2).sum())
        noise = float(np.clip(10 * np.log10(max(frame_e - harm_e, 1e-12) / max(frame_e, 1e-12)), -40, 0))
        # how many notes sound with this one
        lo_i = np.searchsorted(sorted_on, n.start - 0.03)
        hi_i = np.searchsorted(sorted_on, n.start + 0.03)
        poly = (hi_i - lo_i) + int(np.sum((onsets < n.start - 0.03) & (ends > n.start + 0.05)))
        level = float(_db(total[p]))
        levels.append((i, level))
        out[i, :7] = rel
        out[i, 7:] = (centroid, odd_even, min(attack, 0.5), decay, hf, min(vib, 100.0), inharm, noise,
                      n.pitch / 100.0, float(np.log(max(n.end - n.start, 0.03))), min(poly, 8) / 6.0, 0.0,
                      float((n.end - n.start) < 0.15))
    if levels:
        med = float(np.median([v for _, v in levels]))
        for i, v in levels:
            out[i, FEATURE_NAMES.index("level_rel")] = np.clip((v - med) / 20.0, -3, 3)
    return out


# ----------------------------------------------------------------------------- model
class TimbreModel:
    """One-hidden-layer perceptron: note features -> probabilities of :data:`FAMILIES` (softmax)."""

    def __init__(self, d: dict):
        self.classes = tuple(d["classes"])
        self.mean = np.asarray(d["mean"], dtype=np.float64)
        self.std = np.asarray(d["std"], dtype=np.float64)
        self.w1 = np.asarray(d["w1"], dtype=np.float64)
        self.b1 = np.asarray(d["b1"], dtype=np.float64)
        self.w2 = np.asarray(d["w2"], dtype=np.float64)
        self.b2 = np.asarray(d["b2"], dtype=np.float64)
        self.info = {k: v for k, v in d.items() if k not in ("mean", "std", "w1", "b1", "w2", "b2")}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros((0, len(self.classes)))
        h = np.maximum(0.0, ((X - self.mean) / self.std) @ self.w1 + self.b1)
        z = h @ self.w2 + self.b2
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def to_dict(self) -> dict:
        return {**self.info, "classes": list(self.classes), "mean": self.mean.tolist(), "std": self.std.tolist(),
                "w1": self.w1.tolist(), "b1": self.b1.tolist(), "w2": self.w2.tolist(), "b2": self.b2.tolist()}


@lru_cache(maxsize=1)
def timbre_model() -> TimbreModel | None:
    try:
        return TimbreModel(json.loads(MODEL_PATH.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError):
        return None


@dataclass
class InstrumentEstimate:
    family: str  # one of FAMILIES
    confidence: float  # share of the track's (weighted) note probability on that family
    probs: dict[str, float] = field(default_factory=dict)
    notes: int = 0  # notes looked at

    def to_dict(self) -> dict:
        return {"family": self.family, "confidence": round(self.confidence, 3),
                "probs": {k: round(v, 3) for k, v in self.probs.items()}, "notes": self.notes}

    @classmethod
    def from_dict(cls, d: dict) -> "InstrumentEstimate":
        return cls(d["family"], float(d.get("confidence", 0)), dict(d.get("probs") or {}), int(d.get("notes", 0)))


def _spread(notes: list[NoteEvent], limit: int) -> list[NoteEvent]:
    if len(notes) <= limit:
        return notes
    idx = np.unique(np.linspace(0, len(notes) - 1, limit).round().astype(int))
    return [notes[i] for i in idx]


def note_probs(spec: Spectrum, notes: list[NoteEvent], model: TimbreModel | None = None) -> np.ndarray:
    """Family probabilities per note (rows of NaN-free features only; others get a uniform row)."""
    model = model or timbre_model()
    k = len(FAMILIES) if model is None else len(model.classes)
    out = np.full((len(notes), k), 1.0 / k)
    if model is None or not notes:
        return out
    X = note_features(spec, notes)
    ok = np.isfinite(X).all(axis=1)
    if ok.any():
        out[ok] = model.predict_proba(X[ok])
    return out


def estimate_instrument(spec: Spectrum, notes: list[NoteEvent], exclude: tuple[str, ...] = ("bass",),
                        model: TimbreModel | None = None) -> InstrumentEstimate | None:
    """The family that plays most of ``notes`` (``exclude``: families the track cannot be, e.g. bass bleed)."""
    model = model or timbre_model()
    if model is None or len(notes) < 4:
        return None
    sample = _spread(sorted(notes, key=lambda n: n.start), MAX_NOTES)
    X = note_features(spec, sample, notes)
    ok = np.isfinite(X).all(axis=1)
    if ok.sum() < 4:
        return None
    P = model.predict_proba(X[ok])
    classes = list(model.classes)
    keep = [i for i, c in enumerate(classes) if c not in exclude]
    w = np.exp(np.clip(X[ok, FEATURE_NAMES.index("level_rel")], -3, 3))  # louder notes count more
    mean = (P[:, keep] * w[:, None]).sum(axis=0) / max(w.sum(), 1e-9)
    mean = mean / max(mean.sum(), 1e-9)
    probs = {classes[i]: float(mean[j]) for j, i in enumerate(keep)}
    fam = max(probs, key=probs.get)
    return InstrumentEstimate(fam, probs[fam], dict(sorted(probs.items(), key=lambda kv: -kv[1])), int(ok.sum()))


def stem_audio(stem: str | None, stems: dict[str, np.ndarray]) -> np.ndarray | None:
    """The audio a track's notes were transcribed from (the builtin separation's accompaniment is
    transcribed from its whole harmonic part, bass included)."""
    if stem == "other" and "harmonic" in stems:
        return stems["harmonic"]
    return stems.get(stem) if stem else None


def label_instruments(tracks: list, stems: dict[str, np.ndarray], sr: int, model: TimbreModel | None = None,
                      settle: bool = True) -> None:
    """Set ``instrument`` / ``instrument_info`` of the pitched tracks (in place).

    The Demucs vocal and bass stems name their instrument; every other track is estimated from its notes
    (a line taken from another track: see :func:`settle_lines`, run here unless ``settle`` is False, e.g.
    to let Claude look at the estimates first).
    """
    model = model or timbre_model()
    specs: dict[str, Spectrum] = {}
    for t in tracks:
        if t.kind == "drums" or not t.notes or (t.kind == "melody" and t.derived):
            continue
        if t.stem == "vocals" and not t.derived:
            t.instrument, t.instrument_info = "voice", {"by": "stem"}
            continue
        if t.stem == "bass" and not t.derived:
            t.instrument, t.instrument_info = "bass", {"by": "stem"}
            continue
        y = stem_audio(t.stem, stems)
        if y is None or model is None:
            continue
        key = "harmonic" if t.stem == "other" and "harmonic" in stems else str(t.stem)
        if key not in specs:
            specs[key] = Spectrum.of(y, sr)
        est = estimate_instrument(specs[key], t.notes, exclude=() if t.kind == "bass" else ("bass",), model=model)
        if est is not None:
            t.instrument, t.instrument_info = est.family, {"by": "model", **est.to_dict()}
    if settle:
        settle_lines(tracks)


def settle_lines(tracks: list) -> None:
    """The instruments of the lines taken from another track (in place).

    The top line of the accompaniment is played by the accompaniment's instrument. A bass line taken from
    the lowest notes of an accompaniment is a bass part of its own, unless the accompaniment is one
    instrument whose low notes these are (a pianist's left hand, a guitarist's bass strings: the line sounds
    like a bass at most :data:`OWN_BASS_MAX`, the accompaniment is surely one instrument
    (:data:`SOLO_MIN_CONFIDENCE`) and there are no drums — in a band the lowest line is a bass even when the
    bass sounds like the keys, as rendered MIDI basses often do) or Claude said so. Then it is part of the accompaniment: its notes go back into it when
    they had been taken out (``instrument_info["merged_bass"]``: how many; the caller updates the stats).
    """
    has_drums = any(t.kind == "drums" for t in tracks)
    for t in tracks:
        if not t.derived or not t.notes:
            continue
        src = next((h for h in tracks if h.kind == "harmony" and h.stem == t.stem and h.instrument), None)
        info = t.instrument_info or {}
        if t.kind == "bass" and t.instrument and info.get("by") != "claude":
            p_bass = float((info.get("probs") or {}).get("bass", 1.0))
            solo = src is not None and float((src.instrument_info or {}).get("confidence") or 0) >= SOLO_MIN_CONFIDENCE
            if t.instrument == "bass" or p_bass >= OWN_BASS_MAX or has_drums or not solo:
                t.instrument, t.instrument_info = "bass", {**info, "by": "line", "confidence": round(p_bass, 3)}
        if src is None or (t.kind == "melody" and info.get("by") == "claude"):
            continue
        if t.kind == "melody":
            t.instrument = src.instrument
            t.instrument_info = {"by": "source", "source": src.name, "confidence": src.instrument_info.get("confidence")}
        elif t.kind == "bass" and t.instrument and t.instrument != "bass":
            t.instrument = src.instrument
            t.instrument_info = {**t.instrument_info, "by": "source", "source": src.name}
            have = {(round(n.start, 3), n.pitch) for n in src.notes}
            missing = [n for n in t.notes if (round(n.start, 3), n.pitch) not in have]
            if missing:
                src.notes = sorted(src.notes + missing, key=lambda n: (n.start, n.pitch, n.end))
                src.instrument_info["merged_bass"] = len(missing)


__all__ = ["FAMILIES", "FAMILY_INSTRUMENT", "FAMILY_LABELS", "FEATURE_NAMES", "InstrumentEstimate", "MODEL_PATH",
           "Spectrum", "TimbreModel", "estimate_instrument", "label_instruments", "note_features", "note_probs",
           "settle_lines", "stem_audio", "timbre_model"]
