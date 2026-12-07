"""Shared low-level audio features (computed once, reused by several analysers)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

SR = 22050          # analysis sample rate
HOP = 256           # 11.6 ms frames for rhythm / onsets
CHROMA_HOP = 512    # 23.2 ms frames for chroma / chords
CQT_FMIN_MIDI = 24  # C1
CQT_OCTAVES = 7
CQT_BPO = 36        # 3 bins per semitone


def _normalize(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x)) if x.size else 0.0
    return x / m if m > 0 else x


@dataclass
class AudioFeatures:
    """Lazily computed features of a mono signal at ``SR``."""

    y: np.ndarray
    sr: int = SR
    tuning: float | None = None  # in fractions of a semitone (librosa convention); None = estimate
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.y = np.asarray(self.y, dtype=np.float32)
        if self.sr != SR:
            import librosa

            self.y = librosa.resample(self.y, orig_sr=self.sr, target_sr=SR, res_type="soxr_hq")
            self.sr = SR

    @property
    def duration(self) -> float:
        return self.y.size / self.sr

    # ------------------------------------------------------------ spectral
    @cached_property
    def stft_mag(self) -> np.ndarray:
        import librosa

        return np.abs(librosa.stft(self.y, n_fft=2048, hop_length=HOP))

    @cached_property
    def stft_freqs(self) -> np.ndarray:
        import librosa

        return librosa.fft_frequencies(sr=self.sr, n_fft=2048)

    @cached_property
    def logmel(self) -> tuple[np.ndarray, np.ndarray]:
        import librosa

        mel = librosa.feature.melspectrogram(S=self.stft_mag ** 2, sr=self.sr, n_mels=128, fmin=20, fmax=self.sr / 2)
        freqs = librosa.mel_frequencies(n_mels=128, fmin=20, fmax=self.sr / 2)
        return librosa.power_to_db(mel, ref=np.max, top_db=80.0), freqs

    # ------------------------------------------------------------ onsets
    # Spectral flux on a centred 2048-sample STFT peaks ~2 frames *before* the
    # physical onset (the window starts seeing the note early). All onset
    # envelopes are shifted by ONSET_SHIFT frames so that peaks line up with
    # onset times within a few milliseconds (verified in tests/test_features.py).
    ONSET_SHIFT = 2

    @staticmethod
    def _shift(env: np.ndarray, frames: int) -> np.ndarray:
        if frames <= 0:
            return env
        return np.concatenate([np.zeros(frames), env[:-frames]]) if env.size > frames else env

    @cached_property
    def onset_env(self) -> np.ndarray:
        """Full-band onset strength (superflux-like: max filter over frequency)."""
        import librosa

        S, _ = self.logmel
        env = librosa.onset.onset_strength(S=S, sr=self.sr, hop_length=HOP, lag=2, max_size=3, center=False)
        return _normalize(self._shift(env, self.ONSET_SHIFT))

    def band_onset_env(self, fmin: float, fmax: float) -> np.ndarray:
        key = ("band", fmin, fmax)
        if key not in self._cache:
            S, freqs = self.logmel
            rows = (freqs >= fmin) & (freqs < fmax)
            band = S[rows]
            d = np.maximum(0.0, band[:, 2:] - band[:, :-2])
            env = np.concatenate([np.zeros(2), d.mean(axis=0)])
            self._cache[key] = _normalize(self._shift(env, self.ONSET_SHIFT))
        return self._cache[key]

    def band_flux_raw(self, fmin: float, fmax: float) -> np.ndarray:
        """Unnormalised, aligned positive log-mel flux of a band (dB per frame)."""
        key = ("raw", fmin, fmax)
        if key not in self._cache:
            S, freqs = self.logmel
            rows = (freqs >= fmin) & (freqs < fmax)
            band = S[rows]
            d = np.maximum(0.0, band[:, 2:] - band[:, :-2])
            env = np.concatenate([np.zeros(2), d.mean(axis=0)])
            self._cache[key] = self._shift(env, self.ONSET_SHIFT)
        return self._cache[key]

    @property
    def onset_low(self) -> np.ndarray:
        return self.band_onset_env(20, 180)

    @property
    def onset_mid(self) -> np.ndarray:
        return self.band_onset_env(180, 3000)

    @property
    def onset_high(self) -> np.ndarray:
        return self.band_onset_env(5000, 11025)

    @cached_property
    def rms(self) -> np.ndarray:
        import librosa

        return librosa.feature.rms(y=self.y, frame_length=2048, hop_length=HOP)[0]

    def frame_times(self, n: int, hop: int = HOP) -> np.ndarray:
        return np.arange(n) * hop / self.sr

    # ------------------------------------------------------------ pitch
    @cached_property
    def tuning_estimate(self) -> float:
        """Deviation from A440 in semitones (-0.5..0.5); e.g. +0.3 = 30 cents sharp."""
        if self.tuning is not None:
            return float(self.tuning)
        import librosa

        try:
            # bins_per_octave=12 -> result is in fractions of a semitone
            t = float(librosa.estimate_tuning(y=self.y, sr=self.sr, bins_per_octave=12, resolution=0.01))
        except Exception:  # pragma: no cover - silent input
            t = 0.0
        return 0.0 if not np.isfinite(t) else t

    @cached_property
    def cqt_mag(self) -> np.ndarray:
        """Log-compressed CQT, C1..B7 with 3 bins per semitone, tuning corrected."""
        import librosa

        # librosa's cqt tuning is expressed in fractions of a CQT bin
        C = np.abs(librosa.cqt(self.y, sr=self.sr, hop_length=CHROMA_HOP,
                               fmin=librosa.midi_to_hz(CQT_FMIN_MIDI), n_bins=CQT_OCTAVES * CQT_BPO,
                               bins_per_octave=CQT_BPO, tuning=self.tuning_estimate * CQT_BPO / 12.0))
        return np.log1p(100.0 * C / (np.max(C) or 1.0))

    def chroma_range(self, midi_lo: int, midi_hi: int) -> np.ndarray:
        """12 x frames chroma from CQT bins whose pitch is within [midi_lo, midi_hi)."""
        key = ("chroma", midi_lo, midi_hi)
        if key not in self._cache:
            C = self.cqt_mag
            n_bins = C.shape[0]
            # bin b is centred at midi CQT_FMIN_MIDI + b/3
            bin_midi = CQT_FMIN_MIDI + np.arange(n_bins) / 3.0
            semitone = np.round(bin_midi).astype(int)
            sel = (semitone >= midi_lo) & (semitone < midi_hi)
            chroma = np.zeros((12, C.shape[1]))
            # use the max over the 3 sub-bins of each semitone to tolerate small detuning
            for s in np.unique(semitone[sel]):
                rows = np.nonzero(semitone == s)[0]
                chroma[s % 12] += C[rows].max(axis=0)
            self._cache[key] = chroma
        return self._cache[key]

    @property
    def chroma(self) -> np.ndarray:
        return self.chroma_range(36, 96)  # C2..B6

    @property
    def chroma_bass(self) -> np.ndarray:
        return self.chroma_range(24, 52)  # C1..D#3

    @property
    def chroma_treble(self) -> np.ndarray:
        return self.chroma_range(48, 96)  # C3..B6

    @cached_property
    def chroma_frame_times(self) -> np.ndarray:
        return np.arange(self.cqt_mag.shape[1]) * CHROMA_HOP / self.sr

    @cached_property
    def chroma_energy(self) -> np.ndarray:
        """Per-chroma-frame harmonic energy (0..1), used for no-chord detection."""
        e = self.cqt_mag.sum(axis=0)
        return _normalize(e)


def sync_segments(feature: np.ndarray, frame_times: np.ndarray, boundaries: np.ndarray,
                  agg: str = "median") -> np.ndarray:
    """Aggregate frame features (d x n) over [boundaries[i], boundaries[i+1]) segments."""
    out = np.zeros((feature.shape[0], max(0, boundaries.size - 1)))
    idx = np.searchsorted(frame_times, boundaries)
    for i in range(boundaries.size - 1):
        a, b = idx[i], max(idx[i + 1], idx[i] + 1)
        seg = feature[:, a:b]
        if seg.size == 0:
            continue
        out[:, i] = np.median(seg, axis=1) if agg == "median" else seg.mean(axis=1)
    return out


def peak_value_near(env: np.ndarray, frame: int, radius: int = 2) -> float:
    a, b = max(0, frame - radius), min(env.size, frame + radius + 1)
    return float(env[a:b].max()) if b > a else 0.0
