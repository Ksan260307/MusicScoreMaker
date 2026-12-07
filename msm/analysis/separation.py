"""Source separation.

``demucs``  Hybrid Transformer Demucs (if the optional ``demucs`` package is
            installed): drums / bass / other / vocals (+ guitar / piano with the
            6-source model). High quality, slower (CPU: roughly real-time).
``builtin`` Harmonic/percussive separation (median filtering) plus a low-pass
            split of the harmonic part: drums / bass / other. Fast, approximate.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..audio.io import Audio
from .features import SR

STEM_LABELS = {
    "vocals": "ボーカル", "drums": "ドラム", "bass": "ベース", "other": "その他（伴奏）",
    "guitar": "ギター", "piano": "ピアノ", "harmonic": "ハーモニー", "mix": "ミックス",
}


@dataclass
class SeparationResult:
    stems: dict[str, np.ndarray]  # mono float32 at ``sr``
    sr: int
    engine: str
    approximate: bool = False
    warnings: list[str] = field(default_factory=list)

    def accompaniment(self) -> np.ndarray:
        """Everything except vocals and drums (for chord recognition)."""
        keys = [k for k in self.stems if k not in ("vocals", "drums", "harmonic")]
        if not keys:
            return self.stems.get("harmonic", next(iter(self.stems.values())))
        return np.sum([self.stems[k] for k in keys], axis=0)

    def harmonic(self) -> np.ndarray:
        if "harmonic" in self.stems:
            return self.stems["harmonic"]
        return np.sum([v for k, v in self.stems.items() if k != "drums"], axis=0)


def demucs_available() -> bool:
    return importlib.util.find_spec("demucs") is not None and importlib.util.find_spec("torch") is not None


def separate_builtin(y: np.ndarray, sr: int = SR, bass_cutoff: float = 180.0) -> SeparationResult:
    import librosa

    y = np.asarray(y, dtype=np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
        sr = SR
    n_fft, hop = 2048, 512
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop)
    H, P = librosa.decompose.hpss(D, kernel_size=(17, 31), margin=(1.0, 1.0))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    lowpass = (1.0 / (1.0 + (freqs / bass_cutoff) ** 8))[:, None]

    def inv(S):
        return librosa.istft(S, hop_length=hop, length=y.size).astype(np.float32)

    stems = {
        "drums": inv(P),
        "bass": inv(H * lowpass),
        "other": inv(H * (1.0 - lowpass)),
        "harmonic": inv(H),
    }
    return SeparationResult(stems, sr, "builtin-hpss", approximate=True)


_DEMUCS_MODELS: dict[str, object] = {}


def separate_demucs(audio: Audio, model_name: str = "htdemucs", device: str | None = None,
                    progress: Callable[[float], None] | None = None) -> SeparationResult:
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if model_name not in _DEMUCS_MODELS:
        model = get_model(model_name)
        model.eval()
        _DEMUCS_MODELS[model_name] = model
    model = _DEMUCS_MODELS[model_name]
    msr = int(model.samplerate)
    a = audio.resampled(msr)
    wav = a.samples
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    wav = wav[:2]
    ref = wav.mean(axis=0)
    mean, std = float(ref.mean()), float(ref.std()) or 1.0
    x = torch.from_numpy((wav - mean) / std).float()[None]
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        out = apply_model(model, x, device=dev, split=True, overlap=0.25, progress=False, shifts=0)[0]
    out = out.cpu().numpy() * std + mean
    import librosa

    stems = {}
    for name, src in zip(model.sources, out):
        mono = src.mean(axis=0).astype(np.float32)
        stems[name] = librosa.resample(mono, orig_sr=msr, target_sr=SR, res_type="soxr_hq")
    if progress:
        progress(1.0)
    return SeparationResult(stems, SR, f"demucs:{model_name}")


METHODS = ("auto", "demucs", "builtin", "none")


def _fit_lengths(res: SeparationResult, n: int) -> SeparationResult:
    """Pad / trim every stem to ``n`` samples (resampling may change lengths by a sample or two)."""
    for k, v in res.stems.items():
        v = np.asarray(v, dtype=np.float32)
        if v.size < n:
            v = np.concatenate([v, np.zeros(n - v.size, dtype=np.float32)])
        res.stems[k] = v[:n]
    return res


def separate(audio: Audio, method: str = "auto", model_name: str = "htdemucs",
             progress: Callable[[float], None] | None = None) -> SeparationResult:
    """Separate ``audio`` into stems at ``SR``, each as long as the resampled mix.

    method: auto (Demucs if installed, else builtin) | demucs | builtin | none (the mix only).
    """
    if method not in METHODS:
        raise ValueError(f"unknown separation method {method!r} (choose from {', '.join(METHODS)})")
    mix = audio.resampled(SR).mono().astype(np.float32)
    if method == "none":
        return SeparationResult({"mix": mix}, SR, "none")
    warnings: list[str] = []
    if method in ("auto", "demucs") and demucs_available():
        try:
            return _fit_lengths(separate_demucs(audio, model_name, progress=progress), mix.size)
        except Exception as e:  # model download failure, OOM, ...
            if method == "demucs":
                raise
            warnings.append(f"Demucs による分離に失敗したため簡易分離を使用しました: {type(e).__name__}: {e}")
    elif method == "demucs":
        raise RuntimeError("demucs がインストールされていません (pip install demucs)")
    res = _fit_lengths(separate_builtin(mix, SR), mix.size)
    res.warnings.extend(warnings)
    return res
