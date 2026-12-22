"""Checks of the input audio before the analysis: what can be repaired is repaired, the rest is reported.

* a DC offset is removed (it would make every onset at the start a step);
* a stereo file whose channels cancel each other (one channel wired with the wrong polarity) gets its right
  channel turned over, since the analysis listens to the mono mix;
* hard clipping, a missing high band (a phone recording, a low sample rate, an old video) and a long silence
  before the music are reported: they lower the accuracy but cannot be undone.

The numbers measured here go into the analysis result (``input``) so that a surprising result can be
traced back to its input.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..audio.io import Audio

# the mono mix of the two channels this much quieter than the louder channel, with the channels negatively
# correlated: the channels cancel (a normal stereo mix loses at most ~3 dB, uncorrelated channels)
PHASE_CANCEL_DB = 9.0
PHASE_MAX_CORR = -0.3
# hard clipping: runs of 3+ samples at the peak of a near full-scale file, on this share of the samples
CLIP_MIN_PEAK = 0.89  # -1 dBFS
CLIP_SHARE = 0.001
# the high band: the highest 500 Hz band whose level is within BAND_RANGE_DB of the loudest band.
# On the bench/make_ytlike.py copies: full-band recordings 15.5 kHz or more (reverberant ones too), low-passed
# copies and 16 kHz files 7.5-10.0 kHz (a clipped 16 kHz file 12.7-15 kHz: the distortion adds a high band)
BAND_RANGE_DB = 70.0
NARROW_BAND_HZ = 11000.0
LEAD_SILENCE_S = 3.0  # music starting this late: suggest trimming the silence
SILENCE_DB = -40.0  # 20 ms frames this far below the loudest frame are silent


@dataclass
class InputReport:
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def remove_dc(audio: Audio) -> Audio:
    """``audio`` without a constant offset per channel."""
    mean = audio.samples.mean(axis=1, keepdims=True, dtype=np.float64)
    if not np.any(np.abs(mean) > 1e-4):
        return audio
    return Audio((audio.samples - mean).astype(np.float32), audio.sr)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def phase_cancellation(audio: Audio) -> tuple[float, float]:
    """(dB the mono mix is below the louder channel, correlation of the two channels); (0, 1) for mono."""
    if audio.channels < 2 or audio.n_samples == 0:
        return 0.0, 1.0
    left, right = audio.samples[0].astype(np.float64), audio.samples[1].astype(np.float64)
    loud = max(_rms(left), _rms(right))
    if loud <= 1e-9:
        return 0.0, 1.0
    mono = _rms(0.5 * (left + right))
    corr = float(np.corrcoef(left, right)[0, 1]) if _rms(left) > 1e-9 and _rms(right) > 1e-9 else 1.0
    return float(20 * np.log10(loud / max(mono, 1e-12))), corr


def fix_phase(audio: Audio) -> tuple[Audio, bool]:
    """Turn the right channel over if the channels cancel in the mono mix: (audio, whether it was turned)."""
    loss, corr = phase_cancellation(audio)
    if loss < PHASE_CANCEL_DB or corr > PHASE_MAX_CORR:
        return audio, False
    s = audio.samples.copy()
    s[1] = -s[1]
    return Audio(s, audio.sr), True


def clipping_share(audio: Audio) -> float:
    """Share of the samples in runs of 3+ samples stuck at the peak (hard clipping); 0 for quieter files."""
    x = np.abs(audio.samples)
    peak = float(x.max()) if x.size else 0.0
    if peak < CLIP_MIN_PEAK:
        return 0.0
    at = x >= 0.999 * peak
    three = at[:, :-2] & at[:, 1:-1] & at[:, 2:]  # windows of 3 samples all at the peak
    run = np.zeros_like(at)
    for k in range(3):
        run[:, k:k + three.shape[1]] |= three
    return float(run.sum() / max(1, x.size))


def upper_band_edge(y: np.ndarray, sr: int, max_s: float = 60.0) -> float:
    """Highest frequency (Hz) up to which the recording has content (see BAND_RANGE_DB)."""
    import librosa

    y = np.asarray(y[: int(max_s * sr)], dtype=np.float32)
    if y.size < 4096:
        return sr / 2
    # no zero-padded frames at the ends: a recording that starts abruptly would add a click's broad spectrum
    p = (np.abs(librosa.stft(y, n_fft=4096, hop_length=2048, center=False)) ** 2).mean(axis=1)
    f = librosa.fft_frequencies(sr=sr, n_fft=4096)
    db = 10 * np.log10(p + 1e-20)
    starts = np.arange(0.0, max(250.0, sr / 2 - 500), 250.0)
    band = np.array([db[(f >= a) & (f < a + 500)].mean() for a in starts])
    ok = np.flatnonzero(band >= band.max() - BAND_RANGE_DB)
    return float(min(sr / 2, starts[ok[-1]] + 500)) if ok.size else sr / 2


def leading_silence(y: np.ndarray, sr: int) -> float:
    """Seconds before the first 20 ms frame within SILENCE_DB of the loudest one."""
    hop = max(1, int(0.02 * sr))
    n = y.size // hop
    if n < 2:
        return 0.0
    rms = np.sqrt(np.mean(np.asarray(y[: n * hop], dtype=np.float64).reshape(n, hop) ** 2, axis=1))
    peak = float(rms.max())
    if peak <= 0:
        return 0.0
    loud = np.flatnonzero(rms >= peak * 10 ** (SILENCE_DB / 20))
    return float(loud[0] * hop / sr) if loud.size else 0.0


def check_input(audio: Audio, trimmed: bool = False) -> tuple[Audio, InputReport]:
    """Repair what can be repaired (DC offset, inverted channel) and report the rest."""
    rep = InputReport()
    audio = remove_dc(audio)
    audio, flipped = fix_phase(audio)
    if flipped:
        rep.warnings.append("左右のチャンネルが逆の位相で打ち消し合っていたため、右チャンネルの位相を反転して解析しました。")
    rep.info["phase_flipped"] = flipped
    clip = clipping_share(audio)
    rep.info["clipping_share"] = round(clip, 5)
    if clip >= CLIP_SHARE:
        rep.warnings.append(f"音割れ（クリッピング）している箇所があります（サンプルの {100 * clip:.1f}%）。"
                            "音符や音色の推定の精度が下がる場合があります。")
    mono = audio.mono()
    edge = upper_band_edge(mono, audio.sr)
    rep.info["band_edge_hz"] = round(edge)
    if edge < NARROW_BAND_HZ:
        rep.warnings.append(f"高域（約 {edge / 1000:.0f} kHz 以上）がほとんど含まれていません（電話・古い動画・低いサンプリング周波数など）。"
                            "ハイハット・シンバルや楽器の聞き分けの精度が下がる場合があります。")
    if not trimmed:
        lead = leading_silence(mono, audio.sr)
        rep.info["leading_silence_s"] = round(lead, 2)
        if lead >= LEAD_SILENCE_S:
            rep.warnings.append(f"音が始まるまでに約 {lead:.0f} 秒の無音があります。"
                                "曲の前後の無音を切り詰める設定にすると、楽譜の頭の空白の小節がなくなります。")
    return audio, rep
