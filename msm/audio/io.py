"""Audio decoding / encoding.

Decoding strategy:
  1. libsndfile (``soundfile``) for formats it handles natively — fast, no subprocess.
  2. ffmpeg for everything else (mp3/m4a/aac/opus/wma/video containers ...).
     The ffmpeg binary is taken from ``MSM_FFMPEG``, ``PATH`` or the bundled
     ``imageio-ffmpeg`` package, in that order.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AUDIO_EXTENSIONS = {
    ".wav", ".wave", ".flac", ".mp3", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".wma",
    ".aif", ".aiff", ".aifc", ".caf", ".ac3", ".amr", ".ape", ".wv", ".mka", ".alac",
    ".webm", ".mp4", ".m4v", ".mov", ".mkv", ".avi", ".3gp", ".flv",
}
MIDI_EXTENSIONS = {".mid", ".midi", ".smf", ".kar"}
SOUNDFILE_EXTENSIONS = {".wav", ".wave", ".flac", ".ogg", ".oga", ".aif", ".aiff", ".aifc", ".caf"}


class AudioLoadError(Exception):
    """Raised when an audio file cannot be decoded."""


@dataclass
class Audio:
    samples: np.ndarray  # float32, shape (channels, n_samples)
    sr: int

    def __post_init__(self):
        s = np.asarray(self.samples, dtype=np.float32)
        if s.ndim == 1:
            s = s[np.newaxis, :]
        if s.ndim != 2:
            raise ValueError("samples must be 1-D or (channels, n)")
        self.samples = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)

    @property
    def channels(self) -> int:
        return self.samples.shape[0]

    @property
    def n_samples(self) -> int:
        return self.samples.shape[1]

    @property
    def duration(self) -> float:
        return self.n_samples / float(self.sr)

    def mono(self) -> np.ndarray:
        return self.samples.mean(axis=0)

    def resampled(self, sr: int) -> "Audio":
        if sr == self.sr:
            return self
        import librosa

        y = librosa.resample(self.samples, orig_sr=self.sr, target_sr=sr, res_type="soxr_hq", axis=-1)
        return Audio(y.astype(np.float32), sr)

    def to_mono(self) -> "Audio":
        return Audio(self.mono(), self.sr)

    def peak(self) -> float:
        return float(np.max(np.abs(self.samples))) if self.n_samples else 0.0

    def rms_db(self) -> float:
        if not self.n_samples:
            return -120.0
        rms = float(np.sqrt(np.mean(self.samples.astype(np.float64) ** 2)))
        return 20.0 * np.log10(max(rms, 1e-6))


def find_ffmpeg() -> str | None:
    env = os.environ.get("MSM_FFMPEG")
    if env and Path(env).exists():
        return env
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # pragma: no cover - depends on environment
        return None


def _decode_soundfile(path: Path, max_duration: float | None) -> Audio:
    import soundfile as sf

    with sf.SoundFile(str(path)) as f:
        frames = f.frames
        if max_duration is not None:
            frames = min(frames, int(max_duration * f.samplerate))
        data = f.read(frames=frames, dtype="float32", always_2d=True)
        return Audio(data.T.copy(), f.samplerate)


def _decode_ffmpeg(path: Path, sr: int, channels: int, max_duration: float | None) -> Audio:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise AudioLoadError("ffmpeg が見つかりません。imageio-ffmpeg をインストールするか ffmpeg を PATH に追加してください。")
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-i", str(path), "-vn", "-sn", "-dn"]
    if max_duration is not None:
        cmd += ["-t", f"{max_duration:.3f}"]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(channels), "-ar", str(sr), "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=900)
    except subprocess.TimeoutExpired as e:  # pragma: no cover
        raise AudioLoadError("音声のデコードがタイムアウトしました。") from e
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise AudioLoadError("音声をデコードできませんでした: " + (msg[-1] if msg else f"ffmpeg exit {proc.returncode}"))
    data = np.frombuffer(proc.stdout, dtype="<f4")
    if data.size == 0:
        raise AudioLoadError("音声ストリームが見つからないか、空のファイルです。")
    data = data[: data.size - data.size % channels].reshape(-1, channels).T
    return Audio(data.copy(), sr)


def load_audio(path: str | os.PathLike, sr: int | None = None, mono: bool = False,
               max_duration: float | None = None) -> Audio:
    """Decode an audio (or video) file.

    Args:
        sr: target sample rate (None keeps the native rate when possible; ffmpeg path uses 44100).
        mono: downmix to one channel.
        max_duration: decode at most this many seconds.
    """
    p = Path(path)
    if not p.exists():
        raise AudioLoadError(f"ファイルが見つかりません: {p.name}")
    if p.stat().st_size == 0:
        raise AudioLoadError("ファイルが空です。")
    ext = p.suffix.lower()
    if ext in MIDI_EXTENSIONS:
        raise AudioLoadError("MIDI ファイルは音声ではありません。MIDI 読み込みを使用してください。")

    audio: Audio | None = None
    if ext in SOUNDFILE_EXTENSIONS:
        try:
            audio = _decode_soundfile(p, max_duration)
        except Exception:
            audio = None  # fall back to ffmpeg (e.g. unusual WAV codecs)
    if audio is None:
        audio = _decode_ffmpeg(p, sr or 44100, 1 if mono else 2, max_duration)

    if audio.n_samples == 0:
        raise AudioLoadError("音声データが空です。")
    if mono and audio.channels > 1:
        audio = audio.to_mono()
    if sr is not None and audio.sr != sr:
        audio = audio.resampled(sr)
    return audio


def save_audio(path: str | os.PathLike, audio: Audio | np.ndarray, sr: int | None = None,
               subtype: str = "PCM_16") -> Path:
    """Write a WAV/FLAC/OGG file with libsndfile (format from the extension)."""
    import soundfile as sf

    if not isinstance(audio, Audio):
        if sr is None:
            raise ValueError("sr is required when passing a raw array")
        audio = Audio(np.asarray(audio), sr)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(audio.samples.T, -1.0, 1.0)
    fmt_subtype = subtype if p.suffix.lower() in (".wav", ".flac", ".aif", ".aiff") else None
    sf.write(str(p), data, audio.sr, subtype=fmt_subtype)
    return p


def encode_with_ffmpeg(src: str | os.PathLike, dst: str | os.PathLike, extra_args: list[str] | None = None) -> Path:
    """Transcode with ffmpeg (used for tests and for exporting compressed stems)."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise AudioLoadError("ffmpeg が見つかりません。")
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(src)] + (extra_args or []) + [str(dst)]
    proc = subprocess.run(cmd, capture_output=True, check=False, timeout=600)
    if proc.returncode != 0:
        raise AudioLoadError("エンコードに失敗しました: " + proc.stderr.decode("utf-8", "replace")[-300:])
    return Path(dst)


def is_silent(y: np.ndarray, threshold_db: float = -60.0) -> bool:
    if y.size == 0:
        return True
    rms = float(np.sqrt(np.mean(np.asarray(y, dtype=np.float64) ** 2)))
    return 20 * np.log10(max(rms, 1e-9)) < threshold_db
