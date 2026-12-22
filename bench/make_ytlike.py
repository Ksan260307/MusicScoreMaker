"""Make "YouTube-like" copies of evaluation items: the audio a user gets from a video site, with the ground truth kept.

    python -I bench/make_ytlike.py            # 40 GuitarSet + 30 BabySlakh + 30 Groove items -> data/eval/ytlike

Every copy is encoded with Opus (the codec of YouTube's audio streams) and gets one more typical defect, in turn:

  opus     the codec only
  quiet    20 dB quieter (a quiet upload)
  loud     pushed into a soft clipper (loudness-war mastering, a phone recording of a loud room)
  noise    pink noise 20 dB below the music (room noise, a cheap microphone)
  intro    6 s of room tone before the music and 3 s of silence after it (the ground truth moves by 6 s)
  lowpass  nothing above ~5 kHz (an old or phone video)
  reverb   a 0.8 s room reverb mixed in (a live or room recording)
  hum      50 Hz mains hum with harmonics

``eval_datasets.ytlike_items`` reads the manifest written here; each copy keeps its source item's id, dataset and
ground truth (shifted by the intro), and its category is the defect, so ``run_eval.py report`` breaks the results
down by defect and ``run_eval.py compare`` against a clean run of the same items shows what each defect costs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "bench")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import eval_datasets as ed  # noqa: E402

SR = 48000  # Opus runs at 48 kHz
RECIPES = ("opus", "quiet", "loud", "noise", "intro", "lowpass", "reverb", "hum")
INTRO_S, OUTRO_S = 6.0, 3.0


def _pink(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.normal(size=n))
    f = np.arange(spec.size, dtype=float)
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0.0
    y = np.fft.irfft(spec, n)
    return y / (np.std(y) + 1e-12)


def _rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(y ** 2)) + 1e-12)


def degrade(y: np.ndarray, recipe: str, seed: int) -> tuple[np.ndarray, float]:
    """(degraded audio at SR, seconds added before the music)."""
    from scipy.signal import butter, fftconvolve, sosfilt

    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.float64)
    y = 0.5 * y / (np.max(np.abs(y)) + 1e-12)  # a normal level to start from
    lead = 0.0
    if recipe == "quiet":
        y = y * 10 ** (-20 / 20)
    elif recipe == "loud":
        y = np.tanh(4.0 * y) / np.tanh(2.0)
    elif recipe == "noise":
        y = y + _pink(y.size, rng) * _rms(y) * 10 ** (-20 / 20)
    elif recipe == "intro":
        room = _pink(int(INTRO_S * SR), rng) * 10 ** (-50 / 20)
        y = np.concatenate([room, y, np.zeros(int(OUTRO_S * SR))])
        lead = INTRO_S
    elif recipe == "lowpass":
        y = sosfilt(butter(8, 5000, btype="low", fs=SR, output="sos"), y)
    elif recipe == "reverb":
        t = np.arange(int(0.8 * SR)) / SR
        ir = rng.normal(size=t.size) * np.exp(-6.9 * t / 0.8)
        ir /= np.sqrt(np.sum(ir ** 2))
        wet = fftconvolve(y, ir)[:y.size]
        y = 0.75 * y + 0.35 * wet * _rms(y) / _rms(wet)
    elif recipe == "hum":
        t = np.arange(y.size) / SR
        hum = sum(a * np.sin(2 * np.pi * 50 * k * t) for k, a in ((1, 1.0), (2, 0.5), (3, 0.3), (5, 0.15)))
        y = y + hum / _rms(hum) * _rms(y) * 10 ** (-25 / 20)
    elif recipe != "opus":
        raise ValueError(recipe)
    peak = np.max(np.abs(y))
    if peak > 0.99:
        y = y * 0.99 / peak
    return y.astype(np.float32), lead


def load_excerpt(item: ed.Item) -> np.ndarray:
    import librosa
    import soundfile as sf

    info = sf.info(str(item.audio))
    start = int(round(item.offset * info.samplerate))
    frames = int(round((item.duration or ed.EXCERPT) * info.samplerate))
    y, sr = sf.read(str(item.audio), start=start, frames=frames, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    return librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq") if sr != SR else y


PLAN = (("guitarset", 40, "none"), ("babyslakh", 30, "builtin"), ("groove", 30, "builtin"))


def main(argv: list[str] | None = None) -> int:
    import soundfile as sf

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ed.YTLIKE))
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    entries = []
    for ds, n, separation in PLAN:
        for k, item in enumerate(ed.LOADERS[ds][0](n)):
            recipe = RECIPES[k % len(RECIPES)]
            y, lead = degrade(load_excerpt(item), recipe, seed=k)
            name = f"{ed.safe_id(item.id)}.ogg"
            sf.write(str(out / "audio" / name), y, SR, format="OGG", subtype="OPUS", compression_level=0.4)
            entries.append({"source": item.id, "dataset": ds, "recipe": recipe, "file": f"audio/{name}",
                            "intro": lead, "duration": round(y.size / SR, 3), "separation": separation})
        print(f"{ds}: {sum(e['dataset'] == ds for e in entries)} copies", flush=True)
    (out / "manifest.json").write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    kb = [(out / e["file"]).stat().st_size * 8 / 1000 / e["duration"] for e in entries]
    print(f"{len(entries)} copies in {out} (Opus, {np.median(kb):.0f} kbit/s median)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
