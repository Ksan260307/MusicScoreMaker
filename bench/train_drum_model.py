"""Train the drum-onset classifier (msm/analysis/models/drum_mlp.json).

    python -I bench/train_drum_model.py extract      # per-onset features -> data/eval/drum_features/*.npz
    python -I bench/train_drum_model.py train        # fit, evaluate on held-out data, write the model
    python -I bench/train_drum_model.py compare      # rules vs model on the held-out data (full transcriber)

Training data (labels = reference hits within 40 ms of a detected onset):

* Groove MIDI Dataset (CC BY 4.0): drummers other than 1, 5 and 9 (held out), raw
  audio and its builtin-HPSS percussive part.
* BabySlakh (CC BY 4.0): Track00001-00010 (11-20 held out), the cached Demucs drum
  stem of each excerpt (data/eval/stems/auto, written by run_eval.py) and the
  HPSS percussive part of the mix.
* Synthetic kits from msm.synth: random patterns, the drum stems of synthetic songs,
  their HPSS percussive parts and songs without drums (negatives); short test-like clips;
  electronic grooves with 808-style kicks.

Torch is only needed here; the package runs the model with numpy.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "bench")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import eval_datasets as ed  # noqa: E402
from msm.analysis.drums import (MODEL_CLASSES, MODEL_PATH, DrumModel, DrumParams, onset_features,  # noqa: E402
                                onset_stats, transcribe_drums)
from msm.analysis.features import HOP, SR, AudioFeatures  # noqa: E402
from msm.model import DrumHit  # noqa: E402

FEAT_DIR = ROOT / "data" / "eval" / "drum_features"
HELD_OUT_DRUMMERS = {"1", "5", "9"}
TOL = 0.04


def category(name: str) -> str | None:
    if name.startswith("hihat"):
        return "hihat"
    if name.startswith("tom"):
        return "tom"
    if name in ("crash", "ride"):
        return "cymbal"
    return name if name in ("kick", "snare") else None


def features_and_labels(y: np.ndarray, hits: list[DrumHit], approximate: bool) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.float32)
    y = y - float(np.mean(y)) if y.size else y
    pad = int(0.1 * SR)
    y = np.concatenate([np.zeros(pad, dtype=np.float32), y])
    feats = AudioFeatures(y, SR)
    st = onset_stats(feats, DrumParams())
    X = onset_features(feats, st, approximate)
    times = st.frames / (SR / HOP) - pad / SR
    Y = np.zeros((times.size, len(MODEL_CLASSES)), dtype=np.int8)
    ht = np.array([h.time for h in hits])
    hc = [category(h.instrument) for h in hits]
    for i, t in enumerate(times):
        if ht.size:
            for j in np.nonzero(np.abs(ht - t) <= TOL)[0]:
                if hc[j] is not None:
                    Y[i, MODEL_CLASSES.index(hc[j])] = 1
    return X, Y


def _hpss(y: np.ndarray) -> np.ndarray:
    from msm.analysis.separation import separate_builtin

    return separate_builtin(y, SR).stems["drums"]


# ----------------------------------------------------------------------------- sources
def groove_sources():
    from msm.audio.io import load_audio

    for k, it in enumerate(ed.groove_items()):
        drummer = re.search(r"drummer(\d+)", it.id).group(1)
        split = "test" if drummer in HELD_OUT_DRUMMERS else "train"
        gt = ed.load_gt(it)
        y = load_audio(it.audio).resampled(SR).mono()[: int(ed.EXCERPT * SR)]
        yield f"groove/{split}/{it.id}", y, gt.drums, False
        if k % 2 == 0:
            yield f"groove_hpss/{split}/{it.id}", _hpss(y), gt.drums, True


def babyslakh_sources():
    import soundfile as sf

    from msm.audio.io import Audio, load_audio
    from run_eval import STEM_CACHE, _safe

    for it in ed.babyslakh_items():
        track = int(re.search(r"Track(\d+)", it.id).group(1))
        split = "train" if track <= 10 else "test"
        gt = ed.load_gt(it)
        p = STEM_CACHE / "auto" / f"{_safe(it.id)}.flac"
        if p.exists():
            meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
            yield f"babyslakh_demucs/{split}/{it.id}", data[:, meta["names"].index("drums")] * meta["scale"], \
                gt.drums, False
        a = load_audio(it.audio)
        s0 = int(it.offset * a.sr)
        mix = Audio(a.samples[:, s0:s0 + int(ed.EXCERPT * a.sr)], a.sr).resampled(SR).mono()
        yield f"babyslakh_hpss/{split}/{it.id}", _hpss(mix), gt.drums, True


def synthetic_sources(n_patterns: int = 60, n_songs: int = 24, n_noisy: int = 12):
    from msm.synth import SongSpec, build_song, render_drums
    from msm.theory import TimeSignature

    insts = ["kick", "snare", "hihat", "hihat_open", "crash", "ride", "tom_low", "tom_mid", "tom_high"]
    rng = np.random.default_rng(7)
    for k in range(n_patterns):
        split = "test" if k % 5 == 0 else "train"
        hits, t = [], 0.3
        step = float(rng.choice([0.12, 0.15, 0.2, 0.25, 0.3, 0.5]))
        while t < 20.0:
            n = int(rng.choice([1, 1, 1, 2, 2, 3]))
            for inst in rng.choice(insts, size=n, replace=False):
                hits.append(DrumHit(t, str(inst), int(rng.integers(30, 128))))
            t += step * float(rng.choice([1, 1, 2, 3]))
        yield f"synth/{split}/pattern{k}", render_drums(hits, t + 1.5), hits, False
    for k in range(n_songs):
        split = "test" if k % 4 == 0 else "train"
        ts = [TimeSignature(4, 4), TimeSignature(3, 4), TimeSignature(6, 8)][k % 3]
        drums = None if k % 6 == 5 else "auto"
        spec = SongSpec(tempo=float(rng.integers(70, 160)), time_signature=ts, drums=drums, seed=k,
                        comp=["block", "strum", "arp", "pulse"][k % 4], bass=["root", "eighth", "quarter"][k % 3],
                        jitter_ms=float(rng.choice([0, 5])))
        song = build_song(spec)
        if drums:
            yield f"synth_stem/{split}/song{k}", song.stems["drums"], song.drum_hits, False
        yield f"synth_hpss/{split}/song{k}", _hpss(song.mix), song.drum_hits, True
    for k in range(n_noisy):  # a noise floor in the mix leaks into every band of the percussive part
        split = "test" if k % 4 == 0 else "train"
        spec = SongSpec(tempo=float(rng.integers(70, 160)), seed=100 + k, noise_db=float(rng.choice([-50, -45, -40, -35])),
                        comp=["block", "strum", "arp", "pulse"][k % 4], bass=["root", "eighth", "quarter"][k % 3])
        song = build_song(spec)
        yield f"synth_hpss/{split}/noisy{k}", _hpss(song.mix), song.drum_hits, True


def unit_sources(n_variants: int = 3):
    """Short synthetic clips of the situations the test-suite pins down: isolated runs, simultaneous
    pairs, common grooves, ghost notes and accents at several levels, and drum-free negatives."""
    from msm.synth import SR as SYN_SR, render_drums, tone

    rng = np.random.default_rng(11)
    insts = ["kick", "snare", "hihat", "hihat_open", "crash", "ride", "tom_low", "tom_mid", "tom_high"]
    clips = []
    for inst in insts:
        for gap in (0.15, 0.25, 0.4, 0.7, 1.5):
            clips.append(("run", [DrumHit(0.3 + i * gap, inst, int(rng.integers(50, 128))) for i in range(8)]))
    for a, b in (("kick", "hihat"), ("kick", "snare"), ("kick", "crash"), ("snare", "hihat"), ("snare", "crash"),
                 ("kick", "hihat_open"), ("snare", "ride"), ("kick", "ride"), ("tom_low", "crash")):
        clips.append(("pair", [DrumHit(0.3 + i * 0.5, x, 100) for i in range(6) for x in (a, b)]))

    def groove(step, n, rules, vel=None):
        hits = []
        for i in range(n):
            for inst, (per, ph) in rules.items():
                if i % per == ph:
                    v = (vel or {}).get(inst, 100)
                    hits.append(DrumHit(0.3 + i * step, inst, int(v(i)) if callable(v) else v))
        return hits

    for step in (0.15, 0.2, 0.25):
        clips.append(("groove", groove(step, 32, {"hihat": (1, 0), "kick": (4, 0), "snare": (4, 2)})))
        clips.append(("groove", groove(step / 2, 64, {"hihat": (1, 0), "kick": (8, 0), "snare": (8, 4)})))
        clips.append(("groove", groove(step, 32, {"hihat_open": (2, 1), "kick": (2, 0), "snare": (4, 2)})))
        clips.append(("groove", groove(step, 36, {"hihat": (1, 0), "kick": (6, 0), "snare": (6, 2)})))  # waltz-ish
        clips.append(("groove", groove(step, 32, {"ride": (1, 0), "kick": (4, 0), "snare": (4, 2)})))
        clips.append(("groove", groove(step, 32, {"snare": (1, 0), "kick": (4, 0), "hihat": (2, 0)},
                                       vel={"snare": lambda i: 110 if i % 4 == 2 else 35})))
        clips.append(("groove", groove(step, 32, {"hihat": (1, 0), "kick": (4, 0), "snare": (4, 2)},
                                       vel={"hihat": lambda i: 120 if i % 2 == 0 else 50})))
    for step in (0.15, 0.2, 0.25):  # off-beat hats: kick and snare without a hi-hat on them
        clips.append(("groove", groove(step, 32, {"hihat": (2, 1), "kick": (4, 0), "snare": (4, 2)})))
        clips.append(("groove", groove(step / 2, 64, {"hihat": (4, 2), "kick": (8, 0), "snare": (8, 4)})))
    out = []
    for k, (kind, hits) in enumerate(clips):
        dur = max(h.time for h in hits) + 1.5
        y = render_drums(hits, dur)
        for v in range(n_variants):
            gain = float(10 ** rng.uniform(-1.5, 0.5))
            split = "test" if (k + v) % 7 == 0 else "train"
            out.append((f"unit/{split}/{kind}{k}_{v}", y * gain, hits, False))
    # drum-free negatives: steady tones, white noise, pitched notes
    for k, f0 in enumerate((55.0, 110.0, 220.0, 440.0, 880.0)):
        t = np.arange(int(3.0 * SYN_SR)) / SYN_SR
        y = 0.5 * np.sin(2 * np.pi * f0 * t) * np.minimum(1.0, t / 0.3) * np.minimum(1.0, (3.0 - t) / 0.3)
        out.append((f"unit/train/tone{k}", y.astype(np.float32), [], False))
    for k in range(4):
        out.append((f"unit/train/noise{k}", (rng.normal(0, 10 ** rng.uniform(-3, -0.5), int(3 * SYN_SR))
                                             ).astype(np.float32), [], False))
    for k, timbre in enumerate(("piano", "pluck", "bass", "organ")):
        y = np.zeros(int(4 * SYN_SR), dtype=np.float32)
        for i in range(8):
            note = tone(48 + 5 * i % 24, 0.4, SYN_SR, timbre, 0.8)
            s0 = int((0.2 + i * 0.45) * SYN_SR)
            y[s0:s0 + note.size] += note[: y.size - s0]
        out.append((f"unit/train/pitched{k}", y, [], False))
        out.append((f"unit_hpss/train/pitched{k}", _hpss(y), [], True))
    yield from out


def _kick808(sr: int, velocity: float, rng: np.random.Generator) -> np.ndarray:
    """Electronic bass drum: a pitch drop onto a long low sine (0.2-0.9 s), a short click, some drive."""
    decay = float(rng.uniform(0.2, 0.9))
    n = int(min(2.0, 3.0 * decay) * sr)
    t = np.arange(n) / sr
    freq = rng.uniform(38, 62) + rng.uniform(50, 150) * np.exp(-t / rng.uniform(0.01, 0.05))
    y = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t / decay)
    k = int(0.003 * sr)
    y[:k] += rng.normal(0, rng.uniform(0.05, 0.4), k)
    drive = float(rng.uniform(1.0, 4.0))
    y = np.tanh(drive * y) / np.tanh(drive)
    return (velocity * y).astype(np.float32)


def electronic_sources(n_clips: int = 30):
    """Electronic grooves (808-style kicks under synthetic hats and snares): kicks with a long low tail,
    often in quick doubles, that a recorded acoustic kit never produces."""
    from msm.synth import SR as SYN_SR, render_drums

    rng = np.random.default_rng(23)
    for k in range(n_clips):
        split = "test" if k % 5 == 0 else "train"
        step = float(rng.choice([0.1, 0.125, 0.15, 0.2]))  # sixteenths at 100-150 BPM
        n = 64
        kick_steps = sorted({int(i) for i in rng.choice(n, size=int(rng.integers(10, 26)), replace=False)}
                            | {i for i in range(0, n, 8)})
        hits = [DrumHit(0.3 + i * step, "kick", int(rng.integers(70, 128))) for i in kick_steps]
        hat_every = int(rng.choice([1, 2, 2, 4]))
        hits += [DrumHit(0.3 + i * step, "hihat", int(rng.integers(40, 110))) for i in range(0, n, hat_every)]
        hits += [DrumHit(0.3 + i * step, str(rng.choice(["snare", "snare", "crash"])) if i % 32 == 0 and i else "snare",
                         int(rng.integers(80, 128))) for i in range(8, n, 16)]
        dur = 0.3 + n * step + 2.0
        y = render_drums([h for h in hits if h.instrument != "kick"], dur)
        for h in hits:
            if h.instrument == "kick":
                s = int(h.time * SYN_SR)
                kick = _kick808(SYN_SR, h.velocity / 127.0, rng)[: y.size - s]
                y[s:s + kick.size] += kick
        y *= float(10 ** rng.uniform(-1.5, 0.3)) / (np.max(np.abs(y)) or 1.0)
        yield f"electronic/{split}/clip{k}", y, hits, False


def cmd_extract(args) -> int:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    gens = {"groove": groove_sources, "babyslakh": babyslakh_sources, "synthetic": synthetic_sources,
            "unit": unit_sources, "electronic": electronic_sources}
    t0 = time.time()
    for name in args.sources:
        for key, y, hits, approx in gens[name]():
            out = FEAT_DIR / (key.replace("/", "__").replace("@", "_at_") + ".npz")
            if out.exists() and not args.force:
                continue
            X, Y = features_and_labels(y, hits, approx)
            np.savez_compressed(out, X=X, Y=Y)
            print(f"{key}: {X.shape[0]} onsets, labels {Y.sum(axis=0).tolist()}  ({time.time() - t0:.0f}s)",
                  flush=True)
    return 0


# ----------------------------------------------------------------------------- training
def load_features(split: str) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    by: dict[str, list] = defaultdict(list)
    for f in sorted(FEAT_DIR.glob("*.npz")):
        domain, sp = f.stem.split("__")[:2]
        domain = {"unit_hpss": "synth_hpss"}.get(domain, domain)  # a handful of negatives: no domain of their own
        if sp == split:
            d = np.load(f)
            by[domain].append((d["X"], d["Y"]))
    return by


def cmd_train(args) -> int:
    import torch

    train = load_features("train")
    if not train:
        print("no features: run 'extract' first", file=sys.stderr)
        return 2
    Xs, Ys, Ws = [], [], []
    n_dom = {k: sum(x.shape[0] for x, _ in v) for k, v in train.items()}
    for dom, items in train.items():
        for X, Y in items:
            Xs.append(X)
            Ys.append(Y)
            # every domain weighs the same unless --domain-weight says otherwise
            Ws.append(np.full(X.shape[0], args.domain_weight.get(dom, 1.0) / n_dom[dom]))
    X = np.concatenate(Xs)
    Y = np.concatenate(Ys).astype(np.float32)
    W = np.concatenate(Ws)
    W = W / W.mean()
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    std[-1] = 1.0  # the approximate-stem flag stays 0/1
    mean[-1] = 0.0
    Xn = (X - mean) / std
    print("training onsets per domain:", n_dom, "positives:", Y.sum(axis=0).astype(int).tolist())
    torch.manual_seed(args.seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], args.hidden), torch.nn.ReLU(),
                              torch.nn.Linear(args.hidden, len(MODEL_CLASSES)))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xn, dtype=torch.float32)
    Yt = torch.tensor(Y)
    Wt = torch.tensor(W, dtype=torch.float32)
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[idx]), Yt[idx], reduction="none")
                    .mean(dim=1) * Wt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        if ep % 10 == 9:
            print(f"epoch {ep + 1}: loss {total / len(Xt):.4f}", flush=True)
    lin1, lin2 = net[0], net[2]
    model = DrumModel({
        "version": 1, "classes": list(MODEL_CLASSES), "hidden": args.hidden,
        "trained_on": "Groove MIDI Dataset (drummers 2,3,4,6,7,8,10; CC BY 4.0), BabySlakh Track00001-00010 "
                      "(CC BY 4.0), synthetic kits (msm.synth)",
        "mean": mean.tolist(), "std": std.tolist(),
        "w1": lin1.weight.detach().numpy().T.tolist(), "b1": lin1.bias.detach().numpy().tolist(),
        "w2": lin2.weight.detach().numpy().T.tolist(), "b2": lin2.bias.detach().numpy().tolist(),
        "thresholds": [0.5] * len(MODEL_CLASSES)})
    # onset-level F1 on held-out data
    test = load_features("test")
    for dom, items in sorted(test.items()):
        Xh = np.concatenate([x for x, _ in items])
        Yh = np.concatenate([y for _, y in items])
        P = model.predict_proba(Xh) >= 0.5
        f1 = []
        for c in range(len(MODEL_CLASSES)):
            tp = np.sum(P[:, c] & (Yh[:, c] == 1))
            f1.append(2 * tp / max(1, P[:, c].sum() + Yh[:, c].sum()))
        print(f"held-out {dom:18s} onset F1 " + " ".join(f"{c}:{v:.2f}" for c, v in zip(MODEL_CLASSES, f1)))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = model.to_dict()

    def rounded(v):
        if isinstance(v, list):
            return [rounded(x) for x in v]
        return round(v, 5) if isinstance(v, float) else v

    MODEL_PATH.write_text(json.dumps({k: rounded(v) for k, v in data.items()}, ensure_ascii=False),
                          encoding="utf-8")
    print("wrote", MODEL_PATH, f"({MODEL_PATH.stat().st_size // 1024} KB)")
    return 0


# ----------------------------------------------------------------------------- comparison
def cmd_compare(args) -> int:
    """Rules vs model with the full transcriber on held-out excerpts (hit-level F1, 50 ms)."""
    from msm.analysis.drums import drum_model
    from msm.evaluation import event_prf

    drum_model.cache_clear()
    gens = {"groove": groove_sources, "babyslakh": babyslakh_sources, "synthetic": synthetic_sources,
            "unit": unit_sources, "electronic": electronic_sources}
    res: dict = defaultdict(lambda: defaultdict(list))
    for name in args.sources:
        for key, y, hits, approx in gens[name]():
            dom, split = key.split("/")[:2]
            if split != "test":
                continue
            for clf in ("rules", "model"):
                params = DrumParams.for_approximate_stem() if approx else DrumParams()
                params.classifier = clf
                est = transcribe_drums(y, SR, params)
                for c in MODEL_CLASSES:
                    r = [h.time for h in hits if category(h.instrument) == c]
                    e = [h.time for h in est if category(h.instrument) == c]
                    if r or e:
                        res[(dom, clf)][c].append(event_prf(r, e, 0.05).f1)
            print(key, flush=True)
    for (dom, clf), by in sorted(res.items()):
        print(f"{dom:18s} {clf:6s} " + " ".join(f"{c}:{np.mean(v):.2f}" for c, v in by.items()))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--sources", default="synthetic,unit,electronic,groove,babyslakh", type=lambda s: s.split(","))
    e.add_argument("--force", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--hidden", type=int, default=64)
    t.add_argument("--epochs", type=int, default=120)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--domain-weight", default="babyslakh_demucs=0.5,babyslakh_hpss=0.5,electronic=0.5",
                   type=lambda s: {k: float(v) for k, v in (x.split("=") for x in s.split(",") if x)},
                   help="relative weight of a domain (default 1); BabySlakh's rendered MIDI labels are looser")
    c = sub.add_parser("compare")
    c.add_argument("--sources", default="synthetic,groove,babyslakh", type=lambda s: s.split(","))
    args = ap.parse_args(argv)
    return {"extract": cmd_extract, "train": cmd_train, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
