"""Train the instrument classifier (msm/analysis/models/timbre_mlp.json).

    python -I bench/train_timbre_model.py extract   # per-note timbre features -> data/eval/timbre_features/*.npz
    python -I bench/train_timbre_model.py train     # fit, evaluate on held-out data, write the model

Training data: the notes the analysis found in finished evaluation runs (data/eval/<run>/analyses, see
run_eval.py), looked at in the cached stem they came from (data/eval/stems/<separation>), labelled with the
instrument of the reference note they match (onset within 50 ms, same pitch class; unmatched notes are
left out):

* GuitarSet (CC BY 4.0): every note is a guitar; player 05 held out
* MAESTRO v3 (CC BY-NC-SA 4.0): every note is a piano; every fifth excerpt held out
* BabySlakh (CC BY 4.0): per-stem instrument classes of its MIDI, in Demucs and builtin stems;
  Track00011-00020 held out
* the YouTube-like copies of these (run y5: codecs, loudness, reverb), split with their source

Torch is only needed here; the package runs the model with numpy.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "bench")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import eval_datasets as ed  # noqa: E402

FEAT_DIR = ROOT / "data" / "eval" / "timbre_features"
EVAL = ROOT / "data" / "eval"
SLAKH_FAMILY = {
    "Piano": "keyboard", "Chromatic Percussion": "keyboard", "Organ": "organ", "Guitar": "guitar", "Bass": "bass",
    "Strings": "strings", "Strings (continued)": "strings", "Ensemble": "strings", "Brass": "brass",
    "Reed": "wind", "Pipe": "wind", "Synth Lead": "synth", "Synth Pad": "synth",
}
# (run, separation of its stems, dataset, every note's family or None for per-stem truth)
RUNS = (("r4_gs", "none", "guitarset", "guitar"), ("r4_ma", "none", "maestro", "keyboard"),
        ("r5_bs", "auto", "babyslakh", None), ("r3_bsb", "builtin", "babyslakh", None),
        ("y5", None, "ytlike", None))
PER_TRACK = 600  # notes looked at per track at most


def split_of(item: ed.Item) -> str:
    if item.dataset == "guitarset":
        return "test" if item.id.split("/")[-1].startswith("05_") else "train"
    if item.dataset == "babyslakh":
        return "test" if int(re.search(r"Track(\d+)", item.id).group(1)) > 10 else "train"
    if item.dataset == "maestro":
        return "test" if sum(map(ord, item.id)) % 5 == 0 else "train"
    return "train"


def match_labels(notes, ref: list[tuple[str, list]], tol: float = 0.05) -> list[str | None]:
    """The reference family each note matches (greedy, nearest onset, same pitch class), or None."""
    refs = sorted(((n.start, n.pitch % 12, fam) for fam, ns in ref for n in ns), key=lambda r: r[0])
    starts = [r[0] for r in refs]
    used = [False] * len(refs)
    out: list[str | None] = [None] * len(notes)
    for k in sorted(range(len(notes)), key=lambda k: notes[k].start):
        n = notes[k]
        i = bisect.bisect_left(starts, n.start - tol)
        best = None
        while i < len(refs) and refs[i][0] <= n.start + tol:
            if not used[i] and refs[i][1] == n.pitch % 12:
                d = abs(refs[i][0] - n.start)
                if best is None or d < best[0]:
                    best = (d, i)
            i += 1
        if best is not None:
            used[best[1]] = True
            out[k] = refs[best[1]][2]
    return out


def _jobs():
    yt = {ed.safe_id(it.id) + "|" + it.dataset: it for it in ed.ytlike_items()}
    for run, sep, dataset, truth in RUNS:
        adir = EVAL / run / "analyses"
        if not adir.exists():
            continue
        if dataset == "ytlike":
            for f in sorted(adir.glob("*.json")):
                prefix = f.name.split("__")[0]
                ds = {"gs": "guitarset", "bs": "babyslakh", "ma": "maestro"}.get(prefix)
                it = yt.get(f.stem + "|" + str(ds))
                if it is not None:
                    yield run, it.meta["separation"], it, {"guitarset": "guitar", "maestro": "keyboard"}.get(ds), str(f)
            continue
        items = {ed.safe_id(it.id): it for it in ed.all_items([dataset])}
        for f in sorted(adir.glob("*.json")):
            it = items.get(f.stem)
            if it is not None:
                yield run, sep, it, truth, str(f)


def extract_one(job) -> str:
    run, sep, item, truth, apath = job
    from component_eval import load_stems
    from msm.analysis.pipeline import AnalysisResult
    from msm.analysis.timbre import Spectrum, _spread, note_features, stem_audio

    out = FEAT_DIR / f"{run}__{split_of(item)}__{ed.safe_id(item.id)}.npz"
    if out.exists():
        return f"{out.name}: cached"
    loaded = load_stems(sep, item)
    if loaded is None:
        return f"{out.name}: no stems"
    stems, _meta = loaded
    res = AnalysisResult.load(Path(apath))
    gt = ed.load_gt(item)
    if truth:
        ref = [(truth, gt.notes or [])]
    else:
        ref = [(SLAKH_FAMILY.get(cls, "other"), ns) for cls, ns in (gt.stems or [])]
    Xs, ys, kinds = [], [], []
    specs = {}
    for t in res.tracks:
        y = stem_audio(t.stem, stems)
        if t.kind == "drums" or not t.notes or y is None:
            continue
        labels = match_labels(t.notes, ref)
        keep = [(n, lab) for n, lab in zip(t.notes, labels) if lab is not None and lab != "other"]
        if not keep:
            continue
        keep = _spread(keep, PER_TRACK)
        if id(y) not in specs:
            specs[id(y)] = Spectrum.of(y, 22050)
        X = note_features(specs[id(y)], [n for n, _ in keep], t.notes)
        Xs.append(X)
        ys += [lab for _, lab in keep]
        kinds += [f"{t.kind}{'/derived' if t.derived else ''}/{t.stem}"] * len(keep)
    if not Xs:
        return f"{out.name}: no labelled notes"
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=np.concatenate(Xs), y=np.array(ys), track=np.array(kinds))
    return f"{out.name}: {len(ys)} notes {dict(Counter(ys))}"


def cmd_extract(args) -> int:
    jobs = list(_jobs())
    print(f"{len(jobs)} analyses", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for k, msg in enumerate(ex.map(extract_one, jobs, chunksize=2)):
            if k % 25 == 0 or "no " in msg:
                print(f"[{k + 1}/{len(jobs)} {time.time() - t0:.0f}s] {msg}", flush=True)
    return 0


# ----------------------------------------------------------------------------- training
def load_split(split: str):
    from msm.analysis.timbre import FAMILIES

    by = defaultdict(list)
    for f in sorted(FEAT_DIR.glob("*.npz")):
        run, sp, item = f.stem.split("__", 2)
        if sp != split:
            continue
        d = np.load(f)
        ok = np.isfinite(d["X"]).all(axis=1)
        y = np.array([FAMILIES.index(v) for v in d["y"]])
        by[run].append((d["X"][ok], y[ok], d["track"][ok], item))
    return by


def cmd_train(args) -> int:
    import torch

    from msm.analysis.timbre import FAMILIES, FEATURE_NAMES, TimbreModel

    train = load_split("train")
    if not train:
        print("no features: run 'extract' first", file=sys.stderr)
        return 2
    X = np.concatenate([x for v in train.values() for x, *_ in v])
    y = np.concatenate([t for v in train.values() for _, t, *_ in v])
    run_of = np.concatenate([np.full(x.shape[0], r) for r, v in train.items() for x, *_ in v])
    # a class weighs (its share of the notes) ** (1 - balance): balance 1 = every class the same;
    # inside a class every run (domain) weighs the same
    W = np.zeros(len(y))
    for c in np.unique(y):
        runs = np.unique(run_of[y == c])
        share = float(np.mean(y == c)) ** (1.0 - args.balance)
        for r in runs:
            m = (y == c) & (run_of == r)
            W[m] = share / (m.sum() * len(runs))
    W = W / W.mean()
    counts = Counter(FAMILIES[c] for c in y)
    print("training notes:", dict(counts), "per run:", dict(Counter(run_of)), flush=True)
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    short = FEATURE_NAMES.index("short")
    mean[short], std[short] = 0.0, 1.0
    Xn = (X - mean) / std
    torch.manual_seed(args.seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], args.hidden), torch.nn.ReLU(),
                              torch.nn.Dropout(0.1), torch.nn.Linear(args.hidden, len(FAMILIES)))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    Xt, yt, Wt = (torch.tensor(Xn, dtype=torch.float32), torch.tensor(y), torch.tensor(W, dtype=torch.float32))
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(Xt), 512):
            idx = perm[i:i + 512]
            loss = (torch.nn.functional.cross_entropy(net(Xt[idx]), yt[idx], reduction="none") * Wt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        if ep % 10 == 9:
            print(f"epoch {ep + 1}: loss {total / len(Xt):.4f}", flush=True)
    net.eval()
    lin1, lin2 = net[0], net[3]
    model = TimbreModel({
        "version": 1, "classes": list(FAMILIES), "features": list(FEATURE_NAMES), "hidden": args.hidden,
        "trained_on": "GuitarSet (players 00-04; CC BY 4.0), MAESTRO v3 (80 % of the excerpts; CC BY-NC-SA 4.0), "
                      "BabySlakh Track00001-00010 (CC BY 4.0), with YouTube-like copies",
        "mean": mean.tolist(), "std": std.tolist(),
        "w1": lin1.weight.detach().numpy().T.tolist(), "b1": lin1.bias.detach().numpy().tolist(),
        "w2": lin2.weight.detach().numpy().T.tolist(), "b2": lin2.bias.detach().numpy().tolist()})
    report(model, load_split("test"))
    if args.dry_run:
        return 0
    from msm.analysis.timbre import MODEL_PATH

    def rounded(v):
        if isinstance(v, list):
            return [rounded(x) for x in v]
        return round(v, 5) if isinstance(v, float) else v

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps({k: rounded(v) for k, v in model.to_dict().items()}, ensure_ascii=False),
                          encoding="utf-8")
    print("wrote", MODEL_PATH, f"({MODEL_PATH.stat().st_size // 1024} KB)")
    return 0


def report(model, test) -> None:
    """Held-out note accuracy and track accuracy (the family that wins a track's notes, as the pipeline does)."""
    from msm.analysis.timbre import FAMILIES, FEATURE_NAMES

    lvl = FEATURE_NAMES.index("level_rel")
    for run, items in sorted(test.items()):
        conf = defaultdict(Counter)
        note_ok = note_n = 0
        tr_ok = tr_n = tr_ok_log = 0
        for X, y, track, _item in items:
            if not len(y):
                continue
            P = model.predict_proba(X)
            note_ok += int((P.argmax(axis=1) == y).sum())
            note_n += len(y)
            for t in np.unique(track):
                m = track == t
                if m.sum() < 4:
                    continue
                w = np.exp(np.clip(X[m, lvl], -3, 3))
                mean = (P[m] * w[:, None]).sum(axis=0)
                if "bass/" not in t:  # a non-bass stem is never called bass
                    mean[FAMILIES.index("bass")] = 0
                logm = (np.log(np.maximum(P[m], 1e-4)) * w[:, None]).sum(axis=0)
                if "bass/" not in t:
                    logm[FAMILIES.index("bass")] = -np.inf
                truth = Counter(y[m]).most_common(1)[0][0]
                guess = int(mean.argmax())
                tr_ok += guess == truth
                tr_ok_log += int(logm.argmax()) == truth
                tr_n += 1
                conf[FAMILIES[truth]][FAMILIES[guess]] += 1
        print(f"held-out {run:7s} notes {note_ok / max(1, note_n):.3f} ({note_n})  tracks {tr_ok / max(1, tr_n):.3f} "
              f"(log {tr_ok_log / max(1, tr_n):.3f}, {tr_n})  " + "; ".join(f"{k}->{dict(v)}" for k, v in sorted(conf.items())), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--workers", type=int, default=6)
    t = sub.add_parser("train")
    t.add_argument("--hidden", type=int, default=48)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--balance", type=float, default=0.5, help="0: classes weigh by their notes, 1: all the same")
    t.add_argument("--dry-run", action="store_true", help="evaluate only, keep the current model file")
    args = ap.parse_args(argv)
    return {"extract": cmd_extract, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
