"""Fast component evaluation: re-run one analysis stage with the current code on a finished run.

    python -I bench/component_eval.py rhythm --run data/eval/r0_gs --separation none
    python -I bench/component_eval.py tonal  --run data/eval/r0_gs --separation none --save data/eval/c_tonal.json
    python -I bench/component_eval.py drums  --run data/eval/r0_bs --separation auto --compare data/eval/c_drums.json

A full ``run_eval.py run`` saves every analysis (data/eval/<run>/analyses). This tool takes the inputs a stage
does not recompute from there (transcribed tracks, beat grid) and the audio from the stem cache, re-runs only
the chosen stage (``rhythm``: tempo / beats / meter / downbeats, ``tonal``: key / chords, ``drums``: drum
transcription) and scores it with the same metrics as run_eval.py, in seconds instead of minutes: nothing is
separated or transcribed again. ``--compare`` prints the change against an earlier ``--save``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "bench")):
    if p not in sys.path:
        sys.path.insert(0, p)
if os.environ.get("MSM_EVAL_CODE"):  # evaluate a snapshot of the msm package (before anything imports msm)
    sys.path.insert(0, os.environ["MSM_EVAL_CODE"])

import numpy as np  # noqa: E402

import eval_datasets as ed  # noqa: E402
import run_eval as rv  # noqa: E402

STAGES = ("rhythm", "tonal", "drums")
KEYS = {
    "rhythm": ("tempo_ok", "tempo_ok_oct", "ts_ok", "beat_f", "beat_f_any", "downbeat_f"),
    "tonal": ("key_score", "chord_majmin", "chord_root"),
    "drums": ("drums_any", "drum_kick", "drum_snare", "drum_hihat", "drum_tom", "drum_cymbal"),
}


def load_stems(separation: str, item: ed.Item | str) -> tuple[dict[str, np.ndarray], dict] | None:
    import soundfile as sf

    key = rv.stem_key(item) if isinstance(item, ed.Item) else rv._safe(item)
    path = rv.STEM_CACHE / separation / f"{key}.flac"
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data, _sr = sf.read(str(path), dtype="float32", always_2d=True)
    return {n: np.ascontiguousarray(data[:, i]) * meta["scale"] for i, n in enumerate(meta["names"])}, meta


def evaluate(job: tuple[str, str, str, ed.Item]) -> dict | None:
    stage, run_dir, separation, item = job
    from msm.analysis import pipeline as pl
    from msm.analysis.features import SR, AudioFeatures
    from msm.analysis.rhythm import analyze_rhythm

    apath = Path(run_dir) / "analyses" / f"{rv._safe(item.id)}.json"
    loaded = load_stems(item.meta.get("separation") or separation, item)
    if not apath.exists() or loaded is None:
        return None
    stems, meta = loaded
    result = pl.AnalysisResult.load(apath)
    gt = ed.load_gt(item)
    n = min(v.size for v in stems.values())
    stems = {k: v[:n] for k, v in stems.items()}
    mix = stems["mix"] if "mix" in stems else np.sum(list(stems.values()), axis=0)
    mix_db = pl._rms_db(mix)
    stem_db = {k: pl._rms_db(v) for k, v in stems.items()}
    present = {k for k, v in stem_db.items() if v - mix_db > pl.SILENT_STEM_DB}
    if stage == "rhythm":
        feats = AudioFeatures(mix, SR)
        rr = analyze_rhythm(feats)
        grid = rr.grid
        result.rhythm = {k: v for k, v in rr.to_dict().items() if k != "grid"}
        # the beat level and the second bar-line pass use the run's notes, drums and chords, as the pipeline does
        if not (result.options or {}).get("bpm"):
            grid = pl.refine_tempo_level(grid, result.tracks)
        grid = pl.refine_bar_lines(feats, grid, result.tracks, result.chords)
        first = pl._first_event_time(result.tracks)
        if first is not None:
            grid.trim_leading(first)
        result.grid = grid
    elif stage == "tonal":
        opts = pl.AnalysisOptions.from_dict(result.options)
        result.key, key_res, result.chords = pl.analyze_tonal(mix, stems, present, meta["engine"], result.tracks,
                                                              result.grid, opts)
        result.key_confidence = key_res.confidence
        extra = {"key_candidates": [[k.name, round(float(s), 4)] for k, s in key_res.candidates[:6]]}
    elif stage == "drums":
        t = pl.analyze_drums(stems, present, bool(meta["approximate"]), stem_db, mix_db, result.duration)
        result.tracks = [x for x in result.tracks if x.kind != "drums"] + ([t] if t is not None else [])
    rec = {"id": item.id, "dataset": item.dataset, "category": item.category}
    if stage == "rhythm":  # the scores behind the choices (to fit the confidences on)
        rec["rhythm"] = {k: result.rhythm.get(k) for k in ("levels", "meter_scores", "tempo_candidates",
                                                            "subdivision", "time_signature")}
    elif stage == "tonal":
        rec.update(extra)
    try:
        rec["analysis"] = rv.analysis_metrics(result, gt)
    except Exception as e:  # noqa: BLE001
        rec["analysis_error"] = f"{type(e).__name__}: {e}"
    return rec


# confidence -> correctness pairs whose separation (AUROC) is printed for each stage
CALIBRATION = {
    "rhythm": (("tempo_conf", "tempo_ok"), ("meter_conf", "ts_ok")),
    "tonal": (("key_conf", "key_score"),),
}


def auroc(scores, labels) -> float | None:
    """Probability that a right answer has a higher confidence than a wrong one (0.5 = says nothing)."""
    pos = [s for s, ok in zip(scores, labels) if ok]
    neg = [s for s, ok in zip(scores, labels) if not ok]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def calibration(stage: str, recs: list[dict]) -> dict[str, float]:
    """AUROC of each confidence against its answer being right (key: exactly right) over all items."""
    out = {}
    for conf, ok in CALIBRATION.get(stage, ()):
        rows = [(r["analysis"][conf], r["analysis"][ok]) for r in recs
                if conf in r.get("analysis", {}) and ok in r.get("analysis", {})]
        a = auroc([c for c, _ in rows], [(o == 1) if ok == "key_score" else bool(o) for _, o in rows])
        if a is not None:
            out[conf] = round(a, 4)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--run", required=True, help="a finished run_eval.py run (with analyses/)")
    ap.add_argument("--separation", default="none", help="stem cache to read (none / builtin / auto)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--match", default=None, help="only item ids containing this text")
    ap.add_argument("--save", default=None, help="write the per-item records and summary to this JSON file")
    ap.add_argument("--compare", default=None, help="an earlier --save to compare with")
    args = ap.parse_args(argv)
    run_dir = Path(args.run)
    recs_by_id = {r["id"]: r for r in rv.load_results(run_dir)}
    datasets = sorted({r["dataset"] for r in recs_by_id.values()})
    ytlike = any((r.get("meta") or {}).get("ytlike") for r in recs_by_id.values())
    items = [it for it in (ed.ytlike_items() if ytlike else ed.all_items(datasets))
             if "analysis" in recs_by_id.get(it.id, {}) and (not args.match or args.match in it.id)]
    jobs = [(args.stage, str(run_dir), args.separation, it) for it in items]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        recs = [r for r in ex.map(evaluate, jobs, chunksize=4) if r is not None]
    for r in recs:  # keep the run's dataset / category labels
        base = recs_by_id.get(r["id"])
        if base:
            r["dataset"], r["category"] = base["dataset"], base["category"]
    summary = rv.summarize(recs)
    keys = KEYS[args.stage]
    before = None
    if args.compare and Path(args.compare).exists():
        before = json.loads(Path(args.compare).read_text(encoding="utf-8"))["summary"]
    print(f"{args.stage}: {len(recs)} items")
    for group, s in summary.items():
        cells = []
        for k in keys:
            v = s.get(k)
            if v is None:
                continue
            cell = f"{k} {100 * v:.1f}"
            if before and group in before and before[group].get(k) is not None:
                cell += f" ({100 * (v - before[group][k]):+.1f})"
            cells.append(cell)
        print(f"  {group} [{s['items']}]: " + ", ".join(cells))
    calib = calibration(args.stage, recs)
    if calib:
        print("  confidence AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in calib.items()))
    if args.save:
        Path(args.save).write_text(json.dumps({"summary": summary, "records": recs, "calibration": calib},
                                              ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
