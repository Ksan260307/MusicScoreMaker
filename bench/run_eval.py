"""Large-scale evaluation: analyse dataset excerpts, build scores, compare with ground truth.

    python -I bench/run_eval.py run --out data/eval/full --workers 2
    python -I bench/run_eval.py run --out data/eval/full --reuse-analysis   # re-score only
    python -I bench/run_eval.py report --out data/eval/full
    python -I bench/run_eval.py fingering                                     # oracle TAB fingering (GuitarSet)

Separated stems are cached as 16-bit FLAC in data/eval/stems so that a re-run
after an analysis change skips Demucs. Results are JSON lines (one per item,
one file per worker); ``report`` aggregates them into report.md / summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "bench")):
    if p not in sys.path:
        sys.path.insert(0, p)
if os.environ.get("MSM_EVAL_CODE"):  # evaluate a snapshot of the msm package (e.g. the baseline)
    sys.path.insert(0, os.environ["MSM_EVAL_CODE"])

import numpy as np  # noqa: E402

import eval_datasets as ed  # noqa: E402
from msm.analysis.parts import PartConfig, default_parts  # noqa: E402
from msm.evaluation import PRF, beat_f_measure, chord_accuracy, key_score, note_prf, tempo_match  # noqa: E402
from msm.evaluation import event_prf  # noqa: E402
from msm.model import NoteEvent  # noqa: E402

STEM_CACHE = ROOT / "data" / "eval" / "stems"
DATASETS = ("guitarset", "babyslakh", "groove", "maestro")  # "ytlike" (derived copies) on request


def _safe(item_id: str) -> str:
    return item_id.replace("/", "__").replace("@", "_at_")


def stem_key(item: ed.Item) -> str:
    """Stem cache name: a YouTube-like copy shares its source's id but not its audio, so its stems are kept apart."""
    yt = item.meta.get("ytlike")
    return _safe(item.id) + (f"__yt-{yt['recipe']}" if yt else "")


def _prf(p: PRF) -> dict:
    return {"p": round(p.precision, 4), "r": round(p.recall, 4), "f": round(p.f1, 4), "n_ref": p.n_ref,
            "n_est": p.n_est}


# ----------------------------------------------------------------------------- stem cache
_STEM_PATH: dict[str, Path | None] = {"path": None}


def _install_stem_cache():
    import soundfile as sf

    from msm.analysis import pipeline
    from msm.analysis.separation import SeparationResult

    orig = pipeline.separate

    def cached(audio, method="auto", model_name="htdemucs", progress=None):
        path = _STEM_PATH["path"]
        if path is not None and path.exists() and path.with_suffix(".json").exists():
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if meta.get("method") == method:
                data, sr = sf.read(str(path), dtype="float32", always_2d=True)
                stems = {n: np.ascontiguousarray(data[:, i]) * meta["scale"] for i, n in enumerate(meta["names"])}
                return SeparationResult(stems, sr, meta["engine"], meta["approximate"], list(meta["warnings"]))
        if os.environ.get("MSM_EVAL_CACHED_STEMS_ONLY") and method not in ("none", "builtin"):
            # re-evaluation on cached stems: never run (and never download) the separation model
            raise RuntimeError(f"no cached {method} stems for this item ({path})")
        res = orig(audio, method, model_name, progress)
        if path is not None:
            names = list(res.stems)
            arr = np.stack([np.asarray(res.stems[n], dtype=np.float32) for n in names], axis=1)
            scale = float(np.max(np.abs(arr))) / 0.99 or 1.0
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(path), arr / scale, res.sr, subtype="PCM_16", format="FLAC")
            path.with_suffix(".json").write_text(json.dumps(
                {"names": names, "scale": scale, "engine": res.engine, "approximate": res.approximate,
                 "warnings": res.warnings, "method": method}), encoding="utf-8")
        return res

    pipeline.separate = cached


# ----------------------------------------------------------------------------- metrics
def _dedupe(notes: list[NoteEvent], tol: float = 0.05) -> list[NoteEvent]:
    out: list[NoteEvent] = []
    last: dict[int, float] = {}
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        if n.pitch in last and n.start - last[n.pitch] < tol:
            continue
        last[n.pitch] = n.start
        out.append(n)
    return out


def _drum_cat(name: str) -> str:
    if name.startswith("hihat"):
        return "hihat"
    if name.startswith("tom"):
        return "tom"
    if name in ("crash", "ride"):
        return "cymbal"
    return name


def pitched_tracks(result, include_derived=False):
    return [t for t in result.tracks if t.kind != "drums" and (include_derived or not t.derived)]


def analysis_metrics(result, gt: ed.GroundTruth) -> dict:
    dur = result.duration
    grid = result.grid
    m: dict = {"duration": round(dur, 2), "tempo_est": round(grid.tempo, 2), "ts_est": str(grid.time_signature),
               "separation": result.separation.get("engine"), "warnings": list(result.warnings),
               "tracks": [{"name": t.name, "kind": t.kind, "derived": t.derived, "engine": t.engine,
                           "notes": len(t.notes), "hits": len(t.drum_hits)} for t in result.tracks]}
    # the analysis's own confidences: does a low value flag a wrong answer? (component_eval.py --calibration)
    rh = result.rhythm or {}
    for k, v in (("tempo_conf", rh.get("tempo_confidence")), ("meter_conf", rh.get("meter_confidence")),
                 ("key_conf", result.key_confidence)):
        if isinstance(v, (int, float)):
            m[k] = round(float(v), 4)
    if gt.tempo:
        m["tempo_ref"] = round(gt.tempo, 2)
        m["tempo_ok"] = tempo_match(grid.tempo, gt.tempo)
        m["tempo_ok_oct"] = tempo_match(grid.tempo, gt.tempo, allow_octave=True)
    if gt.time_signature:
        m["ts_ref"] = gt.time_signature
        m["ts_ok"] = str(grid.time_signature) == gt.time_signature
    if gt.beats is not None and gt.beats.size:
        est = np.asarray(grid.beat_times, dtype=float)
        m["beat_f"] = round(beat_f_measure(gt.beats, est, 0.07, t_max=dur).f1, 4)
        # tempo-octave tolerant: also try every other estimated beat / doubled beats
        alt = [est[::2], est[1::2], np.sort(np.concatenate([est, (est[:-1] + est[1:]) / 2]))]
        m["beat_f_any"] = round(max([m["beat_f"]] + [beat_f_measure(gt.beats, a, 0.07, t_max=dur).f1 for a in alt]), 4)
    if gt.downbeats is not None and gt.downbeats.size:
        m["downbeat_f"] = round(beat_f_measure(gt.downbeats, grid.downbeat_times(), 0.07, t_max=dur).f1, 4)
    if gt.key is not None:
        m["key_ref"], m["key_est"] = gt.key.name, result.key.name
        m["key_score"] = key_score(result.key, gt.key)
    if gt.chords:
        m["chord_majmin"] = round(chord_accuracy(gt.chords, result.chords, "majmin", t_min=0.0,
                                                 t_max=min(dur, gt.chords[-1].end)), 4)
        m["chord_root"] = round(chord_accuracy(gt.chords, result.chords, "root", t_min=0.0,
                                               t_max=min(dur, gt.chords[-1].end)), 4)
    if gt.notes is not None:
        est = _dedupe([n for t in pitched_tracks(result) for n in t.notes])
        m["notes"] = _prf(note_prf(gt.notes, est, 0.05))
        m["notes_chroma"] = _prf(note_prf(gt.notes, est, 0.05, octave_invariant=True))
        m["onsets"] = _prf(event_prf(sorted({round(n.start, 2) for n in gt.notes}),
                                     sorted({round(n.start, 2) for n in est}), 0.05))
        best = None
        for t in pitched_tracks(result):
            f = note_prf(gt.notes, t.notes, 0.05)
            if best is None or f.f1 > best[1].f1:
                best = (t.name, f)
        if best:
            m["notes_best_track"] = {"track": best[0], **_prf(best[1])}
    if gt.bass is not None:
        est = [n for t in pitched_tracks(result) if t.kind == "bass" for n in t.notes]
        m["bass"] = _prf(note_prf(gt.bass, est, 0.05))
        m["bass_chroma"] = _prf(note_prf(gt.bass, est, 0.05, octave_invariant=True))
    if gt.stems:
        # Slakh renders some patches an octave away from their MIDI (e.g. the basses sound an octave
        # lower): shift every reference stem by the octave that matches the transcription best
        union = _dedupe([n for t in pitched_tracks(result) for n in t.notes])
        est_bass = [n for t in pitched_tracks(result) if t.kind == "bass" for n in t.notes]
        fixed, fixed_bass, shifts = [], [], []
        for cls, notes in gt.stems:
            def matches(sh, notes=notes):
                return note_prf([NoteEvent(n.start, n.end, n.pitch + sh) for n in notes], union, 0.05).matches

            best = max((-12, 0, 12), key=lambda sh: (matches(sh), sh == 0))
            moved = [NoteEvent(n.start, n.end, n.pitch + best) for n in notes]
            fixed.extend(moved)
            shifts.append(best)
            if cls == "Bass":
                fixed_bass.extend(moved)
        m["octave_shifts"] = shifts
        m["notes_octfix"] = _prf(note_prf(sorted(fixed, key=lambda n: n.start), union, 0.05))
        if fixed_bass:
            m["bass_octfix"] = _prf(note_prf(sorted(fixed_bass, key=lambda n: n.start), est_bass, 0.05))
    if gt.drums is not None:
        est = [t for t in result.tracks if t.kind == "drums"]
        est_hits = [h for t in est for h in t.drum_hits]
        by = {}
        for cat in ("kick", "snare", "hihat", "tom", "cymbal"):
            r = [h.time for h in gt.drums if _drum_cat(h.instrument) == cat]
            e = [h.time for h in est_hits if _drum_cat(h.instrument) == cat]
            if r or e:
                by[cat] = _prf(event_prf(r, e, 0.05))
        m["drums"] = by
        m["drums_any"] = _prf(event_prf(sorted({round(h.time, 3) for h in gt.drums}),
                                        sorted({round(h.time, 3) for h in est_hits}), 0.05))
    return m


# ----------------------------------------------------------------------------- scores
def roundtrip_errors(score, rep) -> list[str]:
    from msm.score.musicxml import written_shift

    errs = []
    for i, p in enumerate(score.parts):
        if p.is_percussion or p.notation == "chords":
            continue
        sh = written_shift(p)
        for st in range(1, len(p.staves) + 1):
            exp = sorted((e.tick, e.dur, q + sh) for v in p.voices if v.staff == st for e in v.events
                         for q in e.pitches)
            got = rep.events(f"P{i + 1}", st)
            if exp != got:
                errs.append(f"{p.name} staff {st}: {len(exp)} vs {len(got)}")
    return errs


def part_stats(p, measures: int) -> dict:
    ev = [e for v in p.voices for e in v.events if e.pitches or e.drums]
    if not ev:
        return {"name": p.name, "notation": p.notation, "events": 0}
    durs = np.array([e.dur for e in ev])
    odd = np.array([(e.tick % 3 != 0) or (e.dur % 3 != 0) for e in ev])
    st = {"name": p.name, "instrument": p.instrument.id if hasattr(p.instrument, "id") else str(p.instrument),
          "notation": p.notation, "events": len(ev), "per_measure": round(len(ev) / max(1, measures), 2),
          "short": round(float(np.mean(durs < 3)), 4), "odd": round(float(np.mean(odd)), 4),
          "max_chord": max(len(e.pitches) for e in ev), "warnings": list(p.warnings)}
    fr = [f for e in ev if e.frets for _, f in e.frets]
    if fr:
        st["fret_max"] = int(max(fr))
        st["fret_mean"] = round(float(np.mean(fr)), 2)
    return st


def build_parts(result, item: ed.Item) -> list[PartConfig]:
    parts = default_parts(result.tracks, has_chords=any(c.chord is not None for c in result.chord_chart))
    if item.dataset == "guitarset":
        cands = [t for t in pitched_tracks(result) if t.notes]
        if cands:
            main = max(cands, key=lambda t: len(t.notes))
            parts.append(PartConfig(id="gtab", source=main.name, instrument="guitar", notation="staff_tab",
                                    name="ギターTAB（評価用）"))
    return parts


def score_metrics(result, item: ed.Item, levels: list[int]) -> tuple[list[dict], dict]:
    from msm.score import ScoreOptions, build_score, to_musicxml
    from msm.score.verify import verify_musicxml

    out, scores = [], {}
    for level in levels:
        rec: dict = {"level": level}
        try:
            parts = [PartConfig(**p.to_dict()) for p in build_parts(result, item)]
            t0 = time.perf_counter()
            score = build_score(result, parts, ScoreOptions(difficulty=level))
            xml = to_musicxml(score)
            rec["build_s"] = round(time.perf_counter() - t0, 3)
            rep = verify_musicxml(xml)
            rec.update(parts=len(score.parts), measures=score.measure_count, xml_kb=round(len(xml) / 1024, 1),
                       errors=len(rep.errors), error_samples=rep.errors[:5],
                       roundtrip=roundtrip_errors(score, rep), warnings=list(score.warnings),
                       key=score.key.name if hasattr(score.key, "name") else str(score.key),
                       part_stats=[part_stats(p, score.measure_count) for p in score.parts])
            scores[level] = score
        except Exception as e:  # noqa: BLE001 — record and continue
            rec["exception"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc(limit=6)
        out.append(rec)
    return out, scores


# ----------------------------------------------------------------------------- fingering
def _gt_events(gt: ed.GroundTruth, tol: float = 0.03):
    """Group GuitarSet notes into simultaneous events: [(time, [note indices])]."""
    groups: list[tuple[float, list[int]]] = []
    for i, n in enumerate(gt.notes):
        if groups and n.start - groups[-1][0] <= tol:
            groups[-1][1].append(i)
        else:
            groups.append((n.start, [i]))
    return groups


def oracle_fingering(gt: ed.GroundTruth, levels=(5, 3)) -> dict:
    """Fret the ground-truth notes and compare the strings with the performer's."""
    from msm.instruments import get_instrument
    from msm.score.fretboard import Fretboard, assign_frets
    from msm.score.model import Event

    board = Fretboard(get_instrument("guitar").tuning())
    groups = _gt_events(gt)
    events = []
    for k, (t, idx) in enumerate(groups):
        tick = int(round(t * 24))
        nxt = int(round(groups[k + 1][0] * 24)) if k + 1 < len(groups) else tick + 12
        pitches = tuple(sorted({gt.notes[i].pitch for i in idx}))
        events.append(Event(tick, max(1, nxt - tick), pitches))
    out = {}
    for level in levels:
        fretted, dropped = assign_frets(events, board, level)
        ok = n = 0
        fret_err = []
        for (t, idx), ev in zip(groups, fretted):
            avail = {i: gt.notes[i].pitch for i in idx}
            for p, (s, f) in zip(ev.pitches, ev.frets or ()):
                j = next((i for i, q in avail.items() if q == p), None)
                if j is None:
                    continue
                del avail[j]
                n += 1
                ok += gt.strings[j] == s
                fret_err.append(abs(gt.frets[j] - f))
        out[level] = {"string_acc": round(ok / n, 4) if n else None, "n": n, "dropped": dropped,
                      "fret_mae": round(float(np.mean(fret_err)), 3) if fret_err else None}
    # naive baseline: every note at its lowest fret
    ok = n = 0
    for i, note in enumerate(gt.notes):
        pos = board.positions(note.pitch)
        if not pos:
            continue
        s, f = min(pos, key=lambda sf: (sf[1], -sf[0]))
        n += 1
        ok += gt.strings[i] == s
    out["lowest_fret_baseline"] = {"string_acc": round(ok / n, 4) if n else None, "n": n}
    return out


def e2e_fingering(score, result, gt: ed.GroundTruth, tol: float = 0.08) -> dict | None:
    part = next((p for p in score.parts if p.id == "gtab" or p.name.startswith("ギターTAB")), None)
    if part is None:
        return None
    seen = set()
    ev = []
    for v in part.voices:
        for e in v.events:
            if not e.frets:
                continue
            for p, (s, f) in zip(e.pitches, e.frets):
                if (e.tick, p) in seen:
                    continue
                seen.add((e.tick, p))
                ev.append((float(result.grid.time_of_tick(e.tick)), p, s, f))
    used = set()
    ok = n = 0
    starts = np.array([n_.start for n_ in gt.notes])
    for t, p, s, f in ev:
        cand = np.nonzero(np.abs(starts - t) <= tol)[0]
        best = None
        for j in cand:
            if j in used or gt.notes[j].pitch != p:
                continue
            if best is None or abs(starts[j] - t) < abs(starts[best] - t):
                best = j
        if best is None:
            continue
        used.add(best)
        n += 1
        ok += gt.strings[best] == s
    return {"string_acc": round(ok / n, 4) if n else None, "matched": n, "tab_notes": len(ev)}


# ----------------------------------------------------------------------------- run
def evaluate_item(item: ed.Item, out_dir: Path, levels: list[int], separation: str, reuse: bool) -> dict:
    from msm.analysis.pipeline import AnalysisOptions, AnalysisResult, analyze

    rec: dict = {"id": item.id, "dataset": item.dataset, "category": item.category, "offset": item.offset,
                 "meta": {k: v for k, v in item.meta.items() if k not in ("jams", "dir")}}
    separation = item.meta.get("separation") or separation  # a YouTube-like copy names its source's setting
    t0 = time.perf_counter()
    gt = ed.load_gt(item)
    rec["meta"].update({k: v for k, v in item.meta.items() if k == "instruments"})
    apath = out_dir / "analyses" / f"{_safe(item.id)}.json"
    try:
        if reuse and apath.exists():
            result = AnalysisResult.load(apath)
            rec["reused"] = True
        else:
            _STEM_PATH["path"] = STEM_CACHE / separation / f"{stem_key(item)}.flac"
            opts = AnalysisOptions(separation=separation, offset=item.offset, duration=item.duration)
            t1 = time.perf_counter()
            result = analyze(item.audio, opts)
            rec["analysis_s"] = round(time.perf_counter() - t1, 2)
            apath.parent.mkdir(parents=True, exist_ok=True)
            result.save(apath)
        rec["timings"] = {k: round(v, 2) for k, v in (result.timings or {}).items()}
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc(limit=8)
        return rec
    try:
        rec["analysis"] = analysis_metrics(result, gt)
    except Exception as e:  # noqa: BLE001
        rec["analysis_error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc(limit=8)
    rec["scores"], scores = score_metrics(result, item, levels)
    if gt.strings is not None:
        try:
            rec["fingering_oracle"] = oracle_fingering(gt)
            if levels and levels[0] in scores:
                rec["fingering_e2e"] = e2e_fingering(scores[levels[0]], result, gt)
        except Exception as e:  # noqa: BLE001
            rec["fingering_error"] = f"{type(e).__name__}: {e}"
    rec["total_s"] = round(time.perf_counter() - t0, 2)
    return rec


def _short(rec: dict) -> str:
    if "error" in rec:
        return f"ERROR {rec['error']}"
    a = rec.get("analysis", {})
    bits = [f"{rec.get('total_s', 0):.0f}s", f"tempo {a.get('tempo_est')}/{a.get('tempo_ref')}"]
    if "beat_f" in a:
        bits.append(f"beatF {a['beat_f']:.2f}")
    if "notes" in a:
        bits.append(f"noteF {a['notes']['f']:.2f}")
    if "bass" in a:
        bits.append(f"bassF {a['bass']['f']:.2f}")
    if "drums" in a:
        bits.append("drums " + " ".join(f"{k}:{v['f']:.2f}" for k, v in a["drums"].items()))
    if "chord_majmin" in a:
        bits.append(f"chord {a['chord_majmin']:.2f}")
    errs = sum(s.get("errors", 0) + len(s.get("roundtrip", [])) + ("exception" in s) for s in rec.get("scores", []))
    bits.append(f"score-issues {errs}")
    return " ".join(bits)


def run_shard(args) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = ed.all_items(args.datasets, args.limit)
    k, n = (int(x) for x in args.shard.split("/"))
    items = items[k::n]
    res_path = out_dir / f"results-{k}.jsonl"
    done = set()
    if res_path.exists() and not args.fresh:
        for line in res_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass
    if args.fresh and res_path.exists():
        res_path.unlink()
    _install_stem_cache()
    try:
        import torch

        torch.set_num_threads(max(1, args.threads))
    except ImportError:
        pass
    levels = [int(x) for x in args.levels.split(",")]
    todo = [it for it in items if it.id not in done]
    print(f"[shard {k}/{n}] {len(todo)} items to evaluate ({len(done)} done)", flush=True)
    for i, item in enumerate(todo, 1):
        rec = evaluate_item(item, out_dir, levels, args.separation, args.reuse_analysis)
        with res_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[shard {k}] {i}/{len(todo)} {item.id}: {_short(rec)}", flush=True)
    return 0


def cmd_run(args) -> int:
    if args.shard:
        return run_shard(args)
    if args.workers <= 1:
        args.shard = "0/1"
        return run_shard(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    threads = max(1, (os.cpu_count() or 2) // args.workers)
    for k in range(args.workers):
        cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "run", "--out", args.out, "--shard",
               f"{k}/{args.workers}", "--datasets", ",".join(args.datasets), "--levels", args.levels,
               "--separation", args.separation, "--threads", str(threads)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.reuse_analysis:
            cmd.append("--reuse-analysis")
        if args.fresh:
            cmd.append("--fresh")
        # (MSM_EVAL_CODE, if set, is inherited through the environment)
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                   TF_NUM_INTRAOP_THREADS=str(threads), TF_NUM_INTEROP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="3",
                   PYTHONIOENCODING="utf-8")
        log = (out_dir / f"shard-{k}.log").open("a", encoding="utf-8")
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT)), log))
    rc = 0
    for p, log in procs:
        rc |= p.wait()
        log.close()
    return rc


# ----------------------------------------------------------------------------- report
def load_results(out_dir: Path) -> list[dict]:
    recs = {}
    for f in sorted(out_dir.glob("results-*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["id"]] = r
    return list(recs.values())


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.mean(xs)), len(xs)) if xs else (None, 0)


def _fmt(v, pct=True):
    if v is None:
        return "—"
    return f"{100 * v:.1f}%" if pct else f"{v:.2f}"


def summarize(recs: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in recs:
        groups[r["dataset"]].append(r)
        groups[f"{r['dataset']}:{r['category']}"].append(r)
    summ = {}
    for g, rs in sorted(groups.items()):
        ok = [r for r in rs if "analysis" in r]
        a = [r["analysis"] for r in ok]
        s: dict = {"items": len(rs), "failed": len(rs) - len(ok)}

        def mean_of(fn):
            vals = []
            for x in a:
                try:
                    vals.append(fn(x))
                except (KeyError, TypeError):
                    pass
            return _mean(vals)[0]

        s["tempo_ok"] = mean_of(lambda x: float(x["tempo_ok"]))
        s["tempo_ok_oct"] = mean_of(lambda x: float(x["tempo_ok_oct"]))
        s["ts_ok"] = mean_of(lambda x: float(x["ts_ok"]))
        s["beat_f"] = mean_of(lambda x: x["beat_f"])
        s["beat_f_any"] = mean_of(lambda x: x["beat_f_any"])
        s["downbeat_f"] = mean_of(lambda x: x["downbeat_f"])
        s["key_score"] = mean_of(lambda x: x["key_score"])
        s["chord_majmin"] = mean_of(lambda x: x["chord_majmin"])
        s["chord_root"] = mean_of(lambda x: x["chord_root"])
        for k in ("notes", "notes_chroma", "notes_octfix", "onsets", "notes_best_track", "bass", "bass_chroma",
                  "bass_octfix", "drums_any"):
            s[k] = mean_of(lambda x, k=k: x[k]["f"])
            s[k + "_p"] = mean_of(lambda x, k=k: x[k]["p"])
            s[k + "_r"] = mean_of(lambda x, k=k: x[k]["r"])
        for cat in ("kick", "snare", "hihat", "tom", "cymbal"):
            s[f"drum_{cat}"] = mean_of(lambda x, c=cat: x["drums"][c]["f"])
        sc = [sr for r in ok for sr in r.get("scores", [])]
        s["score_builds"] = len(sc)
        s["score_exceptions"] = sum("exception" in x for x in sc)
        s["score_xml_errors"] = sum(x.get("errors", 0) > 0 for x in sc)
        s["score_roundtrip_fail"] = sum(bool(x.get("roundtrip")) for x in sc)
        s["build_s"] = _mean([x.get("build_s") for x in sc])[0]
        s["analysis_s"] = _mean([r.get("analysis_s") for r in ok])[0]
        fo = [r["fingering_oracle"] for r in ok if "fingering_oracle" in r]
        if fo:
            s["fing_oracle_L5"] = _mean([x["5"]["string_acc"] if "5" in x else x[5]["string_acc"] for x in fo])[0]
            s["fing_oracle_L3"] = _mean([x["3"]["string_acc"] if "3" in x else x[3]["string_acc"] for x in fo])[0]
            s["fing_baseline"] = _mean([x["lowest_fret_baseline"]["string_acc"] for x in fo])[0]
        fe = [r["fingering_e2e"] for r in ok if r.get("fingering_e2e")]
        if fe:
            s["fing_e2e"] = _mean([x["string_acc"] for x in fe])[0]
        summ[g] = s
    return summ


ROWS = [("tempo_ok", "テンポ一致 (±4%)"), ("tempo_ok_oct", "テンポ一致 (倍/半分許容)"), ("ts_ok", "拍子一致"),
        ("beat_f", "拍 F値 (±70ms)"), ("beat_f_any", "拍 F値 (倍/半分許容)"), ("downbeat_f", "小節頭 F値"),
        ("key_score", "調 (MIREX)"), ("chord_majmin", "コード (maj/min)"), ("chord_root", "コード (根音)"),
        ("notes", "音符 F値 (音高+発音±50ms)"), ("notes_p", "  適合率"), ("notes_r", "  再現率"),
        ("notes_chroma", "音符 F値 (オクターブ無視)"), ("notes_octfix", "音符 F値 (楽器別オクターブ補正)"),
        ("onsets", "発音時刻 F値"),
        ("notes_best_track", "音符 F値 (最良トラック)"), ("bass", "ベース F値"), ("bass_chroma", "ベース F値 (オクターブ無視)"),
        ("bass_octfix", "ベース F値 (オクターブ補正)"),
        ("drums_any", "ドラム (全打点) F値"), ("drum_kick", "キック F値"), ("drum_snare", "スネア F値"),
        ("drum_hihat", "ハイハット F値"), ("drum_tom", "タム F値"), ("drum_cymbal", "シンバル F値"),
        ("fing_oracle_L5", "TAB弦一致 (正解音符→運指, L5)"), ("fing_oracle_L3", "TAB弦一致 (正解音符→運指, L3)"),
        ("fing_baseline", "TAB弦一致 (最低フレット法・参考)"), ("fing_e2e", "TAB弦一致 (音声→楽譜)")]


def write_report(out_dir: Path) -> dict:
    recs = load_results(out_dir)
    summ = summarize(recs)
    (out_dir / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = [g for g in summ if ":" not in g]
    lines = [f"# 評価レポート ({len(recs)} 件)", "", "| 指標 | " + " | ".join(f"{c} ({summ[c]['items']})" for c in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for key, label in ROWS:
        vals = [summ[c].get(key) for c in cols]
        if all(v is None for v in vals):
            continue
        lines.append(f"| {label} | " + " | ".join(_fmt(v) for v in vals) + " |")
    lines += ["", "## 楽譜生成", "", "| データ | 生成数 | 例外 | MusicXML 構造エラー | 往復不一致 | 平均生成時間 | 平均解析時間 |",
              "|---|---|---|---|---|---|---|"]
    for c in cols:
        s = summ[c]
        lines.append(f"| {c} | {s['score_builds']} | {s['score_exceptions']} | {s['score_xml_errors']} | "
                     f"{s['score_roundtrip_fail']} | {_fmt(s['build_s'], False)} s | {_fmt(s['analysis_s'], False)} s |")
    lines += ["", "## カテゴリ別", ""]
    for c in cols:
        subs = [g for g in summ if g.startswith(c + ":")]
        keys = [k for k, _ in ROWS if any(summ[g].get(k) is not None for g in subs)]
        lines.append(f"### {c}")
        lines.append("| 指標 | " + " | ".join(f"{g.split(':', 1)[1]} ({summ[g]['items']})" for g in subs) + " |")
        lines.append("|---|" + "---|" * len(subs))
        for k in keys:
            label = dict(ROWS)[k]
            lines.append(f"| {label} | " + " | ".join(_fmt(summ[g].get(k)) for g in subs) + " |")
        lines.append("")
    failed = [r for r in recs if "error" in r]
    if failed:
        lines += ["## 解析エラー", ""] + [f"- {r['id']}: {r['error']}" for r in failed[:30]]
    bad = [(r["id"], s) for r in recs for s in r.get("scores", [])
           if "exception" in s or s.get("errors") or s.get("roundtrip")]
    if bad:
        lines += ["", "## 楽譜生成の問題", ""]
        for rid, s in bad[:40]:
            what = s.get("exception") or "; ".join((s.get("error_samples") or [])[:2] + (s.get("roundtrip") or [])[:2])
            lines.append(f"- {rid} L{s['level']}: {what}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summ


def cmd_report(args) -> int:
    summ = write_report(Path(args.out))
    print((Path(args.out) / "report.md").read_text(encoding="utf-8"))
    return 0 if summ else 1


ITEM_METRICS = {  # per-item values for the paired comparison
    "tempo_ok": lambda x: float(x["tempo_ok"]), "ts_ok": lambda x: float(x["ts_ok"]), "beat_f": lambda x: x["beat_f"],
    "downbeat_f": lambda x: x["downbeat_f"], "key_score": lambda x: x["key_score"],
    "chord_majmin": lambda x: x["chord_majmin"], "notes": lambda x: x["notes"]["f"], "bass": lambda x: x["bass"]["f"],
    "drums_any": lambda x: x["drums_any"]["f"],
}


def paired_diffs(base: dict, after: dict, ids: list[str], key: str) -> list[tuple[str, float]]:
    """(id, after - before) of one metric over the items where both runs have it."""
    fn = ITEM_METRICS[key]
    out = []
    for i in ids:
        try:
            out.append((i, float(fn(after[i]["analysis"])) - float(fn(base[i]["analysis"]))))
        except (KeyError, TypeError):
            pass
    return out


def bootstrap_ci(diffs: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean difference over items, by resampling the items."""
    d = np.asarray(diffs, dtype=float)
    if d.size < 2:
        return (float(d.mean()), float(d.mean())) if d.size else (0.0, 0.0)
    means = np.random.default_rng(seed).choice(d, size=(n, d.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare_table(base: list[dict], after: list[dict], match: str | None = None, title: str = "") -> str:
    """Markdown table of the metrics before and after, over the items evaluated in both runs."""
    pat = re.compile(match) if match else None
    a_by = {r["id"]: r for r in after}
    ids = [r["id"] for r in base if r["id"] in a_by and (pat is None or pat.search(r["id"]))]
    b_by = {r["id"]: r for r in base}
    sb, sa = summarize([b_by[i] for i in ids]), summarize([a_by[i] for i in ids])
    lines = []
    for g in [g for g in sb if ":" not in g]:
        lines += [f"### {title or g} ({len([i for i in ids if b_by[i]['dataset'] == g])} 件)", "",
                  "| 指標 | 改修前 | 改修後 | 差 |", "|---|---|---|---|"]
        g_ids = [i for i in ids if b_by[i]["dataset"] == g and "analysis" in b_by[i] and "analysis" in a_by[i]]
        moved = {}
        for key, label in ROWS:
            vb, va = sb[g].get(key), sa[g].get(key)
            if vb is None and va is None:
                continue
            diff = "—" if vb is None or va is None else f"{100 * (va - vb):+.1f}"
            if key in ITEM_METRICS and diff != "—":
                d = paired_diffs(b_by, a_by, g_ids, key)
                if d and any(abs(x) > 1e-9 for _, x in d):
                    lo, hi = bootstrap_ci([x for _, x in d])
                    diff += f" [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                    moved[label.strip()] = sorted(d, key=lambda t: t[1])
            lines.append(f"| {label.strip()} | {_fmt(vb)} | {_fmt(va)} | {diff} |")
        for key, label in (("score_exceptions", "楽譜生成の例外"), ("score_xml_errors", "MusicXML 構造エラー"),
                           ("score_roundtrip_fail", "往復不一致")):
            lines.append(f"| {label} (/{sa[g]['score_builds']}) | {sb[g][key]} | {sa[g][key]} | "
                         f"{sa[g][key] - sb[g][key]:+d} |")
        lines.append("")
        if moved:  # the items behind the changes: a gain on average can hide songs that got worse
            lines.append("差の [ ] は曲を選び直したときの 95% 区間（ブートストラップ）。大きく動いた曲:")
            for label, d in moved.items():
                worse = [f"{i} {100 * x:+.0f}" for i, x in d[:3] if x < -1e-9]
                better = [f"{i} {100 * x:+.0f}" for i, x in d[::-1][:3] if x > 1e-9]
                lines.append(f"- {label}: 悪化 {', '.join(worse) or 'なし'} / 改善 {', '.join(better) or 'なし'}")
            lines.append("")
    return "\n".join(lines)


def cmd_compare(args) -> int:
    text = compare_table(load_results(Path(args.base)), load_results(Path(args.after)), args.match, args.title)
    print(text)
    if args.write:
        Path(args.write).write_text(text + "\n", encoding="utf-8")
    return 0 if text else 1


def cmd_fingering(args) -> int:
    items = ed.guitarset_items(args.limit)
    acc = defaultdict(list)
    for it in items:
        gt = ed.load_gt(it)
        r = oracle_fingering(gt)
        for k, v in r.items():
            acc[k].append(v["string_acc"])
            acc[f"{k}:{it.category}"].append(v["string_acc"])
    for k, v in sorted(acc.items(), key=lambda kv: str(kv[0])):
        print(f"{k!s:28s} {np.mean([x for x in v if x is not None]):.4f}  (n={len(v)})")
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", default=str(ROOT / "data" / "eval" / "run"))
    r.add_argument("--datasets", default=",".join(DATASETS), type=lambda s: [x for x in s.split(",") if x])
    r.add_argument("--limit", type=int, default=None, help="items per dataset (evenly spread)")
    r.add_argument("--levels", default="5,3,1")
    r.add_argument("--separation", default="auto")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    r.add_argument("--shard", default=None, help="k/n (internal)")
    r.add_argument("--reuse-analysis", action="store_true", help="re-score saved analyses instead of analysing")
    r.add_argument("--fresh", action="store_true", help="discard previous results of this run")
    rp = sub.add_parser("report")
    rp.add_argument("--out", default=str(ROOT / "data" / "eval" / "run"))
    fg = sub.add_parser("fingering")
    fg.add_argument("--limit", type=int, default=None)
    cp = sub.add_parser("compare", help="metrics of two runs over their common items")
    cp.add_argument("--base", required=True)
    cp.add_argument("--after", required=True)
    cp.add_argument("--match", default=None, help="regular expression on item ids (e.g. held-out items only)")
    cp.add_argument("--title", default="")
    cp.add_argument("--write", default=None, help="also write the table to this file")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "report": cmd_report, "fingering": cmd_fingering, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
