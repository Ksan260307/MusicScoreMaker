"""How well the analysis tells instruments apart, measured on finished runs (no analysis is re-run).

    python -I bench/instrument_eval.py --run data/eval/r5_bs              # BabySlakh (per-stem ground truth)
    python -I bench/instrument_eval.py --run data/eval/r4_ma --truth piano  # one instrument (MAESTRO)
    python -I bench/instrument_eval.py --run data/eval/r4_gs --truth guitar # (GuitarSet)
    ... --relabel none   # first name the instruments again with the current code (msm.analysis.timbre),
                         # from the run's cached stems (data/eval/stems/<separation>)

For every pitched track of every saved analysis, the track's notes are matched to the reference notes
(onset within 50 ms, same pitch class: Slakh renders some patches an octave away from their MIDI) and
counted per reference instrument family. A track is "right" when the instrument the analysis gives it
(its own ``instrument`` when the analysis names one, else the instrument of the part suggested for it)
is of the family that plays most of its matched notes. Reported:

  label accuracy      share of matched notes in tracks whose instrument family is right
  families found      reference families with >= 15 % of an excerpt's notes that some track is named after
  confusion           reference family -> family given (matched notes)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "bench")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_datasets as ed  # noqa: E402

# Slakh's instrument classes -> the families the analysis can name
SLAKH_FAMILY = {
    "Piano": "keyboard", "Chromatic Percussion": "keyboard", "Organ": "organ", "Guitar": "guitar", "Bass": "bass",
    "Strings": "strings", "Strings (continued)": "strings", "Ensemble": "strings", "Brass": "brass",
    "Reed": "wind", "Pipe": "wind", "Synth Lead": "synth", "Synth Pad": "synth",
}
TRUTH = {"piano": "keyboard", "guitar": "guitar"}
DATASET_OF_RUN = {"bs": "babyslakh", "ma": "maestro", "gs": "guitarset"}
MIN_SHARE = 0.15


def track_family(result, track) -> str:
    """The family the analysis gives a track: its own instrument, else the suggested part's."""
    from msm.instruments import get_instrument

    inst = getattr(track, "instrument", None)
    if inst:
        return family_of(inst)
    for s in result.part_suggestions():
        p = s.part
        if s.recommended and track.name in (p.source, p.lower_source) and p.instrument != "drums":
            return family_of(p.instrument)
    if track.kind == "bass":
        return "bass"
    return get_instrument("piano").family


def family_of(instrument: str) -> str:
    from msm.instruments import INSTRUMENTS

    if instrument in INSTRUMENTS:
        fam = INSTRUMENTS[instrument].family
        return {"ukulele": "guitar"}.get(fam, fam)
    return instrument  # a family name already (organ, synth_pad ...)


def match_counts(est_notes, ref: list[tuple[str, list]], tol: float = 0.05) -> Counter:
    """Reference family -> number of the track's notes it explains (greedy, onset + pitch class)."""
    import bisect

    refs = sorted(((n.start, n.pitch % 12, fam) for fam, ns in ref for n in ns), key=lambda r: r[0])
    starts = [r[0] for r in refs]
    used = [False] * len(refs)
    out: Counter = Counter()
    for n in sorted(est_notes, key=lambda n: n.start):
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
            out[refs[best[1]][2]] += 1
    return out


def relabel(res, item, separation: str) -> bool:
    """Name the instruments of a saved analysis again as the pipeline does now (False: no cached stems)."""
    from component_eval import load_stems
    from msm.analysis.features import SR
    from msm.analysis.pipeline import compute_stats
    from msm.analysis.timbre import label_instruments

    loaded = load_stems(separation, item)
    if loaded is None:
        return False
    for t in res.tracks:
        t.instrument, t.instrument_info = "", {}
    label_instruments(res.tracks, loaded[0], SR)
    for t in res.tracks:
        if t.instrument_info.get("merged_bass"):
            t.stats = compute_stats(t.notes, res.duration, t.stats.rms_db)
    return True


def evaluate(run: Path, truth: str | None, separation: str | None = None) -> dict:
    from msm.analysis.pipeline import AnalysisResult

    files = sorted((run / "analyses").glob("*.json"))
    prefix = files[0].name.split("__")[0] if files else ""
    dataset = DATASET_OF_RUN.get(prefix)
    items = {ed.safe_id(it.id): it for it in ed.all_items([dataset])} if dataset else {}
    right = total = 0
    confusion: dict[str, Counter] = defaultdict(Counter)
    found = wanted = 0
    tracks_per_item, fams_per_item = [], []
    for f in files:
        item = items.get(f.stem)
        if item is None:
            continue
        res = AnalysisResult.load(f)
        if separation and not relabel(res, item, separation):
            continue
        if truth:
            gt = ed.load_gt(item)
            ref = [(TRUTH[truth], gt.notes or [])]
        else:
            gt = ed.load_gt(item)
            ref = [(SLAKH_FAMILY.get(cls, "other"), ns) for cls, ns in (gt.stems or [])]
        ref_total = Counter()
        for fam, ns in ref:
            ref_total[fam] += len(ns)
        named = set()
        pitched = [t for t in res.tracks if t.kind != "drums" and t.notes]
        for t in pitched:
            counts = match_counts(t.notes, ref)
            n = sum(counts.values())
            if not n:
                continue
            given = track_family(res, t)
            named.add(given)
            top = counts.most_common(1)[0][0]
            total += n
            right += n if given == top else 0
            for fam, k in counts.items():
                confusion[fam][given] += k
        big = {fam for fam, k in ref_total.items() if k >= MIN_SHARE * max(1, sum(ref_total.values()))}
        wanted += len(big)
        found += len(big & named)
        tracks_per_item.append(len(pitched))
        fams_per_item.append(len(big))
    return {"items": len(tracks_per_item), "label_accuracy": round(right / total, 3) if total else None,
            "families_found": round(found / wanted, 3) if wanted else None,
            "mean_tracks": round(sum(tracks_per_item) / max(1, len(tracks_per_item)), 2),
            "mean_families": round(sum(fams_per_item) / max(1, len(fams_per_item)), 2),
            "confusion": {k: dict(v.most_common()) for k, v in sorted(confusion.items())}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--truth", choices=sorted(TRUTH), help="every note is played by this instrument")
    ap.add_argument("--relabel", metavar="SEPARATION", help="name the instruments again (stem cache: auto, "
                    "builtin or none)")
    ap.add_argument("--save", type=Path)
    a = ap.parse_args(argv)
    out = evaluate(a.run, a.truth, a.relabel)
    text = json.dumps(out, ensure_ascii=False, indent=1)
    print(text)
    if a.save:
        a.save.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
