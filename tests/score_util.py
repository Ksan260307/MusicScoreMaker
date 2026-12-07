"""Helpers for score tests: analysis results built directly from quantized events."""

from __future__ import annotations

import numpy as np

from msm.analysis.grid import BeatGrid
from msm.analysis.pipeline import AnalysisResult
from msm.model import QChord, QDrumHit, QNote, SourceStats, SourceTrack
from msm.theory import Chord, Key, TimeSignature

KIND_LABEL = {"melody": "メロディ", "bass": "ベース", "harmony": "伴奏", "drums": "ドラム"}


def make_result(tracks: dict[str, tuple[str, list]], chart: list[tuple[int, int, str | None]] | None = None,
                ts: str = "4/4", key: str = "C", bpm: float = 120.0, measures: int = 8,
                swing: bool = False) -> AnalysisResult:
    """tracks: name -> (kind, q_notes | q_drum_hits); chart: (tick, dur, symbol or None)."""
    tsig = TimeSignature.parse(ts)
    beat_sec = 60.0 / bpm
    duration = measures * tsig.beats_per_bar * beat_sec
    grid = BeatGrid.from_tempo(bpm, duration, tsig)
    out_tracks = []
    for name, (kind, events) in tracks.items():
        t = SourceTrack(name, kind, label=KIND_LABEL.get(kind, name), engine="test")
        if kind == "drums":
            t.q_drum_hits = list(events)
            t.stats = SourceStats(note_count=len(events), active_ratio=1.0)
        else:
            t.q_notes = list(events)
            pitches = [n.pitch for n in events]
            poly = _mean_polyphony(events)
            t.stats = SourceStats(note_count=len(events), active_ratio=1.0, mean_polyphony=poly,
                                  pitch_min=min(pitches, default=None), pitch_max=max(pitches, default=None),
                                  pitch_median=float(np.median(pitches)) if pitches else None)
        t.quantize_report = {"swing": swing}
        out_tracks.append(t)
    qchart = [QChord(a, d, None if s is None else Chord.parse(s)) for a, d, s in (chart or [])]
    k = Key.parse(key)
    return AnalysisResult(source={"type": "test", "name": "test.wav"}, duration=duration, grid=grid, rhythm={},
                          key=k, key_confidence=1.0, key_candidates=[(k.name, 1.0)], chords=[],
                          chord_chart=qchart, tracks=out_tracks, separation={"engine": "test"}, engines={})


def _mean_polyphony(notes: list[QNote]) -> float:
    if not notes:
        return 0.0
    end = max(n.end for n in notes)
    active = np.zeros(end + 1)
    for n in notes:
        active[n.tick:n.end] += 1
    on = active[active > 0]
    return float(on.mean()) if on.size else 0.0


def scale_melody(start: int = 60, n: int = 16, step: int = 6, key_pcs=(0, 2, 4, 5, 7, 9, 11)) -> list[QNote]:
    pcs = sorted(key_pcs)
    out, p = [], start
    for i in range(n):
        out.append(QNote(i * step, step, p, 80))
        idx = pcs.index(p % 12) if p % 12 in pcs else 0
        nxt = pcs[(idx + 1) % 7]
        p = p + ((nxt - p % 12) % 12 or 12)
    return out


def chord_tones(symbol: str, base: int = 48) -> list[int]:
    c = Chord.parse(symbol)
    return [base + (pc - base) % 12 for pc in c.pitch_classes]


def block_harmony(chart: list[tuple[int, int, str | None]], base: int = 52) -> list[QNote]:
    out = []
    for a, d, s in chart:
        if s is None:
            continue
        for p in sorted(chord_tones(s, base)):
            out.append(QNote(a, d, p, 70))
    return out


def basic_drums(measures: int, bar: int = 48, tpb: int = 12, ghost: bool = False) -> list[QDrumHit]:
    out = []
    for m in range(measures):
        s = m * bar
        for e in range(bar // (tpb // 2)):
            out.append(QDrumHit(s + e * tpb // 2, "hihat", 80))
        for b in range(bar // tpb):
            out.append(QDrumHit(s + b * tpb, "kick" if b % 2 == 0 else "snare", 100))
            if ghost:
                out.append(QDrumHit(s + b * tpb + 9, "snare", 35))
        if m % 4 == 0:
            out.append(QDrumHit(s, "crash", 110))
    return out


def random_song(rng: np.random.Generator, ts: str = "4/4", measures: int = 6, triplets: bool = True
                ) -> dict[str, tuple[str, list]]:
    """Random but well-formed melody / bass / harmony / drums on the tick grid of a meter."""
    tsig = TimeSignature.parse(ts)
    tpb = int(round(12 * tsig.beat_quarters))
    bar = tpb * tsig.beats_per_bar
    total = bar * measures
    simple = not tsig.is_compound and tpb % 3 == 0 and tpb // 3 >= 2

    def line(lo: int, hi: int, durs: list[int]) -> list[QNote]:
        out, t = [], 0
        while t < total:
            beat_start = t % tpb == 0
            if triplets and simple and beat_start and rng.random() < 0.12 and t + tpb <= total:
                u = tpb // 3
                for k in range(3):
                    if rng.random() < 0.85:
                        out.append(QNote(t + k * u, u, int(rng.integers(lo, hi)), 80))
                t += tpb
                continue
            d = int(rng.choice(durs))
            if t + d > total:
                d = total - t
            if rng.random() < 0.85:
                out.append(QNote(t, d, int(rng.integers(lo, hi)), int(rng.integers(40, 110))))
            t += d
        return out

    melody = line(60, 84, [3, 6, 6, 9, 12, 12, 18, 24])
    bass = line(28, 52, [6, 12, 12, 24])
    harmony = []
    t = 0
    while t < total:
        d = int(rng.choice([6, 12, 24, tpb]))
        d = min(d, total - t)
        n = int(rng.integers(2, 6))
        for p in rng.choice(np.arange(48, 80), n, replace=False):
            harmony.append(QNote(t, d + int(rng.choice([0, 0, 3, 6])), int(p), 70))
        t += d
    harmony = [QNote(n.tick, min(n.dur, total - n.tick), n.pitch, n.velocity) for n in harmony]
    # no overlapping notes of equal pitch (as produced by quantization)
    harmony.sort(key=lambda n: (n.pitch, n.tick))
    for a, b in zip(harmony[:-1], harmony[1:]):
        if a.pitch == b.pitch and a.end > b.tick:
            a.dur = b.tick - a.tick
    harmony = [n for n in harmony if n.dur > 0]
    drums = []
    for m in range(measures):
        for k in range(bar // 3):
            t = m * bar + k * 3
            if k % 2 == 0 and rng.random() < 0.8:
                drums.append(QDrumHit(t, "hihat", int(rng.integers(40, 100))))
            if t % tpb == 0 and rng.random() < 0.7:
                drums.append(QDrumHit(t, str(rng.choice(["kick", "snare"])), int(rng.integers(30, 120))))
            if rng.random() < 0.05:
                drums.append(QDrumHit(t, str(rng.choice(["tom_low", "tom_mid", "tom_high", "crash", "ride",
                                                          "hihat_open"])), 90))
    return {"melody": ("melody", melody), "bass": ("bass", bass), "harmony": ("harmony", harmony),
            "drums": ("drums", drums)}


def random_chart(rng: np.random.Generator, bar: int, measures: int) -> list[tuple[int, int, str]]:
    symbols = ["C", "Am", "F", "G7", "Dm7", "Em", "E7", "Bb", "Cmaj7", "D/F#", "Gsus4", "Cadd9", "Bdim", "A7"]
    out, t = [], 0
    while t < bar * measures:
        d = int(rng.choice([bar // 2, bar, bar])) if bar % 2 == 0 else bar
        out.append((t, min(d, bar * measures - t), str(rng.choice(symbols))))
        t += d
    return out
