"""Evaluation items with ground truth from the downloaded CC datasets.

Datasets (fetched by ``bench/fetch_datasets.py`` into ``data/datasets``):

* GuitarSet (CC BY 4.0) — solo acoustic guitar, hexaphonic annotations:
  notes per string, chords, beats, tempo, key.
* BabySlakh (CC BY 4.0) — 20 synthesised multi-instrument songs (16 kHz mix)
  with the MIDI of every stem; three 60 s excerpts per song.
* Groove MIDI Dataset (CC BY 4.0) — drum performances (audio + MIDI),
  trimmed to 60 s by the fetcher.
* MAESTRO v3.0.0 (CC BY-NC-SA 4.0) — piano performances recorded on a Disklavier: the first 60 s of the
  audio with the aligned MIDI (notes only).
* "YouTube-like" copies (``bench/make_ytlike.py``, ``ytlike``): items of the datasets above encoded with Opus
  plus one typical defect each; they keep the source item's id, dataset and ground truth.

Every item's ground truth is expressed relative to the start of its excerpt.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from msm.model import ChordSegment, DrumHit, NoteEvent
from msm.theory import Chord, Key, TimeSignature

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "datasets"
EXCERPT = 60.0


@dataclass
class GroundTruth:
    notes: list[NoteEvent] | None = None  # every pitched note
    strings: list[int] | None = None  # parallel to notes: string number (1 = high e) — GuitarSet
    frets: list[int] | None = None
    bass: list[NoteEvent] | None = None
    drums: list[DrumHit] | None = None
    beats: np.ndarray | None = None
    downbeats: np.ndarray | None = None
    tempo: float | None = None  # felt beats per minute
    time_signature: str | None = None
    key: Key | None = None
    chords: list[ChordSegment] | None = None
    chords_pseudo: bool = False  # derived from the MIDI by our own symbolic recogniser
    stems: list[tuple[str, list[NoteEvent]]] | None = None  # (instrument class, notes) per pitched stem


@dataclass
class Item:
    id: str
    dataset: str
    audio: Path
    offset: float = 0.0
    duration: float | None = None
    category: str = ""
    gt: GroundTruth = field(default_factory=GroundTruth)
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def _clip_notes(notes: list[NoteEvent], start: float, end: float) -> list[NoteEvent]:
    out = []
    for n in notes:
        if start <= n.start < end:
            out.append(NoteEvent(n.start - start, min(n.end, end) - start, n.pitch, n.velocity))
    return out


def _clip_times(times, start: float, end: float) -> np.ndarray:
    t = np.asarray(times, dtype=float)
    return t[(t >= start) & (t < end)] - start


_HARTE = {"maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7", "hdim7": "m7b5", "dim": "dim",
          "dim7": "dim7", "aug": "aug", "sus2": "sus2", "sus4": "sus4", "maj6": "6", "min6": "m6", "9": "7",
          "maj9": "maj7", "min9": "m7", "minmaj7": "mM7"}


def harte_chord(label: str) -> Chord | None:
    """'D#:maj', 'A:min7/b3', 'N' -> Chord (extensions dropped)."""
    if label in ("N", "X") or ":" not in label:
        return None
    root, rest = label.split(":", 1)
    qual = re.split(r"[(/]", rest, maxsplit=1)[0]
    suffix = _HARTE.get(qual)
    if suffix is None:
        return None
    return Chord.parse(root + suffix)


# ----------------------------------------------------------------------------- GuitarSet
GUITARSET = DATA / "guitarset"
_GS_STYLE = {"BN": "bossa", "Funk": "funk", "Jazz": "jazz", "Rock": "rock", "SS": "singer-songwriter"}


def guitarset_items(limit: int | None = None) -> list[Item]:
    ann = sorted((GUITARSET / "annotation").glob("*.jams"))
    items = []
    for f in ann:
        name = f.stem
        wav = GUITARSET / "audio_mono-mic" / f"{name}_mic.wav"
        if not wav.exists():
            continue
        m = re.match(r"(\d+)_([A-Za-z]+)\d-(\d+)-([A-G][b#]?)_(comp|solo)", name)
        style = _GS_STYLE.get(m.group(2), m.group(2)) if m else "?"
        mode = m.group(5) if m else "?"
        items.append(Item(id=f"gs/{name}", dataset="guitarset", audio=wav, category=f"{mode}",
                          meta={"jams": str(f), "style": style, "mode": mode, "player": m.group(1) if m else "?"}))
    items = _spread(items, limit)
    return items


def load_guitarset_gt(item: Item) -> GroundTruth:
    d = json.loads(Path(item.meta["jams"]).read_text(encoding="utf-8"))
    notes, strings, frets = [], [], []
    open_pitch = [40, 45, 50, 55, 59, 64]  # string index 0 = low E (GuitarSet data_source)
    for a in d["annotations"]:
        if a["namespace"] != "note_midi":
            continue
        idx = int(a["annotation_metadata"]["data_source"])
        for o in a["data"]:
            p = int(round(o["value"]))
            notes.append(NoteEvent(float(o["time"]), float(o["time"]) + float(o["duration"]), p))
            strings.append(6 - idx)
            frets.append(p - open_pitch[idx])
    order = sorted(range(len(notes)), key=lambda i: (notes[i].start, notes[i].pitch))
    notes = [notes[i] for i in order]
    strings = [strings[i] for i in order]
    frets = [frets[i] for i in order]
    bp = next(a for a in d["annotations"] if a["namespace"] == "beat_position")["data"]
    beats = np.array([o["time"] for o in bp])
    downbeats = np.array([o["time"] for o in bp if o["value"]["position"] == 1])
    num = int(bp[0]["value"]["num_beats"]) if bp else 4
    unit = int(bp[0]["value"]["beat_units"]) if bp else 4
    tempo = float(next(a for a in d["annotations"] if a["namespace"] == "tempo")["data"][0]["value"])
    key_label = next(a for a in d["annotations"] if a["namespace"] == "key_mode")["data"][0]["value"]
    tonic, mode = key_label.split(":")
    chord_ann = [a for a in d["annotations"] if a["namespace"] == "chord"][0]["data"]  # instructed chords
    chords = [ChordSegment(float(o["time"]), float(o["time"]) + float(o["duration"]), harte_chord(o["value"]))
              for o in chord_ann]
    return GroundTruth(notes=notes, strings=strings, frets=frets, beats=beats, downbeats=downbeats, tempo=tempo,
                       time_signature=f"{num}/{unit}", key=Key.parse(f"{tonic} {mode}"), chords=chords)


# ----------------------------------------------------------------------------- BabySlakh
BABYSLAKH = DATA / "babyslakh"


def _audio_duration(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return info.frames / info.samplerate


def babyslakh_items(limit: int | None = None, per_song: int = 3) -> list[Item]:
    items = []
    for d in sorted(BABYSLAKH.glob("Track*")):
        mix = d / "mix.wav"
        if not mix.exists():
            continue
        dur = _audio_duration(mix)
        n = max(1, min(per_song, int(dur // EXCERPT)))
        # n non-overlapping excerpts spread over the song (skipping the very start)
        span = dur - n * EXCERPT
        gap = span / (n + 1) if span > 0 else 0.0
        for k in range(n):
            off = round(gap * (k + 1) + k * EXCERPT, 2)
            items.append(Item(id=f"bs/{d.name}@{int(off)}", dataset="babyslakh", audio=mix, offset=off,
                              duration=min(EXCERPT, dur - off), category="band", meta={"dir": str(d)}))
    return _spread(items, limit)


def _load_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_babyslakh_gt(item: Item) -> GroundTruth:
    from msm.analysis.grid import BeatGrid
    from msm.analysis.tonal import ChordParams, estimate_key, recognize_chords_from_notes
    from msm.audio.midi_io import load_midi

    d = Path(item.meta["dir"])
    meta = _load_yaml(d / "metadata.yaml")
    start, end = item.offset, item.offset + (item.duration or EXCERPT)
    notes, bass, drums = [], [], []
    insts = []
    stems = []
    for sid, st in sorted(meta.get("stems", {}).items()):
        f = d / "MIDI" / f"{sid}.mid"
        if not f.exists():
            continue
        mid = load_midi(f)
        for t in mid.tracks:
            if st.get("is_drum") or t.is_drum:
                drums.extend(t.drum_hits)
            else:
                notes.extend(t.notes)
                stems.append((st.get("inst_class", "?"), sorted(_clip_notes(t.notes, start, end),
                                                                key=lambda n: (n.start, n.pitch))))
                if st.get("inst_class") == "Bass":
                    bass.extend(t.notes)
        insts.append(st.get("inst_class", "?"))
    ref = load_midi(d / "all_src.mid")
    beats_all = np.asarray(ref.beat_times, dtype=float)
    ts = ref.time_signature
    beats = _clip_times(beats_all, start, end)
    # downbeats: every beats_per_bar-th beat from the first one of the song
    down_all = beats_all[::max(1, ts.beats_per_bar)]
    downbeats = _clip_times(down_all, start, end)
    seg_notes = sorted(_clip_notes(notes, start, end), key=lambda n: (n.start, n.pitch))
    seg_bass = sorted(_clip_notes(bass, start, end), key=lambda n: (n.start, n.pitch))
    seg_drums = sorted((DrumHit(h.time - start, h.instrument, h.velocity) for h in drums if start <= h.time < end),
                       key=lambda h: h.time)
    periods = np.diff(beats) if beats.size > 1 else np.array([0.5])
    tempo = 60.0 / float(np.median(periods))
    # pseudo key / chords from the MIDI notes (our symbolic recogniser, not a human annotation)
    key = ref.key or (estimate_key(notes=seg_notes).key if seg_notes else None)
    chords = None
    if seg_notes and beats.size > 2:
        grid = BeatGrid(_complete(beats, end - start), ts.beats_per_bar, 0, ts, end - start)
        chords = recognize_chords_from_notes(seg_notes, grid, end - start, key, ChordParams(),
                                             bass_notes=seg_bass or None)
    gt = GroundTruth(notes=seg_notes, bass=seg_bass, drums=seg_drums, beats=beats, downbeats=downbeats, tempo=tempo,
                     time_signature=str(ts), key=key, chords=chords, chords_pseudo=True,
                     stems=[(c, n) for c, n in stems if n])
    item.meta["instruments"] = sorted(set(insts))
    return gt


def _complete(beats: np.ndarray, duration: float) -> np.ndarray:
    from msm.analysis.grid import complete_beats

    return complete_beats(np.asarray(beats, dtype=float), duration)


# ----------------------------------------------------------------------------- Groove MIDI
GROOVE = DATA / "groove"
# Roland TD-11 mapping used by the Groove MIDI Dataset
_GROOVE_DRUMS = {36: "kick", 38: "snare", 40: "snare", 37: "snare", 48: "tom_high", 50: "tom_high",
                 45: "tom_mid", 47: "tom_mid", 43: "tom_low", 58: "tom_low", 46: "hihat_open", 26: "hihat_open",
                 42: "hihat", 22: "hihat", 44: "hihat", 49: "crash", 55: "crash", 57: "crash", 52: "crash",
                 51: "ride", 59: "ride", 53: "ride"}


def groove_items(limit: int | None = None) -> list[Item]:
    items = []
    for d in sorted(GROOVE.iterdir()) if GROOVE.exists() else []:
        if not (d / "audio.wav").exists() or not (d / "beat.mid").exists():
            continue
        info = json.loads((d / "info.json").read_text(encoding="utf-8"))
        style = info.get("style", "?").split("/")[0]
        items.append(Item(id=f"gm/{d.name}", dataset="groove", audio=d / "audio.wav", duration=EXCERPT,
                          category=style, meta={"dir": str(d), "style": info.get("style"), "bpm": info.get("bpm"),
                                                "time_signature": info.get("time_signature")}))
    return _spread(items, limit)


def load_groove_gt(item: Item) -> GroundTruth:
    import mido

    d = Path(item.meta["dir"])
    mf = mido.MidiFile(str(d / "beat.mid"))
    tpq = mf.ticks_per_beat
    tempo_us = 500000
    ts = TimeSignature(4, 4)
    hits = []
    # merged track walk with tempo map
    t_sec, last_tick, cur_tempo = 0.0, 0, tempo_us
    for msg in mido.merge_tracks(mf.tracks):
        if msg.time:
            t_sec += mido.tick2second(msg.time, tpq, cur_tempo)
            last_tick += msg.time
        if msg.type == "set_tempo":
            cur_tempo = msg.tempo
        elif msg.type == "time_signature":
            ts = TimeSignature(msg.numerator, msg.denominator)
        elif msg.type == "note_on" and msg.velocity > 0:
            inst = _GROOVE_DRUMS.get(msg.note)
            if inst:
                hits.append(DrumHit(t_sec, inst, msg.velocity))
    dur = item.duration or EXCERPT
    hits = [h for h in hits if h.time < dur]
    bpm = 60e6 / cur_tempo
    quarter = 60.0 / bpm
    beat_len = quarter * ts.beat_quarters
    beats = np.arange(0.0, dur, beat_len)
    downbeats = beats[::ts.beats_per_bar]
    return GroundTruth(drums=hits, beats=beats, downbeats=downbeats, tempo=60.0 / beat_len, time_signature=str(ts))


# ----------------------------------------------------------------------------- MAESTRO
MAESTRO = DATA / "maestro"


def maestro_items(limit: int | None = None) -> list[Item]:
    items = []
    for d in sorted(MAESTRO.iterdir()) if MAESTRO.exists() else []:
        if not (d / "audio.flac").exists() or not (d / "notes.mid").exists():
            continue
        info = json.loads((d / "info.json").read_text(encoding="utf-8"))
        items.append(Item(id=f"ma/{d.name}", dataset="maestro", audio=d / "audio.flac",
                          duration=min(EXCERPT, float(info.get("excerpt_s") or EXCERPT)), category="piano",
                          meta={"dir": str(d), "composer": info.get("canonical_composer"),
                                "year": info.get("year")}))
    return _spread(items, limit)


def load_maestro_gt(item: Item) -> GroundTruth:
    from msm.audio.midi_io import load_midi

    mid = load_midi(Path(item.meta["dir"]) / "notes.mid")
    notes = [n for t in mid.tracks if not t.is_drum for n in t.notes]
    seg = sorted(_clip_notes(notes, 0.0, item.duration or EXCERPT), key=lambda n: (n.start, n.pitch))
    return GroundTruth(notes=seg)


# ----------------------------------------------------------------------------- YouTube-like copies
YTLIKE = ROOT / "data" / "eval" / "ytlike"


def safe_id(item_id: str) -> str:
    return item_id.replace("/", "__").replace("@", "_at_")


def ytlike_items(limit: int | None = None) -> list[Item]:
    manifest = YTLIKE / "manifest.json"
    if not manifest.exists():
        return []
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    sources = {it.id: it for it in all_items(sorted({e["dataset"] for e in entries}))}
    items = []
    for e in entries:
        src = sources.get(e["source"])
        if src is None or not (YTLIKE / e["file"]).exists():
            continue
        items.append(Item(id=src.id, dataset=src.dataset, audio=YTLIKE / e["file"], duration=e["duration"],
                          category=e["recipe"],
                          meta={**src.meta, "ytlike": e, "separation": e["separation"],
                                "source_offset": src.offset, "source_duration": src.duration}))
    return _spread(items, limit)


def _shift_gt(gt: GroundTruth, dt: float) -> GroundTruth:
    if not dt:
        return gt

    def notes(ns):
        return None if ns is None else [NoteEvent(n.start + dt, n.end + dt, n.pitch, n.velocity) for n in ns]

    return dataclasses.replace(
        gt, notes=notes(gt.notes), bass=notes(gt.bass),
        drums=None if gt.drums is None else [DrumHit(h.time + dt, h.instrument, h.velocity) for h in gt.drums],
        beats=None if gt.beats is None else gt.beats + dt,
        downbeats=None if gt.downbeats is None else gt.downbeats + dt,
        chords=None if gt.chords is None else [ChordSegment(c.start + dt, c.end + dt, c.chord, c.confidence)
                                               for c in gt.chords],
        stems=None if gt.stems is None else [(c, notes(ns)) for c, ns in gt.stems])


# ----------------------------------------------------------------------------- registry
def _spread(items: list[Item], limit: int | None) -> list[Item]:
    """Evenly spaced subset (keeps the variety of styles / players)."""
    if not limit or limit >= len(items):
        return items
    idx = np.unique(np.linspace(0, len(items) - 1, limit).round().astype(int))
    return [items[i] for i in idx]


LOADERS = {"guitarset": (guitarset_items, load_guitarset_gt), "babyslakh": (babyslakh_items, load_babyslakh_gt),
           "groove": (groove_items, load_groove_gt), "maestro": (maestro_items, load_maestro_gt),
           "ytlike": (ytlike_items, None)}


def all_items(datasets: list[str], limit: int | None = None) -> list[Item]:
    out = []
    for name in datasets:
        out.extend(LOADERS[name][0](limit))
    return out


def load_gt(item: Item) -> GroundTruth:
    yt = item.meta.get("ytlike")
    if yt:  # the source item's ground truth, moved by the silence put before the music
        src = dataclasses.replace(item, offset=item.meta["source_offset"], duration=item.meta["source_duration"])
        item.gt = _shift_gt(LOADERS[item.dataset][1](src), float(yt["intro"]))
        item.meta.update({k: v for k, v in src.meta.items() if k == "instruments"})
    else:
        item.gt = LOADERS[item.dataset][1](item)
    return item.gt


def count_summary() -> dict[str, int]:
    return {k: len(v[0]()) for k, v in LOADERS.items()}


if __name__ == "__main__":  # pragma: no cover
    print(count_summary())
