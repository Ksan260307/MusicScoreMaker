"""Arrangement: what Claude writes, checked and turned into tracks the score builder renders.

An :class:`Arrangement` is plain data (the JSON of :data:`ARRANGEMENT_SCHEMA`): key, meter, tempo,
length, a chord progression and parts whose notes are written per bar in the bar text of
:mod:`msm.arrange.text`. :func:`compile_arrangement` reads it into quantized tracks, reporting

* ``errors`` — things that cannot be used as written (unknown instrument, unreadable token, ...): the
  offending item is skipped;
* ``issues`` — things that were adjusted (notes snapped to the grid, outside the instrument's range, ...).

Both go back to Claude for a repair round; what remains after that becomes score warnings.
:func:`arrangement_result` packs the compiled arrangement into an :class:`AnalysisResult` with one
part setting per arranged part, so ``build_score`` renders it like any analysed song.

Optional extras (written by the composer, :mod:`msm.compose`): ``sections`` — rehearsal marks with a
dynamic each (the notes of a section are played at that dynamic, with light metric accents) — and
sung syllables in the bar text (``0:E4:1:さ``), which become lyrics under the notes.
"""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..analysis.grid import BeatGrid
from ..analysis.parts import PartConfig
from ..instruments import INSTRUMENTS, NOTATION_LABELS, get_instrument
from ..model import ChordSegment, DrumHit, NoteEvent, QChord, QDrumHit, QNote, SourceTrack
from ..score.notation import MeterContext
from ..theory import Key, TimeSignature, note_name
from .text import fmt_quarters, parse_bar_spec, parse_chords, parse_drums, parse_pitched

DYNAMICS = ("pp", "p", "mp", "mf", "f", "ff")
DYNAMIC_VELOCITY = {"pp": 42, "p": 54, "mp": 66, "mf": 80, "f": 96, "ff": 110}
MAX_SECTION_NAME = 30

ARRANGEMENT_FORMAT = "msm-arrangement/1"
ROLES = ("melody", "bass", "harmony", "drums")
NOTATIONS = tuple(NOTATION_LABELS)
TIME_SIGNATURES = ("2/4", "3/4", "4/4", "5/4", "6/4", "3/8", "6/8", "9/8", "12/8", "2/2", "7/8", "5/8")
MAX_MEASURES = 512
MIN_TEMPO, MAX_TEMPO = 20.0, 320.0
MAX_LISTED = 6  # problems listed per kind and part before summarising the rest

SECTIONS_SCHEMA: dict = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "bar": {"type": "integer", "description": "セクションの開始小節"},
            "name": {"type": "string", "description": "セクション名（例: イントロ, Aメロ, サビ）"},
            "dynamic": {"type": "string", "enum": [*DYNAMICS, ""], "description": "強弱（変えなければ空文字列）"},
        },
        "required": ["bar", "name", "dynamic"],
        "additionalProperties": False,
    },
}

_BAR_ITEM = {
    "type": "object",
    "properties": {
        "bars": {"type": "string", "description": "小節番号: \"5\" / \"1-4\" / \"1-4,9-12\"（同じ内容を繰り返す小節）"},
        "notes": {"type": "string", "description": "小節テキスト（音高: 開始:音高:長さ / ドラム: 開始:楽器）"},
        "lower": {"type": "string", "description": "ピアノ大譜表の左手（他のパートは空文字列）"},
    },
    "required": ["bars", "notes", "lower"],
    "additionalProperties": False,
}

ARRANGEMENT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "編曲の名前（日本語、例: ピアノソロ・バラード編）"},
        "summary": {"type": "string", "description": "編曲の要点（日本語 2〜4 文）"},
        "key": {"type": "string", "description": "調（例: C, Am, F#m, Bb）"},
        "time_signature": {"type": "string", "enum": list(TIME_SIGNATURES)},
        "tempo": {"type": "number", "description": "テンポ（四分音符／分）"},
        "measures": {"type": "integer", "description": "小節数"},
        "chords": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bars": {"type": "string"},
                    "chords": {"type": "string", "description": "開始:コード（例: 0:C 2:G7/B）"},
                },
                "required": ["bars", "chords"],
                "additionalProperties": False,
            },
        },
        "parts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "パート名（日本語）"},
                    "instrument": {"type": "string", "enum": list(INSTRUMENTS)},
                    "notation": {"type": "string", "enum": list(NOTATIONS)},
                    "role": {"type": "string", "enum": list(ROLES)},
                    "capo": {"type": "integer"},
                    "bars": {"type": "array", "items": _BAR_ITEM},
                },
                "required": ["name", "instrument", "notation", "role", "capo", "bars"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["title", "summary", "key", "time_signature", "tempo", "measures", "chords", "parts"],
    "additionalProperties": False,
}


# ----------------------------------------------------------------------------- data
@dataclass
class BarText:
    bars: str
    notes: str = ""
    lower: str = ""


@dataclass
class ChordBars:
    bars: str
    chords: str


@dataclass
class SectionMark:
    bar: int  # first bar of the section (1-based)
    name: str = ""
    dynamic: str = ""  # pp .. ff, "" = unchanged


@dataclass
class ArrangedPart:
    name: str
    instrument: str
    notation: str
    role: str
    capo: int = 0
    bars: list[BarText] = field(default_factory=list)


@dataclass
class Arrangement:
    title: str
    summary: str
    key: str
    time_signature: str
    tempo: float
    measures: int
    chords: list[ChordBars] = field(default_factory=list)
    parts: list[ArrangedPart] = field(default_factory=list)
    sections: list[SectionMark] = field(default_factory=list)  # rehearsal marks and dynamics (optional)
    meta: dict = field(default_factory=dict)  # request, model, usage, source (not sent to / written by Claude)

    def to_dict(self) -> dict:
        d = asdict(self)
        meta = d.pop("meta")
        return {"format": ARRANGEMENT_FORMAT, **d, "meta": meta}

    @classmethod
    def from_dict(cls, d: dict) -> "Arrangement":
        """Lenient reader (Claude's JSON or a saved / hand-edited file): wrong types become defaults."""
        if not isinstance(d, dict):
            raise ValueError("編曲データは JSON オブジェクトである必要があります")
        fmt = d.get("format")
        if fmt is not None and fmt != ARRANGEMENT_FORMAT:
            raise ValueError(f"未対応の編曲データ形式です: {fmt}")

        def s(v, default: str = "") -> str:
            return v if isinstance(v, str) else (default if v is None else str(v))

        def num(v, default):
            try:
                return type(default)(v)
            except (TypeError, ValueError):
                return default

        def items(v) -> list[dict]:
            return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []

        parts = []
        for p in items(d.get("parts")):
            parts.append(ArrangedPart(
                name=s(p.get("name")), instrument=s(p.get("instrument")), notation=s(p.get("notation")),
                role=s(p.get("role")), capo=num(p.get("capo"), 0),
                bars=[BarText(s(b.get("bars")), s(b.get("notes")), s(b.get("lower"))) for b in items(p.get("bars"))]))
        return cls(title=s(d.get("title")), summary=s(d.get("summary")), key=s(d.get("key")),
                   time_signature=s(d.get("time_signature"), "4/4"), tempo=num(d.get("tempo"), 0.0),
                   measures=num(d.get("measures"), 0),
                   chords=[ChordBars(s(c.get("bars")), s(c.get("chords"))) for c in items(d.get("chords"))],
                   parts=parts,
                   sections=[SectionMark(num(x.get("bar"), 0), s(x.get("name")), s(x.get("dynamic")))
                             for x in items(d.get("sections"))],
                   meta=dict(d.get("meta") or {}))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Arrangement":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------- compile
@dataclass
class CompiledPart:
    config: PartConfig
    track: SourceTrack | None = None  # None for chord charts
    lower: SourceTrack | None = None  # grand staff left hand


@dataclass
class CompiledArrangement:
    key: Key
    time_signature: TimeSignature
    tempo: float  # quarter notes per minute
    measures: int
    bar_ticks: int
    chart: list[QChord]
    parts: list[CompiledPart]
    errors: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    sections: list[tuple[int, str, str]] = field(default_factory=list)  # (tick, name, dynamic)

    @property
    def problems(self) -> list[str]:
        return self.errors + self.issues

    @property
    def usable(self) -> bool:
        return bool(self.parts)

    @property
    def total_ticks(self) -> int:
        return self.measures * self.bar_ticks


class _Problems:
    """Collects problems of one scope, listing the first few and counting the rest."""

    def __init__(self, sink: list[str], prefix: str):
        self.sink, self.prefix, self.count = sink, prefix, 0

    def add(self, msg: str) -> None:
        self.count += 1
        if self.count <= MAX_LISTED:
            self.sink.append(f"{self.prefix}{msg}")

    def close(self) -> None:
        if self.count > MAX_LISTED:
            self.sink.append(f"{self.prefix}ほか {self.count - MAX_LISTED} 件")


def _meter(text: str, errors: list[str]) -> TimeSignature:
    try:
        ts = TimeSignature.parse(text)
        if ts.numerator > 16:
            raise ValueError(text)
        return ts
    except (ValueError, ZeroDivisionError):
        errors.append(f"拍子 {text!r} が読めないため 4/4 にしました")
        return TimeSignature(4, 4)


def compile_arrangement(arr: Arrangement, fallback_key: Key | None = None, difficulty: int = 3
                        ) -> CompiledArrangement:
    errors: list[str] = []
    issues: list[str] = []
    try:
        key = Key.parse(arr.key)
    except ValueError:
        key = fallback_key or Key(0, "major")
        errors.append(f"調 {arr.key!r} が読めないため {key.name} にしました（例: C, Am, F#m, Bb）")
    ts = _meter(arr.time_signature, errors)
    tempo = float(arr.tempo)
    if not MIN_TEMPO <= tempo <= MAX_TEMPO or math.isnan(tempo):
        clamped = 120.0 if not tempo or math.isnan(tempo) else min(max(tempo, MIN_TEMPO), MAX_TEMPO)
        issues.append(f"テンポ {arr.tempo} は範囲外のため {clamped:g} にしました（{MIN_TEMPO:g}〜{MAX_TEMPO:g}）")
        tempo = clamped
    measures = int(arr.measures)
    if not 1 <= measures <= MAX_MEASURES:
        errors.append(f"小節数 {arr.measures} は範囲外です（1〜{MAX_MEASURES}）")
        measures = min(max(measures, 1), MAX_MEASURES)
    bar = MeterContext.of(ts).bar
    total = measures * bar

    chart = _compile_chords(arr, measures, bar, key, errors, issues)
    parts: list[CompiledPart] = []
    used_ids: set[str] = set()
    for i, p in enumerate(arr.parts):
        cp = _compile_part(p, i, arr, measures, bar, total, difficulty, chart, errors, issues)
        if cp is not None:
            cp.config.id = _unique(cp.config.id, used_ids)
            parts.append(cp)
    if not arr.parts:
        errors.append("パートがありません（parts に 1 つ以上のパートを書いてください）")
    sections = _compile_sections(arr.sections, measures, bar, issues)
    _apply_dynamics(parts, sections, MeterContext.of(ts))
    return CompiledArrangement(key, ts, tempo, measures, bar, chart, parts, errors, issues, sections)


def _compile_sections(marks: list[SectionMark], measures: int, bar: int, issues: list[str]
                      ) -> list[tuple[int, str, str]]:
    out: dict[int, tuple[int, str, str]] = {}
    adj = _Problems(issues, "sections: ")
    for m in marks:
        if not 1 <= m.bar <= measures:
            adj.add(f"開始小節 {m.bar} は範囲外のため無視しました（1〜{measures}）")
            continue
        name = " ".join(str(m.name).split())[:MAX_SECTION_NAME]
        dyn = m.dynamic.strip().lower()
        if dyn and dyn not in DYNAMICS:
            adj.add(f"強弱 {m.dynamic!r} は使えないため無視しました（{', '.join(DYNAMICS)}）")
            dyn = ""
        out[m.bar] = ((m.bar - 1) * bar, name, dyn)  # a later mark of the same bar replaces the earlier one
    adj.close()
    return [out[b] for b in sorted(out)]


def _apply_dynamics(parts: list["CompiledPart"], sections: list[tuple[int, str, str]], meter: MeterContext
                    ) -> None:
    """Velocities from the sections' dynamics, with light accents on the bar's first beat and on beats."""
    marks = [(t, d) for t, _, d in sections if d]
    if not marks:
        return
    starts = [t for t, _ in marks]

    def level(tick: int) -> int:
        i = bisect.bisect_right(starts, tick) - 1
        return DYNAMIC_VELOCITY[marks[i][1]] if i >= 0 else DYNAMIC_VELOCITY["mf"]

    def accent(tick: int) -> int:
        if tick % meter.bar == 0:
            return 6
        return 2 if tick % meter.ticks_per_beat == 0 else -3

    for cp in parts:
        for t in (cp.track, cp.lower):
            if t is None:
                continue
            for n in t.q_notes:
                n.velocity = max(1, min(127, level(n.tick) + accent(n.tick)))
            for h in t.q_drum_hits:
                h.velocity = max(1, min(127, level(h.tick) + 10 + accent(h.tick)))


def _unique(pid: str, used: set[str]) -> str:
    out, k = pid, 2
    while out in used:
        out, k = f"{pid}_{k}", k + 1
    used.add(out)
    return out


def _compile_chords(arr: Arrangement, measures: int, bar: int, key: Key, errors: list[str], issues: list[str]
                    ) -> list[QChord]:
    per_bar: dict[int, list] = {}
    errs, adj = _Problems(errors, "chords: "), _Problems(issues, "chords: ")
    for entry in arr.chords:
        try:
            bars = parse_bar_spec(entry.bars, measures)
        except ValueError as e:
            errs.add(str(e))
            continue
        parsed = parse_chords(entry.chords, bar)
        for msg in parsed.errors:
            errs.add(f"小節 {entry.bars}: {msg}")
        for msg in parsed.issues:
            adj.add(f"小節 {entry.bars}: {msg}")
        for b in bars:
            per_bar[b] = parsed.chords  # later entries replace earlier ones
    errs.close()
    adj.close()
    changes: list[tuple[int, object]] = []
    for b in sorted(per_bar):
        for t, c in sorted(per_bar[b], key=lambda x: x[0]):
            changes.append(((b - 1) * bar + t, c))
    if not changes:
        issues.append("chords（コード進行）が空です。コードネームとコード譜のためにコード進行を書いてください")
        return []
    total = measures * bar
    chart: list[QChord] = []
    if changes[0][0] > 0:
        chart.append(QChord(0, changes[0][0], None))
    for k, (t, c) in enumerate(changes):
        end = changes[k + 1][0] if k + 1 < len(changes) else total
        if end <= t:
            continue
        if chart and chart[-1].chord == c and chart[-1].tick + chart[-1].dur == t:
            chart[-1] = QChord(chart[-1].tick, end - chart[-1].tick, c)
        else:
            chart.append(QChord(t, end - t, c))
    return chart


def _compile_part(p: ArrangedPart, index: int, arr: Arrangement, measures: int, bar: int, total: int,
                  difficulty: int, chart: list[QChord], errors: list[str], issues: list[str]) -> CompiledPart | None:
    label = p.name or f"パート{index + 1}"
    where = f"パート「{label}」: "
    try:
        inst = get_instrument(p.instrument)
    except KeyError:
        errors.append(f"{where}楽器 {p.instrument!r} は使えません（{', '.join(INSTRUMENTS)}）")
        return None
    notation = p.notation
    if notation not in inst.arrangement_notations:
        issues.append(f"{where}{inst.name} は記譜法 {notation!r} に対応していないため {inst.default_notation} にしました"
                      f"（対応: {', '.join(inst.arrangement_notations)}）")
        notation = inst.default_notation
    role = p.role if p.role in ROLES else ""
    if inst.id == "drums":
        role = "drums"
    elif role == "drums" or not role:
        issues.append(f"{where}役割 {p.role!r} は{inst.name}に合わないため harmony にしました")
        role = "harmony"
    capo = int(p.capo or 0)
    if capo and (not inst.is_fretted or not 0 <= capo <= 12):
        issues.append(f"{where}カポ {capo} は使えないため 0 にしました")
        capo = 0
    pid = f"a{index + 1}"
    tuning = inst.tunings[0].id if inst.tunings else None
    cfg = PartConfig(id=pid, source="", instrument=inst.id, notation=notation, name=label, tuning=tuning, capo=capo,
                     difficulty=difficulty, as_written=True)

    if notation == "chords":
        if not chart:
            errors.append(f"{where}コード譜にはコード進行（chords）が必要です")
            return None
        cfg.source = "chords"
        return CompiledPart(cfg)

    errs, adj = _Problems(errors, where), _Problems(issues, where)
    notes: dict[int, list[tuple[int, int, int]]] = {}
    sung: dict[int, list[tuple[int, str]]] = {}
    lower: dict[int, list[tuple[int, int, int]]] = {}
    hits: dict[int, list[tuple[int, str]]] = {}
    grand = notation == "grand"
    for entry in p.bars:
        try:
            bars = parse_bar_spec(entry.bars, measures)
        except ValueError as e:
            errs.add(str(e))
            continue
        at = f"小節 {entry.bars}: "
        if role == "drums":
            parsed = parse_drums(entry.notes, bar)
            for b in bars:
                hits[b] = parsed.hits
        else:
            parsed = parse_pitched(entry.notes, bar)
            for b in bars:
                notes[b] = parsed.notes
                sung[b] = parsed.lyrics
            if entry.lower.strip():
                low = parse_pitched(entry.lower, bar)
                for msg in low.errors:
                    errs.add(f"{at}左手 {msg}")
                for msg in low.issues:
                    adj.add(f"{at}左手 {msg}")
                if grand:
                    for b in bars:
                        lower[b] = low.notes
                else:
                    adj.add(f"{at}lower（左手）は大譜表（grand）のパートでのみ使えます。notes に含めました")
                    for b in bars:
                        notes[b] = notes[b] + low.notes
            elif grand:
                for b in bars:
                    lower[b] = []
        for msg in parsed.errors:
            errs.add(at + msg)
        for msg in parsed.issues:
            adj.add(at + msg)
    errs.close()
    adj.close()

    name = f"arr{index + 1}"
    if role == "drums":
        drum = [QDrumHit(t, inst_name, 90)
                for t, inst_name in sorted({((b - 1) * bar + t, i) for b in hits for t, i in hits[b]})]
        if not drum:
            errors.append(f"{where}音がありません")
            return None
        track = SourceTrack(name, "drums", label=label, engine="claude", q_drum_hits=drum)
        cfg.source = name
        return CompiledPart(cfg, track)

    q_notes = _to_qnotes(notes, bar, total)
    q_lower = _to_qnotes(lower, bar, total)
    if not q_notes and not q_lower:
        errors.append(f"{where}音がありません")
        return None
    _check_range(q_notes + q_lower, inst, cfg, where, issues)
    _check_polyphony(q_notes, inst, where, issues, grand, bar)
    if grand:
        _check_polyphony(q_lower, inst, where + "左手: ", issues, grand, bar)
    kind = role
    track = SourceTrack(name, kind, label=label, engine="claude", q_notes=q_notes)
    if any(sung.values()):
        onsets = {n.tick for n in q_notes}
        track.lyrics = {t: s for b in sorted(sung) for t, s in (((b - 1) * bar + t, s) for t, s in sung[b])
                        if t in onsets}
    cfg.source = name
    lower_track = None
    if grand and q_lower:
        lower_track = SourceTrack(f"{name}_lh", "harmony", label=f"{label}（左手）", engine="claude",
                                  q_notes=q_lower, derived=True)
        cfg.lower_source = lower_track.name
    return CompiledPart(cfg, track, lower_track)


def _to_qnotes(per_bar: dict[int, list[tuple[int, int, int]]], bar: int, total: int) -> list[QNote]:
    out: dict[tuple[int, int], QNote] = {}
    for b in sorted(per_bar):
        for t, d, p in per_bar[b]:
            tick = (b - 1) * bar + t
            dur = min(d, total - tick)
            if dur <= 0:
                continue
            k = (tick, p)
            if k not in out or out[k].dur < dur:  # duplicated note: keep the longer one
                out[k] = QNote(tick, dur, p, 80)
    notes = sorted(out.values(), key=lambda n: (n.tick, n.pitch))
    # a re-struck pitch ends the previous one (no overlapping unisons)
    last: dict[int, QNote] = {}
    for n in notes:
        prev = last.get(n.pitch)
        if prev is not None and prev.end > n.tick:
            prev.dur = n.tick - prev.tick
        last[n.pitch] = n
    return [n for n in notes if n.dur > 0]


def _check_range(notes: list[QNote], inst, cfg: PartConfig, where: str, issues: list[str]) -> None:
    lo, hi = inst.playable_range(cfg.tuning, cfg.capo) if inst.is_fretted else inst.range
    bad = [n for n in notes if not lo <= n.pitch <= hi]
    if bad:
        names = ", ".join(dict.fromkeys(note_name(n.pitch) for n in bad[:MAX_LISTED]))
        issues.append(f"{where}{inst.name}の音域（{note_name(lo)}〜{note_name(hi)}）外の音が {len(bad)} 個あります: {names}")


def _check_polyphony(notes: list[QNote], inst, where: str, issues: list[str], grand: bool, bar: int) -> None:
    per_tick: dict[int, int] = {}
    for n in notes:
        per_tick[n.tick] = per_tick.get(n.tick, 0) + 1
    limit = 5 if grand else inst.max_polyphony  # one hand of a grand staff
    over = sorted(t for t, c in per_tick.items() if c > limit)
    if over:
        what = "単音楽器" if limit <= 1 else f"同時に {limit} 音まで"
        issues.append(f"{where}{inst.name}は{what}ですが、それを超える和音が {len(over)} 箇所あります"
                      f"（最初は小節 {over[0] // bar + 1}）")


# ----------------------------------------------------------------------------- result
def arrangement_result(arr: Arrangement, compiled: CompiledArrangement, source: dict | None = None):
    """An AnalysisResult holding the arranged parts, and the part settings that render them."""
    from ..analysis.pipeline import AnalysisResult, compute_stats

    ts = compiled.time_signature
    seconds = compiled.measures * ts.quarters_per_bar * 60.0 / compiled.tempo
    grid = BeatGrid.from_tempo(compiled.tempo / ts.beat_quarters, seconds, ts)
    tracks: list[SourceTrack] = []
    configs: list[PartConfig] = []
    for cp in compiled.parts:
        for t in (cp.track, cp.lower):
            if t is None:
                continue
            if t.kind == "drums":
                t.drum_hits = [DrumHit(float(grid.time_of_tick(h.tick)), h.instrument, h.velocity)
                               for h in t.q_drum_hits]
                t.stats.note_count = len(t.drum_hits)
            else:
                t.notes = [NoteEvent(float(grid.time_of_tick(n.tick)), float(grid.time_of_tick(n.end)), n.pitch,
                                     n.velocity) for n in t.q_notes]
                t.stats = compute_stats(t.notes, seconds)
            tracks.append(t)
        configs.append(cp.config)
    chords = [ChordSegment(float(grid.time_of_tick(c.tick)), float(grid.time_of_tick(c.tick + c.dur)), c.chord)
              for c in compiled.chart]
    src = dict(source or {})
    src["arrangement"] = arr.title
    sections = [{"bar": t // compiled.bar_ticks + 1, "tick": t, "name": name, "dynamic": dyn}
                for t, name, dyn in compiled.sections]
    result = AnalysisResult(
        source=src, duration=seconds, grid=grid, rhythm={}, key=compiled.key, key_confidence=1.0,
        key_candidates=[(compiled.key.name, 1.0)], chords=chords, chord_chart=list(compiled.chart), tracks=tracks,
        separation={}, engines={"arrangement": arr.meta.get("model", "claude")},
        options={}, warnings=list(compiled.problems), sections=sections)
    return result, configs


def describe_part(cfg: PartConfig) -> str:
    inst = get_instrument(cfg.instrument)
    extra = f"、カポ {cfg.capo}" if cfg.capo else ""
    return f"{cfg.name}: {inst.name} / {NOTATION_LABELS.get(cfg.notation, cfg.notation)}{extra}"


__all__ = ["ARRANGEMENT_FORMAT", "ARRANGEMENT_SCHEMA", "SECTIONS_SCHEMA", "DYNAMICS", "DYNAMIC_VELOCITY",
           "Arrangement", "ArrangedPart", "BarText", "ChordBars", "SectionMark", "CompiledArrangement",
           "CompiledPart", "compile_arrangement", "arrangement_result", "describe_part", "fmt_quarters"]
