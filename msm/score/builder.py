"""Build a :class:`Score` from an analysis result and part settings.

Every part is rendered from its source track (or from the chord progression for
chord charts): transposed, simplified for its difficulty level, folded into
the instrument's range, fingered for TAB and split into voices/staves for its
notation (single staff, grand staff, TAB, staff + TAB, drum staff, chord chart).
Solo guitar parts combine a melody, a bass line and chord tones on one guitar
(see :mod:`msm.score.solo`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from ..analysis.parts import PartConfig, default_parts
from ..instruments import Instrument, get_instrument
from ..model import QChord, QDrumHit, QNote
from ..theory import Chord, Key
from .difficulty import (chord_root_line, harmony_rhythm, simplify_chart, simplify_drums, simplify_harmony,
                         simplify_line)
from .fretboard import Fretboard, FingeringParams, assign_frets, best_shape, shape_fingering, suggest_capo
from .model import ChordShape, Event, Score, ScorePart, ScoreSection, Staff, Voice
from .notation import MeterContext
from .solo import arrange_solo

GRAND_SPLIT = 60  # notes from middle C upwards go to the right hand
HANDS = ("snare", "hihat", "hihat_open", "crash", "ride", "tom_low", "tom_mid", "tom_high")
FEET = ("kick",)


class ScoreError(Exception):
    pass


@dataclass
class ScoreOptions:
    title: str = ""
    composer: str = ""
    arranger: str = ""
    transpose: int = 0  # semitones applied to every part and to the chord symbols
    difficulty: int | None = None  # overrides the difficulty of every part
    chord_symbols: str = "auto"  # auto | all | none (chord charts always show them)
    chord_diagrams: bool = True  # fretboard diagrams on guitar / ukulele chord charts
    auto_capo: bool = False  # choose a capo for fretted chord parts (levels 1-2) without one
    max_measures: int | None = None

    def validate(self) -> None:
        if abs(self.transpose) > 24:
            raise ScoreError("移調は -24〜24 半音の範囲で指定してください")
        if self.difficulty is not None and not 1 <= self.difficulty <= 5:
            raise ScoreError("難易度は 1〜5 で指定してください")
        if self.chord_symbols not in ("auto", "all", "none"):
            raise ScoreError(f"コード表示の指定が不正です: {self.chord_symbols!r}（auto / all / none）")
        if self.max_measures is not None and self.max_measures < 1:
            raise ScoreError("max_measures は 1 以上で指定してください")


@dataclass
class _Ctx:
    meter: MeterContext
    chart: list[QChord]  # concert chart transposed by the global transposition
    key: Key  # concert key transposed by the global transposition
    total_ticks: int
    opts: ScoreOptions
    melody_ids: set[str] = field(default_factory=set)


def build_score(result, parts: list[PartConfig] | None = None, options: ScoreOptions | None = None) -> Score:
    """``result``: an AnalysisResult. ``parts``: part settings (default: the recommended parts)."""
    opts = options or ScoreOptions()
    opts.validate()
    has_chords = any(c.chord is not None for c in result.chord_chart)
    if parts is None:
        parts = default_parts(result.tracks, has_chords)
    parts = [p for p in parts if p.enabled]
    if not parts:
        raise ScoreError("楽譜にするパートがありません")
    kinds = {t.name: t.kind for t in result.tracks}
    for p in parts:
        try:
            p.validate(kinds)
        except ValueError as e:
            raise ScoreError(f"パート「{p.name or p.id}」: {e}") from None
        if p.source == "chords" and not has_chords:
            raise ScoreError("コードが検出されなかったため、コード譜は作成できません")

    grid = result.grid
    meter = MeterContext.of(grid.time_signature)
    bar = meter.bar
    end = 0
    for t in result.tracks:
        end = max([end] + [n.end for n in t.q_notes] + [h.tick + 1 for h in t.q_drum_hits])
    measures = max(grid.measure_count, math.ceil(end / bar)) if end else grid.measure_count
    if opts.max_measures:
        measures = min(measures, opts.max_measures)
    total = measures * bar
    chart = [QChord(c.tick, min(c.dur, total - c.tick), None if c.chord is None else c.chord.transpose(opts.transpose))
             for c in result.chord_chart if c.tick < total]
    ctx = _Ctx(meter, chart, result.key.transpose(opts.transpose), total, opts)

    score_parts = [_build_part(p, result, ctx, i) for i, p in enumerate(parts)]
    _assign_chord_symbols(score_parts, ctx, kinds)

    swing = any(t.quantize_report.get("swing") for t in result.tracks)
    score = Score(title=opts.title or _default_title(result), composer=opts.composer, key=ctx.key,
                  time_signature=grid.time_signature, tempo=grid.quarter_tempo, ticks_per_bar=bar,
                  measure_count=measures, parts=score_parts, swing=swing, chords=chart,
                  source=dict(result.source), arranger=opts.arranger,
                  sections=_sections(getattr(result, "sections", None) or [], total))
    for p in score_parts:
        score.warnings.extend(f"{p.name}: {w}" for w in p.warnings)
    score.validate()
    return score


def _sections(raw: list[dict], total: int) -> list[ScoreSection]:
    out: dict[int, ScoreSection] = {}
    for s in raw:
        try:
            tick = int(s.get("tick", 0))
        except (TypeError, ValueError):
            continue
        if 0 <= tick < total:
            out[tick] = ScoreSection(tick, str(s.get("name") or "")[:40], str(s.get("dynamic") or ""))
    return [out[t] for t in sorted(out)]


def _default_title(result) -> str:
    name = str(result.source.get("name") or "")
    for ext in (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".mp4", ".mid", ".midi", ".webm", ".mkv"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return name or "Untitled"


# ----------------------------------------------------------------------------- parts
def _build_part(cfg: PartConfig, result, ctx: _Ctx, index: int) -> ScorePart:
    inst = get_instrument(cfg.instrument)
    level = ctx.opts.difficulty or cfg.difficulty
    part_shift = cfg.transpose  # chord symbols / key follow the part transposition (not octave shifts)
    key = ctx.key.transpose(part_shift)
    tuning = inst.tuning(cfg.tuning) if inst.is_fretted else None
    sp = ScorePart(id=cfg.id or f"p{index + 1}", name=cfg.name or inst.name, config=cfg, instrument=inst,
                   notation=cfg.notation, staves=[], voices=[], key=key, tuning=tuning, capo=cfg.capo)
    chart = [QChord(c.tick, c.dur, None if c.chord is None else c.chord.transpose(part_shift)) for c in ctx.chart]
    sp.chords = simplify_chart(chart, level, ctx.meter)

    note_level = 5 if cfg.as_written else level  # arrangements keep their notes at every level
    if cfg.notation == "chords":
        _chord_chart(sp, ctx, level)
    elif cfg.notation == "percussion":
        track = result.track(cfg.source)
        _drum_part(sp, track.q_drum_hits, ctx, note_level)
    elif cfg.notation == "solo":
        track = result.track(cfg.source)
        lower = result.track(cfg.lower_source) if cfg.lower_source else None
        _solo_part(sp, track, lower, ctx, level, note_level)
        if track.kind == "melody":
            ctx.melody_ids.add(sp.id)
    else:
        track = result.track(cfg.source)
        lower = result.track(cfg.lower_source) if cfg.lower_source else None
        _pitched_part(sp, track, ctx, level, note_level, lower)
        if track.kind == "melody":
            ctx.melody_ids.add(sp.id)
        if track.lyrics and cfg.notation != "tab":
            sp.lyrics = {t: s for t, s in track.lyrics.items() if 0 <= t < ctx.total_ticks}
    if sp.capo:
        sp.directions.append((0, f"Capo {sp.capo}"))
    sp.stats["difficulty"] = level
    _clip_to_end(sp, ctx.total_ticks)
    return sp


def _clip_to_end(sp: ScorePart, total: int) -> None:
    """Simplification may round an onset or a release past the last bar line: cut it there."""
    for v in sp.voices:
        if any(e.tick + e.dur > total for e in v.events):
            v.events = [replace(e, dur=min(e.dur, total - e.tick)) for e in v.events if e.tick < total]


def _shift_notes(notes: list[QNote], shift: int, total: int) -> list[QNote]:
    out = []
    for n in notes:
        if n.tick >= total:
            continue
        out.append(QNote(n.tick, min(n.dur, total - n.tick), n.pitch + shift, n.velocity))
    return out


def homophonic(notes: list[QNote]) -> list[Event]:
    """One voice of chords: notes struck together form a chord lasting until the next onset at most."""
    groups: dict[int, list[QNote]] = {}
    for n in notes:
        groups.setdefault(n.tick, []).append(n)
    ticks = sorted(groups)
    out = []
    for i, t in enumerate(ticks):
        g = groups[t]
        dur = max(n.dur for n in g)
        if i + 1 < len(ticks):
            dur = min(dur, ticks[i + 1] - t)
        if dur <= 0:
            continue
        pitches = tuple(sorted({n.pitch for n in g}))
        out.append(Event(t, dur, pitches, max(n.velocity for n in g)))
    return out


def line_events(notes: list[QNote]) -> list[Event]:
    return [Event(n.tick, n.dur, (n.pitch,), n.velocity) for n in notes]


def _top_line(notes: list[QNote]) -> list[QNote]:
    best: dict[int, QNote] = {}
    for n in notes:
        if n.tick not in best or n.pitch > best[n.tick].pitch:
            best[n.tick] = n
    return [best[t] for t in sorted(best)]


def _bottom_line(notes: list[QNote]) -> list[QNote]:
    best: dict[int, QNote] = {}
    for n in notes:
        if n.tick not in best or n.pitch < best[n.tick].pitch:
            best[n.tick] = n
    return [best[t] for t in sorted(best)]


def _median(xs: list[int]) -> float:
    s = sorted(xs)
    return float(s[len(s) // 2]) if s else 60.0


def _pitched_part(sp: ScorePart, track, ctx: _Ctx, level: int, note_level: int | None = None,
                  lower=None) -> None:
    """``level`` drives fingering / chord forms, ``note_level`` the simplification of the notes.

    ``lower``: grand staff only — a separate track for the left hand (the right hand is ``track``).
    """
    cfg, inst = sp.config, sp.instrument
    note_level = level if note_level is None else note_level
    shift = ctx.opts.transpose + cfg.transpose + cfg.octave_shift
    notes = _shift_notes(track.q_notes, shift, ctx.total_ticks)
    meter = ctx.meter
    fretted = inst.is_fretted
    board = Fretboard(sp.tuning, sp.capo, inst.frets) if fretted else None
    lo, hi = inst.playable_range(cfg.tuning, cfg.capo) if fretted else inst.range
    kind = track.kind
    monophonic_inst = inst.max_polyphony <= 1
    if kind == "harmony" and (monophonic_inst or inst.family == "bass"):
        notes = _bottom_line(notes) if inst.family == "bass" else _top_line(notes)
        kind = "bass" if inst.family == "bass" else "melody"

    if cfg.as_written:
        events = homophonic(notes)
    elif kind in ("melody", "bass"):
        if kind == "bass" and note_level <= 1 and any(c.chord for c in sp.chords):
            center = _median([n.pitch for n in notes]) if notes else (lo + hi) / 2
            notes = chord_root_line(sp.chords, meter, center, lo, min(hi, lo + 24))
        else:
            notes = simplify_line(notes, note_level, meter)
        events = line_events(notes)
    else:
        if note_level >= 3 or not any(c.chord for c in sp.chords):
            events = homophonic(simplify_harmony(notes, max(note_level, 3), meter))
        else:
            events = _block_chords(sp, ctx, note_level, board)
    lower_events: list[Event] | None = None
    if lower is not None and cfg.notation == "grand":
        lnotes = _shift_notes(lower.q_notes, shift, ctx.total_ticks)
        lower_events = homophonic(lnotes if cfg.as_written else simplify_harmony(lnotes, max(note_level, 3), meter))

    # range: fretted instruments fold octaves (TAB must be playable); others report
    if fretted:
        events, dropped = assign_frets(events, board, level)
        if dropped:
            sp.warnings.append(f"演奏できない音を {dropped} 個省略しました")
        sp.stats["max_fret"] = max((f for e in events for _, f in (e.frets or ())), default=0)
    else:
        out_of_range = sum(1 for e in events + (lower_events or []) for p in e.pitches if not lo <= p <= hi)
        if out_of_range:
            sp.warnings.append(f"楽器の音域外の音が {out_of_range} 個あります（オクターブ設定で調整できます）")
        if monophonic_inst:
            events = [Event(e.tick, e.dur, (max(e.pitches),), e.velocity) for e in events]
    sp.stats["notes"] = sum(len(e.pitches) for e in events + (lower_events or []))

    n = cfg.notation
    if n == "grand" and lower_events is not None:  # hands given separately (arrangements)
        sp.staves = [Staff("treble"), Staff("bass")]
        sp.voices = [Voice(1, 1, events), Voice(5, 2, lower_events)]
    elif n == "grand":
        rh = [Event(e.tick, e.dur, tuple(p for p in e.pitches if p >= GRAND_SPLIT), e.velocity) for e in events]
        lh = [Event(e.tick, e.dur, tuple(p for p in e.pitches if p < GRAND_SPLIT), e.velocity) for e in events]
        sp.staves = [Staff("treble"), Staff("bass")]
        sp.voices = [Voice(1, 1, [e for e in rh if e.pitches]), Voice(5, 2, [e for e in lh if e.pitches])]
    elif n == "tab":
        sp.staves = [Staff("tab", len(sp.tuning.strings))]
        sp.voices = [Voice(1, 1, events)]
    elif n == "staff_tab":
        sp.staves = [Staff(_clef_of(inst)), Staff("tab", len(sp.tuning.strings))]
        sp.voices = [Voice(1, 1, events), Voice(5, 2, [Event(e.tick, e.dur, e.pitches, e.velocity, e.frets)
                                                       for e in events])]
    else:  # staff
        sp.staves = [Staff(_clef_of(inst))]
        sp.voices = [Voice(1, 1, [Event(e.tick, e.dur, e.pitches, e.velocity) for e in events])]


def _solo_part(sp: ScorePart, track, lower, ctx: _Ctx, level: int, note_level: int) -> None:
    """Solo guitar: melody (voice 1) over bass and chord tones (voice 2), with one TAB voice."""
    cfg, inst = sp.config, sp.instrument
    shift = ctx.opts.transpose + cfg.transpose
    board = Fretboard(sp.tuning, sp.capo, inst.frets)
    melody = _shift_notes(track.q_notes, shift, ctx.total_ticks)
    bass = _shift_notes(lower.q_notes, shift, ctx.total_ticks) if lower is not None else None
    arr = arrange_solo(melody, bass, sp.chords, ctx.meter, note_level, board, octave=cfg.octave_shift,
                       params=FingeringParams.for_difficulty(level))
    if arr.dropped:
        sp.warnings.append(f"演奏できない音を {arr.dropped} 個省略しました")
    if arr.bass_source == "none":
        sp.warnings.append("コード進行もベースのパートもないため、メロディだけのソロギター譜です")
    sp.stats.update(notes=sum(len(e.pitches) for e in arr.melody + arr.accompaniment),
                    max_fret=max((f for e in arr.tab for _, f in (e.frets or ())), default=0),
                    melody_shift=arr.melody_shift, released=arr.released, bass=arr.bass_source)
    sp.staves = [Staff(_clef_of(inst)), Staff("tab", len(sp.tuning.strings))]
    if arr.accompaniment:
        sp.voices = [Voice(1, 1, arr.melody, stem="up"), Voice(2, 1, arr.accompaniment, stem="down")]
    else:
        sp.voices = [Voice(1, 1, arr.melody)]
    sp.voices.append(Voice(5, 2, arr.tab))


def _clef_of(inst: Instrument) -> str:
    return "treble" if inst.clef == "grand" else inst.clef


def _block_chords(sp: ScorePart, ctx: _Ctx, level: int, board: Fretboard | None) -> list[Event]:
    """Levels 1-2: block chords from the chord chart, voiced for the instrument."""
    slots = harmony_rhythm(sp.chords, level, ctx.meter)
    events: list[Event] = []
    prev_rh: tuple[int, ...] | None = None
    shift_oct = sp.config.octave_shift
    for t, d, chord in slots:
        if board is not None:
            shape = best_shape(chord, board, level)
            if shape is None:
                continue
            pitches, fing = shape_fingering(shape, board)
            sp.shapes.setdefault(chord.symbol(sp.key), shape)
            events.append(Event(t, d, pitches, 80, fing))
            continue
        bass_pc = chord.bass if chord.bass is not None else chord.root
        lh = 36 + (bass_pc - 36) % 12 + shift_oct
        rh = _voice_triad(chord, prev_rh, shift_oct)
        prev_rh = rh
        events.append(Event(t, d, tuple(sorted(set((lh,) + rh))), 80))
    return events


def _voice_triad(chord: Chord, prev: tuple[int, ...] | None, shift: int) -> tuple[int, ...]:
    pcs = list(dict.fromkeys(chord.pitch_classes[:4]))
    best, best_cost = None, None
    for inv in range(len(pcs)):
        order = pcs[inv:] + pcs[:inv]
        base = 55 + shift
        voicing = []
        p = base + (order[0] - base) % 12
        for pc in order:
            while p % 12 != pc:
                p += 1
            voicing.append(p)
            p += 1
        if not (55 + shift <= voicing[0] and voicing[-1] <= 79 + shift):
            continue
        center = sum(voicing) / len(voicing)
        cost = abs(center - (66 + shift)) * 0.3
        if prev:
            cost += sum(abs(a - b) for a, b in zip(sorted(voicing), sorted(prev))) * 0.5
        if best_cost is None or cost < best_cost:
            best, best_cost = tuple(voicing), cost
    return best or tuple(60 + shift + i for i in (0, 4, 7))


def _drum_part(sp: ScorePart, hits: list[QDrumHit], ctx: _Ctx, level: int) -> None:
    hits = [h for h in simplify_drums(hits, level, ctx.meter) if h.tick < ctx.total_ticks]
    tpb = ctx.meter.ticks_per_beat

    def voice(insts) -> list[Event]:
        groups: dict[int, list[QDrumHit]] = {}
        for h in hits:
            if h.instrument in insts:
                groups.setdefault(h.tick, []).append(h)
        ticks = sorted(groups)
        out = []
        for i, t in enumerate(ticks):
            nxt = ticks[i + 1] if i + 1 < len(ticks) else ctx.total_ticks
            beat_end = (t // tpb + 1) * tpb
            dur = max(1, min(nxt, max(beat_end, t + 3), ctx.total_ticks) - t)
            g = groups[t]
            out.append(Event(t, dur, (), max(h.velocity for h in g),
                             drums=tuple(sorted({h.instrument for h in g}, key=_drum_order))))
        return out

    sp.staves = [Staff("percussion")]
    sp.voices = [Voice(1, 1, voice(HANDS), stem="up"), Voice(2, 1, voice(FEET), stem="down")]
    sp.stats["hits"] = len(hits)
    sp.chords = []


def _drum_order(name: str) -> int:
    order = ["kick", "tom_low", "snare", "tom_mid", "tom_high", "ride", "hihat", "hihat_open", "crash"]
    return order.index(name) if name in order else 99


def _chord_chart(sp: ScorePart, ctx: _Ctx, level: int) -> None:
    inst = sp.instrument
    meter = ctx.meter
    tpb = meter.ticks_per_beat
    if inst.is_fretted and ctx.opts.auto_capo and sp.capo == 0 and level <= 2:
        capo, _ = suggest_capo([(c.chord, c.dur) for c in sp.chords if c.chord], sp.tuning, inst.frets, level)
        base_cost = suggest_capo([(c.chord, c.dur) for c in sp.chords if c.chord], sp.tuning, inst.frets, level,
                                 max_capo=0)[1]
        if capo:
            cost = suggest_capo([(c.chord, c.dur) for c in sp.chords if c.chord], sp.tuning, inst.frets, level,
                                max_capo=capo)[1]
            if cost < base_cost - 0.5:
                sp.capo = capo
    events = []
    for c in sp.chords:
        if c.chord is None:
            continue
        t = c.tick
        while t < c.tick + c.dur and t < ctx.total_ticks:
            beat_end = min((t // tpb + 1) * tpb, c.tick + c.dur, ctx.total_ticks)
            events.append(Event(t, beat_end - t, (71,), 80, slash=True))
            t = beat_end
    sp.staves = [Staff("slash")]
    sp.voices = [Voice(1, 1, events)]
    if inst.is_fretted and ctx.opts.chord_diagrams:
        board = Fretboard(sp.tuning, sp.capo, inst.frets)
        sp.show_diagrams = True
        for c in sp.chords:
            if c.chord is None:
                continue
            sym = c.chord.symbol(sp.key)
            if sym not in sp.shapes:
                shape = best_shape(c.chord, board, level)
                if shape is not None:
                    sp.shapes[sym] = shape
                else:
                    sp.warnings.append(f"{sym} のコードフォームが見つかりませんでした")


def _assign_chord_symbols(parts: list[ScorePart], ctx: _Ctx, kinds: dict[str, str]) -> None:
    mode = ctx.opts.chord_symbols
    charts = [p for p in parts if p.notation == "chords"]
    pitched = [p for p in parts if p.notation not in ("chords", "percussion")]
    if mode == "all":
        keep = {p.id for p in charts + pitched}
    elif mode == "none":
        keep = {p.id for p in charts}
    else:
        keep = {p.id for p in charts} | {p.id for p in pitched if p.id in ctx.melody_ids}
        if not keep and pitched:
            keep = {pitched[0].id}
    for p in parts:
        if p.id not in keep:
            p.chords = []
            if p.notation != "chords":
                p.shapes = {}


def chord_shape_for(part: ScorePart, chord: Chord) -> ChordShape | None:
    return part.shapes.get(chord.symbol(part.key))
