"""Claude's touch-up of an analysis ("手直し"): it reads the analysis as text and returns corrections.

Claude sees what the arrangement request sees (context.summarize_analysis: key, meter, tempo, the chord
progression and every track as bar text) and answers with a short list of corrections that follow from
the music itself: the key, chord symbols that do not fit the notes, and single wrong notes (octave errors,
stray notes from other instruments). Each correction names a place exactly as the bar text does (bar
number, offset in quarter notes, pitch), is checked here and is applied only when it matches the
analysis; the rest are reported as not applied. The result keeps a record (``AnalysisResult.refinement``)
of every change, so the UI can show it and switch back to the original analysis.

Claude does not hear the audio: the touch-up can only correct what is inconsistent in the transcription.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Callable

from ..analysis.grid import TICKS_PER_QUARTER
from ..model import ChordSegment, QChord
from ..theory import Chord, Key, parse_note_name
from .claude import DEFAULT_MODEL, ArrangeError, Generator, make_generator
from .context import summarize_analysis
from .login import BACKENDS, claude_backend
from .text import chord_label, pitch_name

DEFAULT_EFFORT = "medium"
MAX_CHANGES = 80
MAX_MEASURES = 64  # bars of the song sent to Claude

REFINE_SYSTEM = """あなたは経験豊富な採譜者です。音声から自動採譜した解析結果（テキスト）を読み、明らかな誤りだけを直します。

できること:
- 調（key）の修正: 主音・長短の取り違え（平行調、属調など）がコードや旋律から明らかな場合だけ。
- コードの修正: その区間の旋律・ベース・伴奏の音と合わないコード名を、実際に鳴っている音に合うコードへ。
- 音の修正: 1 オクターブずれた音（octave_up / octave_down）、明らかに別の音高の誤検出（change）、
  他の楽器の音や雑音を拾った孤立した音（delete）。

守ること:
- 迷うものは直さない（解析を尊重する）。直すのは根拠をはっきり書けるものだけ。変更は合計 80 件まで。
- 場所は解析テキストの書き方どおりに指定する: bar = 小節番号、at = 小節頭からの位置（四分音符単位。テキストの「位置:」の数値そのまま）。
- 音の修正では track にテキストの「track: 名前」、pitch に修正前の音名（テキストどおり、例: E5、Bb3）を書く。
  change のときだけ to に修正後の音名を書く（それ以外は空文字）。
- コードは C, Am, G7, Fmaj7, Dm7b5, Bb/D, N.C. のような一般的な表記で書く。コードの修正は、その位置から次のコードの変わり目まで有効。
- 調を変えないときは key を空文字にする。調を変えるときは「A minor」「Eb major」の形で書く。
- reason は日本語で短く（何の音と合わない・合うか）。summary は全体で何を直したかを 1〜2 文で。
- ドラムは直さない。
"""

REFINE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "summary": {"type": "string"},
        "key": {"type": "string"},
        "key_reason": {"type": "string"},
        "chords": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"bar": {"type": "integer"}, "at": {"type": "number"}, "chord": {"type": "string"},
                           "reason": {"type": "string"}},
            "required": ["bar", "at", "chord", "reason"]}},
        "notes": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"track": {"type": "string"}, "bar": {"type": "integer"}, "at": {"type": "number"},
                           "pitch": {"type": "string"},
                           "action": {"type": "string", "enum": ["delete", "octave_up", "octave_down", "change"]},
                           "to": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["track", "bar", "at", "pitch", "action", "to", "reason"]}},
    },
    "required": ["summary", "key", "key_reason", "chords", "notes"],
}

ACTION_LABELS = {"delete": "削除", "octave_up": "1 オクターブ上へ", "octave_down": "1 オクターブ下へ", "change": "音高を変更"}
ProgressFn = Callable[[str], None]


@dataclass
class RefineOptions:
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    backend: str = field(default_factory=claude_backend)
    max_changes: int = MAX_CHANGES
    max_measures: int = MAX_MEASURES

    def validate(self) -> None:
        if self.backend not in (*BACKENDS, "off"):  # off: only a given generator can be used
            raise ValueError(f"backend は {', '.join(BACKENDS)} のいずれかで指定してください")


@dataclass
class RefineOutcome:
    result: object  # AnalysisResult with the corrections applied (a copy; the original is unchanged)
    summary: str
    changes: list[dict]
    usage: dict

    @property
    def applied(self) -> int:
        return sum(1 for c in self.changes if c["applied"])


def build_refine_message(result, max_measures: int = MAX_MEASURES) -> str:
    return (summarize_analysis(result, max_measures=max_measures)
            + "\n\n# 依頼\n上の解析結果の明らかな誤りを、決められた形式で返してください。直すものがなければ空のリストで構いません。")


def refine_analysis(result, options: RefineOptions | None = None, generator: Generator | None = None,
                    progress: ProgressFn | None = None) -> RefineOutcome:
    """Ask Claude for corrections and apply the ones that match. Raises ArrangeError (Japanese)."""
    options = options or RefineOptions()
    try:
        options.validate()
    except ValueError as e:
        raise ArrangeError(str(e)) from None
    gen = generator or make_generator(options.backend, options.model, options.effort)
    say = progress or (lambda _m: None)
    say("Claude が解析結果を見直しています…")
    msg = build_refine_message(result, options.max_measures)
    g = gen.generate(REFINE_SYSTEM, [{"role": "user", "content": [{"type": "text", "text": msg}]}], REFINE_SCHEMA, say)
    if g.stop_reason == "refusal":
        raise ArrangeError("Claude が手直しに応じませんでした")
    try:
        data = json.loads(g.text)
        if not isinstance(data, dict):
            raise ValueError
    except ValueError:
        raise ArrangeError("Claude の手直しの出力を読み取れませんでした") from None
    out = copy.deepcopy(result)
    changes = apply_corrections(out, data, options.max_changes)
    summary = str(data.get("summary") or "").strip()[:500]
    out.refinement = {"summary": summary, "changes": changes, "model": getattr(gen, "model", options.model),
                      "backend": getattr(gen, "backend", options.backend), "usage": dict(g.usage)}
    return RefineOutcome(out, summary, changes, dict(g.usage))


# ----------------------------------------------------------------------------- applying corrections
def _where(bar, at) -> str:
    """"3 小節目・2 拍目" (a position Claude gave, whatever its type)."""
    try:
        b, a = int(bar), float(at or 0)
    except (TypeError, ValueError):
        return "位置不明"
    return f"{b} 小節目" + (f"・{a + 1:g} 拍目" if a else "")


def _tick(result, bar: int, at: float) -> int | None:
    try:
        bar, at = int(bar), float(at)
    except (TypeError, ValueError):
        return None
    tpb = result.grid.ticks_per_bar
    tick = (bar - 1) * tpb + int(round(at * TICKS_PER_QUARTER))
    if bar < 1 or at < 0 or tick >= max(tpb * max(result.grid.measure_count, bar), 1) or at * TICKS_PER_QUARTER >= tpb:
        return None
    return tick


def apply_corrections(result, data: dict, max_changes: int = MAX_CHANGES) -> list[dict]:
    """Apply Claude's corrections to ``result`` in place; one record per correction (applied or why not)."""
    changes: list[dict] = []
    key_text = str(data.get("key") or "").strip()
    if key_text:
        rec = {"kind": "key", "where": "曲全体", "before": result.key.name, "after": key_text,
               "reason": str(data.get("key_reason") or "")[:300], "applied": False}
        try:
            k = Key.parse(key_text)
        except (ValueError, KeyError):
            rec["note"] = "調名を読み取れませんでした"
        else:
            rec["after"] = k.name
            if k == result.key:
                rec["note"] = "元と同じ調です"
            else:
                result.key = k
                rec["applied"] = True
        changes.append(rec)
    for c in list(data.get("chords") or [])[:max_changes]:
        if isinstance(c, dict):
            changes.append(_apply_chord(result, c))
    budget = max(0, max_changes - len(changes))
    for n in list(data.get("notes") or [])[:budget]:
        if isinstance(n, dict):
            changes.append(_apply_note(result, n))
    return changes


def _parse_chord(text: str) -> tuple[bool, Chord | None]:
    t = text.strip()
    if t.upper() in ("N.C.", "NC", "N", "N.C"):
        return True, None
    try:
        return True, Chord.parse(t)
    except (ValueError, KeyError, IndexError):
        return False, None


def _apply_chord(result, c: dict) -> dict:
    bar, at = c.get("bar"), c.get("at", 0)
    rec = {"kind": "chord", "where": _where(bar, at),
           "before": "", "after": str(c.get("chord") or "")[:40], "reason": str(c.get("reason") or "")[:300],
           "applied": False}
    tick = _tick(result, bar, at)
    if tick is None:
        rec["note"] = "曲の範囲外の位置です"
        return rec
    ok, chord = _parse_chord(str(c.get("chord") or ""))
    if not ok:
        rec["note"] = "コード名を読み取れませんでした"
        return rec
    chart = result.chord_chart
    i = next((j for j, q in enumerate(chart) if q.tick <= tick < q.tick + q.dur), None)
    if i is None:
        rec["note"] = "その位置にコードがありません"
        return rec
    q = chart[i]
    rec["before"] = chord_label(q.chord, result.key)
    rec["after"] = chord_label(chord, result.key)
    if q.chord == chord:
        rec["note"] = "元と同じコードです"
        return rec
    end = q.tick + q.dur
    new = [QChord(q.tick, tick - q.tick, q.chord)] if tick > q.tick else []
    new.append(QChord(tick, end - tick, chord))
    chart[i:i + 1] = new
    _paint_segments(result, float(result.grid.time_of_tick(tick)), float(result.grid.time_of_tick(end)), chord)
    rec["applied"] = True
    return rec


def _paint_segments(result, t0: float, t1: float, chord: Chord | None) -> None:
    """Set the chord of the timed segments (result.chords) between t0 and t1."""
    out: list[ChordSegment] = []
    for s in result.chords:
        if s.end <= t0 or s.start >= t1:
            out.append(s)
            continue
        if s.start < t0:
            out.append(ChordSegment(s.start, t0, s.chord, s.confidence))
        if s.end > t1:
            out.append(ChordSegment(t1, s.end, s.chord, s.confidence))
    out.append(ChordSegment(t0, t1, chord, 1.0))
    out.sort(key=lambda s: s.start)
    merged: list[ChordSegment] = []
    for s in out:
        if merged and merged[-1].chord == s.chord and abs(merged[-1].end - s.start) < 1e-6:
            merged[-1] = ChordSegment(merged[-1].start, s.end, s.chord, merged[-1].confidence)
        else:
            merged.append(s)
    result.chords = merged


def _apply_note(result, n: dict) -> dict:
    action = str(n.get("action") or "")
    bar, at = n.get("bar"), n.get("at", 0)
    name = str(n.get("track") or "")
    rec = {"kind": "note", "where": _where(bar, at),
           "track": name, "before": str(n.get("pitch") or "")[:8], "after": ACTION_LABELS.get(action, action),
           "reason": str(n.get("reason") or "")[:300], "applied": False}
    track = next((t for t in result.tracks if t.name == name and t.kind != "drums"), None)
    if track is None:
        rec["note"] = "トラックが見つかりません"
        return rec
    rec["track"] = track.label or track.name
    tick = _tick(result, bar, at)
    try:
        pitch = parse_note_name(str(n.get("pitch") or ""))
    except (ValueError, KeyError, IndexError):
        pitch = None
    if tick is None or pitch is None:
        rec["note"] = "位置か音名を読み取れませんでした"
        return rec
    idx = next((i for i, q in enumerate(track.q_notes) if q.pitch == pitch and abs(q.tick - tick) <= 1), None)
    if idx is None:
        rec["note"] = "その位置にその音がありません"
        return rec
    if action == "delete":
        new_pitch = None
    elif action in ("octave_up", "octave_down"):
        new_pitch = pitch + (12 if action == "octave_up" else -12)
    elif action == "change":
        try:
            new_pitch = parse_note_name(str(n.get("to") or ""))
        except (ValueError, KeyError, IndexError):
            rec["note"] = "変更後の音名を読み取れませんでした"
            return rec
        rec["after"] = pitch_name(new_pitch, result.key)
        if abs(new_pitch - pitch) > 12 or new_pitch == pitch:
            rec["note"] = "変更幅が大きすぎるか、元と同じ音です"
            return rec
    else:
        rec["note"] = "不明な操作です"
        return rec
    if new_pitch is not None and not 0 <= new_pitch <= 127:
        rec["note"] = "音域外になります"
        return rec
    q = track.q_notes[idx]
    if new_pitch is not None and any(o.pitch == new_pitch and o.tick == q.tick for o in track.q_notes):
        rec["note"] = "同じ位置に同じ音がすでにあります"
        return rec
    # the matching timed note (the same pitch, nearest to the position)
    t = float(result.grid.time_of_tick(q.tick))
    raw = [i for i, x in enumerate(track.notes) if x.pitch == pitch]
    j = min(raw, key=lambda i: abs(track.notes[i].start - t)) if raw else None
    if j is not None and abs(track.notes[j].start - t) > 0.25:
        j = None
    if new_pitch is None:
        del track.q_notes[idx]
        if j is not None:
            del track.notes[j]
    else:
        q.pitch = new_pitch
        if j is not None:
            track.notes[j].pitch = new_pitch
    rec["applied"] = True
    return rec


__all__ = ["REFINE_SCHEMA", "REFINE_SYSTEM", "RefineOptions", "RefineOutcome", "apply_corrections",
           "build_refine_message", "refine_analysis"]
