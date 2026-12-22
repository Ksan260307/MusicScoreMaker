"""Claude in the score editor ("Claude に頼む"): an instruction in words becomes edit operations.

Claude reads the built score as bar text (the format of text.py: positions and lengths in quarter
notes from the start of the bar, sounding pitches as note names) and answers with a few changes:

  rewrite    new bar text for bars of one voice (of a drum part: of the whole part)
  chord      a chord change at a position (concert pitch)
  transpose  shift a part (or every pitched part) by semitones over a range of bars
  key        a new key signature (the notes stay)
  tempo      a new tempo
  title      a new title
  fret       play a note on a given string (fretted parts)

Each change becomes operations of the editor's edit list (msm/score/edit.py). They are tried on the
score in order and kept only when they apply (a rewrite bar by bar); the others are reported with the
reason. The score itself is not changed here: the editor appends the operations to its edit list, so
one "undo" takes Claude's changes back.

Claude may change only the bars and parts the user chose (the rest of the window is shown for
reference), and sees at most :data:`MAX_BARS` bars.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from statistics import median
from typing import Callable

from ..analysis.grid import TICKS_PER_QUARTER
from ..score.edit import DRUMS, EditError, apply_edits, editable_voices, voice_label
from ..theory import note_name, parse_note_name
from .claude import DEFAULT_MODEL, ArrangeError, Generator, make_generator
from .login import BACKENDS, claude_backend
from .text import fmt_bar_ranges, fmt_chords, fmt_quarters, parse_drums, parse_pitched, pitch_name

DEFAULT_EFFORT = "medium"
EFFORTS = ("low", "medium", "high")
MAX_BARS = 64  # bars of the score shown to Claude (and open to change)
MAX_CHANGES = 60
MAX_INSTRUCTION = 1000
MAX_TEXT = 60_000  # characters of score text sent to Claude
KINDS = ("rewrite", "chord", "transpose", "key", "tempo", "title", "fret")

ASSIST_SYSTEM = """あなたは経験豊富な編曲者・採譜者です。楽譜エディタで、利用者の指示どおりに楽譜を手直しします。

楽譜はテキストで渡します（1 行 = 1 小節、「小節番号: トークン …」）。
- 音のあるパート: 「開始:音高:長さ」を空白で区切って並べる。開始と長さは四分音符単位（小節の頭 = 0。1 = 四分音符、0.5 = 8 分、0.25 = 16 分、1/3 = 3 連符の 1 つ、1+1/3 のようにも書ける）。
  音高は実音の音名（C4 = 中央のド、F#3、Bb4）。同時に鳴らす音は + でつなぐ（0:C4+E4+G4:2）。
- ドラム: 「開始:楽器」（0:kick+hihat 0.5:hihat 1:snare+hihat）。楽器は kick, snare, hihat, hihat_open, crash, ride, tom_high, tom_mid, tom_low。
- 休符は書かない。音のない小節は「-」。

返す変更（changes）の種類と使う項目:
- rewrite: 1 つの声部の小節を書き直す。part = パート ID、voice = 声部番号（ドラムは 0）、bars = [{bar: 小節番号, notes: その小節の新しいテキスト}]。
  書いた小節はその内容にそっくり置き換わる（"" か "-" で休みにする）。書かない小節は元のまま。
- chord: コード記号を変える。bar と at（小節頭からの位置、四分音符単位）、value = コード名（C, Am7, G7/B, F#m7b5, N.C.）。次のコードの変わり目まで有効。コードは実音で書く。
- transpose: 音をまとめて移調する。part（"" = ドラムとコード譜以外の全パート）、bar〜to_bar（両端を含む）、number = 半音数（-24〜24、0 以外）。
- key: 調号を変える。value =「D major」「F# minor」など。音は動かない（音も動かすときは transpose と組み合わせる）。
- tempo: number = テンポ（1 分あたりの四分音符の数、20〜400）。
- title: value = 新しいタイトル。
- fret: TAB 譜で弾く弦を決める。part、bar、at、value = 音名、number = 弦番号（1 = いちばん高い弦）。

守ること:
- 指示されたことだけを変える。指示と関係のない小節・パート・音は変えない。
- 変えてよいのは「変更できる範囲」の小節と「変更できるパート」だけ。それ以外は参考として読む。
- 楽器の音域と「同時に鳴らせる音の数」を守る。ドラムのパートには楽器名、それ以外には音名を書く。
- 1 つの小節には、その小節の中で始まる音だけを書く。長さは小節線を越えてもよい（次の音が始まるところで切れる）。
  前の小節から伸びている音は、その小節に新しい音を置くとそこで切れる。
- 使わない項目は ""・0・[] にする。変更は合計 60 件まで（rewrite は何小節あっても 1 件）。
- reason は何をなぜ変えたかを日本語で短く。summary は全体で何をしたかを 1〜2 文で。
- 楽譜の手直しではない指示や、この方法ではできない指示のときは changes を [] にして、summary でその理由を伝える。
"""

_STR, _INT, _NUM = {"type": "string"}, {"type": "integer"}, {"type": "number"}
ASSIST_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "summary": _STR,
        "changes": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "kind": {"type": "string", "enum": list(KINDS)},
                "part": _STR, "voice": _INT,
                "bars": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "properties": {"bar": _INT, "notes": _STR}, "required": ["bar", "notes"]}},
                "bar": _INT, "at": _NUM, "to_bar": _INT, "value": _STR, "number": _NUM, "reason": _STR,
            },
            "required": ["kind", "part", "voice", "bars", "bar", "at", "to_bar", "value", "number", "reason"]}},
    },
    "required": ["summary", "changes"],
}

ProgressFn = Callable[[str], None]


class AssistIssue(ValueError):
    """A change that cannot become edit operations (the message is shown to the user)."""


@dataclass
class AssistOptions:
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    backend: str = field(default_factory=claude_backend)
    max_bars: int = MAX_BARS
    max_changes: int = MAX_CHANGES

    def validate(self) -> None:
        if self.effort not in EFFORTS:
            raise ValueError(f"考える深さは {', '.join(EFFORTS)} のいずれかで指定してください")
        if self.backend not in (*BACKENDS, "off"):  # off: only a given generator can be used
            raise ValueError(f"backend は {', '.join(BACKENDS)} のいずれかで指定してください")


@dataclass
class AssistRequest:
    instruction: str
    parts: list[str] = field(default_factory=list)  # parts Claude may change (empty = every part)
    from_bar: int | None = None  # bars Claude may change (1-based, inclusive; None = from the start / to the end)
    to_bar: int | None = None

    def validate(self, score) -> None:
        text = " ".join(str(self.instruction or "").split())
        if not text:
            raise ValueError("Claude への指示を入力してください")
        if len(self.instruction) > MAX_INSTRUCTION:
            raise ValueError(f"指示は {MAX_INSTRUCTION} 文字以内にしてください")
        for pid in self.parts:
            if score.part(pid) is None:
                raise ValueError(f"パート {pid!r} がありません")
        n = score.measure_count
        a, b = self.from_bar or 1, self.to_bar or n
        if not 1 <= a <= n or not 1 <= b <= n:
            raise ValueError(f"小節は 1〜{n} で指定してください")
        if a > b:
            raise ValueError("小節の範囲が逆です（始めの小節 ≦ 終わりの小節）")


@dataclass
class AssistOutcome:
    summary: str
    changes: list[dict]  # one record per change: kind, label, reason, applied, ops, note
    ops: list[dict]  # the operations of the changes that apply, in order
    window: tuple[int, int]  # bars Claude saw and could change
    truncated: bool  # the chosen bars were more than Claude can see at once
    model: str
    usage: dict

    def to_dict(self) -> dict:
        return {"summary": self.summary, "changes": self.changes, "ops": self.ops, "window": list(self.window),
                "truncated": self.truncated, "model": self.model, "usage": self.usage}


# ----------------------------------------------------------------------------- the score as text
def _bar_text_pitched(events, start: int, end: int, key) -> str:
    toks = []
    for e in events:
        if start <= e.tick < end and e.pitches and not e.slash:
            names = "+".join(pitch_name(p, key) for p in e.pitches)
            toks.append(f"{fmt_quarters(e.tick - start)}:{names}:{fmt_quarters(e.dur)}")
    return " ".join(toks) or "-"


def _bar_text_drums(voices, start: int, end: int) -> str:
    at: dict[int, list[str]] = {}
    for v in voices:
        for e in v.events:
            if start <= e.tick < end:
                for d in e.drums:
                    if d not in at.setdefault(e.tick - start, []):
                        at[e.tick - start].append(d)
    return " ".join(f"{fmt_quarters(t)}:{'+'.join(sorted(ds, key=DRUMS.index))}" for t, ds in sorted(at.items())) or "-"


def _range_text(p) -> str:
    if p.is_percussion:
        return ""
    if p.tuning is not None and p.notation in ("tab", "staff_tab", "solo"):
        from ..score.fretboard import Fretboard

        board = Fretboard(p.tuning, p.capo, p.instrument.frets)
        lo, hi = board.lowest, board.highest
    else:
        lo, hi = p.instrument.range
    return f"／音域 {note_name(int(lo))}〜{note_name(int(hi))}／同時に鳴らせる音 {max(1, p.instrument.max_polyphony)} つまで"


def window_of(score, request: AssistRequest, max_bars: int = MAX_BARS) -> tuple[int, int, bool]:
    """(first bar, last bar, truncated): the bars Claude sees and may change."""
    a = request.from_bar or 1
    b = request.to_bar or score.measure_count
    if b - a + 1 > max_bars:
        return a, a + max_bars - 1, True
    return a, b, False


def score_text(score, request: AssistRequest, a: int, b: int) -> str:
    """The score's bars a..b for Claude: the chords and every part as bar text, with what may change."""
    from ..instruments import NOTATION_LABELS

    key, tpb = score.key, score.ticks_per_bar
    targets = set(request.parts) or {p.id for p in score.parts}
    whole = a == 1 and b == score.measure_count
    lines = ["# 楽譜",
             f"タイトル: {score.title}",
             f"調: {key.name}（{key.japanese_name}）／拍子: {score.time_signature}／テンポ: ♩={score.tempo:g}"
             f"／全 {score.measure_count} 小節",
             f"1 小節 = 四分音符 {fmt_quarters(tpb)} 個分（位置は 0 以上 {fmt_quarters(tpb)} 未満）",
             f"変更できる範囲: {a}〜{b} 小節" + ("（曲全体）" if whole else f"（ここに載せたのは {a}〜{b} 小節だけ）"),
             "変更できるパート: " + "、".join(f"{p.name}（{p.id}）" for p in score.parts if p.id in targets),
             ""]
    lines.append("## コード（実音）")
    if any(c.chord is not None for c in score.chords):
        for bar in range(a, b + 1):
            s = (bar - 1) * tpb
            lines.append(f"{bar}: {fmt_chords(score.chords, s, tpb, key) or '-'}")
    else:
        lines.append("（コード記号なし）")
    for p in score.parts:
        lines.append("")
        info = [f"楽器: {p.instrument.name}", f"記譜: {NOTATION_LABELS.get(p.notation, p.notation)}"]
        if p.capo:
            info.append(f"カポ {p.capo}")
        head = f"## パート「{p.name}」 id: {p.id}" + ("" if p.id in targets else "（参考: 変更しない）")
        lines += [head, "／".join(info) + _range_text(p)]
        if p.notation == "chords":
            lines.append("（コード譜: 音符はなく、上のコードを表示する。コードは chord で変える）")
            continue
        voices = editable_voices(p)
        if p.is_percussion:
            lines.append("### 声部 0: ドラム（足のバスドラムと手のパートをまとめて書く）")
            lines += [f"{bar}: {_bar_text_drums(voices, (bar - 1) * tpb, bar * tpb)}" for bar in range(a, b + 1)]
            continue
        if p.notation == "solo" and not any(v.number == 2 for v in voices):
            lines.append("（声部 2「伴奏（ベース・和音）」は空。rewrite で書き足せる）")
        for v in voices:
            lines.append(f"### 声部 {v.number}: {voice_label(p, v)}")
            lines += [f"{bar}: {_bar_text_pitched(v.events, (bar - 1) * tpb, bar * tpb, key)}" for bar in range(a, b + 1)]
    return "\n".join(lines)


def build_assist_message(score, request: AssistRequest, max_bars: int = MAX_BARS) -> tuple[str, int, int, bool]:
    """(message, first bar, last bar, truncated): fewer bars when the text would be too long."""
    a, b, truncated = window_of(score, request, max_bars)
    text = score_text(score, request, a, b)
    while len(text) > MAX_TEXT and b > a:
        b = a + (b - a) // 2
        truncated = True
        text = score_text(score, request, a, b)
    msg = (text + "\n\n# 指示\n" + request.instruction.strip()
           + "\n\n# 依頼\n上の楽譜を、指示に沿って手直ししてください。決められた形式で、変更だけを返してください。")
    return msg, a, b, truncated


# ----------------------------------------------------------------------------- changes -> edit operations
def _int_field(c: dict, key: str) -> int:
    v = c.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v):
        raise AssistIssue(f"{key} が整数ではありません（{v!r}）")
    return int(v)


def _target(score, c: dict, targets: set[str]):
    pid = str(c.get("part") or "")
    p = score.part(pid)
    if p is None:
        raise AssistIssue(f"パート {pid!r} がありません")
    if p.id not in targets:
        raise AssistIssue(f"「{p.name}」は変更できるパートに含まれていません")
    return p


def _bar_in(bar: int, window: tuple[int, int]) -> None:
    if not window[0] <= bar <= window[1]:
        raise AssistIssue(f"{bar} 小節目は変更できる範囲（{window[0]}〜{window[1]} 小節）の外です")


def _position(score, c: dict, window: tuple[int, int]) -> int:
    bar = _int_field(c, "bar")
    _bar_in(bar, window)
    at = c.get("at") or 0
    if isinstance(at, bool) or not isinstance(at, (int, float)):
        raise AssistIssue(f"位置（at）が数値ではありません（{at!r}）")
    off = int(round(float(at) * TICKS_PER_QUARTER))
    if not 0 <= off < score.ticks_per_bar:
        raise AssistIssue(f"位置 {at:g} が小節の外です（0 以上 {fmt_quarters(score.ticks_per_bar)} 未満）")
    return (bar - 1) * score.ticks_per_bar + off


def _where(bar: int, at: float = 0) -> str:
    return f"{bar} 小節目" + (f"・{float(at) + 1:g} 拍目" if at else "")


def _velocity(events) -> int:
    vel = [e.velocity for e in events if e.velocity]
    return int(round(median(vel))) if vel else 80


def rewrite_bar_ops(score, part, voice_no: int, bar: int, text: str) -> list[dict]:
    """Operations that replace the notes starting in ``bar`` of a voice (drums: of the part) by bar text."""
    tpb = score.ticks_per_bar
    start, end = (bar - 1) * tpb, bar * tpb
    text = "" if text.strip() in ("", "-") else text
    voices = editable_voices(part)
    if part.is_percussion:
        parsed = parse_drums(text, tpb)
        if parsed.errors:
            raise AssistIssue(parsed.errors[0])
        bad = sorted({d for _, d in parsed.hits if d not in DRUMS})
        if bad:
            raise AssistIssue(f"楽譜で使えないドラムです: {', '.join(bad)}")
        old = [(v, e) for v in voices for e in v.events if start <= e.tick < end]
        vel = _velocity([e for _, e in old] or [e for v in voices for e in v.events])
        ops = [{"op": "delete_note", "part": part.id, "voice": v.number, "tick": e.tick} for v, e in old]
        for tick, drum in sorted(set(parsed.hits), key=lambda h: (h[0], DRUMS.index(h[1]))):
            ops.append({"op": "add_note", "part": part.id, "tick": start + tick, "dur": tpb - tick, "drum": drum,
                        "velocity": vel})
        return ops
    parsed = parse_pitched(text, tpb)
    if parsed.errors:
        raise AssistIssue(parsed.errors[0])
    voice = next((v for v in voices if v.number == voice_no), None)
    old = [e for e in voice.events if start <= e.tick < end] if voice is not None else []
    vel = _velocity(old or (voice.events if voice is not None else []))
    ops = [{"op": "delete_note", "part": part.id, "voice": voice_no, "tick": e.tick} for e in old]
    for tick, dur, pitch in sorted(parsed.notes, key=lambda n: (n[0], -n[1], n[2])):
        ops.append({"op": "add_note", "part": part.id, "voice": voice_no, "tick": start + tick, "dur": dur,
                    "pitch": pitch, "velocity": vel})
    return ops


def _voice_no(part, c: dict) -> int:
    if part.is_percussion:
        return 0
    numbers = [v.number for v in editable_voices(part)]
    if part.notation == "solo" and 2 not in numbers:
        numbers.append(2)  # the accompaniment voice of a solo guitar part can be written from scratch
    v = c.get("voice") or 0
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v):
        raise AssistIssue(f"声部 {v!r} が整数ではありません")
    v = int(v) or (numbers[0] if numbers else 0)
    if v not in numbers:
        raise AssistIssue(f"「{part.name}」に声部 {v} はありません（{', '.join(map(str, numbers)) or 'なし'}）")
    return v


def _label(score, c: dict) -> str:
    """A short Japanese description of a change, for the list the user picks from."""
    kind = c.get("kind")
    p = score.part(str(c.get("part") or ""))
    name = p.name if p is not None else str(c.get("part") or "")
    try:
        if kind == "rewrite":
            bars = [int(b.get("bar")) for b in c.get("bars") or [] if isinstance(b, dict)
                    and isinstance(b.get("bar"), (int, float))]
            voice = ""
            if p is not None and not p.is_percussion and len(editable_voices(p)) + (p.notation == "solo") > 1:
                v = next((v for v in editable_voices(p) if v.number == c.get("voice")), None)
                voice = f"（{voice_label(p, v) if v is not None else '伴奏（ベース・和音）'}）"
            return f"{name}{voice} {fmt_bar_ranges(bars).replace(',', '、').replace('-', '〜') or '?'} 小節を書き換え"
        if kind == "chord":
            return f"{_where(int(c.get('bar') or 0), c.get('at') or 0)}のコードを {c.get('value')} に"
        if kind == "transpose":
            n = float(c.get("number") or 0)
            who = name or "全パート"
            return f"{who} {c.get('bar')}〜{c.get('to_bar')} 小節を {'+' if n > 0 else ''}{n:g} 半音移調"
        if kind == "key":
            return f"調を {c.get('value')} に"
        if kind == "tempo":
            return f"テンポを ♩={float(c.get('number') or 0):g} に"
        if kind == "title":
            return f"タイトルを「{c.get('value')}」に"
        if kind == "fret":
            return f"{name} {_where(int(c.get('bar') or 0), c.get('at') or 0)}の {c.get('value')} を {c.get('number'):g} 弦で"
    except (TypeError, ValueError):
        pass
    return str(kind)


def _refuse(message: str) -> Callable:
    def make(_score):
        raise AssistIssue(message)
    return make


def _units(score, c: dict, window: tuple[int, int], targets: set[str]) -> list[tuple[str, Callable]]:
    """The pieces of a change that are applied (or refused) on their own: (label, score -> operations)."""
    kind = c.get("kind")
    if kind == "rewrite":
        part = _target(score, c, targets)
        if part.notation == "chords":
            raise AssistIssue(f"「{part.name}」はコード譜です（コードは chord で変えます）")
        voice = _voice_no(part, c)
        bars = [b for b in c.get("bars") or [] if isinstance(b, dict)]
        if not bars:
            raise AssistIssue("書き換える小節がありません")
        units, seen = [], set()
        for b in bars:  # a bar that cannot be written is refused on its own; the others still apply
            try:
                bar = _int_field(b, "bar")
            except AssistIssue as e:
                units.append(("小節番号", _refuse(str(e))))
                continue
            label = f"{bar} 小節目"
            if bar in seen:
                units.append((label, _refuse("2 回書かれています")))
            elif not window[0] <= bar <= window[1]:
                units.append((label, _refuse(f"変更できる範囲（{window[0]}〜{window[1]} 小節）の外です")))
            else:
                text = str(b.get("notes") or "")
                units.append((label, lambda s, bar=bar, text=text: rewrite_bar_ops(
                    s, s.part(part.id), voice, bar, text)))
            seen.add(bar)
        return units
    if kind == "chord":
        tick = _position(score, c, window)
        symbol = str(c.get("value") or "").strip()
        if not symbol:
            raise AssistIssue("コード名がありません")
        return [("", lambda s: [{"op": "set_chord", "tick": tick, "symbol": symbol}])]
    if kind == "transpose":
        semis = c.get("number")
        if isinstance(semis, bool) or not isinstance(semis, (int, float)) or semis != int(semis):
            raise AssistIssue(f"半音数 {semis!r} が整数ではありません")
        a, b = _int_field(c, "bar") or window[0], _int_field(c, "to_bar") or window[1]
        if a > b:
            raise AssistIssue("移調する小節の範囲が逆です")
        _bar_in(a, window)
        _bar_in(b, window)
        tpb = score.ticks_per_bar
        if c.get("part"):
            parts = [_target(score, c, targets)]
        else:
            parts = [p for p in score.parts if p.id in targets and p.notation not in ("chords", "percussion")]
            if not parts:
                raise AssistIssue("移調できるパートがありません")
        op = {"op": "transpose", "semitones": int(semis), "from_tick": (a - 1) * tpb, "to_tick": b * tpb}
        return [("", lambda s: [{**op, "part": p.id} for p in parts])]
    if kind == "key":
        value = str(c.get("value") or "").strip()
        return [("", lambda s: [{"op": "set_key", "key": value}])]
    if kind == "tempo":
        t = c.get("number")
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise AssistIssue(f"テンポ {t!r} が数値ではありません")
        return [("", lambda s: [{"op": "set_meta", "tempo": round(float(t), 3)}])]
    if kind == "title":
        value = str(c.get("value") or "").strip()
        if not value:
            raise AssistIssue("タイトルが空です")
        return [("", lambda s: [{"op": "set_meta", "title": value[:200]}])]
    if kind == "fret":
        part = _target(score, c, targets)
        tick = _position(score, c, window)
        try:
            pitch = parse_note_name(str(c.get("value") or ""))
        except ValueError:
            raise AssistIssue(f"音名 {c.get('value')!r} が読めません") from None
        string = c.get("number")
        if isinstance(string, bool) or not isinstance(string, (int, float)) or string != int(string):
            raise AssistIssue(f"弦番号 {string!r} が整数ではありません")
        return [("", lambda s: [{"op": "set_fret", "part": part.id, "tick": tick, "pitch": pitch,
                                 "string": int(string)}])]
    raise AssistIssue(f"不明な変更です（{kind!r}）")


def _edit_message(e: EditError) -> str:
    msg = str(e)
    head, sep, rest = msg.partition("番目の編集: ")
    return rest if sep and head.strip().isdigit() else msg


def plan_changes(score, data: dict, window: tuple[int, int], targets: set[str],
                 max_changes: int = MAX_CHANGES) -> tuple[list[dict], list[dict]]:
    """Turn Claude's changes into edit operations, trying each on the score in order.

    Returns (records, ops): one record per change (applied or why not) and the operations that apply.
    """
    records: list[dict] = []
    all_ops: list[dict] = []
    cur = score
    changes = [c for c in data.get("changes") or [] if isinstance(c, dict)]
    for i, c in enumerate(changes):
        rec = {"kind": str(c.get("kind") or ""), "label": _label(score, c),
               "reason": " ".join(str(c.get("reason") or "").split())[:300], "applied": False, "ops": [], "note": ""}
        records.append(rec)
        if i >= max_changes:
            rec["note"] = f"変更は {max_changes} 件までです"
            continue
        try:
            units = _units(cur, c, window, targets)
        except AssistIssue as e:
            rec["note"] = str(e)
            continue
        failed: list[str] = []
        try:  # the whole change at once (the usual case); piece by piece only when something does not apply
            together = [op for _, make in units for op in make(cur)]
            cur = apply_edits(cur, together) if together else cur
            rec["ops"] = together
            units = []
        except (AssistIssue, EditError):
            pass
        for label, make in units:
            try:
                ops = make(cur)
                if not ops:
                    continue
                cur = apply_edits(cur, ops)
            except AssistIssue as e:
                failed.append(f"{label}: {e}" if label else str(e))
                continue
            except EditError as e:
                failed.append(f"{label}: {_edit_message(e)}" if label else _edit_message(e))
                continue
            rec["ops"] += ops
        all_ops += rec["ops"]
        rec["applied"] = bool(rec["ops"])
        if failed:
            rec["note"] = ("一部を適用できません: " if rec["applied"] else "") + "／".join(failed)[:500]
        elif not rec["ops"]:
            rec["note"] = "変わるところがありません"
    return records, all_ops


# ----------------------------------------------------------------------------- asking Claude
def propose_edits(score, request: AssistRequest, options: AssistOptions | None = None,
                  generator: Generator | None = None, progress: ProgressFn | None = None) -> AssistOutcome:
    """Ask Claude to adjust ``score`` as the instruction says; returns the changes as edit operations.

    Raises ArrangeError (Japanese message) when Claude cannot be asked or its answer cannot be read.
    """
    options = options or AssistOptions()
    try:
        options.validate()
        request.validate(score)
    except ValueError as e:
        raise ArrangeError(str(e)) from None
    gen = generator or make_generator(options.backend, options.model, options.effort)
    say = progress or (lambda _m: None)
    msg, a, b, truncated = build_assist_message(score, request, options.max_bars)
    say("Claude に楽譜の手直しを頼んでいます…")
    g = gen.generate(ASSIST_SYSTEM, [{"role": "user", "content": [{"type": "text", "text": msg}]}], ASSIST_SCHEMA, say)
    if g.stop_reason == "refusal":
        raise ArrangeError("Claude がこの指示に応じませんでした")
    if g.stop_reason == "max_tokens":
        raise ArrangeError("Claude の答えが長すぎて途中で切れました。範囲を狭めてもう一度頼んでください")
    try:
        data = json.loads(g.text)
        if not isinstance(data, dict):
            raise ValueError
    except ValueError:
        raise ArrangeError("Claude の答えを読み取れませんでした") from None
    say("Claude の変更を確かめています…")
    targets = set(request.parts) or {p.id for p in score.parts}
    records, ops = plan_changes(score, data, (a, b), targets, options.max_changes)
    summary = " ".join(str(data.get("summary") or "").split())[:500]
    return AssistOutcome(summary, records, ops, (a, b), truncated, getattr(gen, "model", options.model),
                         dict(g.usage))


__all__ = ["ASSIST_SCHEMA", "ASSIST_SYSTEM", "AssistOptions", "AssistOutcome", "AssistRequest", "EFFORTS",
           "MAX_BARS", "build_assist_message", "plan_changes", "propose_edits", "rewrite_bar_ops", "score_text"]
