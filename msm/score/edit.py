"""Manual fine-tuning of a built score (the web UI's score editor, ``msm score --edits``).

An edit list is a JSON array of operations applied in order to a copy of a score built by
:func:`msm.score.builder.build_score`:

=============  ================================================================================
op             fields
=============  ================================================================================
add_note       part, voice?, tick, dur, pitch | drum, velocity?
update_note    part, voice?, tick, pitch | drum; to_tick?, to_pitch?, to_drum?, to_voice?, dur?,
               velocity?
delete_note    part, voice?, tick, pitch? | drum?   (neither: every note of the event)
set_fret       part, voice?, tick, pitch, string     (fretted parts: play the note on that string)
set_chord      tick, symbol                          ("N.C." = no chord, "" = remove the change)
transpose      semitones, part?, from_tick?, to_tick?
set_key        key                                   ("D", "F#m", "Bb major")
set_meta       title?, composer?, arranger?, tempo?
rename_part    part, name
=============  ================================================================================

Ticks are score ticks (12 per quarter, 0 = start of bar 1), pitches are sounding MIDI numbers
and chord symbols are at concert pitch. Within a voice notes never overlap: a note added on
top of another one shortens it, a note reaching into the next one is shortened, and notes added
at the onset of an existing event join its chord (they take its length). Every edited voice is
snapped to a notatable grid, as the MusicXML writer would do, so MIDI and notation agree.

Fretted parts keep a playable TAB: untouched notes keep their string and fret, new or changed
notes take a free string near the hand position around them (``set_fret`` chooses the string
explicitly), and the TAB copy under a staff (staff + TAB, solo guitar) is rebuilt from the staff.
"""

from __future__ import annotations

import bisect
import copy
import math
from dataclasses import dataclass, field
from statistics import median

from ..model import QChord
from ..theory import Chord, Key, note_name
from .fretboard import Fretboard, best_shape
from .model import Event, Score, ScorePart, Voice
from .notation import MeterContext, normalize_events

MAX_OPS = 5000
DRUMS = ("kick", "snare", "hihat", "hihat_open", "crash", "ride", "tom_high", "tom_mid", "tom_low")
DRUM_ORDER = ("kick", "tom_low", "snare", "tom_mid", "tom_high", "ride", "hihat", "hihat_open", "crash")
FEET = ("kick",)
NO_CHORD = {"N.C.", "N.C", "NC", "N/C"}
MIN_TEMPO, MAX_TEMPO = 20.0, 400.0


class EditError(ValueError):
    """An edit that cannot be applied (the message is shown to the user)."""


# ----------------------------------------------------------------------------- voices
def is_derived(part: ScorePart, voice: Voice) -> bool:
    """TAB copies under a staff (staff + TAB, solo guitar) follow the staff; they are not edited directly."""
    return (part.notation in ("staff_tab", "solo") and len(part.staves) > 1
            and part.staves[voice.staff - 1].kind == "tab")


def editable_voices(part: ScorePart) -> list[Voice]:
    if part.notation == "chords":
        return []
    return [v for v in part.voices if not is_derived(part, v)]


def voice_label(part: ScorePart, voice: Voice) -> str:
    n = part.notation
    if n == "grand":
        return "右手" if voice.staff == 1 else "左手"
    if n == "solo":
        return "メロディ" if voice.number == 1 else "伴奏（ベース・和音）"
    if n == "percussion":
        return "手（スネア・シンバルなど）" if voice.number == 1 else "足（バスドラム）"
    return "音符"


def _fretted(part: ScorePart) -> bool:
    return part.tuning is not None and part.notation in ("tab", "staff_tab", "solo")


def _board(part: ScorePart) -> Fretboard:
    return Fretboard(part.tuning, part.capo, part.instrument.frets)


# ----------------------------------------------------------------------------- state
@dataclass
class _State:
    score: Score
    meter: MeterContext
    touched: dict[str, set[int]] = field(default_factory=dict)  # part id -> voice numbers to settle

    @property
    def total(self) -> int:
        return self.score.total_ticks

    def touch(self, part: ScorePart, *voices: Voice) -> None:
        self.touched.setdefault(part.id, set()).update(v.number for v in voices)

    def where(self, tick: int) -> str:
        bar, off = divmod(tick, self.score.ticks_per_bar)
        beat = 1 + off / self.meter.ticks_per_beat
        return f"{bar + 1} 小節目 {beat:g} 拍目"


def apply_edits(score: Score, ops: list, *, start: int = 0) -> Score:
    """Apply ``ops[start:]`` to a copy of ``score`` (which already holds ``ops[:start]``).

    Raises :class:`EditError` (with the 1-based number of the failing operation) when an
    operation cannot be applied; the score passed in is never changed.
    """
    if not isinstance(ops, list):
        raise EditError("編集内容はリストで指定してください")
    if len(ops) > MAX_OPS:
        raise EditError(f"編集は {MAX_OPS} 件までです")
    out = copy.deepcopy(score)
    st = _State(out, MeterContext.of(out.time_signature))
    for i in range(start, len(ops)):
        op = ops[i]
        name = op.get("op") if isinstance(op, dict) else None
        handler = HANDLERS.get(name) if isinstance(name, str) else None
        if handler is None:
            raise EditError(f"{i + 1} 番目の編集: 不明な操作です（{name if name is not None else op!r}）")
        try:
            handler(st, op)
            _settle(st)
        except EditError as e:
            raise EditError(f"{i + 1} 番目の編集: {e}") from None
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            raise EditError(f"{i + 1} 番目の編集: 値が正しくありません（{e}）") from None
    out.edits = [dict(op) for op in ops]
    try:
        out.validate()
    except ValueError as e:  # pragma: no cover - the operations keep voices valid
        raise EditError(f"編集後の楽譜が正しくありません: {e}") from None
    return out


# ----------------------------------------------------------------------------- field parsing
def _int(op: dict, key: str, default=None) -> int:
    v = op.get(key, default)
    if v is None:
        raise EditError(f"{key} を指定してください")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v != int(v):
        raise EditError(f"{key} は整数で指定してください（{v!r}）")
    return int(v)


def _tick(st: _State, op: dict, key: str = "tick") -> int:
    t = _int(op, key)
    if not 0 <= t < st.total:
        raise EditError(f"{key} が楽譜の範囲外です（0〜{st.total - 1}）")
    return t


def _dur(st: _State, op: dict, tick: int, key: str = "dur") -> int:
    d = _int(op, key)
    if d < 1:
        raise EditError("音の長さは 1 以上で指定してください")
    return min(d, st.total - tick)


def _pitch(op: dict, key: str = "pitch") -> int:
    p = _int(op, key)
    if not 0 <= p <= 127:
        raise EditError(f"音の高さ（{key}）は 0〜127 で指定してください")
    return p


def _velocity(op: dict, default: int) -> int:
    v = _int(op, "velocity", default)
    if not 1 <= v <= 127:
        raise EditError("強さ（velocity）は 1〜127 で指定してください")
    return v


def _drum(op: dict, key: str = "drum") -> str:
    d = op.get(key)
    if d not in DRUMS:
        raise EditError(f"ドラムの種類が正しくありません（{d!r}）: {', '.join(DRUMS)}")
    return d


def _text(op: dict, key: str, limit: int) -> str:
    v = op.get(key)
    if not isinstance(v, str):
        raise EditError(f"{key} は文字列で指定してください")
    v = " ".join(v.split())
    if len(v) > limit:
        raise EditError(f"{key} は {limit} 文字以内にしてください")
    return v


def _part(st: _State, op: dict, notes: bool = True) -> ScorePart:
    pid = op.get("part")
    p = st.score.part(str(pid)) if pid is not None else None
    if p is None:
        raise EditError(f"パート {pid!r} がありません")
    if notes and p.notation == "chords":
        raise EditError(f"「{p.name}」はコード譜です（コードは set_chord で変更します）")
    return p


def _voice(st: _State, part: ScorePart, number, drum: str | None = None, create: bool = False) -> Voice:
    voices = editable_voices(part)
    if number is None:
        if part.is_percussion and drum is not None:
            number = 2 if drum in FEET else 1
        elif voices:
            return voices[0]
        else:
            raise EditError(f"「{part.name}」には編集できる声部がありません")
    if isinstance(number, bool) or not isinstance(number, int):
        raise EditError(f"声部（voice）は整数で指定してください（{number!r}）")
    v = next((v for v in voices if v.number == number), None)
    if v is None and create and part.notation == "solo" and number == 2:
        v = Voice(2, 1, [], stem="down")
        part.voices.insert(1, v)
        part.voices[0].stem = "up"
    if v is None:
        raise EditError(f"「{part.name}」に声部 {number} はありません")
    return v


def _mono(part: ScorePart) -> bool:
    return not part.is_percussion and part.instrument.max_polyphony <= 1


# ----------------------------------------------------------------------------- note helpers
def _find(st: _State, voice: Voice, tick: int, pitch: int | None, drum: str | None) -> Event:
    for e in voice.events:
        if e.tick == tick and (pitch is None or pitch in e.pitches) and (drum is None or drum in e.drums):
            return e
    what = note_name(pitch) if pitch is not None else (drum or "音")
    raise EditError(f"{st.where(tick)}に {what} が見つかりません")


def _frets_of(e: Event) -> list:
    return list(e.frets) if e.frets is not None and len(e.frets) == len(e.pitches) else [None] * len(e.pitches)


def _set_pitches(e: Event, pairs: list[tuple[int, object]]) -> None:
    """Set an event's pitches (ascending, unique) with their frets (None = to be fingered)."""
    seen: dict[int, object] = {}
    for p, f in pairs:
        if p not in seen or seen[p] is None:
            seen[p] = f
    ps = sorted(seen)
    e.pitches = tuple(ps)
    e.frets = tuple(seen[p] for p in ps)


def _remove(voice: Voice, e: Event, pitch: int | None, drum: str | None) -> None:
    if pitch is not None and len(e.pitches) > 1:
        _set_pitches(e, [(p, f) for p, f in zip(e.pitches, _frets_of(e)) if p != pitch])
    elif drum is not None and len(e.drums) > 1:
        e.drums = tuple(d for d in e.drums if d != drum)
    else:
        voice.events.remove(e)


def _check_polyphony(part: ScorePart, e: Event) -> None:
    limit = part.instrument.max_polyphony
    if e.pitches and len(e.pitches) > max(1, limit):
        raise EditError(f"{part.instrument.name}で同時に鳴らせるのは {limit} 音までです")


def _check_range(st: _State, part: ScorePart, pitch: int) -> None:
    if _fretted(part):
        board = _board(part)
        if not board.positions(pitch):
            raise EditError(f"{note_name(pitch)} は{part.instrument.name}で弾けない高さです"
                            f"（{note_name(board.lowest)}〜{note_name(board.highest)}）")


def _insert(st: _State, part: ScorePart, voice: Voice, tick: int, dur: int, pitch: int | None,
            drum: str | None, velocity: int, fret=None) -> Event:
    """Add a note; it joins an event at the same onset, otherwise shortens what it overlaps."""
    if pitch is not None:
        _check_range(st, part, pitch)
    same = next((e for e in voice.events if e.tick == tick), None)
    if same is not None:
        if drum is not None:
            same.drums = tuple(sorted(set(same.drums) | {drum}, key=DRUM_ORDER.index))
        elif _mono(part):
            same.pitches, same.frets, same.velocity = (pitch,), None, velocity
        else:
            _set_pitches(same, list(zip(same.pitches, _frets_of(same))) + [(pitch, fret)])
            _check_polyphony(part, same)
        return same
    for e in voice.events:
        if e.tick < tick < e.end:
            e.dur = tick - e.tick
    nxt = min((e.tick for e in voice.events if e.tick > tick), default=None)
    if nxt is not None:
        dur = min(dur, nxt - tick)
    dur = max(1, min(dur, st.total - tick))
    new = Event(tick, dur, () if drum is not None else (pitch,), velocity,
                None if drum is not None else (fret,), (drum,) if drum is not None else ())
    voice.events.append(new)
    voice.events.sort(key=lambda e: e.tick)
    return new


def _clamp_dur(st: _State, voice: Voice, e: Event, dur: int) -> int:
    nxt = min((x.tick for x in voice.events if x.tick > e.tick), default=st.total)
    return max(1, min(dur, nxt - e.tick, st.total - e.tick))


# ----------------------------------------------------------------------------- operations
def _add_note(st: _State, op: dict) -> None:
    p = _part(st, op)
    tick = _tick(st, op)
    dur = _dur(st, op, tick)
    vel = _velocity(op, 80)
    if p.is_percussion:
        drum = _drum(op)
        v = _voice(st, p, op.get("voice"), drum)
        _insert(st, p, v, tick, dur, None, drum, vel)
    else:
        if "drum" in op:
            raise EditError(f"「{p.name}」はドラム譜ではありません")
        v = _voice(st, p, op.get("voice"), create=True)
        _insert(st, p, v, tick, dur, _pitch(op), None, vel)
    st.touch(p, v)


def _update_note(st: _State, op: dict) -> None:
    p = _part(st, op)
    tick = _tick(st, op)
    drum = _drum(op) if p.is_percussion else None
    pitch = None if p.is_percussion else _pitch(op)
    v = _voice(st, p, op.get("voice"), drum)
    e = _find(st, v, tick, pitch, drum)
    to_tick = _tick(st, op, "to_tick") if "to_tick" in op else tick
    to_voice = _voice(st, p, op["to_voice"], create=True) if op.get("to_voice") is not None else v
    to_pitch = _pitch(op, "to_pitch") if pitch is not None and "to_pitch" in op else pitch
    to_drum = _drum(op, "to_drum") if drum is not None and "to_drum" in op else drum
    dur = _dur(st, op, to_tick) if "dur" in op else None
    vel = _velocity(op, e.velocity) if "velocity" in op else None
    if to_tick == tick and to_voice is v:
        if pitch is not None and to_pitch != pitch:
            _check_range(st, p, to_pitch)
            pairs = []
            for q, f in zip(e.pitches, _frets_of(e)):
                if q == pitch:
                    q, f = to_pitch, _same_string(p, f, to_pitch - pitch)
                pairs.append((q, f))
            _set_pitches(e, pairs)
        if drum is not None and to_drum != drum:
            e.drums = tuple(sorted((set(e.drums) - {drum}) | {to_drum}, key=DRUM_ORDER.index))
        if dur is not None:
            e.dur = _clamp_dur(st, v, e, dur)
        if vel is not None:
            e.velocity = vel
    else:
        d = dur if dur is not None else e.dur
        velocity = vel if vel is not None else e.velocity
        _remove(v, e, pitch, drum)
        _insert(st, p, to_voice, to_tick, min(d, st.total - to_tick), to_pitch, to_drum, velocity)
        if tick in p.lyrics and to_tick not in p.lyrics and not any(x.tick == tick for x in v.events):
            p.lyrics[to_tick] = p.lyrics.pop(tick)  # the sung syllable moves with its note
    st.touch(p, v, to_voice)


def _same_string(part: ScorePart, fret, shift: int):
    """Keep a nudged note on its string when the new fret exists there."""
    if not _fretted(part) or fret is None:
        return None
    s, f = fret
    return (s, f + shift) if 0 <= f + shift <= _board(part).max_fret else None


def _delete_note(st: _State, op: dict) -> None:
    p = _part(st, op)
    tick = _tick(st, op)
    drum = _drum(op) if p.is_percussion and op.get("drum") is not None else None
    pitch = _pitch(op) if not p.is_percussion and op.get("pitch") is not None else None
    v = _voice(st, p, op.get("voice"), drum)
    e = _find(st, v, tick, pitch, drum)
    if pitch is None and drum is None:
        v.events.remove(e)
    else:
        _remove(v, e, pitch, drum)
    st.touch(p, v)


def _set_fret(st: _State, op: dict) -> None:
    p = _part(st, op)
    if not _fretted(p):
        raise EditError(f"「{p.name}」には TAB 譜がありません")
    tick, pitch, string = _tick(st, op), _pitch(op), _int(op, "string")
    board = _board(p)
    if not 1 <= string <= board.n_strings:
        raise EditError(f"弦は 1〜{board.n_strings} で指定してください")
    fret = pitch - board.open_pitch(string)
    if not 0 <= fret <= board.max_fret:
        raise EditError(f"{note_name(pitch)} は {string} 弦では弾けません")
    voices = [_voice(st, p, op["voice"])] if op.get("voice") is not None else editable_voices(p)
    target, home = None, None
    for v in voices:
        target = next((e for e in v.events if e.tick == tick and pitch in e.pitches), None)
        if target is not None:
            home = v
            break
    if target is None:
        raise EditError(f"{st.where(tick)}に {note_name(pitch)} が見つかりません")
    for v in editable_voices(p):
        for e in v.events:
            if e.tick != tick:
                continue
            for q, f in zip(e.pitches, _frets_of(e)):
                if f is not None and f[0] == string and not (e is target and q == pitch):
                    raise EditError(f"{string} 弦は同じタイミングの {note_name(q)} で使っています")
    _set_pitches(target, [(q, (string, fret) if q == pitch else f) for q, f in zip(target.pitches, _frets_of(target))])
    st.touch(p, home)


def _set_chord(st: _State, op: dict) -> None:
    s = st.score
    tick = _tick(st, op)
    raw = op.get("symbol")
    sym = "" if raw is None else " ".join(str(raw).split())
    if sym == "":
        if not any(c.tick == tick for c in s.chords):
            raise EditError(f"{st.where(tick)}にはコードの変わり目がありません")
        prev = next((c for c in s.chords if c.tick + c.dur == tick), None)
        chord = prev.chord if prev is not None else None
    elif sym.upper() in NO_CHORD:
        chord = None
    else:
        try:
            chord = Chord.parse(sym)
        except ValueError:
            raise EditError(f"コードを読み取れません: {sym}（例: C, Am7, F#m7-5, Gsus4, G/B, N.C.）") from None
    end = min([c.tick for c in s.chords if c.tick > tick]  # the chord lasts until the next change
              + [c.tick + c.dur for c in s.chords if c.tick <= tick < c.tick + c.dur] + [st.total])
    s.chords = paint_chart(s.chords, tick, end, chord)
    for p in s.parts:
        if p.notation == "chords" or p.chords:
            ch = None if chord is None else chord.transpose(p.config.transpose)
            p.chords = paint_chart(p.chords, tick, end, ch)
            if p.notation == "chords":
                _chord_chart_events(st, p)
            _ensure_shapes(p)


def paint_chart(chart: list[QChord], a: int, b: int, chord: Chord | None) -> list[QChord]:
    """Put ``chord`` on [a, b) of a chord chart (splitting what it covers, merging equal neighbours)."""
    out: list[QChord] = []
    for c in chart:
        ce = c.tick + c.dur
        if ce <= a or c.tick >= b:
            out.append(QChord(c.tick, c.dur, c.chord))
            continue
        if c.tick < a:
            out.append(QChord(c.tick, a - c.tick, c.chord))
        if ce > b:
            out.append(QChord(b, ce - b, c.chord))
    out.append(QChord(a, b - a, chord))
    out.sort(key=lambda c: c.tick)
    merged: list[QChord] = []
    for c in out:
        last = merged[-1] if merged else None
        if last is not None and last.chord == c.chord and last.tick + last.dur == c.tick and c.tick in (a, b):
            merged[-1] = QChord(last.tick, last.dur + c.dur, c.chord)
        else:
            merged.append(c)
    return merged


def _chord_chart_events(st: _State, p: ScorePart) -> None:
    """A chord chart's slashes: one per beat wherever a chord sounds (as built)."""
    tpb, total = st.meter.ticks_per_beat, st.total
    events = []
    for c in p.chords:
        if c.chord is None:
            continue
        t = c.tick
        while t < c.tick + c.dur and t < total:
            beat_end = min((t // tpb + 1) * tpb, c.tick + c.dur, total)
            events.append(Event(t, beat_end - t, (71,), 80, slash=True))
            t = beat_end
    p.voices = [Voice(1, 1, events)]


def _ensure_shapes(p: ScorePart) -> None:
    """Chord diagrams for every symbol a chord chart shows (new symbols after edits)."""
    if not (p.notation == "chords" and p.show_diagrams and p.tuning is not None):
        return
    board = _board(p)
    level = int(p.stats.get("difficulty") or 3)
    for c in p.chords:
        if c.chord is None:
            continue
        sym = c.chord.symbol(p.key)
        if sym not in p.shapes:
            shape = best_shape(c.chord, board, level)
            if shape is not None:
                p.shapes[sym] = shape


def _transpose(st: _State, op: dict) -> None:
    semis = _int(op, "semitones")
    if not -24 <= semis <= 24 or semis == 0:
        raise EditError("移調は -24〜24 半音（0 以外）で指定してください")
    a = _int(op, "from_tick", 0)
    b = _int(op, "to_tick", st.total)
    if b <= a:
        raise EditError("移調する範囲が空です")
    parts = [_part(st, op)] if op.get("part") is not None else \
        [p for p in st.score.parts if p.notation not in ("chords", "percussion")]
    for p in parts:
        if p.is_percussion:
            raise EditError(f"「{p.name}」はドラム譜です")
        for v in editable_voices(p):
            changed = False
            for e in v.events:
                if a <= e.tick < b and e.pitches:
                    ps = [q + semis for q in e.pitches]
                    if min(ps) < 0 or max(ps) > 127:
                        raise EditError("移調すると音域（0〜127）を超える音があります")
                    for q in ps:
                        _check_range(st, p, q)
                    _set_pitches(e, [(q, _same_string(p, f, semis)) for q, f in zip(ps, _frets_of(e))])
                    changed = True
            if changed:
                st.touch(p, v)


def _set_key(st: _State, op: dict) -> None:
    try:
        key = Key.parse(str(op.get("key", "")))
    except ValueError:
        raise EditError(f"調を読み取れません: {op.get('key')!r}（例: C, Am, F#m, Bb）") from None
    st.score.key = key
    for p in st.score.parts:
        old = p.key
        p.key = key.transpose(p.config.transpose)
        if p.shapes:  # diagrams are looked up by the spelled symbol
            by_chord = {}
            for c in p.chords:
                if c.chord is not None and c.chord.symbol(old) in p.shapes:
                    by_chord[c.chord.symbol(p.key)] = p.shapes[c.chord.symbol(old)]
            p.shapes = {**{k: v for k, v in p.shapes.items() if k not in by_chord}, **by_chord}
        _ensure_shapes(p)


def _set_meta(st: _State, op: dict) -> None:
    s = st.score
    if "title" in op:
        s.title = _text(op, "title", 200) or "Untitled"
    if "composer" in op:
        s.composer = _text(op, "composer", 200)
    if "arranger" in op:
        s.arranger = _text(op, "arranger", 200)
    if "tempo" in op:
        t = op["tempo"]
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) \
                or not MIN_TEMPO <= t <= MAX_TEMPO:
            raise EditError(f"テンポは {MIN_TEMPO:g}〜{MAX_TEMPO:g} で指定してください")
        s.tempo = float(t)


def _rename_part(st: _State, op: dict) -> None:
    p = _part(st, op, notes=False)
    name = _text(op, "name", 60)
    if not name:
        raise EditError("パート名を入力してください")
    p.name = name


HANDLERS = {"add_note": _add_note, "update_note": _update_note, "delete_note": _delete_note,
            "set_fret": _set_fret, "set_chord": _set_chord, "transpose": _transpose, "set_key": _set_key,
            "set_meta": _set_meta, "rename_part": _rename_part}


# ----------------------------------------------------------------------------- settling
def _settle(st: _State) -> None:
    """After an operation: snap edited voices to the notation grid, finger new notes, rebuild TAB copies."""
    for pid, numbers in st.touched.items():
        p = st.score.part(pid)
        for v in editable_voices(p):
            if v.number not in numbers:
                continue
            events, _ = normalize_events(v.events, st.meter)
            out = []
            for e in events:
                if e.tick >= st.total:
                    continue
                e.dur = min(e.dur, st.total - e.tick)
                if not _fretted(p):
                    e.frets = None
                if _mono(p) and len(e.pitches) > 1:
                    e.pitches = (max(e.pitches),)
                out.append(e)
            v.events = out
        if _fretted(p):
            _finger(st, p)
            _rebuild_tab(p)
        _stats(p)
    st.touched.clear()


def _finger(st: _State, part: ScorePart) -> None:
    """Give every note without a (valid) string/fret one: a free string near the hand position."""
    board = _board(part)
    notes: list[tuple[Event, int]] = []
    for v in editable_voices(part):
        for e in v.events:
            fr = _frets_of(e)
            for k, q in enumerate(e.pitches):
                f = fr[k]
                if f is not None and not (1 <= f[0] <= board.n_strings and 0 <= f[1] <= board.max_fret
                                          and board.pitch_at(f[0], f[1]) == q):
                    fr[k] = None
            e.frets = tuple(fr)
            notes.extend((e, k) for k in range(len(e.pitches)))
    todo = [(e, k) for e, k in notes if e.frets[k] is None]
    if not todo:
        return
    notes.sort(key=lambda ek: ek[0].tick)
    starts = [e.tick for e, _ in notes]
    longest = max((e.dur for e, _ in notes), default=0)
    bar = st.score.ticks_per_bar
    todo.sort(key=lambda ek: (ek[0].tick, -ek[0].pitches[ek[1]]))
    for e, k in todo:
        pitch, t = e.pitches[k], e.tick
        struck: dict[int, int] = {}  # string -> fret of other notes struck at this onset
        held: set[int] = set()  # strings still ringing from earlier notes
        lo = bisect.bisect_left(starts, t - longest)
        hi = bisect.bisect_right(starts, t)
        for e2, k2 in notes[lo:hi]:
            if (e2 is e and k2 == k) or e2.frets[k2] is None or not e2.tick <= t < e2.end:
                continue
            s2, f2 = e2.frets[k2]
            if e2.tick == t:
                struck[s2] = f2
            else:
                held.add(s2)
        a = bisect.bisect_left(starts, t - bar)
        b = bisect.bisect_right(starts, t + bar)
        near = [e2.frets[k2][1] for e2, k2 in notes[a:b]
                if e2.frets[k2] is not None and e2.frets[k2][1] > 0 and not (e2 is e and k2 == k)]
        anchor = median(near) if near else None
        best, best_cost = None, math.inf
        for s, f in board.positions(pitch):
            if s in struck:
                continue
            cost = 0.02 * f + (4.0 if s in held else 0.0)
            if f == 0:
                cost += 0.6
            elif anchor is not None:
                cost += 0.5 * abs(f - anchor)
            else:
                cost += 0.15 * f
            fretted = [x for x in struck.values() if x > 0] + ([f] if f > 0 else [])
            if fretted and max(fretted) - min(fretted) > 4:
                cost += 2.0 * (max(fretted) - min(fretted) - 4)
            if cost < best_cost:
                best, best_cost = (s, f), cost
        if best is None:
            raise EditError(f"{st.where(t)}: 同時に弾ける音の数（{board.n_strings} 本の弦）を超えています")
        fr = list(e.frets)
        fr[k] = best
        e.frets = tuple(fr)


def _rebuild_tab(part: ScorePart) -> None:
    """Staff + TAB / solo guitar: the TAB voice plays every staff note (one event per onset)."""
    derived = [v for v in part.voices if is_derived(part, v)]
    if not derived:
        return
    onsets: dict[int, list[tuple[int, int, object, int]]] = {}
    for v in editable_voices(part):
        for e in v.events:
            for q, f in zip(e.pitches, _frets_of(e)):
                onsets.setdefault(e.tick, []).append((q, e.end, f, e.velocity))
    ticks = sorted(onsets)
    tab = []
    for i, t in enumerate(ticks):
        g = onsets[t]
        end = max(x[1] for x in g)
        if i + 1 < len(ticks):
            end = min(end, ticks[i + 1])
        ev = Event(t, end - t, (), max(x[3] for x in g))
        _set_pitches(ev, [(q, f) for q, _, f, _ in g])
        tab.append(ev)
    keep = derived[0]
    keep.events = tab
    part.voices = [v for v in part.voices if not is_derived(part, v) or v is keep]


def _stats(p: ScorePart) -> None:
    events = [e for v in editable_voices(p) for e in v.events]
    if p.is_percussion:
        p.stats["hits"] = sum(len(e.drums) for e in events)
    else:
        p.stats["notes"] = sum(len(e.pitches) for e in events)
    if _fretted(p):
        p.stats["max_fret"] = max((f[1] for e in events for f in _frets_of(e) if f is not None), default=0)


# ----------------------------------------------------------------------------- editor view
def editor_view(score: Score) -> dict:
    """What the web editor needs: editable voices with their notes, the chord chart and the grid."""
    meter = MeterContext.of(score.time_signature)
    parts = []
    for p in score.parts:
        fretted = _fretted(p)
        board = _board(p) if fretted else None
        lo, hi = (board.lowest, board.highest) if board else p.instrument.range
        voices = []
        for v in editable_voices(p):
            evs = []
            for e in v.events:
                if p.is_percussion:
                    evs.append([e.tick, e.dur, list(e.drums), e.velocity])
                else:
                    frets = _frets_of(e) if fretted else []
                    evs.append([e.tick, e.dur, list(e.pitches), e.velocity,
                                [list(f) if f is not None else None for f in frets] if fretted else None])
            voices.append({"number": v.number, "staff": v.staff, "label": voice_label(p, v), "events": evs})
        if p.notation == "solo" and not any(v["number"] == 2 for v in voices):
            voices.append({"number": 2, "staff": 1, "label": "伴奏（ベース・和音）", "events": []})
        parts.append({
            "id": p.id, "name": p.name, "notation": p.notation, "instrument": p.instrument.name,
            "family": p.instrument.family, "percussion": p.is_percussion, "chart": p.notation == "chords",
            "fretted": fretted, "range": [int(lo), int(hi)], "polyphony": p.instrument.max_polyphony,
            "strings": [board.open_pitch(s) for s in range(1, board.n_strings + 1)] if board else [],
            "max_fret": board.max_fret if board else 0, "capo": p.capo,
            "drums": list(DRUMS) if p.is_percussion else [], "voices": voices,
        })
    return {
        "title": score.title, "composer": score.composer, "arranger": score.arranger,
        "tempo": round(score.tempo, 3), "key": score.key.to_dict(), "flats": score.key.prefer_flats,
        "time_signature": str(score.time_signature), "ticks_per_quarter": 12,
        "ticks_per_beat": meter.ticks_per_beat, "ticks_per_bar": score.ticks_per_bar,
        "measure_count": score.measure_count, "triplets": meter.triplet_unit is not None,
        "compound": meter.compound,
        "chords": [[c.tick, c.dur, c.label(score.key)] for c in score.chords],
        "parts": parts, "edits": len(score.edits),
    }


__all__ = ["EditError", "MAX_OPS", "apply_edits", "editable_voices", "editor_view", "is_derived", "paint_chart"]
