"""Bar text: the compact note format Claude reads (analysis summary) and writes (arrangement).

One string per bar, tokens separated by spaces. Positions and lengths are in quarter notes counted
from the start of the bar: ``0``, ``0.5``, ``1.25``, ``1/3``, ``4/3``, ``1+1/3`` ...

  pitched   ``start:pitches:length``   ``0:C4:1 1:E4+G4:0.5 1.5:G4:2.5``
            ``start:pitch:length:lyric``  a sung syllable under the note: ``0:E4:1:さ 1:G4:1:くら``
  drums     ``start:instruments``      ``0:kick+hihat 0.5:hihat 1:snare+hihat``
  chords    ``start:symbol``           ``0:C 2:G7/B 3:N.C.``

Rests are implicit. A pitched note may last past the bar line (it is tied into the next bar).
Several tokens may start at the same position (e.g. a held bass note under a moving voice).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction

from ..analysis.grid import TICKS_PER_QUARTER
from ..model import DRUM_GM_NOTES, QChord, QDrumHit, QNote
from ..theory import Chord, Key, note_name, parse_note_name

Q = TICKS_PER_QUARTER
SNAP_TOLERANCE = 0.06  # ticks: 0.333 quarters (3.996 ticks) is a triplet, 0.3 (3.6 ticks) is off the grid

DRUM_ALIASES = {
    "bd": "kick", "bass_drum": "kick", "kick_drum": "kick",
    "sd": "snare", "snare_drum": "snare", "rim": "snare", "rimshot": "snare", "clap": "snare",
    "hh": "hihat", "hat": "hihat", "closed_hihat": "hihat", "hihat_closed": "hihat", "hh_closed": "hihat",
    "oh": "hihat_open", "open_hihat": "hihat_open", "hh_open": "hihat_open", "open_hat": "hihat_open",
    "cr": "crash", "cymbal": "crash", "crash_cymbal": "crash",
    "rd": "ride", "ride_cymbal": "ride",
    "tom": "tom_mid", "tom1": "tom_high", "tom2": "tom_mid", "tom3": "tom_low", "floor_tom": "tom_low",
    "high_tom": "tom_high", "mid_tom": "tom_mid", "low_tom": "tom_low",
}
NO_CHORD = {"N.C.", "NC", "N.C", "N", "-"}


@dataclass
class ParsedBar:
    """Events of one bar in ticks relative to the bar start, plus problems found while parsing."""

    notes: list[tuple[int, int, int]] = field(default_factory=list)  # (tick, dur, pitch)
    lyrics: list[tuple[int, str]] = field(default_factory=list)  # (tick, syllable) of sung notes
    hits: list[tuple[int, str]] = field(default_factory=list)  # (tick, drum instrument)
    chords: list[tuple[int, Chord | None]] = field(default_factory=list)  # (tick, chord or N.C.)
    errors: list[str] = field(default_factory=list)  # tokens that could not be read (skipped)
    issues: list[str] = field(default_factory=list)  # read, but adjusted (snapped to the grid ...)


# ----------------------------------------------------------------------------- numbers
_NUM_RE = re.compile(r"^(?:(\d+)\+)?(\d+(?:\.\d+)?|\.\d+)(?:/(\d+))?$")


def parse_quarters(text: str) -> Fraction:
    """'1' / '0.5' / '1/3' / '4/3' / '1+1/3' -> Fraction of quarter notes (ValueError if malformed)."""
    m = _NUM_RE.match(text.strip())
    if not m:
        raise ValueError(f"数値として読めません: {text!r}")
    whole, num, den = m.group(1), m.group(2), m.group(3)
    value = Fraction(num)
    if den is not None:
        if "." in num or int(den) == 0:
            raise ValueError(f"分数が不正です: {text!r}")
        value /= int(den)
    if whole is not None:
        value += int(whole)
    return value


def quarters_to_ticks(value: Fraction) -> tuple[int, bool]:
    """(ticks, on_grid): the nearest tick and whether the value was (almost) exactly on it."""
    exact = float(value) * Q
    ticks = int(round(exact))
    return ticks, abs(exact - ticks) <= SNAP_TOLERANCE


def fmt_quarters(ticks: int) -> str:
    """Ticks -> quarter notes: 0, 1, 0.5, 0.25, 1.75, 1/3, 4/3, 1/6 ..."""
    f = Fraction(int(ticks), Q)
    if f.denominator == 1:
        return str(f.numerator)
    if f.denominator in (2, 4):
        return f"{float(f):g}"
    return f"{f.numerator}/{f.denominator}"


# ----------------------------------------------------------------------------- bar numbers
def parse_bar_spec(spec: str | int, measures: int) -> list[int]:
    """'3' / '1-4' / '1-4,9-12' / '1,3,5' -> sorted bar numbers (1-based). ValueError if malformed."""
    if isinstance(spec, int):
        spec = str(spec)
    out: set[int] = set()
    items = [x.strip() for x in str(spec).replace("、", ",").split(",") if x.strip()]
    if not items:
        raise ValueError("小節番号が空です")
    for item in items:
        m = re.match(r"^(\d+)\s*(?:[-–〜~]\s*(\d+))?$", item)
        if not m:
            raise ValueError(f"小節番号が読めません: {item!r}（例: \"3\", \"1-4\", \"1-4,9-12\"）")
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        if a > b:
            raise ValueError(f"小節範囲が逆順です: {item!r}")
        if a < 1 or b > measures:
            raise ValueError(f"小節番号 {item} は範囲外です（1〜{measures}）")
        out.update(range(a, b + 1))
    return sorted(out)


def fmt_bar_ranges(bars: list[int]) -> str:
    """[1, 2, 3, 5, 7, 8] -> '1-3,5,7-8'."""
    bars = sorted(set(bars))
    out, i = [], 0
    while i < len(bars):
        j = i
        while j + 1 < len(bars) and bars[j + 1] == bars[j] + 1:
            j += 1
        out.append(str(bars[i]) if i == j else f"{bars[i]}-{bars[j]}")
        i = j + 1
    return ",".join(out)


# ----------------------------------------------------------------------------- parsing
def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[\s,;|]+", text.strip()) if t]


def _start(tok: str, part: str, bar_ticks: int, out: ParsedBar) -> int | None:
    try:
        value = parse_quarters(part)
    except ValueError:
        out.errors.append(f"開始位置が読めません: {tok!r}")
        return None
    tick, on_grid = quarters_to_ticks(value)
    if not on_grid:
        out.issues.append(f"{tok!r}: 開始位置 {part} は 16 分音符／3 連符の格子にないため {fmt_quarters(tick)} に丸めました")
    if not 0 <= tick < bar_ticks:
        out.errors.append(f"{tok!r}: 開始位置 {part} が小節の外です（0 以上 {fmt_quarters(bar_ticks)} 未満）")
        return None
    return tick


def parse_pitched(text: str, bar_ticks: int) -> ParsedBar:
    out = ParsedBar()
    for tok in _tokens(text):
        parts = tok.split(":")
        lyric = ""
        if len(parts) >= 4:  # start:pitch:length:lyric (a lyric may itself contain ':')
            lyric = clean_lyric(":".join(parts[3:]))
            parts = parts[:3]
        if len(parts) != 3:
            out.errors.append(f"{tok!r}: 「開始:音高:長さ」の形式ではありません（例: 0:C4:1、和音は 0:C4+E4+G4:2）")
            continue
        tick = _start(tok, parts[0], bar_ticks, out)
        if tick is None:
            continue
        try:
            length = parse_quarters(parts[2])
        except ValueError:
            out.errors.append(f"{tok!r}: 長さが読めません")
            continue
        dur, on_grid = quarters_to_ticks(length)
        if dur <= 0:
            out.errors.append(f"{tok!r}: 長さは 0 より大きくしてください（最短は 16 分音符 0.25 か 3 連符 1/3）")
            continue
        if not on_grid:
            out.issues.append(f"{tok!r}: 長さ {parts[2]} を {fmt_quarters(dur)} に丸めました")
        names = [p for p in parts[1].split("+") if p]
        if not names:
            out.errors.append(f"{tok!r}: 音高がありません")
            continue
        if lyric and not any(t == tick for t, _ in out.lyrics):
            out.lyrics.append((tick, lyric))
        for name in names:
            try:
                pitch = parse_note_name(name)
            except ValueError:
                out.errors.append(f"{tok!r}: 音名 {name!r} が読めません（例: C4, F#3, Bb5。C4 = 中央のド）")
                continue
            if not 0 <= pitch <= 127:
                out.errors.append(f"{tok!r}: 音高 {name} は範囲外です")
                continue
            out.notes.append((tick, dur, pitch))
    return out


LYRIC_MAX = 24  # characters of one syllable


def clean_lyric(text: str) -> str:
    """A syllable as written under a note: control characters and spaces removed, length limited."""
    s = re.sub(r"[\x00-\x20\x7f\u3000]", "", text)
    return s[:LYRIC_MAX]


def drum_instrument(name: str) -> str | None:
    n = name.strip().lower().replace("-", "_").replace(" ", "_")
    if n in DRUM_GM_NOTES:
        return n
    return DRUM_ALIASES.get(n)


def parse_drums(text: str, bar_ticks: int) -> ParsedBar:
    out = ParsedBar()
    for tok in _tokens(text):
        parts = tok.split(":")
        if len(parts) != 2:
            out.errors.append(f"{tok!r}: 「開始:楽器」の形式ではありません（例: 0:kick+hihat）")
            continue
        tick = _start(tok, parts[0], bar_ticks, out)
        if tick is None:
            continue
        for name in [p for p in parts[1].split("+") if p]:
            inst = drum_instrument(name)
            if inst is None:
                out.errors.append(f"{tok!r}: ドラムの楽器名 {name!r} は使えません（{', '.join(DRUM_GM_NOTES)}）")
                continue
            out.hits.append((tick, inst))
    return out


def parse_chord_symbol(symbol: str) -> Chord | None:
    """'C' / 'G7/B' / 'N.C.' -> Chord (None = no chord). ValueError if unknown."""
    s = symbol.strip()
    if s.upper() in NO_CHORD:
        return None
    return Chord.parse(s)


def parse_chords(text: str, bar_ticks: int) -> ParsedBar:
    out = ParsedBar()
    for tok in _tokens(text):
        if ":" not in tok:
            out.errors.append(f"{tok!r}: 「開始:コード」の形式ではありません（例: 0:C 2:G7）")
            continue
        start, symbol = tok.split(":", 1)
        tick = _start(tok, start, bar_ticks, out)
        if tick is None:
            continue
        try:
            out.chords.append((tick, parse_chord_symbol(symbol)))
        except ValueError:
            out.errors.append(f"{tok!r}: コード {symbol!r} が読めません（例: C, Am, G7, Cmaj7, Dm7b5, D/F#, N.C.）")
    return out


# ----------------------------------------------------------------------------- formatting
def pitch_name(pitch: int, key: Key | None = None) -> str:
    return note_name(pitch, prefer_flats=bool(key and key.prefer_flats))


def fmt_pitched(notes: list[QNote], bar_start: int, key: Key | None = None,
                lyrics: dict[int, str] | None = None) -> str:
    """Notes starting in a bar -> bar text; notes struck together with the same length form one chord token.

    ``lyrics`` (absolute tick -> syllable): written as the fourth field of the first token at that tick.
    """
    groups: dict[tuple[int, int], list[int]] = {}
    for n in notes:
        groups.setdefault((n.tick - bar_start, n.dur), []).append(n.pitch)
    toks = []
    sung: set[int] = set()
    for (t, d), pitches in sorted(groups.items()):
        names = "+".join(pitch_name(p, key) for p in sorted(set(pitches)))
        tok = f"{fmt_quarters(t)}:{names}:{fmt_quarters(d)}"
        syl = (lyrics or {}).get(bar_start + t)
        if syl and t not in sung:
            sung.add(t)
            tok += f":{syl}"
        toks.append(tok)
    return " ".join(toks)


def fmt_drums(hits: list[QDrumHit], bar_start: int) -> str:
    groups: dict[int, list[str]] = {}
    for h in hits:
        groups.setdefault(h.tick - bar_start, [])
        if h.instrument not in groups[h.tick - bar_start]:
            groups[h.tick - bar_start].append(h.instrument)
    order = list(DRUM_GM_NOTES)
    return " ".join(f"{fmt_quarters(t)}:{'+'.join(sorted(g, key=lambda x: order.index(x) if x in order else 99))}"
                    for t, g in sorted(groups.items()))


def chord_label(chord: Chord | None, key: Key | None = None) -> str:
    return "N.C." if chord is None else chord.symbol(key)


def fmt_chords(chart: list[QChord], bar_start: int, bar_ticks: int, key: Key | None = None) -> str:
    """Chords sounding in a bar; a chord held over from the previous bar is repeated at 0."""
    toks = []
    end = bar_start + bar_ticks
    for c in chart:
        if c.tick + c.dur <= bar_start or c.tick >= end:
            continue
        t = max(c.tick, bar_start) - bar_start
        label = chord_label(c.chord, key)
        if toks and toks[-1][1] == label:
            continue
        toks.append((t, label))
    return " ".join(f"{fmt_quarters(t)}:{lab}" for t, lab in toks)
