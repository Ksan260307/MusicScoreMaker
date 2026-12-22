"""Checking a composition the way a teacher reads a student's score (stage 3).

Each check looks at one aspect of the written music and gives a score (0..1), a one-line verdict and
concrete findings with bar numbers. The findings go back to Claude for the revision round and are shown
to the user as the "self-review" scorecard.

  harmony   long melody notes on strong beats are chord tones (or a 9th); clashes are listed
  cadence   the piece ends on the tonic, the melody on a tonic-chord note, prepared by V or IV
  range     the melody's span fits the instrument / a singer and the difficulty
  leaps     mostly steps, few large leaps (a singer's line: no leaps beyond an octave)
  rhythm    the melody uses more than one note value; few 16ths at easy levels
  motif     the opening motif comes back (transposed / varied); no long runs of one repeated bar
  climax    the highest note sits in the loudest section or late in the piece; the dynamics vary
  bass      the bass plays the chord's root (or slash bass) where the chord changes
  form      every sung section has a melody, no bar where the whole band is silent
  lyrics    (songs) most melody notes carry a syllable, given lyrics are all set, one mora per note
  score     the score data itself: out of range notes, too many voices ... (compile problems)
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from ..model import QNote
from ..score.notation import MeterContext
from ..theory import Key, note_name

MAX_FINDINGS = 6  # per check
WEIGHTS = {"harmony": 0.18, "cadence": 0.10, "range": 0.08, "leaps": 0.09, "rhythm": 0.08, "motif": 0.12,
           "climax": 0.08, "bass": 0.08, "form": 0.09, "lyrics": 0.10, "score": 0.10}
LABELS = {"harmony": "メロディとコード", "cadence": "終わり方（終止）", "range": "音域", "leaps": "跳躍と流れ",
          "rhythm": "リズムの変化", "motif": "モチーフの展開", "climax": "盛り上がり", "bass": "ベースの支え",
          "form": "構成", "lyrics": "歌詞", "score": "楽譜の整合性"}
GRADES = ((90, "すばらしい"), (80, "とても良い"), (70, "良い"), (55, "まずまず"), (0, "推敲が必要"))
DYNAMIC_LEVEL = {"pp": 0, "p": 1, "mp": 2, "mf": 3, "f": 4, "ff": 5}
INSTRUMENTAL_SECTIONS = ("イントロ", "間奏", "アウトロ", "エンディング", "ソロ", "intro", "interlude", "outro",
                         "ending", "solo", "前奏", "後奏", "ブリッジ（インスト）")
SMALL_KANA = set("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ")
KANA = set(chr(c) for c in range(0x3041, 0x3097)) | set(chr(c) for c in range(0x30A1, 0x30FB)) | {"ー"}


@dataclass
class Check:
    id: str
    label: str
    score: float  # 0..1
    status: str  # good | ok | warn
    detail: str  # one-line verdict (Japanese)
    findings: list[str] = field(default_factory=list)  # concrete problems with bar numbers

    def to_dict(self) -> dict:
        return {"id": self.id, "label": self.label, "score": round(self.score, 3), "status": self.status,
                "detail": self.detail, "findings": list(self.findings)}

    @classmethod
    def from_dict(cls, d: dict) -> "Check":
        return cls(str(d.get("id", "")), str(d.get("label", "")), float(d.get("score") or 0.0),
                   str(d.get("status", "ok")), str(d.get("detail", "")),
                   [str(f) for f in d.get("findings") or []])


@dataclass
class Critique:
    score: int  # 0..100
    grade: str
    checks: list[Check]
    stats: dict = field(default_factory=dict)

    def findings(self, only_warn: bool = True) -> list[str]:
        """'[label] finding' lines of the checks that need work (all checks when only_warn is False)."""
        return [f"[{c.label}] {f}" for c in self.checks if c.status == "warn" or not only_warn for f in c.findings]

    def check(self, cid: str) -> Check | None:
        return next((c for c in self.checks if c.id == cid), None)

    def to_dict(self) -> dict:
        return {"score": self.score, "grade": self.grade, "checks": [c.to_dict() for c in self.checks],
                "stats": dict(self.stats)}

    @classmethod
    def from_dict(cls, d: dict) -> "Critique":
        return cls(int(d.get("score") or 0), str(d.get("grade", "")),
                   [Check.from_dict(c) for c in d.get("checks") or [] if isinstance(c, dict)],
                   dict(d.get("stats") or {}))


def grade_of(score: int) -> str:
    return next(label for floor, label in GRADES if score >= floor)


# ----------------------------------------------------------------------------- helpers
class _Piece:
    """The compiled composition seen as melody, bass, chords and sections."""

    def __init__(self, compiled, plan=None, request=None):
        self.compiled, self.plan, self.request = compiled, plan, request
        self.key: Key = compiled.key
        self.meter = MeterContext.of(compiled.time_signature)
        self.bar = compiled.bar_ticks
        self.beat = self.meter.ticks_per_beat
        self.total = compiled.total_ticks
        self.chart = [c for c in compiled.chart if c.dur > 0]
        self.starts = [c.tick for c in self.chart]
        self.melody_part = next((cp for cp in compiled.parts if cp.track is not None and cp.track.kind == "melody"),
                                None)
        if self.melody_part is None:  # no melody role: the top line of the first pitched part
            self.melody_part = next((cp for cp in compiled.parts if cp.track is not None
                                     and cp.track.kind != "drums" and cp.track.q_notes), None)
        mel = self.melody_part.track.q_notes if self.melody_part else []
        self.melody = _top_line(mel)
        self.lyrics = dict(self.melody_part.track.lyrics) if self.melody_part else {}
        self.instrument = self.melody_part.config.instrument if self.melody_part else ""
        bass_part = next((cp for cp in compiled.parts if cp.track is not None and cp.track.kind == "bass"), None)
        if bass_part is not None:
            self.bass = _bottom_line(bass_part.track.q_notes)
        else:  # the left hand of a grand staff (or a solo's lower track)
            lower = next((cp.lower for cp in compiled.parts if cp.lower is not None and cp.lower.q_notes), None)
            self.bass = _bottom_line(lower.q_notes) if lower is not None else []
        self.sections = list(compiled.sections)  # (tick, name, dynamic)

    def chord_at(self, tick: int):
        i = bisect.bisect_right(self.starts, tick) - 1
        if i < 0:
            return None
        c = self.chart[i]
        return c.chord if tick < c.tick + c.dur else None

    def where(self, tick: int) -> str:
        bar, pos = divmod(tick, self.bar)
        beat, sub = divmod(pos, self.beat)
        return f"小節 {bar + 1} {beat + 1} 拍目" + ("" if sub == 0 else "の裏")

    def section_at(self, tick: int) -> tuple[int, str, str] | None:
        cur = None
        for s in self.sections:
            if s[0] <= tick:
                cur = s
        return cur

    def section_spans(self) -> list[tuple[int, int, str, str]]:
        """(start, end, name, dynamic) — the dynamic carried over from the previous section when empty."""
        out = []
        dyn = "mf"
        for i, (t, name, d) in enumerate(self.sections):
            end = self.sections[i + 1][0] if i + 1 < len(self.sections) else self.total
            dyn = d or dyn
            out.append((t, end, name, dyn))
        return out

    def strong(self, tick: int) -> bool:
        pos = tick % self.bar
        if pos == 0:
            return True
        beats = self.meter.beats_per_bar
        return beats == 4 and pos == 2 * self.beat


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


def _status(score: float, warn: bool) -> str:
    if warn:
        return "warn"
    return "good" if score >= 0.85 else "ok"


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def _name(pitch: int, key: Key) -> str:
    return note_name(pitch, prefer_flats=key.prefer_flats)


def _beats(ticks: int, beat: int) -> str:
    v = ticks / beat
    return f"{v:g}"


# ----------------------------------------------------------------------------- checks
def _harmony(p: _Piece) -> Check:
    considered = clashes = fits = 0
    findings: list[str] = []
    for n in p.melody:
        if n.tick % p.beat or n.dur < p.meter.sub_beat:
            continue
        chord = p.chord_at(n.tick)
        if chord is None:
            continue
        considered += 1
        pcs = set(chord.pitch_classes)
        rel = (n.pitch - chord.root) % 12
        tension = rel == 2 or (rel == 9 and chord.quality in ("maj", "6", "add9", "maj7")) \
            or (rel == 5 and chord.quality in ("min", "min7"))
        if n.pitch % 12 in pcs or tension:
            fits += 1
            continue
        avoid = any((n.pitch - pc) % 12 == 1 for pc in pcs)  # a semitone above a chord tone
        if p.strong(n.tick) and n.dur >= p.beat and avoid:
            clashes += 1
            if len(findings) < MAX_FINDINGS:
                findings.append(f"{p.where(n.tick)}: メロディの {_name(n.pitch, p.key)}（{_beats(n.dur, p.beat)} 拍）"
                                f"がコード {chord.symbol(p.key)} とぶつかります")
    if not considered:
        return Check("harmony", LABELS["harmony"], 0.6, "ok", "拍の頭で長く伸びるメロディの音がありません")
    ratio = fits / considered
    score = _clip((ratio - 0.45) / 0.45) - min(0.5, 0.08 * clashes)
    warn = ratio < 0.65 or clashes >= 2
    if clashes > MAX_FINDINGS:
        findings.append(f"ほか {clashes - MAX_FINDINGS} か所")
    detail = f"拍の頭のメロディの {round(ratio * 100)}% がコードの音" + (f"、ぶつかる音 {clashes} か所" if clashes else "")
    if ratio < 0.65 and not findings:
        findings.append(f"拍の頭のメロディのうちコードの音は {round(ratio * 100)}% だけです。強拍の長い音をコードの構成音にしてください")
    return Check("harmony", LABELS["harmony"], _clip(score), _status(score, warn), detail, findings)


def _cadence(p: _Piece) -> Check:
    findings: list[str] = []
    chords = [c for c in p.chart if c.chord is not None]
    if not chords:
        return Check("cadence", LABELS["cadence"], 0.3, "warn", "コード進行がありません",
                     ["chords（コード進行）を書いてください"])
    last = chords[-1].chord
    key = p.key
    tonic_triad = {key.tonic, (key.tonic + (3 if key.mode == "minor" else 4)) % 12, (key.tonic + 7) % 12}
    ends_tonic = last.root == key.tonic and last.info.triad in ("maj", "min")
    if not ends_tonic:
        findings.append(f"最後のコードが {last.symbol(key)} で、主和音（{key.short_name}）で終わっていません")
    prepared = False
    if len(chords) >= 2:
        prev = chords[-2].chord
        prepared = prev.root in ((key.tonic + 7) % 12, (key.tonic + 5) % 12, (key.tonic + 10) % 12, (key.tonic + 11) % 12)
    mel_ok = False
    if p.melody:
        n = p.melody[-1]
        mel_ok = n.pitch % 12 in tonic_triad and n.end >= p.total - p.bar and n.dur >= p.beat
        if not mel_ok:
            if n.end < p.total - p.bar:
                findings.append(f"メロディが小節 {n.end // p.bar + 1} で終わり、最後の小節まで届いていません")
            elif n.pitch % 12 not in tonic_triad:
                findings.append(f"最後のメロディの音 {_name(n.pitch, key)} が主和音の音ではありません（主音で終わると落ち着きます）")
            else:
                findings.append(f"最後のメロディの音 {_name(n.pitch, key)} が短く（{_beats(n.dur, p.beat)} 拍）、終わった感じが弱いです")
    score = 0.5 * ends_tonic + 0.3 * mel_ok + 0.2 * prepared
    if ends_tonic and mel_ok:
        detail = "主和音で終わり、メロディも落ち着いて終わります" + ("（属和音から解決）" if prepared else "")
    else:
        detail = "終わり方が不安定です"
    loop = bool(p.request and getattr(p.request, "genre", "") == "game")
    return Check("cadence", LABELS["cadence"], score, _status(score, score < 0.5 and not loop), detail, findings)


def _range(p: _Piece) -> Check:
    if not p.melody:
        return Check("range", LABELS["range"], 0.0, "warn", "メロディがありません", ["メロディのパートを書いてください"])
    lo = min(n.pitch for n in p.melody)
    hi = max(n.pitch for n in p.melody)
    span = hi - lo
    level = int(getattr(p.request, "difficulty", 3) or 3)
    voice = p.instrument == "voice"
    limit = (12 if level <= 2 else 17 if level <= 4 else 19) if voice else (19 if level <= 2 else 24 if level <= 4 else 31)
    findings: list[str] = []
    score = 1.0
    if span > limit:
        score -= min(0.7, (span - limit) * 0.1)
        findings.append(f"メロディの音域が {_name(lo, p.key)}〜{_name(hi, p.key)}（{span} 半音）で広すぎます"
                        f"（目安は {limit} 半音まで）")
    if span < 5:
        score -= 0.5
        findings.append(f"メロディの音域が {span} 半音しかなく単調です。サビなどで音域を広げてください")
    if voice:
        high = [n for n in p.melody if n.pitch > 79]
        low = [n for n in p.melody if n.pitch < 53]
        if high and len(high) > len(p.melody) * 0.15:
            score -= 0.2
            findings.append(f"G5 より高い音が {len(high)} 個あり、歌うには高い音が続きます")
        if low and len(low) > len(p.melody) * 0.15:
            score -= 0.2
            findings.append(f"F3 より低い音が {len(low)} 個あり、歌うには低い音が続きます")
    detail = f"{_name(lo, p.key)}〜{_name(hi, p.key)}（{span} 半音）"
    return Check("range", LABELS["range"], _clip(score), _status(score, bool(findings)), detail, findings)


def _leaps(p: _Piece) -> Check:
    mel = p.melody
    pairs = [(a, b) for a, b in zip(mel, mel[1:]) if b.tick - a.end < p.bar]  # within a phrase
    if len(pairs) < 4:
        return Check("leaps", LABELS["leaps"], 0.6, "ok", "メロディの音が少なく判定できません")
    voice = p.instrument == "voice"
    big_limit = 9 if voice else 12
    steps = sum(1 for a, b in pairs if abs(b.pitch - a.pitch) <= 2)
    big = [(a, b) for a, b in pairs if abs(b.pitch - a.pitch) > big_limit]
    huge = [(a, b) for a, b in pairs if abs(b.pitch - a.pitch) > 12]
    step_ratio = steps / len(pairs)
    big_ratio = len(big) / len(pairs)
    findings = [f"{p.where(b.tick)}: {_name(a.pitch, p.key)}→{_name(b.pitch, p.key)} の大きな跳躍"
                f"（{abs(b.pitch - a.pitch)} 半音）" for a, b in big[:MAX_FINDINGS]]
    if step_ratio < 0.3:
        findings.append(f"順次進行（2 半音以内の動き）が {round(step_ratio * 100)}% しかなく、なめらかさに欠けます")
    score = _clip(0.4 + step_ratio) - min(0.6, big_ratio * 6)
    warn = step_ratio < 0.3 or big_ratio > 0.06 or (voice and bool(huge))
    detail = f"順次進行 {round(step_ratio * 100)}%、大きな跳躍 {len(big)} 回"
    return Check("leaps", LABELS["leaps"], _clip(score), _status(score, warn), detail, findings if warn else [])


def _rhythm(p: _Piece) -> Check:
    mel = p.melody
    if len(mel) < 4:
        return Check("rhythm", LABELS["rhythm"], 0.5, "ok", "メロディの音が少なく判定できません")
    counts: dict[int, int] = {}
    for n in mel:
        counts[n.dur] = counts.get(n.dur, 0) + 1
    share = max(counts.values()) / len(mel)
    findings: list[str] = []
    score = 1.0 if share <= 0.6 else _clip(1.0 - (share - 0.6) * 2.7)
    if len(counts) == 1:
        score = 0.1
        findings.append("メロディがすべて同じ音価です。長い音と短い音を組み合わせてください")
    elif share > 0.85:
        findings.append(f"メロディの {round(share * 100)}% が同じ音価で、リズムが単調です")
    level = int(getattr(p.request, "difficulty", 3) or 3)
    sub = p.meter.sub_beat
    fast = sum(1 for n in mel if n.dur < sub or n.tick % sub)
    if level <= 2 and fast > len(mel) * 0.1:
        score -= 0.3
        findings.append(f"難易度 {level} にしては細かい音符（16 分音符など）が {fast} 個あります")
    detail = f"音価 {len(counts)} 種類、最も多い音価が {round(share * 100)}%"
    return Check("rhythm", LABELS["rhythm"], _clip(score), _status(score, bool(findings)), detail, findings)


def _intervals(notes: list[QNote]) -> list[int]:
    return [b.pitch - a.pitch for a, b in zip(notes, notes[1:])]


def _motif_notes(p: _Piece) -> tuple[list[QNote], str]:
    plan = p.plan
    if plan is not None and plan.motif_bars:
        from ..arrange.text import parse_pitched

        notes: list[QNote] = []
        for i, text in enumerate(plan.motif_bars[:2]):
            parsed = parse_pitched(text, p.bar)
            notes += [QNote(i * p.bar + t, d, pitch) for t, d, pitch in parsed.notes]
        notes = _top_line(notes)
        if len(notes) >= 3:
            return notes, "構想のモチーフ"
    return p.melody[:5], "冒頭のモチーフ"


def _motif(p: _Piece) -> Check:
    mel = p.melody
    motif, what = _motif_notes(p)
    if len(mel) < 8 or len(motif) < 3:
        return Check("motif", LABELS["motif"], 0.5, "ok", "メロディが短く判定できません")
    k = min(len(motif) - 1, 4)
    pattern = _intervals(motif)[:k]
    ivs = _intervals(mel)
    hits: list[int] = []
    i = 0
    while i + k <= len(ivs):
        window = ivs[i:i + k]
        exact = window == pattern
        similar = all(abs(a - b) <= 1 and (a > 0) == (b > 0) and (a < 0) == (b < 0) for a, b in zip(window, pattern))
        if exact or similar:
            hits.append(mel[i].tick)
            i += k
        else:
            i += 1
    uses = len(hits)
    findings: list[str] = []
    if uses == 0:
        findings.append(f"{what}がメロディに出てきません。モチーフを曲の要所（各セクションの頭やサビ）で使ってください")
    elif uses == 1:
        findings.append(f"{what}が 1 回しか出てきません。繰り返し・移高・リズムの変形で曲中に何度か戻してください")
    # long runs of one and the same melody bar
    bars: dict[int, list] = {}
    for n in mel:
        bars.setdefault(n.tick // p.bar, []).append((n.tick % p.bar, n.dur, n.pitch))
    run_start, run_len, worst = 0, 1, (0, 1)
    for b in range(1, p.compiled.measures):
        same = bars.get(b) and bars.get(b) == bars.get(b - 1)
        run_len = run_len + 1 if same else 1
        run_start = run_start if same else b
        if run_len > worst[1]:
            worst = (run_start, run_len)
    if worst[1] >= 4:
        findings.append(f"小節 {worst[0] + 1}〜{worst[0] + worst[1]} が同じ 1 小節の繰り返しです。変化を付けてください")
    score = _clip(0.35 + 0.25 * min(uses, 3)) - (0.3 if worst[1] >= 4 else 0)
    places = "、".join(f"小節 {t // p.bar + 1}" for t in hits[:6])
    detail = f"{what}が {uses} 回登場" + (f"（{places}）" if places else "")
    return Check("motif", LABELS["motif"], _clip(score), _status(score, bool(findings)), detail, findings)


def _climax(p: _Piece) -> Check:
    if not p.melody:
        return Check("climax", LABELS["climax"], 0.0, "warn", "メロディがありません")
    top = max(n.pitch for n in p.melody)
    first = next(n for n in p.melody if n.pitch == top)
    spans = p.section_spans()
    findings: list[str] = []
    if spans:
        loud = max(DYNAMIC_LEVEL.get(d, 3) for _, _, _, d in spans)
        at = next((s for s in spans if s[0] <= first.tick < s[1]), None)
        in_loud = at is not None and DYNAMIC_LEVEL.get(at[3], 3) == loud
        levels = {DYNAMIC_LEVEL.get(d, 3) for _, _, _, d in spans}
        flat = len(spans) >= 3 and len(levels) == 1
    else:
        in_loud, flat, at = False, False, None
    late = first.tick >= p.total * 0.4
    score = 1.0 if in_loud else 0.75 if late else 0.35
    where = f"小節 {first.tick // p.bar + 1}" + (f"（{at[2]}）" if at and at[2] else "")
    if not in_loud and not late:
        findings.append(f"最高音 {_name(top, p.key)} が {where} で早く出てしまい、後半の盛り上がりが弱まります")
    if flat:
        score -= 0.3
        findings.append("すべてのセクションが同じ強弱です。セクションごとに強弱を変えて起伏を付けてください")
    if not spans:
        score -= 0.2
    detail = f"最高音 {_name(top, p.key)} は {where}"
    return Check("climax", LABELS["climax"], _clip(score), _status(score, bool(findings)), detail, findings)


def _bass(p: _Piece) -> Check | None:
    if not p.bass:
        return None
    changes = [c for c in p.chart if c.chord is not None]
    if not changes:
        return None
    by_tick = sorted(p.bass, key=lambda n: n.tick)
    ticks = [n.tick for n in by_tick]
    ok = 0
    misses: list[str] = []
    for c in changes:
        i = bisect.bisect_left(ticks, c.tick)
        got = by_tick[i] if i < len(by_tick) and by_tick[i].tick < c.tick + p.beat else None
        if got is None:  # a note held into the change counts too
            j = bisect.bisect_left(ticks, c.tick) - 1
            if j >= 0 and by_tick[j].end > c.tick:
                got = by_tick[j]
        want = c.chord.bass if c.chord.bass is not None else c.chord.root
        if got is not None and got.pitch % 12 in (want, c.chord.root):
            ok += 1
        elif len(misses) < MAX_FINDINGS:
            have = _name(got.pitch, p.key) if got is not None else "なし"
            misses.append(f"{p.where(c.tick)}: コード {c.chord.symbol(p.key)} の変わり目でベースが {have}")
    ratio = ok / len(changes)
    score = _clip((ratio - 0.3) / 0.6)
    warn = ratio < 0.6
    return Check("bass", LABELS["bass"], score, _status(score, warn),
                 f"コードの変わり目の {round(ratio * 100)}% で根音", misses if warn else [])


def _form(p: _Piece) -> Check:
    findings: list[str] = []
    score = 1.0
    spans = p.section_spans()
    if not spans:
        score -= 0.3
        findings.append("sections（セクションと強弱）がありません。リハーサルマークになるので書いてください")
    sounding: set[int] = set()
    for cp in p.compiled.parts:
        for t in (cp.track, cp.lower):
            if t is None:
                continue
            for n in t.q_notes:
                sounding.update(range(n.tick // p.bar, (max(n.tick, n.end - 1)) // p.bar + 1))
            for h in t.q_drum_hits:
                sounding.add(h.tick // p.bar)
    if p.chart and any(c.chord is not None for c in p.chart) and any(cp.track is None for cp in p.compiled.parts):
        sounding.update(range(p.compiled.measures))  # a chord chart plays every bar
    silent = [b for b in range(p.compiled.measures) if b not in sounding]
    if silent:
        score -= min(0.5, 0.15 * len(silent))
        findings.append("全パートが休みの小節があります: " + "、".join(f"小節 {b + 1}" for b in silent[:8]))
    mel_bars = {n.tick // p.bar for n in p.melody}
    for start, end, name, _ in spans:
        if any(w in name.lower() for w in INSTRUMENTAL_SECTIONS):
            continue
        bars = range(start // p.bar, max(start // p.bar + 1, end // p.bar))
        empty = [b for b in bars if b not in mel_bars]
        run = longest_run(empty)
        if run >= 4 or (len(bars) and len(empty) == len(bars)):
            score -= 0.2
            findings.append(f"セクション「{name}」（小節 {start // p.bar + 1}〜）でメロディが {len(empty)} 小節休んでいます")
    if p.plan is not None and p.plan.measures and abs(p.plan.measures - p.compiled.measures) > 0:
        findings.append(f"小節数が構想（{p.plan.measures} 小節）と違います（{p.compiled.measures} 小節）")
        score -= 0.1
    names = " → ".join(f"{name or '—'}" for _, _, name, _ in spans) if spans else "セクションなし"
    return Check("form", LABELS["form"], _clip(score), _status(score, bool(findings)), names, findings)


def longest_run(bars: list[int]) -> int:
    best = run = 0
    prev = None
    for b in bars:
        run = run + 1 if prev is not None and b == prev + 1 else 1
        best = max(best, run)
        prev = b
    return best


def _mora(text: str) -> int:
    return sum(1 for ch in text if ch in KANA and ch not in SMALL_KANA)


def _normalize(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum() or ch in KANA).lower()


def _lyrics(p: _Piece) -> Check | None:
    req = p.request
    if req is None or not getattr(req, "sung", False):
        return None
    if not p.melody:
        return Check("lyrics", LABELS["lyrics"], 0.0, "warn", "メロディがありません")
    spans = p.section_spans()
    sung_notes = [n for n in p.melody
                  if not any(s[0] <= n.tick < s[1] and any(w in s[2].lower() for w in INSTRUMENTAL_SECTIONS)
                             for s in spans)]
    with_text = [n for n in sung_notes if n.tick in p.lyrics]
    coverage = len(with_text) / len(sung_notes) if sung_notes else 0.0
    findings: list[str] = []
    score = _clip((coverage - 0.3) / 0.5)
    if coverage < 0.6:
        findings.append(f"歌のセクションのメロディのうち歌詞が付いた音は {round(coverage * 100)}% です。"
                        "メロディの音符に歌詞（4 つ目の項目）を付けてください")
    crowded = [t for t, syl in p.lyrics.items() if _mora(syl) > 2]
    if crowded:
        score -= min(0.4, 0.05 * len(crowded))
        ex = "、".join(f"{p.where(t)}「{p.lyrics[t]}」" for t in sorted(crowded)[:4])
        findings.append(f"1 つの音符に 3 モーラ以上を詰めた歌詞が {len(crowded)} か所あります（{ex}）。1 音符 1 モーラにしてください")
    if req.lyrics_mode == "given" and req.lyrics.strip():
        given = _normalize(req.lyrics)
        sung = _normalize("".join(p.lyrics[t].rstrip("-") for t in sorted(p.lyrics)))
        matched = sum(b.size for b in SequenceMatcher(None, given, sung, autojunk=False).get_matching_blocks())
        set_ratio = matched / len(given) if given else 1.0
        score = min(score, _clip((set_ratio - 0.4) / 0.5))
        if set_ratio < 0.85:
            findings.append(f"指定された歌詞のうちメロディに乗っているのは約 {round(set_ratio * 100)}% です。歌詞をすべて使ってください")
        detail = f"歌詞の付いた音 {round(coverage * 100)}%、指定の歌詞の {round(set_ratio * 100)}% を使用"
    else:
        detail = f"歌詞の付いた音 {round(coverage * 100)}%（{len(p.lyrics)} 音節）"
    return Check("lyrics", LABELS["lyrics"], _clip(score), _status(score, bool(findings)), detail, findings)


def _score_data(p: _Piece) -> Check:
    problems = p.compiled.problems
    score = _clip(1.0 - 0.12 * len(problems) - 0.2 * len(p.compiled.errors))
    detail = "問題なし" if not problems else f"楽譜データの問題 {len(problems)} 件"
    return Check("score", LABELS["score"], score, _status(score, bool(problems)), detail, problems[:MAX_FINDINGS])


# ----------------------------------------------------------------------------- critique
def critique(compiled, plan=None, request=None) -> Critique:
    """Check a compiled composition (msm.arrange.arrangement.CompiledArrangement)."""
    p = _Piece(compiled, plan, request)
    checks = [c for c in (_harmony(p), _cadence(p), _range(p), _leaps(p), _rhythm(p), _motif(p), _climax(p),
                          _bass(p), _form(p), _lyrics(p), _score_data(p)) if c is not None]
    total_w = sum(WEIGHTS[c.id] for c in checks)
    score = round(100 * sum(WEIGHTS[c.id] * c.score for c in checks) / total_w) if total_w else 0
    mel = p.melody
    stats = {
        "measures": compiled.measures, "key": compiled.key.name, "time_signature": str(compiled.time_signature),
        "tempo": round(compiled.tempo, 1), "parts": len(compiled.parts),
        "melody_notes": len(mel),
        "melody_range": [_name(min(n.pitch for n in mel), p.key), _name(max(n.pitch for n in mel), p.key)] if mel else [],
        "chords": len([c for c in compiled.chart if c.chord is not None]),
        "distinct_chords": len({c.chord.symbol(p.key) for c in compiled.chart if c.chord is not None}),
        "syllables": len(p.lyrics),
    }
    return Critique(score, grade_of(score), checks, stats)


__all__ = ["Check", "Critique", "critique", "grade_of", "LABELS", "WEIGHTS"]
