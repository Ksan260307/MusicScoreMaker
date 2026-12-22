"""Claude at the key points of an analysis: ``analyze(..., reviewer=ClaudeReviewer())``.

Two checks while the analysis runs (the third, Claude's touch-up of the finished analysis, is
msm.arrange.refine):

1. instruments — after transcription: which instrument plays each track. Claude reads what was found
   (the stems, each track's range, density and polyphony, the instrument the sound classifier heard with
   its probabilities) and the song's title, and confirms or corrects the instrument family.
2. rhythm — once beats, bars, key and chords are known, before the notes are put on the grid: the tempo
   level (half / double) and the time signature, from the drum pattern, the chord changes and what Claude
   knows about the song.

Claude does not hear the audio. The pipeline makes a change only when Claude is sure of it (instruments:
high or medium confidence; rhythm: high) and keeps every answer on the result (``AnalysisResult.review``).
A failure (no login, a timeout) leaves the analysis as it is; after one, the later checks are skipped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..analysis.timbre import FAMILIES, FAMILY_LABELS
from .claude import DEFAULT_MODEL, EFFORTS, ArrangeError, Generator, make_generator
from .login import BACKENDS, claude_backend
from .text import pitch_name

DEFAULT_EFFORT = "low"  # the analysis waits for these answers
REVIEW_FAMILIES = (*FAMILIES, "voice")
METERS = ("2/4", "3/4", "4/4", "6/8", "12/8")
DRUM_BARS = 8  # bars of drum pattern shown
CHORD_BARS = 24  # bars of chords shown
SEPARATION_TEXT = {
    "demucs": "Demucs（ボーカル・ベース・ドラム・その他の 4 つに分離。その他にはピアノ・ギター・弦・管・シンセなどが混ざる）",
    "builtin-hpss": "簡易分離（打楽器と音程のある音に分けただけ。音程のある楽器はすべて 1 つのトラックに入る）",
    "none": "分離なし（全体を 1 つとして採譜）",
}
FAMILY_TEXT = ("keyboard = ピアノ・エレピ・鍵盤打楽器（ビブラフォン等）, organ = オルガン, guitar = ギター（アコギ・エレキ）, "
               "strings = 弦楽器・ストリングス, brass = 金管, wind = 木管・サックス・笛, synth = シンセ（リード・パッド）, "
               "bass = ベース（エレキ・ウッド・シンセベース）, voice = 歌")
ProgressFn = Callable[[str], None]

INSTRUMENTS_SYSTEM = f"""あなたは経験豊富な採譜者・編曲者です。音声を自動解析している途中で、各トラックをどの楽器が弾いているかを確かめます。

あなたは音を聞けません。手がかりは次のとおりです:
- 曲名（知っている曲なら、その曲の編成についての知識）
- 音源分離の方式と、各トラックの音域・音の数・同時に鳴る音の数・音量
- 音色から機械学習で推定した楽器の確率（ピアノとギターはよく当たるが、バンドの伴奏が混ざったトラックでは外れやすい）

答え方:
- 各トラックの楽器の系統を 1 つ選ぶ: {FAMILY_TEXT}。推定のままでよければ keep。
- confidence: high = 曲を知っていて編成が確か、または数値から明らか / medium = かなり確からしい / low = 推測。
  変えるのは high か medium のときだけ反映されます。迷うなら keep。
- 分離されたボーカル（音源 vocals）はふつう voice、分離されたベース（音源 bass）は bass。
- 「伴奏の最上声」「ベースライン（推定）」は他のトラックから取り出した線です。その楽器自身の一部（ピアノの右手・左手、
  ギターの低音弦など）なら元のトラックと同じ楽器、別の楽器（ベースギターなど）ならその楽器を選ぶ。
- song: 曲を知っていれば曲名・アーティスト・編成を 1 文で。知らなければ空文字（推測で作らない）。
- reason は日本語で短く。summary は 1 文。
"""

INSTRUMENTS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "song": {"type": "string"},
        "summary": {"type": "string"},
        "tracks": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"track": {"type": "string"},
                           "instrument": {"type": "string", "enum": [*REVIEW_FAMILIES, "keep"]},
                           "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                           "reason": {"type": "string"}},
            "required": ["track", "instrument", "confidence", "reason"]}},
    },
    "required": ["song", "summary", "tracks"],
}

RHYTHM_SYSTEM = """あなたは経験豊富な採譜者です。音声を自動解析している途中で、テンポと拍子の読みを確かめます。

自動解析が間違えやすいのは次の 2 つです:
- テンポの倍・半分の取り違え（8 分音符を 1 拍と数える、2 拍を 1 拍と数える）
- 拍子の取り違え（4/4 と 3/4、3/4 と 6/8 など）

あなたは音を聞けません。手がかりは曲名（知っている曲ならそのテンポと拍子）、ドラムのパターン（キック・スネアの位置）、
コードの変わり目、解析の候補の得点です。

答え方:
- tempo: 拍の数え方を半分にする half / そのまま keep / 倍にする double。
- time_signature: keep / 2/4 / 3/4 / 4/4 / 6/8 / 12/8。拍（1 拍の長さ）はそのままで、何拍で 1 小節かが変わります
  （6/8・12/8 は 1 拍が付点 4 分音符の 2 拍子・4 拍子）。
- confidence: high = 曲を知っていてテンポ・拍子が確か、またはドラムやコードから明らか / medium / low。
  変更が反映されるのは high のときだけです。迷うなら keep。
- 例: スネアが 1 小節に 1 回しかなく、テンポが 160 以上 → 半分（スネアが 2・4 拍目に来る読み）が自然なことが多い。
- song: 曲を知っていれば曲名・アーティストとテンポ・拍子の知識を 1 文で。知らなければ空文字（推測で作らない）。
- reason は日本語で短く。
"""

RHYTHM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "song": {"type": "string"},
        "tempo": {"type": "string", "enum": ["half", "keep", "double"]},
        "time_signature": {"type": "string", "enum": ["keep", *METERS]},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
    },
    "required": ["song", "tempo", "time_signature", "confidence", "reason"],
}


@dataclass
class ReviewOptions:
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    backend: str = field(default_factory=claude_backend)
    instruments: bool = True
    rhythm: bool = True

    def validate(self) -> None:
        if self.backend not in (*BACKENDS, "off"):  # off: only a given generator can be used
            raise ValueError(f"backend は {', '.join(BACKENDS)} のいずれかで指定してください")
        if self.effort not in EFFORTS:
            raise ValueError(f"effort は {', '.join(EFFORTS)} のいずれかで指定してください")


class ClaudeReviewer:
    """Asks Claude at the analysis' check points (see the module docstring); the pipeline applies the answers.

    ``title``: the song's title when the source does not carry one (a recording of what a tab played).
    ``make``: builds the generator when the first check runs (instead of ``generator``; default: Claude
    as ``options`` say).
    """

    def __init__(self, options: ReviewOptions | None = None, generator: Generator | None = None,
                 progress: ProgressFn | None = None, title: str = "", make: Callable[[], Generator] | None = None):
        self.options = options or ReviewOptions()
        self._gen = generator
        self._make = make
        self.progress = progress
        self.title = title
        self.error: str | None = None  # why the last check got no answer
        self.unavailable: str | None = None  # Claude cannot be reached: the later checks are skipped
        self.usage: dict[str, int] = {}

    @property
    def model(self) -> str:
        return getattr(self._gen, "model", self.options.model)

    def wants(self, step: str) -> bool:
        return bool(getattr(self.options, step, False))

    # ------------------------------------------------------------------ checks
    def instruments(self, tracks: list, *, source: dict | None = None, separation: str = "",
                    duration: float = 0.0) -> dict | None:
        """{"song", "summary", "tracks": [{"track", "instrument", "confidence", "reason"}]} or None (see ``error``)."""
        text = instruments_message(tracks, self._title(source), separation, duration)
        data = self._ask("楽器", INSTRUMENTS_SYSTEM, text, INSTRUMENTS_SCHEMA)
        if data is None:
            return None
        rows = data.get("tracks") if isinstance(data.get("tracks"), list) else []
        return {"song": _short(data.get("song")), "summary": _short(data.get("summary")),
                "tracks": [r for r in rows if isinstance(r, dict)]}

    def rhythm(self, *, grid, rhythm: dict, tracks: list, chords: list, key=None, source: dict | None = None,
               fixed: tuple[str, ...] = ()) -> dict | None:
        """{"song", "tempo", "time_signature", "confidence", "reason"} or None (see ``error``).

        ``fixed``: what the user set ("tempo", "time_signature"); Claude is told to keep it.
        """
        text = rhythm_message(grid, rhythm, tracks, chords, key, self._title(source), fixed)
        data = self._ask("テンポ・拍子", RHYTHM_SYSTEM, text, RHYTHM_SCHEMA)
        if data is None:
            return None
        return {"song": _short(data.get("song")), "tempo": str(data.get("tempo") or "keep"),
                "time_signature": str(data.get("time_signature") or "keep"),
                "confidence": str(data.get("confidence") or "low"), "reason": _short(data.get("reason"))}

    # ------------------------------------------------------------------ plumbing
    def _title(self, source: dict | None) -> str:
        src = source or {}
        return self.title or str(src.get("title") or src.get("name") or "")

    def _ask(self, what: str, system: str, text: str, schema: dict) -> dict | None:
        self.error = None
        if self.unavailable:
            self.error = self.unavailable
            return None
        say = self.progress or (lambda _m: None)
        try:
            self.options.validate()
            if self._gen is None:
                self._gen = self._make() if self._make else make_generator(self.options.backend, self.options.model,
                                                                           self.options.effort)
        except (ArrangeError, ValueError) as e:
            self.error = self.unavailable = str(e)
            return None
        say(f"Claude に{what}を確認しています…")
        try:
            g = self._gen.generate(system, [{"role": "user", "content": [{"type": "text", "text": text}]}], schema, say)
        except ArrangeError as e:
            self.error = str(e)
            return None
        for k, v in (g.usage or {}).items():
            if isinstance(v, int):
                self.usage[k] = self.usage.get(k, 0) + v
        if g.stop_reason == "refusal":
            self.error = f"Claude が{what}の確認に応じませんでした"
            return None
        try:
            data = json.loads(g.text)
            if not isinstance(data, dict):
                raise ValueError
        except ValueError:
            self.error = f"Claude の答え（{what}）を読み取れませんでした"
            return None
        return data


def _short(v, n: int = 300) -> str:
    return str(v or "").strip()[:n]


# ----------------------------------------------------------------------------- what Claude reads
KIND_TEXT = {"melody": "メロディ（単音）", "bass": "ベース（単音）", "harmony": "伴奏（和音を含む）"}


def _song_lines(title: str, separation: str, duration: float) -> list[str]:
    m, s = divmod(int(round(duration)), 60)
    return ["# 曲", f"タイトル（ファイル名・動画のタイトル）: {title or '（不明）'}", f"長さ: {m} 分 {s} 秒",
            f"音源分離: {SEPARATION_TEXT.get(separation, separation or '不明')}"]


def instruments_message(tracks: list, title: str, separation: str, duration: float) -> str:
    lines = _song_lines(title, separation, duration) + ["", "# トラック"]
    for t in tracks:
        if t.kind == "drums" or not t.notes:
            continue
        st = t.stats
        src = f"音源: {t.stem or '?'}"
        if t.derived:
            src += "（他のトラックから取り出した線）"
        lines.append(f"- track: {t.name} — {t.label} [{KIND_TEXT.get(t.kind, t.kind)}] {src}")
        lo = pitch_name(st.pitch_min) if st.pitch_min is not None else "?"
        hi = pitch_name(st.pitch_max) if st.pitch_max is not None else "?"
        mid = pitch_name(int(round(st.pitch_median))) if st.pitch_median is not None else "?"
        level = f"、音量 {st.rms_db:+.0f} dB" if st.rms_db is not None else ""
        lines.append(f"  音数 {len(t.notes)}（毎秒 {st.notes_per_second:.1f}）、音域 {lo}〜{hi}（中央 {mid}）、"
                     f"同時に鳴る音 平均 {st.mean_polyphony:.1f}{level}、鳴っている割合 {st.active_ratio:.0%}")
        info = t.instrument_info or {}
        if t.instrument and info.get("by") == "stem":
            lines.append(f"  楽器: {FAMILY_LABELS.get(t.instrument, t.instrument)}（分離された {t.stem} のトラック）")
        elif t.instrument and info.get("probs"):
            probs = sorted(info["probs"].items(), key=lambda kv: -kv[1])[:4]
            lines.append("  音色からの推定: " + "、".join(f"{k} {v:.0%}" for k, v in probs)
                         + f"（{info.get('notes', 0)} 音から）")
        else:
            lines.append("  音色からの推定: なし")
    lines += ["", "# 依頼", "各トラックの楽器を、決められた形式で答えてください（すべてのトラックについて）。"]
    return "\n".join(lines)


def drum_pattern(grid, tracks: list, bars: int = DRUM_BARS) -> list[str]:
    """The first bars of kicks, snares and hi-hats, four steps per beat (``K x...|....|x...|....``)."""
    hits = [h for t in tracks if t.kind == "drums" for h in t.drum_hits]
    if not hits:
        return []
    bpb = grid.beats_per_bar
    rows = {"K": [h.time for h in hits if h.instrument == "kick"],
            "S": [h.time for h in hits if h.instrument == "snare"],
            "H": [h.time for h in hits if h.instrument.startswith("hihat") or h.instrument == "ride"]}
    starts = grid.downbeat_times()
    first = int(np.searchsorted(starts, min(h.time for h in hits) - 0.05))
    first = max(0, first - 1)
    out = []
    for b in range(first, min(first + bars, starts.size)):
        cells = {k: ["."] * (bpb * 4) for k in rows}
        b0 = grid.beat_position(starts[b])
        for k, times in rows.items():
            for t in times:
                pos = (grid.beat_position(t) - b0) * 4
                j = int(round(pos))
                if 0 <= j < bpb * 4 and abs(pos - j) < 0.35:
                    cells[k][j] = "x"
        text = "  ".join(f"{k} " + "|".join("".join(c[i * 4:(i + 1) * 4]) for i in range(bpb)) for k, c in cells.items())
        out.append(f"小節 {b + 1}: {text}")
    return out


def chord_bars(grid, chords: list, key=None, bars: int = CHORD_BARS) -> list[str]:
    starts = grid.downbeat_times()
    out = []
    for b in range(min(bars, starts.size)):
        a = starts[b]
        e = starts[b + 1] if b + 1 < starts.size else a + 4 * 60.0 / max(grid.tempo, 1)
        names = []
        for c in chords:
            if c.end > a + 0.05 and c.start < e - 0.05:
                n = c.chord.symbol(key) if c.chord is not None else "N.C."
                if not names or names[-1] != n:
                    names.append(n)
        out.append(" ".join(names) or "-")
    return [" | ".join(f"{i + 1}:{s}" for i, s in enumerate(out))] if out else []


def rhythm_message(grid, rhythm: dict, tracks: list, chords: list, key, title: str,
                   fixed: tuple[str, ...] = ()) -> str:
    ts = grid.time_signature
    unit = "付点 4 分音符" if ts.is_compound else ("4 分音符" if ts.denominator == 4 else f"{ts.denominator} 分音符")
    lines = ["# 曲", f"タイトル（ファイル名・動画のタイトル）: {title or '（不明）'}", "",
             "# 解析の読み", f"テンポ: {grid.tempo:.1f} BPM（1 拍 = {unit}）  拍子: {ts}  小節数: {grid.measure_count}"]
    if key is not None:
        lines.append(f"調: {key.name}")
    cands = rhythm.get("tempo_candidates") or []
    if cands:
        lines.append("テンポの候補（BPM と得点）: " + "、".join(f"{c['bpm']:.0f} ({c['score']:.2f})" for c in cands[:5]))
    meters = {k: v for k, v in (rhythm.get("meter_scores") or {}).items() if str(k).isdigit()}
    if meters:
        lines.append("1 小節の拍数の得点（大きいほど有力）: "
                     + "、".join(f"{k} 拍 {v:.2f}" for k, v in sorted(meters.items(), key=lambda kv: -kv[1])))
    for what, label in (("tempo", "テンポ"), ("time_signature", "拍子")):
        if what in fixed:
            lines.append(f"（{label}は利用者が指定したので keep にすること）")
    pattern = drum_pattern(grid, tracks)
    lines += ["", "# ドラム（1 拍を 4 つに分けた位置。K = キック、S = スネア、H = ハイハット・ライド）"]
    lines += pattern or ["（ドラムなし）"]
    cb = chord_bars(grid, chords, key)
    if cb:
        lines += ["", "# コード（小節ごと）", *cb]
    pitched = [n for t in tracks if t.kind != "drums" and not t.derived for n in t.notes]
    if pitched and grid.beat_times.size > 1:
        per_beat = len(pitched) / max(1, grid.beat_times.size - 1)
        lines += ["", f"# 音の密度: 1 拍あたり平均 {per_beat:.1f} 音（すべてのパート）"]
    lines += ["", "# 依頼", "テンポ（倍・半分）と拍子の読みを確かめ、決められた形式で答えてください。"]
    return "\n".join(lines)


__all__ = ["ClaudeReviewer", "DEFAULT_EFFORT", "INSTRUMENTS_SCHEMA", "INSTRUMENTS_SYSTEM", "METERS", "REVIEW_FAMILIES",
           "RHYTHM_SCHEMA", "RHYTHM_SYSTEM", "ReviewOptions", "chord_bars", "drum_pattern", "instruments_message",
           "rhythm_message"]
