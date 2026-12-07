"""The analysis as Claude reads it: song facts, chord progression and every track as bar text.

Consecutive identical bars are folded into ranges (``5-8: ...``) and empty bars are left out, so the
summary of a typical song stays a few thousand tokens. Only the musical content is included — never
local file paths.
"""

from __future__ import annotations

import math

from ..score.notation import MeterContext
from ..theory import Key
from .text import fmt_chords, fmt_drums, fmt_pitched, pitch_name

KIND_ORDER = {"melody": 0, "bass": 1, "harmony": 2, "drums": 3}
KIND_NAMES = {"melody": "メロディ", "bass": "ベース", "harmony": "伴奏", "drums": "ドラム"}
DEFAULT_BUDGET = 60_000  # characters of bar text (≈ 25k tokens)
AUDIO_EXTENSIONS = {"mp3", "wav", "flac", "ogg", "m4a", "aac", "mp4", "mid", "midi", "webm", "mkv", "opus", "json"}


def song_title(result) -> str:
    name = str((result.source or {}).get("title") or (result.source or {}).get("name") or "")
    for sep in ("/", "\\"):
        name = name.rsplit(sep, 1)[-1]
    if "." in name and name.rsplit(".", 1)[-1].lower() in AUDIO_EXTENSIONS:
        name = name.rsplit(".", 1)[0]
    return name or "（無題）"


def measure_count(result) -> int:
    bar = MeterContext.of(result.grid.time_signature).bar
    end = 0
    for t in result.tracks:
        end = max([end] + [n.end for n in t.q_notes] + [h.tick + 1 for h in t.q_drum_hits])
    return max(result.grid.measure_count, math.ceil(end / bar)) if end else result.grid.measure_count


def _fold(lines: list[tuple[int, str]]) -> list[str]:
    """[(bar, text)] -> 'bar: text' lines, consecutive identical bars folded into ranges."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and lines[j + 1][1] == lines[i][1] and lines[j + 1][0] == lines[j][0] + 1:
            j += 1
        bars = str(lines[i][0]) if i == j else f"{lines[i][0]}-{lines[j][0]}"
        out.append(f"{bars}: {lines[i][1]}")
        i = j + 1
    return out


def _track_lines(track, measures: int, bar: int, key: Key) -> list[str]:
    rows: list[tuple[int, str]] = []
    if track.kind == "drums":
        per_bar: dict[int, list] = {}
        for h in track.q_drum_hits:
            per_bar.setdefault(h.tick // bar, []).append(h)
        for b in range(measures):
            if b in per_bar:
                rows.append((b + 1, fmt_drums(per_bar[b], b * bar)))
    else:
        per_bar = {}
        for n in track.q_notes:
            per_bar.setdefault(n.tick // bar, []).append(n)
        for b in range(measures):
            if b in per_bar:
                rows.append((b + 1, fmt_pitched(per_bar[b], b * bar, key)))
    return _fold(rows)


def _track_header(track, key: Key) -> str:
    label = track.label or track.name
    kind = KIND_NAMES.get(track.kind, track.kind)
    head = f"## {kind}「{label}」（track: {track.name}"
    if track.derived:
        head += "、他のトラックから抽出"
    head += "）"
    if track.kind == "drums":
        return head + f" {len(track.q_drum_hits)} 打"
    pitches = [n.pitch for n in track.q_notes]
    if pitches:
        head += f" {len(pitches)} 音、音域 {pitch_name(min(pitches), key)}〜{pitch_name(max(pitches), key)}"
        poly = track.stats.mean_polyphony or 0
        if poly >= 1.3:
            head += f"、平均 {poly:.1f} 音の和音"
    return head


def summarize_analysis(result, max_measures: int | None = None, budget: int = DEFAULT_BUDGET) -> str:
    """Markdown-like text for the prompt (Japanese headings, bar text bodies)."""
    ts = result.grid.time_signature
    meter = MeterContext.of(ts)
    bar = meter.bar
    total_measures = measure_count(result)
    measures = min(total_measures, max_measures) if max_measures else total_measures
    key = result.key
    lines = ["# 解析結果（自動採譜のため、音程・リズム・コードに誤りを含むことがあります）",
             f"曲名: {song_title(result)}",
             f"調: {key.name}（{key.japanese_name}）  推定の確からしさ {result.key_confidence:.2f}"]
    others = [k for k, _ in result.key_candidates if k != key.name][:2]
    if others:
        lines[-1] += f"  他の候補: {', '.join(others)}"
    lines.append(f"拍子: {ts}（1 小節 = 四分音符 {ts.quarters_per_bar:g} 個分）")
    lines.append(f"テンポ: 四分音符 = {result.grid.quarter_tempo:.0f}")
    excerpt = f"（全 {total_measures} 小節のうち最初の {measures} 小節）" if measures < total_measures else ""
    lines.append(f"小節数: {measures}{excerpt}")
    lines.append("記法: 各行「小節: 小節テキスト」。範囲「5-8:」は同じ内容が続く小節、書かれていない小節は休み。")

    sections: list[tuple[str, list[str]]] = []
    if any(c.chord is not None for c in result.chord_chart):
        rows = [(b + 1, fmt_chords(result.chord_chart, b * bar, bar, key)) for b in range(measures)]
        sections.append(("## コード進行（開始:コード）", _fold([r for r in rows if r[1]])))
    else:
        sections.append(("## コード進行", ["（コードは検出されませんでした）"]))
    for t in sorted(result.tracks, key=lambda t: (KIND_ORDER.get(t.kind, 9), t.derived)):
        body = _track_lines(t, measures, bar, key)
        if not body:
            continue
        sections.append((_track_header(t, key), body))

    used = 0
    out = list(lines)
    for head, body in sections:
        out.append("")
        out.append(head)
        size = sum(len(x) + 1 for x in body)
        if used + size <= budget:
            out.extend(body)
            used += size
            continue
        kept = []
        for row in body:
            if used + len(row) + 1 > budget:
                break
            kept.append(row)
            used += len(row) + 1
        out.extend(kept)
        last = kept[-1].split(":", 1)[0].split("-")[-1] if kept else "0"
        out.append(f"（長いため以降を省略。{last} 小節まで記載）" if kept else "（長いため省略）")
    return "\n".join(out)
