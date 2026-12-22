"""Prompts of the composer: the system prompt (static, cached), the request, the writing and revision turns.

The system prompt reuses the arrangement's format guides (bar text, instruments, difficulty), so a
composition is written in exactly the data an arrangement is, plus sections and sung syllables.
:func:`inspiration_of` turns an analysed song into abstract style facts (tempo, groove, harmonic colour,
instrumentation) — never its melody or lyrics — for "compose something in the mood of this song".
"""

from __future__ import annotations

from collections import Counter

from ..arrange.arrangement import DYNAMICS
from ..arrange.prompt import (BAR_TEXT_GUIDE, DIFFICULTY_GUIDE, DIFFICULTY_SECTION, FIELDS_GUIDE, INSTRUMENT_GUIDE,
                              WRITING_RULES)
from ..instruments import get_instrument
from ..score.notation import MeterContext
from ..theory import Chord, Key
from .critique import Critique
from .plan import CompositionPlan
from .request import LYRICS_MODES, ComposeRequest

_FIELDS = (FIELDS_GUIDE.replace("- key: 編曲の調（C, Am, F#m, Bb など）。移調する場合は移調後の調。",
                                "- key: 曲の調（C, Am, F#m, Bb など）。")
           .replace("- chords: 編曲全体のコード進行", "- chords: 曲全体のコード進行"))

COMPOSE_SYSTEM = f"""\
あなたは作曲家です。依頼に沿って、まだ世界にないオリジナル曲を作曲し、演奏できる楽譜データとして書きます。
出力は JSON スキーマに従ったデータだけで、ソフトウェアがそれを五線譜・TAB 譜・ドラム譜・コード譜（MusicXML）と MIDI に変換します。

# 作曲の進め方
作曲は段階を踏んで進めます。各段階で、その段階の形式（JSON）で答えます。
1. 構想: 曲のイメージ、調・拍子・テンポ、セクション構成（小節数・強弱・コード進行の下書き）、曲の核になるモチーフ（動機）、
   楽器の役割、（歌の曲なら）セクションごとの歌詞。
2. 作曲: 構想にしたがって、全パートの全小節を楽譜データとして書きます。
3. 推敲: ソフトウェアが楽譜を点検した結果（メロディとコードのぶつかり、終止、音域、跳躍、モチーフの再現など）を受けて、曲を磨きます。

# 良い曲にするために
- 覚えやすいモチーフ（1〜2 小節）を作り、繰り返し・移高（ゼクエンツ）・リズムの変形で曲全体に展開します。
- メロディは順次進行を中心に、跳躍は効果的な場所に限り、大きく跳躍したら反対方向へ戻します。歌のメロディには息継ぎの休符を入れます。
- 強拍で長く伸ばすメロディの音はコードの構成音（またはテンションの 9th）にし、非和声音（経過音・刺繍音・倚音）は弱拍で解決します。
- フレーズは 2・4・8 小節単位で「問い」と「答え」を作り、セクションの終わりは半終止や全終止で区切ります。
- 曲の頂点（最高音・いちばん強い強弱）はサビや終盤に置き、セクションごとに強弱・音域・伴奏の密度で起伏をつけます。
- 曲は主和音で終わり、最後のメロディは主和音の音（主音が基本）で長く伸ばします（ループする曲の依頼を除く）。
- ベースはコードが変わる拍で根音（分数コードは指定のベース音）を弾き、経過音でなめらかにつなぎます。
- 伴奏はメロディの音域とぶつからないように、メロディの下で和音やリズムを刻みます。
- 既存の曲のメロディ・歌詞・特徴的なフレーズは使わず、オリジナルにしてください。

# 歌詞
歌のパート（voice）の音符には歌詞を付けられます。小節テキストの 4 つ目の項目に、その音で歌う音節を書きます。
  例: "0:E4:1:さ 1:G4:0.5:く 1.5:A4:2.5:ら"
- 日本語はひらがなで、1 つの音符に 1 モーラ（「きゃ」などの拗音は 1 つ、「ん」「っ」「ー」もそれぞれ 1 つ）。
- 英語は 1 つの音符に 1 音節。単語の途中で切るときは前の音節の末尾にハイフン: "0:C4:1:hel- 1:D4:1:lo"
- 1 つの音節を複数の音で歌う（メリスマ）ときは、後の音には歌詞を書きません。
- 歌のパートは単音で書き、言葉のアクセントや区切りが自然になるようにメロディを付けます。

# 出力の各項目（作曲・推敲の段階）
- title: 曲名。summary: 曲の紹介（日本語 2〜4 文。どんな曲か、聴きどころ）。
{_FIELDS}- sections: セクションごとに bar（開始小節）, name（イントロ, Aメロ, Bメロ, サビ, 間奏, アウトロ など）, dynamic（{", ".join(DYNAMICS)}）。
  楽譜にリハーサルマークと強弱記号として表示され、MIDI の音量にも反映されます。最初のセクションは bar: 1。
- notes: 作曲メモ（日本語 2〜4 文）。作曲の段階では工夫した点、推敲の段階では点検結果を受けて直した点（直さなかった指摘はその理由）。

{BAR_TEXT_GUIDE}
{INSTRUMENT_GUIDE}
{DIFFICULTY_SECTION}
# 書き方
{WRITING_RULES}- 構想で決めた構成・コード進行・モチーフを守り、セクションごとに伴奏の形を変えて曲を進めます。
"""


# ----------------------------------------------------------------------------- the request
def plan_message(request: ComposeRequest) -> str:
    """The first turn: the request, asking for the plan."""
    r = request
    lines = ["# 作曲の依頼"]
    lines.append(f"- 曲のイメージ: {r.theme.strip() or 'おまかせ（自由に発想してください）'}")
    if r.genre_label:
        lines.append(f"- ジャンル: {r.genre_label}" + (f"（{r.genre_guide}）" if r.genre_guide else ""))
    else:
        lines.append("- ジャンル: おまかせ（曲のイメージに合うスタイル）")
    ids = r.instrument_ids()
    if ids:
        names = "、".join(f"{get_instrument(i).name}（{i}）" for i in ids)
        lines.append(f"- 編成: {names}。すべて使い、それぞれ 1 パート以上にしてください")
    else:
        lines.append("- 編成: おまかせ（曲に合う編成。2〜4 パート程度）" + ("。歌（voice）を含めてください" if r.sung else ""))
    lines.append(f"- 長さ: {r.measures} 小節（セクションの小節数の合計）")
    lines.append(f"- 調: {r.key.strip() or 'おまかせ'}　拍子: {r.time_signature or 'おまかせ'}　"
                 f"テンポ: {f'{r.tempo:g}' if r.tempo else 'おまかせ'}")
    lines.append(f"- 難易度: {r.difficulty}（{DIFFICULTY_GUIDE[int(r.difficulty)][0]}）")
    if r.lyrics_mode == "write":
        lines.append("- 歌詞: 作詞もお願いします。曲のイメージに合うオリジナルの日本語の歌詞を、歌のセクションごとに書いてください。"
                     "長さはセクションの小節数に収まるように（1 小節に 3〜6 モーラが目安。伸ばす音と息継ぎの休符の余裕を残す）")
    elif r.lyrics_mode == "given":
        lines.append("- 歌詞: 次の歌詞に曲を付けてください。歌詞は変えずにすべて使い、言葉の区切りに合わせてセクションに割り振ります")
        lines.append("```")
        lines.append(r.lyrics.strip())
        lines.append("```")
    else:
        lines.append(f"- 歌詞: {LYRICS_MODES['none']}（lyrics は空配列）")
    if r.motif_bars():
        lines.append("- モチーフ: 次のモチーフ（小節テキスト、| で小節を区切り）を曲の核にしてください: "
                     + " | ".join(r.motif_bars()))
    if r.inspiration.get("facts"):
        lines.append("")
        lines.append("# 参考にする曲の雰囲気")
        lines.append("ユーザーが解析した曲の特徴です。テンポ感・リズム・和声の色合い・編成などの雰囲気だけを参考にし、"
                     "その曲のメロディ・歌詞・特徴的なフレーズは使わずに、別のオリジナル曲を作ってください。")
        lines += [f"- {f}" for f in r.inspiration["facts"]]
    lines.append("")
    lines.append("まず「構想」を出力してください。sections の bars の合計が曲の小節数になります。"
                 "chords は各セクションのコード進行の下書き（1 小節ずつ | で区切る）、motif.bars はモチーフを 1 小節ずつ小節テキストで書きます。")
    return "\n".join(lines)


def write_message(plan: CompositionPlan, request: ComposeRequest, variation: bool = False) -> str:
    """The second turn: write the whole score from the plan."""
    starts = plan.starts()
    sections = "、".join(f"{s.name}（{b} 小節目〜、{s.dynamic}）" for s, b in zip(plan.sections, starts))
    lines = []
    if variation:
        lines.append("同じ構想で、前回とは別の案を作曲してください。モチーフの性格と構成は保ちながら、"
                     "メロディ・リズム・伴奏の形を新しく書き直します。")
    else:
        lines.append("この構想で作曲してください。曲全体の楽譜データを出力します。")
    lines.append(f"- measures: {plan.measures}、調: {plan.key}、拍子: {plan.time_signature}、テンポ: {plan.tempo:g}")
    lines.append(f"- sections: {sections}")
    lines.append("- 構想のモチーフをメロディの核にし、構想のコード進行の下書きをもとに chords を書きます。")
    if request.sung:
        lines.append("- 歌のパートの音符に、構想の歌詞を 1 音符 1 モーラで付けてください（小節テキストの 4 つ目の項目）。")
    lines.append(f"- 難易度 {request.difficulty}（{DIFFICULTY_GUIDE[int(request.difficulty)][0]}）で演奏できる楽譜にします。")
    return "\n".join(lines)


def plan_repair_message(problems: list[str]) -> str:
    body = "\n".join(f"- {p}" for p in problems)
    return f"構想に次の問題がありました。\n{body}\n\n直した構想全体を、同じ形式でもう一度出力してください。"


def revise_message(critique: Critique, problems: list[str], round_no: int = 1) -> str:
    """A revision turn: the check results (and any data problems) go back to Claude."""
    lines = [f"ソフトウェアで楽譜を点検しました（推敲 {round_no} 回目）。総合 {critique.score} 点 / 100（{critique.grade}）。",
             "", "## 点検結果"]
    for c in critique.checks:
        mark = {"good": "◎", "ok": "○", "warn": "△"}.get(c.status, "○")
        lines.append(f"- {mark} {c.label}: {c.detail}")
    findings = critique.findings()
    if findings:
        lines += ["", "## 直してほしい点"] + [f"- {f}" for f in findings]
    data = [p for p in problems if p not in {f for c in critique.checks for f in c.findings}]
    if data:
        lines += ["", "## 楽譜データの問題"] + [f"- {p}" for p in data]
    lines += ["", "これらを踏まえて推敲し、曲全体の楽譜データを同じ形式でもう一度出力してください。",
              "- 良い部分（モチーフ、構成、コード進行の骨格）は保ち、指摘された箇所を中心に直します。",
              "- 意図した表現として残す指摘は、notes にその理由を書いてください。notes には推敲で直した点も書きます。"]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- inspiration
NUMERALS = ("I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII")
QUALITY_MARKS = {"7": "7", "maj7": "maj7", "min7": "7", "hdim7": "ø7", "dim7": "°7", "dim": "°", "aug": "+",
                 "sus2": "sus2", "sus4": "sus4", "6": "6", "min6": "6", "7sus4": "7sus4", "add9": "add9",
                 "minmaj7": "M7"}
FAMILY_JA = {"keyboard": "ピアノ", "organ": "オルガン", "guitar": "ギター", "strings": "弦楽器", "brass": "金管楽器",
             "wind": "木管楽器", "synth": "シンセ", "bass": "ベース", "voice": "歌"}
KIND_JA = {"melody": "メロディ", "bass": "ベース", "harmony": "伴奏", "drums": "ドラム"}


def roman(chord: Chord, key: Key) -> str:
    n = NUMERALS[(chord.root - key.tonic) % 12]
    if chord.info.triad in ("min", "dim"):
        n = n.lower()
    return n + QUALITY_MARKS.get(chord.quality, "")


def inspiration_of(result, title: str = "") -> dict:
    """Abstract style facts of an analysed song (no notes, no lyrics): {"title", "facts": [...]}."""
    from ..arrange.context import measure_count, song_title

    key = result.key
    ts = result.grid.time_signature
    bar = MeterContext.of(ts).bar
    measures = max(1, measure_count(result))
    facts = [f"テンポ: 約 {round(result.grid.quarter_tempo)}（{ts} 拍子）、長さ {measures} 小節",
             f"調: {key.japanese_name}"]
    if any(t.quantize_report.get("swing") for t in result.tracks):
        facts.append("リズム: 跳ねたリズム（スウィング・シャッフル）")
    seq = [c.chord for c in result.chord_chart if c.chord is not None]
    if seq:
        facts.append(f"ハーモニー: コードは 1 小節に約 {len(seq) / measures:.1f} 回変わる")
        colorful = sum(1 for c in seq if len(c.info.intervals) > 3 or c.quality in ("sus2", "sus4"))
        share = colorful / len(seq)
        facts.append("コードの響き: " + (f"セブンスやテンションの響きが多い（{round(share * 100)}%）" if share >= 0.35
                                         else "三和音中心のシンプルな響き"))
        romans = [roman(c, key) for c in seq]
        loops = Counter(tuple(romans[i:i + 4]) for i in range(len(romans) - 3) if len(set(romans[i:i + 4])) >= 3)
        common = [f"{'–'.join(p)}（{n} 回）" for p, n in loops.most_common(2) if n >= 2]
        if common:
            facts.append("よく出るコード進行（度数）: " + "、".join(common))
    drums = [t for t in result.tracks if t.kind == "drums" and t.q_drum_hits]
    if drums:
        hits = drums[0].q_drum_hits
        hh = sum(1 for h in hits if h.instrument in ("hihat", "hihat_open", "ride")) / measures
        kick = sum(1 for h in hits if h.instrument == "kick") / measures
        beat = "16 ビート" if hh >= 12 else "8 ビート" if hh >= 6 else "4 分刻み" if hh >= 3 else "シンプルなリズム"
        facts.append(f"ドラム: {beat}（1 小節にハイハット約 {hh:.0f} 回、キック約 {kick:.0f} 回）")
    else:
        facts.append("ドラム: なし")
    names = []
    for t in result.tracks:
        name = FAMILY_JA.get(t.instrument, "") or KIND_JA.get(t.kind, "")
        if name and name not in names:
            names.append(name)
    if names:
        facts.append("編成（推定）: " + "、".join(names))
    mel = next((t for t in result.tracks if t.kind == "melody" and t.q_notes), None)
    if mel is not None:
        span = max(n.pitch for n in mel.q_notes) - min(n.pitch for n in mel.q_notes)
        density = len(mel.q_notes) / measures
        short = sum(1 for n in mel.q_notes if n.dur <= bar // 8) / len(mel.q_notes)
        feel = "細かい音符の多い" if short > 0.4 else "ゆったりした" if density < 3 else "8 分音符中心の"
        facts.append(f"メロディ: {feel}動き、音域 約 {span} 半音、1 小節に約 {density:.0f} 音")
    return {"title": title or song_title(result), "facts": facts}


__all__ = ["COMPOSE_SYSTEM", "plan_message", "write_message", "plan_repair_message", "revise_message",
           "inspiration_of", "roman"]
