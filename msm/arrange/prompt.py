"""Prompts for the arrangement request.

The system prompt is static (cached across requests and repair rounds): role, the bar text format,
instrument table and difficulty guide. The user message carries the analysis summary and the request.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..instruments import INSTRUMENTS, NOTATION_LABELS, get_instrument
from ..model import DRUM_GM_NOTES
from ..theory import note_name
from .arrangement import TIME_SIGNATURES
from .context import summarize_analysis

DIFFICULTY_GUIDE: dict[int, tuple[str, str]] = {
    1: ("入門", "全音符・二分音符・四分音符が中心。メロディは単音、伴奏は根音や 2〜3 音の簡単な和音を小節頭に。"
               "ギター/ウクレレはローポジションの開放弦コード、ピアノの左手は根音か 5 度。シンコペーションや 8 分音符の連続は避ける。"),
    2: ("初級", "四分音符と 8 分音符まで。リズムは素直に。ピアノは右手メロディ＋左手の単音/簡単な和音。"
               "ギターは開放弦コードとアルペジオの基本形。ポジション移動は最小限。"),
    3: ("中級", "8 分音符中心で、ときどき 16 分音符やシンコペーション。3〜4 声の和音、分散和音、簡単なベースライン。"),
    4: ("中上級", "16 分音符、分散和音、オブリガート、ポジション移動、テンションコードも可。"),
    5: ("上級", "原曲に近い密度と自由な書法。技巧的なフレーズも可（ただし楽器で実際に演奏できること）。"),
}


@dataclass
class ArrangeRequest:
    """What the user asked for (all optional)."""

    instruction: str = ""  # free text, e.g. "しっとりしたピアノソロに"
    instruments: list[str] = field(default_factory=list)  # instrument ids; empty = Claude chooses
    difficulty: int = 3  # 1..5
    style: str = ""  # e.g. "ボサノバ", "ジャズ", "ロック"
    max_measures: int | None = None  # arrange only the first N bars

    def validate(self) -> None:
        if not 1 <= int(self.difficulty) <= 5:
            raise ValueError("難易度は 1〜5 で指定してください")
        for i in self.instruments:
            get_instrument(i)  # KeyError for unknown ids
        if self.max_measures is not None and self.max_measures < 1:
            raise ValueError("小節数の上限は 1 以上で指定してください")

    def to_dict(self) -> dict:
        return {"instruction": self.instruction, "instruments": list(self.instruments),
                "difficulty": int(self.difficulty), "style": self.style, "max_measures": self.max_measures}


def _instrument_table() -> str:
    rows = ["| id | 楽器 | 実音の音域 | 記譜法 (notation) | 同時発音 |", "|---|---|---|---|---|"]
    for inst in INSTRUMENTS.values():
        if inst.id == "drums":
            rng = "—"
        else:
            lo, hi = inst.playable_range() if inst.is_fretted else inst.range
            rng = f"{note_name(lo)}〜{note_name(hi)}"
            if inst.tunings:
                rng += f"（{inst.tunings[0].label()}）"
        rows.append(f"| {inst.id} | {inst.name} | {rng} | {', '.join(inst.arrangement_notations)} | {inst.max_polyphony} |")
    return "\n".join(rows)


def _difficulty_table() -> str:
    return "\n".join(f"- 難易度 {k}（{lab}）: {text}" for k, (lab, text) in DIFFICULTY_GUIDE.items())


# shared by the arrangement and the composition prompts: output fields from key on
FIELDS_GUIDE = f"""\
- key: 編曲の調（C, Am, F#m, Bb など）。移調する場合は移調後の調。
- time_signature: 拍子（{", ".join(TIME_SIGNATURES)} のいずれか）。tempo: 四分音符／分。
- measures: 小節数。すべてのパートの bars はこの範囲（1〜measures）に書きます。
- chords: 編曲全体のコード進行（コードネームの表示とコード譜に使います）。必ず書いてください。
  bars に小節番号、chords に「開始:コード」をスペース区切りで（例: "0:C 2:G7/B"）。コードは次のコードまで続き、
  コードのない小節は前のコードの続きです。コードなしは N.C.。使えるコードの種類: 長三和音 C, 短三和音 Cm, C7, Cmaj7, Cm7,
  Cm7b5, Cdim, Cdim7, Caug, Csus2, Csus4, C7sus4, C6, Cm6, Cadd9, CmM7、分数コード D/F#。
- parts: パート（譜表）ごとに name（日本語のパート名）, instrument, notation, role, capo, bars。
  - role: melody（主旋律）/ bass（ベースライン）/ harmony（伴奏・和音）/ drums（ドラム）。
  - notation は楽器の対応する記譜法から選びます。コード譜（chords）のパートは bars を空配列にします（コード進行から作られます）。
  - capo: ギター等のカポ位置（使わなければ 0）。カポを使っても音は実音で書きます。
  - bars: {{"bars": 小節番号, "notes": 小節テキスト, "lower": 左手}} の配列。
    bars は "5"、"1-4"、"1-4,9-12" のように書け、同じ内容を繰り返す小節をまとめられます。後に書いた項目が同じ小節の前の内容を置き換えます。
    lower はピアノの大譜表（notation: grand）でだけ使い、左手（ヘ音記号の段）を書きます。右手は notes。ほかのパートでは空文字列。
"""

# the bar text format
BAR_TEXT_GUIDE = f"""\
# 小節テキストの記法
位置と長さは「四分音符いくつ分か」で、小節の頭が 0 です。0, 1, 1.5, 0.25（16 分音符）, 1/3（3 連符）, 4/3, 1+1/3 などと書けます。
最短の音価は 16 分音符（0.25）か 8 分 3 連符（1/3）です。
- 音高のあるパート: 「開始:音高:長さ」をスペース区切り。音高は C4 = 中央のド（MIDI 60）、F#3, Bb5 のように書きます。
  和音は + でつなぎます: 0:C4+E4+G4:2。休符は書きません。小節線をまたぐ長さはタイになります。
  同じ開始位置に別の長さの音を並べてもかまいません（例: 0:C3:4 0:E4:1 1:G4:1）。
  例（4/4）: "0:E4:1 1:D4:0.5 1.5:C4:0.5 2:D4:1 3:E4:1"
- ドラム: 「開始:楽器」。同時の打撃は + でつなぎます。楽器名: {", ".join(DRUM_GM_NOTES)}。
  例（8 ビート）: "0:kick+hihat 0.5:hihat 1:snare+hihat 1.5:hihat 2:kick+hihat 2.5:kick+hihat 3:snare+hihat 3.5:hihat"
- 6/8 拍子では 1 小節が四分音符 3 個分です（8 分音符 = 0.5）。
"""

# instruments, their ranges and notations
INSTRUMENT_GUIDE = f"""\
# 楽器（instrument の id と実音の音域）
{_instrument_table()}
- 音はすべて実音（コンサートピッチ）で書きます。移調楽器（クラリネット、サックス、トランペット）の記譜上の移調や、
  ギター・ベースの 1 オクターブ上の記譜、TAB 譜の運指は自動で付きます。音域を必ず守ってください。
- 同時発音数を超える和音は書かないでください（フルートやサックスは単音）。ピアノの片手は 5 音まで。
"""

# the difficulty levels
DIFFICULTY_SECTION = f"""\
# 難易度
依頼された難易度で、その楽器を弾く人がそのまま演奏できる楽譜にします。
{_difficulty_table()}
"""

# how to write the bars (shared)
WRITING_RULES = f"""\
- 全パートとも 1〜measures の全小節を書きます（休みの小節は書かなくてかまいません）。
- 繰り返しのパターンは範囲でまとめると短く確実に書けます（例: ドラムの基本パターンを "1-16" で書き、フィルの小節だけ後で上書き）。
- 読みやすい楽譜にします: 拍をまたぐ不自然な音価や細かすぎるリズムを避け、メロディとコードが合うようにします。
"""

SYSTEM_PROMPT = f"""\
あなたは経験豊富な編曲家です。音源の自動解析結果をもとに、依頼に沿った編曲を楽譜データとして書きます。
出力は JSON スキーマに従ったデータだけで、ソフトウェアがそれを五線譜・TAB 譜・ドラム譜・コード譜（MusicXML）に変換します。

# 入力について
- 解析結果は自動採譜です。音程の誤検出、余計な音、リズムのずれ、コードの誤りを含むことがあります。
  音楽的に判断して直してください（例: 調に合わない孤立した音、不自然に細かいリズム）。
- 依頼に別の指示がない限り、原曲のメロディがわかる編曲にし、調・拍子・テンポ・小節構成は原曲を基本にします。
- 解析結果にない情報（歌詞、曲の背景）は推測で補わないでください。

# 出力の各項目
- title: 編曲の名前（日本語）。summary: 編曲の要点（日本語で 2〜4 文。どの楽器が何を担当するか、工夫した点）。
{FIELDS_GUIDE}
{BAR_TEXT_GUIDE}
{INSTRUMENT_GUIDE}
{DIFFICULTY_SECTION}
# 書き方
{WRITING_RULES}- 依頼された楽器がこの一覧にない場合は最も近い楽器を使い、summary でそのことに触れます。
"""


def build_user_message(result, request: ArrangeRequest) -> str:
    summary = summarize_analysis(result, request.max_measures)
    lines = [summary, "", "# 編曲の依頼"]
    if request.instruments:
        names = ", ".join(f"{get_instrument(i).name}（{i}）" for i in request.instruments)
        lines.append(f"- 楽器: {names}（すべて使い、それぞれ 1 パート以上にしてください）")
    else:
        lines.append("- 楽器: おまかせ（曲と依頼に合う編成を選んでください）")
    lines.append(f"- 難易度: {request.difficulty}（{DIFFICULTY_GUIDE[int(request.difficulty)][0]}）")
    if request.style:
        lines.append(f"- スタイル: {request.style}")
    if request.max_measures:
        lines.append(f"- 長さ: 解析結果の最初の {request.max_measures} 小節までを編曲してください")
    if request.instruction:
        lines.append(f"- 要望: {request.instruction.strip()}")
    lines.append("")
    lines.append("上の解析結果をもとに、この依頼に沿った編曲を書いてください。")
    return "\n".join(lines)


def build_repair_message(problems: list[str]) -> str:
    body = "\n".join(f"- {p}" for p in problems)
    return ("あなたの編曲データを楽譜に変換したところ、次の問題がありました。\n"
            f"{body}\n\n"
            "問題を直した編曲データ全体を、同じ形式でもう一度出力してください。問題のない部分は変えずに残してください。")


def notation_names() -> str:
    return ", ".join(f"{k}（{v}）" for k, v in NOTATION_LABELS.items())
