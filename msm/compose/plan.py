"""The composition plan: what Claude decides before writing a note (stage 1).

Title and concept, key / meter / tempo, the form as sections (length, dynamic, chord sketch and the idea
of each), the motif the melody grows from, who plays what, and — for a song — the lyrics per section.
The plan is shown to the user (the song map) and steers the writing stage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..arrange.arrangement import DYNAMICS, NOTATIONS, ROLES, TIME_SIGNATURES
from ..instruments import INSTRUMENTS, get_instrument
from ..theory import Key, TimeSignature
from .request import MAX_MEASURES, ComposeRequest

PLAN_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "曲名"},
        "concept": {"type": "string", "description": "曲のイメージと狙い（日本語 2〜3 文）"},
        "key": {"type": "string", "description": "調（例: C, Am, F#m, Bb）"},
        "time_signature": {"type": "string", "enum": list(TIME_SIGNATURES)},
        "tempo": {"type": "number", "description": "テンポ（四分音符／分）"},
        "style": {"type": "string", "description": "リズム・ノリ・伴奏の方針（日本語 1〜2 文）"},
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "セクション名（例: イントロ, Aメロ, サビ）"},
                    "bars": {"type": "integer", "description": "小節数"},
                    "dynamic": {"type": "string", "enum": list(DYNAMICS)},
                    "chords": {"type": "string", "description": "1 小節ずつ | で区切ったコード（例: C | G/B | Am7 | F G）"},
                    "idea": {"type": "string", "description": "メロディと伴奏の方針（日本語 1 文）"},
                },
                "required": ["name", "bars", "dynamic", "chords", "idea"],
                "additionalProperties": False,
            },
        },
        "motif": {
            "type": "object",
            "properties": {
                "bars": {"type": "array", "items": {"type": "string"},
                         "description": "モチーフ（1〜2 小節）。1 小節ずつ小節テキストで"},
                "description": {"type": "string", "description": "モチーフの性格と、曲中での使い方"},
            },
            "required": ["bars", "description"],
            "additionalProperties": False,
        },
        "parts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "パート名（日本語）"},
                    "instrument": {"type": "string", "enum": list(INSTRUMENTS)},
                    "role": {"type": "string", "enum": list(ROLES)},
                    "notation": {"type": "string", "enum": list(NOTATIONS)},
                    "idea": {"type": "string", "description": "このパートの役割と書き方（日本語 1 文）"},
                },
                "required": ["name", "instrument", "role", "notation", "idea"],
                "additionalProperties": False,
            },
        },
        "lyrics": {
            "type": "array",
            "description": "歌詞（歌のない曲は空配列）。セクションごと",
            "items": {
                "type": "object",
                "properties": {"section": {"type": "string"}, "text": {"type": "string"}},
                "required": ["section", "text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["title", "concept", "key", "time_signature", "tempo", "style", "sections", "motif", "parts",
                 "lyrics"],
    "additionalProperties": False,
}

MEASURE_TOLERANCE = 2  # bars the plan may differ from the requested length (an extra ending, a pickup bar)


@dataclass
class PlanSection:
    name: str
    bars: int
    dynamic: str = "mf"
    chords: str = ""
    idea: str = ""

    def chord_bars(self) -> list[str]:
        """The chord sketch, one entry per bar ("" where the sketch is shorter than the section)."""
        cells = [c.strip() for c in self.chords.split("|")]
        cells = [c for c in cells if c] if self.chords.strip() else []
        return (cells + [""] * self.bars)[: self.bars] if self.bars > 0 else cells


@dataclass
class PlanPart:
    name: str
    instrument: str
    role: str
    notation: str
    idea: str = ""


@dataclass
class CompositionPlan:
    title: str = ""
    concept: str = ""
    key: str = ""
    time_signature: str = "4/4"
    tempo: float = 0.0
    style: str = ""
    sections: list[PlanSection] = field(default_factory=list)
    motif_bars: list[str] = field(default_factory=list)
    motif_description: str = ""
    parts: list[PlanPart] = field(default_factory=list)
    lyrics: list[tuple[str, str]] = field(default_factory=list)  # (section name, text)

    @property
    def measures(self) -> int:
        return sum(max(0, s.bars) for s in self.sections)

    def starts(self) -> list[int]:
        """The first bar (1-based) of every section."""
        out, bar = [], 1
        for s in self.sections:
            out.append(bar)
            bar += max(0, s.bars)
        return out

    def problems(self, request: ComposeRequest | None = None) -> list[str]:
        """What is wrong with the plan (for one repair round); empty when it can be written."""
        out: list[str] = []
        if not self.sections:
            out.append("sections が空です。曲の構成をセクションに分けて書いてください")
        for s in self.sections:
            if s.bars < 1:
                out.append(f"セクション「{s.name}」の小節数 {s.bars} は 1 以上にしてください")
        if self.measures > MAX_MEASURES:
            out.append(f"曲の長さ {self.measures} 小節は長すぎます（{MAX_MEASURES} 小節まで）")
        try:
            key = Key.parse(self.key)
        except ValueError:
            key = None
            out.append(f"調 {self.key!r} が読めません（例: C, Am, F#m, Bb）")
        try:
            TimeSignature.parse(self.time_signature)
        except (ValueError, ZeroDivisionError):
            out.append(f"拍子 {self.time_signature!r} が読めません")
        if not self.parts:
            out.append("parts が空です。楽器と役割を書いてください")
        for p in self.parts:
            if p.instrument not in INSTRUMENTS:
                out.append(f"楽器 {p.instrument!r} は使えません")
        if request is None:
            return out
        if self.sections and abs(self.measures - request.measures) > MEASURE_TOLERANCE:
            out.append(f"sections の小節数の合計が {self.measures} 小節です。依頼は {request.measures} 小節なので、"
                       f"合計が {request.measures} 小節（前後 {MEASURE_TOLERANCE} 小節まで）になるようにしてください")
        have = {p.instrument for p in self.parts}
        missing = [i for i in request.instrument_ids() if i not in have]
        if missing:
            out.append("依頼された楽器のパートがありません: "
                       + ", ".join(f"{get_instrument(i).name}（{i}）" for i in missing))
        if request.sung:
            if "voice" not in have:
                out.append("歌詞を付けるので、歌のパート（instrument: voice, role: melody）を入れてください")
            if not any(text.strip() for _, text in self.lyrics):
                out.append("lyrics が空です。歌のセクションごとに歌詞を書いてください")
        if request.key.strip() and key is not None and key != Key.parse(request.key):
            out.append(f"調は依頼どおり {request.key} にしてください")
        if request.time_signature and self.time_signature != request.time_signature:
            out.append(f"拍子は依頼どおり {request.time_signature} にしてください")
        if request.tempo and abs(float(self.tempo) - float(request.tempo)) > 1:
            out.append(f"テンポは依頼どおり {request.tempo:g} にしてください")
        return out

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        d = asdict(self)
        d["lyrics"] = [{"section": s, "text": t} for s, t in self.lyrics]
        d["motif"] = {"bars": d.pop("motif_bars"), "description": d.pop("motif_description")}
        d["measures"] = self.measures
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CompositionPlan":
        """Lenient reader (Claude's JSON or a saved file): wrong types become defaults."""
        if not isinstance(d, dict):
            raise ValueError("構想は JSON オブジェクトである必要があります")

        def s(v) -> str:
            return v if isinstance(v, str) else ("" if v is None else str(v))

        def num(v, default):
            try:
                return type(default)(v)
            except (TypeError, ValueError):
                return default

        def items(v) -> list[dict]:
            return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []

        motif = d.get("motif") if isinstance(d.get("motif"), dict) else {}
        bars = motif.get("bars")
        return cls(
            title=s(d.get("title")), concept=s(d.get("concept")), key=s(d.get("key")),
            time_signature=s(d.get("time_signature")) or "4/4", tempo=num(d.get("tempo"), 0.0),
            style=s(d.get("style")),
            sections=[PlanSection(s(x.get("name")), num(x.get("bars"), 0), s(x.get("dynamic")) or "mf",
                                  s(x.get("chords")), s(x.get("idea"))) for x in items(d.get("sections"))],
            motif_bars=[s(b) for b in bars if isinstance(b, str)] if isinstance(bars, list) else [],
            motif_description=s(motif.get("description")),
            parts=[PlanPart(s(x.get("name")), s(x.get("instrument")), s(x.get("role")), s(x.get("notation")),
                            s(x.get("idea"))) for x in items(d.get("parts"))],
            lyrics=[(s(x.get("section")), s(x.get("text"))) for x in items(d.get("lyrics"))])


__all__ = ["PLAN_SCHEMA", "CompositionPlan", "PlanSection", "PlanPart", "MEASURE_TOLERANCE"]
