"""A scripted stand-in for Claude composing a small song (no network): the plan, a draft with a few
flaws the checks should find, and a revision that fixes them."""

from __future__ import annotations

import copy
import json

from msm.arrange import Generation

PLAN = {
    "title": "朝の光",
    "concept": "雨上がりの朝、窓から差しこむ光のような曲。静かに始まり、サビで視界が開けるように明るく広がります。",
    "key": "C", "time_signature": "4/4", "tempo": 96,
    "style": "ピアノの分散和音を中心に、サビでドラムが入って 8 ビートで前へ進む",
    "sections": [
        {"name": "イントロ", "bars": 2, "dynamic": "mp", "chords": "C | G", "idea": "ピアノだけでモチーフを予告"},
        {"name": "Aメロ", "bars": 4, "dynamic": "mp", "chords": "C | Am | F | G", "idea": "語るように低めの音域で"},
        {"name": "Bメロ", "bars": 4, "dynamic": "mf", "chords": "Am | Em | F | G", "idea": "少しずつ上昇してサビを準備"},
        {"name": "サビ", "bars": 4, "dynamic": "f", "chords": "F | G | Em Am | Dm G", "idea": "モチーフを高い音域で"},
        {"name": "アウトロ", "bars": 2, "dynamic": "p", "chords": "C | C", "idea": "静かに主和音で終わる"},
    ],
    "motif": {"bars": ["0:E4:1 1:G4:1 2:A4:1 3:G4:1"], "description": "ミ・ソ・ラ・ソの上がって戻る動き。サビで 1 オクターブ上"},
    "parts": [
        {"name": "歌", "instrument": "voice", "role": "melody", "notation": "staff", "idea": "メロディと歌詞"},
        {"name": "ピアノ", "instrument": "piano", "role": "harmony", "notation": "grand", "idea": "分散和音と根音"},
        {"name": "ドラム", "instrument": "drums", "role": "drums", "notation": "percussion", "idea": "サビだけ 8 ビート"},
    ],
    "lyrics": [{"section": "Aメロ", "text": "あさのひかりが まどをてらす"},
               {"section": "Bメロ", "text": "きのうのあめは もうやんだ"},
               {"section": "サビ", "text": "あるきだそう あたらしいみちを"}],
}

CHORDS = [
    ("1", "0:C"), ("2", "0:G"),
    ("3", "0:C"), ("4", "0:Am"), ("5", "0:F"), ("6", "0:G"),
    ("7", "0:Am"), ("8", "0:Em"), ("9", "0:F"), ("10", "0:G"),
    ("11", "0:F"), ("12", "0:G"), ("13", "0:Em 2:Am"), ("14", "0:Dm 2:G"),
    ("15-16", "0:C"),
]

# voice: Aメロ (3-6), Bメロ (7-10), サビ (11-14), last note in bar 15
VOICE = [
    ("3", "0:E4:1:あ 1:G4:1:さ 2:A4:1:の 3:G4:1:ひ"),
    ("4", "0:E4:1:か 1:C4:1:り 2:E4:2:が"),
    ("5", "0:F4:1:ま 1:A4:1:ど 2:C5:1:を 3:A4:1:て"),
    ("6", "0:G4:2:ら 2:D4:2:す"),
    ("7", "0:E4:1:き 1:A4:1:の 2:B4:1:う 3:A4:1:の"),
    ("8", "0:G4:2:あ 2:B4:2:め"),
    ("9", "0:A4:1:は 1:C5:1:も 2:A4:1:う 3:F4:1:や"),
    ("10", "0:G4:2:ん 2:B4:2:だ"),
    ("11", "0:A4:1:あ 1:C5:1:る 2:D5:1:き 3:C5:1:だ"),
    ("12", "0:B4:2:そ 2:D5:2:う"),
    ("13", "0:E5:1:あ 1:G5:1:た 2:A5:1:ら 3:G5:1:し"),
    ("14", "0:F5:1:い 1:D5:1:み 2:B4:1:ち 3:D5:1:を"),
    ("15", "0:C5:4"),
]

PIANO = [
    ("1", "0:E4+G4+C5:2 2:E4+G4+C5:2", "0:C3:4"),
    ("2", "0:D4+G4+B4:2 2:D4+G4+B4:2", "0:G2:4"),
    ("3", "0:C4+E4:4", "0:C3:2 2:G3:2"),
    ("4", "0:C4+E4:4", "0:A2:2 2:E3:2"),
    ("5", "0:C4+F4:4", "0:F2:2 2:C3:2"),
    ("6", "0:B3+D4:4", "0:G2:2 2:D3:2"),
    ("7", "0:C4+E4:4", "0:A2:2 2:E3:2"),
    ("8", "0:B3+E4:4", "0:E2:2 2:B2:2"),
    ("9", "0:C4+F4:4", "0:F2:2 2:C3:2"),
    ("10", "0:B3+D4:4", "0:G2:2 2:D3:2"),
    ("11", "0:F4+A4:2 2:F4+A4:2", "0:F2:4"),
    ("12", "0:G4+B4:2 2:G4+B4:2", "0:G2:4"),
    ("13", "0:G4+B4:2 2:A4+C5:2", "0:E2:2 2:A2:2"),
    ("14", "0:F4+A4:2 2:G4+B4:2", "0:D2:2 2:G2:2"),
    ("15-16", "0:E4+G4+C5:4", "0:C3:4"),
]

DRUMS = [("11-14", "0:kick+hihat 0.5:hihat 1:snare+hihat 1.5:hihat 2:kick+hihat 2.5:hihat 3:snare+hihat 3.5:hihat"),
         ("15", "0:crash+kick")]


def _part(name, instrument, notation, role, rows):
    bars = []
    for row in rows:
        b, notes = row[0], row[1]
        lower = row[2] if len(row) > 2 else ""
        bars.append({"bars": b, "notes": notes, "lower": lower})
    return {"name": name, "instrument": instrument, "notation": notation, "role": role, "capo": 0, "bars": bars}


def composition(voice=None, chords=None, notes="モチーフをサビで 1 オクターブ上に再現しました。") -> dict:
    return {
        "title": "朝の光", "summary": "雨上がりの朝をイメージした、歌とピアノの小品です。サビでドラムが加わり明るく広がります。",
        "key": "C", "time_signature": "4/4", "tempo": 96, "measures": 16,
        "chords": [{"bars": b, "chords": c} for b, c in (chords or CHORDS)],
        "parts": [_part("歌", "voice", "staff", "melody", voice or VOICE),
                  _part("ピアノ", "piano", "grand", "harmony", PIANO),
                  _part("ドラム", "drums", "percussion", "drums", DRUMS)],
        "sections": [{"bar": 1, "name": "イントロ", "dynamic": "mp"}, {"bar": 3, "name": "Aメロ", "dynamic": "mp"},
                     {"bar": 7, "name": "Bメロ", "dynamic": "mf"}, {"bar": 11, "name": "サビ", "dynamic": "f"},
                     {"bar": 15, "name": "アウトロ", "dynamic": "p"}],
        "notes": notes,
    }


def flawed_draft() -> dict:
    """The first draft: ends on the dominant with the melody on D, and a clash on a strong beat."""
    voice = [r for r in VOICE if r[0] != "15"] + [("15", "0:D5:2")]
    voice = [("5", "0:F4:1:ま 1:A4:1:ど 2:B4:2:を")] + [r for r in voice if r[0] != "5"]
    chords = [r for r in CHORDS if r[0] != "15-16"] + [("15-16", "0:G")]
    return composition(voice=voice, chords=chords, notes="最初の案です。")


class ScriptedComposer:
    """Replies plan → draft → revision (or a given list); records every request."""

    model = "fake-claude (composer)"

    def __init__(self, replies=None, usage=None):
        self.replies = list(replies) if replies is not None else [PLAN, flawed_draft(), composition()]
        self.calls: list[dict] = []
        self.usage = usage or {"input_tokens": 1200, "output_tokens": 800}

    def generate(self, system, messages, schema, progress=None):
        self.calls.append({"system": system, "messages": copy.deepcopy(messages), "schema": schema})
        if progress:
            progress("Claude（テスト用の代役）が考えています…")
        if not self.replies:
            raise AssertionError("no scripted reply left")
        reply = self.replies.pop(0)
        if isinstance(reply, Generation):
            return reply
        text = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        return Generation(text=text, stop_reason="end_turn", usage=dict(self.usage))
