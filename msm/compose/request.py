"""What the user asks the composer for: a theme, a genre, the instruments, the length, lyrics ...

Everything is optional: an empty request is "compose something nice" (Claude chooses).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..arrange.arrangement import TIME_SIGNATURES
from ..arrange.text import parse_pitched
from ..instruments import get_instrument
from ..score.notation import MeterContext
from ..theory import Key, TimeSignature

# genre id -> (label, what it means for the music)
GENRES: dict[str, tuple[str, str]] = {
    "jpop": ("J-POP", "歌もののポップス。Aメロ→Bメロ→サビの構成で、サビに最高音と盛り上がり。8 ビート中心"),
    "ballad": ("バラード", "ゆったりしたテンポ（60〜80）、息の長いメロディ、分散和音の伴奏。セクションごとに少しずつ厚く"),
    "rock": ("ロック", "8 ビートのドラム、ルート弾き中心のベース、ギターのストロークやリフ、力強いサビ"),
    "jazz": ("ジャズ", "スウィング、ii–V–I とセブンス・テンション、ウォーキングベース、ライドシンバル"),
    "bossa": ("ボサノバ", "シンコペーションの伴奏、ベースは 1・3 拍の根音と 5 度、maj7 や m7 のコード、穏やかなメロディ"),
    "waltz": ("ワルツ", "3/4 拍子。1 拍目のベースと 2・3 拍目の和音、優雅に流れるメロディ"),
    "classical": ("クラシック風", "機能和声（I–IV–V–I、属七、終止形）、対称的な楽句、動機の展開と再現"),
    "game": ("ゲーム音楽", "覚えやすいループするメロディ、明快なコード進行。最後は曲頭に戻れる形でもよい"),
    "lofi": ("ローファイ", "ゆったり（70〜90）、7th・9th のコード、跳ねたドラム、少ない音数のリラックスした雰囲気"),
    "march": ("マーチ", "はっきりした拍、付点のリズム、ファンファーレ風の動機、明るく堂々と"),
    "folk": ("フォーク・弾き語り", "ギターのストロークとアルペジオ、素朴で歌いやすいメロディ、ダイアトニックなコード"),
    "children": ("こどものうた", "狭い音域（1 オクターブ以内）、順次進行、短いフレーズの繰り返し、明るい長調"),
    "cinematic": ("映画音楽風", "静かに始まり大きく盛り上がる。長く伸びる弦、印象的な動機の展開"),
    "dance": ("ダンス", "4 つ打ちのキック、裏拍のハイハット、反復するリフ、ビルドアップからのサビ"),
}

# ensemble id -> (label, instrument ids)
ENSEMBLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "piano_solo": ("ピアノソロ", ("piano",)),
    "song_piano": ("歌＋ピアノ", ("voice", "piano")),
    "song_guitar": ("弾き語り（歌＋ギター）", ("voice", "guitar")),
    "song_ukulele": ("ウクレレ弾き語り", ("voice", "ukulele")),
    "band": ("バンド（歌・ギター・ベース・ドラム）", ("voice", "guitar", "bass", "drums")),
    "piano_trio": ("ピアノトリオ（ピアノ・ベース・ドラム）", ("piano", "bass", "drums")),
    "strings": ("弦とピアノ（バイオリン・チェロ・ピアノ）", ("violin", "cello", "piano")),
    "solo_guitar": ("ギターソロ", ("guitar",)),
    "flute_piano": ("フルート＋ピアノ", ("flute", "piano")),
    "sax_quartet": ("サックスのコンボ（サックス・ピアノ・ベース・ドラム）", ("alto_sax", "piano", "bass", "drums")),
}

LYRICS_MODES: dict[str, str] = {"none": "歌詞なし", "write": "作詞もおまかせ", "given": "歌詞を指定"}
MIN_MEASURES, MAX_MEASURES, DEFAULT_MEASURES = 4, 96, 32
MIN_TEMPO, MAX_TEMPO = 40.0, 240.0
MAX_THEME, MAX_LYRICS, MAX_MOTIF, MAX_GENRE = 2000, 4000, 600, 100


@dataclass
class ComposeRequest:
    theme: str = ""  # the image of the piece, free text ("雨上がりの朝の、少し切なくて前向きな曲")
    genre: str = ""  # a GENRES id or free text ("" = Claude chooses)
    ensemble: str = ""  # an ENSEMBLES id ("" = the instruments below, or Claude chooses)
    instruments: list[str] = field(default_factory=list)  # instrument ids (override the ensemble)
    measures: int = DEFAULT_MEASURES
    key: str = ""  # "" = Claude chooses
    tempo: float | None = None
    time_signature: str = ""
    difficulty: int = 3  # 1..5
    lyrics_mode: str = "none"  # none | write | given
    lyrics: str = ""  # the lyrics to set (lyrics_mode "given")
    motif: str = ""  # a motif to build on, bar text; bars separated by "|"
    inspiration: dict = field(default_factory=dict)  # style facts of an analysed song (prompt.inspiration_of)

    # ------------------------------------------------------------------ derived
    @property
    def genre_label(self) -> str:
        return GENRES[self.genre][0] if self.genre in GENRES else self.genre.strip()

    @property
    def genre_guide(self) -> str:
        return GENRES[self.genre][1] if self.genre in GENRES else ""

    @property
    def ensemble_label(self) -> str:
        """The ensemble's name, with any instruments added to it ("歌＋ピアノ ＋ ドラムセット")."""
        if self.ensemble not in ENSEMBLES:
            return ""
        label, base = ENSEMBLES[self.ensemble]
        extra = [i for i in dict.fromkeys(self.instruments) if i not in base]
        return label + "".join(f" ＋ {get_instrument(i).name}" for i in extra)

    @property
    def sung(self) -> bool:
        return self.lyrics_mode in ("write", "given")

    def instrument_ids(self) -> list[str]:
        """The instruments asked for: the ensemble's, then any added to it (empty = Claude chooses).
        Lyrics need a singer: voice is added."""
        ids = list(dict.fromkeys([*ENSEMBLES.get(self.ensemble, ("", ()))[1], *self.instruments]))
        if ids and self.sung and "voice" not in ids:
            ids.insert(0, "voice")
        return ids

    def motif_bars(self) -> list[str]:
        return [b.strip() for b in self.motif.split("|") if b.strip()]

    # ------------------------------------------------------------------ checks
    def validate(self) -> None:
        if len(self.theme) > MAX_THEME:
            raise ValueError(f"曲のイメージは {MAX_THEME} 文字以内で書いてください")
        if len(self.genre) > MAX_GENRE:
            raise ValueError(f"ジャンルは {MAX_GENRE} 文字以内で書いてください")
        if self.ensemble and self.ensemble not in ENSEMBLES:
            raise ValueError(f"編成 {self.ensemble!r} はありません（{', '.join(ENSEMBLES)}）")
        for i in self.instruments:
            try:
                get_instrument(i)
            except KeyError:
                raise ValueError(f"楽器 {i!r} はありません") from None
        if not MIN_MEASURES <= int(self.measures) <= MAX_MEASURES:
            raise ValueError(f"小節数は {MIN_MEASURES}〜{MAX_MEASURES} で指定してください")
        if self.key.strip():
            try:
                Key.parse(self.key)
            except ValueError:
                raise ValueError(f"調 {self.key!r} が読めません（例: C, Am, F#m, Bb）") from None
        if self.tempo is not None and not MIN_TEMPO <= float(self.tempo) <= MAX_TEMPO:
            raise ValueError(f"テンポは {MIN_TEMPO:g}〜{MAX_TEMPO:g} で指定してください")
        if self.time_signature and self.time_signature not in TIME_SIGNATURES:
            raise ValueError(f"拍子は {', '.join(TIME_SIGNATURES)} のいずれかで指定してください")
        if not 1 <= int(self.difficulty) <= 5:
            raise ValueError("難易度は 1〜5 で指定してください")
        if self.lyrics_mode not in LYRICS_MODES:
            raise ValueError(f"歌詞の指定は {', '.join(LYRICS_MODES)} のいずれかです")
        if self.lyrics_mode == "given" and not self.lyrics.strip():
            raise ValueError("曲を付ける歌詞を入力してください")
        if len(self.lyrics) > MAX_LYRICS:
            raise ValueError(f"歌詞は {MAX_LYRICS} 文字以内にしてください")
        if len(self.motif) > MAX_MOTIF:
            raise ValueError(f"モチーフは {MAX_MOTIF} 文字以内にしてください")
        if self.motif.strip():
            ts = TimeSignature.parse(self.time_signature or "4/4")
            bar = MeterContext.of(ts).bar
            for i, text in enumerate(self.motif_bars(), 1):
                parsed = parse_pitched(text, bar)
                if parsed.errors:
                    raise ValueError(f"モチーフの {i} 小節目が読めません: {parsed.errors[0]}")
                if not parsed.notes:
                    raise ValueError(f"モチーフの {i} 小節目に音がありません")

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return {"theme": self.theme, "genre": self.genre, "ensemble": self.ensemble,
                "instruments": list(self.instruments), "measures": int(self.measures), "key": self.key,
                "tempo": self.tempo, "time_signature": self.time_signature, "difficulty": int(self.difficulty),
                "lyrics_mode": self.lyrics_mode, "lyrics": self.lyrics, "motif": self.motif,
                "inspiration": dict(self.inspiration)}

    @classmethod
    def from_dict(cls, d: dict) -> "ComposeRequest":
        """Lenient: wrong types become defaults (a saved file may have been edited by hand)."""
        def s(k: str) -> str:
            v = d.get(k)
            return v if isinstance(v, str) else ""

        def num(k: str, default):
            v = d.get(k)
            return v if isinstance(v, (int, float)) and not isinstance(v, bool) else default

        inst = d.get("instruments")
        insp = d.get("inspiration")
        return cls(theme=s("theme"), genre=s("genre"), ensemble=s("ensemble"),
                   instruments=[str(i) for i in inst] if isinstance(inst, list) else [],
                   measures=int(num("measures", DEFAULT_MEASURES)), key=s("key"), tempo=num("tempo", None),
                   time_signature=s("time_signature"), difficulty=int(num("difficulty", 3)),
                   lyrics_mode=s("lyrics_mode") or "none", lyrics=s("lyrics"), motif=s("motif"),
                   inspiration=dict(insp) if isinstance(insp, dict) else {})


__all__ = ["GENRES", "ENSEMBLES", "LYRICS_MODES", "MIN_MEASURES", "MAX_MEASURES", "DEFAULT_MEASURES",
           "MIN_TEMPO", "MAX_TEMPO", "ComposeRequest"]
