"""Part configuration and analysis-based part suggestions.

A *part* is one staff/TAB system of the final score: a source track (from the
analysis) rendered for an instrument in a notation, optionally transposed.
Parts are freely configurable by the user; ``suggest_parts`` proposes a
sensible default set based on what the analysis found.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..instruments import NOTATION_LABELS, best_octave_shift, get_instrument
from ..model import SourceTrack

PART_SOURCES_SPECIAL = ("chords",)  # the chord progression itself can be a part (chord chart)
CHORDAL_POLYPHONY = 1.5  # mean simultaneous notes of an accompaniment that plays chords
SURE_INSTRUMENT = 0.45  # an instrument estimated from the sound this sure decides the suggested parts
FAMILY_NAMES = {"keyboard": "ピアノ", "organ": "オルガン", "synth": "シンセサイザー", "guitar": "ギター",
                "strings": "弦楽器", "brass": "金管楽器", "wind": "木管楽器", "bass": "ベース", "voice": "歌"}
KEYBOARD_FAMILIES = ("keyboard", "organ", "synth")
MELODIC_FAMILIES = ("strings", "brass", "wind")  # single-line instruments


@dataclass
class PartConfig:
    id: str
    source: str  # track name, or "chords" for a chord chart
    instrument: str  # key of INSTRUMENTS
    notation: str  # staff | tab | staff_tab | grand | percussion | chords | solo
    name: str = ""
    tuning: str | None = None
    capo: int = 0
    octave_shift: int = 0  # semitones (multiple of 12) applied to the source notes
    transpose: int = 0  # additional transposition in semitones (e.g. for a different key)
    difficulty: int = 3  # 1 (easiest) .. 5 (as played); used by score generation
    enabled: bool = True
    as_written: bool = False  # render the notes as written (arrangements): the difficulty then only
    #                           affects fingering, chord forms and chord symbols, never the notes
    lower_source: str | None = None  # grand staff: track for the left hand (``source`` = right hand);
    #                                   solo guitar: the bass track (``source`` = melody; none: chord roots)

    def validate(self, tracks: "set[str] | dict[str, str] | None" = None) -> None:
        """Raise ValueError (Japanese message) if the configuration cannot be rendered.

        ``tracks``: the analysed track names, or a mapping name -> kind (enables kind checks).
        """
        try:
            inst = get_instrument(self.instrument)
        except KeyError:
            raise ValueError(f"未対応の楽器です: {self.instrument}") from None
        if self.notation not in inst.notations:
            raise ValueError(f"{inst.name} は記譜法 {self.notation!r} に対応していません "
                             f"(対応: {', '.join(inst.notations)})")
        if self.tuning is not None:
            if not inst.is_fretted:
                raise ValueError(f"{inst.name} にはチューニングを指定できません")
            try:
                inst.tuning(self.tuning)
            except KeyError:
                raise ValueError(f"{inst.name} に未対応のチューニングです: {self.tuning} "
                                 f"(対応: {', '.join(t.id for t in inst.tunings)})") from None
        if not 0 <= self.capo <= 12:
            raise ValueError("カポは 0〜12 の範囲で指定してください")
        if self.capo and not inst.is_fretted:
            raise ValueError("カポはフレット楽器でのみ指定できます")
        if self.octave_shift % 12 or abs(self.octave_shift) > 36:
            raise ValueError("octave_shift は -36〜36 の 12 の倍数で指定してください")
        if abs(self.transpose) > 24:
            raise ValueError("移調は -24〜24 半音の範囲で指定してください")
        if not 1 <= self.difficulty <= 5:
            raise ValueError("難易度は 1〜5 で指定してください")
        if (self.source == "chords") != (self.notation == "chords"):
            raise ValueError("コード譜（chords）はコード進行（source=\"chords\"）からのみ作成できます")
        if tracks is not None and self.source not in tracks and self.source not in PART_SOURCES_SPECIAL:
            raise ValueError(f"解析結果に存在しないパートです: {self.source}")
        if self.lower_source is not None:
            if self.notation not in ("grand", "solo"):
                raise ValueError("左手・ベースのパート（lower_source）は大譜表（grand）とソロギター（solo）でのみ指定できます")
            if tracks is not None and self.lower_source not in tracks:
                raise ValueError(f"解析結果に存在しないパートです: {self.lower_source}")
            if isinstance(tracks, dict) and tracks.get(self.lower_source) == "drums":
                raise ValueError("ドラムパートは左手・ベースのパートにできません")
        if isinstance(tracks, dict) and self.source in tracks:
            is_drum_track = tracks[self.source] == "drums"
            if is_drum_track != (self.instrument == "drums"):
                raise ValueError("ドラムパートはドラムセット（ドラム譜）でのみ記譜できます"
                                 if is_drum_track else "ドラムセットにはドラムパートを割り当ててください")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PartConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class PartSuggestion:
    part: PartConfig
    reason: str
    in_range_ratio: float = 1.0
    recommended: bool = True

    def to_dict(self) -> dict:
        return {**self.part.to_dict(), "notation_label": NOTATION_LABELS.get(self.part.notation, self.part.notation),
                "instrument_name": get_instrument(self.part.instrument).name, "reason": self.reason,
                "in_range_ratio": round(self.in_range_ratio, 3), "recommended": self.recommended}


def _pitches(track: SourceTrack) -> list[int]:
    return [n.pitch for n in track.notes]


def _fit(track: SourceTrack, instrument: str, tuning: str | None = None) -> tuple[int, float]:
    inst = get_instrument(instrument)
    lo, hi = inst.playable_range(tuning)
    return best_octave_shift(_pitches(track), lo, hi)


def family_of(track: SourceTrack) -> str:
    """The instrument family that plays a track, when known well enough to decide parts ("" otherwise)."""
    fam = track.instrument or ""
    info = track.instrument_info or {}
    if fam and info.get("by") in ("model", "source") and float(info.get("confidence") or 0) < SURE_INSTRUMENT:
        return ""
    return fam


def melodic_instrument(fam: str, track: SourceTrack) -> str | None:
    """The single-line catalog instrument of a family that best covers the track's range."""
    if fam == "strings":
        choices = ("violin", "cello")
    elif fam == "brass":
        choices = ("trumpet",)
    elif fam == "wind":
        choices = ("flute", "clarinet", "alto_sax", "tenor_sax")
    else:
        return None
    def score(i: str):
        shift, fit = _fit(track, i)
        return fit, -abs(shift), -choices.index(i)  # the notes as they are, on the first of equals

    return max(choices, key=score)


def _heard(fam: str, track: SourceTrack) -> str:
    """How the instrument was found, for a suggestion's reason."""
    name = FAMILY_NAMES.get(fam, fam)
    by = (track.instrument_info or {}).get("by")
    if by == "claude":
        return f"（Claude の確認で{name}と判断）"
    if by == "midi":
        return f"（MIDI の音色が{name}）"
    if by == "stem":
        return ""
    return f"（音色から{name}と判断）"


def suggest_parts(tracks: list[SourceTrack], has_chords: bool = True) -> list[PartSuggestion]:
    """Propose parts for the analysed tracks (recommended ones first within each track).

    The instrument a track was found to be played by (``SourceTrack.instrument``) picks the recommended part:
    a guitar's accompaniment becomes a guitar part, a solo piano one grand staff, a violin's line a violin
    part. Lines taken from an instrument's own part (the top line of a piano) are not recommended again.
    """
    out: list[PartSuggestion] = []
    counter = {"n": 0}

    def add(track: str, instrument: str, notation: str, name: str, reason: str, recommended: bool,
            shift: int = 0, fit: float = 1.0, tuning: str | None = None, difficulty: int = 3,
            lower: str | None = None):
        counter["n"] += 1
        inst = get_instrument(instrument)
        cfg = PartConfig(id=f"p{counter['n']}", source=track, instrument=instrument, notation=notation, name=name,
                         tuning=tuning if tuning else (inst.tunings[0].id if inst.tunings else None),
                         octave_shift=shift, difficulty=difficulty, enabled=recommended, lower_source=lower)
        out.append(PartSuggestion(cfg, reason, fit, recommended))

    melody = [t for t in tracks if t.kind == "melody"]
    bass = [t for t in tracks if t.kind == "bass"]
    harmony = [t for t in tracks if t.kind == "harmony"]
    drums = [t for t in tracks if t.kind == "drums"]

    def _solo(t: SourceTrack, basses: list[SourceTrack]) -> None:
        lower = basses[0].name if basses else None
        how = "ベースのパート" if lower else ("コード進行のルート音" if has_chords else "")
        reason = "メロディ" + (f"と{how}" if how else "") + "を1本のアコースティックギターで弾けるようにまとめます"
        if has_chords:
            reason += "（難易度に応じてコードの音も加えます）"
        add(t.name, "guitar", "solo", "ソロギター", reason, False, lower=lower)

    for i, t in enumerate(melody):
        main = i == 0
        fam = family_of(t)
        # a line taken from a piano's or a guitar's own part: that part already carries it
        covered = t.derived and fam in (*KEYBOARD_FAMILIES, "guitar")
        lead = melodic_instrument(fam, t)
        title = "メロディ" if t.derived or t.label.startswith("メロディ") else f"メロディ（{t.label}）"
        if lead:
            shift, fit = _fit(t, lead)
            add(t.name, lead, "staff", f"{title}（{get_instrument(lead).name}）",
                f"主旋律を{get_instrument(lead).name}用に記譜します{_heard(fam, t)}", main, shift, fit)
        if fam == "guitar" and not t.derived:
            shift, fit = _fit(t, "guitar")
            add(t.name, "guitar", "staff_tab", f"{title}（ギター）",
                f"主旋律をギターの五線譜＋TAB譜にします{_heard(fam, t)}", main, shift, fit)
        if fam in KEYBOARD_FAMILIES and not t.derived:
            shift, fit = _fit(t, "piano")
            add(t.name, "piano", "staff", f"{title}（ピアノ）", f"主旋律をピアノの五線譜にします{_heard(fam, t)}", main,
                shift, fit)
        shift, fit = _fit(t, "voice")
        sung = main and fam in ("", "voice")
        reason = "主旋律を五線譜で記譜します"
        if covered:
            reason += f"（{FAMILY_NAMES[fam]}のパートの最上声。{FAMILY_NAMES[fam]}のパートにも含まれます）"
        add(t.name, "voice", "staff", title, reason, sung, shift, fit)
        if fam != "guitar" or t.derived:
            shift, fit = _fit(t, "guitar")
            add(t.name, "guitar", "staff_tab", "メロディ（ギター）", "主旋律をギターの五線譜＋TAB譜にします", False, shift,
                fit)
        if main:
            _solo(t, bass)
        shift, fit = _fit(t, "ukulele")
        add(t.name, "ukulele", "tab", "メロディ（ウクレレ）", "主旋律をウクレレTAB譜にします", False, shift, fit)
        for inst in ("flute", "violin", "alto_sax", "trumpet"):
            if inst == lead:
                continue
            shift, fit = _fit(t, inst)
            add(t.name, inst, "staff", f"メロディ（{get_instrument(inst).name}）",
                f"主旋律を{get_instrument(inst).name}用に記譜します", False, shift, fit)

    for i, t in enumerate(bass):
        fam = t.instrument
        # the low notes of a piano or a guitar, not a bass part of its own (msm.analysis.timbre.settle_lines
        # put them back into that instrument's part)
        own = not (t.derived and fam and fam != "bass")
        main = i == 0 and own
        pmin = t.stats.pitch_min if t.stats.pitch_min is not None else min(_pitches(t), default=40)
        inst = "bass5" if pmin < 28 else "bass"
        shift, fit = _fit(t, inst)
        reason = "ベースラインをベースの五線譜＋TAB譜にします"
        if inst == "bass5":
            reason += "（E1 より低い音があるため5弦ベース）"
        if not own:
            reason += f"（{FAMILY_NAMES.get(fam, fam)}の低音。{FAMILY_NAMES.get(fam, fam)}のパートに含まれます）"
        add(t.name, inst, "staff_tab", "ベース", reason, main, shift, fit)
        add(t.name, inst, "tab", "ベース（TABのみ）", "TAB譜のみのベース譜", False, shift, fit)
        shift, fit = _fit(t, "cello")
        add(t.name, "cello", "staff", "ベース（チェロ）", "ベースラインをヘ音記号の五線譜にします", False, shift, fit)

    if not melody:  # an instrumental: the top line of the accompaniment carries the tune
        for t in harmony[:1]:
            _solo(t, bass)

    for i, t in enumerate(harmony):
        main = i == 0
        poly = t.stats.mean_polyphony or 1.0
        fam = family_of(t)
        lead = melodic_instrument(fam, t)
        if fam in (*KEYBOARD_FAMILIES, "guitar"):
            on_piano = fam != "guitar"
        else:  # unknown, or a section of single-line instruments: a piano reduction when it plays chords
            on_piano = poly >= 1.3
        heard = _heard(fam, t) if fam else ""
        if lead and poly < 1.3:
            shift, fit = _fit(t, lead)
            add(t.name, lead, "staff", f"{get_instrument(lead).name}（{t.label}）",
                f"{get_instrument(lead).name}の五線譜にします{heard}", main, shift, fit)
            on_piano = None  # neither the piano nor the guitar is the main suggestion
        elif lead:
            shift, fit = _fit(t, lead)
            add(t.name, lead, "staff", f"{get_instrument(lead).name}（{t.label}）",
                f"{get_instrument(lead).name}の五線譜にします（和音は最上声などを選んで）", False, shift, fit)
        what = {"keyboard": "ピアノの大譜表にします", "organ": "鍵盤（大譜表）にします",
                "synth": "鍵盤（大譜表）にします"}.get(fam, "伴奏をピアノの大譜表にします")
        if fam in MELODIC_FAMILIES:
            what = f"{FAMILY_NAMES[fam]}の和音をピアノの大譜表にまとめます"
        shift, fit = _fit(t, "piano")
        add(t.name, "piano", "grand", f"ピアノ（{t.label}）", what + (heard if on_piano else ""),
            main and on_piano is True, shift, fit)
        shift, fit = _fit(t, "guitar")
        add(t.name, "guitar", "staff_tab", f"ギター（{t.label}）",
            "伴奏をギターの五線譜＋TAB譜にします（運指を自動計算）" + (heard if fam == "guitar" else ""),
            main and on_piano is False, shift, fit)
        shift, fit = _fit(t, "ukulele")
        add(t.name, "ukulele", "tab", f"ウクレレ（{t.label}）", "伴奏をウクレレTAB譜にします", False, shift, fit)

    for t in drums:
        add(t.name, "drums", "percussion", "ドラム", "ドラムパートをドラム譜にします", True)

    if has_chords:
        reliable = _chords_reliable(tracks)
        reason = "コード進行とギターのコードダイアグラム"
        if not reliable:
            reason += "（伴奏のない単旋律から推定したコードのため、参考程度）"
        add("chords", "guitar", "chords", "コード譜（ギター）", reason, reliable)
        add("chords", "ukulele", "chords", "コード譜（ウクレレ）", "コード進行とウクレレのコードダイアグラム", False)
        add("chords", "piano", "chords", "コード譜（ピアノ）", "コード進行（鍵盤）", False)
    return out


def _chords_reliable(tracks: list[SourceTrack]) -> bool:
    """Chords estimated from a single melodic line are mostly guesses (GuitarSet solos: ~15 % correct).

    Reliable when there is a chordal accompaniment, or a real bass line under another part.
    """
    pitched = [t for t in tracks if t.kind != "drums"]
    if not pitched:
        return True  # nothing else to show: the chord chart is the score
    if any(t.kind == "harmony" and (t.stats.mean_polyphony or 1.0) >= CHORDAL_POLYPHONY for t in pitched):
        return True
    real = {t.kind for t in pitched if not t.derived}
    return "bass" in real and bool(real & {"melody", "harmony"})


def default_parts(tracks: list[SourceTrack], has_chords: bool = True) -> list[PartConfig]:
    return [s.part for s in suggest_parts(tracks, has_chords) if s.recommended]
