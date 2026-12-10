"""End-to-end analysis: audio file / URL / MIDI -> AnalysisResult.

Stages (audio):
  1. load (and download for URLs)
  2. source separation (Demucs if installed, else builtin HPSS)
  3. rhythm: tempo, beats, meter, bar lines (on the full mix)
  4. transcription per stem: vocals -> melody, bass -> bass line,
     accompaniment -> harmony (+ its top line as a melody candidate), drums
  5. tonal: key and beat-synchronous chords (on the accompaniment)
  6. quantization of every track onto the beat grid

The result is JSON serialisable and is the input of score generation,
difficulty adjustment and Claude-based arrangement.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .. import __version__
from ..audio.io import MIDI_EXTENSIONS, Audio, AudioLoadError, load_audio
from ..model import ChordSegment, NoteEvent, QChord, SourceStats, SourceTrack
from ..theory import Key, TimeSignature
from .drums import DrumParams, transcribe_drums
from .features import SR, AudioFeatures
from .grid import TICKS_PER_QUARTER, BeatGrid, complete_beats
from .inputcheck import check_input
from .parts import PartSuggestion, suggest_parts
from .quantize import QuantizeParams, quantize_chords, quantize_drums, quantize_notes
from .rhythm import RhythmResult, analyze_rhythm, refine_downbeat
from .separation import METHODS as SEPARATION_METHODS
from .separation import STEM_LABELS, SeparationResult, separate
from .timbre import label_instruments, settle_lines
from .tonal import (ChordParams, KeyResult, estimate_key, mean_polyphony, recognize_chords,
                    recognize_chords_from_notes)
from .transcribe import (
    HARMONY_PARAMS,
    SOLO_PARAMS,
    TUNING_CORRECTION_MIN,
    TUNING_MIN_AGREEMENT,
    MonoParams,
    TranscribeParams,
    available_engines,
    extract_line,
    monophonize,
    transcribe_mono,
    transcribe_poly,
    tuning_and_agreement,
)

ProgressFn = Callable[[str, float], None]  # (stage message, overall fraction 0..1)

RESULT_FORMAT = "msm-analysis/1"

MELODY_RANGE = (36, 96)
BASS_RANGE = (23, 67)
SILENT_STEM_DB = -32.0  # stems this far below the mix RMS are considered empty
# General MIDI program families -> the instrument families of msm.analysis.timbre
GM_FAMILY = {"piano": "keyboard", "chromatic": "keyboard", "organ": "organ", "guitar": "guitar", "bass": "bass",
             "strings": "strings", "ensemble": "strings", "brass": "brass", "reed": "wind", "pipe": "wind",
             "synth_lead": "synth", "synth_pad": "synth"}


class AnalysisError(Exception):
    pass


@dataclass
class AnalysisOptions:
    separation: str = "auto"  # auto | demucs | builtin | none
    demucs_model: str = "htdemucs"
    transcription: str = "auto"  # auto | basic_pitch | nmf (polyphonic engine)
    melody_engine: str = "auto"  # auto (polyphonic engine + top line) | pyin
    drums: bool = True
    time_signature: str | None = None  # override, e.g. "3/4"
    bpm: float | None = None  # tempo hint (felt beats per minute)
    key: str | None = None  # override, e.g. "F#m"
    chord_vocabulary: str = "standard"  # basic | standard | extended
    max_duration: float = 20 * 60.0
    offset: float = 0.0  # analyse an excerpt: start (s)
    duration: float | None = None  # ... and length (s)
    trim_silence: bool = False  # drop silence before the music starts and after it ends (playback captures)
    quantize: QuantizeParams = field(default_factory=QuantizeParams)
    keep_stems: bool = False  # keep separated stem audio on the result (not serialised)
    instruments: bool = True  # tell the instruments of the tracks apart (msm.analysis.timbre)

    @classmethod
    def from_dict(cls, d: dict | None) -> "AnalysisOptions":
        d = dict(d or {})
        q = d.pop("quantize", None)
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        opts = cls(**known)
        if isinstance(q, dict):
            opts.quantize = QuantizeParams(**{k: v for k, v in q.items() if k in QuantizeParams.__dataclass_fields__})
        return opts

    def to_dict(self) -> dict:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "quantize"}
        out["quantize"] = dict(self.quantize.__dict__)
        return out

    def validate(self) -> None:
        """Raise AnalysisError (Japanese message) for invalid option values."""
        def bad(msg: str):
            raise AnalysisError(msg)

        def number(name: str, label: str, value) -> float | None:
            if value is None:
                return None
            try:
                x = float(value)
            except (TypeError, ValueError):
                bad(f"{label}（{name}）は数値で指定してください: {value!r}")
            if not math.isfinite(x):
                bad(f"{label}（{name}）は有限の数値で指定してください")
            return x

        # numbers given as text (a form, a JSON request) are read as numbers
        self.bpm = number("bpm", "テンポ", self.bpm)
        self.offset = number("offset", "開始位置", self.offset) or 0.0
        self.duration = number("duration", "解析する長さ", self.duration)
        md = number("max_duration", "最大長", self.max_duration)
        self.max_duration = 20 * 60.0 if md is None else md
        if self.separation not in SEPARATION_METHODS:
            bad(f"音源分離の方式が不正です: {self.separation!r}（{' / '.join(SEPARATION_METHODS)}）")
        if self.transcription not in ("auto", "basic_pitch", "nmf"):
            bad(f"採譜エンジンが不正です: {self.transcription!r}（auto / basic_pitch / nmf）")
        if self.melody_engine not in ("auto", "pyin"):
            bad(f"メロディ採譜エンジンが不正です: {self.melody_engine!r}（auto / pyin）")
        if self.chord_vocabulary not in ("basic", "standard", "extended"):
            bad(f"コードの語彙が不正です: {self.chord_vocabulary!r}（basic / standard / extended）")
        if self.time_signature:
            try:
                TimeSignature.parse(self.time_signature)
            except (ValueError, TypeError):
                bad(f"拍子の指定が不正です: {self.time_signature!r}（例: 4/4, 3/4, 6/8）")
        if self.key:
            try:
                Key.parse(self.key)
            except (ValueError, TypeError):
                bad(f"調の指定が不正です: {self.key!r}（例: C, Am, F#m, Bb）")
        if self.bpm is not None and not 20 <= float(self.bpm) <= 400:
            bad("テンポ（BPM）は 20〜400 の範囲で指定してください")
        if self.offset < 0:
            bad("開始位置（offset）は 0 以上で指定してください")
        if self.duration is not None and self.duration <= 0:
            bad("解析する長さ（duration）は正の値で指定してください")
        if self.max_duration <= 0:
            bad("最大長（max_duration）は正の値で指定してください")
        q = self.quantize
        if q.swing not in ("auto", "on", "off"):
            bad(f"スウィングの指定が不正です: {q.swing!r}（auto / on / off）")
        if not 1 <= int(q.min_step) <= TICKS_PER_QUARTER:
            bad("量子化の最小単位（min_step）が不正です")


@dataclass
class AnalysisResult:
    source: dict
    duration: float
    grid: BeatGrid
    rhythm: dict
    key: Key
    key_confidence: float
    key_candidates: list[tuple[str, float]]
    chords: list[ChordSegment]
    chord_chart: list[QChord]
    tracks: list[SourceTrack]
    separation: dict
    engines: dict
    options: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    stems: dict = field(default_factory=dict, repr=False)  # name -> mono audio at SR (not serialised)
    refinement: dict = field(default_factory=dict)  # Claude's touch-up (msm.arrange.refine): summary, changes
    review: dict = field(default_factory=dict)  # Claude's checks during the analysis (msm.arrange.review)
    sections: list[dict] = field(default_factory=list)  # {"bar", "tick", "name", "dynamic"}: rehearsal marks
    input: dict = field(default_factory=dict)  # what the input checks measured (msm.analysis.inputcheck)

    # ----------------------------------------------------------- accessors
    @property
    def tempo(self) -> float:
        return self.grid.tempo

    @property
    def time_signature(self) -> TimeSignature:
        return self.grid.time_signature

    def track(self, name: str) -> SourceTrack | None:
        return next((t for t in self.tracks if t.name == name), None)

    def tracks_of_kind(self, kind: str) -> list[SourceTrack]:
        return [t for t in self.tracks if t.kind == kind]

    def confidence(self) -> dict:
        """How sure the analysis is of the tempo, the time signature and the key (0..1; 1 = given by the user).
        The tempo and meter values are calibrated chances of being right (msm.analysis.rhythm)."""
        given = self.options or {}
        return {"tempo": 1.0 if given.get("bpm") else round(float(self.rhythm.get("tempo_confidence", 0.0)), 3),
                "time_signature": 1.0 if given.get("time_signature")
                else round(float(self.rhythm.get("meter_confidence", 0.0)), 3),
                "key": 1.0 if given.get("key") else round(float(self.key_confidence), 3)}

    def part_suggestions(self) -> list[PartSuggestion]:
        return suggest_parts(self.tracks, has_chords=any(c.chord is not None for c in self.chord_chart))

    # ----------------------------------------------------------- io
    def to_dict(self) -> dict:
        return {
            "format": RESULT_FORMAT, "version": __version__, "source": self.source,
            "duration": round(self.duration, 4), "tempo": round(self.tempo, 3),
            "time_signature": str(self.time_signature), "grid": self.grid.to_dict(), "rhythm": self.rhythm,
            "key": self.key.to_dict(), "key_name": self.key.name, "key_japanese": self.key.japanese_name,
            "key_confidence": round(self.key_confidence, 3),
            "key_candidates": [[k, round(s, 4)] for k, s in self.key_candidates],
            "confidence": self.confidence(),
            "chords": [c.to_dict(self.key) for c in self.chords],
            "chord_chart": [c.to_dict(self.key) for c in self.chord_chart],
            "tracks": [t.to_dict() for t in self.tracks],
            "part_suggestions": [p.to_dict() for p in self.part_suggestions()], "separation": self.separation,
            "engines": self.engines, "options": self.options, "warnings": self.warnings,
            "timings": {k: round(v, 3) for k, v in self.timings.items()},
            **({"refinement": self.refinement} if self.refinement else {}),
            **({"review": self.review} if self.review else {}),
            **({"sections": self.sections} if self.sections else {}),
            **({"input": self.input} if self.input else {}),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AnalysisResult":
        if d.get("format") != RESULT_FORMAT:
            raise AnalysisError(f"未対応の解析結果フォーマットです: {d.get('format')}")
        return cls(
            source=d["source"], duration=d["duration"], grid=BeatGrid.from_dict(d["grid"]), rhythm=d["rhythm"],
            key=Key.from_dict(d["key"]), key_confidence=d.get("key_confidence", 0.0),
            key_candidates=[(k, s) for k, s in d.get("key_candidates", [])],
            chords=[ChordSegment.from_dict(c) for c in d["chords"]],
            chord_chart=[QChord.from_dict(c) for c in d["chord_chart"]],
            tracks=[SourceTrack.from_dict(t) for t in d["tracks"]], separation=d.get("separation", {}),
            engines=d.get("engines", {}), options=d.get("options", {}), warnings=list(d.get("warnings", [])),
            timings=dict(d.get("timings", {})), refinement=dict(d.get("refinement") or {}),
            review=dict(d.get("review") or {}),
            sections=[dict(s) for s in d.get("sections") or [] if isinstance(s, dict)],
            input=dict(d.get("input") or {}))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "AnalysisResult":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
class _Progress:
    """Maps stage-local progress to the overall fraction."""

    STAGES = {"load": 0.05, "separate": 0.35, "rhythm": 0.08, "transcribe": 0.30, "drums": 0.05,
              "instruments": 0.02, "tonal": 0.10, "quantize": 0.05}

    def __init__(self, fn: ProgressFn | None):
        self.fn = fn
        self.done = 0.0
        self.timings: dict[str, float] = {}
        self._t0 = 0.0
        self._stage = ""

    def start(self, stage: str, message: str):
        self._finish()
        self._stage, self._t0 = stage, time.perf_counter()
        self._emit(message, 0.0)

    def update(self, message: str, frac: float):
        self._emit(message, frac)

    def _emit(self, message: str, frac: float):
        if self.fn:
            w = self.STAGES.get(self._stage, 0.0)
            self.fn(message, float(min(1.0, self.done + w * max(0.0, min(1.0, frac)))))

    def _finish(self):
        if self._stage:
            self.timings[self._stage] = self.timings.get(self._stage, 0.0) + time.perf_counter() - self._t0
            self.done += self.STAGES.get(self._stage, 0.0)
            self._stage = ""

    def close(self):
        self._finish()
        if self.fn:
            self.fn("完了", 1.0)


def compute_stats(notes: list[NoteEvent], duration: float, rms_db: float | None = None) -> SourceStats:
    st = SourceStats(rms_db=rms_db)
    if not notes:
        return st
    iv = sorted((n.start, n.end) for n in notes)
    union, cur_a, cur_b = 0.0, iv[0][0], iv[0][1]
    for a, b in iv[1:]:
        if a > cur_b:
            union += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    union += cur_b - cur_a
    pitches = np.array([n.pitch for n in notes])
    st.active_ratio = float(min(1.0, union / duration)) if duration > 0 else 0.0
    st.note_count = len(notes)
    st.notes_per_second = float(len(notes) / union) if union > 0 else 0.0
    st.mean_polyphony = float(sum(n.duration for n in notes) / union) if union > 0 else 0.0
    st.pitch_min, st.pitch_max = int(pitches.min()), int(pitches.max())
    st.pitch_median = float(np.median(pitches))
    return st


def _rms_db(y: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(y, dtype=np.float64))) + 1e-12))


def trim_silence(audio: Audio, floor_db: float = -50.0, before: float = 0.1, after: float = 0.5) -> Audio:
    """Drop the silence before the music starts and after it ends.

    A frame (20 ms) counts as sound when it is within ``floor_db`` of the loudest frame; ``before`` /
    ``after`` seconds are kept around the sound so that the first onset and the last decay survive.
    """
    hop = max(1, int(audio.sr * 0.02))
    n = audio.n_samples // hop
    if n < 2:
        return audio
    mono = audio.samples.mean(axis=0)[: n * hop].astype(np.float64)
    rms = np.sqrt(np.mean(mono.reshape(n, hop) ** 2, axis=1))
    peak = float(rms.max())
    if peak <= 0:
        return audio
    loud = np.flatnonzero(rms > peak * 10 ** (floor_db / 20))
    a = max(0, int(loud[0]) * hop - int(before * audio.sr))
    b = min(audio.n_samples, (int(loud[-1]) + 1) * hop + int(after * audio.sr))
    return audio if (a, b) == (0, audio.n_samples) else Audio(audio.samples[:, a:b], audio.sr)


def _in_range(notes: list[NoteEvent], lo: int, hi: int) -> list[NoteEvent]:
    return [n for n in notes if lo <= n.pitch <= hi]


def _parse_ts(s: str | None) -> TimeSignature | None:
    return TimeSignature.parse(s) if s else None


def is_url(source: str) -> bool:
    s = source.strip().lower()
    return s.startswith(("http://", "https://", "www."))


# ---------------------------------------------------------------------------
# Audio analysis
# ---------------------------------------------------------------------------
def analyze_audio(audio: Audio, options: AnalysisOptions | None = None, progress: ProgressFn | None = None,
                  source: dict | None = None, reviewer=None) -> AnalysisResult:
    """Analyse audio. ``reviewer``: asks Claude at the check points (msm.arrange.review.ClaudeReviewer;
    duck-typed: ``wants(step)``, ``instruments(...)``, ``rhythm(...)``, ``error``, ``usage``, ``model``)."""
    opts = options or AnalysisOptions()
    opts.validate()
    prog = _Progress(progress)
    warnings: list[str] = []

    prog.start("load", "音声を準備しています")
    if audio.duration >= opts.max_duration - 0.05:
        warnings.append(f"音声が最大長（{opts.max_duration / 60:.0f} 分）を超えるため、最初の {opts.max_duration / 60:.0f} 分だけを解析しました。")
    if opts.offset > 0 and opts.offset >= audio.duration:
        raise AnalysisError(f"開始位置（{opts.offset:.1f} 秒）が音声の長さ（{audio.duration:.1f} 秒）を超えています")
    if opts.offset > 0 or opts.duration:
        a = int(round(opts.offset * audio.sr))
        b = audio.n_samples if not opts.duration else min(audio.n_samples, a + int(round(opts.duration * audio.sr)))
        audio = Audio(audio.samples[:, a:b], audio.sr)
    if opts.trim_silence:
        audio = trim_silence(audio)
    audio, checked = check_input(audio, trimmed=opts.trim_silence)
    warnings.extend(checked.warnings)
    if audio.duration < 2.0:
        raise AnalysisError("音声が短すぎます（2秒以上必要です）")
    if audio.peak() < 1e-4:
        raise AnalysisError("音声が無音です")
    mix = audio.resampled(SR).mono()
    duration = mix.size / SR
    mix_db = _rms_db(mix)

    # --- separation
    prog.start("separate", "音源を分離しています（ボーカル・ベース・ドラム・伴奏）")
    sep: SeparationResult = separate(audio, opts.separation, opts.demucs_model,
                                     progress=lambda f: prog.update("音源を分離しています", f))
    warnings.extend(sep.warnings)
    if sep.approximate:
        warnings.append("高精度な音源分離（Demucs）が利用できないため簡易分離を使用しました。"
                        "パートごとの採譜精度が下がる場合があります。")
    stems = {k: np.asarray(v[:mix.size], dtype=np.float32) for k, v in sep.stems.items()}
    stem_db = {k: _rms_db(v) for k, v in stems.items()}
    present = {k for k, v in stem_db.items() if v - mix_db > SILENT_STEM_DB}

    # --- rhythm
    prog.start("rhythm", "テンポ・拍子・小節線を解析しています")
    feats_mix = AudioFeatures(mix, SR)
    # semitones from A = 440 Hz (the transcription corrects it: E42) and how clearly the recording has one
    tuning, agreement = tuning_and_agreement(mix, SR)
    checked.info["tuning_cents"] = round(100 * tuning)
    checked.info["tuning_agreement"] = round(agreement, 3)
    rhythm: RhythmResult = analyze_rhythm(feats_mix, time_signature=_parse_ts(opts.time_signature),
                                          bpm_hint=opts.bpm)
    grid = rhythm.grid

    # --- transcription
    prog.start("transcribe", "音符を採譜しています")
    tracks: list[SourceTrack] = []
    tparams = TranscribeParams()
    engines_used: dict[str, str] = {}

    def poly(y: np.ndarray, label: str, frac: float, params: TranscribeParams | None = None) -> tuple[list[NoteEvent], str]:
        prog.update(f"{label}を採譜しています", frac)
        notes, eng = transcribe_poly(y, SR, params or tparams, opts.transcription)
        return notes, eng

    def mono_line(y: np.ndarray, label: str, frac: float, mode: str, rng: tuple[int, int]) -> tuple[list[NoteEvent], str]:
        if opts.melody_engine == "pyin":
            prog.update(f"{label}を採譜しています (pYIN)", frac)
            mp = MonoParams(min_pitch=rng[0], max_pitch=min(rng[1], 96))
            return transcribe_mono(y, SR, mp), "pyin"
        notes, eng = poly(y, label, frac)
        return extract_line(_in_range(notes, *rng), mode, monophonic_source=True), eng

    def split_bass(notes: list[NoteEvent], eng: str, stem: str, label: str, rms: float | None, keep: bool = False):
        """Polyphonic notes -> harmony track + bass line derived from its lowest voice.

        ``keep``: the harmony track keeps the bass notes too (an unseparated source is usually one
        instrument, e.g. a solo guitar, whose part needs its low notes); otherwise they move to the bass line.
        """
        bass = monophonize(_in_range(notes, BASS_RANGE[0], 52), "bottom")
        in_bass = {(round(n.start, 3), n.pitch) for n in bass} if len(bass) >= 4 else set()
        rest = notes if keep else [n for n in notes if (round(n.start, 3), n.pitch) not in in_bass]
        if rest:
            tracks.append(_track(stem, "harmony", rest, label, stem, eng, duration, rms))
        if in_bass:
            tracks.append(_track("bass_line", "bass", bass, "ベースライン（推定）", stem, eng, duration, None,
                                 derived=True))

    if sep.engine == "builtin-hpss":
        # the low-passed bass stem lacks the harmonics a pitch tracker needs: take the
        # lowest voice of the harmonic part instead (more accurate, one transcription pass)
        notes, eng = poly(stems["harmonic"], "伴奏", 0.0, HARMONY_PARAMS)
        split_bass(_in_range(notes, 23, 108), eng, "other", STEM_LABELS["other"], stem_db.get("harmonic"))
    elif sep.engine != "none":
        if "vocals" in stems and "vocals" in present:
            notes, eng = mono_line(stems["vocals"], "ボーカル", 0.0, "top", MELODY_RANGE)
            if notes:
                tracks.append(_track("vocals", "melody", notes, STEM_LABELS["vocals"], "vocals", eng, duration,
                                     stem_db["vocals"]))
        if "bass" in stems and "bass" in present:
            notes, eng = mono_line(stems["bass"], "ベース", 0.3, "bottom", BASS_RANGE)
            if notes:
                tracks.append(_track("bass", "bass", notes, STEM_LABELS["bass"], "bass", eng, duration,
                                     stem_db["bass"]))
        harmony_stems = [k for k in ("guitar", "piano", "other") if k in stems and k in present]
        for i, k in enumerate(harmony_stems):
            notes, eng = poly(stems[k], STEM_LABELS[k], 0.5 + 0.4 * i / max(1, len(harmony_stems)), HARMONY_PARAMS)
            notes = _in_range(notes, 28, 108)
            if notes:
                tracks.append(_track(k, "harmony", notes, STEM_LABELS[k], k, eng, duration, stem_db[k]))
    else:
        notes, eng = poly(mix, "ミックス", 0.0, SOLO_PARAMS)
        split_bass(_in_range(notes, 23, 108), eng, "mix", "全体（ミックス）", mix_db, keep=True)

    # top line of the accompaniment as a melody candidate when there is no vocal line
    if not any(t.kind == "melody" for t in tracks):
        src = next((t for t in tracks if t.kind == "harmony"), None)
        if src is not None:
            top = monophonize(_in_range(src.notes, 55, MELODY_RANGE[1]), "top")
            if len(top) >= 4:
                tracks.append(_track("melody", "melody", top, "メロディ（伴奏の最上声から推定）", src.stem,
                                     src.engine, duration, None, derived=True))
                warnings.append("ボーカルが検出されなかったため、伴奏の最上声をメロディ候補としました。")
    for t in tracks:
        engines_used[t.name] = t.engine
    if opts.transcription == "auto" and available_engines()["basic_pitch"] and any(t.engine == "nmf" for t in tracks):
        warnings.append("採譜モデル（Basic Pitch）の実行に失敗したため、精度の低い簡易方式（NMF）で採譜しました。")

    def optional(stage: str, fn, fallback=None):
        """Run a stage the rest of the analysis can do without: a failure becomes a warning, not an error."""
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - any failure of an optional stage
            warnings.append(f"{stage}に失敗したため、この段を省きました（{type(e).__name__}: {str(e)[:120]}）。")
            return fallback

    # --- drums
    if opts.drums:
        prog.start("drums", "ドラムを採譜しています")
        t = optional("ドラムの採譜", lambda: analyze_drums(stems, present, sep.approximate, stem_db, mix_db, duration))
        if t is not None:
            tracks.append(t)
            engines_used["drums"] = t.engine

    # --- instruments (with the drums known: in a band the lowest line is a bass)
    review_steps: list[dict] = []
    if opts.instruments:
        prog.start("instruments", "楽器を聞き分けています")

        def instruments() -> None:
            label_instruments(tracks, stems, SR, settle=False)
            if reviewer is not None and reviewer.wants("instruments") and any(t.kind != "drums" for t in tracks):
                prog.update("Claude に楽器を確認しています", 0.3)
                review_steps.append(review_instruments(reviewer, tracks, source or {}, sep.engine, duration))
            settle_lines(tracks)
            for t in tracks:
                if t.instrument_info.get("merged_bass"):  # the bass line went back into its instrument's part
                    t.stats = compute_stats(t.notes, duration, t.stats.rms_db)

        optional("楽器の聞き分け", instruments)

    # --- tonal
    prog.start("tonal", "調とコードを解析しています")
    key, key_res, chords = analyze_tonal(mix, stems, present, sep.engine, tracks, grid, opts)
    pitched_rate = sum(len(t.notes) for t in tracks if t.kind != "drums" and not t.derived) / max(duration, 1e-6)
    if pitched_rate < PITCHED_MIN_RATE and not opts.key:
        key_res.confidence = 0.0  # a key heard in drums: on Groove it said "sure" (1.0) for half the recordings
        warnings.append("音程のある楽器がほとんど聞こえないため（ドラムだけの録音など）、調とコードは参考になりません。")
    elif pitched_rate >= PITCHED_MIN_RATE and abs(tuning) >= TUNING_CORRECTION_MIN and agreement >= TUNING_MIN_AGREEMENT:
        warnings.append(f"録音の音程が A = 440 Hz から約 {100 * tuning:+.0f} セントずれていました"
                        "（古い録音・テープの回転むら・独自のチューニングなど）。ずれを補正して採譜しています。")

    # --- the beat level and the bar lines again, now that the notes, drums and chords are known
    if not opts.bpm:
        grid = optional("テンポの見直し", lambda: refine_tempo_level(grid, tracks), grid)
    grid = optional("小節線の見直し", lambda: refine_bar_lines(feats_mix, grid, tracks, chords), grid)
    fixed = tuple(k for k, v in (("tempo", opts.bpm), ("time_signature", opts.time_signature)) if v)
    if reviewer is not None and reviewer.wants("rhythm") and len(fixed) < 2:
        prog.update("Claude にテンポと拍子を確認しています", 0.99)
        checked_rhythm = optional("Claude によるテンポと拍子の確認", lambda: review_rhythm(
            reviewer, grid, rhythm, tracks, chords, key, source or {}, fixed, feats_mix))
        if checked_rhythm is not None:
            grid, step = checked_rhythm
            review_steps.append(step)

    warnings += rhythm_doubts(rhythm, grid, opts)
    if rhythm.tempo_change and rhythm.raw_beats is not None and rhythm.raw_beats.size > 1:
        scale = grid.tempo * float(np.median(np.diff(rhythm.raw_beats))) / 60.0  # tracked pulse -> written beat
        a, b = (x * scale for x in rhythm.tempo_change)
        warnings.append(f"テンポが徐々に{'速く' if b > a else '遅く'}なっています（約 {a:.0f} → {b:.0f} BPM）。"
                        "楽譜のテンポは平均の値です。")

    # --- quantization
    prog.start("quantize", "音符を拍に合わせています")
    first = _first_event_time(tracks)
    if first is not None:
        grid.trim_leading(first)
    _quantize_tracks(tracks, grid, opts.quantize, rhythm.subdivision)
    chart = quantize_chords(chords, grid)
    off = quantize_offset_ms(tracks)
    if off is not None and off >= QUANTIZE_WARN_MS:
        warnings.append(f"音符が拍から平均 {off:.0f} ms ずれています。テンポや拍の推定が合っていない可能性があります"
                        "（テンポや拍子を指定して解析し直すと改善する場合があります）。")
    prog.close()

    result = AnalysisResult(
        source=source or {"type": "audio", "name": "audio"}, duration=duration, grid=grid,
        rhythm={k: v for k, v in rhythm.to_dict().items() if k != "grid"},
        key=key, key_confidence=key_res.confidence,
        key_candidates=[(k.name, float(s)) for k, s in key_res.candidates],
        chords=chords, chord_chart=chart, tracks=tracks,
        separation={"engine": sep.engine, "approximate": sep.approximate,
                    "stems": sorted(stems), "present": sorted(present),
                    "stem_rms_db": {k: round(v - mix_db, 2) for k, v in stem_db.items()}},
        engines={"available": available_engines(), "used": engines_used},
        options=opts.to_dict(), warnings=warnings, timings=prog.timings, input=checked.info)
    if review_steps:
        result.review = {"steps": review_steps, "model": str(getattr(reviewer, "model", "")),
                         "usage": dict(getattr(reviewer, "usage", {}) or {})}
    if opts.keep_stems:
        result.stems = stems
    return result


# ---------------------------------------------------------------------------
# Claude's check points (msm.arrange.review asks; the answers are applied here)
# ---------------------------------------------------------------------------
REVIEW_FAMILIES = ("keyboard", "organ", "guitar", "strings", "brass", "wind", "synth", "bass", "voice")
INSTRUMENT_NAMES = {"keyboard": "ピアノ", "organ": "オルガン", "guitar": "ギター", "strings": "弦楽器",
                    "brass": "金管楽器", "wind": "木管楽器", "synth": "シンセ", "bass": "ベース", "voice": "歌", "": "不明"}


def review_instruments(reviewer, tracks: list[SourceTrack], source: dict, separation: str, duration: float) -> dict:
    """Claude's instrument for each pitched track; applied when it is sure (high / medium)."""
    pitched = [t for t in tracks if t.kind != "drums" and t.notes]
    ans = reviewer.instruments(pitched, source=source, separation=separation, duration=duration)
    if ans is None:
        return {"step": "instruments", "state": "failed", "error": str(reviewer.error or "Claude の答えがありません")}
    by_name = {t.name: t for t in pitched}
    changes = []
    for row in ans["tracks"]:
        t = by_name.get(str(row.get("track")))
        fam = str(row.get("instrument") or "keep")
        if t is None or fam == "keep" or fam not in REVIEW_FAMILIES or fam == t.instrument:
            continue
        sure = row.get("confidence") in ("high", "medium")
        changes.append({"track": t.name, "label": t.label, "before": INSTRUMENT_NAMES.get(t.instrument, t.instrument),
                        "after": INSTRUMENT_NAMES.get(fam, fam), "confidence": str(row.get("confidence") or ""),
                        "reason": str(row.get("reason") or "")[:300], "applied": sure})
        if sure:
            before = {k: v for k, v in (t.instrument_info or {}).items() if k != "probs"}
            t.instrument_info = {"by": "claude", "confidence": 0.9 if row.get("confidence") == "high" else 0.7,
                                 "reason": changes[-1]["reason"], "before": {"instrument": t.instrument, **before},
                                 **({"probs": t.instrument_info["probs"]} if (t.instrument_info or {}).get("probs") else {})}
            t.instrument = fam
    return {"step": "instruments", "state": "applied" if any(c["applied"] for c in changes) else "unchanged",
            "song": ans["song"], "summary": ans["summary"], "changes": changes}


def review_rhythm(reviewer, grid: BeatGrid, rhythm: RhythmResult, tracks: list[SourceTrack],
                  chords: list[ChordSegment], key: Key, source: dict, fixed: tuple[str, ...],
                  feats: AudioFeatures) -> tuple[BeatGrid, dict]:
    """Claude's tempo level and meter; applied (and the bar lines placed again) when it is sure (high)."""
    ans = reviewer.rhythm(grid=grid, rhythm=rhythm.to_dict(), tracks=tracks, chords=chords, key=key, source=source,
                          fixed=fixed)
    if ans is None:
        return grid, {"step": "rhythm", "state": "failed", "error": str(reviewer.error or "Claude の答えがありません")}
    before = {"tempo": round(grid.tempo, 1), "time_signature": str(grid.time_signature)}
    step = {"step": "rhythm", "state": "unchanged", "song": ans["song"], "reason": ans["reason"],
            "confidence": ans["confidence"], "proposed": {"tempo": ans["tempo"], "time_signature": ans["time_signature"]},
            "before": before, "after": before}
    tempo = ans["tempo"] if "tempo" not in fixed else "keep"
    meter = ans["time_signature"] if "time_signature" not in fixed else "keep"
    if ans["confidence"] != "high" or (tempo == "keep" and meter in ("keep", str(grid.time_signature))):
        return grid, step
    new = grid
    try:
        if tempo in ("half", "double"):
            new = new.scaled(0.5 if tempo == "half" else 2)
        if meter != "keep" and meter != str(new.time_signature):
            new = new.with_meter(TimeSignature.parse(meter))
    except ValueError as e:
        step["error"] = f"適用できませんでした: {e}"
        return grid, step
    new = refine_bar_lines(feats, new, tracks, chords)
    step.update(state="applied", after={"tempo": round(new.tempo, 1), "time_signature": str(new.time_signature)})
    return new, step


def analyze_drums(stems: dict[str, np.ndarray], present: set[str], approximate: bool, stem_db: dict[str, float],
                  mix_db: float, duration: float) -> SourceTrack | None:
    """The drum track transcribed from the drum stem (None when there is no audible drum part)."""
    drum_src = stems.get("drums")
    if drum_src is None or "drums" not in present:
        return None
    dparams = DrumParams.for_approximate_stem() if approximate else DrumParams()
    hits = transcribe_drums(drum_src, SR, dparams)
    if approximate and not _approx_drums_present(hits, stem_db["drums"] - mix_db):
        hits = []
    if len(hits) < 4:
        return None
    t = SourceTrack("drums", "drums", drum_hits=hits, label=STEM_LABELS["drums"], stem="drums",
                    engine="onset-classifier")
    t.stats = SourceStats(note_count=len(hits), rms_db=stem_db["drums"], notes_per_second=len(hits) / duration,
                          active_ratio=_drum_active_ratio(hits, duration))
    return t


PITCHED_MIN_RATE = 1.0  # pitched notes per second: drum-only Groove recordings <= 1.5 (median 0.1), music >= 1.7
TEMPO_DOUBT = 0.5  # below it 60 % of the tempi were wrong (and 1 in 8 recordings get the note): round 6
METER_DOUBT = 0.5  # below it every time signature was wrong (32 of 32), catching 32 of the 39 wrong ones


def rhythm_doubts(rhythm: RhythmResult, grid: BeatGrid, opts: AnalysisOptions) -> list[str]:
    """Notes on a tempo or time signature the analysis is unsure of, unless the user gave it or a later stage
    (the snare check, Claude) has decided it again."""
    out = []
    if not opts.bpm and rhythm.tempo_confidence < TEMPO_DOUBT and abs(grid.tempo / rhythm.tempo - 1) < 0.04:
        alt = rhythm.alternative_tempo(grid.tempo)
        out.append(f"テンポ（約 {grid.tempo:.0f} BPM）は確信が低めです。"
                   + (f"約 {alt:.0f} BPM の可能性もあります。" if alt and abs(alt / grid.tempo - 1) > 0.1 else "")
                   + "テンポを指定して解析し直すと確実です。")
    if (not opts.time_signature and rhythm.meter_confidence < METER_DOUBT
            and str(grid.time_signature) == str(rhythm.time_signature)):
        other = "4/4" if str(grid.time_signature) != "4/4" else "ほかの拍子"
        out.append(f"拍子（{grid.time_signature}）は確信が低めです。{other}の可能性もあります"
                   "（拍子を指定して解析し直すと確実です）。")
    return out


def analyze_tonal(mix: np.ndarray, stems: dict[str, np.ndarray], present: set[str], engine: str,
                  tracks: list[SourceTrack], grid: BeatGrid, opts: AnalysisOptions) -> tuple[Key, KeyResult, list[ChordSegment]]:
    """Key and chords from the separated stems, the transcribed tracks and the beat grid."""
    feats_acc, bass_feats = tonal_features(mix, stems, present, engine)
    return estimate_tonal(feats_acc, bass_feats, tracks, grid, opts)


def tonal_features(mix: np.ndarray, stems: dict[str, np.ndarray], present: set[str],
                   engine: str) -> tuple[AudioFeatures, AudioFeatures | None]:
    """The accompaniment (chord chroma) and bass-stem features the key / chord stage listens to."""
    # Chord chroma from the accompaniment *without* the bass (bass harmonics would add a
    # spurious fifth, e.g. C/E -> Em); bass evidence comes from the bass stem instead.
    acc_keys = [k for k in stems if k not in ("vocals", "drums", "harmonic", "bass") and k in present]
    if engine == "builtin-hpss":
        acc = stems["harmonic"]
    elif acc_keys:
        acc = np.sum([stems[k] for k in acc_keys], axis=0)
    elif "bass" in present:
        acc = stems["bass"]
    else:
        acc = mix
    feats_acc = AudioFeatures(acc, SR)
    bass_feats = AudioFeatures(stems["bass"], SR) if "bass" in stems and "bass" in present else None
    return feats_acc, bass_feats


def estimate_tonal(feats_acc: AudioFeatures, bass_feats: AudioFeatures | None, tracks: list[SourceTrack],
                   grid: BeatGrid, opts: AnalysisOptions) -> tuple[Key, KeyResult, list[ChordSegment]]:
    """Key and chords from accompaniment / bass features and the transcribed tracks."""
    bass_track = next((t for t in tracks if t.kind == "bass"), None)
    bass_notes = bass_track.notes if bass_track else None
    # a melody derived from the accompaniment is contained in it: de-emphasise its non-chord tones
    embedded_melody = next((t.notes for t in tracks if t.kind == "melody" and t.derived), None)
    melody = [n for t in tracks if t.kind == "melody" for n in t.notes] or None
    pitched = [n for t in tracks if t.kind != "drums" and not t.derived for n in t.notes]
    cparams = ChordParams(vocabulary=opts.chord_vocabulary).for_texture(mean_polyphony(pitched))
    key_override = Key.parse(opts.key) if opts.key else None
    key_res = estimate_key(feats_acc, notes=melody)
    key = key_override or key_res.key

    def chords_for(k: Key) -> list[ChordSegment]:
        return recognize_chords(feats_acc, grid, k, cparams, bass_notes=bass_notes, bass_feats=bass_feats,
                                melody_notes=embedded_melody)

    chords = chords_for(key)
    if key_override is None:
        # the second pass weighs the melody's notes too (GuitarSet: solo key 52.6 -> 57.3 %)
        key_res = estimate_key(feats_acc, notes=melody, chords=chords)
        if key_res.key != key:
            key = key_res.key
            chords = chords_for(key)
    else:
        key_res = KeyResult(key_override, 1.0, [(key_override, 1.0)])
    return key, key_res, chords


def _track(name: str, kind: str, notes: list[NoteEvent], label: str, stem: str | None, engine: str,
           duration: float, rms_db: float | None, derived: bool = False) -> SourceTrack:
    return SourceTrack(name, kind, notes=notes, stats=compute_stats(notes, duration, rms_db), label=label,
                       stem=stem, engine=engine, derived=derived)


CYMBALS = ("hihat", "hihat_open", "crash", "ride")


def _approx_drums_present(hits, rel_db: float) -> bool:
    """Does an approximate (HPSS) percussive part contain a drum kit, or only note attacks?

    Without a kit the percussive part holds the attacks of pitched instruments: it is quieter
    and has no cymbals. A kit is assumed if the part is loud, or fairly loud with cymbals.
    """
    if not hits or rel_db < -24.0:
        return False
    cymbal_share = sum(h.instrument in CYMBALS for h in hits) / len(hits)
    return rel_db >= -20.0 or cymbal_share >= 0.1


def _drum_active_ratio(hits, duration: float, window: float = 2.0) -> float:
    if duration <= 0 or not hits:
        return 0.0
    n_win = max(1, int(math.ceil(duration / window)))
    active = {min(n_win - 1, int(h.time // window)) for h in hits}
    return len(active) / n_win


def refine_bar_lines(feats: AudioFeatures, grid: BeatGrid, tracks: list[SourceTrack],
                     chords: list[ChordSegment]) -> BeatGrid:
    """The grid with its bar lines re-placed from the audio plus the transcribed notes, drums and chords."""
    hits = [h for t in tracks if t.kind == "drums" for h in t.drum_hits]
    downbeat = refine_downbeat(
        feats, grid,
        low_note_onsets=[n.start for t in tracks if t.kind != "drums" for n in t.notes if n.pitch < 52],
        kick_times=[h.time for h in hits if h.instrument == "kick"],
        crash_times=[h.time for h in hits if h.instrument == "crash"],
        chord_starts=[c.start for c in chords[1:]])
    if downbeat % grid.beats_per_bar == grid.downbeat_index % grid.beats_per_bar:
        return grid
    return grid.with_meter(grid.time_signature, downbeat)


# A snare on only one beat in four, always in the same place, at a fast tempo: the beats are eighth notes, and
# the backbeat (snare on 2 and 4) falls on every other beat of the real tempo. Halving then fixes a double-tempo
# reading. Groove / BabySlakh (drums transcribed from the mix): tempo right 6 / 6 / 2 more, 1 / 0 / 0 fewer in the
# first 120 Groove takes / the 100 added later / BabySlakh. A lower tempo bound (140) also halved fast
# half-time grooves whose click is the fast tempo (6 more wrong in the first 120).
HALVE_MIN_BPM = 150.0
HALVE_MAX_SNARE_RATE = 0.35  # share of beats with a snare on it
HALVE_MIN_SLOT_SHARE = 0.6  # share of those snares in the same one of four beats
HALVE_MIN_SNARES = 6


def _beats_hit(beat_times: np.ndarray, times, tol: float = 0.15) -> np.ndarray:
    """Indices of the beats that ``times`` fall on (within ``tol`` of a beat period), one entry per event."""
    bt = beat_times
    times = np.asarray(times, dtype=float)
    times = times[(times > bt[0]) & (times < bt[-1])]
    j = np.clip(np.searchsorted(bt, times) - 1, 0, bt.size - 2)
    pos = (times - bt[j]) / (bt[j + 1] - bt[j])
    on = (pos < tol) | (pos > 1 - tol)
    return j[on] + np.round(pos[on]).astype(int)


def refine_tempo_level(grid: BeatGrid, tracks: list[SourceTrack]) -> BeatGrid:
    """Half the beat rate if the snare says the beats are eighth notes (see HALVE_*); else ``grid``.

    Of the two halves, the one the kicks and snares fall on is kept (the snare's own slot picked the off-beat
    half in 3 of 17 halved takes; kick and snare together in none).
    """
    ts = grid.time_signature
    if grid.beats_per_bar not in (2, 4) or ts.is_compound or ts.denominator != 4 or grid.tempo < HALVE_MIN_BPM:
        return grid
    bt = grid.beat_times
    hits = [h for t in tracks if t.kind == "drums" for h in t.drum_hits]
    snare = np.unique(_beats_hit(bt, [h.time for h in hits if h.instrument == "snare"]))
    if snare.size < HALVE_MIN_SNARES or snare.size / (bt.size - 1) > HALVE_MAX_SNARE_RATE:
        return grid
    if max(np.mean(snare % 4 == r) for r in range(4)) < HALVE_MIN_SLOT_SHARE:
        return grid
    both = _beats_hit(bt, [h.time for h in hits if h.instrument in ("kick", "snare")])
    keep = bt[int(np.sum(both % 2 == 1) > np.sum(both % 2 == 0))::2]
    if keep.size < 3:
        return grid
    beats = complete_beats(keep, grid.duration)
    head = int(np.searchsorted(beats, keep[0] - 1e-9))
    return BeatGrid(beats, grid.beats_per_bar, head, ts, grid.duration)  # bar lines: refine_bar_lines


# Mean distance of the played notes from the grid they were written on. Above this the beats are often wrong
# (GuitarSet / BabySlakh / their YouTube-like copies, 481 recordings: beat F 0.72 below 20 ms, 0.48 at 40-50 ms)
QUANTIZE_WARN_MS = 40.0


def quantize_offset_ms(tracks: list[SourceTrack]) -> float | None:
    """Mean onset error of the quantization over the played (not derived, not swung) pitched tracks."""
    errs = [(t.quantize_report["mean_abs_error_ms"], t.quantize_report["n_events"]) for t in tracks
            if t.kind != "drums" and not t.derived and (t.quantize_report or {}).get("n_events")
            and not t.quantize_report.get("swing")]
    total = sum(n for _, n in errs)
    return sum(e * n for e, n in errs) / total if total else None


def _first_event_time(tracks: list[SourceTrack]) -> float | None:
    times = [n.start for t in tracks for n in t.notes] + [h.time for t in tracks for h in t.drum_hits]
    return min(times) if times else None


def _quantize_tracks(tracks: list[SourceTrack], grid: BeatGrid, qparams: QuantizeParams, subdivision: str) -> None:
    for t in tracks:
        if t.kind == "drums":
            t.q_drum_hits, rep = quantize_drums(t.drum_hits, grid, qparams, subdivision)
        else:
            t.q_notes, rep = quantize_notes(t.notes, grid, qparams, monophonic=t.kind in ("melody", "bass"),
                                            subdivision=subdivision)
        t.quantize_report = rep.to_dict()


# ---------------------------------------------------------------------------
# MIDI analysis
# ---------------------------------------------------------------------------
def analyze_midi(path: str | Path, options: AnalysisOptions | None = None,
                 progress: ProgressFn | None = None) -> AnalysisResult:
    from ..audio.midi_io import gm_program_family, load_midi

    opts = options or AnalysisOptions()
    opts.validate()
    prog = _Progress(progress)
    prog.start("load", "MIDI を読み込んでいます")
    mid = load_midi(path)
    ts = _parse_ts(opts.time_signature) or mid.time_signature
    duration = max(mid.duration, 1.0)
    if ts == mid.time_signature:
        felt = np.asarray(mid.beat_times, dtype=float)  # felt beats from the tempo map
    else:  # meter override: rebuild felt beats from the quarter-note positions
        q_per_beat_midi = mid.time_signature.beat_quarters
        q_times = mid.beat_times
        n_q = (q_times.size - 1) * q_per_beat_midi
        n_felt = int(math.floor(n_q / ts.beat_quarters)) + 1
        felt = np.interp(np.arange(n_felt) * ts.beat_quarters / q_per_beat_midi, np.arange(q_times.size), q_times)
    if felt.size < 2:
        felt = np.array([0.0, 60.0 / max(mid.tempo, 1.0) * ts.beat_quarters])
    midi_tracks, tempo_changes, downbeat = mid.tracks, list(mid.tempo_changes), 0
    if opts.offset > 0 or opts.duration:  # an excerpt, as for audio
        if opts.offset >= duration:
            raise AnalysisError(f"開始位置（{opts.offset:.1f} 秒）が MIDI の長さ（{duration:.1f} 秒）を超えています")
        midi_tracks, tempo_changes, felt, downbeat, duration = _midi_excerpt(
            mid.tracks, mid.tempo_changes, felt, ts.beats_per_bar, opts.offset,
            min(duration, opts.offset + opts.duration) if opts.duration else duration)
    grid = BeatGrid(felt, ts.beats_per_bar, downbeat, ts, duration)

    prog.start("transcribe", "トラックを整理しています")
    tracks: list[SourceTrack] = []
    used_names: set[str] = set()
    for i, mt in enumerate(midi_tracks):
        base = (mt.name or f"track{i + 1}").strip() or f"track{i + 1}"
        name = base
        k = 2
        while name in used_names:
            name, k = f"{base}_{k}", k + 1
        used_names.add(name)
        if mt.is_drum:
            if mt.drum_hits:
                t = SourceTrack(name, "drums", drum_hits=list(mt.drum_hits), label=mt.name or "ドラム",
                                engine="midi")
                t.stats = SourceStats(note_count=len(mt.drum_hits),
                                      notes_per_second=len(mt.drum_hits) / duration,
                                      active_ratio=_drum_active_ratio(mt.drum_hits, duration))
                tracks.append(t)
            continue
        if not mt.notes:
            continue
        stats = compute_stats(mt.notes, duration)
        family = gm_program_family(mt.program)
        if family == "bass" or (stats.pitch_median is not None and stats.pitch_median < 48 and stats.mean_polyphony < 1.2):
            kind = "bass"
        elif stats.mean_polyphony < 1.15:
            kind = "melody"
        else:
            kind = "harmony"
        # the program names the instrument; program 0 on a melody is usually just "no program given"
        inst = "" if kind == "melody" and mt.program == 0 else GM_FAMILY.get(family, "")
        tracks.append(SourceTrack(name, kind, notes=list(mt.notes), stats=stats, label=mt.name or name,
                                  engine=f"midi:{family}", instrument=inst,
                                  instrument_info={"by": "midi", "program": mt.program} if inst else {}))

    prog.start("tonal", "調とコードを解析しています")
    pitched = [n for t in tracks if t.kind != "drums" for n in t.notes]
    bass_notes = [n for t in tracks if t.kind == "bass" for n in t.notes] or None
    key_override = Key.parse(opts.key) if opts.key else None
    cparams = ChordParams(vocabulary=opts.chord_vocabulary)
    if key_override:
        key, key_res = key_override, KeyResult(key_override, 1.0, [(key_override, 1.0)])
    elif mid.key is not None:
        key, key_res = mid.key, KeyResult(mid.key, 1.0, [(mid.key, 1.0)])
    else:
        key_res = estimate_key(notes=pitched) if pitched else KeyResult(Key(0, "major"), 0.0, [])
        key = key_res.key
    chords = recognize_chords_from_notes(pitched, grid, duration, key, cparams, bass_notes=bass_notes)
    if key_override is None and mid.key is None and chords:
        key_res = estimate_key(notes=pitched, chords=chords)
        key = key_res.key

    prog.start("quantize", "音符を拍に合わせています")
    _quantize_tracks(tracks, grid, opts.quantize, "binary")
    chart = quantize_chords(chords, grid)
    prog.close()
    return AnalysisResult(
        source={"type": "midi", "name": Path(path).name}, duration=duration, grid=grid,
        rhythm={"tempo": round(grid.tempo, 3), "tempo_confidence": 1.0, "meter_confidence": 1.0,
                "subdivision": "binary", "time_signature": str(ts),
                "tempo_changes": [[round(t, 4), round(b, 3)] for t, b in tempo_changes]},
        key=key, key_confidence=key_res.confidence,
        key_candidates=[(k.name, float(s)) for k, s in key_res.candidates],
        chords=chords, chord_chart=chart, tracks=tracks, separation={"engine": "midi", "approximate": False},
        engines={"used": {t.name: t.engine for t in tracks}}, options=opts.to_dict(), warnings=[],
        timings=prog.timings)


def _midi_excerpt(tracks, tempo_changes, felt: np.ndarray, beats_per_bar: int, start: float, end: float):
    """The part [start, end) of a MIDI file, moved to start at 0: (tracks, tempo changes, felt beats, downbeat
    index, duration). Notes sounding across the edges are cut at them; the bars keep their place."""
    from dataclasses import replace

    from ..model import DrumHit

    out = []
    for mt in tracks:
        notes = [NoteEvent(max(n.start, start) - start, min(n.end, end) - start, n.pitch, n.velocity, n.confidence)
                 for n in mt.notes if n.end > start and n.start < end and min(n.end, end) - max(n.start, start) > 1e-3]
        hits = [DrumHit(h.time - start, h.instrument, h.velocity) for h in mt.drum_hits if start <= h.time < end]
        out.append(replace(mt, notes=notes, drum_hits=hits))
    before = [bpm for t, bpm in tempo_changes if t <= start]
    changes = ([(0.0, before[-1])] if before else []) + [(t - start, bpm) for t, bpm in tempo_changes if start < t < end]
    first = max(0, int(np.searchsorted(felt, start + 1e-9)) - 1)  # the last beat at or before the start
    period = float(np.median(np.diff(felt))) if felt.size > 1 else 0.5
    beats = felt[first:]
    beats = beats[beats <= end + 2 * period] - start
    if beats.size < 2:
        beats = np.array([beats[0] if beats.size else 0.0, (beats[0] if beats.size else 0.0) + period])
    return out, changes, beats, (-first) % beats_per_bar, max(end - start, 1.0)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def analyze(source: str | Path, options: AnalysisOptions | None = None, progress: ProgressFn | None = None,
            work_dir: str | Path | None = None, reviewer=None) -> AnalysisResult:
    """Analyse an audio/video file, a MIDI file or a URL (YouTube etc.).

    ``reviewer``: Claude's check points during an audio analysis (see :func:`analyze_audio`); a MIDI file
    names its instruments and tempo itself.

    Only analyse material you have the right to use. Downloading from video
    sites may be restricted by their terms of service.
    """
    opts = options or AnalysisOptions()
    opts.validate()
    src = str(source)
    if is_url(src):
        from ..audio.fetch import download_audio

        tmp = None
        if work_dir is None:
            tmp = tempfile.TemporaryDirectory(prefix="msm_dl_")
            work_dir = tmp.name
        try:
            def dl_progress(frac: float, message: str = ""):
                if progress:
                    progress("音声をダウンロードしています", 0.05 * min(1.0, max(0.0, frac)))

            fetched = download_audio(src, work_dir, max_duration=opts.max_duration, progress=dl_progress)
            audio = load_audio(fetched.path, max_duration=opts.max_duration)
            info = {"type": "url", "name": fetched.title, "url": fetched.source_url, "title": fetched.title,
                    "uploader": fetched.uploader, "extractor": fetched.extractor}
            # the download took the first 5 %: keep the overall progress monotonic
            rest = (lambda m, f: progress(m, 0.05 + 0.95 * f)) if progress else None
            return analyze_audio(audio, opts, rest, info, reviewer=reviewer)
        finally:
            if tmp is not None:
                tmp.cleanup()
    p = Path(src)
    if not p.exists():
        raise AudioLoadError(f"ファイルが見つかりません: {p}")
    if p.suffix.lower() in MIDI_EXTENSIONS:
        return analyze_midi(p, opts, progress)
    audio = load_audio(p, max_duration=opts.max_duration)
    return analyze_audio(audio, opts, progress, {"type": "file", "name": p.name}, reviewer=reviewer)
