"""Telling instruments apart (msm.analysis.timbre) and the part suggestions that follow from it."""

from __future__ import annotations

import json

import numpy as np
import pytest

from msm.analysis.parts import family_of, suggest_parts
from msm.analysis.pipeline import GM_FAMILY, compute_stats
from msm.analysis.timbre import (FAMILIES, FEATURE_NAMES, HOP, N_FFT, OWN_BASS_MAX, Spectrum, TimbreModel,
                                 estimate_instrument, label_instruments, note_features, note_probs, settle_lines,
                                 stem_audio, timbre_model)
from msm.model import DrumHit, NoteEvent, SourceTrack

SR = 22050


def tone(pitch: int, dur: float, partials: list[float], decay: float = 0.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    f0 = 440.0 * 2 ** ((pitch - 69) / 12)
    y = sum(a * np.sin(2 * np.pi * k * f0 * t) for k, a in enumerate(partials, 1))
    env = np.minimum(1.0, t / 0.005) * np.exp(-decay * t)
    return (0.3 * y * env).astype(np.float32)


def line(pitches, step=0.5, dur=0.45, partials=(1.0, 0.5, 0.3, 0.2), decay=3.0):
    y = np.zeros(int((len(pitches) * step + 1.0) * SR), dtype=np.float32)
    notes = []
    for i, p in enumerate(pitches):
        s = int((0.2 + i * step) * SR)
        x = tone(p, dur, list(partials), decay)
        y[s:s + x.size] += x
        notes.append(NoteEvent(0.2 + i * step, 0.2 + i * step + dur, p, 90))
    return y, notes


def track(name, kind, pitches, poly=1, derived=False, label="", stem=None, instrument="", info=None):
    notes = [NoteEvent(i * 0.5, i * 0.5 + 0.45, p + 4 * k, 90) for i, p in enumerate(pitches) for k in range(poly)]
    t = SourceTrack(name, kind, notes=notes, derived=derived, label=label or name, stem=stem or name,
                    instrument=instrument, instrument_info=dict(info or {}))
    t.stats = compute_stats(notes, len(pitches) * 0.5 + 1)
    return t


def recommended(sugs):
    return [(s.part.source, s.part.instrument, s.part.notation) for s in sugs if s.recommended]


# ----------------------------------------------------------------------------- features and model
def test_features_of_a_harmonic_tone():
    y, notes = line([57, 60, 64, 69])
    X = note_features(Spectrum.of(y, SR), notes)
    assert X.shape == (4, len(FEATURE_NAMES)) and np.isfinite(X).all()
    col = {n: X[:, i] for i, n in enumerate(FEATURE_NAMES)}
    assert np.allclose(col["p2_rel"], 20 * np.log10(0.5), atol=1.5)  # the second partial at half the first
    assert (col["decay_db_s"] < -10).all()  # a decaying tone
    assert (np.abs(col["inharm_cents"]) < 5).all()  # exact multiples of f0
    assert np.allclose(col["pitch"], np.array([57, 60, 64, 69]) / 100)


def test_features_skip_unreachable_notes():
    y, notes = line([60])
    notes = notes + [NoteEvent(30.0, 31.0, 60, 90), NoteEvent(0.2, 0.6, 140, 90)]  # after the audio; above Nyquist
    X = note_features(Spectrum.of(y, SR), notes)
    assert np.isfinite(X[0]).all() and np.isnan(X[1:]).all()


def test_spectrum_is_computed_per_note():
    y = np.random.default_rng(0).normal(0, 0.1, SR).astype(np.float32)
    spec = Spectrum.of(y, SR)
    assert spec.n_frames == 1 + (y.size - N_FFT) // HOP
    block = spec.block(3, 6)
    frame = y[4 * HOP:4 * HOP + N_FFT] * np.hanning(N_FFT)
    assert block.shape == (N_FFT // 2 + 1, 3) and np.allclose(block[:, 1], np.abs(np.fft.rfft(frame)), atol=1e-3)
    assert Spectrum.of(np.zeros(100, dtype=np.float32), SR).n_frames == 1  # shorter than one frame: padded


def test_model_file_loads_and_predicts():
    model = timbre_model()
    assert model is not None and model.classes == FAMILIES
    assert model.info.get("features") == list(FEATURE_NAMES)  # trained on these features, in this order
    y, notes = line([48, 52, 55, 60, 64, 67])
    P = note_probs(Spectrum.of(y, SR), notes)
    assert P.shape == (6, len(FAMILIES)) and np.allclose(P.sum(axis=1), 1)
    again = TimbreModel(json.loads(json.dumps(model.to_dict())))
    X = note_features(Spectrum.of(y, SR), notes)
    assert np.allclose(again.predict_proba(X), model.predict_proba(X))


def test_estimate_excludes_families():
    y, notes = line([36, 38, 40, 43, 45, 47, 48, 50])
    spec = Spectrum.of(y, SR)
    est = estimate_instrument(spec, notes, exclude=("bass",))
    assert est is not None and est.family in FAMILIES and est.family != "bass" and "bass" not in est.probs
    assert abs(sum(est.probs.values()) - 1) < 1e-6 and est.confidence == est.probs[est.family] and est.notes == 8
    assert estimate_instrument(spec, notes[:3]) is None  # too few notes to say
    assert est.to_dict()["family"] == est.family


# ----------------------------------------------------------------------------- labelling tracks
def test_stems_name_their_instrument_and_the_rest_is_estimated():
    vy, vnotes = line([64, 65, 67, 69, 71, 72])
    by, bnotes = line([36, 38, 40, 41, 43, 45])
    oy, onotes = line([60, 64, 67, 72, 71, 69], partials=(1.0, 0.7, 0.5, 0.4, 0.3))
    tracks = [SourceTrack("vocals", "melody", notes=vnotes, stem="vocals"),
              SourceTrack("bass", "bass", notes=bnotes, stem="bass"),
              SourceTrack("other", "harmony", notes=onotes, stem="other")]
    label_instruments(tracks, {"vocals": vy, "bass": by, "other": oy}, SR)
    assert [t.instrument for t in tracks[:2]] == ["voice", "bass"]
    assert tracks[0].instrument_info == {"by": "stem"}
    other = tracks[2]
    assert other.instrument in FAMILIES and other.instrument != "bass" and other.instrument_info["by"] == "model"
    assert set(other.instrument_info) >= {"confidence", "probs", "notes"}


def test_builtin_accompaniment_is_heard_in_the_harmonic_part():
    stems = {"other": np.zeros(10), "harmonic": np.ones(10)}
    assert stem_audio("other", stems) is stems["harmonic"]
    assert stem_audio("bass", stems) is None and stem_audio(None, stems) is None
    assert stem_audio("other", {"other": stems["other"]}) is stems["other"]


def bass_line(p_bass: float, family: str = "keyboard"):
    probs = {family: 1 - p_bass, "bass": p_bass}
    return track("bass_line", "bass", [36, 40, 43, 45], derived=True, stem="mix", instrument=family,
                 info={"by": "model", "confidence": 1 - p_bass, "probs": probs})


def test_lines_follow_their_instrument():
    harmony = track("mix", "harmony", [60, 64, 67, 72], poly=2, instrument="keyboard",
                    info={"by": "model", "confidence": 0.8})
    melody = track("melody", "melody", [72, 74, 76, 77], derived=True, stem="mix")
    low = bass_line(OWN_BASS_MAX - 0.1)  # a pianist's left hand: its notes go back into the piano part
    n0 = len(harmony.notes)
    settle_lines([harmony, low, melody])
    assert melody.instrument == "keyboard" and melody.instrument_info["by"] == "source"
    assert low.instrument == "keyboard" and harmony.instrument_info["merged_bass"] == 4
    assert len(harmony.notes) == n0 + 4 and harmony.notes == sorted(harmony.notes, key=lambda n: (n.start, n.pitch, n.end))
    settle_lines([harmony, low, melody])  # nothing is added twice
    assert len(harmony.notes) == n0 + 4


@pytest.mark.parametrize("p_bass, drums, expected", [
    (OWN_BASS_MAX + 0.05, False, "bass"),  # sounds like a bass
    (OWN_BASS_MAX - 0.1, True, "bass"),  # a band: the lowest line is the bass
    (OWN_BASS_MAX - 0.1, False, "keyboard"),
])
def test_bass_line_or_left_hand(p_bass, drums, expected):
    harmony = track("mix", "harmony", [60, 64, 67, 72], poly=2, instrument="keyboard",
                    info={"by": "model", "confidence": 0.8})
    low = bass_line(p_bass)
    tracks = [harmony, low] + ([SourceTrack("drums", "drums", drum_hits=[DrumHit(0.0, "kick", 100)])] if drums else [])
    settle_lines(tracks)
    assert low.instrument == expected
    assert ("merged_bass" in harmony.instrument_info) == (expected != "bass")
    if expected == "bass":
        assert low.instrument_info["by"] == "line"


def test_claude_decides_the_lines_it_named():
    harmony = track("mix", "harmony", [60, 64, 67], poly=2, instrument="guitar", info={"by": "model", "confidence": 0.9})
    melody = track("melody", "melody", [72, 74, 76], derived=True, stem="mix", instrument="strings",
                   info={"by": "claude", "confidence": 0.9})
    low = track("bass_line", "bass", [36, 40, 43], derived=True, stem="mix", instrument="bass",
                info={"by": "claude", "confidence": 0.9})
    settle_lines([harmony, low, melody])
    assert melody.instrument == "strings" and low.instrument == "bass" and "merged_bass" not in harmony.instrument_info


def test_instrument_round_trips():
    t = track("other", "harmony", [60, 64], instrument="guitar", info={"by": "model", "confidence": 0.7})
    d = t.to_dict()
    assert d["instrument"] == "guitar" and SourceTrack.from_dict(d).instrument_info == {"by": "model", "confidence": 0.7}
    plain = track("x", "melody", [60]).to_dict()
    assert "instrument" not in plain and SourceTrack.from_dict(plain).instrument == ""


def test_gm_families_cover_the_timbre_families():
    assert set(GM_FAMILY.values()) <= set(FAMILIES)


# ----------------------------------------------------------------------------- part suggestions
def sure(fam, by="model", conf=0.8):
    return {"instrument": fam, "info": {"by": by, "confidence": conf}}


def test_unsure_estimates_do_not_decide():
    assert family_of(track("a", "harmony", [60], **sure("guitar", conf=0.3))) == ""
    assert family_of(track("a", "harmony", [60], **sure("guitar", conf=0.6))) == "guitar"
    assert family_of(track("a", "melody", [60], **sure("voice", by="stem", conf=0))) == "voice"
    assert family_of(track("a", "harmony", [60])) == ""


def test_a_guitar_accompaniment_becomes_a_guitar_part():
    chords = track("other", "harmony", [52, 55, 57, 53], poly=3, **sure("guitar"))
    sugs = suggest_parts([chords], has_chords=False)
    assert recommended(sugs) == [("other", "guitar", "staff_tab")]  # chords, but played on a guitar
    guitar = next(s for s in sugs if s.recommended)
    assert "ギターと判断" in guitar.reason


def test_a_solo_piano_is_one_grand_staff():
    tracks = [track("mix", "harmony", [48, 55, 60, 64, 67], poly=2, **sure("keyboard")),
              track("bass_line", "bass", [36, 40, 43], derived=True, stem="mix", instrument="keyboard",
                    info={"by": "source", "confidence": 0.8}),
              track("melody", "melody", [72, 74, 76, 77], derived=True, stem="mix", instrument="keyboard",
                    info={"by": "source", "confidence": 0.8})]
    sugs = suggest_parts(tracks, has_chords=False)
    assert recommended(sugs) == [("mix", "piano", "grand")]
    voice = next(s for s in sugs if s.part.source == "melody" and s.part.instrument == "voice")
    assert "ピアノのパートにも含まれます" in voice.reason
    bass = next(s for s in sugs if s.part.source == "bass_line" and s.part.notation == "staff_tab")
    assert not bass.recommended and "ピアノの低音" in bass.reason


def test_a_violin_line_is_a_violin_part():
    tracks = [track("vocals", "melody", [67, 69, 71, 72, 74], **sure("strings", by="claude", conf=0.9)),
              track("other", "harmony", [52, 55, 57], poly=3)]
    sugs = suggest_parts(tracks, has_chords=False)
    rec = recommended(sugs)
    assert ("vocals", "violin", "staff") in rec and ("vocals", "voice", "staff") not in rec
    violin = next(s for s in sugs if s.recommended and s.part.instrument == "violin")
    assert "Claude の確認で弦楽器と判断" in violin.reason

def test_a_low_strings_line_is_a_cello_part():
    t = track("other", "harmony", [36, 38, 40, 43, 45], **sure("strings"))
    assert recommended(suggest_parts([t], has_chords=False)) == [("other", "cello", "staff")]


def test_a_sung_melody_stays_a_voice_part():
    tracks = [track("vocals", "melody", [60, 62, 64], **sure("voice", by="stem", conf=0))]
    assert recommended(suggest_parts(tracks, has_chords=False)) == [("vocals", "voice", "staff")]


def test_every_suggestion_is_valid_with_instruments():
    tracks = [track("vocals", "melody", [60, 62, 64], **sure("wind")),
              track("bass", "bass", [36, 40], **sure("bass", by="stem")),
              track("other", "harmony", [52, 55, 57], poly=3, **sure("brass")),
              track("melody", "melody", [72, 74], derived=True, stem="other", **sure("brass", by="source"))]
    kinds = {t.name: t.kind for t in tracks}
    sugs = suggest_parts(tracks)
    for s in sugs:
        s.part.validate(kinds)
    ids = [s.part.id for s in sugs]
    assert len(ids) == len(set(ids))
    rec = recommended(sugs)
    assert ("other", "piano", "grand") in rec  # a brass section's chords: a piano reduction
    assert any(r[0] == "vocals" and r[1] in ("flute", "clarinet", "alto_sax", "tenor_sax") for r in rec)
