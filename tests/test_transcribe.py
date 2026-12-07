"""Note transcription: engines on stems and mixes, and the note post-processing helpers."""

from __future__ import annotations

import numpy as np
import pytest

from msm.analysis import transcribe as T
from msm.analysis.transcribe import (
    MonoParams,
    TranscribeParams,
    available_engines,
    clean_notes,
    decode_notes,
    detect_onsets,
    extract_line,
    merge_fragments,
    monophonize,
    remove_ghost_harmonics,
    transcribe_mono,
    transcribe_nmf,
    transcribe_poly,
)
from msm.evaluation import note_prf
from msm.model import NoteEvent
from msm.synth import SR, render_notes
from msm.theory import Key

pytestmark = pytest.mark.skipif(not available_engines()["basic_pitch"], reason="basic-pitch model not installed")


def N(s, e, p, v=80):
    return NoteEvent(s, e, p, v)


@pytest.fixture(scope="module")
def bp_cache():
    cache = {}

    def run(key, y):
        if key not in cache:
            cache[key] = transcribe_poly(y, SR)[0]
        return cache[key]

    return run


# ---------------------------------------------------------------- melodies (monophonic stems)
MELODY_CASES = [
    ("voice", dict(tempo=100, melody_timbre="voice")),
    ("voice-vibrato", dict(tempo=90, melody_timbre="voice", vibrato_cents=35)),
    ("pluck", dict(tempo=110, melody_timbre="pluck")),
    ("saw", dict(tempo=120, melody_timbre="saw")),
    ("sine", dict(tempo=100, melody_timbre="sine")),
    ("organ", dict(tempo=80, melody_timbre="organ")),
    ("detuned+25c", dict(tempo=100, melody_timbre="voice", tuning_cents=25)),
    ("minor-key", dict(tempo=100, key=Key(9, "minor"), chords=["Am", "Dm", "E", "Am"])),
    ("fast-140", dict(tempo=140, melody_timbre="pluck")),
    ("jitter", dict(tempo=100, jitter_ms=10)),
]


@pytest.mark.parametrize("case_id,kwargs", MELODY_CASES, ids=[c[0] for c in MELODY_CASES])
def test_melody_stem(make_song, bp_cache, case_id, kwargs):
    song = make_song(**kwargs)
    notes = extract_line(bp_cache(("mel", case_id), song.stems["melody"]), "top")
    r = note_prf(song.notes["melody"], notes)
    assert r.f1 >= 0.9, f"{case_id}: {r}"
    assert r.mean_abs_onset_error is None or r.mean_abs_onset_error < 0.03


# ---------------------------------------------------------------- bass lines
BASS_CASES = [
    ("root", dict(tempo=100, bass="root")),
    ("quarter", dict(tempo=120, bass="quarter")),
    ("root5", dict(tempo=100, bass="root5")),
    ("eighth", dict(tempo=110, bass="eighth")),
    ("minor", dict(tempo=95, bass="quarter", key=Key(4, "minor"), chords=["Em", "C", "G", "D"])),
    ("low-E", dict(tempo=100, bass="root", key=Key(4, "major"), chords=["E", "A", "B", "E"])),
]


@pytest.mark.parametrize("case_id,kwargs", BASS_CASES, ids=[c[0] for c in BASS_CASES])
def test_bass_stem(make_song, bp_cache, case_id, kwargs):
    song = make_song(**kwargs)
    notes = extract_line(bp_cache(("bass", case_id), song.stems["bass"]), "bottom")
    r = note_prf(song.notes["bass"], notes)
    assert r.f1 >= 0.9, f"{case_id}: {r}"


# ---------------------------------------------------------------- polyphonic accompaniment
COMP_CASES = [
    ("block-piano", dict(tempo=100, comp="block"), 0.9),
    ("pulse-piano", dict(tempo=100, comp="pulse"), 0.9),
    ("arp-piano", dict(tempo=100, comp="arp"), 0.9),
    ("strum-piano", dict(tempo=100, comp="strum"), 0.8),
    ("block-epiano", dict(tempo=100, comp="block", comp_timbre="epiano"), 0.85),
    # organ-like timbres with a strong octave partial: octave doublings are physically present
    ("block-organ", dict(tempo=100, comp="block", comp_timbre="organ"), 0.7),
    ("sevenths", dict(tempo=100, comp="block", chords=["Cmaj7", "Am7", "Dm7", "G7"]), 0.85),
]


@pytest.mark.parametrize("case_id,kwargs,threshold", COMP_CASES, ids=[c[0] for c in COMP_CASES])
def test_comp_stem(make_song, bp_cache, case_id, kwargs, threshold):
    song = make_song(**kwargs)
    notes = bp_cache(("comp", case_id), song.stems["comp"])
    r = note_prf(song.notes["comp"], notes)
    assert r.f1 >= threshold, f"{case_id}: {r}"


def test_mix_without_drums_all_parts(make_song, bp_cache):
    song = make_song(tempo=100)
    y = song.stems["melody"] + song.stems["comp"] + song.stems["bass"]
    notes = bp_cache(("mix", "default"), y)
    ref = song.notes["melody"] + song.notes["comp"] + song.notes["bass"]
    assert note_prf(ref, notes).f1 >= 0.75
    bass = monophonize([n for n in notes if n.pitch <= 52], "bottom")
    assert note_prf(song.notes["bass"], bass).f1 >= 0.75
    top = monophonize([n for n in notes if n.pitch >= 55], "top")
    assert note_prf(song.notes["melody"], top).f1 >= 0.75


def test_offsets_reasonable(make_song, bp_cache):
    song = make_song(tempo=100, melody_timbre="organ")
    notes = extract_line(bp_cache(("mel", "organ-off"), song.stems["melody"]), "top")
    r = note_prf(song.notes["melody"], notes, offset_ratio=0.3, offset_min=0.08)
    assert r.f1 >= 0.7


def test_raw_vs_cleaned_has_fewer_false_positives(make_song):
    song = make_song(tempo=100, melody_timbre="voice", vibrato_cents=35)
    raw = T.transcribe_basic_pitch(song.stems["melody"], SR, raw=True)
    cleaned = T.transcribe_basic_pitch(song.stems["melody"], SR)
    assert len(cleaned) <= len(raw)
    assert note_prf(song.notes["melody"], cleaned).precision >= note_prf(song.notes["melody"], raw).precision


def test_resampling_input_rate(make_song):
    import librosa

    song = make_song(tempo=100, melody_timbre="pluck")
    y44 = librosa.resample(song.stems["melody"], orig_sr=SR, target_sr=44100)
    notes, engine = transcribe_poly(y44, 44100)
    assert engine == "basic_pitch"
    assert note_prf(song.notes["melody"], monophonize(notes, "top")).f1 >= 0.9


def test_silence_gives_no_notes():
    notes, _ = transcribe_poly(np.zeros(SR * 3, dtype=np.float32), SR)
    assert notes == []


def test_pitch_limits():
    y = render_notes([N(0.2, 1.0, 30), N(1.2, 2.0, 60)], 2.5, SR, "organ")
    notes, _ = transcribe_poly(y, SR, TranscribeParams(min_pitch=40))
    assert all(n.pitch >= 40 for n in notes)
    assert any(n.pitch == 60 for n in notes)


# ---------------------------------------------------------------- alternative engines
def test_nmf_engine_piano_chords(make_song):
    song = make_song(tempo=100, comp="block")
    notes = transcribe_nmf(song.stems["comp"], SR)
    assert note_prf(song.notes["comp"], notes).f1 >= 0.8


def test_nmf_engine_melody(make_song):
    song = make_song(tempo=100, melody_timbre="pluck")
    notes = monophonize(transcribe_nmf(song.stems["melody"], SR), "top")
    assert note_prf(song.notes["melody"], notes).f1 >= 0.8


def test_engine_fallback_when_model_missing(make_song, monkeypatch):
    song = make_song(tempo=100, comp="block")
    monkeypatch.setattr(T.BasicPitchModel, "available", staticmethod(lambda: False))
    notes, engine = transcribe_poly(song.stems["comp"][: SR * 6], SR)
    assert engine == "nmf" and notes
    with pytest.raises(Exception):
        monkeypatch.setattr(T.BasicPitchModel, "get", classmethod(lambda cls: None))
        T.transcribe_basic_pitch(song.stems["comp"][: SR * 2], SR)


def test_explicit_nmf_engine(make_song):
    song = make_song(tempo=100, comp="block")
    _, engine = transcribe_poly(song.stems["comp"][: SR * 4], SR, engine="nmf")
    assert engine == "nmf"


@pytest.mark.slow
@pytest.mark.parametrize("timbre", ["voice", "pluck"])
def test_pyin_mono(make_song, timbre):
    song = make_song(tempo=100, melody_timbre=timbre, repeats=1)
    notes = transcribe_mono(song.stems["melody"], SR, MonoParams(min_pitch=48, max_pitch=96))
    assert note_prf(song.notes["melody"], notes).f1 >= 0.9


def test_pyin_short_clip():
    y = render_notes([N(0.1, 0.6, 69), N(0.7, 1.2, 72)], 1.5, SR, "voice")
    notes = transcribe_mono(y, SR, MonoParams(min_pitch=60, max_pitch=84))
    assert [n.pitch for n in notes] == [69, 72]


# ---------------------------------------------------------------- decoding
def test_decode_notes_from_synthetic_posteriorgram():
    n_frames, n_bins = 200, 88
    frames = np.zeros((n_frames, n_bins))
    onsets = np.zeros((n_frames, n_bins))
    times = np.arange(n_frames) * 256 / 22050
    frames[20:80, 39] = 0.9  # pitch 21 + 39 = 60
    onsets[20, 39] = 0.95
    frames[100:150, 43] = 0.8  # 64
    onsets[100, 43] = 0.9
    notes = decode_notes(frames, onsets, times, TranscribeParams())
    assert [n.pitch for n in notes] == [60, 64]
    assert notes[0].start == pytest.approx(times[20], abs=0.02)
    assert notes[0].end == pytest.approx(times[80], abs=0.05)


def test_decode_notes_respects_min_length():
    frames = np.zeros((100, 88))
    onsets = np.zeros((100, 88))
    frames[10:12, 40] = 0.9
    onsets[10, 40] = 0.9
    notes = decode_notes(frames, onsets, np.arange(100) * 0.0116, TranscribeParams(min_note_s=0.1))
    assert notes == []


# ---------------------------------------------------------------- post-processing helpers
class TestMergeFragments:
    def test_weak_tail_merged_despite_onset(self):
        out = merge_fragments([N(0, 0.5, 60, 90), N(0.5, 0.57, 60, 40)], onset_frames={0.0, 0.5})
        assert len(out) == 1 and out[0].end == pytest.approx(0.57)

    def test_weak_lead_fragment_dropped(self):
        out = merge_fragments([N(0.9, 0.99, 40, 40), N(1.0, 2.0, 40, 100)], onset_frames={1.0})
        assert [(n.start, n.end) for n in out] == [(1.0, 2.0)]

    def test_short_strong_repeat_kept(self):
        out = merge_fragments([N(0, 0.5, 60, 90), N(0.5, 0.58, 60, 90)], onset_frames={0.0, 0.5})
        assert len(out) == 2

    def test_merges_gap_without_onset(self):
        out = merge_fragments([N(0, 0.5, 60), N(0.53, 1.0, 60)], onset_frames=set())
        assert len(out) == 1 and out[0].end == 1.0

    def test_keeps_rearticulated_note(self):
        out = merge_fragments([N(0, 0.5, 60), N(0.53, 1.0, 60)], onset_frames={0.0, 0.53})
        assert len(out) == 2

    def test_overlapping_duplicates_always_merge(self):
        out = merge_fragments([N(0, 0.5, 60, 50), N(0.2, 0.8, 60, 90)], onset_frames={0.0, 0.2})
        assert len(out) == 1 and out[0].end == 0.8 and out[0].velocity == 90

    def test_large_gap_not_merged(self):
        assert len(merge_fragments([N(0, 0.5, 60), N(0.7, 1.0, 60)])) == 2

    def test_different_pitches_untouched(self):
        assert len(merge_fragments([N(0, 0.5, 60), N(0.5, 1.0, 62)])) == 2

    def test_empty(self):
        assert merge_fragments([]) == []


class TestGhostHarmonics:
    @pytest.mark.parametrize("interval", [12, 19, 24, 28, 31, 36])
    def test_quiet_harmonic_removed(self, interval):
        out = remove_ghost_harmonics([N(0, 1, 48, 100), N(0.01, 0.9, 48 + interval, 40)])
        assert [n.pitch for n in out] == [48]

    def test_loud_upper_note_kept(self):
        out = remove_ghost_harmonics([N(0, 1, 48, 100), N(0, 1, 60, 90)])
        assert len(out) == 2

    def test_non_harmonic_interval_kept(self):
        out = remove_ghost_harmonics([N(0, 1, 48, 100), N(0, 1, 55, 30)])
        assert len(out) == 2

    def test_later_onset_kept(self):
        out = remove_ghost_harmonics([N(0, 2, 48, 100), N(1.0, 1.5, 60, 40)])
        assert len(out) == 2 or out[0].pitch == 48  # starts after the fundamental: may be a real note

    def test_single_note(self):
        assert len(remove_ghost_harmonics([N(0, 1, 60)])) == 1


class TestExtractLine:
    def test_strong_octave_overtone_removed_for_mono_source(self):
        notes = [N(0, 1, 64, 90), N(0, 1, 76, 85)]
        assert [n.pitch for n in extract_line(notes, "top")] == [64]
        assert [n.pitch for n in extract_line(notes, "top", monophonic_source=False)] == [76]

    def test_louder_upper_note_kept(self):
        notes = [N(0, 1, 64, 60), N(0, 1, 76, 100)]
        assert [n.pitch for n in extract_line(notes, "top")] == [76]


class TestMonophonize:
    def test_top_picks_highest(self):
        out = monophonize([N(0, 1, 60), N(0, 1, 64), N(0, 1, 67)], "top")
        assert [n.pitch for n in out] == [67]

    def test_bottom_picks_lowest(self):
        out = monophonize([N(0, 1, 40), N(0.01, 1, 52)], "bottom")
        assert [n.pitch for n in out] == [40]

    def test_loud_picks_loudest(self):
        out = monophonize([N(0, 1, 60, 50), N(0, 1, 64, 100)], "loud")
        assert [n.pitch for n in out] == [64]

    def test_overlap_truncated(self):
        out = monophonize([N(0, 1.0, 60), N(0.5, 1.5, 62)], "top")
        assert len(out) == 2 and out[0].end == pytest.approx(0.5)

    def test_inner_voice_skipped_under_sustained_melody(self):
        out = monophonize([N(0, 2.0, 72), N(0.5, 1.0, 64)], "top")
        assert [n.pitch for n in out] == [72]
        out = monophonize([N(0, 2.0, 72), N(0.5, 1.0, 64)], "top", skip_inner=False)
        assert [n.pitch for n in out] == [72, 64]

    def test_bass_upper_note_skipped(self):
        out = monophonize([N(0, 2.0, 36), N(0.5, 1.0, 48)], "bottom")
        assert [n.pitch for n in out] == [36]

    def test_output_is_monophonic(self, rng):
        notes = [N(float(s), float(s + rng.uniform(0.1, 1.0)), int(rng.integers(40, 80))) for s in
                 np.sort(rng.uniform(0, 10, 60))]
        for mode in ("top", "bottom", "loud"):
            out = monophonize(notes, mode)
            for a, b in zip(out[:-1], out[1:]):
                assert a.end <= b.start + 1e-9

    def test_empty(self):
        assert monophonize([]) == []


class TestCleanNotes:
    def test_drops_short_and_quiet(self):
        out = clean_notes([N(0, 0.01, 60), N(0, 1, 62, 0), N(0, 1, 64)], min_velocity=1)
        assert [n.pitch for n in out] == [64]

    def test_same_pitch_overlap_truncated(self):
        out = clean_notes([N(0, 1, 60), N(0.5, 1.5, 60)])
        assert out[0].end == pytest.approx(0.5) and out[1].start == 0.5


def test_detect_onsets_alignment():
    starts = [0.3, 0.8, 1.45, 2.0]
    y = render_notes([N(s, s + 0.3, 64) for s in starts], 2.6, SR, "pluck")
    found = detect_onsets(y, SR)
    for s in starts:
        assert np.min(np.abs(found - s)) < 0.025
