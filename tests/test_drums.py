"""Drum transcription: isolated hits, combinations, dynamics, patterns, songs and separated stems.

Ground truth comes from ``msm.synth`` drum sounds. The default classifier is the learned model
(``msm/analysis/models/drum_mlp.json``); the hand-written rules stay as a fallback. Known weaknesses are
kept as ``xfail`` tests so that improvements show up as XPASS.
"""

from __future__ import annotations

import numpy as np
import pytest

from msm.analysis.drums import (MODEL_CLASSES, N_FEATURE_BANDS, DrumModel, DrumParams, _mark_ride_patterns,
                                _regular_period, drum_model, onset_features, onset_stats, transcribe_drums)
from msm.analysis.features import AudioFeatures
from msm.analysis.pipeline import _approx_drums_present
from msm.analysis.separation import separate_builtin
from msm.evaluation import drum_prf
from msm.model import DRUM_GM_NOTES, DrumHit
from msm.synth import SR, render_drums
from msm.theory import TimeSignature


def render(ref: list[DrumHit], tail: float = 1.5) -> np.ndarray:
    return render_drums(ref, max(h.time for h in ref) + tail)


def f1(ref, est, name: str) -> float:
    return drum_prf(ref, est, instruments=(name,))[name].f1


def run(times, inst, vel=100) -> list[DrumHit]:
    return [DrumHit(float(t), inst, vel) for t in times]


def pattern(n_steps: int, step: float, rules: dict[str, tuple[int, int] | list[int]], start: float = 0.3,
            vel: dict[str, int] | None = None) -> list[DrumHit]:
    """rules: instrument -> (period, phase) in steps, or an explicit list of step indices."""
    hits = []
    for i in range(n_steps):
        for inst, r in rules.items():
            on = (i in r) if isinstance(r, list) else (i % r[0] == r[1])
            if on:
                hits.append(DrumHit(start + i * step, inst, (vel or {}).get(inst, 100)))
    return hits


# ---------------------------------------------------------------------------
# isolated instruments
# ---------------------------------------------------------------------------

ISOLATED = [("kick", 0.5), ("snare", 0.5), ("hihat", 0.25), ("hihat_open", 0.6), ("crash", 1.5),
            ("ride", 0.5), ("tom_low", 0.5), ("tom_mid", 0.5), ("tom_high", 0.5)]


@pytest.mark.parametrize("inst,gap", ISOLATED, ids=[i for i, _ in ISOLATED])
def test_isolated_instrument_exact_class(inst, gap):
    ref = run(0.3 + np.arange(8) * gap, inst)
    est = transcribe_drums(render(ref), SR)
    assert [h.instrument for h in est] == [inst] * 8
    err = np.abs(np.array([h.time for h in est]) - np.array([h.time for h in ref]))
    assert err.max() < 0.03, err


@pytest.mark.parametrize("gap", [0.25, 0.4, 0.7])
def test_ride_pattern_at_various_speeds(gap):
    ref = run(0.3 + np.arange(8) * gap, "ride")
    est = transcribe_drums(render(ref), SR)
    assert f1(ref, est, "ride") >= 0.9
    assert not [h for h in est if h.instrument in ("crash", "hihat", "hihat_open")]


def test_single_crash_stays_crash():
    est = transcribe_drums(render([DrumHit(0.5, "crash", 110)], 2.0), SR)
    assert [h.instrument for h in est] == ["crash"]


@pytest.mark.parametrize("gap", [0.25, 0.35])
def test_tom_fill_pitch_order(gap):
    names = ["tom_high", "tom_high", "tom_mid", "tom_mid", "tom_low", "tom_low"]
    ref = [DrumHit(0.3 + i * gap, t, 100) for i, t in enumerate(names)]
    est = transcribe_drums(render(ref), SR)
    assert [h.instrument for h in est] == names


def test_isolated_hit_at_time_zero():
    est = transcribe_drums(render([DrumHit(0.0, "kick", 100)], 1.0), SR)
    assert len(est) == 1 and est[0].instrument == "kick" and est[0].time == pytest.approx(0.0, abs=0.02)


def test_hit_near_end_of_buffer():
    ref = run([0.3, 0.8, 1.3, 1.8], "kick") + [DrumHit(2.4, "snare", 100)]
    est = transcribe_drums(render_drums(ref, 2.5), SR)
    assert f1(ref, est, "kick") == 1.0 and f1(ref, est, "snare") == 1.0


# ---------------------------------------------------------------------------
# simultaneous hits
# ---------------------------------------------------------------------------

COMBOS = [("kick", "hihat"), ("kick", "snare"), ("kick", "crash")]


@pytest.mark.parametrize("combo", COMBOS, ids=["+".join(c) for c in COMBOS])
def test_simultaneous_hits(combo):
    ref = [DrumHit(0.3 + i * 1.2, c, 100) for i in range(6) for c in combo]
    est = transcribe_drums(render(ref), SR)
    for name in combo:
        assert f1(ref, est, name) == 1.0, (name, est)
    assert {h.instrument for h in est} == set(combo)


def test_snare_with_crash_keeps_snare():
    ref = [DrumHit(0.3 + i * 1.2, c, 100) for i in range(6) for c in ("snare", "crash")]
    est = transcribe_drums(render(ref), SR)
    assert f1(ref, est, "snare") == 1.0
    assert f1(ref, est, "crash") >= 0.5


def test_snare_with_crash_all_crashes():
    ref = [DrumHit(0.3 + i * 1.2, c, 100) for i in range(6) for c in ("snare", "crash")]
    assert f1(ref, transcribe_drums(render(ref), SR), "crash") == 1.0


@pytest.mark.xfail(reason="既知の制限: パターン外でスネアと同時のハイハットは検出できない", strict=True)
def test_snare_with_hihat_isolated():
    ref = [DrumHit(0.3 + i * 0.6, c, 100) for i in range(6) for c in ("snare", "hihat")]
    assert f1(ref, transcribe_drums(render(ref), SR), "hihat") >= 0.9


def test_kick_alone_is_not_snare_or_hat():
    ref = run(0.3 + np.arange(8) * 0.5, "kick", 127)
    est = transcribe_drums(render(ref), SR)
    assert {h.instrument for h in est} == {"kick"}


# ---------------------------------------------------------------------------
# dynamics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("inst", ["kick", "snare", "hihat"])
def test_velocity_follows_dynamics(inst):
    vels = [30, 60, 90, 127]
    ref = [DrumHit(0.3 + i * 0.5, inst, v) for i, v in enumerate(vels)]
    est = transcribe_drums(render(ref), SR)
    assert len(est) == 4
    got = [h.velocity for h in est]
    assert got == sorted(got) and got[-1] - got[0] >= 40, got


def test_ghost_notes_and_accents():
    vels = [110, 35, 110, 35, 110, 35, 110, 35]
    ref = [DrumHit(0.3 + i * 0.3, "snare", v) for i, v in enumerate(vels)]
    est = transcribe_drums(render(ref), SR)
    assert len(est) == 8
    loud = [h.velocity for h in est[::2]]
    ghost = [h.velocity for h in est[1::2]]
    assert min(loud) >= 85 and max(ghost) <= 60, (loud, ghost)


def test_velocity_range_and_names_valid(default_song):
    est = transcribe_drums(default_song.stems["drums"], default_song.sr)
    assert est
    assert all(1 <= h.velocity <= 127 for h in est)
    assert all(h.instrument in DRUM_GM_NOTES for h in est)
    times = [h.time for h in est]
    assert times == sorted(times) and times[0] >= 0.0


# ---------------------------------------------------------------------------
# grooves (clean drum part)
# ---------------------------------------------------------------------------

def test_rock_eighths_with_backbeat_hats_restored():
    ref = pattern(32, 0.3, {"hihat": (1, 0), "kick": (4, 0), "snare": (4, 2)})
    est = transcribe_drums(render(ref), SR)
    assert f1(ref, est, "hihat") >= 0.97
    assert f1(ref, est, "kick") == 1.0 and f1(ref, est, "snare") == 1.0


def test_sixteenth_hats():
    ref = pattern(32, 0.15, {"hihat": (1, 0), "kick": (8, 0), "snare": (8, 4)}, vel={"hihat": 70, "kick": 110})
    est = transcribe_drums(render(ref), SR)
    assert f1(ref, est, "hihat") >= 0.9
    assert f1(ref, est, "kick") == 1.0 and f1(ref, est, "snare") == 1.0


def test_accented_hats():
    ref = pattern(16, 0.3, {"kick": (4, 0), "snare": (4, 2)})
    ref += [DrumHit(0.3 + i * 0.3, "hihat", 90 if i % 2 == 0 else 50) for i in range(16)]
    est = transcribe_drums(render(ref), SR)
    assert f1(ref, est, "hihat") >= 0.97


def test_disco_offbeat_open_hats():
    ref = pattern(16, 0.3, {"kick": (2, 0), "hihat_open": (2, 1), "snare": (4, 2)}, vel={"hihat_open": 80})
    est = transcribe_drums(render(ref), SR)
    assert sum(h.instrument == "hihat_open" for h in est) == 8
    assert f1(ref, est, "kick") == 1.0 and f1(ref, est, "snare") == 1.0


@pytest.mark.parametrize("gain", [0.03, 0.3, 1.0, 3.0])
def test_level_invariance(gain):
    ref = pattern(16, 0.25, {"kick": (4, 0), "hihat": (2, 1), "snare": (4, 2)})
    est = transcribe_drums(render(ref) * gain, SR)
    for name in ("kick", "snare", "hihat"):
        assert f1(ref, est, name) == 1.0, name


def test_dc_offset_ignored():
    ref = pattern(16, 0.25, {"kick": (4, 0), "hihat": (2, 1), "snare": (4, 2)})
    est = transcribe_drums(render(ref) + 0.2, SR)
    for name in ("kick", "snare", "hihat"):
        assert f1(ref, est, name) == 1.0, name


# ---------------------------------------------------------------------------
# synthetic songs: drum stem and the builtin (HPSS) percussive part
# ---------------------------------------------------------------------------

SONGS = {
    "rock100": dict(tempo=100),
    "rock140": dict(tempo=140),
    "compound68": dict(tempo=60, time_signature=TimeSignature(6, 8)),
    "jitter": dict(tempo=120, jitter_ms=8),
    "accelerando": dict(tempo=96, tempo_end=120),
    "noise": dict(tempo=100, noise_db=-40),
    "lead_in": dict(tempo=100, lead_in=1.3),
}

STEM_MIN = {"kick": 0.97, "snare": 0.97, "hihat": 0.95}


@pytest.mark.parametrize("name", list(SONGS))
def test_song_drum_stem(make_song, name):
    song = make_song(**SONGS[name])
    est = transcribe_drums(song.stems["drums"], song.sr)
    res = drum_prf(song.drum_hits, est)
    for inst, lo in STEM_MIN.items():
        assert res[inst].f1 >= lo, (inst, res[inst])
    assert all(h.instrument in ("kick", "snare", "hihat") for h in est)


def test_waltz_kick_and_snare(make_song):
    song = make_song(tempo=90, time_signature=TimeSignature(3, 4))
    res = drum_prf(song.drum_hits, transcribe_drums(song.stems["drums"], song.sr))
    assert res["kick"].f1 >= 0.97 and res["snare"].f1 >= 0.9


def test_waltz_hats(make_song):
    song = make_song(tempo=90, time_signature=TimeSignature(3, 4))
    res = drum_prf(song.drum_hits, transcribe_drums(song.stems["drums"], song.sr))
    assert res["hihat"].f1 >= 0.8


def test_timing_error_small(make_song):
    song = make_song(tempo=100)
    est = transcribe_drums(song.stems["drums"], song.sr)
    ref_t = np.array([h.time for h in song.drum_hits if h.instrument == "kick"])
    est_t = np.array([h.time for h in est if h.instrument == "kick"])
    err = [np.min(np.abs(est_t - t)) for t in ref_t]
    assert np.mean(err) < 0.015 and np.max(err) < 0.03


APPROX = {
    "rock100": (dict(tempo=100), {"kick": 0.95, "snare": 0.9, "hihat": 0.95}),
    "rock140": (dict(tempo=140), {"kick": 0.95, "snare": 0.9, "hihat": 0.95}),
    "compound68": (dict(tempo=60, time_signature=TimeSignature(6, 8)), {"kick": 0.95, "snare": 0.9, "hihat": 0.95}),
    "jitter": (dict(tempo=120, jitter_ms=8), {"kick": 0.95, "snare": 0.9, "hihat": 0.95}),
    "lead_in": (dict(tempo=100, lead_in=1.3), {"kick": 0.95, "snare": 0.9, "hihat": 0.95}),
    "strum": (dict(tempo=100, comp="strum"), {"kick": 0.95, "snare": 0.85, "hihat": 0.95}),
    "arp_pluck": (dict(tempo=100, comp="arp", comp_timbre="pluck"), {"kick": 0.95, "snare": 0.9, "hihat": 0.85}),
    "noise": (dict(tempo=100, noise_db=-40), {"kick": 0.95, "snare": 0.85, "hihat": 0.95}),
}


@pytest.mark.parametrize("name", list(APPROX))
def test_song_builtin_percussive_part(make_song, name):
    spec, mins = APPROX[name]
    song = make_song(**spec)
    sep = separate_builtin(song.mix, song.sr)
    est = transcribe_drums(sep.stems["drums"], song.sr, DrumParams.for_approximate_stem())
    res = drum_prf(song.drum_hits, est)
    for inst, lo in mins.items():
        assert res[inst].f1 >= lo, (inst, res[inst])


def test_builtin_eighth_bass_kick_precision(make_song):
    song = make_song(tempo=100, bass="eighth")
    sep = separate_builtin(song.mix, song.sr)
    est = transcribe_drums(sep.stems["drums"], song.sr, DrumParams.for_approximate_stem())
    assert drum_prf(song.drum_hits, est)["kick"].precision >= 0.8


def test_builtin_eighth_bass_keeps_snares_and_hats(make_song):
    song = make_song(tempo=100, bass="eighth")
    sep = separate_builtin(song.mix, song.sr)
    res = drum_prf(song.drum_hits, transcribe_drums(sep.stems["drums"], song.sr, DrumParams.for_approximate_stem()))
    assert res["kick"].recall == 1.0 and res["snare"].f1 >= 0.9 and res["hihat"].f1 >= 0.95


# ---------------------------------------------------------------------------
# does a percussive part contain a kit at all?
# ---------------------------------------------------------------------------

def _gate(make_song, **spec) -> bool:
    song = make_song(**spec)
    sep = separate_builtin(song.mix, song.sr)
    d = sep.stems["drums"]
    rel = 20 * np.log10(np.sqrt(np.mean(d ** 2)) + 1e-12) - 20 * np.log10(np.sqrt(np.mean(song.mix ** 2)) + 1e-12)
    hits = transcribe_drums(d, song.sr, DrumParams.for_approximate_stem())
    return _approx_drums_present(hits, rel)


@pytest.mark.parametrize("spec", [dict(drums=None), dict(drums=None, comp="strum"), dict(drums=None, bass="eighth")],
                         ids=["block", "strum", "eighth_bass"])
def test_no_kit_detected_without_drums(make_song, spec):
    assert not _gate(make_song, tempo=100, **spec)


@pytest.mark.parametrize("spec", [dict(), dict(bass="eighth"), dict(time_signature=TimeSignature(3, 4))],
                         ids=["rock", "eighth_bass", "waltz"])
def test_kit_detected_with_drums(make_song, spec):
    assert _gate(make_song, tempo=100, **spec)


class TestApproxGate:
    def test_empty(self):
        assert not _approx_drums_present([], -10.0)

    def test_too_quiet(self):
        assert not _approx_drums_present(run([0, 1, 2], "hihat"), -30.0)

    def test_loud_without_cymbals(self):
        assert _approx_drums_present(run([0, 1, 2], "kick"), -18.0)

    def test_moderate_needs_cymbals(self):
        assert not _approx_drums_present(run(range(10), "kick"), -22.0)
        assert _approx_drums_present(run(range(10), "kick") + run([0.5, 1.5], "hihat"), -22.0)


# ---------------------------------------------------------------------------
# robustness and helpers
# ---------------------------------------------------------------------------

def test_silence():
    assert transcribe_drums(np.zeros(2 * SR, np.float32), SR) == []


@pytest.mark.parametrize("n", [0, 1, 100, 2048])
def test_too_short(n):
    assert transcribe_drums(np.zeros(n, np.float32), SR) == []


def test_white_noise_gives_few_hits(rng):
    est = transcribe_drums(rng.normal(0, 0.05, 3 * SR).astype(np.float32), SR)
    assert len(est) <= 2


@pytest.mark.parametrize("freq", [55.0, 220.0, 880.0])
def test_steady_tone_gives_no_hits(freq):
    t = np.arange(3 * SR) / SR
    fade = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.4)
    y = (0.5 * fade * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    assert transcribe_drums(y, SR) == []


def test_approximate_params_disable_toms():
    ref = run(0.3 + np.arange(6) * 0.5, "tom_mid")
    est = transcribe_drums(render(ref), SR, DrumParams.for_approximate_stem())
    assert not any(h.instrument.startswith("tom") for h in est)
    assert DrumParams.for_approximate_stem().kick_range_db < DrumParams().kick_range_db


def test_fill_hats_can_be_disabled():
    """Hi-hat filling belongs to the rule-based classifier."""
    ref = pattern(32, 0.3, {"hihat": (1, 0), "kick": (4, 0), "snare": (4, 2)})
    y = render(ref)
    with_fill = f1(ref, transcribe_drums(y, SR, DrumParams(classifier="rules")), "hihat")
    without = f1(ref, transcribe_drums(y, SR, DrumParams(classifier="rules", fill_hats=False)), "hihat")
    assert with_fill > without


def test_model_keeps_eighth_hats_on_the_backbeat():
    ref = pattern(32, 0.3, {"hihat": (1, 0), "kick": (4, 0), "snare": (4, 2)})
    est = transcribe_drums(render(ref), SR)
    for name in ("kick", "snare", "hihat"):
        assert f1(ref, est, name) >= 0.97, name


def test_model_offbeat_hats_are_not_doubled_on_hits():
    """A snare's rattle between off-beat hats is not a hi-hat when the kicks there carry none."""
    ref = pattern(32, 0.3, {"hihat": (2, 1), "kick": (4, 0), "snare": (4, 2)})
    est = transcribe_drums(render(ref), SR)
    assert f1(ref, est, "hihat") == 1.0


def test_drum_model_loads_and_scores_onsets():
    model = drum_model()
    assert model is not None and model.classes == MODEL_CLASSES
    ref = pattern(8, 0.3, {"kick": (2, 0), "snare": (2, 1), "hihat": (1, 0)})
    feats = AudioFeatures(np.concatenate([np.zeros(2205, np.float32), render(ref)]), SR)
    st = onset_stats(feats)
    X = onset_features(feats, st)
    assert X.shape == (st.frames.size, 3 * N_FEATURE_BANDS + 20)
    P = model.predict_proba(X)
    assert P.shape == (st.frames.size, len(MODEL_CLASSES)) and np.all((P >= 0) & (P <= 1))
    assert np.allclose(DrumModel(model.to_dict()).predict_proba(X), P)


def test_rules_are_used_when_the_model_is_missing(monkeypatch):
    import msm.analysis.drums as drums_mod

    ref = pattern(16, 0.3, {"kick": (4, 0), "snare": (4, 2), "hihat": (2, 1)})
    y = render(ref)
    monkeypatch.setattr(drums_mod, "drum_model", lambda: None)
    est = transcribe_drums(y, SR)
    assert est == transcribe_drums(y, SR, DrumParams(classifier="rules"))
    assert f1(ref, est, "kick") == 1.0 and f1(ref, est, "snare") == 1.0


def test_onset_stats_shapes():
    ref = pattern(8, 0.3, {"kick": (2, 0), "snare": (2, 1)})
    y = render(ref)
    st = onset_stats(AudioFeatures(np.concatenate([np.zeros(2205, np.float32), y]), SR))
    n = st.frames.size
    assert n >= 8
    assert st.gains.shape == (n, 5) and st.level.shape == (n, 5) and st.rise.shape == (n, 5)
    assert st.tau.shape == st.pitch.shape == st.strength.shape == (n,)
    assert np.all(st.gains >= 0) and np.all(np.diff(st.frames) > 0)


class TestRegularPeriod:
    def test_regular(self):
        assert _regular_period(np.arange(8) * 0.3) == pytest.approx(0.3)

    def test_with_gaps(self):
        t = np.array([0, 0.3, 0.6, 0.9, 1.5, 1.8, 2.1])
        assert _regular_period(t) == pytest.approx(0.3)

    def test_irregular(self):
        assert _regular_period(np.array([0, 0.1, 0.5, 0.6, 1.4, 1.45, 2.4])) is None

    def test_too_few(self):
        assert _regular_period(np.array([0, 0.5, 1.0])) is None


class TestRidePatterns:
    def test_quick_run_becomes_ride(self):
        out = _mark_ride_patterns(run([0, 0.5, 1.0, 1.5], "crash"), 0.75)
        assert [h.instrument for h in out] == ["ride"] * 4

    def test_double_crash_stays_crash(self):
        out = _mark_ride_patterns(run([0, 0.5], "crash"), 0.75)
        assert [h.instrument for h in out] == ["crash"] * 2

    def test_spread_crashes_stay(self):
        out = _mark_ride_patterns(run([0, 2, 4, 6], "crash"), 0.75)
        assert [h.instrument for h in out] == ["crash"] * 4

    def test_other_instruments_untouched(self):
        hits = run([0, 0.5, 1.0], "crash") + run([0.25, 0.75], "snare")
        hits.sort(key=lambda h: h.time)
        out = _mark_ride_patterns(hits, 0.75)
        assert [h.instrument for h in out] == ["ride", "snare", "ride", "snare", "ride"]

    def test_run_then_accent(self):
        out = _mark_ride_patterns(run([0, 0.5, 1.0, 1.5, 4.0], "crash"), 0.75)
        assert [h.instrument for h in out] == ["ride"] * 4 + ["crash"]


def _kick808(decay: float, f0: float = 48.0) -> np.ndarray:
    """An electronic bass drum: a fast pitch drop onto a long low sine, with a little drive."""
    t = np.arange(int(3 * decay * SR)) / SR
    freq = f0 + 100 * np.exp(-t / 0.03)
    y = np.tanh(2.0 * np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t / decay)) / np.tanh(2.0)
    return (0.8 * y).astype(np.float32)


@pytest.mark.parametrize("decay", [0.3, 0.6])
def test_electronic_kicks_with_long_tails(decay):
    """808-style kicks (some in quick doubles) under eighth hi-hats are kicks, not toms."""
    step = 0.125
    kick_steps = [0, 6, 8, 16, 22, 24, 27, 32, 38, 40, 48, 54, 56, 59]
    ref = pattern(64, step, {"hihat": (2, 0), "snare": (16, 8)}, vel={"hihat": 70})
    y = render_drums(ref, 0.3 + 64 * step + 2.0)
    for i in kick_steps:
        s = int((0.3 + i * step) * SR)
        k = _kick808(decay)[: y.size - s]
        y[s:s + k.size] += k
    ref += [DrumHit(0.3 + i * step, "kick", 100) for i in kick_steps]
    est = transcribe_drums(y, SR)
    assert f1(ref, est, "kick") >= 0.9
    assert f1(ref, est, "snare") >= 0.9
    assert not any(h.instrument.startswith("tom") for h in est)
