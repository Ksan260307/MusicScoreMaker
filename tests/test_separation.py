"""Source separation: builtin HPSS split, method selection / fallbacks, and Demucs (if cached)."""

from __future__ import annotations

import numpy as np
import pytest

from msm.analysis import separation as sepmod
from msm.analysis.separation import (METHODS, STEM_LABELS, SeparationResult, _fit_lengths, separate,
                                     separate_builtin)
from msm.audio.io import Audio
from msm.model import DrumHit
from msm.synth import SR, render_drums, render_notes
from msm.model import NoteEvent
from tests.conftest import requires_demucs, sine


def energy(x: np.ndarray) -> float:
    return float(np.sum(np.asarray(x, dtype=np.float64) ** 2))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.size, b.size)
    return float(np.corrcoef(a[:n], b[:n])[0, 1])


def share(stems: dict, key: str, keys=("drums", "bass", "other")) -> float:
    return energy(stems[key]) / (sum(energy(stems[k]) for k in keys) + 1e-12)


# ---------------------------------------------------------------------------
# builtin (HPSS + low-pass) separation
# ---------------------------------------------------------------------------

class TestBuiltin:
    def test_stems_and_metadata(self, default_song):
        res = separate_builtin(default_song.mix, default_song.sr)
        assert set(res.stems) == {"drums", "bass", "other", "harmonic"}
        assert res.engine == "builtin-hpss" and res.approximate and res.sr == SR
        for v in res.stems.values():
            assert v.dtype == np.float32 and v.shape == default_song.mix.shape
            assert np.all(np.isfinite(v))

    def test_percussive_plus_harmonic_reconstructs_mix(self, default_song):
        y = default_song.mix
        res = separate_builtin(y, SR)
        err = res.stems["drums"] + res.stems["harmonic"] - y
        assert np.sqrt(np.mean(err ** 2)) < 1e-3 * np.sqrt(np.mean(y ** 2)) + 1e-5

    def test_bass_plus_other_is_harmonic(self, default_song):
        res = separate_builtin(default_song.mix, SR)
        err = res.stems["bass"] + res.stems["other"] - res.stems["harmonic"]
        assert np.max(np.abs(err)) < 1e-3

    def test_resamples_input(self):
        y = sine(440.0, 2.0, sr=44100)
        res = separate_builtin(y, 44100)
        assert res.sr == SR and abs(res.stems["other"].size - y.size // 2) <= 2

    def test_drum_only_signal_goes_to_drums(self):
        hits = [DrumHit(0.2 + i * 0.25, ["kick", "hihat", "snare", "hihat"][i % 4], 100) for i in range(16)]
        res = separate_builtin(render_drums(hits, 4.5), SR)
        assert share(res.stems, "drums") > 0.6

    def test_sustained_tone_goes_to_harmonic(self):
        res = separate_builtin(sine(440.0, 3.0), SR)
        assert share(res.stems, "other") > 0.9

    def test_low_tone_goes_to_bass(self):
        res = separate_builtin(sine(55.0, 3.0), SR)
        assert share(res.stems, "bass") > 0.9

    def test_bass_cutoff_parameter(self):
        y = sine(250.0, 3.0)
        low = separate_builtin(y, SR, bass_cutoff=180.0)
        high = separate_builtin(y, SR, bass_cutoff=400.0)
        assert share(low.stems, "bass") < 0.2 < 0.8 < share(high.stems, "bass")

    def test_song_stems_resemble_ground_truth(self, default_song):
        res = separate_builtin(default_song.mix, SR)
        truth = default_song.stems
        assert corr(res.stems["drums"], truth["drums"]) > 0.6
        assert corr(res.stems["harmonic"], truth["melody"] + truth["comp"] + truth["bass"]) > 0.9
        assert corr(res.stems["bass"], truth["bass"]) > corr(res.stems["bass"], truth["melody"])

    def test_silence(self):
        res = separate_builtin(np.zeros(SR, np.float32), SR)
        assert all(np.allclose(v, 0) for v in res.stems.values())


# ---------------------------------------------------------------------------
# SeparationResult helpers
# ---------------------------------------------------------------------------

class TestResultHelpers:
    def _res(self, keys):
        return SeparationResult({k: np.full(4, i + 1.0, np.float32) for i, k in enumerate(keys)}, SR, "x")

    def test_accompaniment_builtin_excludes_drums_and_harmonic(self):
        r = self._res(["drums", "bass", "other", "harmonic"])
        assert np.allclose(r.accompaniment(), 2.0 + 3.0)

    def test_accompaniment_demucs_excludes_vocals_and_drums(self):
        r = self._res(["drums", "bass", "other", "vocals"])
        assert np.allclose(r.accompaniment(), 2.0 + 3.0)

    def test_accompaniment_falls_back_to_harmonic(self):
        r = self._res(["drums", "harmonic"])
        assert np.allclose(r.accompaniment(), 2.0)

    def test_accompaniment_of_mix(self):
        assert np.allclose(self._res(["mix"]).accompaniment(), 1.0)

    def test_harmonic_explicit(self):
        assert np.allclose(self._res(["drums", "harmonic"]).harmonic(), 2.0)

    def test_harmonic_sums_non_drum_stems(self):
        r = self._res(["drums", "bass", "other", "vocals"])
        assert np.allclose(r.harmonic(), 2.0 + 3.0 + 4.0)

    def test_fit_lengths(self):
        r = SeparationResult({"a": np.ones(5, np.float32), "b": np.ones(9, np.float32)}, SR, "x")
        _fit_lengths(r, 7)
        assert [v.size for v in r.stems.values()] == [7, 7]
        assert r.stems["a"][5:].tolist() == [0, 0] and r.stems["b"].tolist() == [1] * 7

    def test_labels_cover_all_stems(self):
        for k in ("vocals", "drums", "bass", "other", "guitar", "piano", "harmonic", "mix"):
            assert STEM_LABELS[k]


# ---------------------------------------------------------------------------
# method selection
# ---------------------------------------------------------------------------

@pytest.fixture
def stereo_audio(default_song) -> Audio:
    y = default_song.mix[: 6 * SR]
    return Audio(np.stack([y, 0.5 * y]), SR)


class TestSeparateDispatch:
    def test_none_returns_mono_mix(self, stereo_audio):
        res = separate(stereo_audio, "none")
        assert set(res.stems) == {"mix"} and res.engine == "none" and not res.approximate
        assert np.allclose(res.stems["mix"], stereo_audio.mono(), atol=1e-6)

    def test_none_resamples(self):
        a = Audio(sine(440.0, 1.0, sr=44100), 44100)
        res = separate(a, "none")
        assert res.sr == SR and abs(res.stems["mix"].size - SR) <= 2

    def test_builtin_forced(self, stereo_audio):
        res = separate(stereo_audio, "builtin")
        assert res.engine == "builtin-hpss" and res.approximate
        assert all(v.size == stereo_audio.n_samples for v in res.stems.values())

    def test_builtin_at_other_sample_rate_has_mix_length(self):
        a = Audio(sine(220.0, 2.0, sr=48000), 48000)
        res = separate(a, "builtin")
        n = a.resampled(SR).n_samples
        assert all(v.size == n for v in res.stems.values())

    def test_unknown_method(self, stereo_audio):
        with pytest.raises(ValueError):
            separate(stereo_audio, "magic")

    def test_methods_listed(self):
        assert set(METHODS) == {"auto", "demucs", "builtin", "none"}

    def test_auto_without_demucs_uses_builtin(self, stereo_audio, monkeypatch):
        monkeypatch.setattr(sepmod, "demucs_available", lambda: False)
        res = separate(stereo_audio, "auto")
        assert res.engine == "builtin-hpss" and not res.warnings

    def test_demucs_required_but_missing(self, stereo_audio, monkeypatch):
        monkeypatch.setattr(sepmod, "demucs_available", lambda: False)
        with pytest.raises(RuntimeError, match="demucs"):
            separate(stereo_audio, "demucs")

    def test_auto_falls_back_when_demucs_fails(self, stereo_audio, monkeypatch):
        def boom(*a, **k):
            raise OSError("download failed")

        monkeypatch.setattr(sepmod, "demucs_available", lambda: True)
        monkeypatch.setattr(sepmod, "separate_demucs", boom)
        res = separate(stereo_audio, "auto")
        assert res.engine == "builtin-hpss"
        assert any("Demucs" in w and "download failed" in w for w in res.warnings)

    def test_forced_demucs_failure_raises(self, stereo_audio, monkeypatch):
        def boom(*a, **k):
            raise OSError("download failed")

        monkeypatch.setattr(sepmod, "demucs_available", lambda: True)
        monkeypatch.setattr(sepmod, "separate_demucs", boom)
        with pytest.raises(OSError):
            separate(stereo_audio, "demucs")

    def test_demucs_result_lengths_fitted(self, stereo_audio, monkeypatch):
        n = stereo_audio.n_samples

        def fake(audio, model_name, progress=None):
            return SeparationResult({"drums": np.ones(n - 3, np.float32), "bass": np.ones(n + 5, np.float32)},
                                    SR, f"demucs:{model_name}")

        monkeypatch.setattr(sepmod, "demucs_available", lambda: True)
        monkeypatch.setattr(sepmod, "separate_demucs", fake)
        res = separate(stereo_audio, "auto", model_name="htdemucs_6s")
        assert res.engine == "demucs:htdemucs_6s"
        assert all(v.size == n for v in res.stems.values())


# ---------------------------------------------------------------------------
# Demucs (only when installed and its weights are cached; never downloads)
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.demucs
@requires_demucs
class TestDemucs:
    @pytest.fixture(scope="class")
    def result(self, make_song):
        song = make_song(tempo=100)
        y = song.mix[: 8 * SR]
        return song, separate(Audio(y, SR), "demucs")

    def test_stems(self, result):
        song, res = result
        assert {"drums", "bass", "other", "vocals"} <= set(res.stems)
        assert res.engine.startswith("demucs:") and not res.approximate
        assert all(v.size == 8 * SR and v.dtype == np.float32 for v in res.stems.values())

    def test_quality_on_synthetic_song(self, result):
        song, res = result
        n = 8 * SR
        assert corr(res.stems["drums"], song.stems["drums"][:n]) > 0.85
        assert corr(res.stems["bass"], song.stems["bass"][:n]) > 0.8

    def test_sum_close_to_mix(self, result):
        song, res = result
        y = song.mix[: 8 * SR]
        total = np.sum(list(res.stems.values()), axis=0)
        assert np.sqrt(np.mean((total - y) ** 2)) < 0.2 * np.sqrt(np.mean(y ** 2))


def test_render_helpers_are_mono_float32():
    y = render_notes([NoteEvent(0.0, 0.5, 60, 100)], 1.0)
    assert y.dtype == np.float32 and y.ndim == 1
