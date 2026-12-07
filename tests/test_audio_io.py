"""Audio file decoding/encoding, URL download and MIDI import."""

from __future__ import annotations

from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from msm.audio.fetch import FetchError, download_audio, validate_url
from msm.audio.io import (
    AUDIO_EXTENSIONS,
    MIDI_EXTENSIONS,
    Audio,
    AudioLoadError,
    encode_with_ffmpeg,
    is_silent,
    load_audio,
    save_audio,
)
from msm.audio.midi_io import MidiLoadError, gm_program_family, load_midi
from msm.theory import Key, TimeSignature

from .conftest import sine


def _dominant_freq(y: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(y * np.hanning(y.size)))
    return float(np.fft.rfftfreq(y.size, 1 / sr)[np.argmax(spec)])


@pytest.fixture(scope="module")
def stereo_wav(tmp_path_factory) -> Path:
    """2 s stereo WAV at 44.1 kHz: 440 Hz left, 660 Hz right."""
    sr = 44100
    left, right = sine(440, 2.0, sr), sine(660, 2.0, sr)
    p = tmp_path_factory.mktemp("audio") / "stereo.wav"
    sf.write(str(p), np.stack([left, right], axis=1), sr, subtype="PCM_16")
    return p


# ---------------------------------------------------------------- Audio container
class TestAudio:
    def test_shapes_and_mono(self):
        a = Audio(np.stack([sine(440, 1.0), sine(440, 1.0)]), 22050)
        assert a.channels == 2 and a.n_samples == 22050 and a.duration == pytest.approx(1.0)
        assert a.mono().shape == (22050,)
        assert a.to_mono().channels == 1

    def test_1d_input_becomes_single_channel(self):
        a = Audio(sine(440, 0.5), 22050)
        assert a.channels == 1

    def test_resample_keeps_pitch(self):
        a = Audio(sine(440, 1.0, 44100)[None, :], 44100).resampled(22050)
        assert a.sr == 22050 and a.n_samples == pytest.approx(22050, abs=2)
        assert _dominant_freq(a.mono(), 22050) == pytest.approx(440, abs=2)

    def test_peak_and_rms(self):
        a = Audio(sine(440, 1.0, amp=0.5)[None, :], 22050)
        assert a.peak() == pytest.approx(0.5, abs=1e-3)
        assert a.rms_db() == pytest.approx(20 * np.log10(0.5 / np.sqrt(2)), abs=0.1)

    def test_is_silent(self):
        assert is_silent(np.zeros(1000))
        assert is_silent(np.array([]))
        assert is_silent(1e-5 * np.ones(1000))
        assert not is_silent(sine(440, 0.1))


# ---------------------------------------------------------------- decoding
class TestLoadAudio:
    def test_wav_native(self, stereo_wav):
        a = load_audio(stereo_wav)
        assert a.sr == 44100 and a.channels == 2 and a.duration == pytest.approx(2.0, abs=1e-3)
        assert _dominant_freq(a.samples[0], a.sr) == pytest.approx(440, abs=2)
        assert _dominant_freq(a.samples[1], a.sr) == pytest.approx(660, abs=2)

    def test_mono_and_resample(self, stereo_wav):
        a = load_audio(stereo_wav, sr=22050, mono=True)
        assert a.channels == 1 and a.sr == 22050

    def test_max_duration(self, stereo_wav):
        a = load_audio(stereo_wav, max_duration=0.5)
        assert a.duration == pytest.approx(0.5, abs=1e-3)

    @pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "FLOAT"])
    def test_wav_subtypes(self, tmp_path, subtype):
        p = tmp_path / f"x_{subtype}.wav"
        sf.write(str(p), sine(330, 1.0), 22050, subtype=subtype)
        a = load_audio(p)
        assert _dominant_freq(a.mono(), a.sr) == pytest.approx(330, abs=2)

    @pytest.mark.parametrize("ext", [".flac", ".ogg", ".aiff"])
    def test_soundfile_formats(self, tmp_path, ext):
        p = save_audio(tmp_path / f"x{ext}", sine(550, 1.0), 22050)
        a = load_audio(p)
        assert a.duration == pytest.approx(1.0, abs=0.01)
        assert _dominant_freq(a.mono(), a.sr) == pytest.approx(550, abs=2)

    @pytest.mark.parametrize("ext,args", [
        (".mp3", ["-codec:a", "libmp3lame", "-b:a", "128k"]),
        (".m4a", ["-codec:a", "aac", "-b:a", "128k"]),
        (".opus", ["-codec:a", "libopus", "-b:a", "96k"]),
        (".wma", ["-codec:a", "wmav2"]),
        (".mka", ["-codec:a", "flac"]),
        (".ac3", ["-codec:a", "ac3"]),
    ])
    def test_ffmpeg_formats(self, ffmpeg, stereo_wav, tmp_path, ext, args):
        dst = encode_with_ffmpeg(stereo_wav, tmp_path / f"enc{ext}", args)
        a = load_audio(dst)
        assert a.channels == 2
        assert a.duration == pytest.approx(2.0, abs=0.1)
        assert _dominant_freq(a.samples[0], a.sr) == pytest.approx(440, abs=3)

    def test_video_container_audio_track(self, ffmpeg, stereo_wav, tmp_path):
        # MP4 with a black video stream + AAC audio: only the audio must be decoded
        dst = tmp_path / "clip.mp4"
        import subprocess

        cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=2",
               "-i", str(stereo_wav), "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(dst)]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        a = load_audio(dst, mono=True)
        assert a.duration == pytest.approx(2.0, abs=0.15)
        assert _dominant_freq(a.mono(), a.sr) in (pytest.approx(440, abs=3), pytest.approx(660, abs=3))

    def test_missing_file(self, tmp_path):
        with pytest.raises(AudioLoadError, match="見つかりません"):
            load_audio(tmp_path / "nope.wav")

    def test_empty_file(self, tmp_path):
        p = tmp_path / "empty.mp3"
        p.write_bytes(b"")
        with pytest.raises(AudioLoadError, match="空"):
            load_audio(p)

    def test_corrupt_file(self, ffmpeg, tmp_path):
        p = tmp_path / "broken.mp3"
        p.write_bytes(b"this is not audio" * 100)
        with pytest.raises(AudioLoadError):
            load_audio(p)

    def test_corrupt_wav_falls_back_and_fails_cleanly(self, ffmpeg, tmp_path):
        p = tmp_path / "broken.wav"
        p.write_bytes(b"RIFF\x00\x00\x00\x00WAVEjunk" + b"\x00" * 64)
        with pytest.raises(AudioLoadError):
            load_audio(p)

    def test_midi_is_not_audio(self, tmp_path):
        p = tmp_path / "song.mid"
        p.write_bytes(b"MThd")
        with pytest.raises(AudioLoadError, match="MIDI"):
            load_audio(p)

    def test_save_requires_sr_for_arrays(self, tmp_path):
        with pytest.raises(ValueError):
            save_audio(tmp_path / "x.wav", sine(440, 0.1))

    def test_save_clips(self, tmp_path):
        p = save_audio(tmp_path / "loud.wav", 3 * sine(440, 0.2), 22050)
        a = load_audio(p)
        assert a.peak() <= 1.0

    def test_extension_tables(self):
        assert {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".mp4", ".webm"} <= AUDIO_EXTENSIONS
        assert ".mid" in MIDI_EXTENSIONS and not (MIDI_EXTENSIONS & AUDIO_EXTENSIONS)


# ---------------------------------------------------------------- URL download
class TestValidateUrl:
    @pytest.mark.parametrize("url,expected", [
        ("https://www.youtube.com/watch?v=abc", "https://www.youtube.com/watch?v=abc"),
        ("  http://example.com/a.mp3 ", "http://example.com/a.mp3"),
        ("youtu.be/xyz", "https://youtu.be/xyz"),
        ("localhost:8000/a.wav", "https://localhost:8000/a.wav"),
        ("HTTPS://Example.com/A", "HTTPS://Example.com/A"),
    ])
    def test_valid(self, url, expected):
        assert validate_url(url) == expected

    @pytest.mark.parametrize("url", ["", "   ", "ftp://example.com/a.mp3", "file:///etc/passwd", "javascript:alert(1)",
                                     "mailto:a@b.c", "data:audio/wav;base64,AAAA", "https://", "x" * 3000,
                                     "https://example.com:99999/a", "https://exa mple.com/"])
    def test_invalid(self, url):
        with pytest.raises(FetchError):
            validate_url(url)

    def test_non_string(self):
        with pytest.raises(FetchError):
            validate_url(None)  # type: ignore[arg-type]

    @pytest.mark.parametrize("url", ["http://127.0.0.1/a.mp3", "http://localhost:8000/x", "http://192.168.1.10/a",
                                     "http://10.0.0.1/", "http://[::1]/a", "http://169.254.1.1/"])
    def test_private_addresses_blocked_when_requested(self, url):
        validate_url(url)  # allowed by default (local use)
        with pytest.raises(FetchError, match="プライベート"):
            validate_url(url, allow_private=False)

    def test_public_allowed_when_private_blocked(self):
        assert validate_url("https://8.8.8.8/a", allow_private=False)


class FakeYDL:
    """Stand-in for yt_dlp.YoutubeDL driven by a canned info dict."""

    info: dict = {}
    last_opts: dict = {}

    def __init__(self, opts):
        type(self).last_opts = opts
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download=False):
        return dict(self.info)

    def process_ie_result(self, info, download=True):
        out = Path(self.opts["outtmpl"].replace("%(ext)s", "m4a"))
        out.write_bytes(b"\x00" * 128)
        for hook in self.opts.get("progress_hooks", []):
            hook({"status": "downloading", "downloaded_bytes": 64, "total_bytes": 128})
            hook({"status": "finished"})
        return {**info, "requested_downloads": [{"filepath": str(out)}]}


def _fake(info: dict):
    return type("Y", (FakeYDL,), {"info": info})


class TestDownload:
    def test_success_and_metadata(self, tmp_path):
        events = []
        cls = _fake({"title": "曲名", "duration": 200, "uploader": "someone", "webpage_url": "https://ex.com/v",
                     "extractor_key": "Youtube"})
        res = download_audio("https://ex.com/v", tmp_path, ydl_cls=cls, progress=lambda f, m: events.append(f))
        assert res.path.exists() and res.path.name == "source.m4a"
        assert (res.title, res.duration, res.uploader, res.extractor) == ("曲名", 200, "someone", "Youtube")
        assert events and events[-1] == 1.0
        opts = cls.last_opts
        assert opts["noplaylist"] is True and opts["format"].startswith("bestaudio")

    def test_playlist_takes_first_entry(self, tmp_path):
        cls = _fake({"_type": "playlist", "entries": [None, {"title": "first", "duration": 10}, {"title": "2nd"}]})
        assert download_audio("https://ex.com/list", tmp_path, ydl_cls=cls).title == "first"

    def test_empty_playlist(self, tmp_path):
        with pytest.raises(FetchError, match="プレイリスト"):
            download_audio("https://ex.com/list", tmp_path, ydl_cls=_fake({"_type": "playlist", "entries": []}))

    def test_live_rejected(self, tmp_path):
        with pytest.raises(FetchError, match="ライブ"):
            download_audio("https://ex.com/live", tmp_path, ydl_cls=_fake({"is_live": True}))

    def test_too_long_rejected(self, tmp_path):
        with pytest.raises(FetchError, match="長すぎる"):
            download_audio("https://ex.com/v", tmp_path, ydl_cls=_fake({"duration": 3600}), max_duration=600)

    def test_extractor_error_wrapped(self, tmp_path):
        class Broken(FakeYDL):
            def extract_info(self, url, download=False):
                raise RuntimeError("HTTP Error 403")

        with pytest.raises(FetchError, match="403"):
            download_audio("https://ex.com/v", tmp_path, ydl_cls=Broken)

    def test_invalid_url_never_reaches_downloader(self, tmp_path):
        class Exploding(FakeYDL):
            def __init__(self, opts):
                raise AssertionError("should not be constructed")

        with pytest.raises(FetchError):
            download_audio("ftp://ex.com/a", tmp_path, ydl_cls=Exploding)

    @pytest.mark.slow
    def test_real_ytdlp_direct_file_from_local_server(self, http_server, stereo_wav, tmp_path):
        base, root = http_server
        (root / "tone.wav").write_bytes(stereo_wav.read_bytes())
        res = download_audio(f"{base}/tone.wav", tmp_path)
        a = load_audio(res.path)
        assert a.duration == pytest.approx(2.0, abs=0.05)

    def test_real_ytdlp_404(self, http_server, tmp_path):
        base, _ = http_server
        with pytest.raises(FetchError):
            download_audio(f"{base}/missing.wav", tmp_path)


# ---------------------------------------------------------------- MIDI
def _write_midi(path: Path, *, tempo_bpm=120, ts=(4, 4), key="G", tempo_change=None, ppq=480) -> Path:
    mid = mido.MidiFile(type=1, ticks_per_beat=ppq)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=ts[0], denominator=ts[1], time=0))
    if key:
        meta.append(mido.MetaMessage("key_signature", key=key, time=0))
    if tempo_change:
        at_beat, bpm = tempo_change
        meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=int(at_beat * ppq)))
    mid.tracks.append(meta)

    piano = mido.MidiTrack()
    piano.append(mido.MetaMessage("track_name", name="Piano", time=0))
    piano.append(mido.Message("program_change", program=0, channel=0, time=0))
    for i, pitch in enumerate([60, 62, 64, 65, 67, 69, 71, 72]):  # one quarter each
        piano.append(mido.Message("note_on", note=pitch, velocity=90, channel=0, time=0))
        piano.append(mido.Message("note_off", note=pitch, velocity=0, channel=0, time=ppq))
    mid.tracks.append(piano)

    bass = mido.MidiTrack()
    bass.append(mido.MetaMessage("track_name", name="Bass", time=0))
    bass.append(mido.Message("program_change", program=33, channel=1, time=0))
    for pitch in [43, 38]:  # two half notes, note_on velocity 0 as note-off
        bass.append(mido.Message("note_on", note=pitch, velocity=100, channel=1, time=0))
        bass.append(mido.Message("note_on", note=pitch, velocity=0, channel=1, time=2 * ppq))
    mid.tracks.append(bass)

    drums = mido.MidiTrack()
    drums.append(mido.MetaMessage("track_name", name="Drums", time=0))
    for beat in range(4):
        drums.append(mido.Message("note_on", note=36 if beat % 2 == 0 else 38, velocity=110, channel=9, time=0))
        drums.append(mido.Message("note_on", note=42, velocity=70, channel=9, time=0))
        drums.append(mido.Message("note_off", note=42, velocity=0, channel=9, time=ppq))
    mid.tracks.append(drums)
    mid.save(str(path))
    return path


class TestMidi:
    def test_basic_import(self, tmp_path):
        m = load_midi(_write_midi(tmp_path / "a.mid"))
        names = {t.name for t in m.tracks}
        assert {"Piano", "Bass", "Drums"} <= names
        piano = next(t for t in m.tracks if t.name == "Piano")
        assert [n.pitch for n in piano.notes] == [60, 62, 64, 65, 67, 69, 71, 72]
        assert piano.notes[1].start == pytest.approx(0.5) and piano.notes[1].end == pytest.approx(1.0)
        bass = next(t for t in m.tracks if t.name == "Bass")
        assert bass.program == 33 and gm_program_family(bass.program) == "bass"
        assert [round(n.duration, 3) for n in bass.notes] == [1.0, 1.0]
        drums = next(t for t in m.tracks if t.is_drum)
        insts = [h.instrument for h in drums.drum_hits]
        assert insts.count("kick") == 2 and insts.count("snare") == 2 and insts.count("hihat") == 4
        assert m.key == Key(7, "major")
        assert m.time_signature == TimeSignature(4, 4)
        assert m.tempo == pytest.approx(120)
        assert np.allclose(m.beat_times[:4], [0, 0.5, 1.0, 1.5])
        assert np.allclose(m.downbeat_times[:2], [0, 2.0])

    def test_tempo_change(self, tmp_path):
        m = load_midi(_write_midi(tmp_path / "t.mid", tempo_change=(4, 60)))
        piano = next(t for t in m.tracks if t.name == "Piano")
        # first 4 quarters at 120 BPM (0.5 s), then 1 s each
        assert piano.notes[4].start == pytest.approx(2.0)
        assert piano.notes[5].start == pytest.approx(3.0)
        assert [round(b) for _, b in m.tempo_changes] == [120, 60]

    def test_compound_meter_felt_beats(self, tmp_path):
        m = load_midi(_write_midi(tmp_path / "c.mid", ts=(6, 8), tempo_bpm=120))
        assert m.time_signature.is_compound
        assert np.allclose(np.diff(m.beat_times[:3]), 0.75)  # dotted quarter at 120 quarter-BPM
        assert np.allclose(np.diff(m.downbeat_times[:2]), 1.5)

    def test_minor_key_signature(self, tmp_path):
        m = load_midi(_write_midi(tmp_path / "k.mid", key="F#m"))
        assert m.key == Key(6, "minor")

    def test_no_key_signature(self, tmp_path):
        assert load_midi(_write_midi(tmp_path / "n.mid", key=None)).key is None

    def test_hanging_note_closed(self, tmp_path):
        mid = mido.MidiFile(type=0, ticks_per_beat=96)
        tr = mido.MidiTrack()
        tr.append(mido.Message("note_on", note=60, velocity=80, time=0))
        tr.append(mido.Message("note_on", note=64, velocity=80, time=96))
        tr.append(mido.Message("note_off", note=64, velocity=0, time=96))
        mid.tracks.append(tr)
        p = tmp_path / "h.mid"
        mid.save(str(p))
        notes = load_midi(p).tracks[0].notes
        assert {n.pitch for n in notes} == {60, 64}
        assert all(n.end > n.start for n in notes)

    def test_empty_midi(self, tmp_path):
        mid = mido.MidiFile(type=1)
        mid.tracks.append(mido.MidiTrack())
        p = tmp_path / "e.mid"
        mid.save(str(p))
        with pytest.raises(MidiLoadError):
            load_midi(p)

    def test_corrupt_midi(self, tmp_path):
        p = tmp_path / "bad.mid"
        p.write_bytes(b"not a midi file")
        with pytest.raises(MidiLoadError):
            load_midi(p)

    @pytest.mark.parametrize("program,family", [(0, "piano"), (25, "guitar"), (33, "bass"), (40, "strings"),
                                                (56, "brass"), (73, "pipe"), (127, "sfx")])
    def test_gm_family(self, program, family):
        assert gm_program_family(program) == family
