"""Deterministic synthesizer that renders songs together with exact ground truth.

Used by the test-suite and by ``scripts/benchmark.py`` to measure analysis accuracy
(tempo, beats, meter, key, chords, notes, drums) without copyrighted material.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import ChordSegment, DrumHit, NoteEvent
from .theory import Chord, Key, TimeSignature, midi_to_hz

SR = 22050

# ---------------------------------------------------------------------------
# Instrument tones
# ---------------------------------------------------------------------------

TIMBRES = ("piano", "pluck", "bass", "organ", "saw", "voice", "sine", "epiano")


def _envelope(n: int, sr: int, attack: float, release: float, sustain_decay: float | None) -> np.ndarray:
    t = np.arange(n) / sr
    env = np.ones(n)
    a = max(1, int(attack * sr))
    env[:a] = np.linspace(0.0, 1.0, a, endpoint=False) if a < n else np.linspace(0, 1, n)
    if sustain_decay:
        env *= np.exp(-t / sustain_decay)
    r = min(n, max(1, int(release * sr)))
    env[n - r:] *= np.linspace(1.0, 0.0, r)
    return env


def tone(pitch: float, duration: float, sr: int = SR, timbre: str = "piano", velocity: float = 0.8,
         vibrato_cents: float = 0.0, vibrato_rate: float = 5.5, tuning_cents: float = 0.0,
         rng: np.random.Generator | None = None) -> np.ndarray:
    """Render one note. ``pitch`` is a (possibly fractional) MIDI number."""
    n = max(1, int(round(duration * sr)))
    t = np.arange(n) / sr
    f0 = midi_to_hz(pitch + tuning_cents / 100.0)
    nyq = sr / 2.0

    # instantaneous frequency multiplier for vibrato (starts after 150 ms)
    if vibrato_cents:
        depth = np.clip((t - 0.15) / 0.2, 0, 1) * vibrato_cents
        mult = 2.0 ** (depth * np.sin(2 * np.pi * vibrato_rate * t) / 1200.0)
    else:
        mult = None

    if timbre == "sine":
        amps, decays, inharm = [1.0], [None], 0.0
        attack, release, sus = 0.01, 0.02, None
    elif timbre == "piano":
        h = np.arange(1, 13)
        amps = list(1.0 / h ** 1.1)
        decays = list(1.4 / h ** 0.5)
        inharm, attack, release, sus = 2e-4, 0.004, 0.03, None
    elif timbre == "epiano":
        h = np.arange(1, 7)
        amps = list([1.0, 0.25, 0.12, 0.05, 0.03, 0.02][: len(h)])
        decays = list(2.0 / h ** 0.7)
        inharm, attack, release, sus = 0.0, 0.004, 0.03, None
    elif timbre == "pluck":
        h = np.arange(1, 15)
        amps = list(np.abs(np.sin(np.pi * h * 0.18)) / h)
        decays = list(1.2 / h ** 0.6)
        inharm, attack, release, sus = 1e-4, 0.002, 0.02, None
    elif timbre == "bass":
        h = np.arange(1, 9)
        amps = list(1.0 / h ** 1.3)
        decays = list(1.6 / h ** 0.4)
        inharm, attack, release, sus = 0.0, 0.006, 0.03, None
    elif timbre == "organ":
        h = np.array([1, 2, 3, 4, 6, 8])
        amps = list(np.array([1.0, 0.6, 0.35, 0.25, 0.12, 0.08]))
        decays = [None] * len(h)
        inharm, attack, release, sus = 0.0, 0.012, 0.025, None
    elif timbre == "saw":
        h = np.arange(1, 30)
        amps = list(1.0 / h)
        decays = [None] * len(h)
        inharm, attack, release, sus = 0.0, 0.008, 0.03, None
    elif timbre == "voice":
        h = np.arange(1, 25)
        formants = [(730, 90), (1090, 110), (2440, 160)]  # vowel "a"
        fh = f0 * h
        resp = sum(np.exp(-0.5 * ((fh - fc) / bw) ** 2) * g for (fc, bw), g in zip(formants, (1.0, 0.6, 0.3)))
        amps = list((0.25 + resp) / h ** 0.6)
        decays = [None] * len(h)
        inharm, attack, release, sus = 0.0, 0.035, 0.05, None
    else:
        raise ValueError(f"unknown timbre {timbre}")

    harmonics = np.arange(1, len(amps) + 1) if timbre != "organ" else np.array([1, 2, 3, 4, 6, 8])
    y = np.zeros(n)
    phase_rng = rng or np.random.default_rng(int(pitch * 1000) % (2 ** 32))
    for k, (hnum, a, dec) in enumerate(zip(harmonics, amps, decays)):
        fk = f0 * hnum * np.sqrt(1 + inharm * hnum ** 2)
        if fk >= nyq * 0.95:
            break
        if mult is None:
            ph = 2 * np.pi * fk * t
        else:
            ph = 2 * np.pi * np.cumsum(fk * mult) / sr
        comp = a * np.sin(ph + phase_rng.uniform(0, 2 * np.pi))
        if dec:
            comp *= np.exp(-t / dec)
        y += comp
    y *= _envelope(n, sr, attack, release, sus)
    peak = np.max(np.abs(y)) or 1.0
    return (y / peak * velocity).astype(np.float32)


def drum(instrument: str, sr: int = SR, velocity: float = 0.9, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(hash(instrument) % (2 ** 32))
    if instrument == "kick":
        n = int(0.35 * sr)
        t = np.arange(n) / sr
        freq = 45 + 110 * np.exp(-t / 0.03)
        y = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t / 0.12)
        y[: int(0.002 * sr)] += rng.normal(0, 0.3, int(0.002 * sr))
    elif instrument == "snare":
        n = int(0.25 * sr)
        t = np.arange(n) / sr
        noise = rng.normal(0, 1, n)
        noise = np.diff(noise, prepend=0)  # tilt towards highs
        body = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05)
        y = 0.55 * noise * np.exp(-t / 0.07) + 0.6 * body
    elif instrument in ("hihat", "hihat_open"):
        dur = 0.08 if instrument == "hihat" else 0.4
        n = int(dur * sr)
        t = np.arange(n) / sr
        noise = rng.normal(0, 1, n)
        for _ in range(2):
            noise = np.diff(noise, prepend=0)
        y = noise * np.exp(-t / (0.02 if instrument == "hihat" else 0.15))
    elif instrument == "crash":
        n = int(1.2 * sr)
        t = np.arange(n) / sr
        noise = np.diff(rng.normal(0, 1, n), prepend=0)
        y = noise * np.exp(-t / 0.5)
    elif instrument == "ride":
        n = int(1.0 * sr)
        t = np.arange(n) / sr
        noise = np.diff(np.diff(rng.normal(0, 1, n), prepend=0), prepend=0)
        bell = sum(np.sin(2 * np.pi * f * t) for f in (3150.0, 4730.0, 6020.0)) / 3
        y = (0.6 * noise * np.exp(-t / 0.35) + 0.4 * bell * np.exp(-t / 0.6))
    elif instrument.startswith("tom"):
        base = {"tom_low": 90, "tom_mid": 130, "tom_high": 180}[instrument]
        n = int(0.35 * sr)
        t = np.arange(n) / sr
        freq = base * (1 + 0.5 * np.exp(-t / 0.02))
        y = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t / 0.15)
    else:
        raise ValueError(f"unknown drum {instrument}")
    y = y / (np.max(np.abs(y)) or 1.0) * velocity
    return y.astype(np.float32)


def render_notes(notes: list[NoteEvent], duration: float | None = None, sr: int = SR, timbre: str = "piano",
                 vibrato_cents: float = 0.0, tuning_cents: float = 0.0, release_tail: float = 0.0) -> np.ndarray:
    """Render a list of notes into a mono buffer."""
    end = max((n.end for n in notes), default=0.0) + 0.5
    total = int(round((duration if duration is not None else end) * sr))
    out = np.zeros(total, dtype=np.float32)
    for i, n in enumerate(notes):
        y = tone(n.pitch, n.duration + release_tail, sr, timbre, n.velocity / 127.0, vibrato_cents,
                 tuning_cents=tuning_cents, rng=np.random.default_rng(i))
        s = max(0, int(round(n.start * sr)))
        if s >= total:
            continue
        e = min(total, s + y.size)
        out[s:e] += y[: e - s]
    return out


def render_drums(hits: list[DrumHit], duration: float, sr: int = SR) -> np.ndarray:
    total = int(round(duration * sr))
    out = np.zeros(total, dtype=np.float32)
    for i, h in enumerate(hits):
        y = drum(h.instrument, sr, h.velocity / 127.0, rng=np.random.default_rng(1000 + i))
        s = max(0, int(round(h.time * sr)))
        if s >= total:
            continue
        e = min(total, s + y.size)
        out[s:e] += y[: e - s]
    return out


# ---------------------------------------------------------------------------
# Song builder
# ---------------------------------------------------------------------------

@dataclass
class SongSpec:
    tempo: float = 120.0  # felt beats per minute (dotted quarters in compound meters)
    time_signature: TimeSignature = field(default_factory=TimeSignature)
    key: Key = field(default_factory=lambda: Key(0, "major"))
    chords: list[str] = field(default_factory=lambda: ["C", "G", "Am", "F"])  # one per bar (or "C G" = 2)
    repeats: int = 2
    melody: str | list | None = "auto"  # "auto", None, or list of (pitch, start_q, dur_q)
    melody_timbre: str = "voice"
    comp: str | None = "block"  # block | pulse | arp | strum | None
    comp_timbre: str = "piano"
    bass: str | None = "root"  # root | quarter | root5 | eighth | None
    bass_timbre: str = "bass"
    drums: str | None = "auto"  # auto | rock | waltz | compound | None
    lead_in: float = 0.0  # seconds of silence before measure 1
    tempo_end: float | None = None  # linear tempo change towards this tempo
    jitter_ms: float = 0.0  # timing humanization (std-dev)
    tuning_cents: float = 0.0
    vibrato_cents: float = 0.0
    noise_db: float | None = None  # add white noise at this level (dBFS)
    seed: int = 0
    sr: int = SR


@dataclass
class Song:
    spec: SongSpec
    mix: np.ndarray
    stems: dict[str, np.ndarray]
    notes: dict[str, list[NoteEvent]]  # melody / bass / comp
    drum_hits: list[DrumHit]
    chords: list[ChordSegment]
    beat_times: np.ndarray
    downbeat_times: np.ndarray
    sr: int

    @property
    def duration(self) -> float:
        return self.mix.size / self.sr

    @property
    def key(self) -> Key:
        return self.spec.key


def _voicing(chord: Chord, center: int = 60) -> list[int]:
    root = chord.root + 12 * ((center - 6 - chord.root) // 12)
    while root < center - 6:
        root += 12
    pitches = [root + i for i in chord.info.intervals]
    return pitches


def _bass_pitch(pc: int) -> int:
    p = 36 + pc  # C2..B2
    if p > 45:  # keep the bass between E1(28)..A2(45) region
        p -= 12
    return p


def build_song(spec: SongSpec) -> Song:
    rng = np.random.default_rng(spec.seed)
    ts = spec.time_signature
    bq = ts.beat_quarters  # quarters per felt beat
    bpb = ts.beats_per_bar
    bar_q = ts.quarters_per_bar

    bars: list[list[Chord]] = []
    for _ in range(spec.repeats):
        for entry in spec.chords:
            bars.append([Chord.parse(c) for c in entry.split()])
    n_bars = len(bars)
    n_beats = n_bars * bpb

    # beat times with optional linear tempo change
    t_end = spec.tempo_end or spec.tempo
    tempos = np.linspace(spec.tempo, t_end, n_beats + 8)
    periods = 60.0 / tempos
    beat_times = spec.lead_in + np.concatenate([[0.0], np.cumsum(periods)])  # beats 0..n_beats+8

    def q_to_time(q: float) -> float:
        b = q / bq
        i = int(np.floor(b))
        i = min(max(i, 0), beat_times.size - 2)
        return float(beat_times[i] + (b - i) * (beat_times[i + 1] - beat_times[i]))

    def jitter() -> float:
        return float(rng.normal(0, spec.jitter_ms / 1000.0)) if spec.jitter_ms else 0.0

    song_end_q = n_bars * bar_q
    duration = q_to_time(song_end_q) + 1.0

    # --- chords ground truth
    chord_segments: list[ChordSegment] = []
    chord_events: list[tuple[float, float, Chord]] = []  # (start_q, end_q, chord)
    for b, chords in enumerate(bars):
        span = bar_q / len(chords)
        for k, c in enumerate(chords):
            s_q = b * bar_q + k * span
            chord_events.append((s_q, s_q + span, c))
    for s_q, e_q, c in chord_events:
        if chord_segments and chord_segments[-1].chord == c:
            chord_segments[-1].end = q_to_time(e_q)
        else:
            chord_segments.append(ChordSegment(q_to_time(s_q), q_to_time(e_q), c))

    notes: dict[str, list[NoteEvent]] = {"melody": [], "bass": [], "comp": []}

    # --- comping
    eighth_q = 0.5
    for s_q, e_q, c in chord_events:
        voicing = _voicing(c)
        vel = 70
        if spec.comp == "block":
            for p in voicing:
                notes["comp"].append(NoteEvent(q_to_time(s_q) + jitter(), q_to_time(e_q) - 0.02, p, vel))
        elif spec.comp == "pulse":
            q = s_q
            while q < e_q - 1e-9:
                on = q_to_time(q) + jitter()
                for p in voicing:
                    notes["comp"].append(NoteEvent(on, q_to_time(min(q + bq, e_q)) - 0.03, p, vel))
                q += bq
        elif spec.comp == "arp":
            seq = voicing + [voicing[1] + 12 if len(voicing) > 1 else voicing[0] + 12]
            q, k = s_q, 0
            while q < e_q - 1e-9:
                p = seq[k % len(seq)]
                notes["comp"].append(NoteEvent(q_to_time(q) + jitter(), q_to_time(q + eighth_q) - 0.01, p, vel))
                q += eighth_q
                k += 1
        elif spec.comp == "strum":
            guitar = sorted(set(voicing + [voicing[0] - 12, voicing[0] + 12]))
            q = s_q
            while q < e_q - 1e-9:
                on = q_to_time(q) + jitter()
                for k, p in enumerate(guitar):
                    notes["comp"].append(NoteEvent(on + 0.008 * k, q_to_time(min(q + 1.0, e_q)) - 0.03, p, vel))
                q += 1.0
        elif spec.comp is not None:
            raise ValueError(spec.comp)

    # --- bass
    for s_q, e_q, c in chord_events:
        root = _bass_pitch(c.root if c.bass is None else c.bass)
        fifth = root + 7
        if spec.bass == "root":
            notes["bass"].append(NoteEvent(q_to_time(s_q) + jitter(), q_to_time(e_q) - 0.03, root, 95))
        elif spec.bass in ("quarter", "root5", "eighth"):
            step = 0.5 if spec.bass == "eighth" else bq
            q, k = s_q, 0
            while q < e_q - 1e-9:
                p = fifth if (spec.bass == "root5" and k % 2 == 1) else root
                notes["bass"].append(NoteEvent(q_to_time(q) + jitter(), q_to_time(min(q + step, e_q)) - 0.04, p, 95))
                q += step
                k += 1
        elif spec.bass is not None:
            raise ValueError(spec.bass)

    # --- melody
    if spec.melody == "auto":
        scale = spec.key.scale if spec.key.mode == "major" else \
            tuple((spec.key.tonic + s) % 12 for s in (0, 2, 3, 5, 7, 8, 11))
        pool = [p for p in range(64, 86) if p % 12 in scale]
        cur = pool[len(pool) // 2]
        for s_q, e_q, c in chord_events:
            q = s_q
            while q < e_q - 1e-9:
                dur = float(rng.choice([1.0, 0.5, 0.5, 1.0, 2.0])) if bq == 1.0 else float(rng.choice([0.5, 1.0, 1.5]))
                dur = min(dur, e_q - q)
                if rng.random() < 0.12 and q > s_q:
                    q += dur  # rest
                    continue
                # prefer chord tones on strong positions
                cands = [p for p in pool if abs(p - cur) <= 5]
                chord_tones = [p for p in cands if p % 12 in c.pitch_classes]
                choices = chord_tones if (abs((q - s_q) % bq) < 1e-9 and chord_tones) else cands
                cur = int(rng.choice(choices))
                notes["melody"].append(NoteEvent(q_to_time(q) + jitter(), q_to_time(q + dur) - 0.03, cur, 100))
                q += dur
    elif isinstance(spec.melody, list):
        for p, s_q, d_q in spec.melody:
            notes["melody"].append(NoteEvent(q_to_time(s_q), q_to_time(s_q + d_q) - 0.03, int(p), 100))

    # --- drums
    style = spec.drums
    if style == "auto":
        style = "compound" if ts.is_compound else ("waltz" if bpb == 3 else "rock")
    hits: list[DrumHit] = []
    if style:
        for b in range(n_bars):
            base = b * bar_q
            if style == "rock":
                for k in range(int(bar_q / 0.5)):
                    hits.append(DrumHit(q_to_time(base + k * 0.5) + jitter(), "hihat", 70))
                for q in (0.0, 2.0):
                    if q < bar_q:
                        hits.append(DrumHit(q_to_time(base + q) + jitter(), "kick", 110))
                for q in (1.0, 3.0):
                    if q < bar_q:
                        hits.append(DrumHit(q_to_time(base + q) + jitter(), "snare", 100))
            elif style == "waltz":
                hits.append(DrumHit(q_to_time(base) + jitter(), "kick", 110))
                for q in (1.0, 2.0):
                    hits.append(DrumHit(q_to_time(base + q) + jitter(), "snare", 80))
                for k in range(3):
                    hits.append(DrumHit(q_to_time(base + k) + jitter(), "hihat", 65))
            elif style == "compound":
                n_eighths = int(round(bar_q / 0.5))
                for k in range(n_eighths):
                    hits.append(DrumHit(q_to_time(base + k * 0.5) + jitter(), "hihat", 65))
                for k in range(0, n_eighths, 6):
                    hits.append(DrumHit(q_to_time(base + k * 0.5) + jitter(), "kick", 110))
                    if k + 3 < n_eighths:
                        hits.append(DrumHit(q_to_time(base + (k + 3) * 0.5) + jitter(), "snare", 100))
            else:
                raise ValueError(style)
    hits.sort(key=lambda h: h.time)
    for h in hits:
        h.time = max(0.0, h.time)

    # --- render
    sr = spec.sr
    for v in notes.values():
        v.sort(key=lambda n: (n.start, n.pitch))
        for n in v:
            n.start = max(0.0, n.start)
    stems: dict[str, np.ndarray] = {}
    total = int(round(duration * sr))

    def fit(y):
        out = np.zeros(total, dtype=np.float32)
        out[: min(total, y.size)] = y[:total]
        return out

    if notes["melody"]:
        stems["melody"] = fit(render_notes(notes["melody"], duration, sr, spec.melody_timbre,
                                           vibrato_cents=spec.vibrato_cents, tuning_cents=spec.tuning_cents)) * 0.45
    if notes["comp"]:
        stems["comp"] = fit(render_notes(notes["comp"], duration, sr, spec.comp_timbre,
                                         tuning_cents=spec.tuning_cents)) * 0.22
    if notes["bass"]:
        stems["bass"] = fit(render_notes(notes["bass"], duration, sr, spec.bass_timbre,
                                         tuning_cents=spec.tuning_cents)) * 0.5
    if hits:
        stems["drums"] = fit(render_drums(hits, duration, sr)) * 0.4
    mix = np.sum(list(stems.values()), axis=0) if stems else np.zeros(total, dtype=np.float32)
    if spec.noise_db is not None:
        mix = mix + rng.normal(0, 10 ** (spec.noise_db / 20), mix.size).astype(np.float32)
    peak = float(np.max(np.abs(mix))) or 1.0
    scale = 0.9 / peak
    mix = (mix * scale).astype(np.float32)
    stems = {k: (v * scale).astype(np.float32) for k, v in stems.items()}

    bt = beat_times[: n_beats + 1]
    downbeats = bt[::bpb]
    return Song(spec, mix, stems, notes, hits, chord_segments, bt[:-1], downbeats[:n_bars], sr)
