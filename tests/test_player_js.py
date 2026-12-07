"""The browser MIDI player's parser (msm/server/static/player.js), run in Node.js when it is installed."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from msm.score.builder import ScoreOptions, build_score
from msm.score.midi_export import score_to_midi

from .test_score_build import ALL_PARTS, pop_result

ROOT = Path(__file__).resolve().parents[1]
PLAYER = ROOT / "msm" / "server" / "static" / "player.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

RUNNER = r"""
const fs = require("fs");
require(process.argv[2]);  // defines globalThis.MsmMidi
const files = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {};
for (const [name, b64] of Object.entries(files)) {
  try {
    const s = MsmMidi.parse(Buffer.from(b64, "base64"));
    out[name] = {
      ok: true, ppq: s.ppq, format: s.format, duration: s.duration, tempo: s.tempo, ts: s.timeSignature,
      parts: s.parts.map((p) => ({ name: p.name, channel: p.channel, program: p.program, timbre: p.timbre,
                                   drums: p.drums, notes: p.notes })),
      notes: s.notes.map((n) => [n.part, n.pitch, n.vel, n.start, n.end]),
      quarters: [0.5, 1.0, 1.25, 1.5].map((t) => s.secToTick(t) / s.ppq),
    };
  } catch (e) {
    out[name] = { ok: false, error: e.message, midiError: e instanceof MsmMidi.MidiError };
  }
}
process.stdout.write(JSON.stringify(out));
"""


def parse_in_node(files: dict[str, bytes], tmp_path: Path) -> dict:
    script = tmp_path / "run_player.js"
    script.write_text(RUNNER, encoding="utf-8")
    payload = json.dumps({k: base64.b64encode(v).decode() for k, v in files.items()})
    r = subprocess.run([NODE, str(script), str(PLAYER)], input=payload, capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def vlq(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def chunk(kind: bytes, data: bytes) -> bytes:
    return kind + len(data).to_bytes(4, "big") + data


def header(fmt: int, ntrks: int, division: int) -> bytes:
    return chunk(b"MThd", fmt.to_bytes(2, "big") + ntrks.to_bytes(2, "big") + division.to_bytes(2, "big"))


def handmade() -> bytes:
    """Format 0, 96 ticks per quarter: running status, note-on velocity 0, a tempo change, a sysex,
    two channels in one track, a note never released and an unknown chunk."""
    name = "ギター".encode("utf-8")
    ev = b"".join([
        vlq(0), b"\xff\x03", vlq(len(name)), name,
        vlq(0), b"\xff\x51\x03\x07\xa1\x20",  # 500000 us per quarter (120 bpm)
        vlq(0), b"\xff\x58\x04\x03\x02\x18\x08",  # 3/4
        vlq(0), b"\xf0\x03\x7e\x7f\xf7",  # sysex
        vlq(0), b"\xc0\x19",  # program 25 on channel 1
        vlq(0), b"\x90\x40\x64",  # E4 on
        vlq(0), b"\x3c\x50",  # running status: C4 on
        vlq(0), b"\x99\x24\x64",  # kick on channel 10
        vlq(48), b"\x89\x24\x00",
        vlq(48), b"\x90\x40\x00",  # E4 off (velocity 0)
        vlq(0), b"\x3c\x00",  # running status: C4 off
        vlq(96), b"\xff\x51\x03\x03\xd0\x90",  # 250000 us per quarter (240 bpm) from tick 192
        vlq(0), b"\x90\x43\x64",
        vlq(96), b"\x80\x43\x40",
        vlq(0), b"\x90\x45\x64",  # never released
        vlq(96), b"\xff\x2f\x00",
    ])
    return header(0, 1, 96) + chunk(b"XFIH", b"\x00\x01\x02\x03") + chunk(b"MTrk", ev)


def test_handmade_file(tmp_path):
    got = parse_in_node({"f": handmade()}, tmp_path)["f"]
    assert got["ok"], got
    assert (got["ppq"], got["format"], got["tempo"]) == (96, 0, 120)
    assert got["ts"]["numerator"] == 3 and got["ts"]["denominator"] == 4
    parts = got["parts"]
    assert [(p["name"], p["channel"], p["timbre"], p["drums"], p["notes"]) for p in parts] == [
        ("ギター（ch 1）", 0, "guitar", False, 4), ("ギター（ch 10）", 9, "drums", True, 1)]
    notes = sorted((p, pitch, vel, round(a, 6), round(b, 6)) for p, pitch, vel, a, b in got["notes"])
    assert notes == [(0, 60, 80, 0.0, 0.5), (0, 64, 100, 0.0, 0.5), (0, 67, 100, 1.0, 1.25), (0, 69, 100, 1.25, 1.5),
                     (1, 36, 100, 0.0, 0.25)]
    assert got["duration"] == pytest.approx(1.5)
    assert got["quarters"] == pytest.approx([1.0, 2.0, 3.0, 4.0])  # seconds -> quarters through the tempo change


def test_score_midi_matches_mido(tmp_path):
    mido = pytest.importorskip("mido")
    from msm.analysis.parts import PartConfig

    score = build_score(pop_result(), [PartConfig(**p.to_dict()) for p in ALL_PARTS], ScoreOptions(difficulty=4))
    path = score_to_midi(score, tmp_path / "score.mid")
    got = parse_in_node({"s": path.read_bytes()}, tmp_path)["s"]
    assert got["ok"], got
    mid = mido.MidiFile(str(path))
    sec_per_tick = mido.bpm2tempo(score.tempo) / 1e6 / mid.ticks_per_beat
    expected = []
    for track in mid.tracks[1:]:
        t, held, notes = 0, {}, []
        for m in track:
            t += m.time
            if m.type == "note_on" and m.velocity > 0:
                held.setdefault((m.channel, m.note), []).append((t, m.velocity))
            elif m.type in ("note_on", "note_off"):
                a, vel = held[(m.channel, m.note)].pop(0)
                notes.append((m.note, vel, round(a * sec_per_tick, 5), round(t * sec_per_tick, 5)))
        expected.append(sorted(notes))
    assert len(got["parts"]) == len(expected)
    for i, part in enumerate(got["parts"]):
        notes = sorted((n[1], n[2], round(n[3], 5), round(n[4], 5)) for n in got["notes"] if n[0] == i)
        assert notes == expected[i], part["name"]
        assert part["name"] == mid.tracks[i + 1].name.encode("latin-1").decode("utf-8")
    assert [p["name"] for p in got["parts"]][:3] == [p.name for p in score.parts][:3]
    assert {p["timbre"] for p in got["parts"]} >= {"voice", "guitar", "bass", "piano", "drums"}
    assert got["duration"] == pytest.approx(score.measure_count * score.ticks_per_bar / 12 * 60 / score.tempo, abs=0.6)


@pytest.mark.parametrize("data,needle", [
    (b"", "ではありません"),
    (b"RIFF\x00\x00\x00\x00RMIDdata", "ではありません"),
    (header(1, 1, 96) + b"MTrk\x00\x00\x00\x64\x00\x90", "切れています"),
    (header(1, 1, 0xE728) + chunk(b"MTrk", b"\x00\xff\x2f\x00"), "SMPTE"),
    (header(1, 1, 0), "時間単位"),
    (header(0, 1, 96) + chunk(b"MTrk", b"\x00\x40\x40"), "イベント"),  # data byte without a status
    (header(0, 0, 96), "トラックがありません"),
])
def test_errors(tmp_path, data, needle):
    got = parse_in_node({"e": data}, tmp_path)["e"]
    assert not got["ok"] and got["midiError"], got
    assert needle in got["error"]
