"""The score editor's pure helpers (msm/server/static/editor.js), run in Node.js when it is installed."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from msm.analysis.parts import PartConfig
from msm.score import ScoreOptions, build_score
from msm.score.edit import apply_edits, editor_view

from .test_score_build import part, pop_result

ROOT = Path(__file__).resolve().parents[1]
EDITOR = ROOT / "msm" / "server" / "static" / "editor.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

RUNNER = r"""
const fs = require("fs");
require(process.argv[2]);  // defines globalThis.MsmEditor
const I = MsmEditor._internal;
const job = JSON.parse(fs.readFileSync(0, "utf8"));
const out = { names: [60, 61, 70, 21].map((p) => [I.noteName(p, false), I.noteName(p, true)]),
              grid44: I.gridOptions(job.m44).map((o) => o.value), grid68: I.gridOptions(job.m68).map((o) => o.value),
              lengths: I.lengthOptions(job.m68).map((o) => o.value), where: I.where(job.model, 66), previews: [] };
for (const ops of job.sessions) {
  const m = JSON.parse(JSON.stringify(job.model));
  for (const op of ops) I.localApply(m, op);
  out.previews.push(m.parts.map((p) => p.voices.map((v) => v.events.map((e) => [e[0], e[1], e[2]]))));
}
out.notes = I.notesOf(job.model.parts[1], job.model.parts[1].voices[0]).slice(0, 2);
process.stdout.write(JSON.stringify(out));
"""


def run(payload: dict, tmp_path: Path) -> dict:
    script = tmp_path / "run_editor.js"
    script.write_text(RUNNER, encoding="utf-8")
    r = subprocess.run([NODE, str(script), str(EDITOR)], input=json.dumps(payload), capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_editor_helpers_and_local_preview(tmp_path):
    parts = [part("v", "vocals", "voice", "staff"), part("g", "vocals", "guitar", "staff_tab"),
             part("d", "drums", "drums", "percussion")]
    score = build_score(pop_result(), [PartConfig(**p.to_dict()) for p in parts], ScoreOptions(difficulty=4))
    model = editor_view(score)
    first = model["parts"][0]["voices"][0]["events"][0]
    sessions = [
        [{"op": "update_note", "part": "v", "voice": 1, "tick": first[0], "pitch": first[2][0], "to_pitch": 70}],
        [{"op": "add_note", "part": "v", "voice": 1, "tick": 3, "dur": 3, "pitch": 62}],
        [{"op": "delete_note", "part": "v", "voice": 1, "tick": first[0], "pitch": first[2][0]}],
        [{"op": "update_note", "part": "v", "voice": 1, "tick": 6, "pitch": model["parts"][0]["voices"][0]["events"][1][2][0],
          "to_tick": 9}],
        [{"op": "add_note", "part": "d", "voice": 2, "tick": 3, "dur": 3, "drum": "kick"}],
    ]
    out = run({"model": model, "sessions": sessions, "m44": {"triplets": True, "compound": False, "ticks_per_beat": 12},
               "m68": {"triplets": False, "compound": True, "ticks_per_beat": 18}}, tmp_path)
    assert out["names"] == [["C4", "C4"], ["C#4", "D♭4"], ["A#4", "B♭4"], ["A0", "A0"]]
    assert out["grid44"] == [3, 6, 4, 12] and out["grid68"] == [3, 6, 18]
    assert 4 not in out["lengths"]  # no triplets in 6/8
    assert out["where"] == "2 小節 2.5 拍目"
    assert out["notes"][0]["key"].startswith("1:0:") and out["notes"][0]["fret"] is not None
    # the local preview agrees with the server on simple edits (the server's answer replaces it anyway)
    for ops, preview in zip(sessions, out["previews"]):
        server = apply_edits(score, ops)
        want = [[[[e[0], e[1], e[2]] for e in v["events"]] for v in p["voices"]] for p in editor_view(server)["parts"]]
        assert preview == want, ops


ASSIST_RUNNER = r"""
const fs = require("fs");
require(process.argv[2]);
const I = MsmEditor._internal;
const job = JSON.parse(fs.readFileSync(0, "utf8"));
const out = { ops: job.picks.map((p) => I.proposalOps(job.changes, new Set(p))),
              bars: [I.barsOf({ ticks_per_bar: 48 }, job.notes), I.barsOf({ ticks_per_bar: 48 }, [])] };
process.stdout.write(JSON.stringify(out));
"""


def test_claude_proposal_helpers(tmp_path):
    """The ops of the changes the user keeps (refused ones have none) and the bars of the selected notes."""
    script = tmp_path / "run_assist.js"
    script.write_text(ASSIST_RUNNER, encoding="utf-8")
    a, b, c = ({"op": "set_key", "key": "D"},), ({"op": "set_meta", "tempo": 90}, {"op": "set_meta", "title": "x"}), ()
    changes = [{"applied": True, "ops": list(a)}, {"applied": True, "ops": list(b)}, {"applied": False, "ops": list(c)}]
    payload = {"changes": changes, "picks": [[0, 1, 2], [1], [2], []],
               "notes": [{"tick": 50}, {"tick": 191}, {"tick": 96}]}
    r = subprocess.run([NODE, str(script), str(EDITOR)], input=json.dumps(payload), capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["ops"] == [list(a) + list(b), list(b), [], []]
    assert out["bars"] == [[2, 4], None]
