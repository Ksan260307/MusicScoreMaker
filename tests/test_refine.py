"""Claude's touch-up of an analysis (msm.arrange.refine) and the sign-in backend (msm.arrange.login).

Nothing here reaches Claude: a fake generator answers, and the Claude Code CLI is a small Python script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from msm.analysis.pipeline import AnalysisResult
from msm.arrange import ArrangeError, Generation, RefineOptions, refine_analysis
from msm.arrange import login as login_mod
from msm.arrange.login import ClaudeCliGenerator, find_claude_cli, login_status, render_conversation
from msm.arrange.refine import REFINE_SCHEMA, apply_corrections, build_refine_message

from .test_score_build import pop_result


class Fake:
    model, backend = "fake-model", "login"

    def __init__(self, reply: dict | str, stop: str = "end_turn"):
        self.reply, self.stop, self.calls = reply, stop, []

    def generate(self, system, messages, schema, progress=None):
        self.calls.append((system, messages, schema))
        text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return Generation(text=text, stop_reason=self.stop, usage={"input_tokens": 10, "output_tokens": 5})


def reply(**kw) -> dict:
    return {"summary": "", "key": "", "key_reason": "", "chords": [], "notes": [], **kw}


def first_note(res, name):
    t = res.track(name)
    q = t.q_notes[0]
    bar = res.grid.ticks_per_bar
    return t, q, q.tick // bar + 1, (q.tick % bar) / 12


def test_message_and_schema():
    res = pop_result()
    msg = build_refine_message(res)
    assert "track: vocals" in msg and "コード進行" in msg and "# 依頼" in msg
    assert set(REFINE_SCHEMA["required"]) == {"summary", "key", "key_reason", "chords", "notes"}


def test_key_chord_and_note_corrections():
    res = pop_result()
    before = AnalysisResult.from_dict(json.loads(json.dumps(res.to_dict())))
    t, q, bar, at = first_note(res, "vocals")
    name = __import__("msm.theory", fromlist=["note_name"]).note_name(q.pitch)
    chart0 = res.chord_chart[0]
    data = reply(summary="直しました", key="A minor", key_reason="終止が Am",
                 chords=[{"bar": 1, "at": 2, "chord": "G7", "reason": "ベースが G"},
                         {"bar": 1, "at": 0, "chord": "Qx", "reason": ""},
                         {"bar": 500, "at": 0, "chord": "C", "reason": ""}],
                 notes=[{"track": "vocals", "bar": bar, "at": at, "pitch": name, "action": "octave_up", "to": "",
                         "reason": "オクターブ"},
                        {"track": "nope", "bar": 1, "at": 0, "pitch": "C4", "action": "delete", "to": "", "reason": ""},
                        {"track": "vocals", "bar": bar, "at": at, "pitch": "C9", "action": "delete", "to": "",
                         "reason": ""}])
    out = refine_analysis(res, RefineOptions(backend="login"), generator=Fake(data))
    assert res.to_dict() == before.to_dict()  # the original analysis is untouched
    r = out.result
    assert r.key.name == "A minor" and out.summary == "直しました"
    kinds = [(c["kind"], c["applied"]) for c in out.changes]
    assert kinds == [("key", True), ("chord", True), ("chord", False), ("chord", False), ("note", True),
                     ("note", False), ("note", False)]
    # the chord changes from beat 3 of bar 1 to the end of the original chord
    split = [c for c in r.chord_chart if c.tick < chart0.tick + chart0.dur]
    assert [c.tick for c in split] == [chart0.tick, 24] and split[1].chord.symbol() == "G7"
    assert sum(c.dur for c in r.chord_chart) == sum(c.dur for c in before.chord_chart)
    t2 = r.track("vocals")
    assert t2.q_notes[0].pitch == q.pitch + 12
    assert r.refinement["changes"] == out.changes and r.refinement["model"] == "fake-model"
    # the record survives a save / load
    again = AnalysisResult.from_dict(json.loads(json.dumps(r.to_dict())))
    assert again.refinement["summary"] == "直しました" and "refinement" not in before.to_dict()


def test_note_delete_and_change_limits():
    res = pop_result()
    t, q, bar, at = first_note(res, "bass")
    from msm.theory import note_name

    n = len(t.q_notes)
    data = reply(notes=[
        {"track": "bass", "bar": bar, "at": at, "pitch": note_name(q.pitch), "action": "change",
         "to": note_name(q.pitch + 19), "reason": ""},  # more than an octave: refused
        {"track": "bass", "bar": bar, "at": at, "pitch": note_name(q.pitch), "action": "delete", "to": "",
         "reason": "雑音"}])
    changes = apply_corrections(res, data)
    assert [c["applied"] for c in changes] == [False, True]
    assert len(res.track("bass").q_notes) == n - 1
    # a budget of corrections
    many = reply(chords=[{"bar": 1, "at": 0, "chord": "C", "reason": ""}] * 10)
    assert len(apply_corrections(pop_result(), many, max_changes=3)) == 3
    # positions of the wrong type (a reply the schema did not check) are refused, not an error
    odd = apply_corrections(pop_result(), reply(chords=[{"bar": "x", "at": "y", "chord": "C"}],
                                                notes=[{"track": "vocals", "bar": None, "at": "?", "pitch": "C4",
                                                        "action": "delete"}]))
    assert [c["applied"] for c in odd] == [False, False] and odd[0]["where"] == "位置不明"


def test_refusal_and_bad_output():
    with pytest.raises(ArrangeError, match="応じません"):
        refine_analysis(pop_result(), RefineOptions(backend="login"), generator=Fake(reply(), stop="refusal"))
    with pytest.raises(ArrangeError, match="読み取れません"):
        refine_analysis(pop_result(), RefineOptions(backend="login"), generator=Fake("not json"))
    with pytest.raises(ArrangeError, match="無効"):  # tests run with MSM_CLAUDE_BACKEND=off: no real Claude
        refine_analysis(pop_result(), RefineOptions())


# ----------------------------------------------------------------------------- the sign-in backend
FAKE_CLI = r'''
import json, os, sys
args = sys.argv[1:]
log = os.environ.get("FAKE_CLAUDE_LOG")
if args[:2] == ["auth", "status"]:
    print(json.dumps({"loggedIn": os.environ.get("FAKE_LOGGED_IN", "1") == "1", "authMethod": "claude.ai",
                      "email": "someone@example.com", "orgName": "Org"}))
    sys.exit(0)
prompt = sys.stdin.buffer.read().decode("utf-8")  # Claude Code reads its prompt as UTF-8
if log:
    with open(log, "w", encoding="utf-8") as f:
        json.dump({"args": args, "prompt": prompt, "has_key": "ANTHROPIC_API_KEY" in os.environ,
                   "cwd": os.getcwd()}, f)
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "login":
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True,
                      "result": "Invalid API key · Please run /login"}))
elif mode == "garbage":
    print("boom", file=sys.stderr)
    sys.exit(3)
else:
    print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "done",
                      "structured_output": {"summary": "ok", "key": "", "key_reason": "", "chords": [], "notes": []},
                      "usage": {"input_tokens": 7, "output_tokens": 3, "service_tier": "standard"}}))
'''


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLI, encoding="utf-8")
    log = tmp_path / "call.json"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-not-a-key")  # must not reach Claude Code
    login_mod._status_cache.clear()
    return [sys.executable, str(script)], log


def test_cli_generator_uses_the_sign_in(fake_cli):
    cmd, log = fake_cli
    gen = ClaudeCliGenerator("claude-opus-5-5", "medium", command=cmd)
    seen = []
    g = gen.generate("SYSTEM", [{"role": "user", "content": [{"type": "text", "text": "曲の解析"}]}], REFINE_SCHEMA,
                     seen.append)
    assert json.loads(g.text)["summary"] == "ok" and g.usage == {"input_tokens": 7, "output_tokens": 3}
    call = json.loads(log.read_text(encoding="utf-8"))
    args = call["args"]
    assert call["has_key"] is False  # the API key is removed: the Claude sign-in is used
    assert call["prompt"] == "曲の解析"
    assert args[:3] == ["-p", "--output-format", "json"] and args[args.index("--model") + 1] == "claude-opus-5-5"
    assert args[args.index("--tools") + 1] == "" and "--strict-mcp-config" in args and "--no-session-persistence" in args
    assert args[args.index("--system-prompt") + 1] == "SYSTEM"
    assert json.loads(args[args.index("--json-schema") + 1]) == REFINE_SCHEMA
    assert Path(call["cwd"]).name.startswith("msm_claude_")  # an empty folder: no project files or settings


def test_cli_generator_errors(fake_cli, monkeypatch):
    cmd, _ = fake_cli
    gen = ClaudeCliGenerator("m", command=cmd)
    monkeypatch.setenv("FAKE_MODE", "login")
    with pytest.raises(ArrangeError, match="ログインしていません"):
        gen.generate("S", [{"role": "user", "content": "x"}], {})
    monkeypatch.setenv("FAKE_MODE", "garbage")
    with pytest.raises(ArrangeError, match="終了コード 3"):
        gen.generate("S", [{"role": "user", "content": "x"}], {})


def test_refine_through_the_cli(fake_cli):
    cmd, _ = fake_cli
    out = refine_analysis(pop_result(), RefineOptions(backend="login"), generator=ClaudeCliGenerator("m", command=cmd))
    assert out.summary == "ok" and out.changes == [] and out.result.refinement["backend"] == "login"


def test_login_status_keeps_no_account_details(fake_cli, monkeypatch):
    cmd, _ = fake_cli
    assert login_status(cmd, fresh=True) == {"found": True, "logged_in": True, "method": "claude.ai"}
    monkeypatch.setenv("FAKE_LOGGED_IN", "0")
    assert login_status(cmd, fresh=True)["logged_in"] is False
    assert login_status([str(Path(cmd[1]).with_name("missing.exe"))], fresh=True)["logged_in"] is None


def test_find_cli_and_conversation(tmp_path, monkeypatch):
    exe = tmp_path / "claude.exe"
    exe.write_bytes(b"")
    monkeypatch.setenv("MSM_CLAUDE_CLI", str(exe))
    assert find_claude_cli() == [str(exe)]
    monkeypatch.setenv("MSM_CLAUDE_CLI", str(tmp_path / "none.exe"))
    assert find_claude_cli() is None
    text = render_conversation([{"role": "user", "content": "依頼"}, {"role": "assistant", "content": "{}"},
                                {"role": "user", "content": [{"type": "text", "text": "直して"}]}])
    assert "### ユーザー\n依頼" in text and "前回の出力）\n{}" in text and text.endswith("直して")
    # a .cmd wrapper gets the system prompt and the schema inside the prompt
    gen = ClaudeCliGenerator("m", command=["claude.cmd"])
    assert "--system-prompt" not in gen.args("S", {"a": 1}) and "JSON Schema" in gen.prompt("S", [
        {"role": "user", "content": "x"}], {"a": 1})


# ----------------------------------------------------------------------------- in the web app
def test_server_touch_up_and_switch_back(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from msm.server.app import ServerSettings, create_app

    from .test_server import H

    monkeypatch.setenv("MSM_CLAUDE_BACKEND", "login")
    res = pop_result()
    t, q, bar, at = first_note(res, "vocals")
    from msm.theory import note_name

    answer = reply(summary="1 音直しました", notes=[{"track": "vocals", "bar": bar, "at": at,
                                                   "pitch": note_name(q.pitch), "action": "octave_down", "to": "",
                                                   "reason": "高すぎる"}])
    seen = []

    def factory(opts):
        seen.append(opts)
        return Fake(answer)

    def fake_analyze(source, opts, progress, work_dir=None):
        return pop_result()

    settings = ServerSettings(data_dir=tmp_path / "d", inline_jobs=True, generator_factory=factory,
                              analyze_fn=fake_analyze)
    with TestClient(create_app(settings)) as c:
        info = c.get("/api/info").json()["claude"]
        assert info["backend"] == "login" and info["ready"] is True and info["refine_default"] is True
        r = c.post("/api/jobs", data={"url": "https://example.com/watch?v=1"}, headers=H)
        job = c.get(f"/api/jobs/{r.json()['id']}").json()
        ref = job["refinement"]
        assert ref["state"] == "applied" and ref["summary"] == "1 音直しました" and ref["changes"][0]["applied"]
        assert len(seen) == 1 and seen[0].backend == "login"
        jid = job["id"]
        ana = c.get(f"/api/jobs/{jid}/analysis.json").json()
        assert ana["refinement"]["summary"] == "1 音直しました"
        back = c.post(f"/api/jobs/{jid}/refinement", json={"use": "original"}, headers=H).json()
        assert back["refinement"]["state"] == "original" and back["refinement"]["changes"]
        assert "refinement" not in c.get(f"/api/jobs/{jid}/analysis.json").json()
        again = c.post(f"/api/jobs/{jid}/refinement", json={"use": "refined"}, headers=H).json()
        assert again["refinement"]["state"] == "applied"
        assert c.post(f"/api/jobs/{jid}/refinement", json={"use": "other"}, headers=H).status_code == 422
        # the option can be turned off per analysis
        r = c.post("/api/jobs", data={"url": "https://example.com/watch?v=2",
                                      "options": json.dumps({"claude_refine": False})}, headers=H)
        job = c.get(f"/api/jobs/{r.json()['id']}").json()
        assert "refinement" not in job and len(seen) == 1
        assert c.post(f"/api/jobs/{job['id']}/refinement", json={"use": "original"}, headers=H).status_code == 409


def test_server_touch_up_failure_keeps_the_analysis(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from msm.server.app import ServerSettings, create_app

    from .test_server import H

    monkeypatch.setenv("MSM_CLAUDE_BACKEND", "login")
    settings = ServerSettings(data_dir=tmp_path / "d", inline_jobs=True, generator_factory=lambda o: Fake("??"),
                              analyze_fn=lambda s, o, p, work_dir=None: pop_result())
    with TestClient(create_app(settings)) as c:
        r = c.post("/api/jobs", data={"url": "https://example.com/watch?v=1"}, headers=H)
        job = c.get(f"/api/jobs/{r.json()['id']}").json()
        assert job["status"] == "done" and job["refinement"]["state"] == "failed"
        assert "読み取れません" in job["refinement"]["error"]


# ----------------------------------------------------------------------------- on the command line
def test_cli_touch_up(make_song, tmp_path, monkeypatch, capsys):
    import msm.arrange as arrange_pkg
    from msm.arrange import refine as refine_mod
    from msm.cli import main

    from .test_pipeline import SCENARIOS, song_to_midi

    midi = song_to_midi(make_song(**SCENARIOS["pop"]), tmp_path / "pop.mid")
    made = []

    def fake_make(backend, model, effort="high", max_tokens=0):
        made.append(backend)
        return Fake(reply(summary="キーを直しました", key="A minor", key_reason="Am で終わる"))

    monkeypatch.setattr(refine_mod, "make_generator", fake_make)
    monkeypatch.setattr(arrange_pkg, "login_status", lambda *a, **k: {"found": True, "logged_in": True,
                                                                       "method": "claude.ai"})
    out = tmp_path / "r.json"
    # off by default in the tests (MSM_CLAUDE_BACKEND=off): no touch-up
    assert main(["analyze", str(midi), "-o", str(out), "-q"]) == 0
    assert made == [] and "refinement" not in json.loads(out.read_text(encoding="utf-8"))
    assert main(["analyze", str(midi), "-o", str(out), "--claude-backend", "login"]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert made == ["login"] and d["key_name"] == "A minor" and d["refinement"]["summary"] == "キーを直しました"
    assert "Claude の手直し: 1 件を適用" in capsys.readouterr().err
    # --no-claude skips it; not signed in: skipped with a note, the analysis is still saved
    assert main(["analyze", str(midi), "-o", str(out), "-q", "--claude-backend", "login", "--no-claude"]) == 0
    assert made == ["login"]
    monkeypatch.setattr(arrange_pkg, "login_status", lambda *a, **k: {"found": True, "logged_in": False,
                                                                       "method": None})
    assert main(["analyze", str(midi), "-o", str(out), "--claude-backend", "login"]) == 0
    assert made == ["login"] and "ログインしていません" in capsys.readouterr().err
    assert "refinement" not in json.loads(out.read_text(encoding="utf-8"))
