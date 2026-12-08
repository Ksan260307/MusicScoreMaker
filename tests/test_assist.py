"""Claude in the score editor ("Claude に頼む": msm.arrange.assist and the /assist API).

Nothing here reaches Claude: a fake generator answers.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from msm.analysis.parts import PartConfig
from msm.arrange import ArrangeError, Generation
from msm.arrange.assist import (ASSIST_SCHEMA, AssistOptions, AssistRequest, build_assist_message, plan_changes,
                                propose_edits)
from msm.score import ScoreOptions, build_score
from msm.score.edit import apply_edits, editor_view
from msm.server.jobs import MAX_ASSISTS, JobManager

from .test_score_build import part, pop_result

EMPTY = {"part": "", "voice": 0, "bars": [], "bar": 0, "at": 0, "to_bar": 0, "value": "", "number": 0, "reason": ""}
ALL = {"v", "g", "d", "c"}


def change(kind: str, **kw) -> dict:
    return {**EMPTY, "kind": kind, **kw}


class Fake:
    model = "fake-model"

    def __init__(self, reply, stop: str = "end_turn"):
        self.reply, self.stop, self.calls = reply, stop, []

    def generate(self, system, messages, schema, progress=None):
        self.calls.append((system, messages, schema))
        text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply, ensure_ascii=False)
        return Generation(text=text, stop_reason=self.stop, usage={"input_tokens": 10, "output_tokens": 5})


@pytest.fixture(scope="module")
def score():
    parts = [part("v", "vocals", "voice", "staff"), part("g", "vocals", "guitar", "staff_tab"),
             part("d", "drums", "drums", "percussion"), part("c", "chords", "guitar", "chords")]
    return build_score(pop_result(), [PartConfig(**p.to_dict()) for p in parts], ScoreOptions(difficulty=4))


def bar_events(score, pid: str, voice: int, bar: int) -> list[tuple]:
    tpb = score.ticks_per_bar
    v = next(v for v in score.part(pid).voices if v.number == voice)
    return [(e.tick - (bar - 1) * tpb, e.dur, e.pitches) for e in v.events if (bar - 1) * tpb <= e.tick < bar * tpb]


def drum_bar(score, bar: int) -> dict[int, set[str]]:
    tpb = score.ticks_per_bar
    out: dict[int, set[str]] = {}
    for v in score.part("d").voices:
        for e in v.events:
            if (bar - 1) * tpb <= e.tick < bar * tpb:
                out.setdefault(e.tick - (bar - 1) * tpb, set()).update(e.drums)
    return out


# ----------------------------------------------------------------------------- what Claude reads
def test_the_score_as_text(score):
    msg, a, b, truncated = build_assist_message(score, AssistRequest("2 小節目を 1 オクターブ下げて"))
    assert (a, b, truncated) == (1, 4, False)
    assert "変更できる範囲: 1〜4 小節（曲全体）" in msg
    assert "\n3: 0:F 2:G7\n" in msg  # the chords, bar by bar
    assert "id: v\n" in msg and "\n1: 0:E4:0.5 0.5:F4:0.5 1:G4:0.5" in msg  # the melody as bar text
    assert "\n1: 0:kick+hihat+crash 0.5:hihat 1:snare+hihat" in msg  # drums: hands and feet on one line
    assert "コード譜: 音符はなく" in msg
    assert "# 指示\n2 小節目を 1 オクターブ下げて" in msg
    # one part and some bars: the other parts are there for reference, the bars beyond the window are not
    g = score.part("g").name
    msg, a, b, truncated = build_assist_message(score, AssistRequest("x", parts=["g"], from_bar=2, to_bar=4), max_bars=2)
    assert (a, b, truncated) == (2, 3, True)
    assert f"変更できるパート: {g}（g）\n" in msg and "id: v（参考: 変更しない）" in msg
    assert "\n2: " in msg and "\n3: " in msg and "\n1: " not in msg and "\n4: " not in msg


def test_schema_is_strict():
    item = ASSIST_SCHEMA["properties"]["changes"]["items"]
    assert item["additionalProperties"] is False and set(item["required"]) == set(item["properties"])
    bar = item["properties"]["bars"]["items"]
    assert bar["additionalProperties"] is False and set(bar["required"]) == set(bar["properties"])


# ----------------------------------------------------------------------------- Claude's changes -> edit operations
def test_rewriting_bars(score):
    data = {"changes": [
        change("rewrite", part="v", voice=1, bars=[{"bar": 2, "notes": "0:C5:1 1:D5:1 2:E5:2"}, {"bar": 3, "notes": "-"}]),
        change("rewrite", part="d", bars=[{"bar": 1, "notes": "0:kick 1:snare 2:kick 3:snare+crash"}]),
    ]}
    recs, ops = plan_changes(score, data, (1, 4), ALL)
    assert [r["applied"] for r in recs] == [True, True] and [r["note"] for r in recs] == ["", ""]
    assert ops == recs[0]["ops"] + recs[1]["ops"]
    assert recs[0]["label"].endswith("2〜3 小節を書き換え")
    out = apply_edits(score, ops)
    assert bar_events(out, "v", 1, 2) == [(0, 12, (72,)), (12, 12, (74,)), (24, 24, (76,))]
    assert bar_events(out, "v", 1, 3) == []
    assert bar_events(out, "v", 1, 4) == bar_events(score, "v", 1, 4)  # other bars stay
    assert drum_bar(out, 1) == {0: {"kick"}, 12: {"snare"}, 24: {"kick"}, 36: {"snare", "crash"}}
    assert drum_bar(out, 2) == drum_bar(score, 2)
    old_vel = [e.velocity for e in score.part("v").voices[0].events if 48 <= e.tick < 96]
    assert all(e.velocity == round(sum(old_vel) / len(old_vel)) for e in out.part("v").voices[0].events
               if 48 <= e.tick < 96)  # new notes are as loud as the ones they replace


def test_other_kinds_of_change(score):
    data = {"changes": [
        change("rewrite", part="g", voice=1, bars=[{"bar": 1, "notes": "0:C4+E4+G4:2 2:G3+B3+D4:2"}]),
        change("fret", part="g", bar=1, at=0, value="E4", number=2),
        change("transpose", part="g", bar=3, to_bar=4, number=-12),
        change("chord", bar=3, at=2, value="Dm7"),
        change("key", value="A minor"), change("tempo", number=96.5), change("title", value="手直し"),
    ]}
    recs, ops = plan_changes(score, data, (1, 4), ALL)
    assert all(r["applied"] for r in recs), recs
    out = apply_edits(score, ops)
    assert bar_events(out, "g", 1, 1) == [(0, 24, (60, 64, 67)), (24, 24, (55, 59, 62))]
    first = out.part("g").voices[0].events[0]
    assert first.frets[1] == (2, 5)  # E4 on the B string
    assert [e[2] for e in bar_events(out, "g", 1, 3)] == [tuple(p - 12 for p in e[2]) for e in bar_events(score, "g", 1, 3)]
    assert [120, 24, "Dm7"] in editor_view(out)["chords"]
    assert out.key.name == "A minor" and out.tempo == 96.5 and out.title == "手直し"
    assert [r["label"] for r in recs][2:] == [f"{score.part('g').name} 3〜4 小節を -12 半音移調",
                                             "3 小節目・3 拍目のコードを Dm7 に", "調を A minor に",
                                             "テンポを ♩=96.5 に", "タイトルを「手直し」に"]


def test_refused_changes_say_why(score):
    data = {"changes": [
        change("rewrite", part="v", voice=1, bars=[{"bar": 2, "notes": "0:C5:4"}, {"bar": 9, "notes": "0:C5:4"},
                                                    {"bar": 2, "notes": "0:D5:4"}]),
        change("rewrite", part="v", voice=1, bars=[{"bar": 3, "notes": "0:H5:4"}]),
        change("rewrite", part="c", bars=[{"bar": 1, "notes": "0:C4:4"}]),
        change("rewrite", part="g", voice=3, bars=[{"bar": 1, "notes": "0:C4:4"}]),
        change("rewrite", part="d", bars=[{"bar": 1, "notes": "0:cowbell"}]),
        change("rewrite", part="g", voice=1, bars=[{"bar": 1, "notes": "0:C1:4"}]),
        change("chord", bar=3, at=0, value="Hm"),
        change("chord", bar=2, at=4, value="C"),
        change("transpose", part="", bar=4, to_bar=3, number=2),
        change("fret", part="g", bar=1, at=0, value="E4", number=9),
        change("title", value=" "),
        change("dance"),
        change("rewrite", part="zz", bars=[{"bar": 1, "notes": "-"}]),
    ]}
    recs, ops = plan_changes(score, data, (1, 4), ALL)
    notes = [r["note"] for r in recs]
    assert [r["applied"] for r in recs] == [True] + [False] * 12
    assert ops == recs[0]["ops"]
    assert "9 小節目: 変更できる範囲（1〜4 小節）の外です" in notes[0] and "2 小節目: 2 回書かれています" in notes[0]
    assert notes[0].startswith("一部を適用できません")
    assert "H5" in notes[1] and "読めません" in notes[1]
    assert "コード譜" in notes[2]
    assert "声部 3 はありません" in notes[3]
    assert "cowbell" in notes[4]
    assert "弾けない高さ" in notes[5]
    assert "Hm" in notes[6] and "小節の外" in notes[7] and "逆" in notes[8]
    assert "弦は 1〜6" in notes[9] and "タイトルが空" in notes[10] and "不明な変更" in notes[11]
    assert "パート 'zz' がありません" in notes[12]
    # only the chosen parts and bars, and at most so many changes
    recs, _ = plan_changes(score, {"changes": [change("rewrite", part="g", voice=1, bars=[{"bar": 1, "notes": "-"}]),
                                               change("chord", bar=1, at=0, value="F")]}, (2, 4), {"v"})
    assert "含まれていません" in recs[0]["note"] and "範囲（2〜4 小節）の外" in recs[1]["note"]
    recs, ops = plan_changes(score, {"changes": [change("key", value="D"), change("key", value="E")]}, (1, 4), ALL,
                             max_changes=1)
    assert recs[0]["applied"] and recs[1]["note"] == "変更は 1 件までです" and len(ops) == 1


# ----------------------------------------------------------------------------- asking Claude
def test_propose_edits(score):
    gen = Fake({"summary": " 2 小節目を\n下げました ", "changes": [
        change("rewrite", part="v", voice=1, bars=[{"bar": 2, "notes": "0:F4:4"}], reason="高すぎる")]})
    out = propose_edits(score, AssistRequest("2 小節目を下げて", parts=["v"]), AssistOptions(effort="low"), generator=gen)
    d = out.to_dict()
    assert d["summary"] == "2 小節目を 下げました" and d["window"] == [1, 4] and d["truncated"] is False
    assert d["model"] == "fake-model" and d["usage"] == {"input_tokens": 10, "output_tokens": 5}
    assert d["changes"][0]["applied"] and d["changes"][0]["reason"] == "高すぎる" and d["ops"] == d["changes"][0]["ops"]
    system, messages, schema = gen.calls[0]
    assert schema is ASSIST_SCHEMA and "rewrite" in system
    assert "2 小節目を下げて" in messages[0]["content"][0]["text"]
    assert bar_events(apply_edits(score, d["ops"]), "v", 1, 2) == [(0, 48, (65,))]


@pytest.mark.parametrize("reply, stop, message", [("??", "end_turn", "読み取れません"), ("[]", "end_turn", "読み取れません"),
                                                  ("{}", "refusal", "応じません"), ("{", "max_tokens", "長すぎ")])
def test_unusable_answers(score, reply, stop, message):
    with pytest.raises(ArrangeError, match=message):
        propose_edits(score, AssistRequest("x"), generator=Fake(reply, stop))


@pytest.mark.parametrize("req, opts, message", [
    (AssistRequest(" \n "), None, "指示を入力"), (AssistRequest("x" * 1001), None, "1000 文字"),
    (AssistRequest("x", parts=["zz"]), None, "zz"), (AssistRequest("x", from_bar=3, to_bar=2), None, "逆"),
    (AssistRequest("x", to_bar=9), None, "1〜4"), (AssistRequest("x"), AssistOptions(effort="max"), "考える深さ"),
])
def test_requests_are_checked_before_claude_is_asked(score, req, opts, message):
    gen = Fake({"summary": "", "changes": []})
    with pytest.raises(ArrangeError, match=message):
        propose_edits(score, req, opts, generator=gen)
    assert gen.calls == []


# ----------------------------------------------------------------------------- the background task
def test_assist_task_runs_apart_and_can_be_cancelled(tmp_path):
    jobs = JobManager(tmp_path, inline=False)
    try:
        job = jobs.new_job("analysis", "x")
        started = threading.Event()

        def work(say):
            started.set()
            for _ in range(1000):
                say("Claude が考えています…")
                time.sleep(0.01)
            return {"too": "late"}

        task = jobs.run_assist(job, jobs.new_assist(job, "s1", 3), work)
        assert started.wait(5) and task.state == "running" and task.view()["base_ops"] == 3
        task.cancel_requested = True
        deadline = time.time() + 5
        while task.state == "running" and time.time() < deadline:
            time.sleep(0.02)
        assert task.state == "cancelled" and task.proposal is None
        # a new request cancels the one still running; only the newest few are kept
        first = jobs.new_assist(job, "s1", 0)
        jobs.new_assist(job, "s1", 0)
        assert first.cancel_requested
        for _ in range(MAX_ASSISTS + 2):
            jobs.new_assist(job, "s1", 0)
        assert len(job.assists) == MAX_ASSISTS
    finally:
        jobs.shutdown()


def test_assist_task_failures(tmp_path):
    jobs = JobManager(tmp_path, inline=True)
    job = jobs.new_job("analysis", "x")

    def fail(say):
        raise ArrangeError("だめでした")

    def crash(say):
        raise RuntimeError("boom")

    assert jobs.run_assist(job, jobs.new_assist(job, "s", 0), fail, (ArrangeError,)).view()["error"] == "だめでした"
    t = jobs.run_assist(job, jobs.new_assist(job, "s", 0), crash, (ArrangeError,))
    assert t.state == "failed" and "RuntimeError: boom" in t.error
    t = jobs.run_assist(job, jobs.new_assist(job, "s", 0), lambda say: {"ok": 1})
    assert t.state == "done" and t.proposal == {"ok": 1}


# ----------------------------------------------------------------------------- the web API
def test_server_assist(tmp_path):
    pytest.importorskip("fastapi")
    from .test_server import H, build, make_client

    replies: list = []
    gens: list = []
    with make_client(tmp_path, gens, replies=replies, analyze_fn=lambda s, o, p, work_dir=None: pop_result()) as c:
        assert c.get("/api/info").json()["claude"]["assist_max_bars"] == 64
        job = c.get(f"/api/jobs/{c.post('/api/jobs', data={'url': 'https://example.com/a'}, headers=H).json()['id']}").json()
        s = build(c, job).json()
        sid = s["id"]
        pid = next(p["id"] for p in s["editor"]["parts"] if not p["percussion"] and not p["chart"])
        url = f"/api/jobs/{job['id']}/scores/{sid}/assist"
        edits = [{"op": "set_meta", "title": "手直し中"}]
        body = {"instruction": "1 小節目を全音符の C5 に", "ops": edits, "parts": [pid], "to_bar": 2}
        assert c.post(url, json=body).status_code == 403  # state-changing: needs the header
        assert c.post(url, json={**body, "instruction": " "}, headers=H).status_code == 400
        assert c.post(url, json={**body, "from_bar": 0}, headers=H).status_code == 422
        assert c.post(url, json={**body, "parts": ["nope"]}, headers=H).status_code == 400
        assert c.post(url, json={**body, "ops": [{"op": "nope"}]}, headers=H).status_code == 400
        assert c.post(f"/api/jobs/{job['id']}/scores/nope/assist", json=body, headers=H).status_code == 404
        replies.append({"summary": "1 小節目を書き換えました", "changes": [
            change("rewrite", part=pid, voice=1, bars=[{"bar": 1, "notes": "0:C5:4"}], reason="指示どおり"),
            change("rewrite", part=pid, voice=1, bars=[{"bar": 3, "notes": "0:C5:4"}])]})
        r = c.post(url, json=body, headers=H)
        assert r.status_code == 200, r.text
        t = r.json()
        assert t["state"] == "done" and t["base_ops"] == 1 and t["score"] == sid
        p = t["proposal"]
        assert p["summary"] == "1 小節目を書き換えました" and p["window"] == [1, 2]
        assert p["changes"][0]["applied"] and not p["changes"][1]["applied"]
        opts, gen = gens[-1]
        assert opts.effort == "medium"
        sent = gen.calls[0]["messages"][0]["content"][0]["text"]
        assert "タイトル: 手直し中" in sent  # Claude sees the score as edited so far
        assert c.get(f"/api/jobs/{job['id']}/assists/{t['id']}").json() == t
        assert c.post(f"/api/jobs/{job['id']}/assists/{t['id']}/cancel", headers=H).json()["state"] == "done"
        assert c.get(f"/api/jobs/{job['id']}/assists/nope").status_code == 404
        # the editor applies the proposal through the usual edit list
        e = c.post(f"/api/jobs/{job['id']}/scores/{sid}/edit", json={"ops": edits + p["ops"]}, headers=H).json()
        events = next(x for x in e["editor"]["parts"] if x["id"] == pid)["voices"][0]["events"]
        assert [ev[:3] for ev in events if ev[0] < 48] == [[0, 48, [72]]] and e["title"] == "手直し中"
        # Claude's answer cannot be read: the task fails with the reason
        replies[:] = ["??"]
        t = c.post(url, json=body, headers=H).json()
        assert t["state"] == "failed" and "読み取れません" in t["error"]


def test_server_assist_without_claude(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from msm.server import ServerSettings, create_app

    from .test_server import H, build

    monkeypatch.setenv("MSM_CLAUDE_BACKEND", "off")
    settings = ServerSettings(data_dir=tmp_path / "d", inline_jobs=True,
                              analyze_fn=lambda s, o, p, work_dir=None: pop_result())
    with TestClient(create_app(settings)) as c:
        job = c.get(f"/api/jobs/{c.post('/api/jobs', data={'url': 'https://example.com/a'}, headers=H).json()['id']}").json()
        sid = build(c, job).json()["id"]
        r = c.post(f"/api/jobs/{job['id']}/scores/{sid}/assist", json={"instruction": "x"}, headers=H)
        assert r.status_code == 409 and "無効" in r.json()["detail"]
