"""AI composition: the request, the plan, the music checks, the composer's stages, lyrics / rehearsal
marks / dynamics through the score, the server API and ``msm compose`` (a scripted stand-in for Claude;
no network, no Claude call)."""

from __future__ import annotations

import json
import re

import pytest

from msm.arrange import ArrangeError, Arrangement, Generation, arrangement_result, compile_arrangement
from msm.arrange.text import clean_lyric, fmt_pitched, parse_pitched
from msm.compose import (ComposeOptions, ComposeRequest, CompositionPlan, compose, composition_prompt, critique,
                         inspiration_of, recheck)
from msm.compose.critique import grade_of
from msm.compose.prompt import COMPOSE_SYSTEM
from msm.score import ScoreOptions, build_score, score_to_midi, to_musicxml
from msm.score.edit import apply_edits
from tests.compose_util import PLAN, ScriptedComposer, composition, flawed_draft

Q = 12  # ticks per quarter
BAR = 4 * Q


def opts(**kw) -> ComposeOptions:
    kw.setdefault("backend", "api")  # never used: every test passes a scripted generator
    return ComposeOptions(**kw)


def song_request(**kw) -> ComposeRequest:
    base = dict(theme="雨上がりの朝の歌", genre="jpop", ensemble="song_piano", instruments=["drums"], measures=16,
                lyrics_mode="write")
    base.update(kw)
    return ComposeRequest(**base)


def compiled_of(reply: dict, difficulty: int = 3):
    return compile_arrangement(Arrangement.from_dict(reply), difficulty=difficulty)


# ----------------------------------------------------------------------------- lyrics in bar text
def test_bar_text_lyrics_round_trip():
    bar = parse_pitched("0:E4:1:あ 1:G4:1:さ 2:A4:2:ひ:か", BAR)
    assert not bar.errors
    assert bar.lyrics == [(0, "あ"), (Q, "さ"), (2 * Q, "ひ:か")]  # a ":" in a syllable is kept
    assert clean_lyric(" ら　ら\x00 ") == "らら"
    assert len(clean_lyric("あ" * 100)) == 24


def test_fmt_pitched_writes_lyrics():
    from msm.analysis.quantize import QNote

    notes = [QNote(0, Q, 64), QNote(Q, Q, 67)]
    text = fmt_pitched(notes, 0, lyrics={0: "あ", Q: "さ"})
    assert text == "0:E4:1:あ 1:G4:1:さ"
    assert parse_pitched(text, BAR).lyrics == [(0, "あ"), (Q, "さ")]


# ----------------------------------------------------------------------------- request
def test_request_validation_and_defaults():
    ComposeRequest().validate()  # an empty request: Claude chooses everything
    with pytest.raises(ValueError, match="小節数"):
        ComposeRequest(measures=200).validate()
    with pytest.raises(ValueError, match="テンポ"):
        ComposeRequest(tempo=20).validate()
    with pytest.raises((ValueError, KeyError)):
        ComposeRequest(ensemble="kazoo_orchestra").validate()
    with pytest.raises((ValueError, KeyError)):
        ComposeRequest(instruments=["theremin"]).validate()
    with pytest.raises(ValueError):
        ComposeRequest(lyrics_mode="given", lyrics="  ").validate()


def test_added_instruments_join_the_ensemble():
    req = song_request(ensemble="song_piano", instruments=["drums"])
    assert req.instrument_ids() == ["voice", "piano", "drums"]
    assert req.ensemble_label == "歌＋ピアノ ＋ ドラムセット"
    assert "ピアノ（piano）" in composition_prompt(req)["user"]
    no_piano = dict(PLAN, parts=[p for p in PLAN["parts"] if p["instrument"] != "piano"])
    assert any("ピアノ" in p for p in CompositionPlan.from_dict(no_piano).problems(req))
    assert ComposeRequest(instruments=["flute", "piano"]).instrument_ids() == ["flute", "piano"]
    assert ComposeRequest(ensemble="band", instruments=["bass"]).instrument_ids() == ["voice", "guitar", "bass", "drums"]


def test_request_instruments_and_round_trip():
    req = song_request(ensemble="piano_solo", instruments=[], lyrics_mode="write", motif="0:C4:1 | 0:D4:2")
    assert req.sung and req.instrument_ids()[0] in ("piano", "voice")
    assert "voice" in req.instrument_ids()  # lyrics need a singer
    assert req.motif_bars() == ["0:C4:1", "0:D4:2"]
    back = ComposeRequest.from_dict(json.loads(json.dumps(req.to_dict())))
    assert back.to_dict() == req.to_dict()
    assert ComposeRequest.from_dict({"measures": "x", "tempo": "fast", "difficulty": None}).measures == 32  # lenient


# ----------------------------------------------------------------------------- plan
def test_plan_from_dict():
    plan = CompositionPlan.from_dict(PLAN)
    assert plan.title == "朝の光" and plan.measures == 16
    assert [s.name for s in plan.sections][:2] == ["イントロ", "Aメロ"]
    assert plan.starts()[:3] == [1, 3, 7]
    assert plan.sections[3].chord_bars() == ["F", "G", "Em Am", "Dm G"]
    assert not plan.problems() and not plan.problems(song_request())
    assert CompositionPlan.from_dict(plan.to_dict()).to_dict() == plan.to_dict()


def test_plan_problems_against_the_request():
    plan = CompositionPlan.from_dict(PLAN)
    probs = plan.problems(song_request(measures=32))
    assert any("32 小節" in p for p in probs)
    no_voice = dict(PLAN, parts=[p for p in PLAN["parts"] if p["instrument"] != "voice"], lyrics=[])
    probs = CompositionPlan.from_dict(no_voice).problems(song_request())
    assert any("歌のパート" in p or "voice" in p for p in probs)
    assert any("調は依頼どおり Am" in p for p in plan.problems(song_request(key="Am")))
    assert CompositionPlan.from_dict({"sections": []}).problems()


# ----------------------------------------------------------------------------- critique
def test_critique_of_the_finished_piece():
    plan = CompositionPlan.from_dict(PLAN)
    crit = critique(compiled_of(composition()), plan, song_request())
    assert crit.score >= 85 and crit.grade == grade_of(crit.score)
    assert crit.check("cadence").status == "good"
    assert crit.check("lyrics").status == "good"
    motif = crit.check("motif")
    assert motif.status == "good" and "小節 11" in motif.detail  # the motif comes back in the chorus
    assert crit.check("climax").status == "good"  # the highest note is in the chorus
    assert crit.check("score").status == "good"
    assert {c.id for c in crit.checks} >= {"harmony", "cadence", "range", "leaps", "rhythm", "motif", "climax",
                                           "bass", "form", "lyrics", "score"}


def test_critique_finds_the_drafts_flaws():
    plan = CompositionPlan.from_dict(PLAN)
    good = critique(compiled_of(composition()), plan, song_request())
    bad = critique(compiled_of(flawed_draft()), plan, song_request())
    assert bad.score < good.score
    assert bad.check("cadence").status == "warn"  # ends on G with the melody on D
    assert any("終" in f or "主和音" in f for f in bad.findings())
    back = type(bad).from_dict(json.loads(json.dumps(bad.to_dict())))
    assert back.to_dict() == bad.to_dict()


def test_critique_of_lyrics_and_a_crowded_line():
    reply = composition()
    voice = reply["parts"][0]
    voice["bars"] = [{"bars": "3", "notes": "0:E4:1:あさのひかりが 1:G4:1 2:A4:1 3:G4:1", "lower": ""}]
    crit = critique(compiled_of(reply), CompositionPlan.from_dict(PLAN), song_request())
    assert crit.check("lyrics").status == "warn"


def test_game_music_may_loop():
    plan = CompositionPlan.from_dict(PLAN)
    crit = critique(compiled_of(flawed_draft()), plan, song_request(genre="game"))
    assert crit.check("cadence").status != "warn"


# ----------------------------------------------------------------------------- composer
def test_compose_plan_write_check_revise():
    gen = ScriptedComposer()
    stages, said = [], []
    out = compose(song_request(), opts(), generator=gen, progress=said.append, stage=stages.append)
    assert stages == ["plan", "write", "check", "revise", "check", "done"]
    assert len(gen.calls) == 3 == out.calls
    plan_call, draft_call, revise_call = gen.calls
    assert plan_call["system"] == COMPOSE_SYSTEM
    assert "雨上がりの朝の歌" in json.dumps(plan_call["messages"], ensure_ascii=False)
    assert "motif" in plan_call["schema"]["properties"]
    assert "sections" in draft_call["schema"]["properties"]
    revise_text = revise_call["messages"][-1]["content"]
    assert "終わり方" in revise_text or "終止" in revise_text  # the checks went back to Claude
    assert [h["stage"] for h in out.history] == ["draft", "revision"]
    assert out.chosen == 1 and out.history[1]["score"] > out.history[0]["score"]
    assert out.critique.score == out.history[1]["score"]
    assert out.usage == {"input_tokens": 3600, "output_tokens": 2400}
    meta = out.arrangement.meta
    assert meta["kind"] == "composition" and meta["model"] == "fake-claude (composer)"
    comp = meta["composition"]
    assert comp["format"] == "msm-composition/1" and comp["plan"]["title"] == "朝の光"
    assert comp["request"]["theme"] == "雨上がりの朝の歌" and comp["notes"]
    assert out.result.source["type"] == "composition"
    assert [s["name"] for s in out.result.sections] == ["イントロ", "Aメロ", "Bメロ", "サビ", "アウトロ"]


def test_compose_keeps_the_better_version():
    gen = ScriptedComposer([PLAN, composition(), flawed_draft()])  # the "revision" is worse
    out = compose(song_request(), opts(revisions=1), generator=gen)
    assert len(out.history) == 2 and out.chosen == 0  # the draft (range note) was revised, and kept
    assert out.critique.check("cadence").status == "good"


def test_compose_without_revision():
    gen = ScriptedComposer([PLAN, flawed_draft()])
    out = compose(song_request(), opts(revisions=0), generator=gen)
    assert len(gen.calls) == 2 and len(out.history) == 1 and out.chosen == 0


def test_plan_is_repaired_once():
    short = dict(PLAN, sections=PLAN["sections"][:2])  # 6 bars for a 16-bar request
    gen = ScriptedComposer([short, PLAN, composition(), composition()])
    out = compose(song_request(), opts(), generator=gen)
    assert "16 小節" in gen.calls[1]["messages"][-1]["content"]
    assert out.plan.measures == 16


def test_unreadable_score_gets_a_repair_round():
    gen = ScriptedComposer([PLAN, "{not json", composition(), composition()])
    out = compose(song_request(), opts(), generator=gen)
    assert "JSON" in gen.calls[2]["messages"][-1]["content"]
    assert out.critique.score >= 85


def test_compose_errors():
    refusal = Generation(text="", stop_reason="refusal", usage={}, refusal="理由")
    with pytest.raises(ArrangeError, match="応じませんでした"):
        compose(song_request(), opts(), generator=ScriptedComposer([refusal]))
    cut = Generation(text='{"title": "', stop_reason="max_tokens", usage={})
    with pytest.raises(ArrangeError, match="構想が長すぎ"):
        compose(song_request(), opts(), generator=ScriptedComposer([cut]))
    with pytest.raises(ArrangeError, match="構想"):
        compose(song_request(), opts(), generator=ScriptedComposer(["nope", "still nope"]))
    with pytest.raises(ArrangeError, match="楽譜にできませんでした"):
        compose(song_request(), opts(max_repairs=0), generator=ScriptedComposer([PLAN, "{}"]))
    with pytest.raises(ArrangeError, match="小節数"):
        compose(ComposeRequest(measures=1), opts(), generator=ScriptedComposer())
    with pytest.raises(ArrangeError, match="無効"):  # the tests run with MSM_CLAUDE_BACKEND=off
        compose(song_request(), ComposeOptions())


def test_variation_reuses_the_plan():
    first = compose(song_request(), opts(), generator=ScriptedComposer())
    gen = ScriptedComposer([composition(), composition()])
    stages = []
    out = compose(song_request(), opts(), generator=gen, stage=stages.append, plan=first.plan)
    assert stages[0] == "write" and "plan" not in stages
    msgs = gen.calls[0]["messages"]
    assert msgs[1]["role"] == "assistant" and json.loads(msgs[1]["content"])["title"] == "朝の光"
    assert "別の案" in msgs[-1]["content"]
    assert out.plan.title == "朝の光"


def test_prompt_preview_makes_no_call():
    p = composition_prompt(song_request(key="Am", tempo=90, motif="0:A4:2 2:C5:2"))
    assert p["system"] == COMPOSE_SYSTEM
    assert "雨上がりの朝の歌" in p["user"] and "Am" in p["user"] and "0:A4:2" in p["user"]
    assert "作詞" in p["user"] and "1 小節に 3〜6 モーラ" in p["user"]


def test_inspiration_has_no_notes_or_lyrics():
    arr = Arrangement.from_dict(composition())
    res, _ = arrangement_result(arr, compile_arrangement(arr), {"type": "composition", "title": "x"})
    insp = inspiration_of(res, title="参考曲")
    assert insp["title"] == "参考曲" and len(insp["facts"]) >= 4
    text = " ".join(insp["facts"])
    assert not re.search(r"\b[A-G][#b]?[0-9]\b", text)  # no note names with octaves
    for row in ("あさのひかり", "まどをてらす", "あたらしいみち"):  # no lyrics
        assert row not in text
    req = song_request()
    req.inspiration = insp
    assert "参考にする曲の雰囲気" in composition_prompt(req)["user"]


# ----------------------------------------------------------------------------- through the score
@pytest.fixture(scope="module")
def composed():
    return compose(song_request(), opts(), generator=ScriptedComposer())


def test_lyrics_marks_and_dynamics_in_musicxml(composed):
    score = build_score(composed.result, composed.parts, ScoreOptions(title="朝の光", composer="Claude"))
    voice = next(p for p in score.parts if p.instrument.id == "voice")
    assert len(voice.lyrics) == 39
    assert [s.name for s in score.sections] == ["イントロ", "Aメロ", "Bメロ", "サビ", "アウトロ"]
    xml = to_musicxml(score)
    assert xml.count("<lyric ") == 39 and "<text>あ</text>" in xml
    assert xml.count("<rehearsal") == 5 and ">サビ</rehearsal>" in xml
    for mark in ("mp", "mf", "f", "p"):
        assert re.search(rf"<dynamics[^>]*>\s*<{mark} ?/>", xml), mark
    assert "<syllabic>" in xml


def test_dynamics_shape_velocity(composed):
    voice = next(t for t in composed.result.tracks if t.lyrics)
    spb = 2.5  # seconds per bar at 96 BPM in 4/4
    quiet = [n.velocity for n in voice.notes if 2 * spb <= n.start < 6 * spb]  # Aメロ (mp)
    loud = [n.velocity for n in voice.notes if 10 * spb <= n.start < 14 * spb]  # サビ (f)
    assert quiet and loud
    assert sum(loud) / len(loud) > sum(quiet) / len(quiet) + 15


def test_lyrics_and_markers_in_midi(composed, tmp_path):
    import mido

    score = build_score(composed.result, composed.parts, ScoreOptions(title="朝の光"))
    path = score_to_midi(score, tmp_path / "asa.mid")
    mid = mido.MidiFile(path, charset="utf-8")
    metas = [m for track in mid.tracks for m in track if m.is_meta]
    assert [m.text for m in metas if m.type == "marker"] == ["イントロ", "Aメロ", "Bメロ", "サビ", "アウトロ"]
    assert sum(1 for m in metas if m.type == "lyrics") == 39


def test_a_lyric_moves_with_its_note(composed):
    score = build_score(composed.result, composed.parts, ScoreOptions())
    voice = next(p for p in score.parts if p.instrument.id == "voice")
    tick = min(voice.lyrics)
    syl = voice.lyrics[tick]
    ev = next(e for e in voice.voices[0].events if e.tick == tick)
    edited = apply_edits(score, [{"op": "update_note", "part": voice.id, "tick": tick, "pitch": ev.pitches[0],
                                  "to_tick": tick + Q // 2}])
    moved = edited.part(voice.id)
    assert moved.lyrics.get(tick + Q // 2) == syl and tick not in moved.lyrics


def test_sung_lyrics(composed):
    from msm.compose import sung_lyrics

    assert sung_lyrics(composed.result) == [("Aメロ", "あさのひかりがまどをてらす"), ("Bメロ", "きのうのあめはもうやんだ"),
                                            ("サビ", "あるきだそうあたらしいみちを")]
    reply = composition()
    reply["parts"][0]["bars"] = [{"bars": "3", "notes": "0:E4:1:hel- 1:G4:1:lo 2:A4:1:my 3:G4:1:dear", "lower": ""},
                                 {"bars": "4", "notes": "0:E4:1:a 1:G4:1:new 2.5:A4:1:day", "lower": ""}]
    arr = Arrangement.from_dict(reply)
    res, _ = arrangement_result(arr, compile_arrangement(arr), None)
    assert sung_lyrics(res) == [("Aメロ", "hello my dear a new day")]  # a joined word, a phrase after the rest
    res.tracks[0].lyrics.clear()
    assert sung_lyrics(res) == []


def test_saved_composition_round_trip(composed, tmp_path):
    path = composed.arrangement.save(tmp_path / "asa.arrangement.json")
    arr = Arrangement.load(path)
    compiled, crit, plan, req = recheck(arr)
    assert compiled.usable and plan.title == "朝の光" and req.theme == "雨上がりの朝の歌"
    assert crit.score == composed.critique.score
    assert [s for s in arr.sections] and arr.sections[3].name == "サビ"
    track = next(t for t in arrangement_result(arr, compiled, None)[0].tracks if t.lyrics)
    assert len(track.lyrics) == 39


# ----------------------------------------------------------------------------- server
pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from msm.server import ServerSettings, create_app  # noqa: E402
from tests.test_pipeline import SCENARIOS, song_to_midi  # noqa: E402

H = {"X-MSM-Client": "1"}


@pytest.fixture
def server(tmp_path):
    made = []

    def factory(o):
        gen = ScriptedComposer()
        made.append((o, gen))
        return gen

    settings = ServerSettings(data_dir=tmp_path / "data", inline_jobs=True, generator_factory=factory,
                              claude_refine=False, claude_review=False)
    with TestClient(create_app(settings)) as c:
        c.made = made
        yield c


def start(c, **body):
    body.setdefault("theme", "雨上がりの朝の歌")
    body.setdefault("ensemble", "song_piano")
    body.setdefault("instruments", ["drums"])
    body.setdefault("measures", 16)
    body.setdefault("lyrics_mode", "write")
    r = c.post("/api/compose", json=body, headers=H)
    assert r.status_code == 200, r.text
    return c.get(f"/api/jobs/{r.json()['id']}").json()


def test_info_lists_compose_choices(server):
    info = server.get("/api/info").json()["compose"]
    assert {"id": "jpop", "label": "J-POP"}.items() <= info["genres"][0].items()
    assert any(e["id"] == "song_piano" and "voice" in e["instruments"] for e in info["ensembles"])
    assert info["measures"]["default"] == 32 and info["max_revisions"] == 3
    assert "write" in info["lyrics_modes"]


def test_compose_prompt_endpoint_makes_no_call(server):
    r = server.post("/api/compose/prompt", json={"theme": "夏の終わり", "genre": "bossa"}, headers=H)
    assert r.status_code == 200 and "夏の終わり" in r.json()["user"]
    assert server.made == []


def test_compose_job(server):
    job = start(server)
    assert job["status"] == "done" and job["kind"] == "composition", job
    assert job["title"] == "朝の光" and job["stage"] == "done"
    opts_used, gen = server.made[0]
    assert isinstance(opts_used, ComposeOptions) and len(gen.calls) == 3
    comp = job["composition"]
    assert comp["plan"]["title"] == "朝の光" and comp["critique"]["score"] >= 85
    assert [h["stage"] for h in comp["history"]] == ["draft", "revision"] and comp["chosen"] == 1
    assert comp["request"]["ensemble_label"] == "歌＋ピアノ ＋ ドラムセット"
    assert comp["request"]["instrument_ids"] == ["voice", "piano", "drums"]
    assert comp["revisions"] == 1 and comp["sung_lyrics"][0] == {"section": "Aメロ", "text": "あさのひかりがまどをてらす"}
    assert [s["name"] for s in comp["sections"]] == ["イントロ", "Aメロ", "Bメロ", "サビ", "アウトロ"]
    assert comp["seconds_per_bar"] == pytest.approx(2.5)
    r = server.post(f"/api/jobs/{job['id']}/scores", json={"parts": [p for p in job["parts"] if p["enabled"]]},
                    headers=H)
    assert r.status_code == 200, r.text
    assert "<lyric " in r.json()["musicxml"] and "<rehearsal" in r.json()["musicxml"]


def test_compose_variation(server):
    first = start(server)
    r = server.post("/api/compose", json={"plan_from": first["id"]}, headers=H)
    assert r.status_code == 200, r.text
    job = server.get(f"/api/jobs/{r.json()['id']}").json()
    assert job["status"] == "done" and job["parent"] == first["id"]
    gen = server.made[-1][1]
    assert "別の案" in gen.calls[0]["messages"][-1]["content"]
    assert job["composition"]["request"]["theme"] == "雨上がりの朝の歌"


def test_compose_in_the_mood_of_an_analysis(server, make_song, tmp_path):
    midi = song_to_midi(make_song(**SCENARIOS["pop"]), tmp_path / "pop.mid")
    r = server.post("/api/jobs", files={"file": ("ref.mid", midi.read_bytes(), "application/octet-stream")},
                    headers=H)
    analysed = server.get(f"/api/jobs/{r.json()['id']}").json()
    assert analysed["status"] == "done", analysed
    job = start(server, inspired_by=analysed["id"])
    assert job["status"] == "done" and job["parent"] == analysed["id"]
    sent = json.dumps(server.made[-1][1].calls[0]["messages"], ensure_ascii=False)
    assert "参考にする曲の雰囲気" in sent
    assert job["composition"]["inspiration"] == "ref" and job["composition"]["inspiration_facts"]
    # a composition cannot be used as a mood reference, an analysis has no plan for a variation
    r = server.post("/api/compose", json={"inspired_by": job["id"]}, headers=H)
    assert r.status_code == 400 and "解析" in r.json()["detail"]
    r = server.post("/api/compose", json={"plan_from": analysed["id"]}, headers=H)
    assert r.status_code == 400 and "構想" in r.json()["detail"]


@pytest.mark.parametrize("body, needle", [
    ({"measures": 200}, "小節数"),
    ({"tempo": 400}, "テンポ"),
    ({"ensemble": "nope"}, "編成"),
    ({"lyrics_mode": "given", "lyrics": ""}, "歌詞"),
    ({"revisions": 9}, "推敲"),
    ({"effort": "huge"}, "effort"),
])
def test_compose_validation(server, body, needle):
    r = server.post("/api/compose", json=body, headers=H)
    assert r.status_code == 400 and needle in r.json()["detail"], r.text
    assert server.made == []


def test_reopen_a_saved_composition(server):
    job = start(server)
    data = server.get(f"/api/jobs/{job['id']}/arrangement.json").content
    r = server.post("/api/jobs", files={"file": ("asa.arrangement.json", data, "application/json")}, headers=H)
    assert r.status_code == 200, r.text
    again = server.get(f"/api/jobs/{r.json()['id']}").json()
    assert again["kind"] == "composition" and again["composition"]["critique"]["score"] >= 85


def test_compose_failure_is_reported(tmp_path):
    settings = ServerSettings(data_dir=tmp_path / "data", inline_jobs=True,
                              generator_factory=lambda o: ScriptedComposer(["not json", "nor this"]))
    with TestClient(create_app(settings)) as c:
        r = c.post("/api/compose", json={"theme": "x"}, headers=H)
        job = c.get(f"/api/jobs/{r.json()['id']}").json()
    assert job["status"] == "error" and "構想" in job["error"]


def test_compose_script_is_served(server):
    page = server.get("/").text
    assert page.index("/static/app.js") < page.index("/static/compose.js")
    js = server.get("/static/compose.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert "function setupCompose" in js.text and "function renderCompositionInfo" in js.text


# ----------------------------------------------------------------------------- CLI
def run_cli(monkeypatch, *argv, replies=None):
    import msm.compose.composer as composer
    from msm.cli import main

    gens = []

    def fake(*_a, **_k):
        gens.append(ScriptedComposer(replies))
        return gens[-1]

    monkeypatch.setattr(composer, "make_generator", fake)
    return main(list(argv)), gens


def test_cli_list_and_prompt(capsys):
    from msm.cli import main

    assert main(["compose", "--list"]) == 0
    out = capsys.readouterr().out
    assert "jpop" in out and "song_piano" in out
    assert main(["compose", "夏の終わり", "--genre", "bossa", "--write-lyrics", "--show-prompt"]) == 0
    out = capsys.readouterr().out
    assert "===== system =====" in out and "夏の終わり" in out and "作詞" in out


def test_cli_says_when_no_revision_was_needed(capsys):
    from msm.cli import _print_critique

    crit = critique(compiled_of(composition()), CompositionPlan.from_dict(PLAN), song_request())
    _print_critique(crit, [{"stage": "draft", "score": crit.score}], 0, 1)
    assert "推敲はしませんでした" in capsys.readouterr().out
    _print_critique(crit, [{"stage": "draft", "score": crit.score}], 0, 0)  # none asked for
    assert "推敲" not in capsys.readouterr().out


def test_cli_errors(tmp_path, capsys):
    from msm.cli import main

    assert main(["compose", "x", "-o", str(tmp_path / "x.musicxml")]) == 2
    assert "無効" in capsys.readouterr().err  # MSM_CLAUDE_BACKEND=off in the tests
    assert main(["compose", "--measures", "200"]) == 2
    assert "小節数" in capsys.readouterr().err
    assert main(["compose", "--lyrics", str(tmp_path / "missing.txt")]) == 2
    assert "歌詞ファイル" in capsys.readouterr().err
    other = tmp_path / "other.arrangement.json"
    other.write_text(json.dumps(composition()), encoding="utf-8")
    assert main(["compose", str(other)]) == 2
    assert "作曲 JSON ではありません" in capsys.readouterr().err


def test_cli_compose_rerender_and_variation(monkeypatch, tmp_path, capsys):
    lyrics = tmp_path / "words.txt"
    lyrics.write_text("あさのひかりが まどをてらす\n\nあるきだそう あたらしいみちを\n", encoding="utf-8")
    out = tmp_path / "asa.musicxml"
    code, gens = run_cli(monkeypatch, "compose", "雨上がりの朝", "--ensemble", "song_piano", "--instrument", "drums",
                         "--lyrics", str(lyrics), "--measures", "16", "-o", str(out), "--midi",
                         str(tmp_path / "asa.mid"), "-q")
    assert code == 0, capsys.readouterr().err
    printed = capsys.readouterr().out
    assert "点検: " in printed and "初稿" in printed and "（採用）" in printed and "構成: イントロ" in printed
    assert "[Aメロ] あさのひかりがまどをてらす" in printed  # the lyrics as sung under the notes
    assert "あるきだそう" in json.dumps(gens[0].calls[0]["messages"], ensure_ascii=False)
    saved = tmp_path / "asa.arrangement.json"
    assert out.is_file() and (tmp_path / "asa.mid").is_file() and saved.is_file()
    assert "<lyric " in out.read_text(encoding="utf-8")

    # a saved composition renders again without Claude
    again = tmp_path / "again.musicxml"
    from msm.cli import main

    assert main(["compose", str(saved), "-o", str(again), "--difficulty", "2"]) == 0
    assert again.is_file() and "点検: " in capsys.readouterr().out

    # a new take on the same plan
    code, gens = run_cli(monkeypatch, "compose", "--variation", str(saved), "-o", str(tmp_path / "v.musicxml"), "-q",
                         replies=[composition(), composition()])
    assert code == 0 and (tmp_path / "v.musicxml").is_file()
    assert "別の案" in gens[0].calls[0]["messages"][-1]["content"]


def test_cli_default_name_is_the_title(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    code, _ = run_cli(monkeypatch, "compose", "朝", "--measures", "16", "--ensemble", "song_piano",
                      "--instrument", "drums", "--write-lyrics", "-q")
    assert code == 0, capsys.readouterr().err
    assert (tmp_path / "朝の光.musicxml").is_file() and (tmp_path / "朝の光.arrangement.json").is_file()


def test_cli_inspired_by(monkeypatch, make_song, tmp_path, capsys):
    from msm.analysis.pipeline import analyze

    midi = song_to_midi(make_song(**SCENARIOS["pop"]), tmp_path / "pop.mid")
    ref = analyze(str(midi)).save(tmp_path / "pop.analysis.json")
    code, gens = run_cli(monkeypatch, "compose", "--inspired-by", str(ref), "--measures", "16", "--ensemble",
                         "song_piano", "--instrument", "drums", "--write-lyrics", "-o",
                         str(tmp_path / "m.musicxml"), "-q")
    assert code == 0, capsys.readouterr().err
    sent = json.dumps(gens[0].calls[0]["messages"], ensure_ascii=False)
    assert "参考にする曲の雰囲気" in sent and "- テンポ: 約" in sent  # style facts, not the notes

