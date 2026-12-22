"""Command line interface (python -m msm analyze ...)."""

from __future__ import annotations

import json

import pytest

from msm import __version__
from msm.analysis.pipeline import RESULT_FORMAT
from msm.audio.io import Audio, save_audio
from msm.cli import main
from tests.test_pipeline import SCENARIOS, song_to_midi


@pytest.fixture
def pop_midi(make_song, tmp_path):
    return song_to_midi(make_song(**SCENARIOS["pop"]), tmp_path / "pop.mid")


def test_analyze_midi(pop_midi, tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["analyze", str(pop_midi), "-o", str(out), "-q"]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["format"] == RESULT_FORMAT and d["key_name"] == "C major"
    text = capsys.readouterr().out
    assert "ハ長調" in text and "C | Am | F | G" in text and "保存しました" in text


def test_default_output_name(pop_midi, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["analyze", str(pop_midi), "-q"]) == 0
    assert (tmp_path / "pop.analysis.json").exists()


def test_progress_on_stderr(pop_midi, tmp_path, capsys):
    assert main(["analyze", str(pop_midi), "-o", str(tmp_path / "r.json")]) == 0
    err = capsys.readouterr().err
    assert "[100%] 完了" in err


def test_options_passed(make_song, tmp_path):
    song = make_song(**SCENARIOS["minor_nodrums"])
    wav = save_audio(tmp_path / "s.wav", Audio(song.mix, song.sr))
    out = tmp_path / "r.json"
    rc = main(["analyze", str(wav), "-o", str(out), "-q", "--separation", "none", "--key", "C",
               "--time-signature", "2/4", "--offset", "1", "--duration", "8", "--no-drums"])
    assert rc == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["key_name"] == "C major" and d["time_signature"] == "2/4"
    assert d["options"]["separation"] == "none" and d["options"]["drums"] is False
    assert d["duration"] == pytest.approx(8.0, abs=0.02)


def test_missing_file(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "none.wav"), "-q"]) == 2
    assert "エラー" in capsys.readouterr().err


def test_invalid_key(pop_midi, capsys):
    assert main(["analyze", str(pop_midi), "-q", "--key", "H"]) == 2
    assert "調の指定" in capsys.readouterr().err


def test_corrupt_midi(tmp_path, capsys):
    p = tmp_path / "bad.mid"
    p.write_bytes(b"MThd not really")
    assert main(["analyze", str(p), "-q"]) == 2
    assert "エラー" in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and __version__ in capsys.readouterr().out


def test_bad_choice():
    with pytest.raises(SystemExit) as e:
        main(["analyze", "x.wav", "--separation", "spleeter"])
    assert e.value.code == 2


# ----------------------------------------------------------------------------- msm score
@pytest.fixture
def pop_analysis(pop_midi, tmp_path):
    out = tmp_path / "pop.analysis.json"
    assert main(["analyze", str(pop_midi), "-o", str(out), "-q"]) == 0
    return out


def test_score_from_analysis_json(pop_analysis, tmp_path, capsys):
    from msm.score.verify import verify_musicxml

    out = tmp_path / "pop.musicxml"
    assert main(["score", str(pop_analysis), "-o", str(out), "--title", "ポップ"]) == 0
    rep = verify_musicxml(out.read_bytes())
    assert rep.errors == [] and len(rep.parts) >= 3
    text = capsys.readouterr().out
    assert "保存しました" in text and "ポップ" in text


def test_score_default_name_and_midi(pop_analysis, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["score", str(pop_analysis), "--midi", "pop.mid", "-q"]) == 0
    assert (tmp_path / "pop.musicxml").exists() and (tmp_path / "pop.mid").exists()


def test_score_directly_from_midi(pop_midi, tmp_path):
    out = tmp_path / "x.mxl"
    assert main(["score", str(pop_midi), "-o", str(out), "-q", "--save-analysis", str(tmp_path / "a.json")]) == 0
    assert out.read_bytes()[:2] == b"PK" and (tmp_path / "a.json").exists()


def test_score_list_parts(pop_analysis, capsys):
    assert main(["score", str(pop_analysis), "--list-parts"]) == 0
    text = capsys.readouterr().out
    assert "パートの提案" in text and "p1" in text and "*" in text


def test_score_part_selection_and_specs(pop_analysis, tmp_path, capsys):
    out = tmp_path / "s.json"
    assert main(["score", str(pop_analysis), "-o", str(out), "--parts", "p1",
                 "--part", "source=chords,instrument=ukulele",
                 "--part", "source=Melody,instrument=guitar,notation=tab,difficulty=2,capo=2",
                 "--difficulty", "4", "--transpose", "-2", "--chord-symbols", "all"]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["format"] == "msm-score/1" and len(d["parts"]) == 3
    assert d["parts"][1]["notation"] == "chords" and d["parts"][2]["capo"] == 2
    assert all(p["stats"]["difficulty"] == 4 for p in d["parts"])  # --difficulty overrides
    assert d["key"]["tonic"] == 10


@pytest.mark.parametrize("args,msg", [
    (["--parts", "p999"], "存在しない ID"),
    (["--part", "source=Melody"], "source と instrument"),
    (["--part", "source=Melody,instrument=banjo"], "unknown instrument"),
    (["--part", "source=Melody,instrument=guitar,capo=x"], "数値"),
    (["--part", "source=Melody,instrument=guitar,color=red"], "未知の項目"),
    (["--part", "source=nope,instrument=guitar"], "存在しないパート"),
    (["--part", "source=Melody,instrument=voice,notation=tab"], "記譜法"),
    (["--parts", "none"], "パートがありません"),
])
def test_score_errors(pop_analysis, tmp_path, capsys, args, msg):
    assert main(["score", str(pop_analysis), "-o", str(tmp_path / "e.musicxml")] + args) == 2
    assert msg in capsys.readouterr().err


def test_score_with_edits(pop_analysis, tmp_path, capsys):
    base = tmp_path / "base.json"
    assert main(["score", str(pop_analysis), "-o", str(base), "--parts", "p1"]) == 0
    first = json.loads(base.read_text(encoding="utf-8"))["parts"][0]["voices"][0]["events"][0]
    ops = [{"op": "update_note", "part": "p1", "tick": first["tick"], "pitch": first["pitches"][0],
            "to_pitch": first["pitches"][0] + 2}, {"op": "set_meta", "title": "編集済み"}]
    edits = tmp_path / "edits.json"
    edits.write_text(json.dumps(ops), encoding="utf-8")
    out = tmp_path / "edited.json"
    assert main(["score", str(pop_analysis), "-o", str(out), "--parts", "p1", "--edits", str(edits)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["title"] == "編集済み" and d["edits"] == ops
    assert d["parts"][0]["voices"][0]["events"][0]["pitches"] == [first["pitches"][0] + 2]
    assert "手動の編集 2 件" in capsys.readouterr().out
    # a score JSON saved with its edits works too (re-apply after changing nothing else)
    again = tmp_path / "again.musicxml"
    assert main(["score", str(pop_analysis), "-o", str(again), "--parts", "p1", "--edits", str(out)]) == 0
    assert "編集済み" in again.read_text(encoding="utf-8")
    edits.write_text(json.dumps([{"op": "set_chord", "tick": 0, "symbol": "Hm"}]), encoding="utf-8")
    assert main(["score", str(pop_analysis), "-o", str(out), "--parts", "p1", "--edits", str(edits)]) == 2
    assert "1 番目の編集" in capsys.readouterr().err
    assert main(["score", str(pop_analysis), "-o", str(out), "--edits", str(tmp_path / "missing.json")]) == 2
    assert "編集ファイルを読み込めません" in capsys.readouterr().err


def test_score_bad_json(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    assert main(["score", str(bad)]) == 2
    assert "読み込めません" in capsys.readouterr().err
