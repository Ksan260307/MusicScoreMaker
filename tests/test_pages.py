"""CI/CD helpers: the GitHub Pages builder (scripts/build_pages.py), the wheel check and the workflow."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlparse
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    module_name = f"_msm_script_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # dataclasses look the module up while the class is created
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bp():
    return load_script("build_pages")


# ----------------------------------------------------------------------------- the site
@pytest.fixture(scope="module")
def built_site(bp, tmp_path_factory):
    """A site with one small demo, built over a stale earlier build, as GitHub Actions would."""
    out = tmp_path_factory.mktemp("site") / "_site"
    out.mkdir()
    (out / bp.MARKER).touch()
    (out / "stale.txt").write_text("old build", encoding="utf-8")
    demo = bp.Demo("tiny", "テスト曲", "ハ長調の短い合成音源", dict(tempo=120, chords=["C", "G", "Am", "F"], repeats=1,
                                                              seed=7), [
        bp.Variant("band", "おすすめ構成", "自動提案", bp.recommended),
        bp.Variant("guitar-1", "ギター 難易度 1", "やさしい譜面",
                   bp.suggested("melody", "guitar", "staff_tab", "ギター"), difficulty=1),
        bp.Variant("none", "対象なし", "解析結果に無い楽器", bp.suggested("melody", "no-such-instrument", "staff")),
        bp.Variant("solo", "ソロギター", "ソロギター", bp.suggested("melody", "guitar", "solo"), difficulty=2),
    ])
    mp = pytest.MonkeyPatch()
    mp.setenv("GITHUB_SHA", "0123456789abcdef")
    mp.setenv("GITHUB_ACTIONS", "true")
    try:
        manifest = bp.build_site(out, demos=[demo], repo_url="https://github.com/example/MusicScoreMaker")
    finally:
        mp.undo()
    return out, manifest


def test_site_files(built_site, bp):
    out, _ = built_site
    assert not (out / "stale.txt").exists()  # the old build is replaced, not merged
    for name in (bp.MARKER, ".nojekyll", "index.html", "assets/site.css", "assets/site.js", "assets/player.js",
                 "demos/manifest.json", "demos/tiny/band.musicxml", "demos/tiny/band.mid",
                 "demos/tiny/guitar-1.musicxml"):
        assert (out / name).is_file(), name
    # the Web UI's MIDI player, copied as it is
    assert (out / "assets" / "player.js").read_bytes() == (ROOT / "msm" / "server" / "static" / "player.js").read_bytes()
    assert len(list((out / "demos" / "tiny").glob("input.*"))) == 1
    assert not list((out / "demos" / "tiny").glob("none.*"))  # a variant without parts is skipped


def test_site_manifest(built_site):
    out, manifest = built_site
    assert json.loads((out / "demos" / "manifest.json").read_text(encoding="utf-8")) == manifest
    assert manifest["format"] == "msm-pages/1"
    assert manifest["commit"] == "0123456"
    assert manifest["built_on"] == "github-actions"
    assert manifest["repository"] == "https://github.com/example/MusicScoreMaker"
    (demo,) = manifest["demos"]
    assert demo["audio"].startswith("demos/tiny/input.")
    assert demo["analysis"]["source"] == {"type": "synth"}
    for key in ("key", "tempo", "time_signature", "measures", "duration", "chords", "tracks", "warnings"):
        assert key in demo["analysis"], key
    assert [v["id"] for v in demo["variants"]] == ["band", "guitar-1", "solo"]
    for v in demo["variants"]:
        assert (out / v["musicxml"]).is_file() and (out / v["midi"]).is_file()
        assert v["parts"] and all(p["name"] and p["notation_label"] for p in v["parts"])
        assert isinstance(v["warnings"], list) and len(v["warnings"]) == len(set(v["warnings"]))
    solo = demo["variants"][2]
    assert [(p["instrument"], p["notation"], p["difficulty"]) for p in solo["parts"]] == [("guitar", "solo", 2)]
    guitar = demo["variants"][1]
    assert [p["difficulty"] for p in guitar["parts"]] == [1]
    assert guitar["parts"][0]["instrument"] == "guitar"


def test_site_scores_are_musicxml(built_site):
    out, manifest = built_site
    for v in manifest["demos"][0]["variants"]:
        root = ElementTree.parse(out / v["musicxml"]).getroot()
        assert root.tag == "score-partwise"
        assert root.find("part") is not None
        assert (out / v["midi"]).read_bytes()[:4] == b"MThd"


def test_site_index(built_site, bp):
    out, _ = built_site
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "{{" not in html and "<!--OSMD-->" not in html
    for asset in ("site.css", "player.js", "site.js"):
        assert re.search(rf'"assets/{asset}\?v=[0-9a-f]{{12}}"', html), asset
    assert html.index('"assets/player.js') < html.index('"assets/site.js')  # site.js uses the player
    assert f'src="{bp.OSMD_URL}" integrity="{bp.OSMD_INTEGRITY}"' in html
    assert 'href="https://github.com/example/MusicScoreMaker"' in html
    assert "git clone https://github.com/example/MusicScoreMaker.git" in html
    from msm import __version__
    assert f"v{__version__}" in html


def test_index_without_repository(bp, tmp_path):
    out = tmp_path / "site"
    (out / "assets").mkdir(parents=True)
    for asset in ("site.css", "player.js", "site.js"):
        (out / "assets" / asset).write_text("/* */", encoding="utf-8")
    bp.render_index(out, None)
    html = (out / "index.html").read_text(encoding="utf-8")
    assert 'id="repo-link"' in html and 'href="#"' in html  # site.js removes the link
    assert "git clone &lt;リポジトリの URL&gt;.git" not in html
    assert "git clone &lt;リポジトリの URL&gt;\n" in html


def test_page_csp_allows_the_score_viewer(bp):
    html = (ROOT / "pages" / "index.html").read_text(encoding="utf-8")
    csp = re.search(r'http-equiv="Content-Security-Policy"\s+content="([^"]+)"', html).group(1)
    script_src = next(d for d in csp.split(";") if d.strip().startswith("script-src"))
    assert f"https://{urlparse(bp.OSMD_URL).netloc}" in script_src.split()
    assert "'unsafe-inline'" not in script_src


def test_refuses_to_replace_unknown_folders(bp, tmp_path):
    keep = tmp_path / "mine"
    keep.mkdir()
    (keep / "important.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(SystemExit):
        bp.build_site(keep, demos=[])
    assert (keep / "important.txt").read_text(encoding="utf-8") == "keep me"
    with pytest.raises(SystemExit):
        bp.build_site(ROOT, demos=[])  # the checkout itself


def test_unknown_demo_is_an_error(bp, tmp_path):
    with pytest.raises(SystemExit, match="unknown demo"):
        bp.build_site(tmp_path / "out", only=["nope"])
    assert not (tmp_path / "out").exists()


def test_demo_catalog(bp):
    ids = [d.id for d in bp.DEMOS]
    assert len(ids) == len(set(ids))
    for d in bp.DEMOS:
        assert re.fullmatch(r"[a-z0-9-]+", d.id)
        vids = [v.id for v in d.variants]
        assert vids and len(vids) == len(set(vids)), d.id
        assert all(re.fullmatch(r"[a-z0-9-]+", v) for v in vids)
        assert all(v.difficulty in (None, 1, 2, 3, 4, 5) for v in d.variants)
        bp.SongSpec(**d.spec)  # the spec is valid
    pop = next(d for d in bp.DEMOS if d.id == "pop")
    assert "solo-3" in [v.id for v in pop.variants]


# ----------------------------------------------------------------------------- the wheel check
def make_wheel(path: Path, names: list[str], entry_points: str | None = "[console_scripts]\nmsm = msm.cli:main\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            z.writestr(n, "")
        if entry_points is not None:
            z.writestr("music_score_maker-0.1.0.dist-info/entry_points.txt", entry_points)


def test_check_wheel(tmp_path):
    cw = load_script("check_wheel")
    good = tmp_path / "good"
    make_wheel(good / "music_score_maker-0.1.0-py3-none-any.whl", cw.REQUIRED)
    assert cw.check(good) == []
    assert cw.main([str(good)]) == 0

    bad = tmp_path / "bad"
    make_wheel(bad / "music_score_maker-0.1.0-py3-none-any.whl",
               [n for n in cw.REQUIRED if "static" not in n] + ["tests/test_x.py"], entry_points=None)
    problems = cw.check(bad)
    n_static = sum("static" in n for n in cw.REQUIRED)
    assert n_static >= 5  # page, app, style, MIDI player, score editor
    assert sum(p.startswith("missing: msm/server/static/") for p in problems) == n_static
    assert "should not be packaged: tests/test_x.py" in problems
    assert "console script 'msm' is not declared" in problems
    assert cw.main([str(bad)]) == 1

    assert cw.check(tmp_path / "empty") == [f"expected one wheel in {tmp_path / 'empty'}, found 0"]


# ----------------------------------------------------------------------------- the workflow
def test_workflow():
    yaml = pytest.importorskip("yaml")
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci-cd.yml").read_text(encoding="utf-8"))
    on = wf.get("on", wf.get(True))  # YAML 1.1 reads the key `on` as true
    assert set(on) == {"push", "pull_request", "workflow_dispatch"}
    assert wf["permissions"] == {"contents": "read"}  # write access only where a job needs it
    jobs = wf["jobs"]
    deploy = jobs["deploy"]
    assert set(deploy["needs"]) == set(jobs) - {"deploy"}  # nothing is deployed unless everything passed
    assert "refs/heads/main" in deploy["if"] and "pull_request" in deploy["if"]
    assert deploy["permissions"] == {"pages": "write", "id-token": "write"}
    assert deploy["environment"]["name"] == "github-pages"
    for name, job in jobs.items():
        assert job.get("timeout-minutes"), name
        assert "permissions" not in job or name == "deploy", name
        for step in job["steps"]:
            run = step.get("run", "")
            for script in re.findall(r"scripts/\w+\.py", run):
                assert (ROOT / script).is_file(), script
            assert "MSM_CLAUDE_LIVE" not in run and "ANTHROPIC_API_KEY" not in run  # never call the paid API
            if "uses" in step:
                assert re.fullmatch(r"actions/[\w-]+@v\d+", step["uses"]), step["uses"]
    assert "MSM_CLAUDE_LIVE" not in str(wf.get("env", {}))
