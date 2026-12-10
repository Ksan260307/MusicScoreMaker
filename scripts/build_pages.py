"""Build the GitHub Pages site: the project page plus demo scores made by the current code.

  python scripts/build_pages.py --out _site
  python scripts/build_pages.py --out _site --only pop        # one demo song (quick check)

Every demo song is synthesized (msm.synth, so there is no copyright question), analysed as
*audio* with the built-in source separation (no Demucs, no downloads) and turned into scores, so
each deployment shows what the code at that commit actually produces. The Pages site is static:
analysing your own music needs the local web UI (``msm serve``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run from a checkout without installing the package
    sys.path.insert(0, str(ROOT))

import soundfile as sf  # noqa: E402

from msm import __version__  # noqa: E402
from msm.analysis.parts import PartConfig  # noqa: E402
from msm.analysis.pipeline import AnalysisOptions, AnalysisResult, analyze  # noqa: E402
from msm.instruments import NOTATION_LABELS  # noqa: E402
from msm.score import ScoreOptions, build_score, score_to_midi, write_musicxml  # noqa: E402
from msm.server.app import OSMD_INTEGRITY, OSMD_URL, analysis_view  # noqa: E402
from msm.synth import SongSpec, build_song  # noqa: E402
from msm.theory import Key, TimeSignature  # noqa: E402

PAGES = ROOT / "pages"
PLAYER = ROOT / "msm" / "server" / "static" / "player.js"
MARKER = ".msm-pages"  # marks an output folder this script may replace
PartPicker = Callable[[AnalysisResult], "list[PartConfig] | None"]


@dataclass
class Variant:
    id: str
    label: str
    description: str
    parts: PartPicker
    difficulty: int | None = None  # overrides every part (None: each part's own)


@dataclass
class Demo:
    id: str
    title: str
    description: str
    spec: dict
    variants: list[Variant] = field(default_factory=list)


# ----------------------------------------------------------------------------- part pickers
def recommended(res: AnalysisResult) -> list[PartConfig] | None:
    parts = [s.part for s in res.part_suggestions() if s.recommended]
    return parts or None


def suggested(kind: str, instrument: str, notation: str, name: str | None = None) -> PartPicker:
    """The engine's own suggestion for this source kind / instrument / notation (octave already fitted)."""
    def pick(res: AnalysisResult) -> list[PartConfig] | None:
        kinds = {t.name: t.kind for t in res.tracks}
        for s in res.part_suggestions():
            p = s.part
            source_kind = "chords" if p.source == "chords" else kinds.get(p.source)
            if source_kind == kind and p.instrument == instrument and p.notation == notation:
                return [replace(p, enabled=True, name=name or p.name)]
        return None
    return pick


def combine(*pickers: PartPicker) -> PartPicker:
    def pick(res: AnalysisResult) -> list[PartConfig] | None:
        parts: list[PartConfig] = []
        for f in pickers:
            got = f(res)
            if got:
                parts += got
        for i, p in enumerate(parts):
            p.id = f"p{i + 1}"
        return parts or None
    return pick


DEMOS = [
    Demo("pop", "ポップス", "ハ長調・4/4・♩=100。C→Am→F→G のよくある進行に、メロディ・ベース・ピアノ・ドラム。", dict(
        tempo=100, chords=["C", "Am", "F", "G"], repeats=2, comp="block", bass="root5", seed=1), [
        Variant("band", "おすすめ構成", "解析結果から自動で提案されたパート構成（難易度 3）", recommended),
        Variant("guitar-1", "ギター 難易度 1", "メロディをギターの五線譜＋TAB に。2 分音符中心のいちばんやさしい譜面",
                suggested("melody", "guitar", "staff_tab", "ギター（メロディ）"), difficulty=1),
        Variant("guitar-3", "ギター 難易度 3", "8 分音符までに整理した譜面",
                suggested("melody", "guitar", "staff_tab", "ギター（メロディ）"), difficulty=3),
        Variant("guitar-5", "ギター 難易度 5", "演奏どおり（簡略化なし）",
                suggested("melody", "guitar", "staff_tab", "ギター（メロディ）"), difficulty=5),
        Variant("solo-3", "ソロギター", "メロディ・ベース・コードの音を 1 本のアコースティックギターで弾けるようにまとめた"
                "五線譜＋TAB（難易度 3）", suggested("melody", "guitar", "solo", "ソロギター"), difficulty=3),
        Variant("ukulele", "ウクレレ コード譜", "コード進行をウクレレのコード譜（ダイアグラム付き）に",
                suggested("chords", "ukulele", "chords"), difficulty=2),
    ]),
    Demo("waltz", "ワルツ", "ヘ長調・3/4・♩=90。F→B♭→C→F。3 拍子の判定とピアノ譜。", dict(
        tempo=90, time_signature=TimeSignature(3, 4), key=Key(5, "major"), chords=["F", "Bb", "C", "F"],
        repeats=2, seed=2), [
        Variant("band", "おすすめ構成", "解析結果から自動で提案されたパート構成（難易度 3）", recommended),
        Variant("piano-2", "ピアノ 難易度 2", "伴奏をピアノの大譜表に（4 分音符＋ブロックコード）",
                suggested("harmony", "piano", "grand"), difficulty=2),
    ]),
    Demo("minor", "マイナー", "イ短調・4/4・♩=110。Am→Dm→E→Am。アルペジオの伴奏と 8 分音符のベース。", dict(
        tempo=110, key=Key(9, "minor"), chords=["Am", "Dm", "E", "Am"], repeats=2, comp="arp", bass="eighth",
        seed=3), [
        Variant("band", "おすすめ構成", "解析結果から自動で提案されたパート構成（難易度 3）", recommended),
        Variant("bass-2", "ベース 難易度 2", "ベースラインをベースの五線譜＋TAB に（ルート中心）",
                suggested("bass", "bass", "staff_tab"), difficulty=2),
        Variant("lead-sheet", "メロディ＋コード", "メロディ譜とギターのコード譜",
                combine(suggested("melody", "voice", "staff"), suggested("chords", "guitar", "chords")),
                difficulty=3),
    ]),
    Demo("compound", "6/8 拍子", "ト長調・6/8・付点 4 分音符=60。G→C→D→G。複合拍子の記譜。", dict(
        tempo=60, time_signature=TimeSignature(6, 8), key=Key(7, "major"), chords=["G", "C", "D", "G"],
        repeats=2, seed=4), [
        Variant("band", "おすすめ構成", "解析結果から自動で提案されたパート構成（難易度 3）", recommended),
    ]),
]


# ----------------------------------------------------------------------------- building
def log(msg: str) -> None:
    print(msg, flush=True)


def write_audio(song, base: Path) -> Path:
    """The synthesized input as MP3 (or OGG / WAV where the codec is unavailable)."""
    mix = song.mix.astype("float32")
    peak = float(abs(mix).max()) or 1.0
    mix = mix * min(1.0, 0.89 / peak)
    for fmt, subtype, ext in (("MP3", "MPEG_LAYER_III", ".mp3"), ("OGG", "VORBIS", ".ogg"), ("WAV", "PCM_16", ".wav")):
        if fmt not in sf.available_formats():
            continue
        path = base.with_suffix(ext)
        try:
            sf.write(path, mix, song.sr, format=fmt, subtype=subtype)
            return path
        except (RuntimeError, sf.LibsndfileError):  # codec present but not writable
            path.unlink(missing_ok=True)
    raise RuntimeError("no audio format could be written")


def part_info(p) -> dict:
    return {"name": p.name, "instrument": p.instrument.id, "instrument_label": p.instrument.name, "notation": p.notation,
            "notation_label": NOTATION_LABELS.get(p.notation, p.notation), "difficulty": p.stats.get("difficulty"),
            "capo": p.capo}


def build_demo(demo: Demo, out: Path, work: Path) -> dict:
    t0 = time.perf_counter()
    song = build_song(SongSpec(**demo.spec))
    d = out / "demos" / demo.id
    d.mkdir(parents=True, exist_ok=True)
    audio = write_audio(song, d / "input")
    wav = work / f"{demo.id}.wav"
    sf.write(wav, song.mix, song.sr)
    t1 = time.perf_counter()
    res = analyze(wav, AnalysisOptions(separation="builtin"))
    seconds = time.perf_counter() - t1
    view = analysis_view(res)
    log(f"  {demo.id}: {view['key']['japanese']} {view['time_signature']} ♩={view['tempo']} "
        f"{view['measures']} 小節（解析 {seconds:.1f} 秒）")
    variants = []
    for v in demo.variants:
        parts = v.parts(res)
        if not parts:
            log(f"    - {v.id}: 対象のパートが解析結果に無いため省略")
            continue
        score = build_score(res, parts, ScoreOptions(title=f"{demo.title}（{v.label}）", difficulty=v.difficulty,
                                                      composer="Music Score Maker デモ（合成音源）"))
        write_musicxml(score, d / f"{v.id}.musicxml")
        score_to_midi(score, d / f"{v.id}.mid")
        variants.append({"id": v.id, "label": v.label, "description": v.description,
                         "musicxml": f"demos/{demo.id}/{v.id}.musicxml", "midi": f"demos/{demo.id}/{v.id}.mid",
                         "measures": score.measure_count, "parts": [part_info(p) for p in score.parts],
                         "warnings": list(score.warnings)})  # includes the parts' warnings
        log(f"    - {v.id}: {', '.join(p.name for p in score.parts)}")
    if not variants:
        raise RuntimeError(f"{demo.id}: no score could be made")
    view["source"] = {"type": "synth"}
    return {"id": demo.id, "title": demo.title, "description": demo.description,
            "audio": f"demos/{demo.id}/{audio.name}", "analysis": view, "analysis_seconds": round(seconds, 1),
            "build_seconds": round(time.perf_counter() - t0, 1), "variants": variants}


def render_index(out: Path, repo_url: str | None) -> None:
    html = (PAGES / "index.html").read_text(encoding="utf-8")
    for asset in ("site.css", "player.js", "site.js"):  # content-versioned URLs (no stale caches after a deploy)
        digest = hashlib.sha256((out / "assets" / asset).read_bytes()).hexdigest()[:12]
        html = html.replace(f'"assets/{asset}"', f'"assets/{asset}?v={digest}"')
    script = f'<script src="{OSMD_URL}" integrity="{OSMD_INTEGRITY}" crossorigin="anonymous" defer></script>'
    html = html.replace("<!--OSMD-->", script)
    url = escape(repo_url) if repo_url else None
    html = html.replace("{{VERSION}}", escape(__version__))
    html = html.replace("{{REPO_URL}}.git", f"{url}.git" if url else "&lt;リポジトリの URL&gt;")
    html = html.replace("{{REPO_URL}}", url or "#")
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")


def repository_url() -> str | None:
    server, repo = os.environ.get("GITHUB_SERVER_URL"), os.environ.get("GITHUB_REPOSITORY")
    return f"{server}/{repo}" if server and repo else None


def build_site(out: Path, only: list[str] | None = None, demos: list[Demo] | None = None,
               repo_url: str | None = None) -> dict:
    demos = demos if demos is not None else DEMOS
    if only:
        unknown = set(only) - {d.id for d in demos}
        if unknown:
            raise SystemExit(f"unknown demo: {', '.join(sorted(unknown))} (available: {', '.join(d.id for d in demos)})")
        demos = [d for d in demos if d.id in only]
    out = out.resolve()
    if out.exists() and any(out.iterdir()):  # only ever replace a folder this script made
        if not (out / MARKER).exists() or out == ROOT or out in ROOT.parents:
            raise SystemExit(f"{out} は空ではなく、このスクリプトが作ったフォルダでもないため使えません")
        shutil.rmtree(out)
    shutil.copytree(PAGES, out, ignore=shutil.ignore_patterns("index.html"), dirs_exist_ok=True)
    shutil.copy2(PLAYER, out / "assets" / "player.js")  # the Web UI's MIDI player, shared
    (out / MARKER).touch()
    (out / ".nojekyll").touch()
    log(f"Music Score Maker {__version__}: デモを作成しています（{len(demos)} 曲）")
    with tempfile.TemporaryDirectory(prefix="msm_pages_") as tmp:
        built = [build_demo(d, out, Path(tmp)) for d in demos]
    sha = os.environ.get("GITHUB_SHA", "")
    manifest = {"format": "msm-pages/1", "version": __version__, "commit": sha[:7] or None,
                "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "built_on": "github-actions" if os.environ.get("GITHUB_ACTIONS") == "true" else "local",
                "repository": repo_url, "demos": built}
    (out / "demos" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                                 encoding="utf-8", newline="\n")
    render_index(out, repo_url)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    log(f"完了: {out}（{size / 1024 / 1024:.1f} MB）")
    return manifest


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # consoles without UTF-8 (cp932) must not crash on ♩
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="GitHub Pages のサイト（デモ楽譜つき）を作成します")
    ap.add_argument("--out", default="_site", help="出力フォルダ（既定: _site。中身は作り直されます）")
    ap.add_argument("--only", action="append", help="作るデモ（pop / waltz / minor / compound。複数指定可）")
    ap.add_argument("--repo-url", help="リポジトリの URL（既定: GitHub Actions の環境変数から）")
    args = ap.parse_args(argv)
    build_site(Path(args.out), args.only, repo_url=args.repo_url or repository_url())
    return 0


if __name__ == "__main__":
    sys.exit(main())
