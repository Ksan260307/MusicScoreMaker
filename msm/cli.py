"""Command line interface.

  python -m msm analyze <file|URL> [-o result.json]
  python -m msm score <file|URL|result.json> [-o score.musicxml] [--difficulty 2] [--part ...]
  python -m msm arrange <file|URL|result.json|x.arrangement.json> [-i "ピアノソロに"] [--instrument piano]
  python -m msm compose ["曲のイメージ"] [--genre jpop] [--ensemble song_piano] [--write-lyrics]   AI 作曲
  python -m msm serve [--port 8000] [--open]          Web UI（ブラウザで http://127.0.0.1:8000 を開く）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import __version__


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="msm", description="Music Score Maker — 音楽解析エンジン")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="音声/動画/MIDI ファイルまたは URL を解析して JSON を出力")
    a.add_argument("source", help="ファイルパスまたは URL（YouTube など）")
    a.add_argument("-o", "--output", help="解析結果 JSON の保存先（省略時は <名前>.analysis.json）")
    _add_analysis_args(a)

    s = sub.add_parser("score", help="楽譜（MusicXML / MIDI）を作成",
                       description="解析結果 JSON、または音声/動画/MIDI/URL から楽譜を作成します。")
    s.add_argument("source", help="解析結果 JSON（msm analyze の出力）、ファイルパスまたは URL")
    s.add_argument("-o", "--output", help="保存先（.musicxml / .mxl / .mid / .json。省略時は <名前>.musicxml）")
    s.add_argument("--parts", default="recommended",
                   help="recommended（おすすめ）/ all（提案すべて）/ 提案 ID のカンマ区切り（例: p1,p4）")
    s.add_argument("--part", action="append", default=[], metavar="SPEC",
                   help="パートを追加（例: source=vocals,instrument=guitar,notation=tab,difficulty=2,capo=2。"
                        "ソロギター: source=vocals,instrument=guitar,notation=solo,lower=bass）")
    s.add_argument("--list-parts", action="store_true", help="パートの提案を表示して終了")
    s.add_argument("--difficulty", type=int, choices=[1, 2, 3, 4, 5], help="全パートの難易度（1=易〜5=原曲どおり）")
    s.add_argument("--transpose", type=int, default=0, help="移調（半音）")
    s.add_argument("--title", help="曲名")
    s.add_argument("--composer", help="作曲者")
    s.add_argument("--chord-symbols", default="auto", choices=["auto", "all", "none"], help="コードネームの表示")
    s.add_argument("--no-diagrams", action="store_true", help="コードダイアグラムを付けない")
    s.add_argument("--auto-capo", action="store_true", help="やさしいコード譜でカポ位置を自動で選ぶ")
    s.add_argument("--midi", help="MIDI ファイルも保存する")
    s.add_argument("--edits", metavar="JSON",
                   help="手動の編集を適用する（Web UI の楽譜 JSON、または編集操作のリスト JSON）。"
                        "同じパート設定・難易度で作った楽譜に対して使います")
    s.add_argument("--save-analysis", help="（音声から作成するとき）解析結果 JSON も保存する")
    _add_analysis_args(s)

    r = sub.add_parser("arrange", help="Claude に編曲してもらい楽譜を作成（Claude へのログイン、または API キー）",
                       description="解析結果をもとに Claude（Anthropic の LLM）が編曲し、その楽譜を作成します。"
                                   "Claude には解析結果の要約（調・テンポ・コード・各パートの音符）と依頼内容だけを送ります。"
                                   "保存した編曲 JSON（*.arrangement.json）を指定すると API を呼ばずに楽譜だけを作り直します。")
    r.add_argument("source", help="解析結果 JSON、編曲 JSON（*.arrangement.json）、ファイルパスまたは URL")
    r.add_argument("-o", "--output", help="保存先（.musicxml / .mxl / .mid / .json。省略時は <名前>.arranged.musicxml）")
    r.add_argument("-i", "--instruction", default="", help="編曲の要望（例: \"しっとりしたピアノソロに\"）")
    r.add_argument("--instrument", action="append", default=[], metavar="ID",
                   help="使う楽器（繰り返し指定可: --instrument piano --instrument flute）。省略時は Claude が選ぶ")
    r.add_argument("--style", default="", help="スタイル（例: ボサノバ、ジャズ、ロック）")
    r.add_argument("--difficulty", type=int, choices=[1, 2, 3, 4, 5],
                   help="難易度（1=入門〜5=上級、既定 3。編曲 JSON から作り直すときは保存時の難易度）")
    r.add_argument("--max-measures", type=int, help="最初の N 小節だけを編曲する（長い曲の試し書きに）")
    r.add_argument("--title", help="曲名")
    r.add_argument("--composer", help="作曲者")
    r.add_argument("--arranger", default="Claude", help="編曲者の表記（既定: Claude）")
    r.add_argument("--transpose", type=int, default=0, help="楽譜全体の移調（半音）")
    r.add_argument("--chord-symbols", default="auto", choices=["auto", "all", "none"], help="コードネームの表示")
    r.add_argument("--no-diagrams", action="store_true", help="コードダイアグラムを付けない")
    r.add_argument("--midi", help="MIDI ファイルも保存する")
    r.add_argument("--save-arrangement", help="編曲 JSON の保存先（省略時は <出力名>.arrangement.json）")
    r.add_argument("--save-analysis", help="（音声から作成するとき）解析結果 JSON も保存する")
    r.add_argument("--show-prompt", action="store_true", help="Claude に送る内容を表示して終了（API は呼びません）")
    r.add_argument("--model", default=None, help="Claude のモデル（既定: claude-opus-5-5）")
    r.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"],
                   help="Claude の思考の深さ（既定: high）")
    r.add_argument("--max-repairs", type=int, default=1, help="問題があったときに Claude に直してもらう回数（既定 1）")
    r.add_argument("--max-tokens", type=int, default=64000, help="Claude の出力トークン上限（既定 64000、API のみ）")
    _add_analysis_args(r)

    c = sub.add_parser("compose", help="Claude にオリジナル曲を作曲してもらい楽譜を作成（AI 作曲）",
                       description="Claude（Anthropic の LLM）が作曲家のように 構想 → 作曲 → 点検 → 推敲 して、"
                                   "オリジナル曲の楽譜（歌詞・リハーサルマーク・強弱つき）を作ります。点検はこのソフトが"
                                   "音楽理論の観点で行い、その結果をもとに Claude が推敲します。"
                                   "保存した作曲 JSON（*.arrangement.json）を指定すると、Claude を呼ばずに楽譜を作り直して点検します。")
    c.add_argument("theme", nargs="?", default="",
                   help="どんな曲か（例: \"雨上がりの朝の、少し切ないけれど前向きな曲\"。省略時は Claude におまかせ）。"
                        "作曲 JSON（*.arrangement.json）を指定すると楽譜の作り直し")
    c.add_argument("-o", "--output", help="保存先（.musicxml / .mxl / .mid / .json。省略時は <曲名>.musicxml）")
    c.add_argument("--genre", default="", help="ジャンル（ID または自由入力。ID は --list で表示）")
    c.add_argument("--ensemble", default="", help="編成（ID。--list で表示）")
    c.add_argument("--instrument", action="append", default=[], metavar="ID",
                   help="使う楽器（繰り返し指定可: --instrument piano --instrument flute。--ensemble と合わせると編成に加える）")
    c.add_argument("--measures", type=int, default=32, help="小節数（4〜96、既定 32）")
    c.add_argument("--key", default="", help="調（例: C, Am, F#m。省略時は Claude が選ぶ）")
    c.add_argument("--tempo", type=float, help="テンポ（BPM、40〜240。省略時は Claude が選ぶ）")
    c.add_argument("--time-signature", default="", help="拍子（例: 4/4, 3/4, 6/8。省略時は Claude が選ぶ）")
    c.add_argument("--difficulty", type=int, choices=[1, 2, 3, 4, 5],
                   help="難易度（1=入門〜5=上級、既定 3。作曲 JSON から作り直すときは保存時の難易度）")
    lyr = c.add_mutually_exclusive_group()
    lyr.add_argument("--write-lyrics", action="store_true", help="作詞も Claude に任せる（歌のパートが付きます）")
    lyr.add_argument("--lyrics", metavar="FILE", help="このテキストファイルの歌詞に曲を付ける（セクションの区切りは空行）")
    c.add_argument("--motif", default="",
                   help="モチーフ（小節テキスト。| で小節を区切る。例: \"0:E4:1 1:G4:1 2:A4:2 | 0:G4:4\"）")
    c.add_argument("--inspired-by", metavar="ANALYSIS_JSON",
                   help="この解析結果の雰囲気（テンポ感・リズム・響き・編成）を参考にする。"
                        "Claude には特徴の要約だけを送り、音符や歌詞は送りません")
    c.add_argument("--variation", metavar="ARRANGEMENT_JSON",
                   help="保存した作曲 JSON と同じ構想（構成・コード・モチーフ）で、別案を作る")
    c.add_argument("--revisions", type=int, default=1, help="推敲の回数（0〜3、既定 1）")
    c.add_argument("--title", help="楽譜の曲名（省略時は Claude が付けた曲名）")
    c.add_argument("--composer", default="Claude（AI 作曲）", help="作曲者の表記（既定: Claude（AI 作曲））")
    c.add_argument("--transpose", type=int, default=0, help="楽譜全体の移調（半音）")
    c.add_argument("--chord-symbols", default="auto", choices=["auto", "all", "none"], help="コードネームの表示")
    c.add_argument("--no-diagrams", action="store_true", help="コードダイアグラムを付けない")
    c.add_argument("--midi", help="MIDI ファイルも保存する")
    c.add_argument("--save-arrangement", help="作曲 JSON の保存先（省略時は <出力名>.arrangement.json）")
    c.add_argument("--show-prompt", action="store_true", help="Claude に送る最初の依頼を表示して終了（Claude は呼びません）")
    c.add_argument("--list", action="store_true", help="ジャンルと編成の ID を表示して終了")
    c.add_argument("--model", default=None, help="Claude のモデル（既定: claude-opus-5-5）")
    c.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"],
                   help="Claude の思考の深さ（既定: high）")
    c.add_argument("--max-repairs", type=int, default=1, help="楽譜データに誤りがあったときに直してもらう回数（既定 1）")
    c.add_argument("--max-tokens", type=int, default=64000, help="Claude の出力トークン上限（既定 64000、API のみ）")
    c.add_argument("--claude-backend", choices=["login", "api"], default=None,
                   help="Claude の使い方: login = Claude にログイン（Claude Code、既定）/ api = API キー")
    c.add_argument("-q", "--quiet", action="store_true", help="進捗を表示しない")

    w = sub.add_parser("serve", help="Web UI を起動（ブラウザで操作）",
                       description="ローカルで Web UI を起動します。既定では自分の PC（127.0.0.1）からだけ使えます。")
    w.add_argument("--host", default="127.0.0.1", help="待ち受けるアドレス（既定: 127.0.0.1 = この PC のみ）")
    w.add_argument("--port", type=int, default=8000, help="ポート番号（既定: 8000）")
    w.add_argument("--open", action="store_true", help="起動後にブラウザで開く")
    w.add_argument("--data-dir", help="アップロードと作成した楽譜を置くフォルダ（既定: 一時フォルダの msm-web）")
    w.add_argument("--workers", type=int, default=1, help="同時に実行する解析・アレンジの数（既定: 1）")
    w.add_argument("--max-upload-mb", type=int, default=300, help="アップロードの上限 MB（既定: 300）")
    w.add_argument("--allow-host", action="append", default=[], metavar="HOST",
                   help="受け付ける Host 名を追加（--host 0.0.0.0 で LAN から使うときなど。複数指定可）")
    w.add_argument("--no-preview", action="store_true",
                   help="楽譜プレビュー（CDN から OpenSheetMusicDisplay を読み込む）を使わない")
    w.add_argument("--osmd-url", help="OpenSheetMusicDisplay の読み込み元を変更（自前で配信する場合など）")
    w.add_argument("--no-youtube", action="store_true",
                   help="画面内での YouTube 再生（YouTube のプレーヤーを読み込む）を使わない。"
                        "別のタブで再生している音の取り込みは使えます")
    return p


def _add_analysis_args(a: argparse.ArgumentParser) -> None:
    a.add_argument("--separation", default="auto", choices=["auto", "demucs", "builtin", "none"],
                   help="音源分離の方式（既定: auto = Demucs があれば使用）")
    a.add_argument("--melody-engine", default="auto", choices=["auto", "pyin"])
    a.add_argument("--transcription", default="auto", choices=["auto", "basic_pitch", "nmf"])
    a.add_argument("--key", help="調を指定（例: C, Am, F#m）")
    a.add_argument("--time-signature", help="拍子を指定（例: 3/4, 6/8）")
    a.add_argument("--bpm", type=float, help="テンポのヒント（拍/分）")
    a.add_argument("--offset", type=float, default=0.0, help="解析開始位置（秒）")
    a.add_argument("--duration", type=float, help="解析する長さ（秒）")
    a.add_argument("--chords", default="standard", choices=["basic", "standard", "extended"],
                   help="コードの語彙")
    a.add_argument("--no-drums", action="store_true", help="ドラム採譜を行わない")
    a.add_argument("--no-claude", action="store_true",
                   help="Claude を使わない（既定では Claude のログインがあれば、解析の途中で楽器・テンポ・拍子を確認し、"
                        "解析後に手直しする）")
    a.add_argument("--no-claude-review", action="store_true",
                   help="解析の途中の Claude の確認（楽器・テンポ・拍子）だけをしない")
    a.add_argument("--claude-backend", choices=["login", "api"], default=None,
                   help="Claude の使い方: login = Claude にログイン（Claude Code、既定）/ api = API キー")
    a.add_argument("-q", "--quiet", action="store_true", help="進捗を表示しない")


def _summary(res) -> str:
    lines = [
        f"テンポ: {res.tempo:.1f} BPM   拍子: {res.time_signature}   調: {res.key.japanese_name} ({res.key.name})"
        f"   信頼度: {res.key_confidence:.2f}",
        f"長さ: {res.duration:.1f} 秒 / {res.grid.measure_count} 小節   分離: {res.separation.get('engine')}",
        "コード: " + " | ".join(c.label(res.key) for c in res.chord_chart[:16])
        + (" ..." if len(res.chord_chart) > 16 else ""),
        "トラック:",
    ]
    from .analysis.pipeline import INSTRUMENT_NAMES

    for t in res.tracks:
        n = len(t.drum_hits) if t.kind == "drums" else len(t.notes)
        inst = ""
        if t.instrument:
            by = (t.instrument_info or {}).get("by", "")
            how = {"model": "音色から推定", "source": "元のパートと同じ", "claude": "Claude", "line": "最低音の線",
                   "stem": "分離", "midi": "MIDI"}.get(by, by)
            inst = f"  楽器: {INSTRUMENT_NAMES.get(t.instrument, t.instrument)}（{how}）"
        lines.append(f"  - {t.label or t.name} [{t.kind}] {n} {'打' if t.kind == 'drums' else '音'}"
                     f"  ({t.engine}){inst}")
    rec = [s for s in res.part_suggestions() if s.recommended]
    if rec:
        lines.append("おすすめパート:")
        for s in rec:
            lines.append(f"  - {s.part.name}: {s.to_dict()['instrument_name']} / {s.to_dict()['notation_label']}")
    for w in res.warnings:
        lines.append(f"注意: {w}")
    return "\n".join(lines)


def _analysis_options(args):
    from .analysis.pipeline import AnalysisOptions

    return AnalysisOptions(separation=args.separation, melody_engine=args.melody_engine,
                           transcription=args.transcription, key=args.key, time_signature=args.time_signature,
                           bpm=args.bpm, offset=args.offset, duration=args.duration, chord_vocabulary=args.chords,
                           drums=not args.no_drums)


def _run_analysis(args):
    """Analyse ``args.source``; returns the result or an exit code."""
    from .analysis.pipeline import AnalysisError, analyze
    from .audio.fetch import FetchError
    from .audio.io import AudioLoadError
    from .audio.midi_io import MidiLoadError

    last = {"pct": -1}

    def progress(message: str, frac: float) -> None:
        pct = int(frac * 100)
        if not args.quiet and pct != last["pct"]:
            last["pct"] = pct
            print(f"\r[{pct:3d}%] {message}\033[K", end="", file=sys.stderr, flush=True)

    reviewer = None
    if not getattr(args, "no_claude", True) and not getattr(args, "no_claude_review", False):
        reviewer = _claude_reviewer(args)
    try:
        res = analyze(args.source, _analysis_options(args), progress, reviewer=reviewer)
    except (AnalysisError, AudioLoadError, FetchError, MidiLoadError, ValueError) as e:
        if not args.quiet:
            print(file=sys.stderr)
        print(f"エラー: {e}", file=sys.stderr)
        return 2
    if not args.quiet:
        print(file=sys.stderr)
        _print_review(res)
    if not getattr(args, "no_claude", True) and any(t.kind != "drums" for t in res.tracks):
        res = _claude_refine(res, args)
    return res


def _claude_backend_ready(args, what: str) -> str | None:
    """The Claude backend to use, or None (with a note) when Claude cannot be used."""
    from .arrange import claude_backend, login_status

    backend = args.claude_backend or claude_backend()
    if backend == "off":
        return None
    if backend == "login":
        st = login_status()
        if not st["found"] or st["logged_in"] is False:
            from .arrange.login import NO_CLI, NOT_SIGNED_IN

            print(f"Claude の{what}は行いません: {NO_CLI if not st['found'] else NOT_SIGNED_IN}", file=sys.stderr)
            return None
    return backend


def _claude_reviewer(args):
    """Claude for the analysis' check points (instruments, tempo / meter), or None."""
    from .arrange.review import ClaudeReviewer, ReviewOptions

    backend = _claude_backend_ready(args, "確認")
    if backend is None:
        return None
    say = None if args.quiet else (lambda m: print(f"\r{m}\033[K", end="", file=sys.stderr, flush=True))
    return ClaudeReviewer(ReviewOptions(backend=backend), progress=say)


def _print_review(res) -> None:
    for step in (res.review or {}).get("steps", []):
        what = {"instruments": "楽器", "rhythm": "テンポ・拍子"}.get(step.get("step"), step.get("step"))
        if step.get("state") == "failed":
            print(f"Claude の確認（{what}）: できませんでした — {step.get('error', '')}", file=sys.stderr)
            continue
        if step.get("step") == "instruments":
            done = [c for c in step.get("changes", []) if c.get("applied")]
            line = "、".join(f"{c['label']}: {c['before']} → {c['after']}" for c in done) or "変更なし"
            print(f"Claude の確認（楽器）: {line}" + (f" — {step['summary']}" if step.get("summary") else ""),
                  file=sys.stderr)
        else:
            b, a = step.get("before", {}), step.get("after", {})
            line = ("変更なし" if step.get("state") != "applied" else
                    f"{b.get('tempo')} BPM {b.get('time_signature')} → {a.get('tempo')} BPM {a.get('time_signature')}")
            print(f"Claude の確認（テンポ・拍子）: {line}" + (f" — {step['reason']}" if step.get("reason") else ""),
                  file=sys.stderr)


def _claude_refine(res, args):
    """Claude's touch-up of the analysis (skipped, with a note, when Claude is not available)."""
    from .arrange import ArrangeError, RefineOptions, refine_analysis

    backend = _claude_backend_ready(args, "手直し")
    if backend is None:
        return res
    say = None if args.quiet else (lambda m: print(f"\r{m}\033[K", end="", file=sys.stderr, flush=True))
    try:
        out = refine_analysis(res, RefineOptions(backend=backend), progress=say)
    except ArrangeError as e:
        print(f"\nClaude の手直しは行いませんでした: {e}", file=sys.stderr)
        return res
    if not args.quiet:
        print(file=sys.stderr)
        print(f"Claude の手直し: {out.applied} 件を適用 — {out.summary}", file=sys.stderr)
        for c in out.changes:
            mark = "✓" if c["applied"] else "×"
            what = f"{c.get('track', '')} " if c["kind"] == "note" else ""
            print(f"  {mark} {c['where']} {what}{c['before']} → {c['after']}  {c['reason']}"
                  + (f"（{c['note']}）" if c.get("note") else ""), file=sys.stderr)
    return out.result


def _stem(source: str) -> str:
    from .analysis.pipeline import is_url

    if is_url(source):
        return "url"
    name = Path(source).name
    for suffix in (".analysis.json", ".json"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return Path(source).stem


def cmd_analyze(args) -> int:
    t0 = time.perf_counter()
    res = _run_analysis(args)
    if isinstance(res, int):
        return res
    out = Path(args.output) if args.output else Path(f"{_stem(args.source)}.analysis.json")
    res.save(out)
    print(_summary(res))
    print(f"保存しました: {out}  ({time.perf_counter() - t0:.1f} 秒)")
    return 0


PART_KEYS = {"source", "instrument", "notation", "name", "tuning", "capo", "octave", "octave_shift", "transpose",
             "difficulty", "id", "lower", "lower_source"}


def parse_part_spec(spec: str, index: int):
    """'source=vocals,instrument=guitar,notation=tab,difficulty=2' -> PartConfig."""
    from .analysis.parts import PartConfig
    from .instruments import get_instrument

    fields: dict[str, str] = {}
    for item in spec.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"パート指定は key=value 形式で書いてください: {item!r}")
        k, v = (x.strip() for x in item.split("=", 1))
        if k not in PART_KEYS:
            raise ValueError(f"パート指定に未知の項目があります: {k}（使える項目: {', '.join(sorted(PART_KEYS))}）")
        fields[k] = v
    if "source" not in fields or "instrument" not in fields:
        raise ValueError("パート指定には source と instrument が必要です")
    try:
        inst = get_instrument(fields["instrument"])
    except KeyError as e:
        raise ValueError(str(e).strip("\"'")) from None
    try:
        return PartConfig(id=fields.get("id", f"c{index + 1}"), source=fields["source"], instrument=inst.id,
                          notation=fields.get("notation", "chords" if fields["source"] == "chords"
                                              else inst.default_notation),
                          name=fields.get("name", ""), tuning=fields.get("tuning"),
                          capo=int(fields.get("capo", 0)),
                          octave_shift=int(fields.get("octave_shift", fields.get("octave", 0))),
                          transpose=int(fields.get("transpose", 0)), difficulty=int(fields.get("difficulty", 3)),
                          lower_source=fields.get("lower_source", fields.get("lower")) or None)
    except ValueError as e:
        raise ValueError(f"パート指定の数値が不正です: {e}") from None


def _select_parts(res, args):
    sugg = res.part_suggestions()
    if args.parts == "recommended":
        parts = [s.part for s in sugg if s.recommended]
    elif args.parts == "all":
        parts = [s.part for s in sugg]
        for p in parts:
            p.enabled = True
    elif args.parts in ("", "none"):
        parts = []
    else:
        wanted = [x.strip() for x in args.parts.split(",") if x.strip()]
        by_id = {s.part.id: s.part for s in sugg}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise ValueError(f"パート提案に存在しない ID です: {', '.join(missing)}（--list-parts で確認できます）")
        parts = [by_id[w] for w in wanted]
        for p in parts:
            p.enabled = True
    parts += [parse_part_spec(spec, i) for i, spec in enumerate(args.part)]
    return parts


def _list_parts(res) -> str:
    lines = ["パートの提案（* = おすすめ）:"]
    for s in res.part_suggestions():
        d = s.to_dict()
        lines.append(f"  {'*' if s.recommended else ' '} {s.part.id:4s} {s.part.name}: {d['instrument_name']} / "
                     f"{d['notation_label']}  [source={s.part.source}"
                     + (f", lower={s.part.lower_source}" if s.part.lower_source else "")
                     + f", 音域内 {s.in_range_ratio:.0%}]  {s.reason}")
    lines.append("トラック: " + ", ".join(f"{t.name}({t.kind})" for t in res.tracks)
                 + (" , chords" if res.chord_chart else ""))
    return "\n".join(lines)


def _load_or_analyze(args):
    """An analysis result from a saved JSON or a fresh analysis; returns an exit code on failure."""
    from .analysis.pipeline import AnalysisError, AnalysisResult

    if args.source.lower().endswith(".json") and Path(args.source).is_file():
        try:
            return AnalysisResult.load(args.source)
        except (AnalysisError, OSError, ValueError, KeyError, TypeError) as e:
            print(f"エラー: 解析結果 JSON を読み込めませんでした: {e}", file=sys.stderr)
            return 2
    res = _run_analysis(args)
    if isinstance(res, int):
        return res
    if args.save_analysis:
        res.save(args.save_analysis)
    return res


def _write_score(score, out: Path, midi: str | None) -> Path:
    from .score import score_to_midi, write_musicxml

    suffix = out.suffix.lower()
    if suffix in (".mid", ".midi"):
        score_to_midi(score, out)
    elif suffix == ".json":
        import json

        out.write_text(json.dumps(score.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        if suffix not in (".musicxml", ".xml", ".mxl"):
            out = out.with_suffix(".musicxml")
        write_musicxml(score, out)
    if midi:
        score_to_midi(score, midi)
    return out


def _print_score(score) -> None:
    print(f"曲名: {score.title}   調: {score.key.japanese_name}   拍子: {score.time_signature}   "
          f"テンポ: {score.tempo:.0f}   {score.measure_count} 小節")
    for p in score.parts:
        extra = f"  カポ {p.capo}" if p.capo else ""
        print(f"  - {p.name}: {p.instrument.name} / {p.notation} / 難易度 {p.stats.get('difficulty')}{extra}")
    for w in score.warnings:
        print(f"注意: {w}")


def _apply_edit_file(score, path: str):
    """``path``: a score JSON saved from the web UI (its ``edits``) or a JSON list of edit operations."""
    import json

    from .score.edit import apply_edits

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"編集ファイルを読み込めません: {path}（{e}）") from None
    ops = data.get("edits", []) if isinstance(data, dict) else data
    edited = apply_edits(score, ops)
    print(f"手動の編集 {len(ops)} 件を適用しました")
    return edited


def cmd_score(args) -> int:
    from .score import ScoreError, ScoreOptions, build_score

    t0 = time.perf_counter()
    res = _load_or_analyze(args)
    if isinstance(res, int):
        return res
    if args.list_parts:
        print(_list_parts(res))
        return 0
    try:
        parts = _select_parts(res, args)
        opts = ScoreOptions(title=args.title or "", composer=args.composer or "", transpose=args.transpose,
                            difficulty=args.difficulty, chord_symbols=args.chord_symbols,
                            chord_diagrams=not args.no_diagrams, auto_capo=args.auto_capo)
        score = build_score(res, parts, opts)
        if args.edits:
            score = _apply_edit_file(score, args.edits)
    except (ScoreError, ValueError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 2
    out = _write_score(score, Path(args.output) if args.output else Path(f"{_stem(args.source)}.musicxml"),
                       args.midi)
    _print_score(score)
    print(f"保存しました: {out}" + (f" , {args.midi}" if args.midi else "")
          + f"  ({time.perf_counter() - t0:.1f} 秒)")
    return 0


ARRANGEMENT_SUFFIX = ".arrangement.json"


def _arrangement_stem(source: str) -> str:
    name = Path(source).name
    if name.endswith(ARRANGEMENT_SUFFIX):
        return name[: -len(ARRANGEMENT_SUFFIX)]
    return _stem(source)


def _usage_line(usage: dict) -> str:
    if not usage:
        return ""
    cached = usage.get("cache_read_input_tokens", 0)
    written = usage.get("cache_creation_input_tokens", 0)
    total_in = usage.get("input_tokens", 0) + cached + written
    return (f"トークン: 入力 {total_in:,}（うちキャッシュ読込 {cached:,}）/ 出力 {usage.get('output_tokens', 0):,}")


def cmd_arrange(args) -> int:
    from .arrange import (DEFAULT_MODEL, SYSTEM_PROMPT, ArrangeError, ArrangeOptions, ArrangeRequest, Arrangement,
                          arrange, arrangement_result, build_user_message, compile_arrangement)
    from .arrange.context import song_title
    from .score import ScoreError, ScoreOptions, build_score

    t0 = time.perf_counter()
    request = ArrangeRequest(instruction=args.instruction, instruments=list(args.instrument),
                             difficulty=args.difficulty or 3, style=args.style, max_measures=args.max_measures)
    try:
        request.validate()
    except (ValueError, KeyError) as e:
        print(f"エラー: {str(e).strip(chr(34) + chr(39))}", file=sys.stderr)
        return 2

    usage: dict = {}
    if args.source.lower().endswith(ARRANGEMENT_SUFFIX) and Path(args.source).is_file():
        # re-render a saved arrangement: no analysis, no API call
        try:
            arr = Arrangement.load(args.source)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"エラー: 編曲 JSON を読み込めませんでした: {e}", file=sys.stderr)
            return 2
        level = int(args.difficulty or (arr.meta.get("request") or {}).get("difficulty") or 3)
        compiled = compile_arrangement(arr, difficulty=level)
        if not compiled.usable:
            print("エラー: 編曲 JSON に楽譜にできるパートがありません: " + " / ".join(compiled.errors[:3]),
                  file=sys.stderr)
            return 2
        song = str((arr.meta.get("source") or {}).get("title") or _arrangement_stem(args.source))
        result, parts = arrangement_result(arr, compiled, arr.meta.get("source"))
        warnings = compiled.problems
        saved_arrangement = None
    else:
        res = _load_or_analyze(args)
        if isinstance(res, int):
            return res
        if args.show_prompt:
            print("===== system =====")
            print(SYSTEM_PROMPT)
            print("===== user =====")
            print(build_user_message(res, request))
            return 0
        options = ArrangeOptions(model=args.model or DEFAULT_MODEL, effort=args.effort,
                                 max_tokens=args.max_tokens, max_repairs=args.max_repairs)
        if args.claude_backend:
            options.backend = args.claude_backend
        if not args.quiet:
            print(f"Claude（{options.model}）に解析結果の要約と依頼内容を送って編曲を依頼します…", file=sys.stderr)
        try:
            outcome = arrange(res, request, options,
                              progress=None if args.quiet else (lambda m: print(m, file=sys.stderr, flush=True)))
        except ArrangeError as e:
            print(f"エラー: {e}", file=sys.stderr)
            return 2
        arr, result, parts, warnings, usage = (outcome.arrangement, outcome.result, outcome.parts,
                                               outcome.warnings, outcome.usage)
        song = song_title(res)
        saved_arrangement = True

    out = Path(args.output) if args.output else Path(f"{_arrangement_stem(args.source)}.arranged.musicxml")
    if saved_arrangement:
        arr_path = Path(args.save_arrangement) if args.save_arrangement else _with_name_suffix(out, ARRANGEMENT_SUFFIX)
        arr.save(arr_path)
        saved_arrangement = arr_path
    title = args.title or (f"{song}（{arr.title}）" if arr.title and song else (arr.title or song))
    try:
        opts = ScoreOptions(title=title, composer=args.composer or "", arranger=args.arranger or "",
                            transpose=args.transpose, chord_symbols=args.chord_symbols,
                            chord_diagrams=not args.no_diagrams)
        score = build_score(result, parts, opts)
    except (ScoreError, ValueError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 2
    out = _write_score(score, out, args.midi)
    print(f"編曲: {arr.title}")
    if arr.summary:
        print(f"  {arr.summary}")
    _print_score(score)
    for w in warnings:
        print(f"編曲の注意: {w}")
    line = _usage_line(usage)
    if line:
        print(line)
    if saved_arrangement:
        print(f"編曲 JSON: {saved_arrangement}（msm arrange {saved_arrangement} で API を使わずに楽譜を作り直せます）")
    print(f"保存しました: {out}" + (f" , {args.midi}" if args.midi else "")
          + f"  ({time.perf_counter() - t0:.1f} 秒)")
    return 0


def _with_name_suffix(path: Path, suffix: str) -> Path:
    """song.arranged.musicxml -> song.arrangement.json (keeps the directory)."""
    name = path.name
    for ext in (".musicxml", ".mxl", ".xml", ".mid", ".midi", ".json"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    if name.endswith(".arranged"):
        name = name[: -len(".arranged")]
    return path.with_name(name + suffix)


COMPOSE_STAGES = {"plan": "構想", "write": "作曲", "check": "点検", "revise": "推敲", "done": "仕上げ"}
CHECK_MARKS = {"good": "◎", "ok": "○", "warn": "△"}


def _fail(message: str) -> int:
    print(f"エラー: {message}", file=sys.stderr)
    return 2


def _load_composition(path: str):
    """(Arrangement, its meta["composition"]) of a saved composition JSON, or an exit code."""
    from .arrange import Arrangement

    try:
        arr = Arrangement.load(path)
    except (OSError, ValueError, KeyError, TypeError) as e:
        return _fail(f"作曲 JSON を読み込めませんでした: {e}")
    comp = arr.meta.get("composition")
    if not isinstance(comp, dict) or not isinstance(comp.get("plan"), dict):
        return _fail(f"{path} は作曲 JSON ではありません（編曲 JSON は msm arrange で楽譜を作り直せます）")
    return arr, comp


def _file_stem(title: str) -> str:
    import re

    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", title).strip(" .")[:80]
    return stem or "composition"


def cmd_compose(args) -> int:
    from .arrange import DEFAULT_MODEL, ArrangeError, arrangement_result, compile_arrangement
    from .compose import (ENSEMBLES, GENRES, ComposeOptions, ComposeRequest, CompositionPlan, compose,
                          composition_prompt, critique, inspiration_of, recheck, sung_lyrics)
    from .compose.prompt import COMPOSE_SYSTEM, write_message
    from .score import ScoreError, ScoreOptions, build_score

    t0 = time.perf_counter()
    if args.list:
        print("ジャンル（--genre。自由入力もできます）:")
        for gid, (label, guide) in GENRES.items():
            print(f"  {gid:<10} {label} — {guide}")
        print("編成（--ensemble）:")
        for eid, (label, insts) in ENSEMBLES.items():
            print(f"  {eid:<13} {label}（{', '.join(insts)}）")
        return 0

    usage: dict = {}
    if args.theme.lower().endswith(ARRANGEMENT_SUFFIX) and Path(args.theme).is_file():
        # a saved composition: render and check it again, no Claude call
        loaded = _load_composition(args.theme)
        if isinstance(loaded, int):
            return loaded
        arr, comp = loaded
        compiled, crit, plan, req = recheck(arr)
        if args.difficulty and args.difficulty != req.difficulty:
            compiled = compile_arrangement(arr, difficulty=args.difficulty)
            crit = critique(compiled, plan, req)
        if not compiled.usable:
            return _fail("作曲 JSON に楽譜にできるパートがありません: " + " / ".join(compiled.errors[:3]))
        plan = plan or CompositionPlan()
        history = comp.get("history") if isinstance(comp.get("history"), list) else []
        chosen = comp.get("chosen") if isinstance(comp.get("chosen"), int) else -1
        revisions = comp.get("revisions") if isinstance(comp.get("revisions"), int) else None
        notes = str(comp.get("notes") or "")
        result, parts = arrangement_result(arr, compiled, {"type": "composition", "title": arr.title or plan.title})
        warnings, saved = compiled.problems, None
    else:
        lyrics_mode, lyrics = "none", ""
        if args.lyrics:
            try:
                lyrics = Path(args.lyrics).read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError) as e:
                return _fail(f"歌詞ファイルを読み込めませんでした: {e}")
            lyrics_mode = "given"
        elif args.write_lyrics:
            lyrics_mode = "write"
        req = ComposeRequest(theme=args.theme.strip(), genre=args.genre.strip(), ensemble=args.ensemble.strip(),
                             instruments=list(args.instrument), measures=args.measures, key=args.key.strip(),
                             tempo=args.tempo, time_signature=args.time_signature.strip(),
                             difficulty=args.difficulty or 3, lyrics_mode=lyrics_mode, lyrics=lyrics,
                             motif=args.motif.strip())
        plan = None
        if args.variation:
            loaded = _load_composition(args.variation)
            if isinstance(loaded, int):
                return loaded
            _, comp = loaded
            plan = CompositionPlan.from_dict(comp["plan"])
            if plan.problems():
                return _fail("保存されている構想が読めません: " + " / ".join(plan.problems()[:2]))
            req = ComposeRequest.from_dict(comp.get("request") if isinstance(comp.get("request"), dict) else {})
        elif args.inspired_by:
            from .analysis.pipeline import AnalysisError, AnalysisResult

            try:
                ref = AnalysisResult.load(args.inspired_by)
            except (AnalysisError, OSError, ValueError, KeyError, TypeError) as e:
                return _fail(f"解析結果 JSON を読み込めませんでした: {e}")
            req.inspiration = inspiration_of(ref, title=_stem(args.inspired_by))
        try:
            req.validate()
        except (ValueError, KeyError) as e:
            return _fail(str(e).strip(chr(34) + chr(39)))
        if args.show_prompt:
            print("===== system =====")
            print(COMPOSE_SYSTEM)
            print("===== user =====")
            print(write_message(plan, req, variation=True) if plan is not None else composition_prompt(req)["user"])
            return 0
        options = ComposeOptions(model=args.model or DEFAULT_MODEL, effort=args.effort, max_tokens=args.max_tokens,
                                 revisions=args.revisions, max_repairs=args.max_repairs)
        if args.claude_backend:
            options.backend = args.claude_backend
        try:
            options.validate()
        except ValueError as e:
            return _fail(str(e))
        say = None if args.quiet else (lambda m: print(f"\r  {m}\033[K", end="", file=sys.stderr, flush=True))

        def stage(name: str) -> None:  # one line per stage; the progress of a stage overwrites itself below it
            if not args.quiet:
                print(f"\r\033[K[{COMPOSE_STAGES.get(name, name)}]", file=sys.stderr, flush=True)

        if not args.quiet:
            what = "同じ構想で別案を" if plan is not None else "構想 → 作曲 → 点検 → 推敲 の順に"
            print(f"Claude（{options.model}）が{what}作曲します（推敲 {options.revisions} 回）。"
                  "送るのは依頼内容だけです。", file=sys.stderr)
        try:
            out = compose(req, options, progress=say, stage=stage, plan=plan)
        except ArrangeError as e:
            if not args.quiet:
                print(file=sys.stderr)
            return _fail(str(e))
        arr, compiled, crit, plan = out.arrangement, out.compiled, out.critique, out.plan
        result, parts, warnings, usage = out.result, out.parts, out.warnings, out.usage
        history, chosen, notes = out.history, out.chosen, out.arrangement.meta["composition"]["notes"]
        revisions = options.revisions
        saved = True

    title = args.title or arr.title or plan.title or "オリジナル曲"
    dest = Path(args.output) if args.output else Path(f"{_file_stem(title)}.musicxml")
    if saved:
        saved = Path(args.save_arrangement) if args.save_arrangement else _with_name_suffix(dest, ARRANGEMENT_SUFFIX)
        arr.save(saved)
    try:
        opts = ScoreOptions(title=title, composer=args.composer or "", transpose=args.transpose,
                            chord_symbols=args.chord_symbols, chord_diagrams=not args.no_diagrams)
        score = build_score(result, parts, opts)
    except (ScoreError, ValueError) as e:
        return _fail(str(e))
    dest = _write_score(score, dest, args.midi)

    _print_score(score)
    if arr.summary:
        print(f"紹介: {arr.summary}")
    if plan.concept:
        print(f"構想: {plan.concept}")
    if plan.sections:
        print("構成: " + " → ".join(f"{s.name}（{s.bars} 小節・{s.dynamic}）" for s in plan.sections))
    if plan.motif_bars:
        print("モチーフ: " + " | ".join(plan.motif_bars)
              + (f"  — {plan.motif_description}" if plan.motif_description else ""))
    _print_critique(crit, history, chosen, revisions)
    if notes:
        print(f"作曲メモ: {notes}")
    sung = sung_lyrics(result)  # as set to the melody (Claude may have changed the plan's lyrics)
    if sung or plan.lyrics:
        print("歌詞:")
        for name, text in sung or [(n, " / ".join(x.strip() for x in t.splitlines() if x.strip()))
                                   for n, t in plan.lyrics]:
            print(f"  [{name}] {text}")
    for w in warnings:
        print(f"楽譜データの調整: {w}")
    line = _usage_line(usage)
    if line:
        print(line)
    if saved:
        print(f"作曲 JSON: {saved}（msm compose {saved} で Claude を使わずに楽譜を作り直せます。"
              f"--variation {saved} で同じ構想の別案）")
    print(f"保存しました: {dest}" + (f" , {args.midi}" if args.midi else "")
          + f"  ({time.perf_counter() - t0:.1f} 秒)")
    return 0


def _print_critique(crit, history: list, chosen: int, revisions: int | None = None) -> None:
    line = f"点検: {crit.score} 点（{crit.grade}）"
    if len(history) == 1 and revisions:
        line += "  直すべき点がなかったため、推敲はしませんでした"
    if len(history) > 1:
        steps = []
        for i, v in enumerate(history):
            name = "初稿" if v.get("stage") == "draft" else f"推敲 {i}"
            steps.append(f"{name} {v.get('score')} 点" + ("（採用）" if i == chosen else ""))
        line += "  " + " → ".join(steps)
    print(line)
    for c in crit.checks:
        print(f"  {CHECK_MARKS.get(c.status, '○')} {c.label}: {c.detail}")
        for f in c.findings[:5]:
            print(f"      - {f}")


LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def cmd_serve(args) -> int:
    try:
        import uvicorn

        from .server import ServerSettings, create_app
        from .server.app import LOCAL_HOSTS
    except ImportError as e:
        print(f"エラー: Web UI に必要なパッケージがありません（{e.name}）。"
              "pip install fastapi uvicorn python-multipart を実行してください。", file=sys.stderr)
        return 1
    if not 1 <= args.port <= 65535:
        print("エラー: ポート番号は 1〜65535 で指定してください", file=sys.stderr)
        return 2
    if args.workers < 1 or args.max_upload_mb < 1:
        print("エラー: --workers と --max-upload-mb は 1 以上で指定してください", file=sys.stderr)
        return 2
    hosts = list(LOCAL_HOSTS) + list(args.allow_host)
    if args.host not in LOOPBACK and args.host not in ("0.0.0.0", "::"):
        hosts.append(args.host)
    settings = ServerSettings(data_dir=Path(args.data_dir) if args.data_dir else None, workers=args.workers,
                              max_upload_mb=args.max_upload_mb, allowed_hosts=hosts, youtube=not args.no_youtube)
    if args.no_preview:
        settings.osmd_url = ""
    elif args.osmd_url:
        settings.osmd_url, settings.osmd_integrity = args.osmd_url, None
    app = create_app(settings)
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{'[' + shown + ']' if ':' in shown else shown}:{args.port}/"
    print(f"Music Score Maker の Web UI: {url}  （Ctrl+C で終了）")
    if args.host not in LOOPBACK:
        print("注意: この PC 以外からもアクセスできるアドレスで起動しています。認証はありません。"
              "信頼できるネットワークでだけ使ってください。", file=sys.stderr)
        if args.host in ("0.0.0.0", "::") and not args.allow_host:
            print("　　　他の端末から開くときは、その端末で使う Host 名（IP アドレスなど）を --allow-host で指定してください。",
                  file=sys.stderr)
    if not settings.osmd_url:
        print("楽譜プレビューは無効です（MusicXML をダウンロードして表示してください）。")
    if args.open:
        import threading
        import webbrowser

        threading.Timer(1.2, webbrowser.open, args=(url,)).start()
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    except KeyboardInterrupt:  # pragma: no cover
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # consoles without UTF-8 (cp932) must not crash on symbols
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = _build_parser().parse_args(argv)
    if args.command == "score":
        return cmd_score(args)
    if args.command == "arrange":
        return cmd_arrange(args)
    if args.command == "compose":
        return cmd_compose(args)
    if args.command == "serve":
        return cmd_serve(args)
    return cmd_analyze(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
