"""FastAPI app: the web UI and its JSON API.

  GET    /                                   web UI (Japanese single page)
  GET    /api/info                           instruments, notations, limits, Claude availability
  GET    /api/jobs                           recent jobs
  POST   /api/jobs                           new analysis: multipart ``file`` or ``url`` (+ ``options`` JSON);
                                             an uploaded analysis / arrangement JSON is opened directly
  GET    /api/jobs/{id}                      status, progress and (when done) the analysis and parts
  POST   /api/jobs/{id}/cancel               cancel a running job
  DELETE /api/jobs/{id}                      cancel and forget a job
  GET    /api/jobs/{id}/analysis.json        analysis result (msm-analysis/1)
  GET    /api/jobs/{id}/arrangement.json     arrangement (msm-arrangement/1)
  POST   /api/jobs/{id}/scores               build a score from part settings -> MusicXML for the preview
  POST   /api/jobs/{id}/scores/{sid}/edit    apply manual edits (the full edit list) to built score sid
  POST   /api/jobs/{id}/scores/{sid}/assist  ask Claude to adjust the (edited) score: edits to review and apply
  GET    /api/jobs/{id}/assists/{aid}        state of Claude's proposal (polled), the proposal when done
  POST   /api/jobs/{id}/assists/{aid}/cancel stop waiting for Claude's proposal
  GET    /api/jobs/{id}/scores/{sid}/{fmt}   download: musicxml | mxl | mid | json
  POST   /api/jobs/{id}/refinement           use the analysis with / without Claude's touch-up
  POST   /api/jobs/{id}/arrange              new Claude arrangement job (the user's Claude sign-in or API account)
  POST   /api/jobs/{id}/arrange/prompt       what would be sent to Claude (no API call)
  POST   /api/compose                        new Claude composition job: an original piece (plan → write → check
                                             → revise); ``plan_from`` = a new take on a composition's plan,
                                             ``inspired_by`` = in the mood of an analysed song
  POST   /api/compose/prompt                 what the composition's first request would send (no API call)

The server is meant for the local machine: it binds to 127.0.0.1, rejects foreign Host headers
(DNS rebinding) and requires the ``X-MSM-Client`` header on every state-changing request, so other
web sites cannot start analyses or paid Claude requests through the user's browser.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import __version__
from .jobs import MARKER, Job, JobManager

STATIC = Path(__file__).parent / "static"
CLIENT_HEADER = "x-msm-client"
OSMD_URL = "https://cdn.jsdelivr.net/npm/opensheetmusicdisplay@3.0.0/build/opensheetmusicdisplay.min.js"
OSMD_INTEGRITY = "sha256-kZszvcDoFC3sX10cWWU17WVKBER7ycYJ8ZXFkH3dVFQ="
# Playback capture: the browser records what a tab plays (getDisplayMedia) and uploads it for analysis.
# YouTube videos are played with YouTube's own embedded player (IFrame Player API); nothing is downloaded.
YOUTUBE_API_URL = "https://www.youtube.com/iframe_api"
YOUTUBE_EMBED_ORIGIN = "https://www.youtube-nocookie.com"  # privacy-enhanced embeds
YOUTUBE_ID = re.compile(r"[A-Za-z0-9_-]{11}")
CAPTURE_EXTENSIONS = {".webm", ".ogg", ".opus", ".m4a", ".mp4", ".wav"}  # what MediaRecorder writes
CAPTURE_MAX_SECONDS = 15 * 60
LOCAL_HOSTS = ["127.0.0.1", "localhost", "::1", "[::1]"]
ANALYSIS_OPTION_KEYS = {"separation", "transcription", "melody_engine", "drums", "time_signature", "bpm", "key",
                        "chord_vocabulary", "offset", "duration"}
BAD_DATA = (KeyError, TypeError, ValueError, AttributeError, IndexError)  # malformed uploaded JSON
SCORE_FORMATS = {"musicxml": (".musicxml", "application/vnd.recordare.musicxml+xml"),
                 "mxl": (".mxl", "application/vnd.recordare.musicxml"),
                 "mid": (".mid", "audio/midi"),
                 "json": (".json", "application/json")}


@dataclass
class ServerSettings:
    data_dir: Path | None = None  # job folders (default: <temp>/msm-web)
    workers: int = 1
    max_upload_mb: int = 300
    allowed_hosts: list[str] = field(default_factory=lambda: list(LOCAL_HOSTS))
    osmd_url: str = OSMD_URL  # score preview library ("" disables the preview)
    osmd_integrity: str | None = OSMD_INTEGRITY
    youtube: bool = True  # play YouTube videos in the page for playback capture (loads YouTube's player)
    inline_jobs: bool = False  # run jobs in the request (tests)
    analyze_fn: Callable | None = None  # defaults to msm.analysis.pipeline.analyze
    generator_factory: Callable | None = None  # ArrangeOptions / RefineOptions -> generator (tests)
    claude_refine: bool = True  # touch up every analysis with Claude unless the request says otherwise
    claude_review: bool = True  # ask Claude at the analysis' check points (instruments, tempo / meter) by default


# ----------------------------------------------------------------------------- request bodies
class PartBody(BaseModel):
    id: str = ""
    source: str
    instrument: str
    notation: str
    name: str = ""
    tuning: str | None = None
    capo: int = 0
    octave_shift: int = 0
    transpose: int = 0
    difficulty: int = 3
    enabled: bool = True
    as_written: bool = False
    lower_source: str | None = None


class RefinementBody(BaseModel):
    use: Literal["refined", "original"]


class ScoreBody(BaseModel):
    parts: list[PartBody]
    title: str = Field("", max_length=200)
    composer: str = Field("", max_length=200)
    arranger: str = Field("", max_length=200)
    transpose: int = 0
    difficulty: int | None = None
    chord_symbols: str = "auto"
    chord_diagrams: bool = True
    auto_capo: bool = False


class EditBody(BaseModel):
    ops: list[dict[str, Any]] = Field(default_factory=list, max_length=5000)


class AssistBody(BaseModel):
    instruction: str = Field(..., max_length=1000)
    ops: list[dict[str, Any]] = Field(default_factory=list, max_length=5000)  # the editor's edit list
    parts: list[str] = Field(default_factory=list, max_length=50)  # parts Claude may change (empty = all)
    from_bar: int | None = Field(None, ge=1)
    to_bar: int | None = Field(None, ge=1)
    effort: Literal["low", "medium", "high"] = "medium"


class ComposeBody(BaseModel):
    theme: str = Field("", max_length=2000)
    genre: str = Field("", max_length=100)
    ensemble: str = Field("", max_length=50)
    instruments: list[str] = Field(default_factory=list, max_length=12)
    measures: int = 32
    key: str = Field("", max_length=10)
    tempo: float | None = None
    time_signature: str = Field("", max_length=10)
    difficulty: int = 3
    lyrics_mode: str = Field("none", max_length=10)
    lyrics: str = Field("", max_length=4000)
    motif: str = Field("", max_length=600)
    effort: str = "high"
    model: str | None = Field(None, max_length=100)
    revisions: int = 1
    max_repairs: int = 1
    plan_from: str | None = Field(None, max_length=20)  # a composition job: write its plan anew
    inspired_by: str | None = Field(None, max_length=20)  # an analysis job: compose in its mood


class ArrangeBody(BaseModel):
    instruction: str = Field("", max_length=2000)
    instruments: list[str] = Field(default_factory=list)
    difficulty: int = 3
    style: str = Field("", max_length=200)
    max_measures: int | None = None
    effort: str = "high"
    model: str | None = Field(None, max_length=100)
    max_repairs: int = 1


# ----------------------------------------------------------------------------- helpers
def safe_filename(name: str, default: str = "upload") -> str:
    """A plain file name: no folders, no characters Windows forbids, at most 120 characters."""
    base = re.split(r"[\\/]", name or "")[-1]
    base = re.sub(r'[\x00-\x1f<>:"|?*]', "_", base).strip(" .")
    if not base:
        return default
    if len(base) > 120:
        stem, dot, ext = base.rpartition(".")
        base = (stem[: 120 - len(ext) - 1] + "." + ext) if dot and len(ext) <= 10 else base[:120]
    return base


def coerce_analysis_options(raw: dict) -> dict:
    """Form values -> AnalysisOptions fields (numbers, booleans); empty values mean the default."""
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        if k in ("bpm", "offset", "duration"):
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{k} には数値を指定してください") from None
        elif k == "drums":
            v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "on", "yes")
        elif not isinstance(v, str):
            raise ValueError(f"{k} の指定が不正です")
        out[k] = v
    return out


def demucs_status() -> dict:
    """Whether Demucs is installed and its weights are cached (without importing torch).

    With ``separation=auto`` an installed Demucs downloads its pretrained weights on first use;
    the UI says so before the user starts an analysis.
    """
    from ..analysis.separation import demucs_available

    if not demucs_available():
        return {"installed": False, "weights_cached": False}
    hub = os.environ.get("TORCH_HOME")
    hub = Path(hub) / "hub" if hub else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "torch" / "hub"
    ckpt = hub / "checkpoints"
    return {"installed": True, "weights_cached": ckpt.is_dir() and any(ckpt.glob("*.th"))}


def _error(status: int, message: str):
    raise HTTPException(status_code=status, detail=message)


def _job(request: Request, jid: str) -> Job:
    job = request.app.state.jobs.get(jid)
    if job is None:
        _error(404, "ジョブが見つかりません（サーバーを再起動すると以前のジョブは消えます）")
    return job


def _done_job(request: Request, jid: str) -> Job:
    job = _job(request, jid)
    if job.status != "done" or job.result is None:
        _error(409, "まだ解析が終わっていません" if job.active else "このジョブには結果がありません")
    return job


def instrument_catalog() -> list[dict]:
    from ..instruments import INSTRUMENTS, NOTATION_LABELS
    from ..theory import note_name

    out = []
    for inst in INSTRUMENTS.values():
        lo, hi = inst.playable_range() if inst.is_fretted else inst.range
        out.append({"id": inst.id, "name": inst.name, "family": inst.family, "notations": list(inst.notations),
                    "notation_labels": {n: NOTATION_LABELS.get(n, n) for n in inst.notations},
                    "default_notation": inst.default_notation, "fretted": inst.is_fretted,
                    "range": [note_name(lo), note_name(hi)], "max_polyphony": inst.max_polyphony,
                    "tunings": [{"id": t.id, "name": t.name, "label": t.label()} for t in inst.tunings]})
    return out


def analysis_view(res) -> dict:
    """What the UI shows about an analysis (compact; the full result is /analysis.json)."""
    from ..analysis.pipeline import INSTRUMENT_NAMES
    from ..arrange.context import measure_count, song_title
    from ..arrange.text import chord_label, fmt_quarters
    from ..score.notation import MeterContext
    from ..theory import note_name

    bar = MeterContext.of(res.grid.time_signature).bar
    measures = measure_count(res)
    chords = []
    for b in range(measures):
        start, end = b * bar, (b + 1) * bar
        row, last = [], None
        for c in res.chord_chart:
            if c.tick + c.dur <= start or c.tick >= end:
                continue
            label = chord_label(c.chord, res.key)
            if label != last:
                row.append([fmt_quarters(max(c.tick, start) - start), label])
                last = label
        chords.append(row)
    tracks = []
    for t in res.tracks:
        pitches = [n.pitch for n in t.q_notes]
        info = t.instrument_info or {}
        inst = None
        if t.instrument:
            inst = {"family": t.instrument, "name": INSTRUMENT_NAMES.get(t.instrument, t.instrument),
                    "by": info.get("by", ""), "confidence": info.get("confidence"),
                    "probs": {k: round(float(v), 3) for k, v in sorted((info.get("probs") or {}).items(),
                                                                         key=lambda kv: -kv[1])[:3]}}
        tracks.append({"name": t.name, "kind": t.kind, "label": t.label or t.name, "derived": t.derived,
                       "engine": t.engine, "count": len(t.q_drum_hits) if t.kind == "drums" else len(t.q_notes),
                       "range": [note_name(min(pitches)), note_name(max(pitches))] if pitches else None,
                       "polyphony": round(float(t.stats.mean_polyphony or 0), 2), "instrument": inst})
    src = res.source or {}
    return {"title": song_title(res), "source": {k: src[k] for k in ("type", "name", "title", "url") if k in src},
            "duration": round(float(res.duration), 2), "tempo": round(float(res.grid.quarter_tempo), 1),
            "time_signature": str(res.time_signature), "measures": measures,
            "key": {"name": res.key.name, "japanese": res.key.japanese_name,
                    "confidence": round(float(res.key_confidence), 3),
                    "candidates": [k for k, _ in res.key_candidates[:4]]},
            "confidence": res.confidence(),
            "chords": chords, "has_chords": any(c.chord is not None for c in res.chord_chart), "tracks": tracks,
            "separation": (res.separation or {}).get("engine"), "warnings": list(res.warnings),
            **({"review": res.review} if res.review else {})}


def claude_info(settings: "ServerSettings") -> dict:
    """How Claude is reached (no account details): the backend, the sign-in state, the API key's presence."""
    from ..arrange.assist import MAX_BARS
    from ..arrange.claude import DEFAULT_MODEL, EFFORTS
    from ..arrange.login import claude_backend, login_status

    backend = claude_backend()
    login = login_status() if backend == "login" and settings.generator_factory is None else None
    if settings.generator_factory is not None:  # tests: a fake generator stands in for Claude
        ready = True
    elif backend == "login":
        ready = bool(login and login["found"] and login["logged_in"] is not False)
    elif backend == "api":
        ready = importlib.util.find_spec("anthropic") is not None
    else:
        ready = False
    return {"backend": backend, "ready": ready, "login": login,
            "sdk": importlib.util.find_spec("anthropic") is not None,
            "api_key_env": "ANTHROPIC_API_KEY" in os.environ, "model": DEFAULT_MODEL, "efforts": list(EFFORTS),
            "refine_default": settings.claude_refine, "review_default": settings.claude_review,
            "assist_max_bars": MAX_BARS}


def compose_info() -> dict:
    """Choices of the composer form."""
    from ..arrange.arrangement import TIME_SIGNATURES
    from ..compose.composer import MAX_REVISIONS
    from ..compose.request import (DEFAULT_MEASURES, ENSEMBLES, GENRES, LYRICS_MODES, MAX_MEASURES, MAX_TEMPO,
                                   MIN_MEASURES, MIN_TEMPO)

    return {"genres": [{"id": k, "label": v[0], "text": v[1]} for k, v in GENRES.items()],
            "ensembles": [{"id": k, "label": v[0], "instruments": list(v[1])} for k, v in ENSEMBLES.items()],
            "lyrics_modes": LYRICS_MODES, "time_signatures": list(TIME_SIGNATURES),
            "measures": {"min": MIN_MEASURES, "max": MAX_MEASURES, "default": DEFAULT_MEASURES},
            "tempo": {"min": MIN_TEMPO, "max": MAX_TEMPO}, "max_revisions": MAX_REVISIONS}


def composition_view(job: Job) -> dict | None:
    """The composer's notes for the UI: plan (song map), checks, versions. Types are normalised (the
    arrangement may come from a hand-edited file)."""
    from ..compose import CompositionPlan, ComposeRequest, Critique, sung_lyrics
    from ..compose.request import ENSEMBLES, GENRES

    meta = job.arrangement.meta if isinstance(job.arrangement.meta, dict) else {}
    comp = meta.get("composition")
    if not isinstance(comp, dict):
        return None
    res = job.result
    plan = CompositionPlan.from_dict(comp["plan"]).to_dict() if isinstance(comp.get("plan"), dict) else None
    crit = Critique.from_dict(comp["critique"]).to_dict() if isinstance(comp.get("critique"), dict) else None
    req = ComposeRequest.from_dict(comp.get("request") if isinstance(comp.get("request"), dict) else {})
    history = []
    for h in comp.get("history") or []:
        if isinstance(h, dict):
            history.append({"version": h.get("version") if isinstance(h.get("version"), int) else len(history) + 1,
                            "stage": str(h.get("stage") or ""),
                            "score": h.get("score") if isinstance(h.get("score"), (int, float)) else None,
                            "grade": str(h.get("grade") or ""), "notes": str(h.get("notes") or ""),
                            "warnings": [str(w) for w in h.get("warnings") or [] if isinstance(w, str)]})
    chosen = comp.get("chosen") if isinstance(comp.get("chosen"), int) else len(history) - 1
    request = req.to_dict()
    request.pop("inspiration", None)
    request.update(genre_label=req.genre_label or "おまかせ", ensemble_label=req.ensemble_label,
                   instrument_ids=req.instrument_ids(), has_lyrics=bool(req.lyrics.strip()))
    insp = req.inspiration.get("title") if isinstance(req.inspiration.get("title"), str) else ""
    ts = res.grid.time_signature
    revisions = comp.get("revisions") if isinstance(comp.get("revisions"), int) else None
    return {"plan": plan, "critique": crit, "history": history, "chosen": chosen, "revisions": revisions,
            "notes": str(comp.get("notes") or ""), "request": request, "inspiration": insp,
            "sung_lyrics": [{"section": s, "text": t} for s, t in sung_lyrics(res)],
            "inspiration_facts": [str(f) for f in req.inspiration.get("facts") or [] if isinstance(f, str)],
            "sections": [dict(s) for s in res.sections],
            "seconds_per_bar": ts.quarters_per_bar * 60.0 / res.grid.quarter_tempo if res.grid.quarter_tempo else None,
            "genres": {k: v[0] for k, v in GENRES.items()}, "ensembles": {k: v[0] for k, v in ENSEMBLES.items()}}


def refinement_view(job: Job) -> dict | None:
    """Claude's touch-up for the UI: what it changed and which version of the analysis is in use."""
    st = job.refine.get("state")
    if not st:
        return None
    out: dict[str, Any] = {"state": st, "error": job.refine.get("error")}
    refined = job.result if st == "applied" else job.refine.get("refined")
    if refined is not None and refined.refinement:
        r = refined.refinement
        out.update({"summary": r.get("summary", ""), "changes": r.get("changes", []), "model": r.get("model"),
                    "backend": r.get("backend")})
    return out


def parts_view(job: Job) -> list[dict]:
    from ..instruments import NOTATION_LABELS, get_instrument

    if job.parts is not None:  # an arrangement: its own parts
        out = []
        for p in job.parts:
            d = p.to_dict()
            d.update(instrument_name=get_instrument(p.instrument).name,
                     notation_label=NOTATION_LABELS.get(p.notation, p.notation),
                     reason="Claude の作曲" if job.kind == "composition" else "Claude の編曲",
                     recommended=True, in_range_ratio=1.0)
            out.append(d)
        return out
    return [s.to_dict() for s in job.result.part_suggestions()]


def job_view(job: Job) -> dict:
    d = job.summary()
    if job.status == "done" and job.result is not None:
        d["analysis"] = analysis_view(job.result)
        d["parts"] = parts_view(job)
        d["sources"] = [{"name": t.name, "kind": t.kind, "label": t.label or t.name} for t in job.result.tracks]
        if d["analysis"]["has_chords"]:  # a chord chart part reads the chord progression itself
            d["sources"].append({"name": "chords", "kind": "chords", "label": "コード進行"})
    refinement = refinement_view(job)
    if refinement is not None:
        d["refinement"] = refinement
    if job.arrangement is not None:
        a = job.arrangement
        request = a.meta.get("request")  # may come from a hand-edited file: pass on only sane types
        attempts = a.meta.get("attempts")
        d["arrangement"] = {"title": a.title, "summary": a.summary, "warnings": job.warnings, "usage": job.usage,
                            "model": str(a.meta.get("model") or "") or None,
                            "request": _clean_request(request) if isinstance(request, dict) else None,
                            "attempts": attempts if isinstance(attempts, int) else None}
        if job.kind == "composition" and job.result is not None:
            comp = composition_view(job)
            if comp is not None:
                d["composition"] = comp
    return d


def _clean_request(r: dict) -> dict:
    instruments = r.get("instruments")
    difficulty = r.get("difficulty")
    return {"instruction": str(r.get("instruction") or ""), "style": str(r.get("style") or ""),
            "instruments": [str(i) for i in instruments] if isinstance(instruments, list) else [],
            "difficulty": difficulty if isinstance(difficulty, int) else None,
            "max_measures": r.get("max_measures") if isinstance(r.get("max_measures"), int) else None}


def clean_title(text: str | None, limit: int = 200) -> str:
    """A one-line title typed by the user or taken from the video (control characters removed)."""
    return " ".join(re.sub(r"[\x00-\x1f\x7f]", " ", str(text or "")).split())[:limit]


def _ascii_safe(text: str) -> str:
    return re.sub(r"[^\w.\- ]", "_", text, flags=re.ASCII).strip() or "score"


# ----------------------------------------------------------------------------- app
def create_app(settings: ServerSettings | None = None) -> FastAPI:
    settings = settings or ServerSettings()
    root = Path(settings.data_dir) if settings.data_dir else Path(tempfile.gettempdir()) / "msm-web"
    jobs = JobManager(root, workers=settings.workers, inline=settings.inline_jobs)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        jobs.cleanup_stale()
        yield
        jobs.shutdown()

    app = FastAPI(title="Music Score Maker", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.state.jobs = jobs
    app.state.settings = settings
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts) + ["testserver"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.url.path.startswith("/api/") \
                and request.headers.get(CLIENT_HEADER) != "1":
            return JSONResponse({"detail": "このリクエストは Music Score Maker の画面からのみ受け付けます"},
                                status_code=403)
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # ------------------------------------------------------------------ page
    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        for asset in ("player.js", "editor.js", "app.js", "compose.js", "style.css"):  # content-versioned
            digest = hashlib.sha256((STATIC / asset).read_bytes()).hexdigest()[:12]
            html = html.replace(f'"/static/{asset}"', f'"/static/{asset}?v={digest}"')
        script, cdn = "", ""
        if settings.osmd_url:
            integrity = f' integrity="{settings.osmd_integrity}"' if settings.osmd_integrity else ""
            script = f'<script src="{settings.osmd_url}"{integrity} crossorigin="anonymous" defer></script>'
            m = re.match(r"^(https?://[^/]+)", settings.osmd_url)
            cdn = f" {m.group(1)}" if m else ""
        html = html.replace("<!--OSMD-->", script)
        yt_script, frames = "", "'none'"
        if settings.youtube:  # YouTube's player script and its privacy-enhanced embed frame
            yt_script = " " + re.match(r"^https://[^/]+", YOUTUBE_API_URL).group(0)
            frames = YOUTUBE_EMBED_ORIGIN
        csp = (f"default-src 'self'; script-src 'self'{cdn}{yt_script}; style-src 'self' 'unsafe-inline'; "
               "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; media-src 'self' blob:; "
               f"frame-src {frames}; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
        return HTMLResponse(html, headers={"Content-Security-Policy": csp, "Cache-Control": "no-store"})

    # ------------------------------------------------------------------ info
    @app.get("/api/info")
    def info() -> dict:
        from ..analysis.separation import METHODS as SEPARATION_METHODS
        from ..arrange.prompt import DIFFICULTY_GUIDE
        from ..instruments import NOTATION_LABELS

        return {"version": __version__, "instruments": instrument_catalog(), "notations": NOTATION_LABELS,
                "separation": list(SEPARATION_METHODS),
                "demucs": demucs_status(),
                "difficulty": {k: {"label": lab, "text": text} for k, (lab, text) in DIFFICULTY_GUIDE.items()},
                "max_upload_mb": settings.max_upload_mb, "preview": bool(settings.osmd_url),
                "capture": {"max_seconds": CAPTURE_MAX_SECONDS, "youtube": settings.youtube,
                            "youtube_api": YOUTUBE_API_URL if settings.youtube else None,
                            "youtube_embed": YOUTUBE_EMBED_ORIGIN if settings.youtube else None},
                "claude": claude_info(settings), "compose": compose_info()}

    # ------------------------------------------------------------------ jobs
    @app.get("/api/jobs")
    def list_jobs() -> list[dict]:
        return [j.summary() for j in jobs.list()]

    @app.post("/api/jobs")
    async def create_job(file: UploadFile | None = File(None), url: str | None = Form(None),
                         options: str | None = Form(None), origin: str | None = Form(None),
                         title: str | None = Form(None), youtube_id: str | None = Form(None)) -> dict:
        from ..analysis.pipeline import AnalysisError, AnalysisOptions
        from ..audio.fetch import FetchError, validate_url
        from ..audio.io import AUDIO_EXTENSIONS, MIDI_EXTENSIONS

        if origin not in (None, "", "file", "capture"):
            _error(400, "入力の種類（origin）が不正です")
        has_file = file is not None and bool(file.filename)
        if origin == "capture" and not has_file:
            _error(400, "取り込んだ音声がありません")
        if has_file == bool(url and url.strip()):
            _error(400, "ファイルか URL のどちらか一方を指定してください")
        try:
            raw = json.loads(options) if options else {}
            if not isinstance(raw, dict):
                raise ValueError
        except ValueError:
            _error(400, "解析オプションの形式が不正です")
        refine = raw.pop("claude_refine", None)
        refine = settings.claude_refine if refine is None else refine in (True, "true", "1", 1, "on")
        review = raw.pop("claude_review", None)
        review = settings.claude_review if review is None else review in (True, "true", "1", 1, "on")
        unknown = set(raw) - ANALYSIS_OPTION_KEYS
        if unknown:
            _error(400, f"未対応の解析オプションです: {', '.join(sorted(unknown))}")
        try:
            opts = AnalysisOptions.from_dict(coerce_analysis_options(raw))
            opts.validate()
        except (AnalysisError, TypeError, ValueError) as e:
            _error(400, str(e))

        if origin == "capture":
            return await _start_capture(file, opts, title, youtube_id, refine, review)
        if has_file:
            name = safe_filename(file.filename)
            suffix = Path(name).suffix.lower()
            if suffix == ".json":
                return await _open_json(file, name)
            if suffix not in AUDIO_EXTENSIONS | MIDI_EXTENSIONS:
                _error(400, f"対応していないファイル形式です: {suffix or '（拡張子なし）'}"
                            "（音声・動画・MIDI、または解析結果／編曲の JSON）")
            job = jobs.new_job("analysis", Path(name).stem)
            path = job.dir / name
            try:
                await _save_upload(file, path, settings.max_upload_mb)
            except HTTPException:
                jobs.delete(job.id)
                raise
            source = str(path)
        else:
            try:
                source = validate_url(url, allow_private=False)
            except FetchError as e:
                _error(400, str(e))
            job = jobs.new_job("analysis", source)
        _start_analysis(job, source, opts, refine=refine, review=review)
        return job.summary()

    async def _start_capture(file: UploadFile, opts, title: str | None, youtube_id: str | None,
                             refine: bool = False, review: bool = False) -> dict:
        """Audio the browser recorded while a tab played (YouTube in this page, or another tab).

        The recording is only kept while it is analysed: it is deleted afterwards and is never served.
        """
        suffix = Path(safe_filename(file.filename)).suffix.lower()
        if suffix not in CAPTURE_EXTENSIONS:
            _error(400, f"取り込んだ音声の形式に対応していません: {suffix or '（拡張子なし）'}")
        vid = (youtube_id or "").strip()
        if vid and not YOUTUBE_ID.fullmatch(vid):
            _error(400, "YouTube の動画 ID が不正です")
        song = clean_title(title)
        info = {"type": "capture", "name": song or "再生中の音"}
        if song:
            info["title"] = song
        if vid:
            info["url"] = f"https://www.youtube.com/watch?v={vid}"
        opts.trim_silence = True  # the silence before pressing play and after the song ended
        job = jobs.new_job("analysis", song or "再生中の音")
        path = job.dir / f"capture{suffix}"
        try:
            await _save_upload(file, path, settings.max_upload_mb)
        except HTTPException:
            jobs.delete(job.id)
            raise
        _start_analysis(job, str(path), opts, source_info=info, discard_input=True, refine=refine, review=review)
        return job.summary()

    async def _save_upload(file: UploadFile, path: Path, limit_mb: int) -> None:
        size, limit = 0, limit_mb * 1024 * 1024
        with path.open("wb") as f:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    f.close()
                    path.unlink(missing_ok=True)
                    _error(413, f"ファイルが大きすぎます（上限 {limit_mb} MB）")
                f.write(chunk)
        if size == 0:
            _error(400, "ファイルが空です")

    async def _open_json(file: UploadFile, name: str) -> dict:
        from ..analysis.pipeline import RESULT_FORMAT, AnalysisError, AnalysisResult
        from ..arrange.arrangement import ARRANGEMENT_FORMAT, Arrangement, arrangement_result, compile_arrangement
        from ..arrange.context import song_title

        data = await file.read(64 * 1024 * 1024 + 1)
        if len(data) > 64 * 1024 * 1024:
            _error(413, "JSON ファイルが大きすぎます（上限 64 MB）")
        try:
            d = json.loads(data.decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError):
            _error(400, "JSON として読めませんでした")
        fmt = d.get("format") if isinstance(d, dict) else None
        if fmt == RESULT_FORMAT:
            try:
                res = AnalysisResult.from_dict(d)
            except (AnalysisError, *BAD_DATA) as e:
                _error(400, f"解析結果 JSON を読み込めませんでした: {e or e.__class__.__name__}")
            job = jobs.new_job("analysis", song_title(res))
            job.result = res
            return jobs.finish(job, "解析結果を読み込みました").summary()
        if fmt == ARRANGEMENT_FORMAT:
            try:
                arr = Arrangement.from_dict(d)
                meta = arr.meta if isinstance(arr.meta, dict) else {}
                request = meta.get("request") if isinstance(meta.get("request"), dict) else {}
                level = request.get("difficulty")
                level = min(5, max(1, level)) if isinstance(level, int) else 3
                compiled = compile_arrangement(arr, difficulty=level)
                if compiled.usable:
                    source = meta.get("source") if isinstance(meta.get("source"), dict) else {}
                    result, parts = arrangement_result(arr, compiled, source)
            except BAD_DATA as e:
                _error(400, f"編曲 JSON を読み込めませんでした: {e or e.__class__.__name__}")
            if not compiled.usable:
                _error(400, "編曲 JSON に楽譜にできるパートがありません: " + " / ".join(compiled.errors[:3]))
            song = str(source.get("title") or Path(name).stem)
            if meta.get("kind") == "composition" and isinstance(meta.get("composition"), dict):
                from ..compose import recheck

                try:
                    _, crit, _, _ = recheck(arr)
                    meta["composition"]["critique"] = crit.to_dict()
                except BAD_DATA:
                    pass
                job = jobs.new_job("composition", arr.title or song)
            else:
                job = jobs.new_job("arrangement", f"{song}（{arr.title}）" if arr.title else song)
            job.result, job.parts = result, parts
            usage = meta.get("usage")
            job.arrangement, job.warnings = arr, compiled.problems
            job.usage = dict(usage) if isinstance(usage, dict) else {}
            return jobs.finish(job, "編曲データを読み込みました").summary()
        _error(400, "Music Score Maker の解析結果（msm-analysis/1）または編曲（msm-arrangement/1）の JSON ではありません")

    def _refine(j: Job, res) -> None:
        """Claude's touch-up of a finished analysis; a failure keeps the analysis as it is."""
        from ..arrange import ArrangeError, RefineOptions, claude_backend, login_status, refine_analysis

        if claude_backend() == "off":
            j.refine = {"state": "skipped", "error": "Claude は無効になっています（MSM_CLAUDE_BACKEND=off）"}
            return
        opts = RefineOptions()
        if settings.generator_factory is None:
            if opts.backend == "login":
                st = login_status()
                if not st["found"] or st["logged_in"] is False:
                    from ..arrange.login import NO_CLI, NOT_SIGNED_IN

                    j.refine = {"state": "skipped", "error": NO_CLI if not st["found"] else NOT_SIGNED_IN}
                    return
        report = jobs.progress_fn(j)
        report("Claude で解析結果を手直ししています…", 0.96)
        try:
            gen = settings.generator_factory(opts) if settings.generator_factory else None
            out = refine_analysis(res, opts, generator=gen, progress=lambda m: report(m))
        except ArrangeError as e:
            j.refine = {"state": "failed", "error": str(e)}
            return
        j.unrefined, j.result = res, out.result
        j.refine = {"state": "applied"}

    def _reviewer(j: Job, title: str):
        """Claude for the analysis' check points: (reviewer, None) or (None, why Claude is not asked)."""
        from ..arrange.login import NO_CLI, NOT_SIGNED_IN, claude_backend, login_status
        from ..arrange.review import ClaudeReviewer, ReviewOptions

        opts = ReviewOptions()
        if settings.generator_factory is None:
            if claude_backend() == "off":
                return None, "Claude は無効になっています（MSM_CLAUDE_BACKEND=off）"
            if opts.backend == "login":
                st = login_status()
                if not st["found"] or st["logged_in"] is False:
                    return None, NO_CLI if not st["found"] else NOT_SIGNED_IN
        make = (lambda: settings.generator_factory(opts)) if settings.generator_factory else None
        report = jobs.progress_fn(j)
        return ClaudeReviewer(opts, progress=lambda m: report(m), title=title, make=make), None

    def _start_analysis(job: Job, source: str, opts, source_info: dict | None = None,
                        discard_input: bool = False, refine: bool = False, review: bool = False) -> None:
        import inspect

        from ..analysis.pipeline import AnalysisError, analyze
        from ..arrange.context import song_title
        from ..audio.fetch import FetchError
        from ..audio.io import AudioLoadError
        from ..audio.midi_io import MidiLoadError

        fn = settings.analyze_fn or analyze
        try:
            params = inspect.signature(fn).parameters
            takes_reviewer = "reviewer" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            takes_reviewer = False

        from ..audio.io import MIDI_EXTENSIONS

        is_midi = Path(source).suffix.lower() in MIDI_EXTENSIONS  # a MIDI file names its instruments and tempo

        def work(j: Job) -> None:
            extra, skipped = {}, None
            if review and takes_reviewer and not is_midi:
                reviewer, skipped = _reviewer(j, str((source_info or {}).get("title") or ""))
                if reviewer is not None:
                    extra["reviewer"] = reviewer
            res = fn(source, opts, jobs.progress_fn(j), work_dir=j.dir, **extra)
            if skipped and not res.review and any(t.kind != "drums" for t in res.tracks) \
                    and (res.source or {}).get("type") != "midi":
                res.review = {"steps": [], "skipped": skipped}
            if source_info is not None:  # where the audio came from (a capture has no file name of its own)
                res.source = dict(source_info)
            j.result = res
            j.title = song_title(res)
            if refine and any(t.kind != "drums" for t in res.tracks):
                _refine(j, res)
            j.message = "解析完了"

        cleanup = (lambda: Path(source).unlink(missing_ok=True)) if discard_input else None
        jobs.run(job, work, (AnalysisError, AudioLoadError, FetchError, MidiLoadError, ValueError), cleanup=cleanup)

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str, request: Request) -> dict:
        return job_view(_job(request, jid))

    @app.post("/api/jobs/{jid}/cancel")
    def cancel_job(jid: str, request: Request) -> dict:
        _job(request, jid)
        return jobs.cancel(jid).summary()

    @app.delete("/api/jobs/{jid}")
    def delete_job(jid: str, request: Request) -> dict:
        _job(request, jid)
        jobs.delete(jid)
        return {"deleted": jid}

    @app.post("/api/jobs/{jid}/refinement")
    def use_refinement(jid: str, body: RefinementBody, request: Request) -> dict:
        job = _done_job(request, jid)
        if job.unrefined is None:
            _error(409, "この解析には Claude の手直しがありません")
        refined = job.result if job.refine.get("state") == "applied" else job.refine.get("refined")
        if body.use == "original" and job.refine.get("state") == "applied":
            job.refine = {"state": "original", "refined": job.result}
            job.result = job.unrefined
        elif body.use == "refined" and job.refine.get("state") == "original":
            job.result = refined
            job.refine = {"state": "applied"}
        return job_view(job)

    @app.get("/api/jobs/{jid}/analysis.json")
    def download_analysis(jid: str, request: Request) -> Response:
        job = _done_job(request, jid)
        body = json.dumps(job.result.to_dict(), ensure_ascii=False, indent=1)
        return _attachment(body.encode("utf-8"), f"{job.title}.analysis.json", "application/json")

    @app.get("/api/jobs/{jid}/arrangement.json")
    def download_arrangement(jid: str, request: Request) -> Response:
        job = _done_job(request, jid)
        if job.arrangement is None:
            _error(404, "このジョブは編曲ではありません")
        body = json.dumps(job.arrangement.to_dict(), ensure_ascii=False, indent=1)
        return _attachment(body.encode("utf-8"), f"{job.title}.arrangement.json", "application/json")

    # ------------------------------------------------------------------ scores
    @app.post("/api/jobs/{jid}/scores")
    def build(jid: str, body: ScoreBody, request: Request) -> dict:
        from ..analysis.parts import PartConfig
        from ..score import ScoreError, ScoreOptions, build_score

        job = _done_job(request, jid)
        parts = [PartConfig.from_dict(p.model_dump()) for p in body.parts]
        for i, p in enumerate(parts):
            p.id = re.sub(r"[^A-Za-z0-9_-]", "", p.id) or f"p{i + 1}"
        seen: set[str] = set()
        for i, p in enumerate(parts):
            if p.id in seen:
                p.id = f"{p.id}_{i + 1}"
            seen.add(p.id)
        opts = ScoreOptions(title=body.title.strip() or job.title, composer=body.composer.strip(),
                            arranger=body.arranger.strip(), transpose=body.transpose, difficulty=body.difficulty,
                            chord_symbols=body.chord_symbols, chord_diagrams=body.chord_diagrams,
                            auto_capo=body.auto_capo)
        try:
            score = build_score(job.result, parts, opts)
        except (ScoreError, ValueError, KeyError) as e:
            _error(400, str(e).strip("\"'"))
        sid = jobs.store_score(job, score)
        return _score_view(job, sid, score, sid)

    def _edited_score(job: Job, sid: str, ops: list):
        """The built score ``sid`` with the edit list ``ops`` applied (the built score itself when empty)."""
        from ..score.edit import EditError, apply_edits

        base = job.scores.get(sid)
        if base is None or base.edits:
            _error(404, "編集元の楽譜が見つかりません（もう一度「楽譜を作成」してください）")
        if not ops:
            return base
        origin, start = base, 0
        prev = job.scores.get(job.edited.get(sid, ""))
        if prev is not None and prev.edits == ops[:len(prev.edits)]:
            origin, start = prev, len(prev.edits)  # only the new operations need applying
        try:
            return apply_edits(origin, ops, start=start)
        except EditError as e:
            _error(400, str(e))

    @app.post("/api/jobs/{jid}/scores/{sid}/edit")
    def edit(jid: str, sid: str, body: EditBody, request: Request) -> dict:
        """``ops`` is the whole edit list from the built score ``sid`` (undo = send a shorter list)."""
        job = _done_job(request, jid)
        score = _edited_score(job, sid, body.ops)
        if not body.ops:
            return _score_view(job, sid, score, sid)
        return _score_view(job, jobs.store_score(job, score, base=sid), score, sid)

    # ------------------------------------------------------------------ Claude in the score editor
    def _claude_unavailable() -> str | None:
        """Why Claude cannot be asked right now (None: it can)."""
        from ..arrange.login import NO_CLI, NOT_SIGNED_IN, claude_backend, login_status

        if settings.generator_factory is not None:  # tests: a fake generator stands in for Claude
            return None
        backend = claude_backend()
        if backend == "off":
            return "Claude は無効になっています（MSM_CLAUDE_BACKEND=off）"
        if backend == "login":
            st = login_status()
            if not st["found"]:
                return NO_CLI
            if st["logged_in"] is False:
                return NOT_SIGNED_IN
        return None

    @app.post("/api/jobs/{jid}/scores/{sid}/assist")
    def start_assist(jid: str, sid: str, body: AssistBody, request: Request) -> dict:
        """Ask Claude for edits that do what ``instruction`` says; poll ``/assists/{id}`` for the proposal."""
        from ..arrange import ArrangeError
        from ..arrange.assist import AssistOptions, AssistRequest, propose_edits

        job = _done_job(request, jid)
        score = _edited_score(job, sid, body.ops)
        req = AssistRequest(body.instruction, list(dict.fromkeys(body.parts)), body.from_bar, body.to_bar)
        try:
            req.validate(score)
        except ValueError as e:
            _error(400, str(e))
        problem = _claude_unavailable()
        if problem:
            _error(409, problem)
        opts = AssistOptions(effort=body.effort)
        task = jobs.new_assist(job, sid, len(body.ops))

        def work(say) -> dict:
            gen = settings.generator_factory(opts) if settings.generator_factory else None
            return propose_edits(score, req, opts, generator=gen, progress=say).to_dict()

        return jobs.run_assist(job, task, work, (ArrangeError,)).view()

    def _assist(request: Request, jid: str, aid: str):
        task = _job(request, jid).assists.get(aid)
        if task is None:
            _error(404, "Claude への依頼が見つかりません")
        return task

    @app.get("/api/jobs/{jid}/assists/{aid}")
    def get_assist(jid: str, aid: str, request: Request) -> dict:
        return _assist(request, jid, aid).view()

    @app.post("/api/jobs/{jid}/assists/{aid}/cancel")
    def cancel_assist(jid: str, aid: str, request: Request) -> dict:
        task = _assist(request, jid, aid)
        if task.state == "running":
            task.cancel_requested = True
            task.message = "中止しています…"
        return task.view()

    @app.get("/api/jobs/{jid}/scores/{sid}/{fmt}")
    def download_score(jid: str, sid: str, fmt: str, request: Request) -> Response:
        from ..score import score_to_midi, write_musicxml

        job = _job(request, jid)
        score = job.scores.get(sid)
        if score is None or fmt not in SCORE_FORMATS:
            _error(404, "楽譜が見つかりません（もう一度「楽譜を作成」してください）")
        ext, media = SCORE_FORMATS[fmt]
        path = job.dir / f"score-{sid}{ext}"
        if not path.exists():
            if not job.dir.exists():  # cleaned up meanwhile (e.g. by another server's startup)
                job.dir.mkdir(parents=True)
                (job.dir / MARKER).touch()
            if fmt == "mid":
                score_to_midi(score, path)
            elif fmt == "json":
                path.write_text(json.dumps(score.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8",
                                newline="\n")
            else:
                write_musicxml(score, path)
        return FileResponse(path, media_type=media, filename=safe_filename(score.title, "score") + ext)

    # ------------------------------------------------------------------ arrangement
    def _arrange_settings(body: ArrangeBody):
        from ..arrange import DEFAULT_MODEL, ArrangeOptions, ArrangeRequest

        req = ArrangeRequest(instruction=body.instruction, instruments=list(body.instruments),
                             difficulty=body.difficulty, style=body.style, max_measures=body.max_measures)
        opts = ArrangeOptions(model=body.model or DEFAULT_MODEL, effort=body.effort, max_repairs=body.max_repairs)
        try:
            req.validate()
            opts.validate()
        except (ValueError, KeyError) as e:
            _error(400, str(e).strip("\"'"))
        return req, opts

    @app.post("/api/jobs/{jid}/arrange/prompt")
    def arrange_prompt(jid: str, body: ArrangeBody, request: Request) -> dict:
        from ..arrange import SYSTEM_PROMPT, build_user_message

        job = _done_job(request, jid)
        req, _ = _arrange_settings(body)
        return {"system": SYSTEM_PROMPT, "user": build_user_message(job.result, req)}

    @app.post("/api/jobs/{jid}/arrange")
    def start_arrangement(jid: str, body: ArrangeBody, request: Request) -> dict:
        from ..arrange import ArrangeError, arrange
        from ..arrange.context import song_title

        parent = _done_job(request, jid)
        req, opts = _arrange_settings(body)
        song = song_title(parent.result)
        job = jobs.new_job("arrangement", f"{song}（アレンジ中）", parent=parent.id)
        source = parent.result

        def work(j: Job) -> None:
            report = jobs.progress_fn(j)
            report("Claude に編曲を依頼しています…", 0.05)
            gen = settings.generator_factory(opts) if settings.generator_factory else None
            out = arrange(source, req, opts, generator=gen, progress=lambda m: report(m))
            j.result, j.parts, j.arrangement = out.result, out.parts, out.arrangement
            j.usage, j.warnings = out.usage, out.warnings
            j.title = f"{song}（{out.arrangement.title}）" if out.arrangement.title else song
            j.message = "編曲完了"

        jobs.run(job, work, (ArrangeError,))
        return job.summary()

    # ------------------------------------------------------------------ composition
    def _compose_settings(body: ComposeBody, request: Request):
        """(request, options, plan of a variation, parent job id); 400 on bad input."""
        from ..arrange import DEFAULT_MODEL
        from ..compose import ComposeOptions, ComposeRequest, CompositionPlan, inspiration_of

        req = ComposeRequest(theme=body.theme, genre=body.genre.strip(), ensemble=body.ensemble,
                             instruments=list(body.instruments), measures=body.measures, key=body.key.strip(),
                             tempo=body.tempo, time_signature=body.time_signature.strip(),
                             difficulty=body.difficulty, lyrics_mode=body.lyrics_mode, lyrics=body.lyrics,
                             motif=body.motif)
        plan, parent = None, None
        if body.plan_from:
            src = _done_job(request, body.plan_from)
            meta = src.arrangement.meta if src.arrangement is not None and isinstance(src.arrangement.meta, dict) else {}
            comp = meta.get("composition") if isinstance(meta.get("composition"), dict) else {}
            if not isinstance(comp.get("plan"), dict):
                _error(400, "この楽譜には作曲の構想がないため、別案を作れません")
            plan = CompositionPlan.from_dict(comp["plan"])
            if plan.problems():
                _error(400, "保存されている構想が読めません: " + " / ".join(plan.problems()[:2]))
            req = ComposeRequest.from_dict(comp.get("request") if isinstance(comp.get("request"), dict) else {})
            parent = src.id
        elif body.inspired_by:
            src = _done_job(request, body.inspired_by)
            if src.kind != "analysis":
                _error(400, "雰囲気を参考にできるのは、解析した曲だけです")
            req.inspiration = inspiration_of(src.result, title=src.title)
            parent = src.id
        opts = ComposeOptions(model=body.model or DEFAULT_MODEL, effort=body.effort, revisions=body.revisions,
                              max_repairs=body.max_repairs)
        try:
            req.validate()
            opts.validate()
        except (ValueError, KeyError) as e:
            _error(400, str(e).strip("\"'"))
        return req, opts, plan, parent

    @app.post("/api/compose/prompt")
    def compose_prompt(body: ComposeBody, request: Request) -> dict:
        from ..compose import composition_prompt

        req, _, _, _ = _compose_settings(body, request)
        return composition_prompt(req)

    @app.post("/api/compose")
    def start_composition(body: ComposeBody, request: Request) -> dict:
        from ..arrange import ArrangeError
        from ..compose import compose

        req, opts, plan, parent = _compose_settings(body, request)
        name = (plan.title if plan is not None else "") or "新しい曲"
        job = jobs.new_job("composition", f"{name}（{'別案を' if plan is not None else ''}作曲中）", parent=parent)
        job.stage = "write" if plan is not None else "plan"
        messages = {"plan": "曲の構想を練っています…", "write": "メロディと伴奏を書いています…",
                    "check": "楽譜を点検しています…", "revise": "点検結果をもとに推敲しています…", "done": "仕上げています…"}
        fractions = {"plan": 0.05, "write": 0.25, "revise": 0.6, "done": 0.97}

        def work(j: Job) -> None:
            report = jobs.progress_fn(j)

            def stage(name: str) -> None:
                j.stage = name
                report(messages.get(name, name), fractions.get(name))

            gen = settings.generator_factory(opts) if settings.generator_factory else None
            out = compose(req, opts, generator=gen, progress=lambda m: report(m), stage=stage, plan=plan)
            j.result, j.parts, j.arrangement = out.result, out.parts, out.arrangement
            j.usage, j.warnings = out.usage, out.warnings
            j.title = out.arrangement.title or out.plan.title or "オリジナル曲"
            j.stage = "done"
            j.message = "作曲完了"

        jobs.run(job, work, (ArrangeError,))
        return job.summary()

    return app


def _score_view(job: Job, sid: str, score, base: str) -> dict:
    """A score for the web UI: MusicXML for the preview, download links and the editor's data."""
    from ..score import to_musicxml
    from ..score.edit import editor_view

    url = f"/api/jobs/{job.id}/scores/{sid}"
    return {"id": sid, "base": base, "title": score.title, "musicxml": to_musicxml(score),
            "measures": score.measure_count, "key": score.key.japanese_name,
            "time_signature": str(score.time_signature), "tempo": round(score.tempo, 1),
            "parts": [{"id": p.id, "name": p.name, "instrument": p.instrument.name, "notation": p.notation,
                       "difficulty": p.stats.get("difficulty"), "capo": p.capo, "warnings": p.warnings}
                      for p in score.parts],
            "warnings": score.warnings, "downloads": {fmt: f"{url}/{fmt}" for fmt in SCORE_FORMATS},
            "edits": len(score.edits), "editor": editor_view(score)}


def _attachment(body: bytes, filename: str, media: str) -> Response:
    from urllib.parse import quote

    name = safe_filename(filename, "download")
    disposition = f"attachment; filename=\"{_ascii_safe(name)}\"; filename*=UTF-8''{quote(name)}"
    return Response(body, media_type=media, headers={"Content-Disposition": disposition})


__all__ = ["ServerSettings", "create_app", "safe_filename", "analysis_view", "instrument_catalog", "compose_info",
           "composition_view"]
