"""Background jobs of the web server: analyses and Claude arrangements, with progress and cancel.

A job owns a work directory (the uploaded file, built scores). Finished jobs keep their
:class:`AnalysisResult` in memory; the oldest finished jobs are dropped beyond ``max_jobs``.
Cancelling works through the progress callback, which raises :class:`JobCancelled` at the next
progress report of the analysis or of the arrangement stream.

Claude's edit proposals for the score editor are small tasks of a job (:class:`AssistTask`): they run
on their own thread (not behind an analysis in the pool) and are polled and cancelled the same way.
"""

from __future__ import annotations

import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

STATUSES = ("queued", "running", "done", "error", "cancelled")
MAX_ASSISTS = 4  # Claude edit proposals kept per job (the newest)
MARKER = ".msm-job"  # marks folders this manager created (and may delete)
JOB_ID = re.compile(r"^[0-9a-f]{12}$")


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    kind: str  # analysis | arrangement | composition
    title: str
    dir: Path
    status: str = "queued"
    message: str = "待機中"
    progress: float = 0.0
    created: float = field(default_factory=time.time)
    finished: float | None = None
    error: str | None = None
    parent: str | None = None  # the analysis an arrangement was made from
    result: Any = None  # AnalysisResult
    parts: list | None = None  # PartConfig list of an arrangement
    arrangement: Any = None  # Arrangement
    usage: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    scores: dict[str, Any] = field(default_factory=dict)  # score id -> Score (newest last)
    edited: dict[str, str] = field(default_factory=dict)  # built score id -> id of its latest edited version
    cancel_requested: bool = False
    unrefined: Any = None  # the analysis before Claude's touch-up (result is the touched-up one while it is used)
    refine: dict = field(default_factory=dict)  # touch-up state: {"state": applied|original|failed|skipped, ...}
    assists: dict[str, "AssistTask"] = field(default_factory=dict)  # Claude's edit proposals (newest last)
    stage: str = ""  # composition: plan | write | check | revise | done

    @property
    def active(self) -> bool:
        return self.status in ("queued", "running")

    def summary(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
                "message": self.message, "progress": round(self.progress, 4), "created": self.created,
                "finished": self.finished, "error": self.error, "parent": self.parent,
                **({"stage": self.stage} if self.stage else {})}


@dataclass
class AssistTask:
    """Claude's proposal of edits to a score (the editor's "Claude に頼む")."""

    id: str
    score: str  # the built score the proposal is for
    base_ops: int  # length of the edit list the proposal was made on
    state: str = "running"  # running | done | failed | cancelled
    message: str = "Claude に依頼しています…"
    error: str | None = None
    proposal: dict | None = None
    cancel_requested: bool = False
    created: float = field(default_factory=time.time)

    def view(self) -> dict:
        return {"id": self.id, "score": self.score, "base_ops": self.base_ops, "state": self.state,
                "message": self.message, "error": self.error, "proposal": self.proposal}


class JobManager:
    """Runs jobs on a small thread pool (analysis is CPU heavy: one or two at a time)."""

    def __init__(self, root: str | Path, workers: int = 1, max_jobs: int = 30, max_scores: int = 8,
                 inline: bool = False):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_jobs, self.max_scores, self.inline = max_jobs, max_scores, inline
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = None if inline else ThreadPoolExecutor(max_workers=max(1, workers),
                                                            thread_name_prefix="msm-job")

    # ------------------------------------------------------------------ registry
    def new_job(self, kind: str, title: str, parent: str | None = None) -> Job:
        jid = uuid.uuid4().hex[:12]
        d = self.root / jid
        d.mkdir(parents=True, exist_ok=False)
        (d / MARKER).touch()
        job = Job(id=jid, kind=kind, title=title or "（無題）", dir=d, parent=parent)
        with self._lock:
            self._jobs[jid] = job
        self._evict()
        return job

    def get(self, jid: str) -> Job | None:
        with self._lock:
            return self._jobs.get(jid)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def delete(self, jid: str) -> bool:
        with self._lock:
            job = self._jobs.pop(jid, None)
        if job is None:
            return False
        job.cancel_requested = True
        if job.active:
            job.status, job.message = "cancelled", "中止しました"
        self._remove_dir(job.dir)
        return True

    def cancel(self, jid: str) -> Job | None:
        job = self.get(jid)
        if job is not None and job.active:
            job.cancel_requested = True
            job.message = "中止しています…"
            if job.status == "queued":
                job.status, job.message, job.finished = "cancelled", "中止しました", time.time()
        return job

    def _remove_dir(self, d: Path) -> None:
        d = d.resolve()
        if d.parent == self.root and (d / MARKER).exists():  # only our own job folders
            shutil.rmtree(d, ignore_errors=True)

    def cleanup_stale(self, min_age_hours: float = 6.0) -> int:
        """Remove job folders left by an earlier run (jobs live in memory only).

        Only folders untouched for ``min_age_hours``: another server may be using the same folder
        (a second ``msm serve`` runs this at startup before it finds its port taken).
        """
        n = 0
        cutoff = time.time() - min_age_hours * 3600
        with self._lock:
            known = set(self._jobs)
        for d in self.root.iterdir():
            marker = d / MARKER
            if not (d.is_dir() and d.name not in known and JOB_ID.match(d.name) and marker.exists()):
                continue
            try:
                newest = max([marker.stat().st_mtime] + [f.stat().st_mtime for f in d.iterdir()])
            except OSError:
                continue
            if newest < cutoff:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        return n

    def _evict(self) -> None:
        with self._lock:
            done = sorted((j for j in self._jobs.values() if not j.active), key=lambda j: j.created)
            extra = len(self._jobs) - self.max_jobs
            drop = done[:max(0, extra)]
            for j in drop:
                del self._jobs[j.id]
        for j in drop:
            self._remove_dir(j.dir)

    def shutdown(self) -> None:
        for j in self.list():
            j.cancel_requested = True
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ running
    def progress_fn(self, job: Job) -> Callable[[str, float], None]:
        def report(message: str, frac: float | None = None) -> None:
            if job.cancel_requested:
                raise JobCancelled()
            job.message = message
            if frac is not None:
                job.progress = max(job.progress, min(1.0, max(0.0, float(frac))))
        return report

    def run(self, job: Job, work: Callable[[Job], None], errors: tuple[type[BaseException], ...] = (),
            cleanup: Callable[[], None] | None = None) -> Job:
        """Run ``work(job)`` in the background; ``errors`` are expected failures with a user-facing message.

        ``cleanup`` runs once the job is over, whatever happened (also when it was cancelled before it started).
        """
        def task():
            try:
                if job.cancel_requested or job.status == "cancelled":
                    return
                job.status, job.message = "running", "開始しています…"
                try:
                    work(job)
                except JobCancelled:
                    job.status, job.message = "cancelled", "中止しました"
                except errors as e:  # noqa: B030 - tuple of exception types
                    job.status, job.error, job.message = "error", str(e) or e.__class__.__name__, "失敗しました"
                except Exception as e:  # noqa: BLE001 - unexpected: report, never crash the worker
                    job.status, job.message = "error", "失敗しました"
                    job.error = f"予期しないエラーが発生しました（{e.__class__.__name__}: {e}）"
                else:
                    if job.cancel_requested:
                        job.status, job.message = "cancelled", "中止しました"
                    else:
                        job.status, job.progress = "done", 1.0
                        job.message = job.message if job.message.endswith("完了") else "完了"
                finally:
                    job.finished = time.time()
            finally:
                if cleanup is not None:
                    try:
                        cleanup()
                    except OSError:
                        pass

        if self.inline:
            task()
        else:
            self._pool.submit(task)
        return job

    def new_assist(self, job: Job, score: str, base_ops: int) -> AssistTask:
        """A new edit proposal of a job; one runs at a time (a running one is cancelled)."""
        task = AssistTask(uuid.uuid4().hex[:10], score, base_ops)
        with self._lock:
            for t in job.assists.values():
                if t.state == "running":
                    t.cancel_requested = True
            job.assists[task.id] = task
            while len(job.assists) > MAX_ASSISTS:
                del job.assists[next(iter(job.assists))]
        return task

    def run_assist(self, job: Job, task: AssistTask, work: Callable[[Callable[[str], None]], dict],
                   errors: tuple[type[BaseException], ...] = ()) -> AssistTask:
        """Run ``work(say)`` on its own thread; its result is the proposal. ``say`` raises when cancelled."""
        def say(message: str) -> None:
            if task.cancel_requested or job.cancel_requested:
                raise JobCancelled()
            task.message = message

        def run() -> None:
            try:
                proposal = work(say)
            except JobCancelled:
                task.state, task.message = "cancelled", "中止しました"
            except errors as e:  # noqa: B030 - tuple of exception types
                task.state, task.error, task.message = "failed", str(e) or e.__class__.__name__, "失敗しました"
            except Exception as e:  # noqa: BLE001 - unexpected: report, never crash the thread
                task.state, task.message = "failed", "失敗しました"
                task.error = f"予期しないエラーが発生しました（{e.__class__.__name__}: {e}）"
            else:
                if task.cancel_requested:
                    task.state, task.message = "cancelled", "中止しました"
                else:
                    task.proposal, task.state, task.message = proposal, "done", "完了"

        if self.inline:
            run()
        else:
            threading.Thread(target=run, name="msm-assist", daemon=True).start()
        return task

    def finish(self, job: Job, message: str = "完了") -> Job:
        """Mark a job that needed no background work (an uploaded result) as done."""
        job.status, job.progress, job.message, job.finished = "done", 1.0, message, time.time()
        return job

    def store_score(self, job: Job, score, base: str | None = None) -> str:
        """Keep a built score (or, with ``base``, the latest edited version of the built score ``base``)."""
        sid = f"{base}-{uuid.uuid4().hex[:6]}" if base else uuid.uuid4().hex[:10]
        dropped = []
        with self._lock:  # requests run on several threads
            if base:  # one edited version per built score: the previous one is replaced
                prev = job.edited.get(base)
                if prev is not None and job.scores.pop(prev, None) is not None:
                    dropped.append(prev)
                job.edited[base] = sid
            job.scores[sid] = score
            while len(job.scores) > self.max_scores:
                old = next(iter(job.scores))
                del job.scores[old]
                dropped.append(old)
            for b in [b for b, e in job.edited.items() if b not in job.scores or e not in job.scores]:
                del job.edited[b]
        for old in dropped:
            for f in job.dir.glob(f"score-{old}.*"):
                f.unlink(missing_ok=True)
        return sid
