"""Composing an original piece with Claude: plan, write, check, revise.

One conversation with Claude, in stages (each reply is structured JSON):

  1. plan     PLAN_SCHEMA — the concept, form, chord sketch, motif, instrumentation and lyrics.
              Checked against the request (length, instruments, lyrics); one repair round if needed.
  2. write    COMPOSITION_SCHEMA (the arrangement format + sections + notes) — every part, every bar.
  3. check    compile_arrangement (is it valid score data?) and critique() (is it good music?).
  4. revise   the check results go back to Claude, which rewrites the piece; checked again.
              The best version (critique score, then fewest data errors) is kept.

The result is an Arrangement (msm-arrangement/1) whose meta holds the plan and the check history, and an
AnalysisResult with the composed tracks — so the score, playback, editor and downloads work as for any
arrangement. A *variation* reuses an earlier plan and writes the piece anew.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from ..arrange.arrangement import (ARRANGEMENT_SCHEMA, SECTIONS_SCHEMA, Arrangement, CompiledArrangement,
                                   arrangement_result, compile_arrangement)
from ..arrange.claude import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, EFFORTS, ArrangeError, Generator, make_generator
from ..arrange.login import BACKENDS, claude_backend
from ..instruments import get_instrument
from ..theory import Key
from .critique import Critique, critique
from .plan import PLAN_SCHEMA, CompositionPlan
from .prompt import COMPOSE_SYSTEM, plan_message, plan_repair_message, revise_message, write_message
from .request import ComposeRequest

COMPOSITION_FORMAT = "msm-composition/1"  # meta["composition"]["format"]
DEFAULT_EFFORT = "high"
MAX_REVISIONS = 3

COMPOSITION_SCHEMA: dict = copy.deepcopy(ARRANGEMENT_SCHEMA)
COMPOSITION_SCHEMA["properties"]["title"] = {"type": "string", "description": "曲名"}
COMPOSITION_SCHEMA["properties"]["summary"] = {"type": "string", "description": "曲の紹介（日本語 2〜4 文）"}
COMPOSITION_SCHEMA["properties"]["sections"] = SECTIONS_SCHEMA
COMPOSITION_SCHEMA["properties"]["notes"] = {"type": "string", "description": "作曲メモ・推敲で直した点（日本語 2〜4 文）"}
COMPOSITION_SCHEMA["required"] = [*ARRANGEMENT_SCHEMA["required"], "sections", "notes"]

ProgressFn = Callable[[str], None]
StageFn = Callable[[str], None]  # plan | write | check | revise


@dataclass
class ComposeOptions:
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    max_tokens: int = DEFAULT_MAX_TOKENS
    revisions: int = 1  # revision rounds after the first draft (the check results go back to Claude)
    max_repairs: int = 1  # extra rounds when a version is not usable score data
    backend: str = field(default_factory=claude_backend)

    def validate(self) -> None:
        if self.backend not in (*BACKENDS, "off"):
            raise ValueError(f"backend は {', '.join(BACKENDS)} のいずれかで指定してください")
        if self.effort not in EFFORTS:
            raise ValueError(f"effort は {', '.join(EFFORTS)} のいずれかで指定してください")
        if not 1024 <= self.max_tokens <= 128_000:
            raise ValueError("max_tokens は 1024〜128000 で指定してください")
        if not 0 <= self.revisions <= MAX_REVISIONS:
            raise ValueError(f"推敲の回数は 0〜{MAX_REVISIONS} で指定してください")
        if not 0 <= self.max_repairs <= 3:
            raise ValueError("修正の回数は 0〜3 で指定してください")


@dataclass
class Version:
    """One written version of the piece and what the checks said about it."""

    stage: str  # draft | revision
    arrangement: Arrangement
    compiled: CompiledArrangement
    critique: Critique
    notes: str = ""

    @property
    def quality(self) -> float:
        return self.critique.score - 5 * len(self.compiled.errors)

    def summary(self, number: int) -> dict:
        return {"version": number, "stage": self.stage, "score": self.critique.score, "grade": self.critique.grade,
                "notes": self.notes, "problems": len(self.compiled.problems),
                "warnings": [c.label for c in self.critique.checks if c.status == "warn"]}


@dataclass
class CompositionOutcome:
    plan: CompositionPlan
    arrangement: Arrangement
    compiled: CompiledArrangement
    critique: Critique
    result: Any  # AnalysisResult with the composed tracks
    parts: list  # PartConfig per part
    history: list[dict]  # Version.summary() of every version, in order
    chosen: int  # index into history of the version kept
    usage: dict
    calls: int

    @property
    def warnings(self) -> list[str]:
        return self.compiled.problems


def composition_meta(plan: CompositionPlan, crit: Critique, history: list[dict], chosen: int, notes: str,
                     request: ComposeRequest, revisions: int | None = None) -> dict:
    d = {"format": COMPOSITION_FORMAT, "plan": plan.to_dict(), "critique": crit.to_dict(), "history": history,
         "chosen": chosen, "notes": notes, "request": request.to_dict()}
    if revisions is not None:
        d["revisions"] = revisions  # revision rounds asked for (fewer ran when nothing was left to improve)
    return d


# ----------------------------------------------------------------------------- compose
def compose(request: ComposeRequest | None = None, options: ComposeOptions | None = None,
            generator: Generator | None = None, progress: ProgressFn | None = None, stage: StageFn | None = None,
            plan: CompositionPlan | None = None) -> CompositionOutcome:
    """Compose an original piece. ``plan``: write a new version of an earlier plan (a variation).

    Raises ArrangeError (Japanese message) on failure.
    """
    request = request or ComposeRequest()
    options = options or ComposeOptions()
    try:
        request.validate()
        options.validate()
    except (ValueError, KeyError) as e:
        raise ArrangeError(str(e).strip("\"'")) from None
    gen = generator or make_generator(options.backend, options.model, options.effort, options.max_tokens)
    say = progress or (lambda _m: None)
    at = stage or (lambda _s: None)
    usage: dict[str, int] = {}
    calls = 0

    def ask(messages: list[dict], schema: dict, what: str):
        nonlocal calls
        calls += 1
        g = gen.generate(COMPOSE_SYSTEM, messages, schema, say)
        for k, v in g.usage.items():
            usage[k] = usage.get(k, 0) + v
        if g.stop_reason == "refusal":
            detail = f"（{g.refusal}）" if g.refusal else ""
            raise ArrangeError(f"Claude がこの作曲の依頼に応じませんでした{detail}。依頼内容を変えて再実行してください")
        if g.stop_reason == "max_tokens" and what == "plan":
            raise ArrangeError("構想が長すぎて途中で切れました。小節数を減らして再実行してください")
        return g

    def assistant(g) -> dict:
        return {"role": "assistant", "content": g.content if g.content is not None else g.text}

    messages: list[dict] = [{"role": "user", "content": [
        {"type": "text", "text": plan_message(request), "cache_control": {"type": "ephemeral"}}]}]
    variation = plan is not None
    if plan is None:
        at("plan")
        say("曲の構想を練っています…")
        problems: list[str] = []
        for attempt in range(2):  # the plan, and one repair round when it does not fit the request
            g = ask(messages, PLAN_SCHEMA, "plan")
            messages.append(assistant(g))
            try:
                candidate = CompositionPlan.from_dict(json.loads(g.text))
                problems = candidate.problems(request)
            except (json.JSONDecodeError, ValueError) as e:
                candidate, problems = None, [f"出力を JSON として読めませんでした: {e}"]
            if candidate is not None and not candidate.problems():  # a readable plan (the latest one wins)
                plan = candidate
            if not problems:
                break
            if attempt == 0:
                say("構想を直してもらっています…")
                messages.append({"role": "user", "content": plan_repair_message(problems)})
        if plan is None:
            raise ArrangeError("Claude の構想を読み取れませんでした: " + " / ".join(problems[:3]))
    else:
        messages.append({"role": "assistant", "content": json.dumps(_plan_reply(plan), ensure_ascii=False)})
    messages.append({"role": "user", "content": write_message(plan, request, variation=variation)})

    fallback_key = _key(plan.key) or _key(request.key)
    versions: list[Version] = []
    rounds = 1 + options.revisions
    repairs = options.max_repairs
    r = 0
    while r < rounds:
        first = not versions
        at("write" if first else "revise")
        say("メロディと伴奏を書いています…" if first else f"推敲しています（{len(versions)} 回目）…")
        g = ask(messages, COMPOSITION_SCHEMA, "score")
        version = None
        if g.stop_reason == "max_tokens":
            problems = ["出力が長すぎて途中で切れました。範囲指定（\"1-4\" など）で繰り返しをまとめ、短く書いてください"]
        else:
            try:
                reply = json.loads(g.text)
                arr = Arrangement.from_dict(reply)
            except (json.JSONDecodeError, ValueError) as e:
                problems = [f"出力を JSON として読めませんでした: {e}"]
            else:
                at("check")
                say("楽譜を点検しています…")
                compiled = compile_arrangement(arr, fallback_key, request.difficulty)
                compiled.issues.extend(_request_problems(compiled, request))
                crit = critique(compiled, plan, request)
                notes = reply.get("notes") if isinstance(reply.get("notes"), str) else ""
                if compiled.usable:
                    version = Version("draft" if first else "revision", arr, compiled, crit, notes)
                    versions.append(version)
                problems = compiled.problems
        r += 1
        if version is None:  # unusable: a repair round, if any are left
            if repairs <= 0:
                if not versions:
                    raise ArrangeError("Claude の楽譜データを楽譜にできませんでした: " + " / ".join(problems[:3]))
                break
            repairs -= 1
            rounds += 1
            messages += [assistant(g), {"role": "user", "content": _repair(problems)}]
            continue
        if r >= rounds:
            break
        if not version.critique.findings() and not problems:
            break  # nothing left to improve
        messages += [assistant(g), {"role": "user", "content": revise_message(version.critique, problems,
                                                                              len(versions))}]
    if not versions:
        raise ArrangeError("Claude の楽譜データを楽譜にできませんでした")

    chosen = max(range(len(versions)), key=lambda i: (versions[i].quality, i))
    best = versions[chosen]
    history = [v.summary(i + 1) for i, v in enumerate(versions)]
    arr = best.arrangement
    if not arr.title.strip():
        arr.title = plan.title
    arr.meta.update({"model": gen.model, "usage": usage, "attempts": calls, "kind": "composition",
                     "composition": composition_meta(plan, best.critique, history, chosen, best.notes, request,
                                                     options.revisions)})
    source = {"type": "composition", "title": arr.title or plan.title or "オリジナル曲"}
    res, parts = arrangement_result(arr, best.compiled, source)
    at("done")
    return CompositionOutcome(plan, arr, best.compiled, best.critique, res, parts, history, chosen, usage, calls)


def _plan_reply(plan: CompositionPlan) -> dict:
    d = plan.to_dict()
    d.pop("measures", None)
    return d


def _key(text: str) -> Key | None:
    try:
        return Key.parse(text) if text and text.strip() else None
    except ValueError:
        return None


def _repair(problems: list[str]) -> str:
    from ..arrange.prompt import build_repair_message

    return build_repair_message(problems)


def _request_problems(compiled: CompiledArrangement, request: ComposeRequest) -> list[str]:
    have = {p.config.instrument for p in compiled.parts}
    missing = [i for i in request.instrument_ids() if i not in have]
    if not missing:
        return []
    return [f"依頼された楽器のパートがありません: {', '.join(get_instrument(i).name + f'（{i}）' for i in missing)}"]


def sung_lyrics(result) -> list[tuple[str, str]]:
    """The lyrics as sung in the score, per section: [(section name, text)].

    Claude may change the plan's lyrics while setting them to the melody, so this reads the syllables under
    the notes. Phrases (a rest of half a beat or more) are separated by a space; English syllables ending in
    "-" join the next one.
    """
    from ..score.notation import MeterContext

    track = next((t for t in result.tracks if t.lyrics), None)
    if track is None:
        return []
    beat = MeterContext.of(result.grid.time_signature).ticks_per_beat
    ends = {}
    prev_end = None
    for n in sorted(track.q_notes, key=lambda n: n.tick):
        ends[n.tick] = (prev_end, n.tick + n.dur)
        prev_end = n.tick + n.dur if prev_end is None else max(prev_end, n.tick + n.dur)
    marks = sorted((int(s["tick"]), str(s.get("name") or "")) for s in result.sections) or [(0, "")]
    out: list[tuple[str, str]] = []
    for i, (start, name) in enumerate(marks):
        stop = marks[i + 1][0] if i + 1 < len(marks) else None
        text, joined = "", True
        for tick, syl in sorted(track.lyrics.items()):
            if tick < start or (stop is not None and tick >= stop):
                continue
            before = ends.get(tick, (None, 0))[0]
            gap = before is not None and tick - before >= max(1, beat // 2)
            word = syl.rstrip("-")
            latin = word[:1].isascii() and word[:1].isalpha()
            if text and (gap or (latin and not joined)):
                text += " "
            text += word
            joined = syl.endswith("-") or not latin
        if text:
            out.append((name, text))
    return out


def composition_prompt(request: ComposeRequest) -> dict:
    """What the first request sends (for "送信内容を確認"; no Claude call)."""
    return {"system": COMPOSE_SYSTEM, "user": plan_message(request)}


def recheck(arr: Arrangement) -> tuple[CompiledArrangement, Critique, CompositionPlan | None, ComposeRequest]:
    """Compile and check a saved composition again (an opened JSON file)."""
    comp = arr.meta.get("composition") if isinstance(arr.meta.get("composition"), dict) else {}
    request = ComposeRequest.from_dict(comp.get("request") or {})
    plan = CompositionPlan.from_dict(comp["plan"]) if isinstance(comp.get("plan"), dict) else None
    level = request.difficulty if 1 <= request.difficulty <= 5 else 3
    compiled = compile_arrangement(arr, difficulty=level)
    return compiled, critique(compiled, plan, request), plan, request


__all__ = ["COMPOSITION_FORMAT", "COMPOSITION_SCHEMA", "ComposeOptions", "CompositionOutcome", "Version", "compose",
           "composition_meta", "composition_prompt", "recheck", "sung_lyrics"]
