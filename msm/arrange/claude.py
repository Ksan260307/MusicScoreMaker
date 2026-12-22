"""Ask Claude for an arrangement, check it, and let Claude repair what does not fit.

The request uses structured outputs (``output_config.format`` with :data:`ARRANGEMENT_SCHEMA`), so the
reply is JSON of the right shape; :func:`compile_arrangement` then checks the music itself (ranges,
bar numbers, note tokens). Problems go back to Claude in the same conversation for up to
``max_repairs`` rounds.

Two backends (``ArrangeOptions.backend``): ``login`` (default) runs Claude Code headless with the user's
Claude sign-in (login.py); ``api`` calls the Claude API with the anthropic SDK, whose credentials
(``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile) are resolved by the SDK. Credentials are never
read or logged here.

The generator is pluggable: tests use a fake one, so nothing here needs the network to be tested.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .arrangement import (ARRANGEMENT_SCHEMA, Arrangement, CompiledArrangement, arrangement_result,
                          compile_arrangement)
from .login import BACKENDS, ClaudeCliGenerator, claude_backend
from .prompt import SYSTEM_PROMPT, ArrangeRequest, build_repair_message, build_user_message

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "high"
DEFAULT_MAX_TOKENS = 64_000
EFFORTS = ("low", "medium", "high", "xhigh", "max")
NO_CREDENTIALS = ("Claude API の認証情報がありません。環境変数 ANTHROPIC_API_KEY に API キーを設定するか、"
                  "ant auth login でサインインしてください")

ProgressFn = Callable[[str], None]


class ArrangeError(Exception):
    """User-facing (Japanese) failure of the arrangement request."""


@dataclass
class Generation:
    text: str  # the JSON text Claude produced
    stop_reason: str | None
    content: Any = None  # assistant content blocks, sent back unchanged in a repair round
    usage: dict = field(default_factory=dict)
    refusal: str = ""


class Generator(Protocol):
    model: str

    def generate(self, system: str, messages: list[dict], schema: dict,
                 progress: ProgressFn | None = None) -> Generation: ...


@dataclass
class ArrangeOptions:
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_repairs: int = 1
    backend: str = field(default_factory=claude_backend)  # login (Claude sign-in) | api (API key)

    def validate(self) -> None:
        if self.backend not in (*BACKENDS, "off"):  # off: only a given generator can be used
            raise ValueError(f"backend は {', '.join(BACKENDS)} のいずれかで指定してください")
        if self.effort not in EFFORTS:
            raise ValueError(f"effort は {', '.join(EFFORTS)} のいずれかで指定してください")
        if not 1024 <= self.max_tokens <= 128_000:
            raise ValueError("max_tokens は 1024〜128000 で指定してください")
        if not 0 <= self.max_repairs <= 5:
            raise ValueError("修正の回数は 0〜5 で指定してください")


@dataclass
class ArrangementOutcome:
    arrangement: Arrangement
    compiled: CompiledArrangement
    result: Any  # AnalysisResult with the arranged tracks
    parts: list  # PartConfig per arranged part
    attempts: int
    usage: dict

    @property
    def warnings(self) -> list[str]:
        return self.compiled.problems


# ----------------------------------------------------------------------------- Anthropic
class AnthropicGenerator:
    """Streams a structured-output request to the Claude API (anthropic SDK)."""

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT,
                 max_tokens: int = DEFAULT_MAX_TOKENS, client: Any = None):
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        if client is None:
            try:
                import anthropic
            except ImportError:
                raise ArrangeError("anthropic パッケージがありません。pip install anthropic でインストールしてください") from None
            try:
                client = anthropic.Anthropic()
            except anthropic.AnthropicError:
                raise ArrangeError(NO_CREDENTIALS) from None
        self.client = client

    def request(self, system: str, messages: list[dict], schema: dict) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        }

    def generate(self, system: str, messages: list[dict], schema: dict,
                 progress: ProgressFn | None = None) -> Generation:
        try:
            import anthropic
        except ImportError:  # pragma: no cover - a fake client without the SDK installed
            anthropic = None
        try:
            with self.client.messages.stream(**self.request(system, messages, schema)) as stream:
                n, last = 0, 0
                for text in stream.text_stream:
                    n += len(text)
                    if progress and n - last >= 2000:
                        last = n
                        progress(f"編曲データを受信中… {n:,} 文字")
                msg = stream.get_final_message()
        except Exception as e:  # noqa: BLE001 - mapped to user-facing messages below
            if isinstance(e, TypeError) and "auth" in str(e).lower():  # the SDK found no credentials
                raise ArrangeError(NO_CREDENTIALS) from None
            if anthropic is None or not isinstance(e, anthropic.AnthropicError):
                raise
            raise ArrangeError(_api_error_message(e, anthropic, self.model)) from None
        text = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")
        refusal = ""
        details = getattr(msg, "stop_details", None)
        if msg.stop_reason == "refusal" and details is not None:
            refusal = str(getattr(details, "explanation", "") or "")
        return Generation(text=text, stop_reason=msg.stop_reason, content=msg.content,
                          usage=_usage_dict(getattr(msg, "usage", None)), refusal=refusal)


def _usage_dict(usage) -> dict:
    if usage is None:
        return {}
    out = {}
    for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        v = getattr(usage, k, None)
        if isinstance(v, int):
            out[k] = v
    return out


def _api_error_message(e, anthropic, model: str) -> str:
    if isinstance(e, anthropic.AuthenticationError):
        return "Claude API の認証に失敗しました。ANTHROPIC_API_KEY（または ant auth login のサインイン）を確認してください"
    if isinstance(e, anthropic.PermissionDeniedError):
        return f"この API キーでは {model} を利用できません（権限エラー）"
    if isinstance(e, anthropic.NotFoundError):
        return f"モデル {model} が見つかりません。--model で利用できるモデルを指定してください"
    if isinstance(e, anthropic.RateLimitError):
        return "Claude API の利用上限に達しました。しばらく待ってから再実行してください"
    if isinstance(e, anthropic.BadRequestError):
        return f"Claude API がリクエストを受け付けませんでした: {getattr(e, 'message', e)}"
    if isinstance(e, anthropic.APIConnectionError):
        return "Claude API に接続できませんでした。ネットワーク接続を確認してください"
    if isinstance(e, anthropic.APIStatusError):
        return f"Claude API のエラーです（HTTP {getattr(e, 'status_code', '?')}）。時間をおいて再実行してください"
    return f"Claude API の呼び出しに失敗しました: {e}"


def make_generator(backend: str, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT,
                   max_tokens: int = DEFAULT_MAX_TOKENS) -> Generator:
    """The generator of a backend: login = Claude Code with the user's sign-in, api = the Claude API."""
    if backend == "api":
        return AnthropicGenerator(model, effort, max_tokens)
    if backend == "login":
        return ClaudeCliGenerator(model, effort)
    raise ArrangeError("Claude は無効になっています（MSM_CLAUDE_BACKEND=off）")


# ----------------------------------------------------------------------------- arrange
def arrange(result, request: ArrangeRequest | None = None, options: ArrangeOptions | None = None,
            generator: Generator | None = None, progress: ProgressFn | None = None) -> ArrangementOutcome:
    """Arrange an analysed song with Claude. Raises ArrangeError (Japanese message) on failure."""
    request = request or ArrangeRequest()
    options = options or ArrangeOptions()
    try:
        request.validate()
        options.validate()
    except (ValueError, KeyError) as e:
        raise ArrangeError(str(e).strip("\"'")) from None
    gen = generator or make_generator(options.backend, options.model, options.effort, options.max_tokens)
    say = progress or (lambda _m: None)

    user = build_user_message(result, request)
    messages: list[dict] = [{"role": "user",
                             "content": [{"type": "text", "text": user, "cache_control": {"type": "ephemeral"}}]}]
    usage: dict[str, int] = {}
    best: tuple[Arrangement, CompiledArrangement] | None = None
    attempts = 0
    for attempt in range(options.max_repairs + 1):
        attempts = attempt + 1
        say("Claude に編曲を依頼しています…" if attempt == 0 else f"問題を修正してもらっています（{attempt} 回目）…")
        g = gen.generate(SYSTEM_PROMPT, messages, ARRANGEMENT_SCHEMA, say)
        for k, v in g.usage.items():
            usage[k] = usage.get(k, 0) + v
        if g.stop_reason == "refusal":
            detail = f"（{g.refusal}）" if g.refusal else ""
            raise ArrangeError(f"Claude がこの編曲依頼に応じませんでした{detail}。依頼内容を変えて再実行してください")
        if g.stop_reason == "max_tokens":
            if best is not None:
                break  # keep the previous (usable) version
            raise ArrangeError("編曲データが長すぎて途中で切れました。--max-measures で小節数を減らすか、"
                               "楽器の数を減らしてください")
        problems: list[str]
        try:
            arr = Arrangement.from_dict(json.loads(g.text))
        except (json.JSONDecodeError, ValueError) as e:
            arr, problems = None, [f"出力を JSON として読めませんでした: {e}"]
        else:
            compiled = compile_arrangement(arr, result.key, request.difficulty)
            compiled.issues.extend(_request_problems(compiled, request))
            problems = compiled.problems
            if compiled.usable and (best is None or len(problems) <= len(best[1].problems)):
                best = (arr, compiled)
            if not problems:
                break
        if attempt < options.max_repairs:
            messages.append({"role": "assistant", "content": g.content if g.content is not None else g.text})
            messages.append({"role": "user", "content": build_repair_message(problems)})
    if best is None:
        raise ArrangeError("Claude の編曲データを楽譜にできませんでした: " + " / ".join(problems[:3]))
    arr, compiled = best
    arr.meta.update({"model": gen.model, "request": request.to_dict(), "usage": usage, "attempts": attempts,
                     "source": _public_source(result)})
    res, parts = arrangement_result(arr, compiled, _public_source(result))
    return ArrangementOutcome(arr, compiled, res, parts, attempts, usage)


def _request_problems(compiled: CompiledArrangement, request: ArrangeRequest) -> list[str]:
    have = {p.config.instrument for p in compiled.parts}
    missing = [i for i in request.instruments if i not in have]
    if not missing:
        return []
    from ..instruments import get_instrument

    return [f"依頼された楽器のパートがありません: {', '.join(get_instrument(i).name + f'（{i}）' for i in missing)}"]


def _public_source(result) -> dict:
    """Source facts safe to keep with the arrangement (no local paths)."""
    src = dict(getattr(result, "source", {}) or {})
    out = {k: src[k] for k in ("type", "title", "duration") if k in src}
    from .context import song_title

    out["title"] = song_title(result)
    return out
