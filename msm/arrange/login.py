"""Claude through the user's Claude account: Claude Code run headless (``claude -p``).

The default backend. It needs Claude Code installed and signed in (``claude auth login``, or the copy that
comes with the Claude desktop app) and uses that sign-in: usage counts against the user's Claude plan,
not an API account. ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_AUTH_TOKEN`` are removed from the child's
environment so that the sign-in is used even when a key is set (the API backend in claude.py remains
available: ``MSM_CLAUDE_BACKEND=api``). Credentials are never read here: ``claude auth status`` only tells
whether the user is signed in, and only that flag and the sign-in method are kept.

Each request runs in an empty temporary folder with no tools and no MCP servers, as a one-shot print
session that is not saved; the reply is checked against the JSON Schema by Claude Code (``--json-schema``).

    MSM_CLAUDE_CLI      path of the claude executable (default: PATH, then the usual install locations)
    MSM_CLAUDE_BACKEND  login (default) | api | off
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

BACKENDS = ("login", "api")
DEFAULT_BACKEND = "login"
CLI_TIMEOUT = 900.0  # seconds for one request
STATUS_TTL = 60.0  # seconds a sign-in check is reused
SECRET_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

NO_CLI = ("Claude Code が見つかりません。Claude にログインして使うには Claude Code をインストールして"
          "「claude auth login」でサインインするか、環境変数 MSM_CLAUDE_CLI に claude の場所を指定してください"
          "（API キーで使う場合は MSM_CLAUDE_BACKEND=api）")
NOT_SIGNED_IN = ("Claude にログインしていません。ターミナルで「claude auth login」を実行してサインインしてから、"
                 "もう一度実行してください")

ProgressFn = Callable[[str], None]


def claude_backend() -> str:
    """The backend chosen with MSM_CLAUDE_BACKEND: login (default), api or off."""
    v = os.environ.get("MSM_CLAUDE_BACKEND", "").strip().lower()
    return v if v in ("login", "api", "off") else DEFAULT_BACKEND


def _version_key(p: Path) -> tuple:
    return tuple(int(x) if x.isdigit() else 0 for x in re.split(r"[.\-]", p.name))


def find_claude_cli() -> list[str] | None:
    """The command that runs Claude Code, or None when it is not installed."""
    env = os.environ.get("MSM_CLAUDE_CLI")
    if env is not None:
        return [env] if env.strip() and Path(env).is_file() else None
    found = shutil.which("claude")
    if found:
        return [found]
    home = Path.home()
    exe = "claude.exe" if os.name == "nt" else "claude"
    for p in (home / ".local" / "bin" / exe, home / ".claude" / "local" / exe):
        if p.is_file():
            return [str(p)]
    # the copy that comes with the Claude desktop app: <data>/claude-code/<version>/[<build>/]claude
    roots = []
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        roots += sorted(Path(os.environ["LOCALAPPDATA"]).glob("Claude-Data/*/claude-code"))
        if os.environ.get("APPDATA"):
            roots.append(Path(os.environ["APPDATA"]) / "Claude" / "claude-code")
    else:
        roots += [home / "Library" / "Application Support" / "Claude" / "claude-code",
                  home / ".config" / "Claude" / "claude-code"]
    best: tuple[tuple, Path] | None = None
    for root in roots:
        if not root.is_dir():
            continue
        for version in root.iterdir():
            for cand in (version / exe, *version.glob(f"*/{exe}")):
                if cand.is_file() and (best is None or _version_key(version) > best[0]):
                    best = (_version_key(version), cand)
    return [str(best[1])] if best else None


def child_env() -> dict[str, str]:
    """The environment for Claude Code: the user's, without API credentials (the sign-in is used)."""
    return {k: v for k, v in os.environ.items() if k not in SECRET_ENV}


_status_cache: dict[str, tuple[float, dict]] = {}


def login_status(command: list[str] | None = None, fresh: bool = False) -> dict:
    """{"found": bool, "logged_in": bool | None, "method": str | None} (no account details)."""
    cmd = command if command is not None else find_claude_cli()
    if not cmd:
        return {"found": False, "logged_in": None, "method": None}
    key = "\0".join(cmd)
    hit = _status_cache.get(key)
    if hit and not fresh and time.monotonic() - hit[0] < STATUS_TTL:
        return dict(hit[1])
    out = {"found": True, "logged_in": None, "method": None}
    try:
        r = subprocess.run([*cmd, "auth", "status", "--json"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=20, env=child_env(), stdin=subprocess.DEVNULL)
        d = json.loads(r.stdout or "{}")
        if isinstance(d, dict) and isinstance(d.get("loggedIn"), bool):
            out["logged_in"] = d["loggedIn"]
            out["method"] = str(d.get("authMethod") or "") or None
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    _status_cache[key] = (time.monotonic(), dict(out))
    return out


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for b in content or []:
        t = b.get("text") if isinstance(b, dict) else getattr(b, "text", None)
        if t:
            parts.append(t)
    return "\n".join(parts)


def render_conversation(messages: list[dict]) -> str:
    """One prompt for a conversation (a repair round re-sends the earlier turns as text)."""
    if len(messages) == 1:
        return _text_of(messages[0]["content"])
    out = ["以下はこれまでのやり取りです。最後の「ユーザー」の依頼に答えてください。"]
    for m in messages:
        who = "ユーザー" if m["role"] == "user" else "アシスタント（あなたの前回の出力）"
        out.append(f"\n### {who}\n{_text_of(m['content'])}")
    return "\n".join(out)


def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


class ClaudeCliGenerator:
    """A Generator (see claude.py) that runs ``claude -p`` with the user's Claude sign-in."""

    backend = "login"

    def __init__(self, model: str, effort: str = "high", command: list[str] | None = None,
                 timeout: float = CLI_TIMEOUT):
        from .claude import ArrangeError

        self.model, self.effort, self.timeout = model, effort, timeout
        self.command = command if command is not None else find_claude_cli()
        if not self.command:
            raise ArrangeError(NO_CLI)
        # a .cmd / .bat wrapper goes through cmd.exe, which mangles long multi-line arguments:
        # then the system prompt and the schema travel in the prompt instead
        self.inline = self.command[-1].lower().endswith((".cmd", ".bat"))

    def args(self, system: str, schema: dict) -> list[str]:
        a = [*self.command, "-p", "--output-format", "json", "--model", self.model, "--effort", self.effort,
             "--tools", "", "--strict-mcp-config", "--no-session-persistence"]
        if not self.inline:
            a += ["--system-prompt", system, "--json-schema", json.dumps(schema, ensure_ascii=False)]
        return a

    def prompt(self, system: str, messages: list[dict], schema: dict) -> str:
        text = render_conversation(messages)
        if self.inline:
            text = (f"# 役割と出力形式\n{system}\n\n# 出力\n次の JSON Schema に合う JSON オブジェクトだけを出力してください。\n"
                    f"{json.dumps(schema, ensure_ascii=False)}\n\n# 依頼\n{text}")
        return text

    def generate(self, system: str, messages: list[dict], schema: dict, progress: ProgressFn | None = None):
        from .claude import ArrangeError, Generation

        say = progress or (lambda _m: None)
        result: dict[str, Any] = {}
        with tempfile.TemporaryDirectory(prefix="msm_claude_") as cwd:
            try:
                proc = subprocess.Popen(self.args(system, schema), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, cwd=cwd, env=child_env(), text=True,
                                        encoding="utf-8", errors="replace")
            except OSError as e:
                raise ArrangeError(f"Claude Code を起動できませんでした: {e}") from None

            def talk():
                result["out"], result["err"] = proc.communicate(self.prompt(system, messages, schema))

            th = threading.Thread(target=talk, daemon=True)
            th.start()
            t0 = time.monotonic()
            try:
                while th.is_alive():
                    th.join(5.0)
                    elapsed = time.monotonic() - t0
                    if th.is_alive():
                        if elapsed > self.timeout:
                            raise ArrangeError(f"Claude の応答が {int(self.timeout)} 秒以内に返りませんでした")
                        say(f"Claude（ログイン）が考えています… {int(elapsed)} 秒")
            except BaseException:
                proc.kill()
                th.join(5.0)
                raise
        return self.parse(result.get("out") or "", result.get("err") or "", proc.returncode, Generation)

    def parse(self, out: str, err: str, code: int | None, generation_cls):
        from .claude import ArrangeError

        try:
            d = json.loads(out.strip().splitlines()[-1] if out.strip() else "")
        except (ValueError, IndexError):
            d = None
        if not isinstance(d, dict):
            msg = (err or out).strip()[:300]
            if re.search(r"log ?in|sign ?in|auth|credential|api key", msg, re.I):
                raise ArrangeError(NOT_SIGNED_IN)
            raise ArrangeError(f"Claude Code の呼び出しに失敗しました（終了コード {code}）: {msg or '出力なし'}")
        text_result = str(d.get("result") or "")
        if d.get("is_error") or (d.get("subtype") not in (None, "success")):
            if re.search(r"log ?in|sign ?in|authenticat|credential|api key", text_result, re.I):
                raise ArrangeError(NOT_SIGNED_IN)
            if "limit" in text_result.lower():
                raise ArrangeError(f"Claude の利用上限に達しました: {text_result[:200]}")
            raise ArrangeError(f"Claude Code がエラーを返しました: {text_result[:300] or d.get('subtype')}")
        structured = d.get("structured_output")
        text = json.dumps(structured, ensure_ascii=False) if structured is not None else _strip_fences(text_result)
        usage = {k: int(v) for k, v in (d.get("usage") or {}).items()
                 if k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
                 and isinstance(v, (int, float))}
        stop = d.get("stop_reason") or "end_turn"
        return generation_cls(text=text, stop_reason=stop, content=None, usage=usage)


__all__ = ["BACKENDS", "DEFAULT_BACKEND", "ClaudeCliGenerator", "claude_backend", "child_env", "find_claude_cli",
           "login_status", "render_conversation"]
