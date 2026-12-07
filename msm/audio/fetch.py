"""Download audio from a URL (YouTube and the many other sites yt-dlp supports,
or a direct link to an audio file).

Only analyse content you have the right to use; respect each site's terms of service.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from .io import find_ffmpeg


class FetchError(Exception):
    """Raised when a URL cannot be downloaded."""


@dataclass
class FetchedAudio:
    path: Path
    title: str
    source_url: str
    duration: float | None = None
    uploader: str | None = None
    extractor: str | None = None
    extra: dict = field(default_factory=dict)


def validate_url(url: str, allow_private: bool = True) -> str:
    """Normalise and validate a user supplied URL. Only http(s) is accepted."""
    if not isinstance(url, str):
        raise FetchError("URL が不正です。")
    u = url.strip()
    if not u:
        raise FetchError("URL を入力してください。")
    if len(u) > 2048:
        raise FetchError("URL が長すぎます。")
    if "://" not in u:
        # "javascript:...", "mailto:...", "data:..." are schemes, not host names ("host:8080" is a port)
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:(?!\d)", u):
            raise FetchError("http(s) の URL のみ対応しています。")
        u = "https://" + u
    if any(ch.isspace() for ch in u):
        raise FetchError("URL に空白を含めることはできません。")
    parsed = urlparse(u)
    if parsed.scheme.lower() not in ("http", "https"):
        raise FetchError("http(s) の URL のみ対応しています。")
    if not parsed.hostname:
        raise FetchError("URL にホスト名がありません。")
    try:
        parsed.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError as e:
        raise FetchError("URL のポート番号が不正です。") from e
    if not allow_private:
        try:
            ip = ipaddress.ip_address(parsed.hostname)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise FetchError("プライベートアドレスへのアクセスは許可されていません。")
        except ValueError:
            if parsed.hostname in ("localhost",) or parsed.hostname.endswith(".localhost"):
                raise FetchError("プライベートアドレスへのアクセスは許可されていません。")
    return u


def _pick_downloaded_file(info: dict, out_dir: Path) -> Path | None:
    for d in info.get("requested_downloads") or []:
        fp = d.get("filepath") or d.get("_filename")
        if fp and Path(fp).exists():
            return Path(fp)
    fp = info.get("filepath") or info.get("_filename")
    if fp and Path(fp).exists():
        return Path(fp)
    candidates = sorted((p for p in out_dir.glob("source.*") if p.suffix not in (".part", ".ytdl", ".json")),
                        key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0] if candidates else None


def download_audio(url: str, out_dir: str | Path, *, max_duration: float = 20 * 60,
                   max_filesize: int = 500 * 1024 * 1024,
                   progress: Callable[[float, str], None] | None = None,
                   allow_private: bool = True,
                   ydl_cls=None) -> FetchedAudio:
    """Download the best audio stream of ``url`` into ``out_dir``.

    ``ydl_cls`` can be injected for testing (defaults to ``yt_dlp.YoutubeDL``).
    """
    url = validate_url(url, allow_private=allow_private)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if ydl_cls is None:
        try:
            from yt_dlp import YoutubeDL as ydl_cls  # type: ignore[no-redef]
        except ImportError as e:  # pragma: no cover
            raise FetchError("yt-dlp がインストールされていません。") from e
    try:
        from yt_dlp.utils import DownloadError  # type: ignore
    except ImportError:  # pragma: no cover
        DownloadError = Exception  # noqa: N806

    def hook(d: dict):
        if progress is None:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            progress(min(done / total, 1.0) if total else 0.0, "ダウンロード中")
        elif d.get("status") == "finished":
            progress(1.0, "ダウンロード完了")

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out / "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "max_filesize": max_filesize,
        "progress_hooks": [hook],
        "restrictfilenames": True,
        "overwrites": True,
        "retries": 3,
        "socket_timeout": 30,
    }
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        opts["ffmpeg_location"] = ffmpeg

    try:
        with ydl_cls(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info is None:
                raise FetchError("URL から情報を取得できませんでした。")
            if info.get("_type") in ("playlist", "multi_video"):
                entries = [e for e in (info.get("entries") or []) if e]
                if not entries:
                    raise FetchError("プレイリストに動画がありません。")
                info = entries[0]
            if info.get("is_live"):
                raise FetchError("ライブ配信は解析できません。")
            duration = info.get("duration")
            if duration and max_duration and duration > max_duration:
                raise FetchError(f"長すぎる音源です（{duration / 60:.1f} 分）。上限は {max_duration / 60:.0f} 分です。")
            info = ydl.process_ie_result(info, download=True)
    except FetchError:
        raise
    except DownloadError as e:
        raise FetchError(f"ダウンロードに失敗しました: {str(e).strip()[:300]}") from e
    except Exception as e:  # yt-dlp raises many error types
        raise FetchError(f"ダウンロードに失敗しました: {type(e).__name__}: {str(e)[:300]}") from e

    path = _pick_downloaded_file(info or {}, out)
    if path is None:
        raise FetchError("ダウンロードしたファイルが見つかりません。")
    return FetchedAudio(
        path=path,
        title=(info or {}).get("title") or path.stem,
        source_url=(info or {}).get("webpage_url") or url,
        duration=(info or {}).get("duration"),
        uploader=(info or {}).get("uploader"),
        extractor=(info or {}).get("extractor_key") or (info or {}).get("extractor"),
    )
