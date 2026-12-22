"""Shared fixtures.

Most analysis tests run on synthetic songs from ``msm.synth`` whose ground
truth (notes, chords, beats, drum hits) is known exactly. Songs and expensive
analysis results are cached per test session.
"""

from __future__ import annotations

import shutil
import socket
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from msm.audio.io import find_ffmpeg
from msm.synth import Song, SongSpec, build_song


_SONG_CACHE: dict[str, Song] = {}


@pytest.fixture(autouse=True)
def _no_real_claude(monkeypatch):
    """Tests never reach Claude (a request uses the user's Claude plan or API account): the Claude backend
    is off unless a test opts in with a fake generator, or MSM_CLAUDE_LIVE=1 is set for the live tests."""
    import os

    if os.environ.get("MSM_CLAUDE_LIVE") != "1":
        monkeypatch.setenv("MSM_CLAUDE_BACKEND", "off")


@pytest.fixture(scope="session")
def make_song():
    """make_song(**SongSpec kwargs) -> Song (cached per session; do not mutate the result)."""

    def _make(**kwargs) -> Song:
        key = repr(sorted(kwargs.items()))
        if key not in _SONG_CACHE:
            _SONG_CACHE[key] = build_song(SongSpec(**kwargs))
        return _SONG_CACHE[key]

    return _make


@pytest.fixture(scope="session")
def default_song(make_song) -> Song:
    return make_song(tempo=100)


@pytest.fixture(scope="session")
def ffmpeg() -> str:
    path = find_ffmpeg()
    if not path:
        pytest.skip("ffmpeg が見つかりません")
    return path


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


def sine(freq: float, duration: float, sr: int = 22050, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(duration * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture(scope="session")
def http_server(tmp_path_factory):
    """A local HTTP server serving files from a temp directory: yields (base_url, directory)."""
    root = tmp_path_factory.mktemp("http")

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root), **kw)

        def log_message(self, *a):  # keep test output clean
            pass

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", Path(root)
    finally:
        server.shutdown()
        server.server_close()


def has_demucs_model() -> bool:
    """Demucs is installed *and* its weights are already cached (tests never download them)."""
    from msm.analysis.separation import demucs_available

    if not demucs_available():
        return False
    import torch

    ckpt = Path(torch.hub.get_dir()) / "checkpoints"
    return ckpt.is_dir() and any(ckpt.glob("*.th"))


requires_demucs = pytest.mark.skipif(not has_demucs_model(),
                                     reason="Demucs または学習済み重み（初回利用時に自動ダウンロード）がありません")


def copy_to(src: Path, dst_dir: Path, name: str | None = None) -> Path:
    dst = dst_dir / (name or src.name)
    shutil.copyfile(src, dst)
    return dst
