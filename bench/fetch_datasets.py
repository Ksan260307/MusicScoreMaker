"""Download the CC BY 4.0 research datasets used by the large-scale evaluation.

  python -I bench/fetch_datasets.py guitarset          # Zenodo 3371780: annotation.zip + audio_mono-mic.zip
  python -I bench/fetch_datasets.py babyslakh          # Zenodo 4603870: babyslakh_16k.tar.gz (mix + MIDI only)
  python -I bench/fetch_datasets.py groove --tracks 120  # Magenta Groove MIDI Dataset: N beat performances
                                                        # (wav + MIDI) fetched from groove-v1.0.0.zip with HTTP
                                                        # range requests (the 5.1 GB archive is not downloaded)
  python -I bench/fetch_datasets.py maestro --tracks 100  # MAESTRO v3.0.0 (CC BY-NC-SA 4.0): the first 60 s of N
                                                        # piano performances (audio + MIDI) read from the 101 GB
                                                        # maestro-v3.0.0.zip with HTTP range requests
  python -I bench/fetch_datasets.py demucs             # pretrained htdemucs weights (Meta)

Everything is written below data/datasets/ (git-ignored). Archives are treated as
untrusted: member paths are validated and only the needed file types are kept.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import shutil
import struct
import sys
import tarfile
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "datasets"
UA = {"User-Agent": "music-score-maker-eval/0.1"}

GUITARSET_FILES = {
    "annotation.zip": "https://zenodo.org/api/records/3371780/files/annotation.zip/content",
    "audio_mono-mic.zip": "https://zenodo.org/api/records/3371780/files/audio_mono-mic.zip/content",
}
BABYSLAKH_URL = "https://zenodo.org/api/records/4603870/files/babyslakh_16k.tar.gz/content"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _safe_rel(name: str) -> PurePosixPath | None:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or any(part in ("..", "") for part in p.parts) or ":" in name:
        return None
    return p


def download(url: str, dest: Path, chunk: int = 1 << 20) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    headers = dict(UA)
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:
            have = 0  # server ignored the range: restart
        total = int(r.headers.get("Content-Length", 0)) + have
        mode = "ab" if have else "wb"
        done, last = have, time.time()
        with open(tmp, mode) as f:
            while True:
                b = r.read(chunk)
                if not b:
                    break
                f.write(b)
                done += len(b)
                if time.time() - last > 15:
                    log(f"  {dest.name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB")
                    last = time.time()
    tmp.replace(dest)
    log(f"downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


# ----------------------------------------------------------------------------- GuitarSet
def fetch_guitarset() -> None:
    out = DATA / "guitarset"
    dl = DATA / "_downloads"
    for name, url in GUITARSET_FILES.items():
        target_dir = out / name.removesuffix(".zip")
        if target_dir.exists() and any(target_dir.iterdir()):
            log(f"{target_dir} exists, skipping")
            continue
        z = dl / name
        if not z.exists():
            download(url, z)
        target_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                rel = _safe_rel(info.filename)
                if rel is None or info.is_dir() or rel.suffix.lower() not in (".wav", ".jams"):
                    continue
                with zf.open(info) as src, open(target_dir / rel.name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
        log(f"extracted {n} files to {target_dir}")
        z.unlink()


# ----------------------------------------------------------------------------- Slakh helpers
KEEP_SUFFIXES = {".mid", ".yaml"}


def _track_of(rel: PurePosixPath) -> tuple[str, str, PurePosixPath] | None:
    """(split, track id, path inside the track) for Slakh/BabySlakh members."""
    parts = rel.parts
    for i, part in enumerate(parts):
        if part.startswith("Track") and part[5:].isdigit():
            split = parts[i - 1] if i >= 1 else ""
            return split, part, PurePosixPath(*parts[i + 1:]) if i + 1 < len(parts) else PurePosixPath(".")
    return None


def _write_member(tf: tarfile.TarFile, member: tarfile.TarInfo, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = tf.extractfile(member)
    if src is None:
        return
    with src, open(dest, "wb") as f:
        shutil.copyfileobj(src, f)


def fetch_babyslakh() -> None:
    out = DATA / "babyslakh"
    if out.exists() and len(list(out.glob("Track*"))) >= 20:
        log(f"{out} exists, skipping")
        return
    dl = DATA / "_downloads"
    archive = dl / "babyslakh_16k.tar.gz"
    if not archive.exists():
        download(BABYSLAKH_URL, archive)
    n = 0
    with tarfile.open(archive, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            rel = _safe_rel(m.name)
            info = _track_of(rel) if rel else None
            if info is None:
                continue
            _, track, inner = info
            keep = inner.suffix.lower() in KEEP_SUFFIXES or inner.name in ("mix.wav", "mix.flac")
            if not keep:
                continue
            _write_member(tf, m, out / track / inner)
            n += 1
    log(f"extracted {n} files to {out}")
    archive.unlink()


GROOVE_URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0.zip"


class RemoteZip:
    """Reads single members of a remote ZIP (zip64 aware) through HTTP range requests."""

    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        tail = self._range(max(0, self.size - 70000), self.size - 1)
        i = tail.rfind(b"PK\x05\x06")
        _, _, _, _, n, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
        j = tail.rfind(b"PK\x06\x06")
        if j >= 0:
            z = tail[j:j + 56]
            cd_size = struct.unpack("<Q", z[40:48])[0]
            cd_off = struct.unpack("<Q", z[48:56])[0]
        cd = self._range(cd_off, cd_off + cd_size - 1)
        self.entries: dict[str, tuple[int, int, int, int]] = {}  # name -> (method, csize, usize, offset)
        p = 0
        while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
            (_, _, _, _, method, _, _, _, cs, us, fnl, exl, cml, _, _, _, lho) = struct.unpack(
                "<IHHHHHHIIIHHHHHII", cd[p:p + 46])
            name = cd[p + 46:p + 46 + fnl].decode("utf-8")
            extra = cd[p + 46 + fnl:p + 46 + fnl + exl]
            if 0xFFFFFFFF in (cs, us, lho):  # zip64 extended information
                q = 0
                while q + 4 <= len(extra):
                    hid, hlen = struct.unpack("<HH", extra[q:q + 4])
                    if hid == 1:
                        vals = list(struct.unpack("<" + "Q" * (hlen // 8), extra[q + 4:q + 4 + hlen]))
                        if us == 0xFFFFFFFF:
                            us = vals.pop(0)
                        if cs == 0xFFFFFFFF:
                            cs = vals.pop(0)
                        if lho == 0xFFFFFFFF:
                            lho = vals.pop(0)
                    q += 4 + hlen
            self.entries[name] = (method, cs, us, lho)
            p += 46 + fnl + exl + cml

    def _range(self, a: int, b: int) -> bytes:
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except (TimeoutError, OSError):
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))
        raise RuntimeError("unreachable")

    def read(self, name: str) -> bytes:
        method, cs, us, off = self.entries[name]
        head = self._range(off, off + 29)
        fnl, exl = struct.unpack("<HH", head[26:30])
        data = self._range(off + 30 + fnl + exl, off + 30 + fnl + exl + cs - 1)
        if method == 8:
            data = zlib.decompress(data, -15)
        elif method != 0:
            raise ValueError(f"unsupported compression {method} for {name}")
        if len(data) != us:
            raise ValueError(f"size mismatch for {name}")
        return data

    def read_prefix(self, name: str, n: int, chunk: int = 1 << 22) -> bytes:
        """The first ``n`` bytes of a member, fetching only as much of the archive as that needs."""
        method, cs, us, off = self.entries[name]
        head = self._range(off, off + 29)
        fnl, exl = struct.unpack("<HH", head[26:30])
        start = off + 30 + fnl + exl
        n = min(n, us)
        if method == 0:
            return self._range(start, start + n - 1)
        if method != 8:
            raise ValueError(f"unsupported compression {method} for {name}")
        dec = zlib.decompressobj(-15)
        out = bytearray()
        pos = 0
        while len(out) < n and pos < cs:
            block = self._range(start + pos, start + min(cs, pos + chunk) - 1)
            pos += len(block)
            out += dec.decompress(block, n - len(out))
            while dec.unconsumed_tail and len(out) < n:
                out += dec.decompress(dec.unconsumed_tail, n - len(out))
        return bytes(out[:n])


def _select_groove(rows: list[dict], n: int) -> list[dict]:
    """Beat performances with audio, spread over styles and drummers (deterministic)."""
    cands = [r for r in rows if r.get("beat_type") == "beat" and r.get("audio_filename")
             and float(r.get("duration") or 0) >= 20.0]
    by_style: dict[str, list[dict]] = {}
    for r in sorted(cands, key=lambda r: r["id"]):
        by_style.setdefault(r["style"].split("/")[0], []).append(r)
    for lst in by_style.values():  # alternate drummers inside each style
        lst.sort(key=lambda r: (r["drummer"], r["id"]))
        per: dict[str, list[dict]] = {}
        for r in lst:
            per.setdefault(r["drummer"], []).append(r)
        lst[:] = [x for grp in itertools.zip_longest(*per.values()) for x in grp if x is not None]
    out: list[dict] = []
    styles = sorted(by_style, key=lambda s: -len(by_style[s]))
    while len(out) < n and any(by_style.values()):
        for s in styles:
            if by_style[s] and len(out) < n:
                out.append(by_style[s].pop(0))
    return out


def fetch_groove(n_tracks: int) -> None:
    import csv

    out = DATA / "groove"
    have = sorted(p for p in out.glob("*") if (p / "audio.wav").exists())
    if len(have) >= n_tracks:
        log(f"{out} already has {len(have)} performances, skipping")
        return
    rz = RemoteZip(GROOVE_URL)
    info = rz.read("groove/info.csv").decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(info)))
    chosen = _select_groove(rows, n_tracks)
    total = sum(rz.entries["groove/" + r["audio_filename"]][1] for r in chosen)
    log(f"groove: {len(chosen)} performances, {total / 1e6:.0f} MB of audio")
    out.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(chosen, 1):
        name = r["id"].replace("/", "_")
        d = out / name
        if (d / "audio.wav").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        (d / "beat.mid").write_bytes(rz.read("groove/" + r["midi_filename"]))
        (d / "info.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        tmp = d / "audio.wav.part"
        tmp.write_bytes(rz.read("groove/" + r["audio_filename"]))
        tmp.replace(d / "audio.wav")
        if i % 10 == 0:
            log(f"  groove {i}/{len(chosen)}")
    log(f"groove: {len(chosen)} performances in {out}")


# ----------------------------------------------------------------------------- MAESTRO
MAESTRO_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"
MAESTRO_SECONDS = 60.0


def _wav_prefix_to_mono(data: bytes, seconds: float) -> tuple[np.ndarray, int]:
    """Decode the first ``seconds`` of a 16-bit PCM WAV from the start of its bytes (mono float32)."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    p, fmt = 12, None
    while p + 8 <= len(data):
        cid, size = data[p:p + 4], struct.unpack("<I", data[p + 4:p + 8])[0]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", data[p + 8:p + 24])
        elif cid == b"data":
            if fmt is None:
                raise ValueError("WAV data before its format")
            tag, ch, sr, _, align, bits = fmt
            if tag not in (1, 0xFFFE) or bits != 16 or ch < 1:
                raise ValueError(f"unsupported WAV format {fmt}")
            body = data[p + 8:p + 8 + min(size, int(seconds * sr) * align)]
            body = body[:len(body) // align * align]
            pcm = np.frombuffer(body, dtype="<i2").reshape(-1, ch).astype(np.float32) / 32768.0
            return pcm.mean(axis=1), sr
        p += 8 + size + (size & 1)
    raise ValueError("no WAV data chunk")


def _select_maestro(rows: list[dict], n: int) -> list[dict]:
    """N performances spread evenly over the years and pieces (deterministic)."""
    cands = sorted((r for r in rows if float(r.get("duration") or 0) >= MAESTRO_SECONDS + 10),
                   key=lambda r: (r["year"], r["audio_filename"]))
    if len(cands) <= n:
        return cands
    idx = np.unique(np.linspace(0, len(cands) - 1, n).round().astype(int))
    return [cands[i] for i in idx]


def fetch_maestro(n_tracks: int) -> None:
    import csv

    import soundfile as sf

    out = DATA / "maestro"
    have = sorted(p for p in out.glob("*") if (p / "audio.flac").exists())
    if len(have) >= n_tracks:
        log(f"{out} already has {len(have)} performances, skipping")
        return
    rz = RemoteZip(MAESTRO_URL)
    meta = rz.read("maestro-v3.0.0/maestro-v3.0.0.csv").decode("utf-8")
    chosen = _select_maestro(list(csv.DictReader(io.StringIO(meta))), n_tracks)
    est = sum(min(rz.entries["maestro-v3.0.0/" + r["audio_filename"]][1],
                  int(MAESTRO_SECONDS * 192000) + (1 << 22)) for r in chosen)
    log(f"maestro: {len(chosen)} performances, about {est / 1e6:.0f} MB to read")
    out.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(chosen, 1):
        rel = _safe_rel(r["audio_filename"])
        if rel is None:
            raise ValueError(f"unsafe member name {r['audio_filename']!r}")
        d = out / rel.stem
        if (d / "audio.flac").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        (d / "notes.mid").write_bytes(rz.read("maestro-v3.0.0/" + r["midi_filename"]))
        # 16-bit stereo at up to 48 kHz: the WAV header plus 60 s fit in this many bytes
        head = rz.read_prefix("maestro-v3.0.0/" + r["audio_filename"], int(MAESTRO_SECONDS * 192000) + (1 << 16))
        y, sr = _wav_prefix_to_mono(head, MAESTRO_SECONDS)
        tmp = d / "audio.part.flac"
        sf.write(str(tmp), y, sr, subtype="PCM_16", format="FLAC")
        (d / "info.json").write_text(json.dumps({**r, "excerpt_s": round(y.size / sr, 3)}, ensure_ascii=False),
                                     encoding="utf-8")
        tmp.replace(d / "audio.flac")
        if i % 10 == 0:
            log(f"  maestro {i}/{len(chosen)}")
    log(f"maestro: {len(chosen)} performances in {out}")


# ----------------------------------------------------------------------------- Demucs
def fetch_demucs(model: str = "htdemucs") -> None:
    from demucs.pretrained import get_model

    get_model(model)
    log(f"demucs model {model} ready")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["guitarset", "babyslakh", "groove", "maestro", "demucs", "all"])
    ap.add_argument("--tracks", type=int, default=None, help="groove: 120, maestro: 100 by default")
    a = ap.parse_args(argv)
    DATA.mkdir(parents=True, exist_ok=True)
    steps = ["demucs", "guitarset", "babyslakh", "groove"] if a.what == "all" else [a.what]
    for s in steps:
        log(f"=== {s}")
        if s == "guitarset":
            fetch_guitarset()
        elif s == "babyslakh":
            fetch_babyslakh()
        elif s == "groove":
            fetch_groove(a.tracks or 120)
        elif s == "maestro":
            fetch_maestro(a.tracks or 100)
        elif s == "demucs":
            fetch_demucs()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
