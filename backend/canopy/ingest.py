"""Import validation: signatures, size limits, safe paths, hashing, probing, duplicates.

Every file that enters Canopy gets an audit row with one of three states:
  usable     - signature, decoding and size checks passed
  skipped    - file is valid but outside scope (unsupported type, too large, too short)
  duplicate  - exact byte duplicate (sha256) or near duplicate of an earlier usable file
  error      - corrupted or undecodable; reported as an import error, never as a species outcome
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

AUDIO_EXT = {".wav", ".mp3", ".mpga", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".mp4", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
TABLE_EXT = {".csv", ".json", ".tsv"}
MAX_AUDIO_BYTES = 200 * 1024 * 1024
MAX_IMAGE_BYTES = 40 * 1024 * 1024
MIN_AUDIO_SECONDS = 0.5


@dataclass
class AuditRow:
    path: str
    status: str  # usable | skipped | duplicate | error
    reason: str = ""
    modality: str = ""
    sha256: str = ""
    size_bytes: int = 0
    format: str = ""
    duration_s: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    width: int | None = None
    height: int | None = None
    duplicate_of: str | None = None
    extra: dict = field(default_factory=dict)


def sniff(head: bytes) -> str:
    """Identify the container from magic bytes, independent of the file extension."""
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "ogg"
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return "mp3"
    if head[4:8] == b"ftyp":
        return "mp4"
    if head[:4] == b"\x1aE\xdf\xa3":
        return "webm"
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return "unknown"


AUDIO_SIGS = {"wav", "flac", "ogg", "mp3", "mp4", "webm"}
IMAGE_SIGS = {"jpeg", "png", "webp"}


def safe_resolve(path: Path, root: Path) -> Path | None:
    """Reject symlink escapes and paths outside the import root."""
    try:
        rp = path.resolve(strict=True)
        rr = root.resolve(strict=True)
    except FileNotFoundError:
        return None
    if rr not in rp.parents and rp != rr:
        return None
    return rp


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_audio(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if out.returncode != 0:
        raise ValueError(out.stderr.strip()[:200] or "ffprobe failed")
    d = json.loads(out.stdout)
    st = [s for s in d.get("streams", []) if s.get("codec_type") == "audio"]
    if not st:
        raise ValueError("no audio stream")
    s = st[0]
    dur = float(d.get("format", {}).get("duration") or s.get("duration") or 0)
    return {"duration_s": dur, "sample_rate": int(s.get("sample_rate") or 0),
            "channels": int(s.get("channels") or 0), "codec": s.get("codec_name")}


def decode_audio(path: Path, sr: int, max_seconds: float | None = None, offset: float = 0.0) -> np.ndarray:
    """Decode any supported container to mono float32 at `sr` via ffmpeg (raw inputs untouched)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if offset:
        cmd += ["-ss", f"{offset:.3f}"]
    cmd += ["-i", str(path)]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=300)
    if out.returncode != 0:
        raise ValueError(out.stderr.decode(errors="ignore")[:200] or "ffmpeg decode failed")
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def dhash(img, size: int = 8) -> int:
    g = img.convert("L").resize((size + 1, size), resample=1)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def audio_fingerprint(y: np.ndarray, sr: int) -> np.ndarray:
    """Coarse spectral-envelope fingerprint for near-duplicate detection (re-encodes, trims)."""
    n = 1024
    if len(y) < n * 4:
        return np.zeros(32, dtype=np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(y[: (len(y) // n) * n], n)[::n]
    spec = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1))
    bands = np.array_split(spec, 32, axis=1)
    env = np.log1p(np.stack([b.mean(axis=1) for b in bands], axis=1)).mean(axis=0)
    env = env - env.mean()
    return (env / (np.linalg.norm(env) + 1e-9)).astype(np.float32)


def audit_file(path: Path, root: Path, seen_hash: dict[str, str]) -> AuditRow:
    rel = str(path.relative_to(root)) if root in path.parents else path.name
    rp = safe_resolve(path, root)
    if rp is None:
        return AuditRow(rel, "skipped", "outside import root or broken link")
    ext = path.suffix.lower()
    size = rp.stat().st_size
    if size == 0:
        return AuditRow(rel, "error", "empty file", size_bytes=0)
    with open(rp, "rb") as f:
        head = f.read(16)
    sig = sniff(head)
    if ext in TABLE_EXT:
        return AuditRow(rel, "usable", "metadata table", modality="table", size_bytes=size, format=ext[1:])
    if ext not in AUDIO_EXT | IMAGE_EXT:
        return AuditRow(rel, "skipped", f"unsupported extension {ext or '(none)'}", size_bytes=size, format=sig)
    if ext in AUDIO_EXT and sig not in AUDIO_SIGS:
        return AuditRow(rel, "error", f"extension {ext} but signature '{sig}'", modality="audio", size_bytes=size, format=sig)
    if ext in IMAGE_EXT and sig not in IMAGE_SIGS:
        return AuditRow(rel, "error", f"extension {ext} but signature '{sig}'", modality="image", size_bytes=size, format=sig)
    modality = "audio" if sig in AUDIO_SIGS else "image"
    limit = MAX_AUDIO_BYTES if modality == "audio" else MAX_IMAGE_BYTES
    if size > limit:
        return AuditRow(rel, "skipped", f"exceeds size limit ({size} > {limit} bytes)", modality=modality, size_bytes=size, format=sig)
    digest = sha256_file(rp)
    if digest in seen_hash:
        return AuditRow(rel, "duplicate", "identical bytes", modality=modality, sha256=digest,
                        size_bytes=size, format=sig, duplicate_of=seen_hash[digest])
    row = AuditRow(rel, "usable", "", modality=modality, sha256=digest, size_bytes=size, format=sig)
    try:
        if modality == "audio":
            p = probe_audio(rp)
            row.duration_s, row.sample_rate, row.channels = p["duration_s"], p["sample_rate"], p["channels"]
            row.extra["codec"] = p["codec"]
            if p["duration_s"] < MIN_AUDIO_SECONDS:
                row.status, row.reason = "skipped", f"too short ({p['duration_s']:.2f} s)"
            else:
                # a real decode of the first second catches truncated / corrupt payloads
                y = decode_audio(rp, 16000, max_seconds=1.0)
                if len(y) < 1600:
                    raise ValueError("decoded fewer than 0.1 s of samples")
        else:
            from PIL import Image

            with Image.open(rp) as im:
                im.verify()
            with Image.open(rp) as im:
                im.load()
                row.width, row.height = im.size
                row.extra["dhash"] = f"{dhash(im):016x}"
    except Exception as e:
        row.status, row.reason = "error", f"undecodable: {str(e)[:160]}"
    if row.status == "usable":
        seen_hash[digest] = rel
    return row


def audit_folder(root: Path, max_files: int = 20000) -> list[AuditRow]:
    rows: list[AuditRow] = []
    seen: dict[str, str] = {}
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    for p in files[:max_files]:
        rows.append(audit_file(p, root, seen))
    # near-duplicate images: identical perceptual hash among usable images
    by_hash: dict[str, str] = {}
    for r in rows:
        if r.status == "usable" and r.modality == "image" and r.extra.get("dhash"):
            h = r.extra["dhash"]
            if h in by_hash:
                r.status, r.reason, r.duplicate_of = "duplicate", "near-identical image (perceptual hash)", by_hash[h]
            else:
                by_hash[h] = r.path
    return rows


def summarise(rows: list[AuditRow]) -> dict:
    from collections import Counter

    return {
        "files": len(rows),
        "by_status": dict(Counter(r.status for r in rows)),
        "by_modality": dict(Counter(r.modality or "unknown" for r in rows)),
        "reasons": dict(Counter(r.reason for r in rows if r.status != "usable").most_common(12)),
        "rows": [asdict(r) for r in rows],
    }
