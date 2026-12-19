"""Study packs: the analysed study in one portable zip, for the desktop app.

Build (developer machine, after the pipeline):  python -m canopy.pack build --out dist/canopy-study-pack.zip
Install (desktop app, from a file or a URL):     done through /api/pack/* in the running server.

The pack holds what the server reads (database, arrays, frozen decision model, spectrograms, validation)
plus playable media: audio re-encoded to mono Opus (first 30.5 s, the analysed part) and images resized.
Reviews and imports made on the build machine are left out. Coordinates stay the coarse 0.25° cells
already in the database; nothing more precise is added.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .paths import ROOT, WORK

PACK_VERSION = 1
WORK_FILES = ["canopy.sqlite", "study_arrays.npz", "study_probs.npz", "decision_model.pkl", "ssl_adapter.pkl",
              "image_results.json", "image_arrays.npz", "validation.json", "audit.json"]
WORK_DIRS = ["audio", "spec"]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _audio(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-t", "30.5", "-ac", "1", "-c:a", "libopus", "-b:a", "48k", str(dst)],
                       capture_output=True)
    return r.returncode == 0 and dst.exists()


def _image(src: Path, dst: Path, edge: int = 1280) -> bool:
    from PIL import Image

    dst.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    im.thumbnail((edge, edge))
    im.save(dst, "JPEG", quality=85)
    return True


def build(out: Path, threads: int = 4) -> dict:
    t = time.time()
    stage = Path(tempfile.mkdtemp(prefix="canopy-pack-"))
    try:
        w = stage / "data" / "work"
        w.mkdir(parents=True)
        for f in WORK_FILES:
            shutil.copy2(WORK / f, w / f)
        for d in WORK_DIRS:
            shutil.copytree(WORK / d, w / d)
        lab = next((ROOT / "models_cache/birdnet/acoustic-models/v3.0").glob("labels_raw-*.csv"))
        (stage / lab.parent.relative_to(ROOT)).mkdir(parents=True)
        shutil.copy2(lab, stage / lab.relative_to(ROOT))

        con = sqlite3.connect(w / "canopy.sqlite")
        con.execute("DELETE FROM reviews")  # reviews belong to the person who made them
        rows = con.execute("SELECT media_id, modality, path FROM media").fetchall()
        jobs, new_paths = [], {}
        for mid, modality, path in rows:
            src = ROOT / path
            if not src.exists():
                continue
            rel = f"data/media/{'audio' if modality == 'audio' else 'image'}/{mid}.{'ogg' if modality == 'audio' else 'jpg'}"
            jobs.append((mid, modality, src, stage / rel))
            new_paths[mid] = rel
        failed = []

        def run(j):
            mid, modality, src, dst = j
            ok = _audio(src, dst) if modality == "audio" else _image(src, dst)
            if not ok:
                failed.append(mid)

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(run, jobs))
        con.executemany("UPDATE media SET path=? WHERE media_id=?", [(p, m) for m, p in new_paths.items() if m not in failed])
        con.commit()
        con.execute("VACUUM")
        con.close()

        manifest = {"pack_version": PACK_VERSION, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "media": len(new_paths) - len(failed), "media_failed": failed,
                    "files": {f: _sha(w / f) for f in WORK_FILES},
                    "note": "Analysed study for Canopy. Sources and licences: README, Data section. Coarse 0.25° cells only."}
        (stage / "pack.json").write_text(json.dumps(manifest, indent=1))
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:  # media is already compressed
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(stage).as_posix())
        manifest["bytes"] = out.stat().st_size
        manifest["seconds"] = round(time.time() - t, 1)
        return manifest
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# ------------------------------------------------------------------------------------------ install
STATUS: dict = {"state": "idle"}
_lock = threading.Lock()


def installed() -> bool:
    return (WORK / "canopy.sqlite").exists() and (WORK / "study_arrays.npz").exists()


def install(zip_path: Path) -> dict:
    """Extract a pack into CANOPY_HOME, refusing any member that would land outside it."""
    STATUS.update(state="installing", detail="Checking the pack")
    home = ROOT.resolve()
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if "pack.json" not in names or "data/work/canopy.sqlite" not in names:
            raise ValueError("This file is not a Canopy study pack.")
        meta = json.loads(z.read("pack.json"))
        if meta.get("pack_version") != PACK_VERSION:
            raise ValueError(f"Pack version {meta.get('pack_version')} is not supported by this app (needs {PACK_VERSION}).")
        for i, n in enumerate(names):
            dst = (home / n).resolve()
            if home not in dst.parents:
                raise ValueError(f"Unsafe path in pack: {n}")
            if i % 200 == 0:
                STATUS.update(detail=f"Extracting {i:,} of {len(names):,} files", progress=i / len(names))
            z.extract(n, home)
    for f in meta.get("files", {}):
        if _sha(WORK / f) != meta["files"][f]:
            raise ValueError(f"{f} did not match its checksum. The pack may be damaged; download it again.")
    STATUS.update(state="installed", detail=f"Study installed: {meta.get('media', 0):,} media files", progress=1.0)
    return meta


def download_and_install(url: str) -> None:
    import httpx

    with _lock:
        tmp = Path(tempfile.mkdtemp(prefix="canopy-dl-")) / "pack.zip"
        try:
            STATUS.update(state="downloading", detail="Connecting", progress=0.0, error=None)
            with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length") or 0)
                got = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
                        got += len(chunk)
                        STATUS.update(detail=f"{got / 1e6:,.0f} of {total / 1e6:,.0f} MB" if total else f"{got / 1e6:,.0f} MB",
                                      progress=got / total if total else None)
            install(tmp)
        except Exception as e:
            STATUS.update(state="error", error=str(e)[:300])
        finally:
            shutil.rmtree(tmp.parent, ignore_errors=True)


def install_file(path: str) -> None:
    with _lock:
        try:
            STATUS.update(state="installing", error=None, progress=0.0)
            install(Path(path))
        except Exception as e:
            STATUS.update(state="error", error=str(e)[:300])


def imports_available() -> bool:
    """Importing new recordings needs the analysis models and torch; a viewer install has neither."""
    try:
        import importlib.util

        return (ROOT / "models_cache/birdnet").exists() and importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(ROOT / "dist" / "canopy-study-pack.zip"))
    b.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    if a.cmd == "build":
        m = build(Path(a.out), a.threads)
        print(json.dumps({k: v for k, v in m.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
