"""Canopy command line.

  python -m canopy.cli audit            # import audit of the sample study (signatures, hashes, duplicates)
  python -m canopy.cli process-audio    # acoustic pipeline over every usable audio file (resumable)
  python -m canopy.cli process-images   # image pipeline (iNat photos + camera traps)
  python -m canopy.cli build            # split, library, decisions, clusters, ranking -> SQLite
  python -m canopy.cli evaluate         # frozen evaluation -> data/work/validation.json
  python -m canopy.cli serve            # API + built frontend on http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "work"
MANIFEST = ROOT / "data" / "manifests" / "sample_manifest.csv"


def cmd_audit(args) -> None:
    from .ingest import audit_file, summarise

    m = pd.read_csv(MANIFEST)
    root = ROOT / "data" / "raw"
    seen: dict[str, str] = {}
    rows = []
    t = time.time()
    for i, r in enumerate(m.itertuples()):
        p = ROOT / r.path
        row = audit_file(p, root, seen)
        row.extra["media_id"] = r.media_id
        rows.append(row)
        if i % 500 == 0:
            print(f"audit {i}/{len(m)} {time.time() - t:.0f}s", flush=True)
    # near-duplicate photos (perceptual hash) among usable images
    by_hash: dict[str, str] = {}
    for row in rows:
        if row.status == "usable" and row.modality == "image" and row.extra.get("dhash"):
            h = row.extra["dhash"]
            if h in by_hash:
                row.status, row.reason, row.duplicate_of = "duplicate", "near-identical image (perceptual hash)", by_hash[h]
            else:
                by_hash[h] = row.path
    s = summarise(rows)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "audit.json").write_text(json.dumps(s, indent=0))
    print(json.dumps({k: v for k, v in s.items() if k != "rows"}, indent=1))


def cmd_process_audio(args) -> None:
    import os

    os.environ["CANOPY_THREADS"] = str(args.threads)
    from .process_audio import process

    m = pd.read_csv(MANIFEST)
    audit = {}
    ap = WORK / "audit.json"
    if ap.exists():
        audit = {r["extra"].get("media_id"): r for r in json.loads(ap.read_text())["rows"]}
    a = m[m.modality == "audio"].drop_duplicates("media_id")
    if args.dataset:
        a = a[a.dataset == args.dataset]
    if args.shards > 1:
        a = a.iloc[args.shard::args.shards]
    if args.limit:
        a = a.head(args.limit)
    errs = []
    t = time.time()
    for i, r in enumerate(a.itertuples()):
        au = audit.get(r.media_id)
        if au and au["status"] != "usable":
            continue
        try:
            process(r.media_id, ROOT / r.path)
        except Exception as e:
            errs.append({"media_id": r.media_id, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            traceback.print_exc(limit=1)
        if i % 50 == 0:
            el = time.time() - t
            print(f"audio {i}/{len(a)} {el:.0f}s ({el / (i + 1):.2f}s/file)", flush=True)
    (WORK / f"process_audio_errors_{args.dataset or 'all'}_{args.shard}.json").write_text(json.dumps(errs, indent=1))
    print(f"done; {len(errs)} errors")


def cmd_reband(args) -> None:
    """Recompute frequency bands / refined bounds of cached recordings (no model inference)."""
    from .process_audio import reband

    m = pd.read_csv(MANIFEST)
    a = m[m.modality == "audio"].drop_duplicates("media_id")
    if args.shards > 1:
        a = a.iloc[args.shard::args.shards]
    t, n = time.time(), 0
    for r in a.itertuples():
        if not (WORK / "audio" / f"{r.media_id}.json").exists():
            continue
        try:
            reband(r.media_id, ROOT / r.path)
            n += 1
        except Exception as e:
            print("reband error", r.media_id, e)
        if n % 200 == 0:
            print(f"reband {n} {time.time() - t:.0f}s", flush=True)
    print(f"reband done: {n} recordings")


def cmd_process_images(args) -> None:
    from .process_images import run

    run()


def cmd_build(args) -> None:
    from .build import build

    build()


def cmd_evaluate(args) -> None:
    from .evaluate import run

    run(fast=args.fast)


def cmd_serve(args) -> None:
    import uvicorn

    uvicorn.run("canopy.api:app", host=args.host, port=args.port)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="canopy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit")
    p = sub.add_parser("process-audio")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dataset", default="")
    sub.add_parser("process-images")
    p = sub.add_parser("reband")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    sub.add_parser("build")
    p = sub.add_parser("evaluate")
    p.add_argument("--fast", action="store_true", help="skip the noise-mixing robustness experiment")
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    {"audit": cmd_audit, "process-audio": cmd_process_audio, "process-images": cmd_process_images, "reband": cmd_reband,
     "build": cmd_build, "evaluate": cmd_evaluate, "serve": cmd_serve}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
