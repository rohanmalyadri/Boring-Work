"""Fetch a stratified, sequence-preserving sample of the SWG Camera Traps dataset (LILA).

Source: Saola Working Group camera traps, Vietnam and Laos, hosted by LILA BC
(https://lila.science/datasets/swg-camera-traps), licence CDLA-Permissive 1.0.
These camera traps are in Southeast Asian tropical forest, NOT the Western Ghats;
Canopy keeps them as a separate study and never pairs them with the Indian audio.

Selection rule (fixed seed, documented): whole sequences are sampled so that burst frames
of the same event stay together. We take up to N sequences per category from the
bounding-box file, plus 'empty' and 'blurred' sequences from the full metadata file.
Images are downloaded once (originals), then a 1280 px derivative is written for the UI.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import io
import json
import random
import zipfile
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "lila_swg"
BASE = "https://storage.googleapis.com/public-datasets-lila/swg-camera-traps/"
UA = "Canopy-biodiversity-research/0.1 (hackathon prototype)"


def get_json(name: str) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / name
    if not zpath.exists():
        with httpx.Client(timeout=300, headers={"User-Agent": UA}) as c:
            r = c.get(BASE + name)
            r.raise_for_status()
            zpath.write_bytes(r.content)
    with zipfile.ZipFile(zpath) as z:
        js = [n for n in z.namelist() if n.endswith(".json")][0]
        return json.loads(z.read(js))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-per-class", type=int, default=6)
    ap.add_argument("--classes", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    bb = get_json("swg_camera_traps.bounding_boxes.with_species.zip")
    full = get_json("swg_camera_traps.zip")
    cats_bb = {c["id"]: c["name"] for c in bb["categories"]}
    cats_full = {c["id"]: c["name"] for c in full["categories"]}
    img_full = {im["id"]: im for im in full["images"]}
    img_bb = {im["id"]: im for im in bb["images"]}

    # sequence -> category (from bbox file), keep sequences whose frames are all present
    seq_frames = collections.defaultdict(list)
    for im in bb["images"]:
        seq_frames[im["seq_id"]].append(im["id"])
    ann_by_img = collections.defaultdict(list)
    for a in bb["annotations"]:
        ann_by_img[a["image_id"]].append(a)
    seq_cat = {}
    for sid, ims in seq_frames.items():
        names = {cats_bb[a["category_id"]] for i in ims for a in ann_by_img[i]}
        if len(names) == 1:
            seq_cat[sid] = names.pop()
        elif len(names) == 2:
            seq_cat[sid] = "|".join(sorted(names))  # genuine multi-species sequence
    by_cat = collections.defaultdict(list)
    for sid, c in seq_cat.items():
        by_cat[c].append(sid)
    skip = {"human", "ignore", "problem", "vehicle", "domestic_dog"}
    single = sorted([c for c in by_cat if "|" not in c and c not in skip], key=lambda c: -len(by_cat[c]))
    chosen = single[: args.classes]
    multi = [c for c in by_cat if "|" in c]

    selected: list[tuple[str, str, str]] = []  # (image_id, label, source)
    for c in chosen:
        sids = sorted(by_cat[c])
        rng.shuffle(sids)
        for sid in sids[: args.seq_per_class]:
            for i in seq_frames[sid][:3]:
                selected.append((i, c, "bbox"))
    for c in sorted(multi)[:3]:
        for sid in sorted(by_cat[c])[:1]:
            for i in seq_frames[sid][:3]:
                selected.append((i, c, "bbox"))
    # empty / blurred / unidentified from the full metadata (image-level labels)
    full_ann = collections.defaultdict(set)
    for a in full["annotations"]:
        full_ann[a["image_id"]].add(cats_full[a["category_id"]])
    full_seq = collections.defaultdict(list)
    for im in full["images"]:
        full_seq[im["seq_id"]].append(im["id"])
    for label, n in (("empty", 8), ("blurred", 5), ("unidentified_animal", 3)):
        sids = sorted({img_full[i]["seq_id"] for i, labs in full_ann.items() if labs == {label} and i in img_full})
        rng.shuffle(sids)
        for sid in sids[:n]:
            for i in full_seq[sid][:3]:
                selected.append((i, label, "full"))

    meta = []
    for iid, label, src in selected:
        im = img_bb.get(iid) or img_full.get(iid)
        boxes = [
            {"label": cats_bb[a["category_id"]], "bbox_xywh_px": a["bbox"]}
            for a in ann_by_img.get(iid, [])
            if "bbox" in a
        ]
        meta.append({**im, "label": label, "label_source": src, "boxes": boxes})

    def dl(m):
        dest = RAW / "images" / m["file_name"]
        small = RAW / "images_1280" / (m["id"] + ".jpg")
        if small.exists():
            return "cached"
        dest.parent.mkdir(parents=True, exist_ok=True)
        small.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not dest.exists():
                with httpx.Client(timeout=120, headers={"User-Agent": UA}) as c:
                    r = c.get(BASE + m["file_name"])
                    if r.status_code != 200:
                        return f"http_{r.status_code}"
                    dest.write_bytes(r.content)
            img = Image.open(io.BytesIO(dest.read_bytes()))
            img.thumbnail((1280, 1280))
            img.convert("RGB").save(small, quality=85)
            return "ok"
        except Exception as e:
            return f"error_{type(e).__name__}"

    with cf.ThreadPoolExecutor(8) as ex:
        status = list(ex.map(dl, meta))
    for m, s in zip(meta, status):
        m["download_status"] = s
    (RAW / "sample_metadata.json").write_text(json.dumps({
        "source": "SWG Camera Traps via LILA BC",
        "url": "https://lila.science/datasets/swg-camera-traps",
        "license": "CDLA-Permissive-1.0",
        "seed": args.seed,
        "selection": f"{args.seq_per_class} sequences x top {args.classes} bbox classes, up to 3 frames each; plus empty/blurred/unidentified sequences",
        "images": meta,
    }, indent=1))
    print(collections.Counter(status), collections.Counter(m["label"] for m in meta))


if __name__ == "__main__":
    main()
