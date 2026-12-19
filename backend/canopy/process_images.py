"""Image evidence.

1. iNaturalist photos attached to the same observation as a sound recording (same observer,
   same observation record; this pairing comes from the source, never invented):
   BioCLIP 2 zero-shot over (a) the reference-library species and (b) a regional checklist
   from the BirdNET+ geomodel at the study's own cells and weeks. Output: a library posterior
   used for late fusion with audio, and an open-vocabulary suggestion for unfamiliar calls.
2. LILA SWG camera traps (Vietnam/Laos; a separate image study, never paired with audio):
   MegaDetector v6 finds animals; BioCLIP 2 names the largest animal crop among the
   dataset's annotated species. Empty frames and blur are triaged before naming.

Writes data/work/image_results.json and data/work/image_arrays.npz.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageStat

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "work"
MODEL_ID = "hf-hub:imageomics/bioclip-2"
MD_WEIGHTS = ROOT / "models_cache/megadetector/MDV6-yolov10-c.pt"
MD_PY = ROOT / ".venv-md/bin/python"


def quality(im: Image.Image) -> dict:
    g = im.convert("L")
    g.thumbnail((512, 512))
    lap = np.asarray(g.filter(ImageFilter.FIND_EDGES), np.float32)
    st = ImageStat.Stat(g)
    hsv = np.asarray(im.convert("HSV").resize((128, 128)), np.float32)
    return {"sharpness": round(float(lap.var()), 2), "brightness": round(float(st.mean[0]), 1),
            "contrast": round(float(st.stddev[0]), 1), "saturation": round(float(hsv[..., 1].mean()), 1),
            "width": im.width, "height": im.height}


class BioCLIP:
    def __init__(self, threads: int = 2):
        import open_clip
        import torch

        torch.set_num_threads(threads)
        os.environ.setdefault("HF_HOME", str(ROOT / "models_cache/hf"))
        self.torch = torch
        self.model, _, self.pre = open_clip.create_model_and_transforms(MODEL_ID)
        self.model.eval()
        self.tok = open_clip.get_tokenizer(MODEL_ID)
        self.scale = float(self.model.logit_scale.exp())

    def text(self, prompts: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(prompts), 64):
                t = self.model.encode_text(self.tok(prompts[i:i + 64]))
                out.append(t / t.norm(dim=-1, keepdim=True))
        return self.torch.cat(out).numpy()

    def image(self, ims: list[Image.Image]) -> np.ndarray:
        with self.torch.no_grad():
            x = self.torch.stack([self.pre(im.convert("RGB")) for im in ims])
            f = self.model.encode_image(x)
            return (f / f.norm(dim=-1, keepdim=True)).numpy()


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def prompt(sci: str, common: str) -> str:
    return f"a photo of {sci} with common name {common}." if common else f"a photo of {sci}."


def regional_checklist(manifest: pd.DataFrame, library: list[str], common: dict) -> list[str]:
    """Union of species the geomodel expects (score >= 0.05) at the study's cells and weeks."""
    from .models.encoders import birdnet_geo, week48

    geo = birdnet_geo()
    au = manifest[(manifest.modality == "audio") & manifest.lat_coarse.notna() & manifest.date.notna()]
    keys = {(round(float(r.lat_coarse), 2), round(float(r.lon_coarse), 2), week48(int(r.date[5:7]), int(r.date[8:10])))
            for r in au.itertuples() if isinstance(r.date, str) and len(r.date) >= 10}
    keep = set(library)
    for k in keys:
        g = geo.predict(*k)
        keep |= {geo.sci[i] for i in np.where(g >= 0.05)[0]}
    return sorted(s for s in keep if " " in s)


def run() -> dict:
    t0 = time.time()
    manifest = pd.read_csv(ROOT / "data/manifests/sample_manifest.csv").drop_duplicates("media_id")
    tax = pd.read_csv(ROOT / "data/manifests/taxonomy.csv")
    split = json.loads((ROOT / "data/manifests/split.json").read_text())
    library = split["library_species"]
    common = {s: c for s, c in zip(tax.species, tax.common_name) if isinstance(c, str) and c}
    lab = pd.read_csv(next((ROOT / "models_cache/birdnet/acoustic-models/v3.0").glob("labels_raw-*.csv")),
                      usecols=["scientific_name", "common_name"])
    for s, c in zip(lab.scientific_name, lab.common_name):
        if isinstance(c, str) and c:
            common.setdefault(s, c)

    bc = BioCLIP(threads=int(os.environ.get("CANOPY_THREADS", "2")))
    results: dict[str, dict] = {}

    # ------------------------------------------------------------------ 1. iNaturalist photos
    region = regional_checklist(manifest, library, common)
    T_lib = bc.text([prompt(s, common.get(s, "")) for s in library])
    T_reg = bc.text([prompt(s, common.get(s, "")) for s in region])
    photos = manifest[(manifest.modality == "image") & (manifest.dataset == "inat_south_india")]
    emb, P_lib, ids = [], [], []
    for i in range(0, len(photos), 8):
        chunk = photos.iloc[i:i + 8]
        ims, ok = [], []
        for r in chunk.itertuples():
            try:
                im = Image.open(ROOT / r.path)
                im.load()
                ims.append(im)
                ok.append(r)
            except Exception as e:  # unreadable file: recorded, not silently dropped
                results[r.media_id] = {"kind": "inat_photo", "status": "error", "reason": str(e)[:120]}
        if not ims:
            continue
        F = bc.image(ims)
        pl = softmax(bc.scale * F @ T_lib.T)
        pr = softmax(bc.scale * F @ T_reg.T)
        for r, im, f, a, b in zip(ok, ims, F, pl, pr):
            top_reg = np.argsort(-b)[:5]
            results[r.media_id] = {
                "kind": "inat_photo", "status": "ok", "observation": r.event_id,
                "quality": quality(im),
                "library_top": [{"species": library[j], "common_name": common.get(library[j], ""), "p": round(float(a[j]), 4)}
                                for j in np.argsort(-a)[:3]],
                "regional_top": [{"species": region[j], "common_name": common.get(region[j], ""), "p": round(float(b[j]), 4),
                                  "in_library": region[j] in library} for j in top_reg],
                "model": "BioCLIP 2 (zero-shot)",
            }
            emb.append(f)
            P_lib.append(a)
            ids.append(r.media_id)
        print(f"photos {min(i + 8, len(photos))}/{len(photos)} {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ 2. camera traps
    ct = manifest[manifest.dataset == "lila_swg_camera_traps"]
    md = {}
    if MD_PY.exists() and MD_WEIGHTS.exists() and len(ct):
        lst = WORK / "md_list.txt"
        lst.write_text("\n".join(str(ROOT / p) for p in ct.path))
        out = WORK / "md_detections.json"
        if not out.exists():
            subprocess.run([str(MD_PY), str(Path(__file__).parent / "models/run_megadetector.py"), str(MD_WEIGHTS), str(lst), str(out)],
                           check=True)
        md = json.loads(out.read_text())
    names = sorted({l for v in ct.label.dropna() for l in str(v).split("|")
                    if l not in ("empty", "blurred") and not l.startswith("unidentified")})
    readable = [n.replace("_group", "").replace("_", " ") for n in names]
    T_ct = bc.text([f"a camera trap photo of a {n}." for n in readable])
    ct_ids, ct_P = [], []
    for r in ct.itertuples():
        p = str(ROOT / r.path)
        try:
            im = Image.open(p)
            im.load()
        except Exception as e:
            results[r.media_id] = {"kind": "camera_trap", "status": "error", "reason": str(e)[:120]}
            continue
        dets = [d for d in md.get(p, []) if d["cls"] == "animal"]
        best = max(dets, key=lambda d: d["conf"], default=None)
        entry = {"kind": "camera_trap", "status": "ok", "quality": quality(im), "detections": md.get(p, []),
                 "md_animal_conf": best["conf"] if best else 0.0, "annotation": r.label,
                 "model": "MegaDetector v6 (YOLOv10-c) + BioCLIP 2 (zero-shot)"}
        if best:
            x0, y0, x1, y1 = best["xyxy_norm"]
            W, H = im.size
            pad = 0.1
            box = (max(0, (x0 - pad * (x1 - x0)) * W), max(0, (y0 - pad * (y1 - y0)) * H),
                   min(W, (x1 + pad * (x1 - x0)) * W), min(H, (y1 + pad * (y1 - y0)) * H))
            crop = im.crop(tuple(int(v) for v in box))
            entry["crop_quality"] = quality(crop)
            entry["crop_area_frac"] = round(float((x1 - x0) * (y1 - y0)), 4)
            pc = softmax(bc.scale * bc.image([crop]) @ T_ct.T)[0]
            entry["species_top"] = [{"label": names[j], "name": readable[j], "p": round(float(pc[j]), 4)} for j in np.argsort(-pc)[:3]]
            ct_P.append(pc)
            ct_ids.append(r.media_id)
        results[r.media_id] = entry

    (WORK / "image_results.json").write_text(json.dumps(results))
    np.savez_compressed(WORK / "image_arrays.npz", photo_ids=np.array(ids), photo_emb=np.array(emb, np.float16),
                        photo_P_lib=np.array(P_lib, np.float32), library=np.array(library), region=np.array(region),
                        ct_ids=np.array(ct_ids), ct_P=np.array(ct_P, np.float32), ct_names=np.array(names))
    summary = {"photos": len(ids), "camera_traps": len(ct), "camera_trap_crops": len(ct_ids),
               "regional_checklist": len(region), "seconds": round(time.time() - t0, 1)}
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    run()
