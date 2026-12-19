"""Fetch environmental-noise and animal-sound clips from ESC-50 (Piczak 2015).

ESC-50 clips are 5 s excerpts from freesound.org, licensed CC BY-NC 3.0 (attribution in
meta/esc50.csv). Canopy uses the non-biological classes as *environmental noise* examples
(rain, wind, thunder, water, engines, chainsaw ...) and keeps a few biological classes
(insects, crickets, frog) as out-of-library biological sounds for open-set evaluation.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import io
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "esc50"
BASE = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/"
NOISE = ["rain", "wind", "thunderstorm", "water_drops", "pouring_water", "crackling_fire",
         "chainsaw", "engine", "airplane", "helicopter", "sea_waves", "footsteps"]
BIO_OOD = ["insects", "crickets", "frog"]
PER_CLASS = 40  # all clips of each selected class (8 per fold), so every fold is represented


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60) as c:
        meta = c.get(BASE + "meta/esc50.csv").text
    (RAW / "esc50.csv").write_text(meta)
    rows = list(csv.DictReader(io.StringIO(meta)))
    keep = []
    for cls in NOISE + BIO_OOD:
        rs = sorted([r for r in rows if r["category"] == cls], key=lambda r: r["filename"])
        # one clip per freesound source id first, so the sample is not dominated by one recording
        seen, pick = set(), []
        for r in rs:
            if r["src_file"] not in seen:
                seen.add(r["src_file"])
                pick.append(r)
        keep += rs[:PER_CLASS]  # all clips; freesound source id is kept as the event group

    def dl(r):
        d = RAW / "audio" / r["filename"]
        if d.exists():
            return "cached"
        d.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(timeout=60) as c:
            x = c.get(BASE + "audio/" + r["filename"])
            if x.status_code != 200:
                return f"http_{x.status_code}"
            d.write_bytes(x.content)
        return "ok"

    with cf.ThreadPoolExecutor(8) as ex:
        st = list(ex.map(dl, keep))
    with open(RAW / "selected.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keep[0].keys()) + ["status"])
        w.writeheader()
        for r, s in zip(keep, st):
            w.writerow({**r, "status": s})
    print(len(keep), {s: st.count(s) for s in set(st)})


if __name__ == "__main__":
    main()
