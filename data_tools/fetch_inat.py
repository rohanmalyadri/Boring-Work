"""Fetch a traceable, openly licensed iNaturalist sample for the Canopy sample study.

Scope: research-grade observations with sound recordings from four South Indian
states that span the Western Ghats (Kerala, Karnataka, Tamil Nadu, Goa).
Only sounds released under CC0 / CC BY / CC BY-NC / CC BY-SA / CC BY-NC-SA are kept.
Photos attached to the *same observation* are downloaded only when their own licence is
open; they are the only image-audio pairs Canopy treats as aligned (same observer,
same observation record).

Every API page is stored verbatim under data/raw/inat/api/ so that the manifest can
be regenerated and audited. Media is downloaded once and never modified.

Usage:
  python data_tools/fetch_inat.py --max-obs 2700 --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "inat"
API = "https://api.inaturalist.org/v1/observations"
UA = "Canopy-biodiversity-research/0.1 (hackathon prototype)"
OPEN = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"
OPEN_SET = set(OPEN.split(","))
PLACES = "9627,7043,6842,10791"  # Kerala, Karnataka, Tamil Nadu, Goa
MAX_SOUND_BYTES = 25 * 1024 * 1024


def fetch_pages(max_obs: int) -> list[dict]:
    (RAW / "api").mkdir(parents=True, exist_ok=True)
    out: list[dict] = []
    id_above = 0
    page = 0
    with httpx.Client(headers={"User-Agent": UA}, timeout=60) as c:
        while len(out) < max_obs:
            cache = RAW / "api" / f"page_{page:03d}_above_{id_above}.json"
            if cache.exists():
                data = json.loads(cache.read_text())
            else:
                params = dict(place_id=PLACES, sounds="true", quality_grade="research",
                              sound_license=OPEN, per_page=200, order_by="id", order="asc",
                              id_above=id_above)
                for attempt in range(5):
                    r = c.get(API, params=params)
                    if r.status_code == 200:
                        break
                    time.sleep(3 * (attempt + 1))
                r.raise_for_status()
                data = r.json()
                cache.write_text(json.dumps(data))
                time.sleep(1.1)  # iNat asks for <= 1 request / second
            res = data.get("results", [])
            if not res:
                break
            out.extend(res)
            id_above = res[-1]["id"]
            page += 1
            print(f"page {page}: total {len(out)} / {data.get('total_results')}", flush=True)
    return out[:max_obs]


def download(url: str, dest: Path, max_bytes: int) -> tuple[str, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return str(dest), "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with httpx.Client(headers={"User-Agent": UA}, timeout=120, follow_redirects=True) as c:
            with c.stream("GET", url) as r:
                if r.status_code != 200:
                    return "", f"http_{r.status_code}"
                cl = int(r.headers.get("content-length") or 0)
                if cl and cl > max_bytes:
                    return "", f"too_large_{cl}"
                size = 0
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_bytes(1 << 16):
                        size += len(chunk)
                        if size > max_bytes:
                            f.close()
                            tmp.unlink(missing_ok=True)
                            return "", f"too_large_stream_{size}"
                        f.write(chunk)
                tmp.rename(dest)
        return str(dest), "ok"
    except Exception as e:  # network errors are logged, not fatal
        return "", f"error_{type(e).__name__}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-obs", type=int, default=2700)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-media", action="store_true")
    args = ap.parse_args()
    obs = fetch_pages(args.max_obs)
    jobs = []
    for o in obs:
        for s in o.get("sounds") or []:
            if s.get("hidden") or (s.get("license_code") or "") not in OPEN_SET or not s.get("file_url"):
                continue
            url = s["file_url"]
            ext = url.split("?")[0].rsplit(".", 1)[-1].lower()[:5]
            jobs.append((url, RAW / "sounds" / f"{s['id']}.{ext}", MAX_SOUND_BYTES))
        for p in (o.get("photos") or [])[:2]:
            if (p.get("license_code") or "") not in OPEN_SET or not p.get("url"):
                continue
            url = p["url"].replace("/square.", "/medium.")
            ext = url.split("?")[0].rsplit(".", 1)[-1].lower()[:4]
            jobs.append((url, RAW / "photos" / f"{p['id']}.{ext}", 8 * 1024 * 1024))
    print(f"{len(obs)} observations, {len(jobs)} media files queued", flush=True)
    if args.no_media:
        return
    log = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(download, u, d, m): (u, d) for u, d, m in jobs}
        for i, f in enumerate(cf.as_completed(futs)):
            u, d = futs[f]
            path, status = f.result()
            log.append({"url": u, "dest": str(d.relative_to(ROOT)), "status": status})
            if i % 100 == 0:
                print(f"media {i}/{len(jobs)} last={status}", flush=True)
    (RAW / "download_log.json").write_text(json.dumps(log, indent=0))
    bad = [x for x in log if x["status"] not in ("ok", "cached")]
    print(f"done: {len(log) - len(bad)} ok, {len(bad)} skipped/failed", flush=True)


if __name__ == "__main__":
    main()
