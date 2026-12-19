"""Build the Canopy sample-study manifest from the raw downloads.

One row per media file. Columns are normalised across sources:
  media_id, modality, dataset, path, source_url, license, attribution,
  event_id (observation / camera sequence / freesound source), recordist (observer or camera),
  site_id (coarse 0.25 deg grid cell, or camera location), lat_coarse, lon_coarse,
  obscured, datetime_local, date, hour, taxon_* (from the source label), label_kind,
  quality_flags, sha256 (filled at audit time)

Exact coordinates are NOT written: iNaturalist already obscures sensitive taxa, and
Canopy further rounds every location to a 0.25 degree cell before anything is exported.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "manifests"

FIELDS = ["media_id", "modality", "dataset", "path", "source_url", "license", "attribution",
          "event_id", "recordist", "site_id", "lat_coarse", "lon_coarse", "obscured", "positional_accuracy_m",
          "datetime_local", "date", "hour", "taxon_id", "taxon_name", "common_name", "taxon_rank",
          "class", "order", "family", "genus", "iconic", "label", "label_kind", "quality_flags", "notes"]


def cell(lat: float, lon: float, step: float = 0.25) -> tuple[float, float, str]:
    la = round(round(lat / step) * step, 2)
    lo = round(round(lon / step) * step, 2)
    return la, lo, f"g{la:+.2f}{lo:+.2f}"


def inat_rows() -> list[dict]:
    pages = sorted((RAW / "inat" / "api").glob("page_*.json"))
    obs = {}
    for p in pages:
        for o in json.loads(p.read_text())["results"]:
            obs[o["id"]] = o
    log = {}
    lp = RAW / "inat" / "download_log.json"
    if lp.exists():
        for x in json.loads(lp.read_text()):
            log[x["url"]] = x
    rows = []
    for oid, o in sorted(obs.items()):
        t = o.get("taxon") or {}
        anc = {a.get("rank"): a.get("name") for a in (t.get("ancestors") or [])}
        loc = o.get("location")
        la = lo = None
        site = ""
        if loc:
            lat, lon = map(float, loc.split(","))
            la, lo, site = cell(lat, lon)
        dt = o.get("time_observed_at") or ""
        date = o.get("observed_on") or ""
        tz_note = ""
        if dt:
            # iNat returns time in the uploader's account time zone; normalise to India Standard Time
            import datetime as _d
            tt = _d.datetime.fromisoformat(dt.replace("Z", "+00:00"))
            ist = tt.astimezone(_d.timezone(_d.timedelta(hours=5, minutes=30)))
            if tt.utcoffset() != ist.utcoffset():
                tz_note = f"time normalised to IST from UTC{dt[19:]}"
            dt = ist.isoformat()
            date = dt[:10]
        hour = dt[11:13] if len(dt) >= 13 else ""
        base = dict(
            dataset="inat_south_india", event_id=f"inat_obs_{oid}",
            recordist=f"inat_user_{(o.get('user') or {}).get('id')}",
            site_id=site, lat_coarse=la, lon_coarse=lo, obscured=o.get("obscured"),
            positional_accuracy_m=o.get("positional_accuracy"),
            datetime_local=dt, date=date, hour=hour,
            taxon_id=t.get("id"), taxon_name=t.get("name"), common_name=t.get("preferred_common_name"),
            taxon_rank=t.get("rank"), iconic=t.get("iconic_taxon_name"), quality_flags=tz_note,
            label=t.get("name"), label_kind="community_research_grade",
            notes=f"https://www.inaturalist.org/observations/{oid}",
        )
        # iNat API v1 returns ancestor_ids only; ranks are resolved later from the taxonomy cache
        for k in ("class", "order", "family", "genus"):
            base[k] = anc.get(k, "")
        for s in o.get("sounds") or []:
            url = s.get("file_url")
            st = log.get(url, {})
            if not url or st.get("status") not in ("ok", "cached"):
                continue
            rows.append({**base, "media_id": f"snd_{s['id']}", "modality": "audio", "path": st["dest"],
                         "source_url": url.split("?")[0], "license": s.get("license_code"),
                         "attribution": s.get("attribution")})
        for p in (o.get("photos") or [])[:2]:
            url = (p.get("url") or "").replace("/square.", "/medium.")
            st = log.get(url, {})
            if st.get("status") not in ("ok", "cached"):
                continue
            rows.append({**base, "media_id": f"img_{p['id']}", "modality": "image", "path": st["dest"],
                         "source_url": url, "license": p.get("license_code"),
                         "attribution": p.get("attribution")})
    return rows


def esc_rows() -> list[dict]:
    sel = RAW / "esc50" / "selected.csv"
    if not sel.exists():
        return []
    rows = []
    noise = {"rain", "wind", "thunderstorm", "water_drops", "pouring_water", "crackling_fire", "chainsaw",
             "engine", "airplane", "helicopter", "sea_waves", "footsteps"}
    for r in csv.DictReader(open(sel)):
        if r["status"] not in ("ok", "cached"):
            continue
        kind = "environmental_noise" if r["category"] in noise else "biological_out_of_library"
        rows.append(dict(
            media_id=f"esc_{Path(r['filename']).stem}", modality="audio", dataset="esc50",
            path=f"data/raw/esc50/audio/{r['filename']}",
            source_url=f"https://freesound.org/s/{r['src_file']}/", license="cc-by-nc-3.0",
            attribution=f"ESC-50 (Piczak 2015), freesound clip {r['src_file']}",
            event_id=f"freesound_{r['src_file']}", recordist=f"freesound_src_{r['src_file']}",
            site_id="", label=r["category"], label_kind=kind, taxon_name="", common_name=r["category"].replace("_", " "),
            quality_flags="", notes=f"ESC-50 fold {r['fold']}",
        ))
    return rows


def swg_rows() -> list[dict]:
    meta = RAW / "lila_swg" / "sample_metadata.json"
    if not meta.exists():
        return []
    d = json.loads(meta.read_text())
    rows = []
    for m in d["images"]:
        if m.get("download_status") not in ("ok", "cached"):
            continue
        dt = (m.get("datetime") or "")[:19]
        rows.append(dict(
            media_id=f"ct_{m['id'][:13]}", modality="image", dataset="lila_swg_camera_traps",
            path=f"data/raw/lila_swg/images_1280/{m['id']}.jpg",
            source_url="https://storage.googleapis.com/public-datasets-lila/swg-camera-traps/" + m["file_name"],
            license="cdla-permissive-1.0", attribution="Saola Working Group / LILA BC",
            event_id=f"seq_{m['seq_id'][:13]}", recordist=f"camera_{m['location']}",
            site_id=f"swg_{m['location']}", datetime_local=dt, date=dt[:10], hour=dt[11:13],
            label=m["label"], label_kind="dataset_annotation", common_name=m["label"].replace("_", " "),
            quality_flags="blurred" if m["label"] == "blurred" else "",
            notes=json.dumps({"frame_num": m.get("frame_num"), "seq_num_frames": m.get("seq_num_frames"),
                              "boxes": m.get("boxes"), "orig_w": m.get("width"), "orig_h": m.get("height"),
                              "label_source": m.get("label_source"), "corrupt_flag": m.get("corrupt")}),
        ))
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = inat_rows() + esc_rows() + swg_rows()
    with open(OUT / "sample_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
