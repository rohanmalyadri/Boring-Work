"""Canopy HTTP API (FastAPI). Serves the built frontend from frontend/dist when present."""
from __future__ import annotations

import datetime as dt
import html
import json
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .store import DB, REVIEW_ROLES, ROOT, WORK, Store, _short

app = FastAPI(title="Canopy", version="0.1")
STORE: Store | None = None
from .paths import DIST
IMPORTS: dict[str, dict] = {}


def store() -> Store:
    global STORE
    if STORE is None:
        STORE = Store()
    return STORE


SPACE_NAMES = {"birdnet_embedding": "BirdNET embedding", "ssl_audiomae": "Audio-MAE self-supervised embedding",
               "ssl_adapted": "Self-supervised adapted embedding (contrastive head trained on this study's unlabelled audio)"}


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, float) and o != o:
        return None
    return o


# ---------------------------------------------------------------------------------------- study
@app.get("/api/study")
def study():
    s = store()
    ev = s.ev
    review = ev[ev.role.isin(["cal", "test"])]
    m = s.media
    recurring = [c for c in s.clusters.values() if c.get("n_recordists", 1) >= 2]
    val = {}
    vp = WORK / "validation.json"
    if vp.exists():
        v = json.loads(vp.read_text())
        val = {"headline": v.get("headline")}
    return clean({
        "name": "Western Ghats acoustic sample study",
        "region": "Kerala, Karnataka, Tamil Nadu and Goa (India)",
        "counts": {
            "recordings": int(ev.media_id.nunique()), "events": int(len(ev)),
            "review_recordings": int(review.media_id.nunique()), "review_events": int(len(review)),
            "library_recordings": int(ev[ev.role == "library"].media_id.nunique()),
            "recordists": int(m[(m.modality == "audio") & (m.dataset == "inat_south_india")].recordist.nunique()),
            "sites": int(m[m.dataset == "inat_south_india"].site_id.nunique()),
            "library_species": len(s.build["classes"]),
            "photos": int((m.modality == "image").sum()),
        },
        "outcomes_review": review.outcome.value_counts().to_dict(),
        "outcomes_review_recordings": review[review.primary == 1].outcome.value_counts().to_dict(),
        "patterns": {"total": len(s.clusters), "recurring_across_recordists": len(recurring),
                     "discovery_space": s.discovery_space},
        "imports": int((ev.role == "import").sum()),
        "thresholds": s.thresholds,
        "build": {k: v for k, v in s.build.items() if k != "classes"},
        "provenance": provenance(),
        "caveats": [
            "Opportunistic citizen-science recordings: effort is uneven across sites, seasons and recordists, so counts are not abundance.",
            "Unknown species are simulated by holding whole species out of the reference library; BirdNET's embedding network was trained by its authors on many of them.",
            "Locations are rounded to 0.25° cells; iNaturalist obscures sensitive taxa before release.",
            "Analysis covers the first 30 s of each recording.",
        ],
        **val,
    })


def provenance():
    return [
        {"dataset": "iNaturalist research-grade sound observations", "scope": "Kerala, Karnataka, Tamil Nadu, Goa",
         "licence": "CC0 / CC BY / CC BY-NC / CC BY-SA / CC BY-NC-SA (per file)",
         "url": "https://www.inaturalist.org", "fetch": "python data_tools/fetch_inat.py"},
        {"dataset": "ESC-50 environmental sounds (Piczak 2015)", "scope": "12 noise classes + insects, crickets, frog",
         "licence": "CC BY-NC 3.0", "url": "https://github.com/karolpiczak/ESC-50", "fetch": "python data_tools/fetch_esc50.py"},
        {"dataset": "SWG Camera Traps (Saola Working Group, LILA BC)", "scope": "Vietnam and Laos — separate study, never paired with Indian audio",
         "licence": "CDLA-Permissive 1.0", "url": "https://lila.science/datasets/swg-camera-traps", "fetch": "python data_tools/fetch_lila_swg.py"},
    ]


# ---------------------------------------------------------------------------------------- queue
def _group(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """One item per recording (its highest-priority event), then one per unfamiliar pattern."""
    ev = ev.drop_duplicates("media_id")
    key = np.where((ev.outcome == "unfamiliar") & (ev.cluster != -1), "c" + ev.cluster.astype(str), "m" + ev.media_id)
    ev = ev.assign(qgroup=key)
    sizes = ev.qgroup.value_counts()
    ev = ev.drop_duplicates("qgroup")
    return ev, {e: int(sizes[g]) - 1 for e, g in zip(ev.event_id, ev.qgroup) if sizes[g] > 1}


def pattern_closest(s: Store, members) -> dict | None:
    """The closest any member of a pattern comes to a library recording (k-NN, BirdNET space).
    One definition, used by the queue, the field desk and the atlas."""
    best = None
    for nr in s.ev.loc[list(members)].nearest_refs:
        if nr and (best is None or float(nr[0][1]) > best[1]):
            best = (int(nr[0][0]), float(nr[0][1]))
    if best is None:
        return None
    sp = s.ev.at[best[0], "truth_label"]
    return {"species": sp, "common_name": s.common.get(sp, ""), "similarity": round(best[1], 3)}


@app.get("/api/queue")
def queue(outcome: str = "", limit: int = 200, site: str = "", recordist: str = "", status: str = "", source: str = "",
          group: int = 1):
    """Ranked review queue. group=1 (default): one item per recording (its highest-priority event),
    and one item per unfamiliar pattern (its highest-priority recording), with the hidden count."""
    s = store()
    ev = s.ev[s.ev.role.isin(REVIEW_ROLES)]
    if source == "import":
        ev = ev[ev.role == "import"]
    if outcome:
        ev = ev[ev.outcome.isin(outcome.split(","))]
    if site:
        ev = ev[ev.site_id == site]
    ev = ev.sort_values("priority", ascending=False)
    rv = reviews_latest()
    if status:
        ev = ev[ev.event_id.map(lambda e: rv.get(e, "unreviewed")).isin(status.split(","))]
    hidden: dict[str, int] = {}
    if group:
        ev, hidden = _group(ev)
    # filter counts in the same unit as the list (grouped items), ignoring the outcome filter
    base = s.ev[s.ev.role.isin(REVIEW_ROLES)]
    if source == "import":
        base = base[base.role == "import"]
    if site:
        base = base[base.site_id == site]
    base = base.sort_values("priority", ascending=False)
    if status:
        base = base[base.event_id.map(lambda e: rv.get(e, "unreviewed")).isin(status.split(","))]
    counts = {o: int(len(_group(base[base.outcome == o])[0] if group else base[base.outcome == o]))
              for o in ("unfamiliar", "ambiguous", "known", "noise")}
    counts["all"] = int(len(_group(base)[0] if group else base))
    items = []
    for pos, (_, r) in enumerate(ev.head(limit).iterrows()):
        d = s.event_summary(r)
        d["review"] = rv.get(r.event_id)
        d["position"] = pos + 1
        d["pattern_more"] = hidden.get(r.event_id, 0)
        if group and r.outcome == "unfamiliar" and r.cluster != -1 and int(r.cluster) in s.clusters:
            d["nearest"] = pattern_closest(s, s.clusters[int(r.cluster)]["members"])
            if d["nearest"]:
                d["nearest"]["scope"] = "pattern"
        elif r.nearest_refs:
            sp = s.ev.at[int(r.nearest_refs[0][0]), "truth_label"]
            d["nearest"] = {"species": sp, "common_name": s.common.get(sp, ""), "similarity": round(float(r.nearest_refs[0][1]), 3),
                            "scope": "event"}
        else:
            d["nearest"] = None
        items.append(d)
    return clean({"items": items, "total": int(len(ev)), "grouped": bool(group), "counts": counts})


# ---------------------------------------------------------------------------------------- observation
@app.get("/api/observation/{media_id}")
def observation(media_id: str):
    s = store()
    if media_id not in s.media.index:
        raise HTTPException(404, "unknown observation")
    m = s.media.loc[media_id]
    rec = s.recording(media_id)
    evs = s.ev[s.ev.media_id == media_id].sort_values("t0")
    rv = reviews_latest()
    events = []
    for _, r in evs.iterrows():
        d = s.event_summary(r)
        # alternatives: classifier share is NOT a calibrated probability
        head = r["head"]
        d["alternatives"] = alternatives(s, r)
        d["nearest_references"] = [s.reference(int(i), sim) for i, sim in r["nearest_refs"][:3]]
        d["geo_plausibility"] = r["geo_plausibility"]
        d["geo_expected_outside_library"] = [{"species": sp, "common_name": s.common.get(sp, ""), "score": sc}
                                             for sp, sc in (r["geo_expected_outside_library"] or [])]
        d["quality"] = {"snr_db": r.snr_db, "flatness": r.flatness, "low_ratio": r.low_ratio,
                        "clip_frac": r.clip_frac, "background_only": bool(r.background_only)}
        d["review"] = rv.get(r.event_id)
        d["truth"] = {"category": r.truth, "label": r.truth_label, "pool": r.pool,
                      "common_name": s.common.get(r.truth_label, "") if isinstance(r.truth_label, str) else ""}
        d["baselines"] = {"closed_set": r.species_pred, "msp": r.base_msp}
        d["fusion"] = s.fusion(int(r.row), s.photos_by_obs.get(m.event_id, [])) if r.role != "import" else None
        events.append(d)
    photos = []
    for pid in s.photos_by_obs.get(m.event_id, []):
        pm = s.media.loc[pid]
        photos.append({"media_id": pid, "url": f"/media/image/{pid}", "license": pm.license,
                       "attribution": pm.attribution, "source_url": pm.source_url,
                       "analysis": s.image_results.get(pid)})
    issues = []
    if rec["duration_analysed_s"] >= 29.9:
        issues.append("Recording longer than 30 s: only the first 30 s were analysed.")
    if not isinstance(m.datetime_local, str) or not m.datetime_local:
        issues.append("No time of day in the source record.")
    if str(m.obscured) == "True" or m.obscured is True:
        issues.append("Location obscured by the source for sensitive taxa.")
    return clean({
        "media": {"media_id": media_id, "dataset": m.dataset, "audio_url": f"/media/audio/{media_id}",
                  "source_url": m.source_url, "observation_url": m.notes if str(m.notes).startswith("http") else None,
                  "license": m.license, "attribution": m.attribution, "date": m.date, "datetime_local": m.datetime_local,
                  "site_id": m.site_id, "lat_coarse": m.lat_coarse, "lon_coarse": m.lon_coarse,
                  "recordist": _short(m.recordist), "observation_group": m.event_id,
                  "role": evs.role.iloc[0] if len(evs) else None},
        "duration_analysed_s": rec["duration_analysed_s"],
        "spectrogram": rec["spectrogram"],
        "activity": [{"t0": w["t0"], "t1": w["t1"], "bio": w["bio_max"], "snr_db": w["snr_db"]} for w in rec["windows"]],
        "events": events,
        "photos": photos,
        "issues": issues,
        "processing": [
            {"step": "Import audit", "detail": "signature, size, SHA-256, decode check"},
            {"step": "Decode", "detail": "ffmpeg → mono 32 kHz and 16 kHz (original untouched)"},
            {"step": "Windows", "detail": f"{len(rec['windows'])} × 3 s windows, 1.5 s hop"},
            {"step": "Acoustic model", "detail": rec["models"]["acoustic"]},
            {"step": "Self-supervised encoder", "detail": rec["models"]["ssl"]},
            {"step": "Events", "detail": f"{len(rec['events'])} event(s) from active windows"},
            {"step": "Decision", "detail": "calibrated four-outcome rule (thresholds fitted on calibration split)"},
        ],
    })


def alternatives(s: Store, r) -> list[dict]:
    """Top library species by classifier share, with cosine similarity to that species' closest reference."""
    from .build import l2n  # noqa: F401

    out = []
    head = r["head"] or {}
    refs = s.ev[(s.ev.role == "library") & (s.ev.truth == "known") & (s.ev.primary == 1)]
    x = s.Xbn[int(r["row"])]
    lib = refs.truth_label.values
    sims = s.Xbn[refs.row.values] @ x
    best = {}
    for sp, sim in zip(lib, sims):
        if sim > best.get(sp, -1):
            best[sp] = float(sim)
    for sp, sim in sorted(best.items(), key=lambda kv: -kv[1])[:4]:
        out.append({"species": sp, "common_name": s.common.get(sp, ""), "similarity": round(sim, 3)})
    return out


# ---------------------------------------------------------------------------------------- atlas
@app.get("/api/atlas")
def atlas():
    s = store()
    ev = s.ev[s.ev.layout_x.notna()]
    pts = []
    for _, r in ev.iterrows():
        pts.append({"row": int(r.row), "event_id": r.event_id, "media_id": r.media_id, "x": r.layout_x, "y": r.layout_y,
                    "outcome": r.outcome if r.role != "library" else "reference", "role": r.role,
                    "species": r.species_pred if r.role != "library" else r.truth_label,
                    "common_name": s.common.get(r.species_pred if r.role != "library" else r.truth_label, ""),
                    "cluster": int(r.cluster) if r.cluster != -1 else None, "recordist": _short(r.recordist),
                    "site_id": r.site_id, "date": r.date, "dataset": r.dataset, "priority": r.priority})
    return clean({"points": pts, "clusters": [cluster_card(s, c) for c in sorted(s.clusters)],
                  "space": SPACE_NAMES.get(s.discovery_space, s.discovery_space)
                           + " (chosen on the calibration split), UMAP to 2-D for display only",
                  "note": "Distance shows similarity of learned sound representations, not geographic distance."})


def cluster_card(s: Store, cid: int) -> dict:
    c = s.clusters[cid]
    mem = s.ev.loc[c["members"]]
    # nearest reference recording of each member (kNN in the BirdNET space), as in the queue
    near = [s.ev.at[int(nr[0][0]), "truth_label"] for nr in mem.nearest_refs if nr]
    preds = pd.Series(near).value_counts() if near else mem.species_pred.value_counts()
    truth = mem.truth_label.value_counts()
    return {"cluster_id": cid, "n_events": c["n_events"], "n_recordings": c["n_recordings"],
            "n_recordists": c.get("n_recordists"), "recordists": [_short(x) for x in c.get("recordists", [])],
            "dominant_recordist_share": c.get("dominant_recordist_share"),
            "n_sites": int(mem.site_id.nunique()), "n_observations": int(mem.obs_id.nunique()),
            "cohesion": c["cohesion"], "background_cohesion": c["background_cohesion"],
            "medoid_event": s.ev.loc[c["medoid"]].event_id, "medoid_media": s.ev.loc[c["medoid"]].media_id,
            "nearest_library_species": [{"species": k, "common_name": s.common.get(k, ""), "n": int(v)} for k, v in preds.head(3).items()],
            "closest": pattern_closest(s, c["members"]),
            "source_labels": [{"species": k, "common_name": s.common.get(k, ""), "n": int(v)} for k, v in truth.head(4).items()],
            "mean_priority": round(float(mem.priority.mean()), 4),
            "top_priority": round(float(mem.priority.max()), 4),
            "date_range": [mem.date.min(), mem.date.max()],
            "quality_concerns": quality_concerns(c, mem)}


def quality_concerns(c, mem) -> list[str]:
    q = []
    if c.get("n_recordists", 0) <= 1:
        q.append("Single recordist: device, site or individual could explain the grouping.")
    elif c.get("dominant_recordist_share", 0) > 0.6:
        q.append(f"One recordist contributes {100 * c['dominant_recordist_share']:.0f}% of events.")
    if c["n_events"] > c["n_recordings"]:
        q.append(f"{c['n_events'] - c['n_recordings']} events are repeats within the same recordings.")
    if c["background_cohesion"] > 0.5 * c["cohesion"]:
        q.append("Background windows are also similar: recording conditions may contribute.")
    if (mem.snr_db < 10).mean() > 0.5:
        q.append("Most members have low signal-to-background ratio (< 10 dB).")
    return q


@app.get("/api/cluster/{cid}")
def cluster(cid: int):
    s = store()
    if cid not in s.clusters:
        raise HTTPException(404, "unknown cluster")
    card = cluster_card(s, cid)
    mem = s.ev.loc[s.clusters[cid]["members"]].sort_values("p_bio", ascending=False)
    card["members"] = [s.event_summary(r, with_reason=False) for _, r in mem.iterrows()]
    # representative clips: medoid first, then most distinct recordists
    reps, seen = [], set()
    for _, r in mem.iterrows():
        if r.recordist in seen:
            continue
        seen.add(r.recordist)
        rec = s.recording(r.media_id)
        reps.append({"event_id": r.event_id, "media_id": r.media_id, "t0": r.t0, "t1": r.t1, "f_low": r.f_low,
                     "f_high": r.f_high, "spectrogram": rec["spectrogram"], "recordist": _short(r.recordist),
                     "date": r.date, "site_id": r.site_id})
        if len(reps) >= 4:
            break
    card["representatives"] = reps
    refs = []
    for i, sim in s.ev.loc[s.clusters[cid]["medoid"]].nearest_refs[:3]:
        refs.append(s.reference(int(i), sim))
    card["nearest_references"] = refs
    rec_counts = mem.recordist.value_counts()
    card["challenge_options"] = {
        "recordists": [{"id": k, "label": _short(k), "events": int(v)} for k, v in rec_counts.items()],
        "collapse_repeats": bool(mem.obs_id.nunique() < len(mem)),
        "mute_sources": ["geo"] if mem.geo_plausibility.notna().any() else [],
    }
    return clean(card)


class ChallengeIn(BaseModel):
    exclude_recordists: list[str] = []
    collapse_repeats: bool = False
    mute_sources: list[str] = []


@app.post("/api/cluster/{cid}/challenge")
def challenge_ep(cid: int, body: ChallengeIn):
    from .challenge import challenge

    s = store()
    if cid not in s.clusters:
        raise HTTPException(404, "unknown cluster")
    t = time.time()
    with s.lock:
        out = challenge(s, cid, body.exclude_recordists, body.collapse_repeats, body.mute_sources)
    out["latency_ms"] = round(1000 * (time.time() - t), 1)
    out["challenge"] = body.model_dump()
    return clean(out)


# ---------------------------------------------------------------------------------------- reviews
class ReviewIn(BaseModel):
    event_id: str
    action: str
    note: str = ""


ACTIONS = {"review_later", "likely_artefact", "needs_field_check", "clear"}


def reviews_latest() -> dict[str, str]:
    con = sqlite3.connect(DB)
    rows = con.execute("SELECT event_id, action FROM reviews WHERE undone = 0 ORDER BY id").fetchall()
    con.close()
    out = {}
    for e, a in rows:
        if a == "clear":
            out.pop(e, None)
        else:
            out[e] = a
    return out


@app.post("/api/reviews")
def add_review(body: ReviewIn):
    if body.action not in ACTIONS:
        raise HTTPException(400, f"action must be one of {sorted(ACTIONS)}")
    con = sqlite3.connect(DB)
    cur = con.execute("INSERT INTO reviews (event_id, action, note, created_at) VALUES (?,?,?,?)",
                      (body.event_id, body.action, body.note[:500], dt.datetime.now(dt.timezone.utc).isoformat()))
    con.commit()
    rid = cur.lastrowid
    con.close()
    return {"id": rid, "event_id": body.event_id, "action": body.action,
            "note": "Stored as a reviewer annotation. It is never used as training truth."}


@app.post("/api/reviews/{rid}/undo")
def undo_review(rid: int):
    con = sqlite3.connect(DB)
    con.execute("UPDATE reviews SET undone = 1 WHERE id = ?", (rid,))
    con.commit()
    con.close()
    return {"id": rid, "undone": True}


@app.get("/api/reviews")
def list_reviews():
    con = sqlite3.connect(DB)
    rows = con.execute("SELECT id, event_id, action, note, created_at, undone FROM reviews ORDER BY id DESC LIMIT 500").fetchall()
    con.close()
    return [{"id": r[0], "event_id": r[1], "action": r[2], "note": r[3], "created_at": r[4], "undone": bool(r[5])} for r in rows]


# ---------------------------------------------------------------------------------------- validation
_ECO: dict = {}


@app.get("/api/trends")
def trends_ep():
    from .ecology import trends

    s = store()
    if _ECO.get("trends_for") is not s:
        _ECO["trends"], _ECO["trends_for"] = clean(trends(s)), s
    return _ECO["trends"]


@app.get("/api/camera-traps")
def camera_traps_ep():
    from .ecology import camera_gallery

    s = store()
    vp = WORK / "validation.json"
    cam = json.loads(vp.read_text()).get("camera_traps") if vp.exists() else None
    ok = cam if cam and cam.get("status") == "measured" else None
    out = camera_gallery(s, ok)
    out["evaluation"] = {"rows": ok["rows"], "note": ok.get("note", "")} if ok else None
    return clean(out)


# ---------------------------------------------------------------------------------------- scientific brief
class BriefConfigIn(BaseModel):
    api_key: str | None = None
    model: str | None = None


def _local_only(request: Request) -> None:
    if request.client is None or request.client.host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        raise HTTPException(403, "Settings can only be changed from this computer.")


@app.get("/api/brief/config")
def brief_config():
    from .brief import config

    return config()


@app.post("/api/brief/config")
def brief_set_config(body: BriefConfigIn, request: Request):
    from .brief import config, save_settings

    _local_only(request)
    save_settings(body.api_key, body.model)
    return config()


@app.get("/api/brief/models")
def brief_models():
    from .brief import config, list_models

    if not config()["configured"]:
        return {"models": [], "status": "not_configured"}
    try:
        return {"models": list_models(), "status": "ok"}
    except Exception as e:  # report the provider's answer, never the key
        raise HTTPException(502, f"Adaption Labs did not list models: {str(e)[:200]}")


@app.get("/api/brief/evidence/pattern/{cid}")
def brief_evidence(cid: int):
    from .brief import pattern_evidence

    s = store()
    if cid not in s.clusters:
        raise HTTPException(404, "unknown pattern")
    return clean(pattern_evidence(s, cid))


@app.post("/api/brief/pattern/{cid}")
def brief_pattern(cid: int, refresh: bool = False):
    from .brief import config, draft

    s = store()
    if cid not in s.clusters:
        raise HTTPException(404, "unknown pattern")
    if not config()["configured"]:
        return {"status": "not_configured", "reason": "Add an Adaption Labs API key in Settings to draft briefs. Nothing is sent until you do."}
    try:
        return clean(draft(s, cid, use_cache=not refresh))
    except Exception as e:
        raise HTTPException(502, f"The brief could not be drafted: {str(e)[:240]}")


@app.get("/api/validation")
def validation():
    vp = WORK / "validation.json"
    if not vp.exists():
        return {"status": "not_measured", "reason": "Run `python -m canopy.cli evaluate` to produce validation.json."}
    return json.loads(vp.read_text())


# ---------------------------------------------------------------------------------------- export
@app.get("/api/export/{media_id}.json")
def export_json(media_id: str):
    o = observation(media_id)
    o["export"] = {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(), "tool": "Canopy 0.1",
                   "location_precision": "0.25° grid cell; exact coordinates are never exported"}
    return JSONResponse(o, headers={"Content-Disposition": f'attachment; filename="canopy_{media_id}.json"'})


@app.get("/api/export/{media_id}.html", response_class=HTMLResponse)
def export_html(media_id: str):
    o = observation(media_id)
    e = lambda x: html.escape(str(x if x is not None else "—"))  # noqa: E731
    m = o["media"]
    rows = []
    for ev in o["events"]:
        x = ev["explanation"]
        rows.append(f"""<section><h2>{e(x['outcome_label'])} · {e(ev['t0'])}–{e(ev['t1'])} s</h2>
        <p class=r>{e(x['reason'])}</p>
        <table><tr><th>Closest library species</th><td>{e(ev['common_name'])} <i>{e(ev['species_pred'])}</i></td></tr>
        <tr><th>Calibrated P(label correct)</th><td>{e(ev['p_correct'])}</td></tr>
        <tr><th>Biological evidence</th><td>{e(ev['p_bio'])}</td></tr>
        <tr><th>Novelty percentile</th><td>{e(ev['novelty_pct'])}</td></tr>
        <tr><th>Frequency band</th><td>{e(round(ev['f_low'] or 0))}–{e(round(ev['f_high'] or 0))} Hz</td></tr></table>
        <h3>Evidence for</h3><ul>{''.join(f'<li>{e(t)}</li>' for t in x['evidence_for'])}</ul>
        <h3>Evidence against</h3><ul>{''.join(f'<li>{e(t)}</li>' for t in x['evidence_against']) or '<li>None recorded</li>'}</ul>
        <h3>What would resolve it</h3><ul>{''.join(f'<li>{e(t)}</li>' for t in x['resolve'])}</ul></section>""")
    return f"""<!doctype html><html><head><meta charset=utf-8><title>Canopy evidence · {e(media_id)}</title>
    <style>body{{font:15px/1.5 -apple-system,Inter,system-ui,sans-serif;max-width:820px;margin:40px auto;color:#111}}
    h1{{font-size:28px;margin:0 0 4px}}h2{{font-size:20px;margin:28px 0 6px}}table{{border-collapse:collapse}}
    th{{text-align:left;font-weight:500;color:#555;padding:4px 16px 4px 0}}td{{font-variant-numeric:tabular-nums}}
    .m{{color:#555;font-size:13px}}img{{width:100%;border-radius:8px}}</style></head><body>
    <h1>Canopy evidence report</h1><p class=m>Observation {e(media_id)} · {e(m['date'])} · site cell {e(m['site_id'])} · recordist {e(m['recordist'])}<br>
    Source: <a href="{e(m['source_url'])}">{e(m['source_url'])}</a> · licence {e(m['license'])} · {e(m['attribution'])}</p>
    <img src="/media/spec/{e(media_id)}.png" alt="Log-mel spectrogram of the analysed recording">
    {''.join(rows)}
    <p class=m>Location precision: 0.25° cell. Similarity scores are cosine similarities, not probabilities. Generated by Canopy.</p>
    </body></html>"""


# ---------------------------------------------------------------------------------------- import
@app.post("/api/import")
async def import_files(files: list[UploadFile] = File(...)):
    """Audit uploaded files (signatures, size, duplicates) and process usable audio in the background."""
    from .ingest import audit_folder, summarise

    job = uuid.uuid4().hex[:10]
    root = WORK / "imports" / job
    root.mkdir(parents=True, exist_ok=True)
    for f in files[:500]:
        name = Path(f.filename or "file").name  # strip any client path: no traversal
        dest = root / name
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out, length=1 << 20)
    rows = audit_folder(root)
    # byte-identical to a recording already in the study? (SHA-256 index from the study audit)
    ap = WORK / "audit.json"
    if ap.exists():
        known = {r["sha256"]: r["path"] for r in json.loads(ap.read_text()).get("rows", []) if r.get("sha256")}
        for r in rows:
            if r.status == "usable" and r.sha256 in known:
                r.status, r.duplicate_of = "duplicate", known[r.sha256]
                r.reason = f"byte-identical to a study file ({Path(known[r.sha256]).name}); not re-analysed"
    summary = summarise(rows)
    IMPORTS[job] = {"job": job, "state": "audited", "audit": summary, "processed": []}
    from .pack import imports_available

    if not imports_available():  # viewer install: audit the files, but say plainly that scoring needs the models
        IMPORTS[job].update(state="done", processed=[
            {"file": Path(r.path).name, "state": "not scored",
             "reason": "this install has no analysis models (2.4 GB); files were checked but not scored"}
            for r in rows if r.status == "usable"])
        return clean(IMPORTS[job])
    threading.Thread(target=_process_import, args=(job, root, rows), daemon=True).start()
    return clean(IMPORTS[job])


def _process_import(job: str, root: Path, rows) -> None:
    from .imports import score_and_store
    from .process_audio import process

    IMPORTS[job]["state"] = "processing"
    for r in rows:
        if r.status != "usable" or r.modality != "audio":
            continue
        mid = f"imp_{job}_{Path(r.path).stem}"[:60]
        try:
            rec = process(mid, root / r.path)
            scored = score_and_store(mid, str((root / r.path).relative_to(ROOT)), Path(r.path).name, job,
                                     float(store().build.get("tau_msp", 0.5)))
            IMPORTS[job]["processed"].append({"file": r.path, "media_id": mid, "events": len(rec["events"]),
                                              "duration_s": rec["duration_analysed_s"], "state": "scored",
                                              "outcomes": scored["outcomes"], "top_event": scored["top"]})
        except Exception as e:
            IMPORTS[job]["processed"].append({"file": r.path, "state": "error", "reason": str(e)[:160]})
    global STORE
    STORE = None  # next request reloads the study including the new rows
    IMPORTS[job]["state"] = "done"


@app.get("/api/import/{job}")
def import_status(job: str):
    if job not in IMPORTS:
        raise HTTPException(404, "unknown import job")
    return clean(IMPORTS[job])


@app.get("/api/audit")
def audit():
    ap = WORK / "audit.json"
    if not ap.exists():
        return {"status": "not_run"}
    s = json.loads(ap.read_text())
    return {k: v for k, v in s.items() if k != "rows"} | {"examples": [r for r in s["rows"] if r["status"] != "usable"][:40]}


# ---------------------------------------------------------------------------------------- media
@app.get("/media/audio/{media_id}")
def media_audio(media_id: str):
    s = store()
    if media_id not in s.media.index:
        raise HTTPException(404)
    p = (ROOT / s.media.loc[media_id].path).resolve()
    if not str(p).startswith(str((ROOT / "data").resolve())) or not p.exists():
        raise HTTPException(404)
    ext = p.suffix.lower()
    mt = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".mpga": "audio/mpeg", ".m4a": "audio/mp4", ".flac": "audio/flac", ".ogg": "audio/ogg"}.get(ext, "application/octet-stream")
    return FileResponse(p, media_type=mt, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/media/spec/{name}")
def media_spec(name: str):
    p = (WORK / "spec" / Path(name).name)
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/media/image/{media_id}")
def media_image(media_id: str, w: int = 0):
    s = store()
    if media_id not in s.media.index:
        raise HTTPException(404)
    p = (ROOT / s.media.loc[media_id].path).resolve()
    if not str(p).startswith(str((ROOT / "data").resolve())) or not p.exists():
        raise HTTPException(404)
    if w in (320, 640):  # cached thumbnail; the original stays untouched
        t = WORK / "thumbs" / f"{media_id}_{w}.jpg"
        if not t.exists():
            from PIL import Image

            t.parent.mkdir(parents=True, exist_ok=True)
            im = Image.open(p).convert("RGB")
            im.thumbnail((w, w * 2))
            im.save(t, "JPEG", quality=82)
        p = t
    return FileResponse(p, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/health")
def health():
    from .pack import imports_available, installed

    return {"ok": True, "db": DB.exists(), "frontend": DIST.exists(), "study": installed(),
            "imports_available": imports_available(), "home": str(ROOT)}


# ---------------------------------------------------------------------------------------- study packs
class PackIn(BaseModel):
    path: str | None = None
    url: str | None = None


@app.get("/api/pack/status")
def pack_status():
    from .pack import STATUS, installed

    return {**STATUS, "study": installed()}


@app.post("/api/pack/install")
def pack_install(body: PackIn, request: Request):
    from .pack import download_and_install, install_file

    _local_only(request)
    if not body.path and not body.url:
        raise HTTPException(400, "Give a pack file or a download address.")
    if body.url and not body.url.startswith("https://"):
        raise HTTPException(400, "Study packs download over HTTPS only.")
    global STORE
    STORE = None  # the next request loads the new study
    _ECO.clear()
    threading.Thread(target=(lambda: install_file(body.path)) if body.path else (lambda: download_and_install(body.url)), daemon=True).start()
    return {"state": "started"}


# ---------------------------------------------------------------------------------------- frontend
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith(("api/", "media/")):
            raise HTTPException(404)  # never answer an unknown API or media path with the app shell
        f = DIST / path
        if path and f.is_file() and DIST in f.resolve().parents:
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
