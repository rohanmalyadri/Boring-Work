"""Biodiversity trends and ecological correlations from Canopy's own decisions.

Only recordings Canopy analysed blind (calibration + test, plus imports with a date) are used, so the
recogniser never scores recordings it was fitted on. Citizen-science recordings are opportunistic:
every rate is divided by recording effort in the same bin, and richness is rarefied before it is
compared across places. Correlations are Spearman with a bootstrap CI over site cells.
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd
from pathlib import Path

MIN_CELL = 5  # recordings per 0.25° cell before it enters a correlation
RAREFY_N = 5


def _rec_table(s) -> pd.DataFrame:
    ev = s.ev[(s.ev.dataset == "inat_south_india") & s.ev.role.isin(["cal", "test"])]
    rows = []
    for mid, g in ev.groupby("media_id"):
        known = sorted(set(g.species_pred[g.outcome == "known"]))
        m = s.media.loc[mid]
        rows.append({"media_id": mid, "site_id": g.site_id.iloc[0], "date": g.date.iloc[0], "hour": g.hour.iloc[0],
                     "lat": m.lat_coarse, "lon": m.lon_coarse, "known": known,
                     "unfamiliar": bool((g.outcome == "unfamiliar").any()), "noise_only": bool((g.outcome == "noise").all()),
                     "snr": float(g.snr_db.max()),
                     "geo_missing": float(np.mean([x[1] for x in (g.geo_expected_outside_library.iloc[0] or [])] or [np.nan]))})
    r = pd.DataFrame(rows)
    r["month"] = pd.to_datetime(r.date, errors="coerce").dt.month
    return r


def _rate_by(r: pd.DataFrame, col: str, bins: list) -> list[dict]:
    out = []
    for b in bins:
        sub = r[r[col] == b]
        n = len(sub)
        out.append({"bin": int(b), "recordings": n,
                    "known_share": round(float(sub.known.map(bool).mean()), 4) if n else None,
                    "unfamiliar_share": round(float(sub.unfamiliar.mean()), 4) if n else None,
                    "noise_share": round(float(sub.noise_only.mean()), 4) if n else None})
    return out


def _species_matrix(r: pd.DataFrame, col: str, bins: list, top: list[str]) -> list[dict]:
    eff = r.groupby(col).size()
    out = []
    for sp in top:
        has = r[r.known.map(lambda k: sp in k)]
        cnt = has.groupby(col).size()
        out.append({"species": sp, "total": int(len(has)),
                    "per100": [round(100 * float(cnt.get(b, 0)) / float(eff.get(b, 0)), 2) if eff.get(b, 0) else None for b in bins],
                    "counts": [int(cnt.get(b, 0)) for b in bins]})
    return out


def _cooccurrence(r: pd.DataFrame, common: dict) -> list[dict]:
    multi = r[r.known.map(len) >= 2]
    n = len(r)
    occ = pd.Series([sp for k in r.known for sp in k]).value_counts()
    pairs: dict[tuple, int] = {}
    for k in multi.known:
        for a, b in itertools.combinations(sorted(k), 2):
            pairs[(a, b)] = pairs.get((a, b), 0) + 1
    out = []
    for (a, b), c in pairs.items():
        if c < 3:
            continue
        pmi = math.log((c / n) / ((occ[a] / n) * (occ[b] / n)))
        out.append({"a": a, "b": b, "a_name": common.get(a, a), "b_name": common.get(b, b), "together": c,
                    "a_total": int(occ[a]), "b_total": int(occ[b]), "pmi": round(pmi, 3)})
    return sorted(out, key=lambda d: (-d["together"], -d["pmi"]))[:14]


def _rarefied(known_lists: list[list[str]], n: int = RAREFY_N) -> float:
    """Exact sample-based rarefaction (Gotelli & Colwell 2001): expected species in n recordings drawn
    without replacement, E[S_n] = sum_i 1 - C(N - N_i, n) / C(N, n). Deterministic, no resampling."""
    N = len(known_lists)
    if N < n:
        return float("nan")
    occ: dict[str, int] = {}
    for lst in known_lists:
        for sp in set(lst):
            occ[sp] = occ.get(sp, 0) + 1
    total = math.comb(N, n)
    return float(sum(1 - math.comb(N - k, n) / total for k in occ.values()))


def _spearman_ci(x: np.ndarray, y: np.ndarray, reps: int = 1000) -> dict:
    from scipy.stats import spearmanr

    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 6:
        return {"rho": None, "lo": None, "hi": None, "n": int(len(x))}
    rho = float(spearmanr(x, y).statistic)
    bs = []
    rng = np.random.default_rng(0)  # same CI on every run
    for _ in range(reps):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) > 1 and len(set(y[i])) > 1:
            bs.append(spearmanr(x[i], y[i]).statistic)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return {"rho": round(rho, 3), "lo": round(float(lo), 3), "hi": round(float(hi), 3), "n": int(len(x))}


def _cells(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid, g in r.groupby("site_id"):
        rows.append({"site_id": cid, "lat": g.lat.iloc[0], "lon": g.lon.iloc[0], "recordings": len(g),
                     "richness": len(set(itertools.chain.from_iterable(g.known))),
                     "rarefied_richness": _rarefied(list(g.known)),
                     "unfamiliar_share": float(g.unfamiliar.mean()), "noise_share": float(g.noise_only.mean()),
                     "geo_missing": float(g.geo_missing.mean())})
    return pd.DataFrame(rows)


CORRELATIONS = [
    ("recordings", "richness", "Recording effort", "Species detected",
     "Expected to be strongly positive: more recordings find more species. This is why raw counts are not compared across places."),
    ("recordings", "rarefied_richness", "Recording effort", f"Species per {RAREFY_N} recordings (rarefied)",
     "Rarefaction should remove most of the effort effect."),
    ("lat", "rarefied_richness", "Latitude (0.25° cell)", f"Species per {RAREFY_N} recordings",
     "A north–south gradient along the Ghats, if one exists in these detections."),
    ("geo_missing", "unfamiliar_share", "Geomodel score of the top expected species missing from the library", "Share of recordings with unfamiliar calls",
     "Ecological plausibility: where the geomodel expects species the library lacks, unfamiliar calls should be commoner."),
    ("noise_share", "unfamiliar_share", "Share of noise-only recordings", "Share of recordings with unfamiliar calls",
     "Artefact check: if noisy places also produce more 'unfamiliar' calls, recording conditions may be driving them."),
]


def trends(s) -> dict:
    r = _rec_table(s)
    if not len(r):
        return {"status": "not_measured", "reason": "no blind-analysed recordings"}
    hours = list(range(24))
    months = list(range(1, 13))
    r_h = r[r.hour.notna()].assign(hour=lambda d: d.hour.astype(int))
    r_m = r[r.month.notna()].assign(month=lambda d: d.month.astype(int))
    occ = pd.Series([sp for k in r.known for sp in k]).value_counts()
    top = list(occ.head(10).index)
    r_h3 = r_h.assign(h3=(r_h.hour // 3) * 3)
    cells = _cells(r)
    big = cells[cells.recordings >= MIN_CELL]
    corr = []
    for xa, ya, xl, yl, why in CORRELATIONS:
        c = _spearman_ci(big[xa].values.astype(float), big[ya].values.astype(float))
        if c["rho"] is None:
            verdict = "Too few cells to measure."
        elif c["lo"] > 0 or c["hi"] < 0:
            verdict = f"{'Positive' if c['rho'] > 0 else 'Negative'} association; the 95% CI excludes zero."
        else:
            verdict = "No clear association; the 95% CI includes zero."
        corr.append({"x": xl, "y": yl, **c, "why": why, "verdict": verdict})
    sp_names = {sp: s.common.get(sp, sp) for sp in top}
    return {
        "status": "measured",
        "scope": (f"{len(r):,} recordings that Canopy analysed blind (calibration and test splits), {r.site_id.nunique()} site cells of 0.25°. "
                  "Opportunistic citizen-science effort: rates are per recording in the same bin, never raw counts."),
        "diel": _rate_by(r_h, "hour", hours),
        "monthly": _rate_by(r_m, "month", months),
        "species_diel": {"bins": [0, 3, 6, 9, 12, 15, 18, 21], "rows": _species_matrix(r_h3, "h3", [0, 3, 6, 9, 12, 15, 18, 21], top)},
        "species_monthly": {"bins": months, "rows": _species_matrix(r_m, "month", months, top)},
        "species_names": sp_names,
        "cooccurrence": _cooccurrence(r, s.common),
        "cells": [{k: (None if isinstance(v, float) and not math.isfinite(v) else (round(v, 4) if isinstance(v, float) else v))
                   for k, v in row.items()} for row in cells.to_dict("records")],
        "correlations": corr,
        "min_cell_recordings": MIN_CELL,
        "caveats": [
            "Counts follow where and when people record, not where animals are; every rate here is divided by effort.",
            "Species are Canopy's 'known' decisions (closest library match), not verified identifications.",
            f"Correlations use cells with at least {MIN_CELL} blind-analysed recordings; CIs are bootstrap over cells.",
            "Locations are 0.25° cells; sensitive taxa keep iNaturalist's own obscuring.",
        ],
    }


def camera_gallery(s, cam_eval: dict | None) -> dict:
    t_det = (cam_eval or {}).get("t_detection", 0.5)
    t_name = (cam_eval or {}).get("t_name", 0.65)
    cams = s.media[s.media.dataset == "lila_swg_camera_traps"]
    items = []
    for mid, m in cams.iterrows():
        a = s.image_results.get(mid) or {}
        md = float(a.get("md_animal_conf") or 0.0)
        top = a.get("species_top") or []
        p1 = float(top[0]["p"]) if top else 0.0
        if md < t_det:
            decision, label = "empty", "No animal detected"
        elif p1 >= t_name:
            decision, label = "named", top[0]["name"]
        else:
            decision, label = "animal_unnamed", "Animal detected, species not committed"
        sharp = (a.get("quality") or {}).get("sharpness")
        items.append({"media_id": mid, "url": f"/media/image/{mid}", "sequence": m.event_id, "camera": m.site_id,
                      "datetime": m.datetime_local, "hour": m.hour, "decision": decision, "label": label,
                      "animal_conf": round(md, 3), "species_top": top[:3],
                      "boxes": [d for d in (a.get("detections") or []) if d.get("conf", 0) >= min(t_det, 0.2)][:6],
                      "crop_area_frac": a.get("crop_area_frac"), "sharpness": sharp,
                      "annotation": a.get("annotation") or m.label, "attribution": m.attribution, "license": m.license})
    items.sort(key=lambda d: (d["decision"] != "named", d["decision"] != "animal_unnamed", -d["animal_conf"]))
    counts = pd.Series([i["decision"] for i in items]).value_counts().to_dict() if items else {}
    named = pd.Series([i["label"] for i in items if i["decision"] == "named"]).value_counts().head(8).to_dict() if items else {}
    by_hour = pd.Series([int(i["hour"]) for i in items if i["decision"] != "empty" and i["hour"] == i["hour"] and i["hour"] is not None]).value_counts().sort_index()
    return {"thresholds": {"t_detection": t_det, "t_name": t_name, "fitted": cam_eval is not None},
            "counts": {k: int(v) for k, v in counts.items()}, "named_species": {k: int(v) for k, v in named.items()},
            "animal_by_hour": {int(k): int(v) for k, v in by_hour.items()},
            "n_images": len(items), "n_sequences": int(cams.event_id.nunique()), "n_cameras": int(cams.site_id.nunique()),
            "note": "Saola Working Group camera traps from Vietnam and Laos (LILA BC, CDLA-Permissive). A separate study: never paired with the Indian audio.",
            "items": items}


def main() -> None:
    """Write the measured trends for the docs. Cell coordinates are left out of the docs copy."""
    from .api import store

    t = trends(store())
    docs = {k: v for k, v in t.items() if k != "cells"}
    docs["n_cells"] = len(t.get("cells", []))
    out = Path(__file__).resolve().parents[2] / "docs" / "ecology.json"
    out.write_text(json.dumps(docs, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
