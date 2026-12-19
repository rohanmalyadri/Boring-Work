"""Score newly imported recordings with the frozen decision model and add them to the study.

Imported events get role "import" and truth "unlabelled": they are never used for fitting,
thresholds or evaluation. They join the review queue with the same four outcomes, evidence
and priority rules as the study. Rebuilding the study (build.py) clears them, because their
row ids are tied to the study they were scored against; re-import after a rebuild.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .build import rank
from .scorer import ROOT, WORK, event_rows, load_scorer

DB = WORK / "canopy.sqlite"
ARR = WORK / "import_arrays.npz"


def _next_row(con) -> int:
    n_study = int(con.execute("SELECT COUNT(*) FROM events").fetchone()[0])
    try:
        n_imp = int(con.execute("SELECT COUNT(*) FROM imports").fetchone()[0])
    except sqlite3.OperationalError:
        n_imp = 0
    return n_study + n_imp


def score_and_store(media_id: str, rel_path: str, filename: str, job: str, tau_msp: float) -> dict:
    sc = load_scorer()
    rec = json.loads((WORK / "audio" / f"{media_id}.json").read_text())
    npz = np.load(WORK / "audio" / f"{media_id}.npz")
    rows, eb, es, _ = event_rows(media_id, rec, npz["emb_bn"].astype(np.float32), npz["emb_ssl"].astype(np.float32),
                                 {"role": "import", "truth": "unlabelled"}, sc.exclude_idx, sc.nonbio)
    ev = pd.DataFrame(rows)
    Ebn, Essl = np.stack(eb), np.stack(es)
    res = sc.score(ev, Ebn, Essl)
    for k in ("species_pred", "p_top", "margin", "p_correct", "p_bio", "novelty", "novelty_pct", "nov_bn", "nov_ssl",
              "sim_top_bn", "outcome"):
        ev[k] = res[k]
    order = ev.sort_values(["n_windows", "snr_db"], ascending=[False, False])
    ev["primary"] = ev.event_id == order.event_id.iloc[0]
    ev["base_closed"] = "known"
    ev["base_msp"] = np.where(res["p_top"] >= tau_msp, "known", "unfamiliar")
    ev["geo_plausibility"] = None  # an imported file carries no trusted location/date
    ev["geo_expected_outside_library"] = [[] for _ in range(len(ev))]
    ev["cluster"] = -1
    ri = rank(ev, [])
    ev["priority"] = ri["priority"]
    ev["contrib"] = ri["contrib"]
    ev["layout_x"] = None
    ev["layout_y"] = None
    ev["nearest_refs"] = [json.dumps([[int(a), round(float(b), 4)] for a, b in zip(res["nn_bn"][i][:5], res["sim_bn"][i][:5])]) for i in range(len(ev))]
    ev["nearest_refs_ssl"] = [json.dumps([[int(a), round(float(b), 4)] for a, b in zip(res["nn_ssl"][i][:5], res["sim_ssl"][i][:5])]) for i in range(len(ev))]
    for col in ("head", "contrib", "geo_expected_outside_library"):
        ev[col] = ev[col].map(lambda v: json.dumps({str(k): v_ for k, v_ in v.items()} if isinstance(v, dict) else v))

    con = sqlite3.connect(DB)
    start = _next_row(con)
    ev.insert(0, "row", np.arange(start, start + len(ev)))
    ev.to_sql("imports", con, if_exists="append", index=False)
    media = pd.DataFrame([{
        "media_id": media_id, "modality": "audio", "dataset": "import", "path": rel_path, "source_url": "",
        "license": "imported by the reviewer", "attribution": filename, "event_id": f"import_{job}",
        "recordist": "import", "site_id": None, "lat_coarse": None, "lon_coarse": None, "obscured": False,
        "positional_accuracy_m": None, "datetime_local": "", "date": None, "hour": None,
        "label": None, "label_kind": "none", "quality_flags": "", "notes": f"import job {job}",
    }])
    media.to_sql("import_media", con, if_exists="append", index=False)
    con.commit()
    con.close()
    old = np.load(ARR) if ARR.exists() else None
    Xbn = res["Xbn"].astype(np.float16)
    Xssl = res["Xssl"].astype(np.float16)
    # the self-supervised adapted space (if the build trained one), so imports can join re-clustering
    from .ssl_adapt import load_adapter

    ad = load_adapter()
    wbn, wssl = npz["emb_bn"].astype(np.float32), npz["emb_ssl"].astype(np.float32)
    Xada = (ad.embed_events([(wbn[e["windows"]], wssl[e["windows"]]) for e in rec["events"]]) if ad is not None
            else np.zeros((len(ev), 1))).astype(np.float16)
    if old is not None and len(old["rows"]) and ("Xada" in old.files) and old["Xada"].shape[1] == Xada.shape[1]:
        np.savez_compressed(ARR, rows=np.concatenate([old["rows"], ev.row.values]),
                            Xbn=np.vstack([old["Xbn"], Xbn]), Xssl=np.vstack([old["Xssl"], Xssl]),
                            Xada=np.vstack([old["Xada"], Xada]))
    else:
        np.savez_compressed(ARR, rows=ev.row.values, Xbn=Xbn, Xssl=Xssl, Xada=Xada)
    return {"events": int(len(ev)), "outcomes": ev.outcome.value_counts().to_dict(),
            "top": {"event_id": ev.event_id.iloc[int(np.argmax(ev.priority.values))], "outcome": ev.outcome.iloc[int(np.argmax(ev.priority.values))]}}


def clear_imports(con) -> None:
    con.execute("DROP TABLE IF EXISTS imports")
    con.execute("DROP TABLE IF EXISTS import_media")
    if ARR.exists():
        ARR.unlink()


__all__ = ["score_and_store", "clear_imports", "ROOT", "Path"]
