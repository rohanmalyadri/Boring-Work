"""In-memory read model over data/work/canopy.sqlite plus per-recording JSON."""
from __future__ import annotations

import json
import sqlite3
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .explain import explain

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "work"
DB = WORK / "canopy.sqlite"
REVIEW_ROLES = ("cal", "test", "import")  # what the reviewer sees in the queue; library = references only


def _short(rec: str) -> str:
    if not isinstance(rec, str):
        return "—"
    if rec.startswith("inat_user_"):
        return "R-" + rec.split("_")[-1][-4:]
    if rec.startswith("freesound_src_"):
        return "FS-" + rec.split("_")[-1]
    if rec.startswith("camera_"):
        return rec.replace("camera_", "CAM ")
    return rec


class Store:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reload()

    def reload(self) -> None:
        con = sqlite3.connect(DB)
        self.ev = pd.read_sql("SELECT * FROM events", con)
        self.media = pd.read_sql("SELECT * FROM media", con).set_index("media_id")
        self.tax = pd.read_sql("SELECT * FROM taxonomy", con)
        try:
            imp = pd.read_sql("SELECT * FROM imports", con)
            imp_media = pd.read_sql("SELECT * FROM import_media", con).set_index("media_id")
        except Exception:
            imp, imp_media = None, None
        if imp is not None and len(imp):
            self.ev = pd.concat([self.ev, imp], ignore_index=True)
            self.media = pd.concat([self.media, imp_media[~imp_media.index.isin(self.media.index)]])
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        self.thresholds = json.loads(meta["thresholds"])
        self.build = json.loads(meta["build"])
        self.clusters = {int(r[0]): json.loads(r[1]) for r in con.execute("SELECT cluster_id, data FROM clusters")}
        con.close()
        for col in ("head", "contrib", "geo_expected_outside_library", "nearest_refs", "nearest_refs_ssl"):
            self.ev[col] = self.ev[col].map(lambda s: json.loads(s) if isinstance(s, str) else s)
        self.ev = self.ev.set_index("row", drop=False)
        self.common = {k: v for k, v in zip(self.tax.species, self.tax.common_name) if isinstance(v, str) and v}
        try:
            from .models.encoders import BirdNETAudio  # noqa: F401
            import pandas as _pd

            lab = _pd.read_csv(next((ROOT / "models_cache/birdnet/acoustic-models/v3.0").glob("labels_raw-*.csv")),
                               usecols=["scientific_name", "common_name"])
            for s, c in zip(lab.scientific_name, lab.common_name):
                if isinstance(c, str) and c:
                    self.common.setdefault(s, c)
        except Exception:
            pass
        arr = np.load(WORK / "study_arrays.npz")
        self.Xssl = arr["Xssl"].astype(np.float32)
        self.Xbn = arr["Xbn"].astype(np.float32)
        self.Xada = arr["Xada"].astype(np.float32) if "Xada" in arr.files and arr["Xada"].shape[1] > 1 else None
        ia = WORK / "import_arrays.npz"
        if imp is not None and len(imp) and ia.exists():
            a2 = np.load(ia)
            n = len(self.Xbn)
            if int(a2["rows"].min()) == n and len(a2["rows"]) == int(a2["rows"].max()) - n + 1:
                self.Xbn = np.vstack([self.Xbn, a2["Xbn"].astype(np.float32)])
                self.Xssl = np.vstack([self.Xssl, a2["Xssl"].astype(np.float32)])
                if self.Xada is not None:
                    add = a2["Xada"].astype(np.float32) if "Xada" in a2.files else None
                    if add is None or add.shape[1] != self.Xada.shape[1]:
                        add = np.zeros((len(a2["rows"]), self.Xada.shape[1]), np.float32)
                    self.Xada = np.vstack([self.Xada, add])
        self.discovery_space = str(arr["discovery_space"]) if "discovery_space" in arr.files else "ssl_audiomae"
        self.Xdisc = {"birdnet_embedding": self.Xbn, "ssl_adapted": self.Xada}.get(self.discovery_space) 
        if self.Xdisc is None:
            self.Xdisc = self.Xssl
        self.ev["recordist"] = self.ev.media_id.map(self.media.recordist)
        self.ev["site_id"] = self.ev.media_id.map(self.media.site_id)
        self.ev["date"] = self.ev.media_id.map(self.media.date)
        self.ev["hour"] = self.ev.media_id.map(self.media.hour)
        self.ev["dataset"] = self.ev.media_id.map(self.media.dataset)
        self.ev["obs_id"] = self.ev.media_id.map(self.media.event_id)
        review = self.ev[self.ev.role.isin(REVIEW_ROLES)].sort_values("priority", ascending=False)
        self.rank_of = {int(r): i + 1 for i, r in enumerate(review.row)}
        photos = self.media[(self.media.modality == "image") & (self.media.dataset == "inat_south_india")]
        self.photos_by_obs = photos.reset_index().groupby("event_id").media_id.apply(list).to_dict()
        self.image_results = {}
        ip = WORK / "image_results.json"
        if ip.exists():
            self.image_results = json.loads(ip.read_text())
        # audio posteriors over library species (frozen model) and photo posteriors (BioCLIP 2)
        self.P_audio, self.P_classes, self.P_photo = None, [], {}
        sp = WORK / "study_probs.npz"
        if sp.exists():
            a = np.load(sp)
            self.P_audio, self.P_classes = a["P"], [str(c) for c in a["classes"]]
        ia = WORK / "image_arrays.npz"
        if ia.exists() and self.P_classes:
            b = np.load(ia)
            lib = [str(x) for x in b["library"]]
            if set(lib) == set(self.P_classes):
                order = [lib.index(c) for c in self.P_classes]
                self.P_photo = {str(i): p[order] for i, p in zip(b["photo_ids"], b["photo_P_lib"])}
        self.photo_weight, self.photo_weight_source = 1.0, "default (fusion not yet evaluated)"
        vp = WORK / "validation.json"
        if vp.exists():
            mm = json.loads(vp.read_text()).get("missing_modality", {})
            if mm.get("status") == "measured":
                self.photo_weight = float(mm["photo_weight"])
                self.photo_weight_source = f"fitted on {mm.get('n_cal')} calibration recordings"

    # ------------------------------------------------------------------ helpers
    @lru_cache(maxsize=4096)
    def recording(self, media_id: str) -> dict:
        return json.loads((WORK / "audio" / f"{media_id}.json").read_text())

    def cluster_of(self, row) -> dict | None:
        c = int(row["cluster"]) if row["cluster"] is not None else -1
        return self.clusters.get(c) if c != -1 else None

    def event_summary(self, r, with_reason: bool = True) -> dict:
        r = r if isinstance(r, dict) else r.to_dict()
        cl = self.cluster_of(r)
        d = {
            "event_id": r["event_id"], "row": int(r["row"]), "media_id": r["media_id"],
            "rank": self.rank_of.get(int(r["row"])), "priority": r["priority"], "contrib": r["contrib"],
            "outcome": r["outcome"], "species_pred": r["species_pred"],
            "common_name": self.common.get(r["species_pred"], ""),
            "p_correct": round(float(r["p_correct"]), 3), "p_bio": round(float(r["p_bio"]), 3),
            "novelty_pct": round(float(r["novelty_pct"]), 3), "sim_top": round(float(r["sim_top_bn"]), 3),
            "t0": r["t0"], "t1": r["t1"], "f_low": r["f_low"], "f_high": r["f_high"], "snr_db": r["snr_db"],
            "date": r.get("date"), "hour": r.get("hour"), "site_id": r.get("site_id"),
            "recordist": _short(r.get("recordist")), "dataset": r.get("dataset"),
            "cluster": int(r["cluster"]) if r["cluster"] != -1 else None,
            "cluster_recordings": cl["n_recordings"] if cl else None,
            "cluster_recordists": cl["n_recordists"] if cl else None,
            "role": r["role"], "has_photo": r.get("obs_id") in self.photos_by_obs,
        }
        nr = r.get("nearest_refs") or []
        nearest = None
        if nr:
            j = int(nr[0][0])
            if j in self.ev.index:
                nearest = self.ev.at[j, "truth_label"]
        if with_reason:
            d["explanation"] = explain(r, self.thresholds, cl, self.common, nearest)
        return d

    def fusion(self, row_id: int, photo_ids: list[str]) -> dict | None:
        """Late fusion of the event's audio posterior with the same observation's photo(s)."""
        ph = [self.P_photo[p] for p in photo_ids if p in self.P_photo]
        if self.P_audio is None or row_id >= len(self.P_audio) or not ph:
            return None
        pa = self.P_audio[row_id].astype(np.float64)
        pi = np.mean(ph, axis=0).astype(np.float64)
        lf = np.log(pa + 1e-6) + self.photo_weight * np.log(pi + 1e-6)
        pf = np.exp(lf - lf.max())
        pf /= pf.sum()
        ia, ii, iff = int(pa.argmax()), int(pi.argmax()), int(pf.argmax())
        nm = lambda i: {"species": self.P_classes[i], "common_name": self.common.get(self.P_classes[i], "")}
        return {"audio": {**nm(ia), "share": round(float(pa[ia]), 3)}, "photo": {**nm(ii), "share": round(float(pi[ii]), 3)},
                "fused": {**nm(iff), "share": round(float(pf[iff]), 3)}, "agree": bool(ia == ii),
                "conflict": bool(ia != ii and pa[ia] > 0.5 and pi[ii] > 0.5), "photo_weight": self.photo_weight,
                "weight_source": self.photo_weight_source,
                "note": "Shares are classifier outputs over library species, not calibrated probabilities."}

    def reference(self, row_id: int, sim: float) -> dict:
        r = self.ev.loc[row_id]
        rec = self.recording(r.media_id)
        m = self.media.loc[r.media_id]
        return {"event_id": r.event_id, "media_id": r.media_id, "species": r.truth_label,
                "common_name": self.common.get(r.truth_label, ""), "similarity": round(float(sim), 3),
                "t0": r.t0, "t1": r.t1, "f_low": r.f_low, "f_high": r.f_high,
                "audio_url": f"/media/audio/{r.media_id}", "spectrogram": rec["spectrogram"],
                "duration": rec["duration_analysed_s"], "recordist": _short(m.recordist),
                "license": m.license, "attribution": m.attribution, "source_url": m.source_url}
