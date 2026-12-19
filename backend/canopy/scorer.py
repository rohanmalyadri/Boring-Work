"""The frozen decision model.

build.py fits every component on the library and calibration splits, then freezes them here.
The same object scores the study, newly imported recordings and the robustness experiments,
so a decision shown in the interface is always produced by exactly the model that was
evaluated. Nothing in this file looks at test labels.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "work"
MODEL_PATH = WORK / "decision_model.pkl"


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def event_rows(mid: str, rec: dict, wbn: np.ndarray, wssl: np.ndarray, role: dict,
               exclude_idx: set[int], nonbio: set[int]) -> tuple[list[dict], list[np.ndarray], list[np.ndarray], int]:
    """Turn one processed recording into event rows + event-level embeddings (window means)."""
    win = rec["windows"]
    bg_i = int(np.argmin([w["snr_db"] + 50 * w["bio_max"] for w in win]))
    n_ev = len(rec["events"])
    rows, E_bn, E_ssl = [], [], []
    for e in rec["events"]:
        idx = e["windows"]
        head: dict[int, float] = {}
        for wi in idx:
            for j, v in win[wi]["top"]:
                if v > head.get(j, 0):
                    head[j] = v
        allowed_bio = max([v for j, v in head.items() if j not in exclude_idx and j not in nonbio], default=0.0)
        rows.append({
            "event_id": f"{mid}#e{e['k']}", "media_id": mid, "k": e["k"], "n_events_in_rec": n_ev,
            "t0": e["t0"], "t1": e["t1"], "t0_win": e["t0_win"], "t1_win": e["t1_win"],
            "f_low": e["f_low"], "f_high": e["f_high"], "n_windows": len(idx),
            "snr_db": e["snr_db"], "flatness": e["flatness"], "low_ratio": e["low_ratio"],
            "clip_frac": e["clip_frac"], "nonbio_max": e["nonbio_max"], "head_bio_allowed": allowed_bio,
            "background_only": e["background_only"], "head": head,
            "role": role.get("role", "unused"), "truth": role.get("truth", "unlabelled"),
            "truth_label": role.get("label"), "pool": role.get("pool", ""),
            "bg_window": bg_i,
        })
        E_bn.append(wbn[idx].mean(axis=0))
        E_ssl.append(wssl[idx].mean(axis=0))
    return rows, E_bn, E_ssl, bg_i


@dataclass
class Scorer:
    library: list[str]
    cls_arr: np.ndarray
    head_cols: list[int | None]          # BirdNET head index for each entry of cls_arr
    exclude_idx: set[int]
    nonbio: set[int]
    rec_choice: str
    rec_clf: object
    alpha: float
    ssl_scaler: object
    ref_rows: np.ndarray                 # study row ids of the reference library events
    R_bn: np.ndarray
    R_ssl: np.ndarray
    bio_scaler: object
    bio_clf: object
    platt: object
    nov_choice: str
    med_bn: float
    med_ssl: float
    ref_nov_sorted: np.ndarray
    corr_clf: object
    th: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ pieces
    def spaces(self, Ebn: np.ndarray, Essl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return l2n(Ebn.astype(np.float32)), l2n(self.ssl_scaler.transform(Essl.astype(np.float32)))

    def head_matrix(self, heads: list[dict]) -> np.ndarray:
        H = np.zeros((len(heads), len(self.cls_arr)), np.float32)
        for r, head in enumerate(heads):
            for c, j in enumerate(self.head_cols):
                if j is not None:
                    H[r, c] = head.get(j, head.get(str(j), 0.0))
        return H

    def knn(self, X: np.ndarray, R: np.ndarray, self_pos: np.ndarray | None, k: int = 3):
        S = X @ R.T
        if self_pos is not None:
            m = self_pos >= 0
            S[np.where(m)[0], self_pos[m]] = -1
        nn = np.argsort(-S, axis=1)[:, :8]
        sims = np.take_along_axis(S, nn, axis=1)
        return self.ref_rows[nn], sims, 1.0 - sims[:, :k].mean(1)

    def decide(self, p_bio, nov_pct, p_correct, snr, clip, dur) -> np.ndarray:
        th = self.th
        out = np.full(len(p_bio), "ambiguous", dtype=object)
        usable = (snr >= 3.0) & (clip <= 0.05) & (dur >= 0.25)
        out[p_bio < th["t_bio"]] = "noise"
        out[(p_bio >= th["t_strong"]) & (nov_pct >= th["t_nov"])] = "unfamiliar"
        out[(p_bio >= th["t_bio"]) & (nov_pct < th["t_nov"] - th["gap"]) & (p_correct >= th["t_known"])] = "known"
        out[~usable & (out != "noise")] = "ambiguous"
        return out

    # ------------------------------------------------------------------ main entry
    def score(self, ev: pd.DataFrame, Ebn: np.ndarray, Essl: np.ndarray, self_pos: np.ndarray | None = None) -> dict:
        Xbn, Xssl = self.spaces(Ebn, Essl)
        feats = {"birdnet_emb": Xbn, "ssl_emb": Xssl, "concat": np.hstack([Xbn, Xssl])}[self.rec_choice]
        P = self.rec_clf.predict_proba(feats)
        H = self.head_matrix(list(ev["head"]))
        Pmix = (1 - self.alpha) * P + self.alpha * (H / (H.sum(1, keepdims=True) + 1e-6))
        top = Pmix.argmax(1)
        srt = np.sort(Pmix, axis=1)
        p_top, margin = srt[:, -1], srt[:, -1] - srt[:, -2]
        nn_bn, sim_bn, nov_bn = self.knn(Xbn, self.R_bn, self_pos)
        nn_ssl, sim_ssl, nov_ssl = self.knn(Xssl, self.R_ssl, self_pos)
        bf = np.hstack([Xbn, Xssl, ev[["flatness", "low_ratio", "nonbio_max", "head_bio_allowed"]].values.astype(np.float32)])
        raw = self.bio_clf.predict_proba(self.bio_scaler.transform(bf))[:, 1]
        logit = np.log(raw + 1e-6) - np.log(1 - raw + 1e-6)
        p_bio = self.platt.predict_proba(logit[:, None])[:, 1]
        nov = {"knn_birdnet": nov_bn, "knn_ssl": nov_ssl,
               "knn_mean": 0.5 * (nov_bn / self.med_bn + nov_ssl / self.med_ssl), "msp": 1 - p_top}[self.nov_choice]
        nov_pct = np.searchsorted(self.ref_nov_sorted, nov) / max(len(self.ref_nov_sorted), 1)
        p_correct = self.corr_clf.predict_proba(np.column_stack([p_top, margin, sim_bn[:, 0], sim_ssl[:, 0]]))[:, 1]
        outcome = self.decide(p_bio, nov_pct, p_correct, ev.snr_db.values, ev.clip_frac.values, (ev.t1 - ev.t0).values)
        return {"species_pred": self.cls_arr[top], "p_top": p_top, "margin": margin, "p_correct": p_correct,
                "p_bio": p_bio, "novelty": nov, "novelty_pct": nov_pct, "nov_bn": nov_bn, "nov_ssl": nov_ssl,
                "sim_top_bn": sim_bn[:, 0], "outcome": outcome, "Pmix": Pmix,
                "nn_bn": nn_bn, "sim_bn": sim_bn, "nn_ssl": nn_ssl, "sim_ssl": sim_ssl, "Xbn": Xbn, "Xssl": Xssl}

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)


_CACHE: dict[str, Scorer] = {}


def load_scorer(path: Path = MODEL_PATH) -> Scorer:
    key = f"{path}:{path.stat().st_mtime}"
    if key not in _CACHE:
        _CACHE.clear()
        with open(path, "rb") as f:
            _CACHE[key] = pickle.load(f)  # our own artefact, written by build.py
    return _CACHE[key]
