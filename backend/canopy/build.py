"""Build the study: features -> reference library -> calibrated four-outcome decisions ->
unfamiliar-pattern clusters -> transparent review ranking. Writes data/work/canopy.sqlite
and data/work/study_arrays.npz.

Scientific guard rails implemented here
  * The reference library contains ONLY library-split recordings of library species.
  * BirdNET's own classifier head is restricted to library species. Scores for species outside
    the library (held-out and rare) are never used for a decision, so simulated unknowns are
    unknown to every decision component. (Disclosed limitation: the BirdNET embedding network
    itself was trained by its authors on many of these species.)
  * Every threshold is fitted on the calibration split; the test split is touched only by
    evaluate.py after this file has frozen the thresholds.
  * Similarity (cosine to references) and calibrated probability (P(top label correct)) are
    separate fields and are never mixed in the interface.
"""
from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .scorer import Scorer, event_rows
from .split import build_split

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "work"
DB = WORK / "canopy.sqlite"
OUTCOMES = ("known", "unfamiliar", "noise", "ambiguous")


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


# ----------------------------------------------------------------------------- loading
def load_events(manifest: pd.DataFrame, split: dict, labels_sci: list[str], exclude_idx: set[int]):
    """One row per detected event across all processed recordings."""
    rows, E_bn, E_ssl, recs = [], [], [], {}
    WINDOWS.clear()
    media = manifest.drop_duplicates("media_id").set_index("media_id")
    for p in sorted((WORK / "audio").glob("*.json")):
        mid = p.stem
        if mid not in media.index:
            continue
        rec = json.loads(p.read_text())
        npz = np.load(WORK / "audio" / f"{mid}.npz")
        wbn = npz["emb_bn"].astype(np.float32)
        wssl = npz["emb_ssl"].astype(np.float32)
        recs[mid] = rec
        r, eb, es, bg_i = event_rows(mid, rec, wbn, wssl, split["media"].get(mid, {}), exclude_idx, NONBIO)
        rows += r
        E_bn += eb
        E_ssl += es
        for e in rec["events"]:
            WINDOWS.append((wbn[e["windows"]].astype(np.float16), wssl[e["windows"]].astype(np.float16)))
        recs[mid]["_bg_bn"] = wbn[bg_i]
        recs[mid]["_bg_ssl"] = wssl[bg_i]
    ev = pd.DataFrame(rows)
    return ev, np.stack(E_bn), np.stack(E_ssl), recs


NONBIO: set[int] = set()
BIO_ABLATION: dict = {}
WINDOWS: list = []  # per event: (BirdNET windows, Audio-MAE windows), for self-supervised adaptation


def primary_events(ev: pd.DataFrame) -> pd.Series:
    """Recording-level evidence = the event with most windows (ties: higher SNR)."""
    order = ev.sort_values(["media_id", "n_windows", "snr_db"], ascending=[True, False, False])
    first = order.drop_duplicates("media_id")
    return ev.event_id.isin(first.event_id)


# ----------------------------------------------------------------------------- build
def build() -> dict:
    t_start = time.time()
    from .models.encoders import BirdNETAudio

    bn = BirdNETAudio(threads=1)
    NONBIO.clear()
    NONBIO.update(int(i) for i in bn.nonbio_idx)
    split = build_split()
    manifest = pd.read_csv(ROOT / "data/manifests/sample_manifest.csv")
    tax = pd.read_csv(ROOT / "data/manifests/taxonomy.csv")
    library = split["library_species"]
    outside = set(split["heldout_cal_species"]) | set(split["heldout_test_species"]) | set(split["rare_cal_species"]) | set(split["rare_test_species"])
    sci_to_idx = {s: i for i, s in enumerate(bn.sci)}
    exclude_idx = {sci_to_idx[s] for s in outside if s in sci_to_idx}
    lib_idx = {s: sci_to_idx.get(s) for s in library}

    ev, Ebn, Essl, recs = load_events(manifest, split, bn.sci, exclude_idx)
    ev["primary"] = primary_events(ev)
    Xbn = l2n(Ebn)
    ssl_scaler = StandardScaler().fit(Essl[(ev.role == "library").values])
    Xssl = l2n(ssl_scaler.transform(Essl))

    # BirdNET head restricted to library species (sparse top-8 per window -> event max)
    H = np.zeros((len(ev), len(library)), np.float32)
    for r, head in enumerate(ev["head"]):
        for c, s in enumerate(library):
            j = lib_idx[s]
            if j is not None and j in head:
                H[r, c] = head[j]

    prim = ev.primary.values
    lib_known = prim & (ev.role == "library").values & (ev.truth == "known").values
    lib_noise = prim & (ev.role == "library").values & (ev.truth == "noise").values
    cal = prim & (ev.role == "cal").values
    y_lib = ev.truth_label[lib_known].values
    classes = sorted(set(y_lib))

    # ---------------- known-species recognisers (library only)
    def fit_lr(X):
        return LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced").fit(X[lib_known], y_lib)

    feats = {"birdnet_emb": Xbn, "ssl_emb": Xssl, "concat": np.hstack([Xbn, Xssl])}
    recognisers = {k: fit_lr(X) for k, X in feats.items()}
    cal_known = cal & (ev.truth == "known").values
    yk_cal = ev.truth_label[cal_known].values
    rec_scores = {}
    for k, clf in recognisers.items():
        pred = clf.predict(feats[k][cal_known])
        rec_scores[k] = float(f1_score(yk_cal, pred, average="macro", labels=classes, zero_division=0))
    head_pred = np.array(library)[H[cal_known].argmax(1)]
    rec_scores["birdnet_head_library"] = float(f1_score(yk_cal, head_pred, average="macro", labels=classes, zero_division=0))
    choice = max([k for k in recognisers], key=lambda k: rec_scores[k])
    clf = recognisers[choice]
    Xrec = feats[choice]
    P = clf.predict_proba(Xrec)  # (events, classes)
    cls_arr = np.array(clf.classes_)
    # combine with the library-restricted head: geometric blend chosen on calibration split
    Hn = H[:, [library.index(c) for c in cls_arr]]
    best_alpha, best_f = 0.0, -1
    for a in (0.0, 0.25, 0.5, 0.75):
        Pm = (1 - a) * P + a * (Hn / (Hn.sum(1, keepdims=True) + 1e-6))
        f = f1_score(yk_cal, cls_arr[Pm[cal_known].argmax(1)], average="macro", labels=classes, zero_division=0)
        if f > best_f:
            best_alpha, best_f = a, f
    Pmix = (1 - best_alpha) * P + best_alpha * (Hn / (Hn.sum(1, keepdims=True) + 1e-6))
    top = Pmix.argmax(1)
    srt = np.sort(Pmix, axis=1)
    p_top, margin = srt[:, -1], srt[:, -1] - srt[:, -2]

    # ---------------- nearest references & novelty (cosine kNN against library events)
    ref_mask = (ev.role == "library").values & (ev.truth == "known").values & prim
    ref_ids = np.where(ref_mask)[0]

    def knn(X, k=3):
        S = X @ X[ref_ids].T
        # exclude self-matches for library items
        self_pos = {g: i for i, g in enumerate(ref_ids)}
        for g, i in self_pos.items():
            S[g, i] = -1
        nn = np.argsort(-S, axis=1)[:, :8]
        sims = np.take_along_axis(S, nn, axis=1)
        return ref_ids[nn], sims, 1.0 - sims[:, :k].mean(1)

    nn_bn, sim_bn, nov_bn = knn(Xbn)
    nn_ssl, sim_ssl, nov_ssl = knn(Xssl)

    # ---------------- biological evidence (bio vs environmental noise), library only
    def bio_feats(idx):
        return np.hstack([Xbn[idx], Xssl[idx], ev[["flatness", "low_ratio", "nonbio_max", "head_bio_allowed"]].values[idx]])

    bio_train = lib_known | lib_noise
    Xb_all = bio_feats(np.arange(len(ev)))
    bio_scaler = StandardScaler().fit(Xb_all[bio_train])
    bio_clf = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(
        bio_scaler.transform(Xb_all[bio_train]), lib_known[bio_train].astype(int))
    p_bio_raw = bio_clf.predict_proba(bio_scaler.transform(Xb_all))[:, 1]
    # ablation (calibration): does the self-supervised part of the evidence model add signal?
    cal_y_bio = (ev.truth[cal] != "noise").astype(int).values
    no_ssl_cols = np.r_[0:Xbn.shape[1], Xbn.shape[1] + Xssl.shape[1]:Xb_all.shape[1]]
    sc2 = StandardScaler().fit(Xb_all[bio_train][:, no_ssl_cols])
    clf2 = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(sc2.transform(Xb_all[bio_train][:, no_ssl_cols]), lib_known[bio_train].astype(int))
    BIO_ABLATION.clear()
    BIO_ABLATION.update({
        "with_ssl": float(roc_auc_score(cal_y_bio, p_bio_raw[cal])),
        "without_ssl": float(roc_auc_score(cal_y_bio, clf2.predict_proba(sc2.transform(Xb_all[cal][:, no_ssl_cols]))[:, 1])),
    })
    # Platt recalibration on the calibration split (biological = known + unknown_bio)
    cal_bio_y = (ev.truth[cal] != "noise").astype(int).values
    platt = LogisticRegression(C=1e3, max_iter=2000).fit(np.log(p_bio_raw[cal] + 1e-6)[:, None] - np.log(1 - p_bio_raw[cal] + 1e-6)[:, None], cal_bio_y)
    logit = np.log(p_bio_raw + 1e-6) - np.log(1 - p_bio_raw + 1e-6)
    p_bio = platt.predict_proba(logit[:, None])[:, 1]

    # ---------------- novelty space selection on calibration (known vs unknown_bio)
    cal_bio = cal & (ev.truth != "noise").values
    y_unk = (ev.truth[cal_bio] == "unknown_bio").astype(int).values
    nov_opts = {
        "knn_birdnet": nov_bn, "knn_ssl": nov_ssl,
        "knn_mean": 0.5 * (nov_bn / np.median(nov_bn[ref_mask]) + nov_ssl / np.median(nov_ssl[ref_mask])),
        "msp": 1 - p_top,
    }
    nov_auc = {k: float(roc_auc_score(y_unk, v[cal_bio])) for k, v in nov_opts.items()}
    nov_choice = max([k for k in nov_opts if k != "msp"], key=lambda k: nov_auc[k])
    nov = nov_opts[nov_choice]
    # express novelty as percentile relative to library reference self-distances (interpretable)
    ref_nov = np.sort(nov[ref_mask])
    nov_pct = np.searchsorted(ref_nov, nov) / max(len(ref_nov), 1)

    # ---------------- calibrated P(top label correct | library species), fitted on cal-known
    corr_X = np.column_stack([p_top, margin, sim_bn[:, 0], sim_ssl[:, 0]])
    corr_y = (cls_arr[top][cal_known] == yk_cal).astype(int)
    corr_clf = LogisticRegression(C=1.0, max_iter=2000).fit(corr_X[cal_known], corr_y)
    p_correct = corr_clf.predict_proba(corr_X)[:, 1]

    # ---------------- thresholds (calibration split only)
    def decide(t_bio, t_nov, t_known, t_strong=None, gap=0.0):
        """Four outcomes. Novelty between (t_nov - gap) and t_nov is a grey zone -> abstain."""
        t_strong = t_bio if t_strong is None else t_strong
        out = np.full(len(ev), "ambiguous", dtype=object)
        usable = (ev.snr_db.values >= 3.0) & (ev.clip_frac.values <= 0.05) & ((ev.t1 - ev.t0).values >= 0.25)
        out[p_bio < t_bio] = "noise"
        unf = (p_bio >= t_strong) & (nov_pct >= t_nov)
        out[unf] = "unfamiliar"
        kn = (p_bio >= t_bio) & (nov_pct < t_nov - gap) & (p_correct >= t_known)
        out[kn] = "known"
        out[~usable & (out != "noise")] = "ambiguous"
        return out

    def objective(out, mask):
        tr = ev.truth.values[mask]
        o = out[mask]
        lab = ev.truth_label.values[mask]
        pred_lab = cls_arr[top][mask]
        km = tr == "known"
        y_pred_known = np.where((o == "known"), pred_lab, "__abstain__")
        f_known = f1_score(lab[km], y_pred_known[km], average="macro", labels=sorted(set(lab[km])), zero_division=0) if km.any() else 0
        um = tr == "unknown_bio"
        tp = ((o == "unfamiliar") & um).sum()
        prec = tp / max((o == "unfamiliar").sum(), 1)
        rec = tp / max(um.sum(), 1)
        f_unk = 2 * prec * rec / max(prec + rec, 1e-9)
        nm = tr == "noise"
        noise_ok = 1 - ((o[nm] == "unfamiliar") | (o[nm] == "known")).mean() if nm.any() else 1
        # precision of committed (non-abstained) decisions: rewards abstaining on hard cases
        com = o != "ambiguous"
        right = ((o == "known") & km & (pred_lab == lab)) | ((o == "unfamiliar") & um) | ((o == "noise") & nm)
        committed_prec = right[com].mean() if com.any() else 0
        return (f_known + f_unk + noise_ok + committed_prec) / 4, f_known, f_unk, noise_ok, committed_prec

    # t_bio: balanced accuracy of biological vs noise on calibration
    best = None
    for tb in np.linspace(0.1, 0.9, 17):
        pr = p_bio[cal] >= tb
        ba = 0.5 * (pr[cal_bio_y == 1].mean() + (~pr[cal_bio_y == 0]).mean())
        if best is None or ba > best[0]:
            best = (ba, tb)
    t_bio = float(best[1])
    t_strong = min(0.95, t_bio + 0.15)
    grid = []
    for tn in np.linspace(0.5, 0.99, 50):
        for gap in (0.0, 0.05, 0.1, 0.15, 0.2):
            for tk in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                out = decide(t_bio, tn, tk, t_strong, gap)
                grid.append((objective(out, cal)[0], tn, gap, tk))
    _, t_nov, t_gap, t_known = max(grid)
    outcome = decide(t_bio, t_nov, t_known, t_strong, t_gap)
    cal_obj = objective(outcome, cal)

    thresholds = {
        "t_bio": round(t_bio, 3), "t_bio_strong_for_unfamiliar": round(t_strong, 3),
        "t_novelty_percentile": round(float(t_nov), 3), "t_known_below_novelty": round(float(t_nov - t_gap), 3),
        "t_known_p_correct": round(float(t_known), 3),
        "usability": "SNR >= 3 dB, clipping <= 5 %, event >= 0.25 s",
        "fitted_on": "calibration split (species-disjoint unknowns, recordist-disjoint knowns, ESC-50 fold 4)",
        "status": "calibrated",
    }

    # ---------------- baselines (same events, same split)
    base_closed = np.full(len(ev), "known", dtype=object)  # B0: forced closed-set
    best_msp = None
    for tau in np.linspace(0.05, 0.95, 37):  # B1: max-softmax threshold
        o = np.where(p_top >= tau, "known", "unfamiliar").astype(object)
        f = objective(o, cal)[0]
        if best_msp is None or f > best_msp[0]:
            best_msp = (f, tau)
    tau_msp = float(best_msp[1])
    base_msp = np.where(p_top >= tau_msp, "known", "unfamiliar").astype(object)

    # ---------------- freeze the decision model and verify it reproduces these decisions exactly
    self_pos = np.full(len(ev), -1)
    self_pos[ref_ids] = np.arange(len(ref_ids))
    scorer = Scorer(
        library=list(library), cls_arr=cls_arr, head_cols=[lib_idx[c] for c in cls_arr],
        exclude_idx=set(map(int, exclude_idx)), nonbio=set(NONBIO), rec_choice=choice, rec_clf=clf,
        alpha=float(best_alpha), ssl_scaler=ssl_scaler, ref_rows=ref_ids, R_bn=Xbn[ref_ids], R_ssl=Xssl[ref_ids],
        bio_scaler=bio_scaler, bio_clf=bio_clf, platt=platt, nov_choice=nov_choice,
        med_bn=float(np.median(nov_bn[ref_mask])), med_ssl=float(np.median(nov_ssl[ref_mask])),
        ref_nov_sorted=ref_nov, corr_clf=corr_clf,
        th={"t_bio": t_bio, "t_strong": t_strong, "t_nov": float(t_nov), "gap": float(t_gap), "t_known": float(t_known)})
    chk = scorer.score(ev, Ebn, Essl, self_pos)
    agree = float((chk["outcome"] == outcome).mean())
    if agree < 0.999:
        raise RuntimeError(f"frozen scorer disagrees with build decisions ({agree:.4f})")
    scorer.save()
    np.savez_compressed(WORK / "study_probs.npz", P=chk["Pmix"].astype(np.float32), classes=np.array([str(c) for c in cls_arr]))

    ev["species_pred"] = cls_arr[top]
    ev["p_top"] = p_top
    ev["margin"] = margin
    ev["p_correct"] = p_correct
    ev["p_bio"] = p_bio
    ev["novelty"] = nov
    ev["novelty_pct"] = nov_pct
    ev["nov_bn"] = nov_bn
    ev["nov_ssl"] = nov_ssl
    ev["sim_top_bn"] = sim_bn[:, 0]
    ev["outcome"] = outcome
    ev["base_closed"] = base_closed
    ev["base_msp"] = base_msp

    # ---------------- geo plausibility (BirdNET geomodel; evidence only)
    from .models.encoders import birdnet_geo, week48

    geo = birdnet_geo()
    man = manifest.drop_duplicates("media_id").set_index("media_id")
    geo_cache: dict[tuple, np.ndarray] = {}
    geo_pl, geo_expected = [], []
    lib_set = set(library)
    for r in ev.itertuples():
        g = None
        if r.media_id in man.index:
            m = man.loc[r.media_id]
            if pd.notna(m.lat_coarse) and isinstance(m.date, str) and len(m.date) >= 10:
                key = (float(m.lat_coarse), float(m.lon_coarse), week48(int(m.date[5:7]), int(m.date[8:10])))
                if key not in geo_cache:
                    geo_cache[key] = geo.predict(*key)
                g = geo_cache[key]
        if g is None:
            geo_pl.append(None)
            geo_expected.append([])
            continue
        j = geo.index.get(r.species_pred)
        geo_pl.append(None if j is None else round(float(g[j]), 4))
        # expected nearby species that are NOT in the reference library (what to compare next)
        order = np.argsort(-g)[:60]
        exp = [(geo.sci[i], round(float(g[i]), 3)) for i in order if geo.sci[i] not in lib_set][:5]
        geo_expected.append(exp)
    ev["geo_plausibility"] = geo_pl
    ev["geo_expected_outside_library"] = geo_expected

    # ---------------- discovery: cluster unfamiliar candidates in self-supervised space
    review = ev.role.isin(["cal", "test"]).values
    cand = review & (ev.outcome == "unfamiliar").values
    clusters, labels_c, layout = discover(ev, Xssl, Xbn, cand, recs, review)
    ev["cluster"] = labels_c

    # ---------------- ranking
    rank_info = rank(ev, clusters)
    ev["priority"] = rank_info["priority"]
    ev["contrib"] = rank_info["contrib"]

    # ---------------- persist
    persist(ev, recs, manifest, tax, clusters, layout, Xbn, Xssl, nn_bn, sim_bn, nn_ssl, sim_ssl, thresholds, {
        "recogniser_choice": choice, "recogniser_cal_macro_f1": rec_scores, "head_blend_alpha": best_alpha,
        "novelty_choice": nov_choice, "novelty_cal_auroc": nov_auc, "tau_msp": tau_msp,
        "discovery": DISCOVERY_INFO, "scorer_agreement": agree, "bio_cal_auroc": BIO_ABLATION,
        "cal_objective": dict(zip(["mean", "known_macro_f1", "unknown_f1", "noise_rejection", "committed_precision"], map(float, cal_obj))),
        "classes": classes, "build_seconds": round(time.time() - t_start, 1),
        "models": {"acoustic": bn.version, "ssl": "Audio-MAE ViT-B/16 (AudioSet-2M, self-supervised)", "geo": geo.name},
    })
    return {"events": len(ev), "thresholds": thresholds}


# ----------------------------------------------------------------------------- discovery
def hdbscan_labels(X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """PCA (<= 24 d) -> L2 -> HDBSCAN. min_cluster_size 4 suits a few hundred candidates;
    points that fit no group stay outliers (-1) and remain visible as singletons."""
    from sklearn.cluster import HDBSCAN

    if len(idx) < 5:
        return np.full(len(idx), -1)
    Z = PCA(n_components=min(24, len(idx) - 1), random_state=0).fit_transform(X[idx])
    return HDBSCAN(min_cluster_size=4, min_samples=2, metric="euclidean").fit_predict(l2n(Z))


def cluster_agreement(lab: np.ndarray, truth: np.ndarray) -> dict:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    m = lab != -1
    if m.sum() < 3:
        return {"ari": 0.0, "nmi": 0.0, "purity": 0.0, "clustered": float(m.mean())}
    pur = 0
    for c in set(lab[m]):
        vals = truth[lab == c]
        pur += Counter(vals).most_common(1)[0][1]
    return {"ari": float(adjusted_rand_score(truth[m], lab[m])), "nmi": float(normalized_mutual_info_score(truth[m], lab[m])),
            "purity": pur / m.sum(), "clustered": float(m.mean())}


SPACES: dict[str, np.ndarray] = {}
ADAPTED: dict = {}
DISCOVERY_INFO: dict = {}


def discover(ev, Xssl, Xbn, cand, recs, review):
    SPACES.clear()
    SPACES.update({"ssl_audiomae": Xssl, "birdnet_embedding": Xbn})
    if len(WINDOWS) == len(ev):
        from .ssl_adapt import train

        ad, info = train(WINDOWS, ev.role.isin(["library", "cal"]).values)
        ad.save()
        SPACES["ssl_adapted"] = ad.embed_events(WINDOWS)
        for mid, r in recs.items():
            r["_bg_ada"] = ad.embed_events([(r["_bg_bn"][None], r["_bg_ssl"][None])])[0]
        DISCOVERY_INFO["ssl_adaptation"] = info
        ADAPTED.clear()
        ADAPTED["X"] = SPACES["ssl_adapted"]
    # choose the discovery space on the CALIBRATION split: agreement with held-out source labels
    cal_c = np.where(cand & (ev.role == "cal").values & (ev.truth == "unknown_bio").values)[0]
    scores = {}
    for name, X in SPACES.items():
        lab = hdbscan_labels(X, cal_c)
        scores[name] = cluster_agreement(lab, ev.truth_label.values[cal_c])
    choice = max(scores, key=lambda k: scores[k]["ari"]) if len(cal_c) >= 5 else "birdnet_embedding"
    DISCOVERY_INFO.update({"space_choice": choice, "cal_scores": scores, "cal_events": int(len(cal_c))})
    Xd = SPACES[choice]
    idx = np.where(cand)[0]
    labels = np.full(len(ev), -1)
    clusters = []
    if len(idx) >= 5:
        lab = hdbscan_labels(Xd, idx)
        labels[idx] = lab
        for c in sorted(set(lab) - {-1}):
            members = idx[lab == c]
            clusters.append(cluster_stats(ev, members, int(c), Xd, Xbn, recs))
    # layout for display only: UMAP of review events + library references in the discovery space
    import umap

    lay_idx = np.where(review | ((ev.role == "library") & ev.primary).values)[0]
    emb2 = umap.UMAP(n_neighbors=15, min_dist=0.15, metric="cosine", random_state=7).fit_transform(Xd[lay_idx])
    emb2 = (emb2 - emb2.min(0)) / (emb2.max(0) - emb2.min(0) + 1e-9)
    layout = {int(i): (round(float(x), 4), round(float(y), 4)) for i, (x, y) in zip(lay_idx, emb2)}
    return clusters, labels, layout


def cluster_stats(ev, members, cid, Xssl, Xbn, recs) -> dict:
    sub = ev.iloc[members]
    recs_n = sub.media_id.nunique()
    obs = sub.media_id.map(lambda m: m).nunique()
    recordists = sub.media_id.map(lambda m: recs[m].get("_recordist", "")).nunique() if False else None
    S = Xssl[members] @ Xssl[members].T
    n = len(members)
    cohesion = float((S.sum() - n) / max(n * (n - 1), 1))
    # background control: do the quiet windows of the same recordings look alike too?
    bg_key = "_bg_bn" if Xssl.shape[1] == 1280 else "_bg_ssl"
    if Xssl.shape[1] not in (1280, 768):  # adapted space: embed the background windows with the same head
        bg_key = "_bg_ada"
    B = np.stack([recs[m][bg_key] for m in sub.media_id])
    B = l2n((B - B.mean(0)) / (B.std(0) + 1e-6))
    Sb = B @ B.T
    bg_cohesion = float((Sb.sum() - n) / max(n * (n - 1), 1))
    centroid = Xssl[members].mean(0)
    medoid = members[int(np.argmax(Xssl[members] @ centroid))]
    return {"cluster_id": cid, "members": [int(m) for m in members], "n_events": int(n), "n_recordings": int(recs_n),
            "cohesion": round(cohesion, 4), "background_cohesion": round(bg_cohesion, 4), "medoid": int(medoid)}


# ----------------------------------------------------------------------------- ranking
WEIGHTS = {"biological_evidence": 0.30, "novelty": 0.25, "independent_recurrence": 0.20,
           "quality": 0.10, "corroboration": 0.15}
ARTEFACT_MAX = 0.35


def recurrence_score(n_recordists: int) -> float:
    return float(min(1.0, np.log2(1 + max(n_recordists - 1, 0)) / 3.0))


def rank(ev: pd.DataFrame, clusters: list[dict], recordist_of=None) -> dict:
    man = pd.read_csv(ROOT / "data/manifests/sample_manifest.csv").drop_duplicates("media_id").set_index("media_id")
    rec_of = man.recordist.to_dict()
    cl_by = {c["cluster_id"]: c for c in clusters}
    for c in clusters:
        mem = ev.iloc[c["members"]]
        c["recordists"] = sorted({rec_of.get(m, "?") for m in mem.media_id})
        c["n_recordists"] = len(c["recordists"])
        top_rec = Counter(rec_of.get(m, "?") for m in mem.media_id).most_common(1)[0]
        c["dominant_recordist_share"] = round(top_rec[1] / len(mem), 3)
    pr, contrib = [], []
    for r in ev.itertuples():
        c = cl_by.get(r.cluster) if r.cluster != -1 else None
        n_rec = c["n_recordists"] if c else 1
        q = float(np.clip((r.snr_db - 3) / 27.0, 0, 1))
        geo_ok = r.geo_plausibility is not None
        corr = 0.5 if geo_ok else 0.0
        parts = {
            "biological_evidence": WEIGHTS["biological_evidence"] * float(r.p_bio),
            "novelty": WEIGHTS["novelty"] * float(r.novelty_pct) if r.outcome in ("unfamiliar", "ambiguous") else 0.0,
            "independent_recurrence": WEIGHTS["independent_recurrence"] * recurrence_score(n_rec),
            "quality": WEIGHTS["quality"] * q,
            "corroboration": WEIGHTS["corroboration"] * corr,
        }
        art = 0.0
        art += 0.15 * float(np.clip((r.flatness - 0.2) / 0.4, 0, 1))
        art += 0.10 * float(min(1.0, r.clip_frac * 20))
        if c and c["dominant_recordist_share"] > 0.8 and c["n_events"] >= 3:
            art += 0.10
        art = min(art, ARTEFACT_MAX)
        parts["artefact_penalty"] = -art
        s = sum(parts.values())
        if r.outcome == "noise":
            s *= 0.25
        elif r.outcome == "known":
            s *= 0.5
        pr.append(round(s, 4))
        contrib.append({k: round(v, 4) for k, v in parts.items()})
    return {"priority": pr, "contrib": contrib}


# ----------------------------------------------------------------------------- persist
def persist(ev, recs, manifest, tax, clusters, layout, Xbn, Xssl, nn_bn, sim_bn, nn_ssl, sim_ssl, thresholds, meta):
    WORK.mkdir(parents=True, exist_ok=True)
    if DB.exists():
        # keep reviews; rebuild the derived tables
        con = sqlite3.connect(DB)
    else:
        con = sqlite3.connect(DB)
    from .imports import clear_imports

    clear_imports(con)  # imported rows are tied to the previous study's row ids
    con.execute("CREATE TABLE IF NOT EXISTS reviews (id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT, action TEXT, note TEXT, created_at TEXT, undone INTEGER DEFAULT 0)")
    out = ev.copy()
    out["layout_x"] = [layout.get(i, (None, None))[0] for i in range(len(ev))]
    out["layout_y"] = [layout.get(i, (None, None))[1] for i in range(len(ev))]
    out["nearest_refs"] = [json.dumps([[int(a), round(float(b), 4)] for a, b in zip(nn_bn[i][:5], sim_bn[i][:5])]) for i in range(len(ev))]
    out["nearest_refs_ssl"] = [json.dumps([[int(a), round(float(b), 4)] for a, b in zip(nn_ssl[i][:5], sim_ssl[i][:5])]) for i in range(len(ev))]
    for col in ("head", "contrib", "geo_expected_outside_library"):
        out[col] = out[col].map(lambda v: json.dumps({str(k): v_ for k, v_ in v.items()} if isinstance(v, dict) else v))
    out.reset_index().rename(columns={"index": "row"}).to_sql("events", con, if_exists="replace", index=False)
    con.execute("CREATE INDEX IF NOT EXISTS ev_media ON events(media_id)")
    manifest.drop_duplicates("media_id").to_sql("media", con, if_exists="replace", index=False)
    tax.to_sql("taxonomy", con, if_exists="replace", index=False)
    con.execute("DROP TABLE IF EXISTS clusters")
    con.execute("CREATE TABLE clusters (cluster_id INTEGER PRIMARY KEY, data TEXT)")
    for c in clusters:
        con.execute("INSERT INTO clusters VALUES (?, ?)", (c["cluster_id"], json.dumps(c)))
    con.execute("DROP TABLE IF EXISTS meta")
    con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT INTO meta VALUES (?, ?)", ("thresholds", json.dumps(thresholds)))
    con.execute("INSERT INTO meta VALUES (?, ?)", ("build", json.dumps(meta)))
    con.commit()
    con.close()
    np.savez_compressed(WORK / "study_arrays.npz", Xbn=Xbn.astype(np.float16), Xssl=Xssl.astype(np.float16),
                        discovery_space=np.array(DISCOVERY_INFO.get("space_choice", "ssl_audiomae")),
                        Xada=ADAPTED.get("X", np.zeros((len(ev), 1))).astype(np.float16))
    # recording-level JSON is already on disk; strip numpy helpers
    print(json.dumps({"events": len(ev), "clusters": len(clusters), "thresholds": thresholds,
                      "meta": {k: v for k, v in meta.items() if k != "classes"}}, indent=1, default=str))


if __name__ == "__main__":
    build()
