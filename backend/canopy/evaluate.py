"""Evaluate the frozen study on the held-out TEST split and write data/work/validation.json.

Run after build.py (which fits everything on library + calibration and freezes the model).
This file never refits a decision threshold. It only reads test labels to score.

    python -m canopy.evaluate              # everything (robustness takes ~10-15 min on 4 CPUs)
    python -m canopy.evaluate --fast       # skip the noise-mixing robustness experiment

Units of analysis
  * Recognition / open-set: one primary event per recording (the recording-level decision).
  * Clustering: test events from species outside the library that the system flagged unfamiliar.
  * Ranking: one item per recording (its highest-priority event), as the queue shows them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "work"
RNG = np.random.default_rng(20261219)
SNRS = (20, 10, 5, 0)


# ----------------------------------------------------------------------------- helpers
def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def macro_f1_known(sub: pd.DataFrame, said_known: np.ndarray, classes: list[str]) -> float:
    """Macro F1 over the library species present in this subset; an abstention or a non-'known'
    outcome is a miss for the true species, and a wrong species is a false positive for it."""
    pred = np.where(said_known, sub.species_pred.values, "__not_known__")
    present = sorted(set(sub.truth_label.values))
    return float(f1_score(sub.truth_label.values, pred, average="macro", labels=present, zero_division=0))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    e, n = 0.0, len(p)
    for a in range(bins):
        m = (p >= a / bins) & (p < (a + 1) / bins + (1e-9 if a == bins - 1 else 0))
        if m.any():
            e += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return e


def bootstrap_ci(fn, groups: np.ndarray, n: int = 400) -> tuple[float, float]:
    """Percentile CI, resampling recordings (groups) with replacement."""
    uniq = np.unique(groups)
    vals = []
    for _ in range(n):
        pick = RNG.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        try:
            vals.append(fn(idx))
        except ValueError:
            continue
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def purity(lab: np.ndarray, truth: np.ndarray) -> float:
    m = lab != -1
    if not m.any():
        return 0.0
    return sum(Counter(truth[lab == c]).most_common(1)[0][1] for c in set(lab[m])) / m.sum()


# ----------------------------------------------------------------------------- main table
def recognition(ev: pd.DataFrame, classes: list[str]) -> tuple[list, list, dict]:
    t = ev[(ev.role == "test") & (ev.primary == 1)].copy()
    kn, un, no = (t.truth == "known").values, (t.truth == "unknown_bio").values, (t.truth == "noise").values
    bio = kn | un
    methods = {
        "closed": {"name": "Closed-set baseline", "desc": "Library recogniser forced to name a library species for every recording (no rejection)."},
        "msp": {"name": "Confidence threshold", "desc": "Same recogniser; 'unfamiliar' when its top-class share is below a threshold fitted on calibration (Hendrycks & Gimpel 2017)."},
        "canopy": {"name": "Canopy", "desc": "Four outcomes from calibrated biological evidence, reference-library novelty and calibrated P(label correct), with a grey zone that abstains."},
    }
    out = {"closed": np.full(len(t), "known", dtype=object), "msp": t.base_msp.values, "canopy": t.outcome.values}
    rows = []

    def add(metric, key, fn, higher=True, n=None, note=None):
        rows.append({"metric": metric, "key": key, "values": {m: r4(fn(m)) for m in methods}, "higher_better": higher,
                     "n": int(n if n is not None else len(t)), **({"note": note} if note else {})})

    tk = t[kn]
    add("Known species: macro F1 (abstentions count as misses)", "known_macro_f1",
        lambda m: macro_f1_known(tk, out[m][kn] == "known", classes), n=kn.sum())
    add("Known species: precision of 'known' calls", "known_precision",
        lambda m: float((tk.species_pred.values == tk.truth_label.values)[out[m][kn] == "known"].sum()
                        / max(((out[m] == "known") & bio).sum(), 1)), n=bio.sum(),
        note="Correct species among all biological recordings called 'known' (wrong species or an unknown species called known both count against).")
    add("Unknown species: detection AUROC", "unknown_auroc",
        lambda m: None if m == "closed" else roc_auc_score(un[bio], (t.novelty_pct.values if m == "canopy" else 1 - t.p_top.values)[bio]),
        n=bio.sum(), note="Score: novelty percentile against the library (Canopy) or 1 − top share (threshold). The closed-set baseline has no unknown score.")
    add("Unknown species: F1 for 'unfamiliar'", "unknown_f1",
        lambda m: f1_score(un[bio | no], out[m][bio | no] == "unfamiliar", zero_division=0), n=(bio | no).sum())
    add("Unknown species wrongly called a library species", "false_known_rate",
        lambda m: float((out[m][un] == "known").mean()), higher=False, n=un.sum())
    add("Environmental noise kept out of species results", "noise_rejection",
        lambda m: float(((out[m][no] != "known") & (out[m][no] != "unfamiliar")).mean()), n=no.sum(),
        note="Share of ESC-50 noise clips (rain, wind, engines, insects excluded) not reported as a species or unfamiliar call.")
    add("Decisions committed (coverage)", "coverage",
        lambda m: float((out[m] != "ambiguous").mean()), n=len(t), note="Canopy abstains ('ambiguous') instead of guessing.")
    right = {m: ((out[m] == "known") & kn & (t.species_pred.values == t.truth_label.values)) | ((out[m] == "unfamiliar") & un)
             | ((out[m] == "noise") & no) for m in methods}
    add("Accuracy of committed decisions", "committed_accuracy",
        lambda m: float(right[m][out[m] != "ambiguous"].mean()), n=len(t))
    yk = (tk.species_pred.values == tk.truth_label.values).astype(float)
    add("Calibration error of the confidence shown (ECE, known species)", "ece", higher=False, n=kn.sum(),
        fn=lambda m: None if m == "closed" else ece(tk.p_correct.values if m == "canopy" else tk.p_top.values, yk),
        note="Canopy shows calibrated P(label correct); the threshold baseline's top share is not calibrated.")

    # bootstrap CIs for the headline (recording groups = recordist to respect dependence)
    grp = t.recordist.fillna("?").values
    ci = {
        "known_macro_f1": bootstrap_ci(lambda i: macro_f1_known(t.iloc[i][kn[i]], out["canopy"][i][kn[i]] == "known", classes), grp),
        "unknown_auroc": bootstrap_ci(lambda i: roc_auc_score(un[i][bio[i]], t.novelty_pct.values[i][bio[i]]), grp),
    }
    val = {r["key"]: r["values"] for r in rows}
    ca = {m: right[m][out[m] != "ambiguous"] for m in methods}
    ci["committed_accuracy"] = bootstrap_ci(lambda i: float(right["canopy"][i][out["canopy"][i] != "ambiguous"].mean()), grp)
    headline = [
        {"label": "Committed decisions that are right", "value": val["committed_accuracy"]["canopy"],
         "delta": r4(val["committed_accuracy"]["canopy"] - val["committed_accuracy"]["closed"]), "delta_label": "vs closed set",
         "n": f"{len(t)} rec · coverage {val['coverage']['canopy']:.2f} · CI {ci['committed_accuracy'][0]:.2f}–{ci['committed_accuracy'][1]:.2f}"},
        {"label": "Unknown-species AUROC", "value": val["unknown_auroc"]["canopy"],
         "delta": r4(val["unknown_auroc"]["canopy"] - val["unknown_auroc"]["msp"]), "delta_label": "vs confidence threshold",
         "n": f"{bio.sum()} rec · 95% CI {ci['unknown_auroc'][0]:.2f}–{ci['unknown_auroc'][1]:.2f}"},
        {"label": "Unknowns called a library species", "value": val["false_known_rate"]["canopy"],
         "delta": r4(val["false_known_rate"]["canopy"] - val["false_known_rate"]["closed"]), "delta_label": "vs closed set",
         "n": f"{un.sum()} rec", "higher_better": False},
        {"label": "Calibration error of shown confidence", "value": val["ece"]["canopy"],
         "delta": r4(val["ece"]["canopy"] - val["ece"]["msp"]), "delta_label": "vs confidence threshold",
         "n": f"{kn.sum()} rec · lower is better", "higher_better": False},
    ]
    detail = {"confusion": pd.crosstab(t.truth, t.outcome).to_dict(), "ci": ci, "n_test_recordings": int(len(t))}
    return [{"id": k, **v} for k, v in methods.items()], rows, {"headline": headline, **detail}


# ----------------------------------------------------------------------------- clustering
def clustering(ev: pd.DataFrame, Xbn: np.ndarray, Xssl: np.ndarray, space: str, Xada: np.ndarray | None = None) -> dict:
    from .build import hdbscan_labels

    cand = ev[ev.role.isin(["cal", "test"]) & (ev.outcome == "unfamiliar")]
    idx = cand.row.values.astype(int)
    if len(idx) < 10:
        return {"status": "not_measured", "reason": "fewer than 10 unfamiliar candidates"}
    rows = []
    spaces = {"BirdNET embedding": Xbn, "Audio-MAE (self-supervised)": Xssl}
    if Xada is not None:
        spaces["Self-supervised adapted (contrastive)"] = Xada
    key_of = {"birdnet_embedding": "BirdNET embedding", "ssl_audiomae": "Audio-MAE (self-supervised)",
              "ssl_adapted": "Self-supervised adapted (contrastive)"}
    chosen_name = key_of.get(space, "Audio-MAE (self-supervised)")
    for name, X in spaces.items():
        lab_all = hdbscan_labels(X, idx)
        lab_of = dict(zip(idx, lab_all))
        ev_t = cand[(cand.role == "test") & (cand.truth == "unknown_bio")]
        for unit in ("events", "recordings"):
            sub = ev_t if unit == "events" else ev_t.sort_values("primary", ascending=False).drop_duplicates("media_id")
            lab = np.array([lab_of[r] for r in sub.row.values])
            truth = sub.truth_label.values
            m = lab != -1
            # stability: re-cluster 80 % subsamples of the candidate pool, compare on shared test items
            stab = []
            for _ in range(8):
                keep = np.sort(RNG.choice(len(idx), int(0.8 * len(idx)), replace=False))
                lab_s = dict(zip(idx[keep], hdbscan_labels(X, idx[keep])))
                shared = [r for r in sub.row.values if r in lab_s]
                if len(shared) > 5:
                    stab.append(adjusted_rand_score([lab_of[r] for r in shared], [lab_s[r] for r in shared]))
            rec = sub.recordist.fillna("?").values
            rows.append({
                "space": f"{name}{' (chosen)' if name == chosen_name else ''} · {unit}",
                "ari": r4(adjusted_rand_score(truth[m], lab[m])) if m.sum() > 2 else None,
                "nmi": r4(normalized_mutual_info_score(truth[m], lab[m])) if m.sum() > 2 else None,
                "purity": r4(purity(lab, truth)), "n_clusters": int(len(set(lab[m]))),
                "clustered_frac": r4(m.mean()), "stability_ari": r4(np.mean(stab)) if stab else None,
                "nmi_recordist": r4(normalized_mutual_info_score(rec[m], lab[m])) if m.sum() > 2 else None,
                "n": int(len(sub)),
            })
    # random control: same cluster-size distribution, shuffled assignment
    ev_t = cand[(cand.role == "test") & (cand.truth == "unknown_bio")]
    X = spaces[chosen_name]
    lab_of = dict(zip(idx, hdbscan_labels(X, idx)))
    lab = np.array([lab_of[r] for r in ev_t.row.values])
    m = lab != -1
    rnd = [adjusted_rand_score(ev_t.truth_label.values[m], RNG.permutation(lab[m])) for _ in range(50)] if m.sum() > 2 else [0]
    rows.append({"space": "Random control (shuffled labels, events)", "ari": r4(np.mean(rnd)), "nmi": None, "purity": None,
                 "n_clusters": int(len(set(lab[m]))), "clustered_frac": r4(m.mean()), "stability_ari": None,
                 "nmi_recordist": None, "n": int(len(ev_t))})
    multi = [c for c in cand.cluster.unique() if c != -1]
    return {"status": "measured", "rows": rows, "n_events": int(len(ev_t)), "n_species": int(ev_t.truth_label.nunique()),
            "note": ("'recordings' keeps one event per recording, so repeated calls inside one file cannot inflate agreement. "
                     "Clusters are formed over all unfamiliar calibration+test events without labels; scores use test events only."),
            "n_candidate_events": int(len(idx)), "n_study_clusters": int(len(multi))}


# ----------------------------------------------------------------------------- ranking
def ranking(ev: pd.DataFrame) -> dict:
    t = ev[ev.role == "test"].sort_values("priority", ascending=False).drop_duplicates("media_id")
    y = (t.truth == "unknown_bio").values
    lc = ev[ev.role == "test"].assign(u=lambda d: 1 - d.p_top).sort_values("u", ascending=False).drop_duplicates("media_id")
    y_lc = (lc.truth == "unknown_bio").values
    rows = [{"k": k, "canopy": r4(y[:k].mean()), "low_confidence": r4(y_lc[:k].mean()), "n_true": int(y.sum())}
            for k in (10, 25, 50, 100) if k <= len(t)]
    return {"status": "measured", "rows": rows, "base_rate": r4(y.mean()),
            "note": f"One item per test recording (its highest-priority event). Base rate of outside-library recordings: {y.mean():.2f}. "
                    "Priority weights were set by hand before testing (documented in build.py); they were not tuned on test labels."}


# ----------------------------------------------------------------------------- fusion / missing modality
def fusion(ev: pd.DataFrame, classes: list[str], cls_arr: np.ndarray, P_audio: np.ndarray, media: pd.DataFrame) -> dict:
    ia = WORK / "image_arrays.npz"
    if not ia.exists():
        return {"status": "not_measured", "reason": "image pipeline (process_images.py) has not been run"}
    A = np.load(ia, allow_pickle=False)
    lib_img = [str(x) for x in A["library"]]
    order = [lib_img.index(c) for c in cls_arr]
    P_img = {str(i): p[order] for i, p in zip(A["photo_ids"], A["photo_P_lib"])}
    photos_by_obs = media[media.modality == "image"].reset_index().groupby("event_id").media_id.apply(list).to_dict()
    prim = ev[ev.primary == 1]
    rows_by_role = {}
    for role in ("cal", "test"):
        sub = prim[(prim.role == role) & (prim.truth == "known")]
        items = []
        for r in sub.itertuples():
            ph = [P_img[p] for p in photos_by_obs.get(r.obs_id, []) if p in P_img]
            if ph:
                items.append((int(r.row), r.truth_label, np.mean(ph, axis=0)))
        rows_by_role[role] = items

    def acc(items, w, drop_audio=False, drop_image=False):
        hits = []
        for row, truth, pi in items:
            pa = P_audio[row]
            la = np.log(pa + 1e-6) if not drop_audio else 0
            li = w * np.log(pi + 1e-6) if not drop_image else 0
            hits.append(cls_arr[int(np.argmax(la + li))] == truth)
        return float(np.mean(hits)) if hits else None

    cal, test = rows_by_role["cal"], rows_by_role["test"]
    if len(cal) < 5 or len(test) < 5:
        return {"status": "not_measured", "reason": f"too few aligned audio+photo recordings (cal {len(cal)}, test {len(test)})"}
    grid = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    w = max(grid, key=lambda g: (acc(cal, g), -g))
    conflicts = sum(1 for row, truth, pi in test if cls_arr[int(np.argmax(P_audio[row]))] != cls_arr[int(np.argmax(pi))]
                    and P_audio[row].max() > 0.5 and pi.max() > 0.5)
    rows = [
        {"condition": "Audio only", "accuracy": r4(acc(test, w, drop_image=True)), "n": len(test)},
        {"condition": "Photo only", "accuracy": r4(acc(test, 1.0, drop_audio=True)), "n": len(test),
         "note": "BioCLIP 2 zero-shot over the library species; some iNaturalist 'photos' are habitat shots or spectrogram screenshots."},
        {"condition": "Audio + photo (fused)", "accuracy": r4(acc(test, w)), "n": len(test),
         "note": f"Log-linear pooling, photo weight {w} chosen on {len(cal)} calibration recordings."},
    ]
    # open-vocabulary support for unfamiliar calls: does the photo name the held-out species?
    res = json.loads((WORK / "image_results.json").read_text())
    hits1 = hits5 = n_u = 0
    for r in prim[(prim.role == "test") & (prim.truth == "unknown_bio")].itertuples():
        for p in photos_by_obs.get(r.obs_id, [])[:1]:
            rt = res.get(p, {}).get("regional_top")
            if not rt:
                continue
            n_u += 1
            names = [x["species"] for x in rt]
            hits1 += names[0] == r.truth_label
            hits5 += r.truth_label in names
    return {"status": "measured", "rows": rows, "photo_weight": w, "n_cal": len(cal), "conflicts_test": conflicts,
            "unknown_photo_suggestion": {"n": n_u, "top1": r4(hits1 / n_u) if n_u else None, "top5": r4(hits5 / n_u) if n_u else None}}


def camera_traps() -> dict:
    p = WORK / "image_results.json"
    if not p.exists():
        return {"status": "not_measured", "reason": "image pipeline not run"}
    res = {k: v for k, v in json.loads(p.read_text()).items() if v.get("kind") == "camera_trap" and v.get("status") == "ok"}
    if not res:
        return {"status": "not_measured", "reason": "no camera-trap results"}
    man = pd.read_csv(ROOT / "data/manifests/sample_manifest.csv").drop_duplicates("media_id").set_index("media_id")
    seqs = sorted({man.loc[k, "event_id"] for k in res})
    perm = RNG.permutation(len(seqs))
    cal_seq = {seqs[i] for i in perm[: len(seqs) // 2]}
    items = []
    for k, v in res.items():
        ann = str(v["annotation"])
        items.append({"id": k, "cal": man.loc[k, "event_id"] in cal_seq, "ann": ann,
                      "is_empty": ann in ("empty",), "is_named": not any(a in ("empty", "blurred") or a.startswith("unidentified") for a in ann.split("|")),
                      "is_unident": any(a.startswith("unidentified") for a in ann.split("|")), "is_blurred": ann == "blurred",
                      "md": v["md_animal_conf"], "top": (v.get("species_top") or [{}])[0],
                      "labels": set(ann.split("|"))})
    df = pd.DataFrame(items)
    # fit on calibration sequences: detection threshold (balanced accuracy empty vs animal) and naming threshold
    c = df[df.cal & (df.is_empty | df.is_named)]
    t_det = max(np.linspace(0.05, 0.9, 18), key=lambda th: 0.5 * ((c[c.is_empty].md < th).mean() + (c[c.is_named].md >= th).mean()))
    cn = df[df.cal & df.is_named & (df.md >= t_det)]
    def name_ok(d):
        return np.array([x.get("label") in l for x, l in zip(d.top, d.labels)])
    t_name = max(np.linspace(0.2, 0.9, 15), key=lambda th: ((name_ok(cn) & (cn.top.map(lambda x: x.get("p", 0)) >= th)).sum()
                                                             - (~name_ok(cn) & (cn.top.map(lambda x: x.get("p", 0)) >= th)).sum()))
    te = df[~df.cal]
    det = te.md >= t_det
    named_te = te[te.is_named & det]
    pn = named_te.top.map(lambda x: x.get("p", 0)).values
    ok = name_ok(named_te)
    un_te = te[te.is_unident & det]
    rows = [
        {"metric": "Empty frames recognised as empty", "value": r4((te[te.is_empty].md < t_det).mean()), "n": int(te.is_empty.sum())},
        {"metric": "Annotated animals detected", "value": r4((te[te.is_named | te.is_unident].md >= t_det).mean()), "n": int((te.is_named | te.is_unident).sum())},
        {"metric": "Species top-1 accuracy (detected, annotated species)", "value": r4(ok.mean()) if len(ok) else None, "n": int(len(ok))},
        {"metric": "Precision when Canopy commits a species name", "value": r4(ok[pn >= t_name].mean()) if (pn >= t_name).any() else None,
         "n": int((pn >= t_name).sum())},
        {"metric": "'Unidentified' animals left unnamed (abstained)", "value": r4((un_te.top.map(lambda x: x.get('p', 0)) < t_name).mean()) if len(un_te) else None,
         "n": int(len(un_te))},
    ]
    return {"status": "measured", "rows": rows, "t_detection": r4(t_det), "t_name": r4(t_name), "n_images": int(len(df)),
            "n_sequences": len(seqs), "note": "Thresholds fitted on half of the camera sequences, scored on the other half. Separate study (Vietnam/Laos); never paired with the Indian audio."}


# ----------------------------------------------------------------------------- robustness (derived test set)
def robustness(ev: pd.DataFrame, classes: list[str], n_per: int = 110) -> dict:
    from .ingest import decode_audio
    from .process_audio import analyse
    from .scorer import event_rows, load_scorer

    sc = load_scorer()
    man = pd.read_csv(ROOT / "data/manifests/sample_manifest.csv").drop_duplicates("media_id").set_index("media_id")
    esc = pd.read_csv(ROOT / "data/raw/esc50/selected.csv")
    rain = esc[(esc.category == "rain") & (esc.fold == 5)].filename.tolist()
    if not rain:
        return {"status": "not_measured", "reason": "no ESC-50 rain clips in the test fold"}
    noise32 = [decode_audio(ROOT / "data/raw/esc50/audio" / f, 32000, max_seconds=5) for f in rain]
    noise16 = [decode_audio(ROOT / "data/raw/esc50/audio" / f, 16000, max_seconds=5) for f in rain]
    t = ev[(ev.role == "test") & (ev.primary == 1)]
    pick = []
    for truth in ("known", "unknown_bio"):
        s = t[t.truth == truth]
        pick.append(s.sample(min(n_per, len(s)), random_state=7))
    t = pd.concat(pick)
    split = json.loads((ROOT / "data/manifests/split.json").read_text())["media"]
    results = {c: [] for c in ["clean (15 s)"] + [f"rain {s} dB SNR" for s in SNRS]}
    t0 = time.time()
    for n, r in enumerate(t.itertuples()):
        path = ROOT / man.loc[r.media_id, "path"]
        y32 = decode_audio(path, 32000, max_seconds=15)
        y16 = decode_audio(path, 16000, max_seconds=15)
        k = n % len(noise32)
        for cond in results:
            if cond.startswith("clean"):
                a32, a16 = y32, y16
            else:
                snr = float(cond.split()[1])
                def mix(y, nz):
                    reps = int(np.ceil(len(y) / len(nz)))
                    nz = np.tile(nz, reps)[: len(y)]
                    ps, pn = np.mean(y ** 2) + 1e-12, np.mean(nz ** 2) + 1e-12
                    return (y + nz * np.sqrt(ps / (pn * 10 ** (snr / 10)))).astype(np.float32)
                a32, a16 = mix(y32, noise32[k]), mix(y16, noise16[k])
            rec, arr = analyse(a32, a16)
            rows, eb, es, _ = event_rows(r.media_id, rec, arr["emb_bn"], arr["emb_ssl"], split.get(r.media_id, {}), sc.exclude_idx, sc.nonbio)
            evd = pd.DataFrame(rows)
            res = sc.score(evd, np.stack(eb), np.stack(es))
            j = int(evd.assign(o=0).sort_values(["n_windows", "snr_db"], ascending=[False, False]).index[0])
            results[cond].append({"truth": r.truth, "label": r.truth_label, "outcome": res["outcome"][j], "pred": res["species_pred"][j]})
        if n % 20 == 0:
            print(f"robustness {n + 1}/{len(t)} {time.time() - t0:.0f}s", flush=True)
    rows = []
    for cond, lst in results.items():
        d = pd.DataFrame(lst)
        k_ = d[d.truth == "known"]
        u_ = d[d.truth == "unknown_bio"]
        rows.append({"condition": cond,
                     "known_macro_f1": r4(f1_score(k_.label, np.where(k_.outcome == "known", k_.pred, "__x__"), average="macro", labels=sorted(set(k_.label)), zero_division=0)),
                     "abstain": r4((d.outcome == "ambiguous").mean()), "noise_like": r4((d.outcome == "noise").mean()),
                     "false_known_unknowns": r4((u_.outcome == "known").mean()), "n": int(len(d))})
    return {"status": "measured", "rows": rows,
            "note": (f"Derived test set: {len(t)} test recordings ({(t.truth == 'known').sum()} library species, "
                     f"{(t.truth == 'unknown_bio').sum()} outside-library), first 15 s, mixed with ESC-50 fold-5 rain at fixed SNR. "
                     "The full pipeline (segmentation, models, frozen decision rule) runs on each noisy copy.")}


# ----------------------------------------------------------------------------- latency
def latency(build_meta: dict) -> dict:
    ps = []
    for p in list((WORK / "audio").glob("*.json"))[:4000]:
        try:
            ps.append(json.loads(p.read_text()).get("processing_s"))
        except Exception:
            pass
    ps = [x for x in ps if x]
    out = {"host": "4 CPU cores, no GPU (this run)",
           "audio processing per recording (median, s)": r4(np.median(ps)) if ps else "n/m",
           "audio processing per recording (p90, s)": r4(np.percentile(ps, 90)) if ps else "n/m",
           "study build (s)": build_meta.get("build_seconds", "n/m")}
    try:
        from fastapi.testclient import TestClient

        from .api import app
        c = TestClient(app)
        c.get("/api/queue?limit=50")
        q = []
        for _ in range(5):
            a = time.time()
            items = c.get("/api/queue?limit=50").json()["items"]
            q.append(time.time() - a)
        o = []
        for it in items[:10]:
            a = time.time()
            c.get(f"/api/observation/{it['media_id']}")
            o.append(time.time() - a)
        out["queue API, 50 items (median ms)"] = round(1000 * float(np.median(q)), 1)
        out["observation API (median ms)"] = round(1000 * float(np.median(o)), 1)
    except Exception as e:  # report, don't invent
        out["API latency"] = f"not measured ({type(e).__name__})"
    return out


# ----------------------------------------------------------------------------- failure, negative result
def failure_case(ev: pd.DataFrame, common: dict, tax: pd.DataFrame) -> dict | None:
    t = ev[(ev.role == "test") & (ev.primary == 1) & (ev.truth == "unknown_bio") & (ev.outcome == "known")]
    if not len(t):
        return None
    r = t.sort_values("p_correct", ascending=False).iloc[0]
    genus = {s: g for s, g in zip(tax.species, tax.genus)}
    fam = {s: f for s, f in zip(tax.species, tax.family)}
    rel = ("the same genus" if genus.get(r.truth_label) == genus.get(r.species_pred) else
           "the same family" if fam.get(r.truth_label) == fam.get(r.species_pred) else "a different family")
    tn = common.get(r.truth_label, r.truth_label)
    pn = common.get(r.species_pred, r.species_pred)
    return {"media_id": r.media_id, "event_id": r.event_id,
            "title": f"A held-out {tn} was confidently called {pn}",
            "description": (f"{tn} ({r.truth_label}) was never in the reference library. Canopy called this test recording "
                            f"{pn} ({r.species_pred}), from {rel}, with calibrated P(label correct) {r.p_correct:.2f} and cosine similarity "
                            f"{r.sim_top_bn:.2f} to its nearest reference — closer than {100 * (1 - r.novelty_pct):.0f} % of library clips are to their own neighbours. "
                            + (("Novelty against a reference library cannot separate a species from a close relative that sounds alike; only an expert "
                                "listen or a reference recording of the missing species resolves it. ") if rel != "a different family" else
                               (f"The two are not close relatives. The source label names one observed species for the whole recording, and this "
                                f"recording has {int(r.n_events_in_rec)} detected events, so the call Canopy matched may be another bird in the same "
                                "recording; the label alone cannot tell, and only a listen resolves it. The evaluation counts it as an error either way. "))
                            + "This case was chosen by rule (the most confident wrong 'known' call on held-out species), not picked by hand. "
                            "It is why 'known' is phrased as 'closest library match', and why uncertain or low-SNR cases abstain.")}


def error_anatomy(ev: pd.DataFrame, tax: pd.DataFrame) -> dict:
    """How held-out species that were wrongly given a library name relate to that name (taxonomy only)."""
    t = ev[(ev.role == "test") & (ev.primary == 1) & (ev.truth == "unknown_bio") & (ev.outcome == "known")]
    genus = dict(zip(tax.species, tax.genus))
    fam = dict(zip(tax.species, tax.family))
    out = {"n": int(len(t)), "same_genus": 0, "same_family": 0, "different_family": 0, "unknown_taxonomy": 0,
           "different_family_multi_event": 0}
    for a, b, n in zip(t.truth_label, t.species_pred, t.n_events_in_rec):
        if genus.get(a) and genus.get(a) == genus.get(b):
            out["same_genus"] += 1
        elif fam.get(a) and fam.get(a) == fam.get(b):
            out["same_family"] += 1
        elif not fam.get(a) or not fam.get(b):
            out["unknown_taxonomy"] += 1
        else:
            out["different_family"] += 1
            out["different_family_multi_event"] += int(n > 1)
    return out


def conclusion_text(val: dict, an: dict) -> str:
    kf, au = val["known_macro_f1"], val["unknown_auroc"]
    close = an["same_genus"] + an["same_family"]
    return (
        f"On recordings from recordists and species it never saw during fitting, {val['committed_accuracy']['canopy']:.0%} of the decisions Canopy commits to are right "
        f"(closed-set classifier {val['committed_accuracy']['closed']:.0%}, confidence threshold {val['committed_accuracy']['msp']:.0%}), unknown species wrongly named as "
        f"library species fall from {val['false_known_rate']['closed']:.2f} to {val['false_known_rate']['canopy']:.2f}, {val['noise_rejection']['canopy']:.0%} of environmental "
        f"noise stays out of the results, and the confidence shown is calibrated (ECE {val['ece']['canopy']:.2f} against {val['ece']['msp']:.2f}). "
        f"The price is known-species recall: macro F1 is {kf['canopy']:.2f} against {kf['closed']:.2f} for the closed set, because "
        "recordings of library species from new recordists are sometimes flagged unfamiliar or left undecided rather than named. "
        f"Novelty against an explicit reference library separates unknown species with AUROC {au['canopy']:.2f}, "
        f"{'a small margin over' if 0 < au['canopy'] - au['msp'] < 0.03 else 'above' if au['canopy'] > au['msp'] else 'not above'} the confidence-threshold baseline ({au['msp']:.2f}); "
        "most of the gain comes from calibration, noise rejection and abstention rather than from ranking unknowns better. "
        f"Of the {an['n']} held-out recordings still given a library name, {close} went to a close relative (same genus or family) and "
        f"{an['different_family']} to another family ({an['different_family_multi_event']} of those recordings contain more than one detected call, "
        "so another bird in the same recording may explain some of them; one label per recording cannot tell). "
        "The research conclusion is that open-set field triage is better served by measuring distance to verifiable references and abstaining "
        "when calibrated confidence is low than by thresholding a classifier's confidence; the false names that remain can only be resolved "
        "by listening and by new reference recordings.")


def criteria_and_reqs(val: dict, fus: dict, rob: dict, clus: dict) -> tuple[list, list]:
    kf, au = val["known_macro_f1"], val["unknown_auroc"]
    crit = [
        {"criterion": "1 · Known-species identification accuracy",
         "evidence": f"Test macro F1 {kf['canopy']:.2f} (abstentions counted as misses), precision of 'known' calls {val['known_precision']['canopy']:.2f}; recordist-disjoint test recordings.",
         "status": "measured"},
        {"criterion": "2 · Unknown / novel species detection",
         "evidence": f"AUROC {au['canopy']:.2f} vs {au['msp']:.2f} (confidence threshold); unknown F1 {val['unknown_f1']['canopy']:.2f}; species-disjoint held-out and rare species.",
         "status": "measured"},
        {"criterion": "3 · Multimodal data integration",
         "evidence": (f"Audio + iNaturalist photo of the same observation fused by log-linear pooling: " +
                      ", ".join(f"{r['condition']} {r2(r['accuracy'])}" for r in fus["rows"]) + f" (n={fus['rows'][0]['n']}). "
                      f"Geomodel plausibility and camera-trap triage reported separately." if fus.get("status") == "measured"
                      else f"Fusion not measured: {fus.get('reason')}"),
         "status": "measured" if fus.get("status") == "measured" else "partial"},
        {"criterion": "4 · Noise resilience and uncertainty handling",
         "evidence": ((" · ".join(f"{r['condition']}: F1 {r2(r['known_macro_f1'])}, abstain {r2(r['abstain'])}" for r in rob["rows"]) + ". ")
                      if rob.get("status") == "measured" else "Noise mixing not run in this evaluation. ")
                     + f"Noise rejection {val['noise_rejection']['canopy']:.2f}; ECE of shown confidence {val['ece']['canopy']:.2f}.",
         "status": "measured" if rob.get("status") == "measured" else "partial"},
        {"criterion": "5 · Clustering quality for unknown patterns",
         "evidence": "; ".join(f"{r['space']}: ARI {r2(r['ari'])}, stability {r2(r['stability_ari'])}" for r in clus.get("rows", []) if r.get('stability_ari') is not None),
         "status": "measured" if clus.get("status") == "measured" else "partial"},
        {"criterion": "6 · Explainability and ecological interpretability",
         "evidence": "Every decision lists measured evidence for and against, the nearest playable reference recordings, geomodel plausibility, quality flags and the priority's additive contributions; reviewers can challenge a cluster and see the recomputed result.",
         "status": "implemented"},
        {"criterion": "7 · Overall functionality and innovation",
         "evidence": "Import with audit → processing → frozen four-outcome decision → ranked queue → inspector with listening cursor → discovery atlas with reversible challenges → this validation, all on real public data.",
         "status": "implemented"},
    ]
    reqs = [
        {"id": "A", "requirement": "Preprocessing & integration", "implementation": "Signature/size/decode audit, SHA-256 and perceptual-hash duplicates, IST time normalisation, taxonomy roll-up, coarse locations, one manifest for audio, photos and camera traps.",
         "evidence": "data/manifests/sample_manifest.csv · /api/audit"},
        {"id": "B", "requirement": "Acoustic & visual recognition", "implementation": "BirdNET+ V3.0 windows → events split on caller change; SNR/flatness/clipping per event; BioCLIP 2 on photos; MegaDetector v6 + BioCLIP 2 on camera traps with blur/empty triage.",
         "evidence": "Table above · camera-trap results"},
        {"id": "C", "requirement": "Multimodal fusion", "implementation": "Audio + same-observation photo pooled; disagreement flagged as a conflict; geomodel used as plausibility evidence only; missing modalities degrade to the remaining evidence.",
         "evidence": "Missing-modality table"},
        {"id": "D", "requirement": "Self-supervised learning & discovery", "implementation": "Audio-MAE (self-supervised) features and a contrastive head adapted to this study without labels; HDBSCAN on unfamiliar events in the space chosen on calibration among the three; background-window control; recordist and repeat diagnostics.",
         "evidence": "Clustering table · negative result"},
        {"id": "E", "requirement": "Open-set recognition", "implementation": "Known / unfamiliar / noise / ambiguous, abstaining when calibrated confidence is low; held-out species never in library, head scores for them masked.",
         "evidence": "Unknown AUROC, false-known rate, coverage"},
        {"id": "F", "requirement": "Ecological intelligence & explainability", "implementation": "Geomodel plausibility and expected species outside the library; transparent priority; challenge-and-recompute; exports with 0.25° locations.",
         "evidence": "Inspector · Atlas · ranking precision"},
    ]
    return crit, reqs


NICE = {"birdnet_emb": "BirdNET embedding", "ssl_emb": "Audio-MAE embedding", "concat": "both embeddings concatenated",
        "birdnet_head_library": "BirdNET head, library species only", "knn_birdnet": "k-NN distance, BirdNET space",
        "knn_ssl": "k-NN distance, Audio-MAE space", "knn_mean": "k-NN distance, mean of both spaces",
        "msp": "classifier confidence (baseline)", "ssl_audiomae": "Audio-MAE (self-supervised)",
        "birdnet_embedding": "BirdNET embedding", "ssl_adapted": "self-supervised adapted head"}


def ablations(bm: dict, th: dict) -> list[dict]:
    n = lambda k: NICE.get(k, k)  # noqa: E731
    abl = [{"name": f"Recogniser: {n(k)}", "value": v, "note": "calibration macro F1"} for k, v in bm.get("recogniser_cal_macro_f1", {}).items()]
    abl += [{"name": f"Novelty score: {n(k)}", "value": v,
             "note": "calibration AUROC, known vs held-out" + ("; baseline only, never eligible: Canopy's novelty must point to a playable reference recording" if k == "msp" else "")}
            for k, v in bm.get("novelty_cal_auroc", {}).items()]
    for k, v in bm.get("discovery", {}).get("cal_scores", {}).items():
        abl.append({"name": f"Discovery space: {n(k)}", "value": v["ari"], "note": f"calibration ARI vs held-out labels (NMI {v['nmi']:.2f})"})
    ba = bm.get("bio_cal_auroc")
    if ba:
        abl.append({"name": "Biological evidence with self-supervised features", "value": ba["with_ssl"], "note": f"calibration AUROC; without them {ba['without_ssl']:.3f}"})
    abl.append({"name": "Grey-zone width (novelty percentile)", "value": round(th["t_novelty_percentile"] - th["t_known_below_novelty"], 3),
                "note": "fitted on calibration; 0 means no grey zone was worth its coverage cost"})
    return abl


def r2(x) -> str:
    return "n/m" if x is None else f"{x:.2f}"


def negative_result(build_meta: dict, clus: dict, Xbn, Xssl, ev) -> str:
    lib = ev[(ev.role == "library") & (ev.truth == "known") & (ev.primary == 1)]
    q = ev[(ev.role == "cal") & (ev.truth == "known") & (ev.primary == 1)]
    def nn_acc(X):
        S = X[q.row.values] @ X[lib.row.values].T
        return float((lib.truth_label.values[S.argmax(1)] == q.truth_label.values).mean())
    a_bn, a_ssl = nn_acc(Xbn), nn_acc(Xssl)
    au = build_meta.get("novelty_cal_auroc", {})
    ari = {r["space"]: r["ari"] for r in clus.get("rows", [])}
    ari_ssl = next((v for k, v in ari.items() if k.startswith("Audio-MAE") and k.endswith("recordings")), None)
    ari_bn = next((v for k, v in ari.items() if k.startswith("BirdNET") and k.endswith("recordings")), None)
    by = {r["space"]: r for r in clus.get("rows", [])}
    rs = next((v for k, v in by.items() if k.startswith("Audio-MAE") and k.endswith("recordings")), {})
    rb = next((v for k, v in by.items() if k.startswith("BirdNET") and k.endswith("recordings")), {})
    nmi_ssl, nmi_bn, rec_ssl, rec_bn = rs.get("nmi"), rb.get("nmi"), rs.get("nmi_recordist"), rb.get("nmi_recordist")
    ba = build_meta.get("bio_cal_auroc", {})
    if ba:
        d = ba["with_ssl"] - ba["without_ssl"]
        bio_txt = (f"In the biological-vs-noise evidence model the self-supervised features {'add' if d > 0.002 else 'do not add'} measurable signal "
                   f"(calibration AUROC {ba['with_ssl']:.3f} with, {ba['without_ssl']:.3f} without).")
    else:
        bio_txt = ""
    cs = build_meta.get("discovery", {}).get("cal_scores", {})
    ada_test = next((v for k, v in ari.items() if k.startswith("Self-supervised adapted") and k.endswith("recordings")), None)
    if "ssl_adapted" in cs:
        a, m_, b = cs["ssl_adapted"]["ari"], cs.get("ssl_audiomae", {}).get("ari"), cs.get("birdnet_embedding", {}).get("ari")
        chosen = build_meta.get("discovery", {}).get("space_choice")
        ada_txt = (f" Adapting to this soundscape without labels helped only partly: a contrastive head trained on the study's own unlabelled windows "
                   f"(library and calibration recordings) raised calibration ARI from {m_:.2f} (raw Audio-MAE) to {a:.2f}, "
                   f"{'but stayed below' if (b or 0) > a else 'and overtook'} the BirdNET embedding ({b:.2f}), so it was "
                   f"{'not ' if chosen != 'ssl_adapted' else ''}selected"
                   + (f"; on held-out test recordings its ARI was {r2(ada_test)}." if ada_test is not None else "."))
    else:
        ada_txt = ""
    return (f"A frozen general-purpose self-supervised audio encoder did not transfer to fine-grained species. Audio-MAE (pre-trained without labels "
            f"on AudioSet) reached 1-NN species accuracy {a_ssl:.2f} versus {a_bn:.2f} for the BirdNET embedding (calibration recordings against the library), "
            f"unknown-species AUROC {au.get('knn_ssl', float('nan')):.2f} versus {au.get('knn_birdnet', float('nan')):.2f}, "
            f"and clustering ARI {r2(ari_ssl)} versus {r2(ari_bn)} on held-out species. "
            f"On held-out recordings its clusters follow species {'less' if (nmi_ssl or 0) < (nmi_bn or 0) else 'no less'} (NMI {r2(nmi_ssl)} vs {r2(nmi_bn)}) "
            f"and recordists {'more' if (rec_ssl or 0) > (rec_bn or 0) else 'no more'} (recordist NMI {r2(rec_ssl)} vs {r2(rec_bn)}). Canopy therefore chooses the discovery space by measured agreement on the calibration split "
            f"rather than assuming self-supervision helps." + ada_txt + " " + bio_txt)


# ----------------------------------------------------------------------------- run
def run(fast: bool = False) -> dict:
    from .store import Store

    t_start = time.time()
    s = Store()
    ev = s.ev[s.ev.role != "import"].copy()
    classes = s.build["classes"]
    pr = np.load(WORK / "study_probs.npz", allow_pickle=False)
    split = json.loads((ROOT / "data/manifests/split.json").read_text())
    methods, table, rec = recognition(ev, classes)
    clus = clustering(ev, s.Xbn, s.Xssl, s.discovery_space, s.Xada)
    rank = ranking(ev)
    fus = fusion(ev, classes, pr["classes"], pr["P"], s.media)
    cams = camera_traps()
    rob = {"status": "not_measured", "reason": "skipped with --fast"} if fast else robustness(ev, classes)
    neg = negative_result(s.build, clus, s.Xbn, s.Xssl, ev)
    fc = failure_case(ev, s.common, s.tax)
    val = {r["key"]: r["values"] for r in table}

    anatomy = error_anatomy(ev, s.tax)
    conclusion = conclusion_text(val, anatomy)

    crit, reqs = criteria_and_reqs(val, fus, rob, clus)
    counts = split["summary"]["media_by_role_truth"]
    prov = [
        {"dataset": "iNaturalist research-grade sound observations (Kerala, Karnataka, Tamil Nadu, Goa)", "licence": "CC0 / CC BY / CC BY-NC / CC BY-SA / CC BY-NC-SA, per file", "url": "https://www.inaturalist.org",
         "counts": f"{int((s.media.dataset == 'inat_south_india').sum())} media · {split['summary']['library_species']} library species"},
        {"dataset": "ESC-50 (Piczak 2015)", "licence": "CC BY-NC 3.0", "url": "https://github.com/karolpiczak/ESC-50", "counts": f"{int((s.media.dataset == 'esc50').sum())} clips"},
        {"dataset": "SWG Camera Traps (LILA BC)", "licence": "CDLA-Permissive 1.0", "url": "https://lila.science/datasets/swg-camera-traps",
         "counts": f"{int((s.media.dataset == 'lila_swg_camera_traps').sum())} images"},
    ]
    bm = s.build
    abl = ablations(bm, s.thresholds)

    out = {
        "status": "measured", "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": "cd backend && python -m canopy.build && python -m canopy.evaluate",
        "headline": rec["headline"], "methods": methods, "table": table,
        "split": {"summary": {"media_by_role_truth": counts,
                              "species": {"library": split["summary"]["library_species"], "held_out": split["summary"]["heldout_species"], "rare": split["summary"]["rare_species"]}},
                  "rules": ["Library species: ≥ 8 observations from ≥ 3 recordists; 20 % of eligible species held out entirely as unknowns.",
                            "Held-out and rare species split species-disjointly between calibration and test.",
                            "Library-species recordings split by recordist: 60 % library, 20 % calibration, 20 % test.",
                            "ESC-50 folds 1–3 library, 4 calibration, 5 test.",
                            "All thresholds, weights and model choices fitted on library + calibration; test scored once by this file.",
                            "Seed 20261219; split frozen in data/manifests/split.json."]},
        "confusion_test": rec["confusion"],
        "noise_resilience": rob, "missing_modality": fus, "camera_traps": cams, "clustering": clus, "ranking": rank,
        "latency": latency(bm), "failure_case": fc, "negative_result": neg, "conclusion": conclusion, "error_anatomy": anatomy,
        "criteria": crit, "requirements": reqs, "provenance": prov, "ablations": abl,
        "evaluate_seconds": round(time.time() - t_start, 1),
    }
    (WORK / "validation.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps({k: out[k] for k in ("headline", "conclusion")}, indent=1, default=str))
    return out


def refresh_text() -> None:
    """Re-render the negative-result paragraph from the stored measurements (no metric is recomputed)."""
    from .store import Store

    s = Store()
    path = WORK / "validation.json"
    v = json.loads(path.read_text())
    ev = s.ev[s.ev.role != "import"].copy()
    v["negative_result"] = negative_result(s.build, v["clustering"], s.Xbn, s.Xssl, ev)
    v["failure_case"] = failure_case(ev, s.common, s.tax)
    v["error_anatomy"] = error_anatomy(ev, s.tax)
    v["ablations"] = ablations(s.build, s.thresholds)
    val = {r["key"]: r["values"] for r in v["table"]}
    v["conclusion"] = conclusion_text(val, v["error_anatomy"])
    v["criteria"], v["requirements"] = criteria_and_reqs(val, v["missing_modality"], v["noise_resilience"], v["clustering"])
    path.write_text(json.dumps(v, indent=1, default=str))
    print(v["negative_result"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--refresh-text", action="store_true")
    a = ap.parse_args()
    refresh_text() if a.refresh_text else run(a.fast)
