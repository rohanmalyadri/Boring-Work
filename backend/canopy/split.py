"""Frozen evaluation split. Written once to data/manifests/split.json and committed.

Rules (deterministic, seed 20261219, decided before any model tuning):
  * Labels: iNaturalist community taxon rolled up to species (subspecies -> species).
    Non-animal labels are excluded with a logged reason.
  * Eligible library species: >= 8 observations from >= 3 independent recordists.
  * Simulated unknowns: 20 % of eligible species are held out entirely (never in the library),
    split species-disjointly into calibration-unknowns and test-unknowns.
  * Rare species (not eligible) are outside the library; species-disjoint cal/test assignment.
  * Known-species recordings are split by RECORDIST (all recordings of a person stay together),
    greedy towards 60 / 20 / 20 % (library / calibration / test). A known species left with no
    library recording is demoted to the rare pool (logged).
  * ESC-50: noise folds 1-3 -> library (noise references), fold 4 -> calibration, fold 5 -> test;
    biological out-of-library classes: fold 4 -> calibration, fold 5 -> test.
  * Photos follow their observation. Camera traps are a separate study (split by camera location).
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "data" / "manifests" / "split.json"
SEED = 20261219
MIN_OBS, MIN_REC, HOLDOUT_FRAC = 8, 3, 0.20


def build_split(force: bool = False) -> dict:
    if SPLIT.exists() and not force:
        return json.loads(SPLIT.read_text())
    rng = random.Random(SEED)
    m = pd.read_csv(ROOT / "data/manifests/sample_manifest.csv")
    tax = pd.read_csv(ROOT / "data/manifests/taxonomy.csv").set_index("taxon_id")
    log: list[str] = []

    inat = m[m.dataset == "inat_south_india"].copy()
    inat["species"] = inat.taxon_id.map(lambda t: tax.species.get(int(t)) if pd.notna(t) else None)
    inat["cls"] = inat.taxon_id.map(lambda t: tax["class"].get(int(t)) if pd.notna(t) else None)
    animal = {"Aves", "Amphibia", "Mammalia", "Insecta", "Reptilia"}
    bad = inat[~inat.cls.isin(animal)]
    for r in bad.itertuples():
        log.append(f"excluded {r.media_id}: non-animal label {r.taxon_name}")
    inat = inat[inat.cls.isin(animal)]
    aud = inat[inat.modality == "audio"]
    per = aud.drop_duplicates("event_id").groupby("species").agg(obs=("event_id", "nunique"), rec=("recordist", "nunique"))
    eligible = sorted(per[(per.obs >= MIN_OBS) & (per.rec >= MIN_REC)].index)
    rare = sorted(set(per.index) - set(eligible))
    el = eligible[:]
    rng.shuffle(el)
    n_hold = round(len(el) * HOLDOUT_FRAC)
    held = sorted(el[:n_hold])
    known = sorted(el[n_hold:])
    held_sh = held[:]
    rng.shuffle(held_sh)
    held_cal, held_test = sorted(held_sh[::2]), sorted(held_sh[1::2])
    rare_sh = rare[:]
    rng.shuffle(rare_sh)
    rare_cal, rare_test = sorted(rare_sh[::2]), sorted(rare_sh[1::2])

    # recordist-grouped split for known species
    kn = aud[aud.species.isin(known)]
    counts = kn.groupby("recordist").size().sort_values(ascending=False)
    targets = {"library": 0.6, "cal": 0.2, "test": 0.2}
    total = counts.sum()
    load = {k: 0 for k in targets}
    rec_role: dict[str, str] = {}
    items = list(counts.items())
    # deterministic jitter among equal counts
    items.sort(key=lambda kv: (-kv[1], rng.random()))
    for rec, c in items:
        deficit = {k: targets[k] * total - load[k] for k in targets}
        role = max(deficit, key=deficit.get)
        rec_role[rec] = role
        load[role] += c
    lib_species = set(kn[kn.recordist.map(rec_role) == "library"].species)
    demoted = sorted(set(known) - lib_species)
    for s in demoted:
        log.append(f"demoted {s}: no library-split recording after recordist grouping")
    known = sorted(set(known) - set(demoted))
    # demoted species go to the rare pool, alternating cal/test
    for i, s in enumerate(demoted):
        (rare_cal if i % 2 == 0 else rare_test).append(s)

    roles: dict[str, dict] = {}
    for r in inat.itertuples():
        sp = r.species
        if sp in known:
            role, truth = rec_role.get(r.recordist, "test"), "known"
        elif sp in held_cal or sp in rare_cal:
            role, truth = "cal", "unknown_bio"
        elif sp in held_test or sp in rare_test:
            role, truth = "test", "unknown_bio"
        else:
            role, truth = "unused", "excluded"
        roles[r.media_id] = {"role": role, "truth": truth, "label": sp, "event_id": r.event_id,
                             "recordist": r.recordist, "modality": r.modality,
                             "pool": ("heldout" if sp in held else "rare" if (sp in rare or sp in demoted) else "library")}
    esc = m[m.dataset == "esc50"]
    for r in esc.itertuples():
        fold = int(str(r.notes).split()[-1])
        noise = r.label_kind == "environmental_noise"
        if noise:
            role = "library" if fold <= 3 else ("cal" if fold == 4 else "test")
        else:
            role = "unused" if fold <= 3 else ("cal" if fold == 4 else "test")
        roles[r.media_id] = {"role": role, "truth": "noise" if noise else "unknown_bio", "label": r.label,
                             "event_id": r.event_id, "recordist": r.recordist, "modality": "audio",
                             "pool": "esc50"}
    out = {
        "seed": SEED,
        "rules": __doc__,
        "library_species": known,
        "heldout_cal_species": held_cal, "heldout_test_species": held_test,
        "rare_cal_species": sorted(rare_cal), "rare_test_species": sorted(rare_test),
        "recordist_roles": rec_role,
        "media": roles,
        "log": log,
        "summary": {
            "library_species": len(known), "heldout_species": len(held), "rare_species": len(rare) + len(demoted),
            "media_by_role_truth": {f"{k[0]}/{k[1]}": v for k, v in Counter((x["role"], x["truth"]) for x in roles.values() if x["modality"] == "audio").items()},
        },
    }
    SPLIT.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    s = build_split(force=True)
    print(json.dumps(s["summary"], indent=1))
    print("log lines:", len(s["log"]))
