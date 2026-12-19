"""'Challenge this finding': recompute a discovery cluster and its priority from the evidence that
remains after the reviewer removes part of it. The stored study is never modified.

Supported challenges (only those the data supports are offered by the API):
  exclude_recordists : drop every event recorded by these recordists
  collapse_repeats   : keep one event per source observation (repeated clips of one event count once)
  mute_sources       : ignore linked evidence sources in the priority (e.g. "geo", "photo")
The candidate pool is re-clustered with the same procedure as the build (PCA -> HDBSCAN in the
discovery space that build.py selected on the calibration split); the challenged cluster is matched to its best successor by
Jaccard overlap of the surviving members. A change demonstrates sensitivity, not causality.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

from .build import WEIGHTS, l2n, recurrence_score


def recluster(Xssl: np.ndarray, idx: np.ndarray) -> np.ndarray:
    if len(idx) < 5:
        return np.full(len(idx), -1)
    Z = PCA(n_components=min(24, len(idx) - 1), random_state=0).fit_transform(Xssl[idx])
    return HDBSCAN(min_cluster_size=4, min_samples=2, metric="euclidean").fit_predict(l2n(Z))


def cluster_priority(ev, members: np.ndarray, rec_of: dict, mute: set[str], cohesion: float | None = None) -> dict:
    sub = ev.loc[members]
    n_rec = len({rec_of.get(m) for m in sub.media_id})
    parts = {
        "biological_evidence": WEIGHTS["biological_evidence"] * float(sub.p_bio.mean()),
        "novelty": WEIGHTS["novelty"] * float(sub.novelty_pct.mean()),
        "independent_recurrence": WEIGHTS["independent_recurrence"] * recurrence_score(n_rec),
        "quality": WEIGHTS["quality"] * float(np.clip((sub.snr_db.mean() - 3) / 27.0, 0, 1)),
        "corroboration": 0.0 if "geo" in mute else WEIGHTS["corroboration"] * 0.5 * float(sub.geo_plausibility.notna().mean()),
    }
    shares = sub.media_id.map(rec_of).value_counts(normalize=True)
    dom = float(shares.iloc[0]) if len(shares) else 1.0
    parts["artefact_penalty"] = -0.10 if (dom > 0.8 and len(sub) >= 3) else 0.0
    return {"priority": round(sum(parts.values()), 4), "contrib": {k: round(v, 4) for k, v in parts.items()},
            "n_events": int(len(sub)), "n_recordings": int(sub.media_id.nunique()),
            "n_observations": int(sub.obs_id.nunique()), "n_recordists": int(n_rec),
            "dominant_recordist_share": round(dom, 3)}


def challenge(store, cluster_id: int, exclude_recordists: list[str], collapse_repeats: bool, mute_sources: list[str]) -> dict:
    ev = store.ev
    rec_of = store.media.recordist.to_dict()
    base = store.clusters[cluster_id]
    members0 = np.array(base["members"])
    cand = ev[(ev.role.isin(["cal", "test"])) & (ev.outcome == "unfamiliar")].row.values
    pool = cand.copy()
    removed: dict[str, int] = {}
    if exclude_recordists:
        keep = ~ev.loc[pool].recordist.isin(exclude_recordists).values
        removed["excluded_recordist_events"] = int((~keep).sum())
        pool = pool[keep]
    if collapse_repeats:
        sub = ev.loc[pool]
        # one event per source observation: the one with the highest biological evidence
        first = sub.sort_values("p_bio", ascending=False).drop_duplicates("obs_id").row.values
        removed["collapsed_repeat_events"] = int(len(pool) - len(first))
        pool = np.sort(first)
    mute = set(mute_sources)

    before = cluster_priority(ev, members0, rec_of, set())
    # the cluster as it stands before the challenge: rank among cluster priorities of the build
    all_before = {cid: cluster_priority(ev, np.array(c["members"]), rec_of, set())["priority"]
                  for cid, c in store.clusters.items()}
    rank_before = 1 + sum(p > before["priority"] for p in all_before.values())

    lab = recluster(store.Xdisc, pool)
    survivors = set(members0) & set(pool)
    best, best_j = None, 0.0
    groups = {}
    for c in set(lab) - {-1}:
        mem = set(pool[lab == c])
        groups[c] = mem
        j = len(mem & survivors) / max(len(mem | survivors), 1)
        if j > best_j:
            best, best_j = c, j
    after = None
    rank_after = None
    if best is not None and best_j >= 0.2:
        mem = np.array(sorted(groups[best]))
        after = cluster_priority(ev, mem, rec_of, mute)
        after_all = [cluster_priority(ev, np.array(sorted(g)), rec_of, mute)["priority"] for c, g in groups.items()]
        rank_after = 1 + sum(p > after["priority"] for p in after_all)
        status = "persists"
        if after["n_recordists"] < before["n_recordists"] or after["n_events"] < before["n_events"]:
            status = "persists_weaker" if after["n_recordists"] >= 2 else "persists_single_source"
        after_members = [int(x) for x in mem]
    else:
        status = "dissolves"
        after_members = []
        if survivors:
            after = cluster_priority(ev, np.array(sorted(survivors)), rec_of, mute)
            after["priority"] = round(after["priority"] * 0.5, 4)  # no longer a recurring group
    changes = []
    if after:
        for k in ("n_events", "n_recordings", "n_observations", "n_recordists"):
            if after[k] != before[k]:
                changes.append({"what": k, "before": before[k], "after": after[k]})
        for k, v in before["contrib"].items():
            if abs(after["contrib"].get(k, 0) - v) >= 0.005:
                changes.append({"what": f"contribution:{k}", "before": v, "after": after["contrib"].get(k, 0)})
    why = explain_change(status, before, after, removed, mute)
    return {"cluster_id": cluster_id, "status": status, "jaccard_with_original": round(best_j, 3),
            "before": {**before, "rank_among_clusters": rank_before, "n_clusters": len(all_before)},
            "after": ({**after, "rank_among_clusters": rank_after, "n_clusters": len(groups)} if after else None),
            "removed": removed, "changes": changes, "why": why, "after_members": after_members,
            "note": "A change under removal shows the finding's sensitivity to that evidence, not its cause. "
                    "The stored study is unchanged; this result is not saved."}


def explain_change(status, before, after, removed, mute) -> str:
    bits = []
    if removed.get("excluded_recordist_events"):
        bits.append(f"{removed['excluded_recordist_events']} candidate events from the excluded recordist(s) were removed")
    if removed.get("collapsed_repeat_events"):
        bits.append(f"{removed['collapsed_repeat_events']} repeated clips of the same observations were collapsed")
    if "geo" in mute:
        bits.append("geomodel corroboration was muted")
    head = ("; ".join(bits) or "No evidence was removed") + "."
    if status == "dissolves":
        return head + " The remaining members no longer form a group: the pattern depended on the removed evidence."
    if status == "persists_single_source":
        return head + " A group survives but now rests on a single recordist, so independent recurrence is lost."
    if status == "persists_weaker":
        return head + f" The pattern persists with {after['n_recordists']} independent recordists ({after['n_events']} events); priority moved from {before['priority']:.3f} to {after['priority']:.3f}."
    return head + f" The pattern is stable: {after['n_events']} events from {after['n_recordists']} recordists still group together."
