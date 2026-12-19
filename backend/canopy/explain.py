"""Plain-language explanations built only from measured evidence fields of an event."""
from __future__ import annotations

OUTCOME_LABEL = {
    "known": "Known species",
    "unfamiliar": "Potentially unfamiliar biological call",
    "noise": "Environmental noise or false detection",
    "ambiguous": "Ambiguous — insufficient evidence",
}


def fmt(x, n=2):
    return "—" if x is None else f"{x:.{n}f}"


def explain(e: dict, th: dict, cluster: dict | None, common: dict[str, str], nearest: str | None = None) -> dict:
    """nearest: species of the single closest reference recording (kNN), which can differ from the
    classifier's top species. Unfamiliar and ambiguous outcomes cite the nearest reference."""
    sp = e["species_pred"]
    name = common.get(sp) or sp
    near = (common.get(nearest) or nearest) if nearest else name
    nov = e["novelty_pct"]
    pb = e["p_bio"]
    pc = e["p_correct"]
    snr = e["snr_db"]
    flat = e["flatness"]
    geo = e.get("geo_plausibility")
    o = e["outcome"]
    ev_for, ev_against, resolve = [], [], []
    if o == "known":
        headline = f"{name}"
        reason = (f"Matches the library species {name}: calibrated probability {fmt(pc)} that this label is correct, "
                  f"nearest library clip similarity {fmt(e['sim_top_bn'])}.")
        ev_for.append(f"Calibrated P(label correct) = {fmt(pc)} (threshold {fmt(th['t_known_p_correct'])}).")
        ev_for.append(f"Closer to its nearest library clips than {100 * (1 - nov):.0f}% of library clips are to theirs (novelty percentile {fmt(nov)}).")
        if geo is not None and geo >= 0.05:
            ev_for.append(f"BirdNET geomodel expects {name} at this place and week (score {fmt(geo)}).")
        if geo is not None and geo < 0.05:
            ev_against.append(f"BirdNET geomodel rates {name} unlikely at this place and week (score {fmt(geo, 3)}).")
        if e["margin"] < 0.15:
            ev_against.append(f"Second library species is close (classifier margin {fmt(e['margin'])}).")
        if nearest and nearest != sp:
            ev_against.append(f"The single closest reference recording is a different species ({near}).")
        resolve.append("Compare with the nearest reference clip below.")
    elif o == "unfamiliar":
        headline = f"Recurring unfamiliar call · P{cluster['cluster_id']}" if cluster and cluster.get("n_recordists", 1) > 1 else "Unfamiliar call"
        far = ("farther from the library than any library clip is from its own nearest neighbours" if nov >= 0.995
               else f"farther from the library than {100 * nov:.0f}% of library clips are from their nearest neighbours")
        reason = (f"Strong biological evidence ({fmt(pb)}), {far}. This call's closest library recording: {near} "
                  f"(similarity {fmt(e['sim_top_bn'])}).")
        ev_for.append(f"Biological evidence {fmt(pb)} (calibrated against environmental-noise references).")
        ev_for.append(f"Novelty percentile {fmt(nov)} versus library self-distances (threshold {fmt(th['t_novelty_percentile'])}).")
        if cluster:
            ev_for.append(f"Recurs in {cluster['n_recordings']} recordings by {cluster['n_recordists']} independent recordists.")
            if cluster["n_recordists"] <= 1:
                ev_against.append("All recurrences come from one recordist — possibly one device, site or individual.")
            if cluster.get("background_cohesion", 0) > 0.5 * cluster.get("cohesion", 1):
                ev_against.append("Quiet background windows of these recordings are also alike — recording conditions may drive the grouping.")
        else:
            ev_against.append("Singleton: no other recording groups with it yet.")
        if snr < 10:
            ev_against.append(f"Low signal-to-background ratio ({fmt(snr, 1)} dB).")
        resolve.append("A second recording of this call from a different recorder or site.")
        exp = e.get("geo_expected_outside_library") or []
        if exp:
            resolve.append("Compare against references for species expected here but absent from the library: "
                           + ", ".join(common.get(s, s) for s, _ in exp[:3]) + ".")
        resolve.append("A photo or sighting of the caller linked to this recording event.")
    elif o == "noise":
        headline = "Environmental noise"
        reason = (f"Weak biological evidence ({fmt(pb)}); spectral flatness {fmt(flat)}, low-frequency share "
                  f"{fmt(e['low_ratio'])}. Resembles environmental-noise references (rain, wind, engines).")
        ev_for.append(f"Biological evidence {fmt(pb)} is below the calibrated threshold {fmt(th['t_bio'])}.")
        if flat > 0.25:
            ev_for.append(f"Broadband, low-structure spectrum (flatness {fmt(flat)}).")
        if e["nonbio_max"] > 0.1:
            ev_for.append(f"BirdNET non-biological classes respond ({fmt(e['nonbio_max'])}).")
        if e["head_bio_allowed"] > 0.3:
            ev_against.append(f"BirdNET still finds some biological structure ({fmt(e['head_bio_allowed'])}).")
        resolve.append("Listen for a faint call under the noise; a quieter recording would settle it.")
    else:
        headline = "Needs a closer listen"
        reasons = []
        if snr < 3:
            reasons.append(f"the signal barely rises above background ({fmt(snr, 1)} dB)")
        if e["clip_frac"] > 0.05:
            reasons.append("the recording clips")
        if e["t1"] - e["t0"] < 0.25:
            reasons.append("the event is shorter than 0.25 s")
        if th.get("t_known_below_novelty") is not None and th["t_known_below_novelty"] <= nov < th["t_novelty_percentile"]:
            reasons.append(f"it sits between familiar and unfamiliar (novelty percentile {fmt(nov)})")
        if pc < th["t_known_p_correct"] and nov < th["t_novelty_percentile"]:
            reasons.append(f"it is near library references but the label is uncertain (P correct {fmt(pc)})")
        if pb < th["t_bio_strong_for_unfamiliar"] and nov >= th["t_novelty_percentile"]:
            reasons.append(f"it is unlike the library but biological evidence is only moderate ({fmt(pb)})")
        reason = "Canopy abstains: " + ("; ".join(reasons) or "evidence is weak or conflicting") + "."
        ev_for.append(f"This call's closest library recording: {near} (similarity {fmt(e['sim_top_bn'])}); classifier's best library label {name} (P correct {fmt(pc)}).")
        ev_against.append("Evidence does not clear any decision threshold; no label is assigned.")
        resolve.append("Listen to the selection and compare it with the nearest reference.")
        resolve.append("A longer or cleaner recording of the same caller.")
    return {"headline": headline, "outcome_label": OUTCOME_LABEL[o], "reason": reason,
            "evidence_for": ev_for, "evidence_against": ev_against, "resolve": resolve}
