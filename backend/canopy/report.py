"""Render data/work/validation.json as docs/RESULTS.md (numbers are copied, never typed by hand).

    python -m canopy.report
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def f(x, n=2):
    return "n/a" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def run() -> Path:
    v = json.loads((ROOT / "data/work/validation.json").read_text())
    L = [f"# Canopy — measured results", "",
         f"Generated {v['generated_at'][:16].replace('T', ' ')} UTC by `{v['command']}`. Frozen test split; thresholds fitted on calibration only.", ""]
    L += ["## Headline", "", "| Metric | Canopy | Change | n |", "|---|---|---|---|"]
    for h in v["headline"]:
        L.append(f"| {h['label']} | {f(h['value'])} | {('+' if (h['delta'] or 0) > 0 else '')}{f(h['delta'])} {h['delta_label']} | {h['n']} |")
    ms = v["methods"]
    L += ["", "## Baselines versus Canopy (same test recordings)", "", "| Metric | " + " | ".join(m["name"] for m in ms) + " | n |",
          "|---|" + "---|" * (len(ms) + 1)]
    for r in v["table"]:
        L.append(f"| {r['metric']} | " + " | ".join(f(r['values'].get(m['id'])) for m in ms) + f" | {r['n']} |")
    L += [""] + [f"- **{m['name']}** — {m['desc']}" for m in ms]
    nr = v["noise_resilience"]
    L += ["", "## Noise resilience (derived test set)", ""]
    if nr.get("status") == "measured":
        L += ["| Condition | Known F1 | Abstain | Called noise | Unknown → known | n |", "|---|---|---|---|---|---|"]
        L += [f"| {r['condition']} | {f(r['known_macro_f1'])} | {f(r['abstain'])} | {f(r['noise_like'])} | {f(r.get('false_known_unknowns'))} | {r['n']} |" for r in nr["rows"]]
        L += ["", nr.get("note", "")]
    else:
        L.append(f"Not measured: {nr.get('reason')}")
    mm = v["missing_modality"]
    L += ["", "## Sound + photo of the same observation", ""]
    if mm.get("status") == "measured":
        L += ["| Input | Top-1 accuracy | n |", "|---|---|---|"] + [f"| {r['condition']} | {f(r['accuracy'])} | {r['n']} |" for r in mm["rows"]]
        u = mm.get("unknown_photo_suggestion", {})
        L += ["", f"Photo weight {mm['photo_weight']} fitted on {mm['n_cal']} calibration recordings. Confident audio–photo conflicts in test: {mm['conflicts_test']}.",
              f"Open-vocabulary leads for held-out species (BioCLIP 2 over a {''}regional checklist): top-1 {f(u.get('top1'))}, top-5 {f(u.get('top5'))} (n={u.get('n')})."]
    else:
        L.append(f"Not measured: {mm.get('reason')}")
    ct = v.get("camera_traps", {})
    L += ["", "## Camera traps (separate study)", ""]
    if ct.get("status") == "measured":
        L += ["| Metric | Value | n |", "|---|---|---|"] + [f"| {r['metric']} | {f(r['value'])} | {r['n']} |" for r in ct["rows"]] + ["", ct.get("note", "")]
    cl = v["clustering"]
    L += ["", "## Clustering of unfamiliar calls", ""]
    if cl.get("status") == "measured":
        L += ["| Space · unit | ARI | NMI | Purity | Clusters | Clustered | Stability | NMI recordist | n |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['space']} | {f(r['ari'])} | {f(r['nmi'])} | {f(r['purity'])} | {r['n_clusters']} | {f(r['clustered_frac'])} | {f(r['stability_ari'])} | {f(r['nmi_recordist'])} | {r['n']} |" for r in cl["rows"]]
        L += ["", cl.get("note", "")]
    rk = v["ranking"]
    L += ["", "## Ranking: share of top-k that is outside the library", "", "| k | Canopy priority | Lowest confidence |", "|---|---|---|"]
    L += [f"| {r['k']} | {f(r['canopy'])} | {f(r['low_confidence'])} |" for r in rk.get("rows", [])] + ["", rk.get("note", "")]
    L += ["", "## Latency (this host)", ""] + [f"- {k}: {f(x) if isinstance(x, float) else x}" for k, x in v["latency"].items()]
    if v.get("failure_case"):
        L += ["", "## A genuine failure", "", f"**{v['failure_case']['title']}** (`{v['failure_case']['event_id']}`)", "", v["failure_case"]["description"]]
    an = v.get("error_anatomy")
    if an:
        L += ["", f"How the {an['n']} held-out recordings still given a library name relate to that name (taxonomy of the source label):", "",
              "| Relation | Recordings |", "|---|---|",
              f"| Same genus | {an['same_genus']} |", f"| Same family | {an['same_family']} |",
              f"| Different family | {an['different_family']} (of which {an['different_family_multi_event']} contain more than one detected call) |"]
    L += ["", "## Negative result", "", v["negative_result"], "", "## Research conclusion", "", v["conclusion"]]
    L += ["", "## Design choices measured on the calibration split", "", "| Choice | Value | Note |", "|---|---|---|"]
    L += [f"| {a['name']} | {f(a['value'], 3)} | {a['note']} |" for a in v.get("ablations", [])]
    L += ["", "## Evaluation criteria", ""] + [f"- **{c['criterion']}** ({c['status']}): {c['evidence']}" for c in v["criteria"]]
    out = ROOT / "docs" / "RESULTS.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    # the machine-readable results travel with the repository (data/work is not committed);
    # refuse to copy anything that looks like a precise coordinate
    import re

    raw = json.dumps(v, indent=1)
    if re.search(r'"(lat|lon|latitude|longitude)[^"]*":\s*-?\d+\.\d{3,}', raw):
        raise SystemExit("validation.json holds precise coordinates; not copied to docs/")
    (ROOT / "docs" / "validation.json").write_text(raw + "\n")
    print(out)
    return out


if __name__ == "__main__":
    run()
