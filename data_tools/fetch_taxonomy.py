"""Resolve iNaturalist taxon ancestry (class/order/family/genus) for every taxon in the manifest.

Writes data/manifests/taxonomy.csv. Also maps each taxon to the BirdNET label space through
the iNat taxon id that BirdNET's label file carries (shared taxonomy across models).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UA = "Canopy-biodiversity-research/0.1 (hackathon prototype)"


def main() -> None:
    m = pd.read_csv(ROOT / "data/manifests/sample_manifest.csv")
    ids = sorted({int(x) for x in m.taxon_id.dropna()})
    cache = ROOT / "data/raw/inat/taxa.json"
    taxa = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [i for i in ids if str(i) not in taxa]
    with httpx.Client(headers={"User-Agent": UA}, timeout=60) as c:
        for k in range(0, len(todo), 30):
            chunk = todo[k:k + 30]
            r = c.get("https://api.inaturalist.org/v1/taxa/" + ",".join(map(str, chunk)))
            r.raise_for_status()
            for t in r.json()["results"]:
                taxa[str(t["id"])] = t
            time.sleep(1.1)
    cache.write_text(json.dumps(taxa))
    rows = []
    for i in ids:
        t = taxa.get(str(i))
        if not t:
            continue
        anc = {a["rank"]: a["name"] for a in t.get("ancestors", [])}
        sp = t["name"] if t["rank"] == "species" else anc.get("species", t["name"])
        rows.append({"taxon_id": i, "name": t["name"], "rank": t["rank"], "species": sp,
                     "genus": anc.get("genus", ""), "family": anc.get("family", ""), "order": anc.get("order", ""),
                     "class": anc.get("class", ""), "common_name": t.get("preferred_common_name", ""),
                     "conservation_status": (t.get("conservation_status") or {}).get("status", ""),
                     "endemic_hint": "", "wikipedia_url": t.get("wikipedia_url") or ""})
    pd.DataFrame(rows).to_csv(ROOT / "data/manifests/taxonomy.csv", index=False)
    print(len(rows), "taxa")


if __name__ == "__main__":
    main()
