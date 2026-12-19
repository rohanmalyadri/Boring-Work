"""Grounded scientific brief for a discovered pattern, drafted by an Adaption Labs hosted model.

What leaves the machine: only the derived evidence built here (counts, similarities, frequency band,
months, hours, library and geomodel species names, quality flags, system-level test metrics).
Never audio, images, coordinates, site ids, media ids or recordist names. The brief is drafted only
when the user asks, and every number and species name in the reply is checked against that evidence.
The model is never used to decide an outcome: it explains evidence that Canopy already measured.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .store import WORK

BASE_URL = os.environ.get("ADAPTION_BASE_URL", "https://api.prod.adaptionlabs.ai/api/v1").rstrip("/")
PROMPT_VERSION = "brief-v1"
PREFERRED = ["gemma-4-31b-it", "qwen3.5-397b", "glm-5.2", "deepseek-v4.1-flash-1017", "qwen4-35b-a3b", "gemma-4-26b-a4b-it"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ------------------------------------------------------------------------------------------ settings
def settings_path() -> Path:
    return Path(os.environ.get("CANOPY_SETTINGS", WORK / "settings.json"))


def _settings() -> dict:
    p = settings_path()
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except Exception:
        return {}


def save_settings(api_key: str | None = None, model: str | None = None) -> None:
    cur = _settings()
    if api_key is not None:
        cur["adaption_api_key"] = api_key.strip()
    if model is not None:
        cur["adaption_model"] = model.strip()
    p = settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({k: v for k, v in cur.items() if v}))
    os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)  # the key is readable by this user only


def api_key() -> tuple[str | None, str]:
    if os.environ.get("ADAPTION_API_KEY"):
        return os.environ["ADAPTION_API_KEY"], "environment"
    k = _settings().get("adaption_api_key")
    return (k, "local settings") if k else (None, "none")


def config() -> dict:
    key, src = api_key()
    return {"configured": bool(key), "key_source": src, "model": os.environ.get("CANOPY_ADAPTION_MODEL") or _settings().get("adaption_model"),
            "host": re.sub(r"^https?://([^/]+).*$", r"\1", BASE_URL), "prompt_version": PROMPT_VERSION}


# ------------------------------------------------------------------------------------------ client
def _client():
    import httpx

    key, _ = api_key()
    if not key:
        raise RuntimeError("No Adaption Labs API key configured.")
    return httpx.Client(base_url=BASE_URL, headers={"Authorization": f"Bearer {key}"}, timeout=120)


def list_models() -> list[str]:
    with _client() as c:
        r = c.get("/models")
        r.raise_for_status()
        data = r.json()
    items = data.get("data", data) if isinstance(data, dict) else data
    return [m.get("id") or m.get("name") for m in items if isinstance(m, dict) and (m.get("id") or m.get("name"))]


def pick_model() -> str:
    m = config()["model"]
    if m:
        return m
    avail = list_models()
    for p in PREFERRED:
        if p in avail:
            return p
    if not avail:
        raise RuntimeError("The key lists no hosted models.")
    return avail[0]


# ------------------------------------------------------------------------------------------ evidence
def _r(x, n=2):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


def pattern_evidence(s, cid: int) -> dict:
    """Everything the brief may use, and nothing that identifies a person or a place."""
    from .api import cluster_card

    c = s.clusters[cid]
    card = cluster_card(s, cid)
    mem = s.ev.loc[c["members"]]
    months = sorted({int(str(d)[5:7]) for d in mem.date.dropna() if len(str(d)) >= 7})
    hours = Counter(int(h) for h in mem.hour.dropna())
    geo: dict[str, list[float]] = {}
    for media, g in mem.groupby("media_id"):
        for sp, score in (g.geo_expected_outside_library.iloc[0] or [])[:10]:
            geo.setdefault(sp, []).append(float(score))
    geo_top = sorted(geo.items(), key=lambda kv: (-len(kv[1]), -np.mean(kv[1])))[:6]
    ranks = sorted(s.clusters, key=lambda k: -float(s.ev.loc[s.clusters[k]["members"]].priority.mean()))
    val = {}
    vp = WORK / "validation.json"
    if vp.exists():
        v = json.loads(vp.read_text())
        val = {h["label"]: _r(h["value"], 2) for h in v.get("headline", []) if h.get("value") is not None}
    closest = card.get("closest") or {}
    return {
        "pattern_id": int(cid),
        "what_canopy_measured": {
            "events": int(c["n_events"]), "recordings": int(c["n_recordings"]),
            "independent_recordists": int(c.get("n_recordists") or 0), "site_cells": int(card["n_sites"]),
            "dominant_recordist_share": _r(c.get("dominant_recordist_share")),
            "months_recorded": [MONTHS[m - 1] for m in months],
            "years": sorted({str(d)[:4] for d in mem.date.dropna()}),
            "commonest_local_hours": [h for h, _ in hours.most_common(3)],
            "median_band_hz": [int(round(float(mem.f_low.median()), -1)), int(round(float(mem.f_high.median()), -1))] if mem.f_low.notna().any() else None,
            "median_call_duration_s": _r((mem.t1 - mem.t0).median()),
            "median_snr_db": _r(mem.snr_db.median(), 1),
            "member_outcomes": {k: int(v) for k, v in mem.outcome.value_counts().items()},
            "acoustic_cohesion": _r(c["cohesion"]), "background_cohesion": _r(c["background_cohesion"]),
            "priority_mean": _r(card["mean_priority"]), "priority_rank": ranks.index(cid) + 1, "patterns_total": len(ranks),
        },
        "closest_library_recording": {"species": closest.get("species"), "common_name": closest.get("common_name"),
                                      "similarity": _r(closest.get("similarity"))} if closest else None,
        "members_nearest_library_species": [{"species": x["species"], "common_name": x["common_name"], "members": x["n"]} for x in card["nearest_library_species"]],
        "observer_labels_on_source_records": [{"species": x["species"], "common_name": x["common_name"], "events": x["n"]} for x in card["source_labels"]],
        "geomodel_expected_here_but_not_in_library": [{"species": sp, "recordings_listing_it": len(v), "mean_score": _r(np.mean(v))} for sp, v in geo_top],
        "quality_concerns": card["quality_concerns"],
        "system_test_metrics": val,
        "definitions": {
            "similarity": "cosine similarity of BirdNET embeddings, 0 to 1; not a probability",
            "observer_labels": "the uploader's own identification on the public record; unverified and never used by Canopy's decision",
            "geomodel": "BirdNET+ geomodel score for the coarse cell and week; plausibility of presence, not detection",
            "priority": "Canopy's investigation priority, 0 to 1, from novelty, recurrence, quality and corroboration",
        },
    }


# ------------------------------------------------------------------------------------------ prompt
SYSTEM = """You write short scientific briefs for field biologists reviewing an acoustic pattern that an automated system grouped.
Rules:
- Use only the JSON evidence you are given. Do not use outside facts about specific species' calls, ranges or behaviour.
- Every number you write must appear in the evidence. You may write a share such as 0.43 as 43%. Do not compute new numbers.
- Name a species only if its scientific or common name appears in the evidence.
- Similarity is not probability; never call it confidence or likelihood.
- Observer labels are unverified; geomodel scores are plausibility, not detection.
- Prefer the explanation that needs the fewest assumptions, and say what would prove each hypothesis wrong.
- Plain, precise English. No hype."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["headline", "observations", "hypotheses", "caveats", "next_steps"],
    "properties": {
        "headline": {"type": "string", "description": "One sentence: what deserves a second look and why."},
        "observations": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "hypotheses": {"type": "array", "maxItems": 3, "items": {
            "type": "object", "additionalProperties": False, "required": ["claim", "support", "against", "test"],
            "properties": {"claim": {"type": "string"}, "support": {"type": "string"},
                           "against": {"type": "string"}, "test": {"type": "string"}}}},
        "caveats": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "next_steps": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
    },
}


def _messages(evidence: dict, feedback: str | None = None) -> list[dict]:
    m = [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": "Evidence (JSON):\n" + json.dumps(evidence, ensure_ascii=False) +
          "\n\nWrite the brief as JSON with keys headline, observations, hypotheses (claim, support, against, test), caveats, next_steps."}]
    if feedback:
        m.append({"role": "user", "content": feedback})
    return m


def _complete(model: str, messages: list[dict]) -> tuple[dict, dict]:
    body = {"model": model, "messages": messages, "temperature": 0.2, "max_tokens": 1400,
            "response_format": {"type": "json_schema", "json_schema": {"name": "brief", "schema": SCHEMA, "strict": True}}}
    with _client() as c:
        r = c.post("/chat/completions", json=body)
        if r.status_code == 400:  # some hosted models reject json_schema: ask for JSON in the prompt instead
            body.pop("response_format")
            r = c.post("/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
    text = data["choices"][0]["message"]["content"] or ""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("The model did not return JSON.")
    return json.loads(m.group(0)), data.get("usage") or {}


# ------------------------------------------------------------------------------------------ grounding
NUM = re.compile(r"(?<![A-Za-z_])(-?\d+(?:[.,]\d+)?)(\s*%)?")


def _numbers(o) -> list[float]:
    out = []
    if isinstance(o, dict):
        for v in o.values():
            out += _numbers(v)
    elif isinstance(o, list):
        for v in o:
            out += _numbers(v)
    elif isinstance(o, bool):
        pass
    elif isinstance(o, (int, float)) and math.isfinite(o):
        out.append(float(o))
    elif isinstance(o, str):
        out += [float(x.replace(",", "")) for x, _ in NUM.findall(o) if re.fullmatch(r"-?\d+(\.\d+)?", x.replace(",", ""))]
    return out


def _allowed(evidence: dict) -> set[str]:
    ok = set()
    for v in _numbers(evidence):
        for f in (v, v * 100, v / 1000):  # shares as percentages, Hz as kHz
            for d in range(0, 4):
                ok.add(f"{round(f, d):.{d}f}")
    return ok


def _strings(brief: dict) -> list[str]:
    out = [brief.get("headline", "")]
    for k in ("observations", "caveats", "next_steps"):
        out += [x for x in brief.get(k, []) if isinstance(x, str)]
    for h in brief.get("hypotheses", []):
        if isinstance(h, dict):
            out += [str(h.get(k, "")) for k in ("claim", "support", "against", "test")]
    return out


def grounding(brief: dict, evidence: dict, vocabulary: dict[str, str]) -> dict:
    """Every number in the brief must trace to the evidence; every species it names must be in the evidence."""
    ok = _allowed(evidence)
    text = "\n".join(_strings(brief))
    nums, bad = [], []
    for raw, _pct in NUM.findall(text):
        x = raw.replace(",", "")
        if not re.fullmatch(r"-?\d+(\.\d+)?", x):
            continue
        d = len(x.split(".")[1]) if "." in x else 0
        nums.append(raw)
        if f"{float(x):.{d}f}" not in ok:
            bad.append(raw)
    ev_text = json.dumps(evidence, ensure_ascii=False).lower()
    names_bad = sorted({n for n in vocabulary if n and n.lower() in text.lower() and n.lower() not in ev_text})
    genera = {v.split()[0] for v in vocabulary.values() if " " in v}
    binomials = set(re.findall(r"\b([A-Z][a-z]+ [a-z]{3,})\b", text))
    names_bad += sorted(b for b in binomials if b.split()[0] in genera and b.lower() not in ev_text)
    return {"numbers": len(nums), "numbers_grounded": len(nums) - len(bad), "ungrounded_numbers": sorted(set(bad)),
            "ungrounded_names": sorted(set(names_bad)),
            "verdict": "grounded" if not bad and not names_bad else "not_grounded"}


# ------------------------------------------------------------------------------------------ brief
_VOCAB: dict = {}


def vocabulary(s) -> dict[str, str]:
    """Names the check knows: every library species (common and scientific) and every geomodel species."""
    if _VOCAB.get("for") is not s:
        v = {name: sci for sci, name in s.common.items() if name}
        v.update({sci: sci for sci in s.common})
        for lst in s.ev.geo_expected_outside_library:
            for sp, _ in (lst if isinstance(lst, (list, tuple)) else []):
                v[sp] = sp
        _VOCAB.update({"for": s, "v": v})
    return _VOCAB["v"]


def draft(s, cid: int, model: str | None = None, use_cache: bool = True) -> dict:
    evidence = pattern_evidence(s, cid)
    model = model or pick_model()
    key = hashlib.sha256(json.dumps([PROMPT_VERSION, model, evidence], sort_keys=True).encode()).hexdigest()[:20]
    cache = WORK / "briefs" / f"{key}.json"
    if use_cache and cache.exists():
        out = json.loads(cache.read_text())
        out["cached"] = True
        return out
    vocab = vocabulary(s)
    t = time.time()
    attempts = []
    brief, usage = _complete(model, _messages(evidence))
    g = grounding(brief, evidence, vocab)
    attempts.append({"grounding": g, "usage": usage})
    if g["verdict"] != "grounded":  # one correction round, then report whatever remains
        fb = ("Your brief contains content that is not in the evidence. "
              + (f"Numbers not in the evidence: {', '.join(g['ungrounded_numbers'])}. " if g["ungrounded_numbers"] else "")
              + (f"Species not in the evidence: {', '.join(g['ungrounded_names'])}. " if g["ungrounded_names"] else "")
              + "Rewrite the brief without them, keeping the same JSON keys.")
        brief2, usage2 = _complete(model, _messages(evidence) + [{"role": "assistant", "content": json.dumps(brief)}, {"role": "user", "content": fb}])
        g2 = grounding(brief2, evidence, vocab)
        attempts.append({"grounding": g2, "usage": usage2})
        brief, g = brief2, g2
    out = {"status": "drafted", "pattern_id": int(cid), "model": model, "provider": "Adaption Labs", "prompt_version": PROMPT_VERSION,
           "brief": brief, "grounding": g, "attempts": attempts, "evidence": evidence,
           "latency_ms": round(1000 * (time.time() - t)), "drafted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cached": False}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out
