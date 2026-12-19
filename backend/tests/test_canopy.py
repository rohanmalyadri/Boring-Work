"""Canopy tests.

Unit tests need nothing but the Python environment. Integration tests use the built study
(data/work/canopy.sqlite) and are skipped when it has not been built.

    cd backend && ../.venv/bin/python -m pytest -q
"""
from __future__ import annotations

import io
import json
import math
import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from canopy.explain import explain
from canopy.ingest import audit_folder, safe_resolve, sniff

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "work"
BUILT = (WORK / "canopy.sqlite").exists() and (WORK / "decision_model.pkl").exists()


def tone_wav(path: Path, seconds: float = 2.0, sr: int = 32000, hz: float = 3000.0) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * hz * i / sr))) for i in range(int(seconds * sr)))
        w.writeframes(frames)


# ----------------------------------------------------------------------------- import audit
def test_sniff_by_signature_not_extension():
    assert sniff(b"RIFF\x00\x00\x00\x00WAVEfmt ") == "wav"
    assert sniff(b"fLaC\x00\x00\x00") == "flac"
    assert sniff(b"\x89PNG\r\n\x1a\n") == "png"
    assert sniff(b"not audio at all") == "unknown"


def test_audit_flags_fake_empty_and_duplicate(tmp_path: Path):
    tone_wav(tmp_path / "a.wav")
    (tmp_path / "b.wav").write_bytes((tmp_path / "a.wav").read_bytes())  # byte-identical copy
    (tmp_path / "fake.wav").write_text("this is text, not audio")
    (tmp_path / "empty.mp3").write_bytes(b"")
    (tmp_path / "notes.docx").write_text("x")
    rows = {r.path: r for r in audit_folder(tmp_path)}
    assert rows["a.wav"].status == "usable"
    assert rows["b.wav"].status == "duplicate" and rows["b.wav"].duplicate_of == "a.wav"
    assert rows["fake.wav"].status == "error" and "signature" in rows["fake.wav"].reason
    assert rows["empty.mp3"].status in ("error", "skipped")
    assert rows["notes.docx"].status == "skipped"
    for r in rows.values():  # every non-usable file carries a reason
        assert r.status == "usable" or r.reason


def test_safe_resolve_blocks_escape(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("x")
    (root / "link.txt").symlink_to(outside)
    assert safe_resolve(root / "link.txt", root) is None
    assert safe_resolve(root / ".." / "secret.txt", root) is None


# ----------------------------------------------------------------------------- explanations
TH = {"t_bio": 0.5, "t_bio_strong_for_unfamiliar": 0.65, "t_novelty_percentile": 0.9, "t_known_below_novelty": 0.85,
      "t_known_p_correct": 0.5}


def ev(**kw):
    base = {"species_pred": "Copsychus saularis", "novelty_pct": 0.5, "p_bio": 0.9, "p_correct": 0.8, "snr_db": 20.0,
            "flatness": 0.1, "low_ratio": 0.1, "geo_plausibility": 0.3, "outcome": "known", "sim_top_bn": 0.8, "margin": 0.4,
            "nonbio_max": 0.0, "head_bio_allowed": 0.6, "clip_frac": 0.0, "t0": 0.0, "t1": 2.0, "geo_expected_outside_library": []}
    base.update(kw)
    return base


@pytest.mark.parametrize("outcome", ["known", "unfamiliar", "noise", "ambiguous"])
def test_explanation_structure(outcome):
    x = explain(ev(outcome=outcome, novelty_pct=0.97 if outcome == "unfamiliar" else 0.5), TH, None, {})
    assert x["headline"] and x["reason"]
    assert isinstance(x["evidence_for"], list) and isinstance(x["resolve"], list)


def test_explanation_quotes_measured_values_only():
    x = explain(ev(p_correct=0.734), TH, None, {"Copsychus saularis": "Oriental Magpie-Robin"})
    assert "0.73" in " ".join(x["evidence_for"])  # the calibrated value is reported, not a rounded claim
    u = explain(ev(outcome="unfamiliar", novelty_pct=0.97, sim_top_bn=0.512), TH, None, {}, nearest="Pycnonotus jocosus")
    assert "Pycnonotus jocosus" in u["reason"] and "0.51" in u["reason"]
    assert any("Singleton" in a for a in u["evidence_against"])


def test_unfamiliar_single_recordist_is_flagged():
    cl = {"cluster_id": 3, "n_recordings": 6, "n_recordists": 1, "cohesion": 0.7, "background_cohesion": 0.1}
    u = explain(ev(outcome="unfamiliar", novelty_pct=0.99), TH, cl, {})
    assert any("one recordist" in a for a in u["evidence_against"])


# ----------------------------------------------------------------------------- built study
needs_build = pytest.mark.skipif(not BUILT, reason="study not built (python -m canopy.cli build)")


@needs_build
def test_frozen_scorer_reproduces_study_decisions():
    import sqlite3

    import pandas as pd

    from canopy.scorer import load_scorer

    sc = load_scorer()
    con = sqlite3.connect(WORK / "canopy.sqlite")
    evs = pd.read_sql("SELECT * FROM events", con)
    con.close()
    out = sc.decide(evs.p_bio.values, evs.novelty_pct.values, evs.p_correct.values, evs.snr_db.values,
                    evs.clip_frac.values, (evs.t1 - evs.t0).values)
    assert (out == evs.outcome.values).mean() > 0.999


@needs_build
def test_split_is_species_and_recordist_disjoint():
    s = json.loads((ROOT / "data/manifests/split.json").read_text())
    lib = set(s["library_species"])
    held = set(s["heldout_cal_species"]) | set(s["heldout_test_species"])
    rare = set(s["rare_cal_species"]) | set(s["rare_test_species"])
    assert not (lib & held) and not (lib & rare) and not (held & rare)
    assert not (set(s["heldout_cal_species"]) & set(s["heldout_test_species"]))
    roles = {}
    for m in s["media"].values():
        if m.get("truth") == "known" and m.get("recordist"):
            roles.setdefault(m["recordist"], set()).add(m["role"])
    assert all(len(r) == 1 for r in roles.values()), "a recordist's known recordings must sit in one role"


@needs_build
def test_api_contract_and_safety():
    from fastapi.testclient import TestClient

    from canopy.api import app

    c = TestClient(app)
    assert c.get("/api/health").json()["ok"]
    q = c.get("/api/queue?limit=20").json()
    assert q["items"] and all(i["outcome"] in ("known", "unfamiliar", "noise", "ambiguous") for i in q["items"])
    pr = [i["priority"] for i in q["items"]]
    assert pr == sorted(pr, reverse=True)
    assert len({i["media_id"] for i in q["items"]}) == len(q["items"]), "grouped queue: one item per recording"
    o = c.get(f"/api/observation/{q['items'][0]['media_id']}").json()
    e = o["events"][0]
    assert 0 <= e["p_correct"] <= 1 and -1 <= e["sim_top"] <= 1
    assert c.get("/api/observation/does-not-exist").status_code == 404
    assert c.get("/media/spec/..%2F..%2Fcanopy.sqlite").status_code == 404
    assert c.get("/media/audio/..%2F..%2Fetc%2Fpasswd").status_code == 404


@needs_build
def test_reviews_are_reversible_and_never_training_truth(tmp_path):
    from fastapi.testclient import TestClient

    from canopy.api import app

    c = TestClient(app)
    item = c.get("/api/queue?limit=1").json()["items"][0]
    r = c.post("/api/reviews", json={"event_id": item["event_id"], "action": "needs_field_check"}).json()
    assert c.get("/api/queue?limit=1").json()["items"][0]["review"] == "needs_field_check"
    c.post(f"/api/reviews/{r['id']}/undo")
    assert c.get("/api/queue?limit=1").json()["items"][0]["review"] in (None, "clear")
    split = (ROOT / "data/manifests/split.json").read_text()
    assert "needs_field_check" not in split


@needs_build
def test_export_coarsens_location():
    from fastapi.testclient import TestClient

    from canopy.api import app

    c = TestClient(app)
    mid = c.get("/api/queue?limit=1").json()["items"][0]["media_id"]
    exp = c.get(f"/api/export/{mid}.json").json()
    txt = json.dumps(exp)
    for k in ("lat", "lon", "latitude", "longitude"):
        v = exp.get("location", {}).get(k) if isinstance(exp.get("location"), dict) else None
        if isinstance(v, float):
            assert abs(v * 4 - round(v * 4)) < 1e-6, "exported coordinates must be on the 0.25° grid"
    assert "positional_accuracy" not in txt


def test_ssl_adapter_is_deterministic_after_save_and_load(tmp_path):
    """The self-supervised head trains on unlabelled windows only, and a saved head embeds identically."""
    from canopy.ssl_adapt import load_adapter, train

    rng = np.random.default_rng(0)
    windows = [(rng.normal(size=(int(rng.integers(1, 4)), 32)).astype(np.float32),
                rng.normal(size=(int(rng.integers(1, 4)), 16)).astype(np.float32)) for _ in range(40)]
    windows = [(a, b[: len(a)] if len(b) >= len(a) else np.vstack([b] * len(a))[: len(a)]) for a, b in windows]
    mask = np.arange(40) < 30
    ad, info = train(windows, mask, steps=20, batch=16)
    assert info["train_events"] == 30
    Z = ad.embed_events(windows)
    assert Z.shape == (40, 128)
    assert np.allclose(np.linalg.norm(Z, axis=1), 1, atol=1e-4)
    ad.save(tmp_path / "ada.pkl")
    Z2 = load_adapter(tmp_path / "ada.pkl").embed_events(windows)
    assert np.allclose(Z, Z2, atol=1e-6)


def test_exact_rarefaction_matches_hand_computation():
    from canopy.ecology import _rarefied

    # N=3 recordings; species a in 2, b in 1; n=2 draws: E = (1 - C(1,2)/C(3,2)) + (1 - C(2,2)/C(3,2)) = 1 + 2/3
    assert abs(_rarefied([["a"], ["a"], ["b"]], n=2) - (1 + 2 / 3)) < 1e-12
    assert math.isnan(_rarefied([["a"]], n=2))


def test_brief_grounding_flags_invented_numbers_and_species():
    from canopy.brief import grounding

    ev = {"what_canopy_measured": {"recordings": 11, "dominant_recordist_share": 0.43, "median_band_hz": [2500, 6100]},
          "closest_library_recording": {"species": "Leptocoma zeylonica", "common_name": "Indian Purple-rumped Sunbird", "similarity": 0.69}}
    vocab = {"Indian Purple-rumped Sunbird": "Leptocoma zeylonica", "Leptocoma zeylonica": "Leptocoma zeylonica",
             "Common Tailorbird": "Orthotomus sutorius", "Orthotomus sutorius": "Orthotomus sutorius"}
    good = {"headline": "11 recordings resemble Indian Purple-rumped Sunbird at 0.69 similarity, 2.5–6.1 kHz.",
            "observations": ["One recordist made 43% of them."], "hypotheses": [], "caveats": [], "next_steps": []}
    g = grounding(good, ev, vocab)
    assert g["verdict"] == "grounded" and g["numbers"] == 5, g
    bad = dict(good, observations=["Probably Common Tailorbird with 92% confidence.", "Or Orthotomus sericeus."])
    g = grounding(bad, ev, vocab)
    assert g["verdict"] == "not_grounded"
    assert "92" in g["ungrounded_numbers"] and "Common Tailorbird" in g["ungrounded_names"] and "Orthotomus sericeus" in g["ungrounded_names"]


def test_brief_draft_retries_once_and_reports_grounding(monkeypatch, tmp_path):
    import canopy.brief as b

    monkeypatch.setattr(b, "WORK", tmp_path)
    ev = {"what_canopy_measured": {"recordings": 11}}
    monkeypatch.setattr(b, "pattern_evidence", lambda s, cid: ev)
    monkeypatch.setattr(b, "vocabulary", lambda s: {})
    replies = iter([({"headline": "12 recordings.", "observations": [], "hypotheses": [], "caveats": [], "next_steps": []}, {}),
                    ({"headline": "11 recordings.", "observations": [], "hypotheses": [], "caveats": [], "next_steps": []}, {})])
    sent = []
    monkeypatch.setattr(b, "_complete", lambda model, msgs: (sent.append(msgs), next(replies))[1])
    out = b.draft(object(), 7, model="m")
    assert len(out["attempts"]) == 2 and out["grounding"]["verdict"] == "grounded"
    assert "12" in sent[1][-1]["content"]  # the correction names the invented number
    assert b.draft(object(), 7, model="m")["cached"] is True
