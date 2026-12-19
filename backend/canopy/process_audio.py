"""Per-recording acoustic processing with a resumable on-disk cache.

For each recording (first MAX_SECONDS analysed, documented limit):
  1. decode original (untouched) to 32 kHz and 16 kHz mono
  2. 3 s BirdNET windows with 1.5 s hop -> scores (top-k kept) + 1280-d embeddings
  3. Audio-MAE time-patch tokens -> 768-d self-supervised embedding per window
  4. window quality metrics (SNR above the recording's own floor, flatness, low-frequency ratio,
     clipping, active band)
  5. event segmentation: runs of acoustically active windows, split when the dominant
     BirdNET class changes; each event gets refined time bounds and a frequency band
  6. log-mel spectrogram PNG for the inspector
Outputs: data/work/audio/<media_id>.npz and .json, data/work/spec/<media_id>.png
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import audio as A
from .ingest import decode_audio
from .models.encoders import audiomae, birdnet_audio

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "work"
MAX_SECONDS = 30.0
HOP_S = 1.5
TOPK = 8


def windows_of(y: np.ndarray, sr: int, seg_s: float, hop_s: float) -> tuple[np.ndarray, list[tuple[float, float]]]:
    n, h = int(seg_s * sr), int(hop_s * sr)
    total = len(y)
    starts = list(range(0, max(total - n, 0) + 1, h)) or [0]
    if total > n and starts[-1] + n < total - h // 2:
        starts.append(total - n)
    wins, spans = [], []
    for s in starts:
        w = y[s:s + n]
        if len(w) < n:
            w = np.pad(w, (0, n - len(w)))
        wins.append(w)
        spans.append((round(s / sr, 3), round(min(s + n, max(total, n)) / sr, 3)))
    return np.stack(wins).astype(np.float32), spans


def analyse(y32: np.ndarray, y16: np.ndarray, spec_png: Path | None = None) -> tuple[dict, dict]:
    """Analyse decoded audio (32 kHz for BirdNET and metrics, 16 kHz for Audio-MAE).
    Returns the recording record (windows, events, spectrogram meta) and the arrays to cache."""
    bn = birdnet_audio()
    if len(y32) < 3200:
        raise ValueError("fewer than 0.1 s of decodable audio")
    lm = A.log_mel(y32)
    floor = np.percentile(lm, 20, axis=0)
    spec_meta = A.render_spectrogram_png(lm, spec_png) if spec_png is not None else {}

    # --- BirdNET windows
    wins, spans = windows_of(y32, 32000, 3.0, HOP_S)
    preds, emb_bn = bn.run(wins)
    bio_scores = np.where(bn.bio_mask[None, :], preds, 0)
    nonbio_scores = preds[:, bn.nonbio_idx] if len(bn.nonbio_idx) else np.zeros((len(preds), 1))
    topk_idx = np.argsort(-preds, axis=1)[:, :TOPK]
    topk_val = np.take_along_axis(preds, topk_idx, axis=1)

    # --- Audio-MAE tokens pooled per window
    tok, sec_per = audiomae().patch_tokens(y16)
    emb_ssl = np.zeros((len(spans), 768), np.float32)
    for i, (a, b) in enumerate(spans):
        ia, ib = int(a / sec_per), max(int(np.ceil(b / sec_per)), int(a / sec_per) + 1)
        sl = tok[ia:ib]
        if len(sl):
            emb_ssl[i] = sl.mean(axis=0)

    # --- window metrics
    wm = [A.window_metrics(lm, y32, a, b, floor) for a, b in spans]
    win_rows = []
    for i, (a, b) in enumerate(spans):
        win_rows.append({
            "i": i, "t0": a, "t1": b,
            "bio_max": round(float(bio_scores[i].max()), 4),
            "nonbio_max": round(float(nonbio_scores[i].max()), 4),
            "top": [[int(j), round(float(v), 4)] for j, v in zip(topk_idx[i], topk_val[i])],
            **wm[i],
        })
    rec = {
        "duration_analysed_s": round(len(y32) / 32000.0, 3),
        "peak_abs": round(float(np.max(np.abs(y32)) + 1e-12), 4),
        "spectrogram": spec_meta,
        "windows": win_rows,
        "events": segment_events(win_rows, lm, floor),
        "models": {"acoustic": bn.version, "ssl": "Audio-MAE ViT-B/16 AS-2M SSL"},
    }
    arrays = {"emb_bn": emb_bn, "emb_ssl": emb_ssl, "preds_top": topk_idx.astype(np.int32),
              "bio": bio_scores.max(axis=1).astype(np.float32)}
    return rec, arrays


def process(media_id: str, path: Path, force: bool = False) -> dict:
    out_json = WORK / "audio" / f"{media_id}.json"
    if out_json.exists() and not force:
        return json.loads(out_json.read_text())
    (WORK / "audio").mkdir(parents=True, exist_ok=True)
    (WORK / "spec").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    y32 = decode_audio(path, 32000, max_seconds=MAX_SECONDS)
    y16 = decode_audio(path, 16000, max_seconds=MAX_SECONDS)
    rec, arrays = analyse(y32, y16, WORK / "spec" / f"{media_id}.png")
    rec["spectrogram"].update({"px_per_s": 100, "fmin_hz": A.FMIN, "fmax_hz": A.FMAX, "scale": "mel",
                               "ticks": A.mel_ticks(), "url": f"/media/spec/{media_id}.png"})
    rec = {"media_id": media_id, **rec, "processing_s": round(time.time() - t0, 3)}
    np.savez_compressed(WORK / "audio" / f"{media_id}.npz", emb_bn=arrays["emb_bn"].astype(np.float16),
                        emb_ssl=arrays["emb_ssl"].astype(np.float16), preds_top=arrays["preds_top"],
                        bio=arrays["bio"])
    out_json.write_text(json.dumps(rec))
    return rec


def event_band(lm: np.ndarray, floor: np.ndarray, t0: float, t1: float) -> tuple[float | None, float | None]:
    seg = lm[int(t0 * 100): max(int(t1 * 100), int(t0 * 100) + 1)]
    if seg.size == 0 or np.percentile(seg - floor[None, :], 90, axis=0).max() <= 6.0:
        return None, None
    lo, hi, _ = A.dominant_band(seg, floor)
    return lo, hi


def reband(media_id: str, path: Path) -> bool:
    """Recompute window/event frequency bands and refined time bounds of a cached recording
    with the current band estimator (no model inference). Returns True if the record changed."""
    out_json = WORK / "audio" / f"{media_id}.json"
    rec = json.loads(out_json.read_text())
    y32 = decode_audio(path, 32000, max_seconds=MAX_SECONDS)
    lm = A.log_mel(y32)
    floor = np.percentile(lm, 20, axis=0)
    for w in rec["windows"]:
        m = A.window_metrics(lm, y32, w["t0"], w["t1"], floor)
        w["f_low"], w["f_high"], w["peak_hz"] = m["f_low"], m["f_high"], m["peak_hz"]
    for e in rec["events"]:
        e["f_low"], e["f_high"] = event_band(lm, floor, e["t0_win"], e["t1_win"])
        e["t0"], e["t1"] = A.refine_bounds(lm, floor, e["t0_win"], e["t1_win"], e["f_low"], e["f_high"])
    rec["band_method"] = "dominant_band v2 (rise + level)"
    out_json.write_text(json.dumps(rec))
    return True


def is_active(w: dict) -> bool:
    return (w["bio_max"] >= 0.10) or (w["snr_db"] >= 10.0 and w["flatness"] < 0.35)


def segment_events(win_rows: list[dict], lm: np.ndarray, floor: np.ndarray) -> list[dict]:
    """Group consecutive active windows into events; split when the dominant class changes
    with confidence on both sides (overlapping or successive different callers)."""
    runs: list[list[dict]] = []
    cur: list[dict] = []
    for w in win_rows:
        if is_active(w):
            if cur:
                prev = cur[-1]
                changed = (prev["top"][0][0] != w["top"][0][0] and prev["top"][0][1] >= 0.3 and w["top"][0][1] >= 0.3)
                gap = w["t0"] > prev["t1"]
                if changed or gap:
                    runs.append(cur)
                    cur = []
            cur.append(w)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    if not runs:  # nothing active: keep the most energetic window so the recording still gets a decision
        best = max(win_rows, key=lambda w: (w["snr_db"], w["rms_dbfs"]))
        runs = [[best]]
        background = True
    else:
        background = False
    events = []
    for k, run in enumerate(runs):
        t0, t1 = run[0]["t0"], run[-1]["t1"]
        f_low, f_high = event_band(lm, floor, t0, t1)
        rt0, rt1 = A.refine_bounds(lm, floor, t0, t1, f_low, f_high)
        events.append({
            "k": k, "windows": [w["i"] for w in run], "t0": rt0, "t1": rt1, "t0_win": t0, "t1_win": t1,
            "f_low": f_low, "f_high": f_high,
            "snr_db": round(float(np.max([w["snr_db"] for w in run])), 2),
            "flatness": round(float(np.median([w["flatness"] for w in run])), 4),
            "low_ratio": round(float(np.median([w["low_ratio"] for w in run])), 4),
            "clip_frac": round(float(np.max([w["clip_frac"] for w in run])), 5),
            "bio_max": round(float(np.max([w["bio_max"] for w in run])), 4),
            "nonbio_max": round(float(np.max([w["nonbio_max"] for w in run])), 4),
            "background_only": background,
        })
    return events
