"""Model wrappers used by the processing pipeline. All run on CPU.

BirdNETAudio   BirdNET+ V3.0 global acoustic model (birdnet-team, weights Apache-2.0),
               run directly with ONNX Runtime: 3 s windows at 32 kHz ->
               11,725 sigmoid scores + 1,280-d embedding.
AudioMAE       Audio-MAE ViT-B/16 (Huang et al., NeurIPS 2022), *self-supervised* masked-autoencoder
               pretraining on AudioSet-2M, no fine-tuning (timm hub
               gaunernst/vit_base_patch16_1024_128.audiomae_as2m, CC-BY-4.0).
               Patch tokens (64 time x 8 frequency, 160 ms per time patch) are pooled over each
               event's time span to give a 768-d label-free representation.
BirdNETGeo     BirdNET+ Geomodel V4.0: P(species expected | lat, lon, week); used only as
               ecological-plausibility evidence, never as an acoustic score.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "models_cache"
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
os.environ.setdefault("BIRDNET_APP_DATA", str(CACHE / "birdnet"))


def _find(pattern: str) -> Path:
    hits = sorted(CACHE.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"model file {pattern} not cached; run `python -m canopy.cli fetch-models`")
    return hits[0]


class BirdNETAudio:
    sr = 32000
    seg_s = 3.0

    def __init__(self, threads: int = 4):
        import onnxruntime as ort
        import pandas as pd

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(_find("birdnet/acoustic-models/v3.0/onnx/model-fp32-*.onnx")), so,
                                         providers=["CPUExecutionProvider"])
        lab = pd.read_csv(_find("birdnet/acoustic-models/v3.0/labels_raw-*.csv"),
                          usecols=["ix", "scientific_name", "common_name", "taxon_group", "inat_id"])
        self.labels = lab
        self.sci = lab["scientific_name"].tolist()
        self.common = lab["common_name"].tolist()
        self.group = lab["taxon_group"].tolist()
        self.inat_id = lab["inat_id"].tolist()
        self.nonbio_idx = np.array([i for i, g in enumerate(self.group) if g in ("Anthropogenic", "Geophony", "Music")])
        self.bio_mask = np.ones(len(self.sci), bool)
        self.bio_mask[self.nonbio_idx] = False
        self.version = "BirdNET+ V3.0 Global 12K (ONNX FP32)"

    def run(self, windows: np.ndarray, batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
        preds, embs = [], []
        for i in range(0, len(windows), batch):
            p, e = self.sess.run(None, {"input": windows[i:i + batch].astype(np.float32)})
            preds.append(p)
            embs.append(e)
        return np.concatenate(preds), np.concatenate(embs)


class AudioMAE:
    sr = 16000
    frames = 1024  # 10.24 s
    mean, std = -4.2677393, 4.5689974
    name = "Audio-MAE ViT-B/16, AudioSet-2M self-supervised pretraining (no fine-tuning)"

    def __init__(self, threads: int = 4):
        import timm
        import torch

        torch.set_num_threads(threads)
        self.torch = torch
        self.model = timm.create_model("hf_hub:gaunernst/vit_base_patch16_1024_128.audiomae_as2m",
                                       pretrained=True).eval()

    def fbank(self, y: np.ndarray):
        from torchaudio.compliance import kaldi

        w = self.torch.from_numpy(y.astype(np.float32))[None]
        fb = kaldi.fbank(w - w.mean(), htk_compat=True, sample_frequency=self.sr, use_energy=False,
                         window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)
        return fb

    def patch_tokens(self, y: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (n_time_patches_total, 768) time-patch embeddings (mean over 8 freq patches)
        and seconds per time patch. Audio longer than 10.24 s is processed in consecutive chunks."""
        torch = self.torch
        fb = self.fbank(y)
        n = fb.shape[0]
        outs = []
        with torch.inference_mode():
            for s in range(0, max(n, 1), self.frames):
                chunk = fb[s:s + self.frames]
                valid = chunk.shape[0]
                if valid < 16:
                    break
                if valid < self.frames:
                    chunk = torch.nn.functional.pad(chunk, (0, 0, 0, self.frames - valid))
                x = ((chunk - self.mean) / (self.std * 2))[None, None]
                tok = self.model.forward_features(x)[0, 1:]  # drop CLS -> (512, 768)
                tok = tok.reshape(64, 8, -1).mean(dim=1)  # (64 time patches, 768)
                keep = int(np.ceil(valid / 16))
                outs.append(tok[:keep].numpy())
        if not outs:
            return np.zeros((0, 768), np.float32), 0.16
        return np.concatenate(outs).astype(np.float32), 0.16


class BirdNETGeo:
    name = "BirdNET+ Geomodel V4.0 (ONNX)"

    def __init__(self):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(_find("birdnet/geo-models/v4.0/onnx/model-fp32-*.onnx")),
                                         providers=["CPUExecutionProvider"])
        labs = _find("birdnet/geo-models/v4.0/onnx/labels/en_us.txt").read_text().splitlines()
        self.sci = [x.split("_")[0] for x in labs]
        self.index = {s: i for i, s in enumerate(self.sci)}

    def predict(self, lat: float, lon: float, week: int | None) -> np.ndarray:
        wk = -1 if week is None else int(week)
        x = np.array([[lat, lon, wk]], dtype=np.float32)
        return self.sess.run(None, {"input": x})[0][0]


def week48(month: int, day: int) -> int:
    """BirdNET week convention: four weeks per month, 1..48."""
    return (month - 1) * 4 + min(4, (day - 1) // 7 + 1)


def _threads() -> int:
    return int(os.environ.get("CANOPY_THREADS", "4"))


@lru_cache(maxsize=1)
def birdnet_audio() -> BirdNETAudio:
    return BirdNETAudio(threads=_threads())


@lru_cache(maxsize=1)
def audiomae() -> AudioMAE:
    return AudioMAE(threads=_threads())


@lru_cache(maxsize=1)
def birdnet_geo() -> BirdNETGeo:
    return BirdNETGeo()
