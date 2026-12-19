"""Self-supervised adaptation on the study's own unlabelled recordings (COLA-style).

Frozen general-purpose encoders know nothing about this soundscape. Here a small projection
head is trained with a contrastive objective on the study's windows, with no labels:

  positive pair : two different 3 s windows of the same detected event (same caller, a
                  different moment), or one window under feature noise/dropout when the
                  event has a single window
  negatives     : every other event in the batch (NT-Xent, temperature 0.1)

Input per window: [L2(BirdNET embedding), L2(standardised Audio-MAE embedding)].
Trained on library + calibration recordings only; applied unchanged to test recordings and
imports. Whether it helps is decided on the calibration split, like every other choice.

Saeed, Grangier & Zeghidour (2021), Contrastive learning of general-purpose audio
representations (COLA), ICASSP.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[2] / "data" / "work"
ADAPTER_PATH = WORK / "ssl_adapter.pkl"


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


class Adapter:
    def __init__(self, scaler, state: dict, dims: tuple[int, int]):
        self.scaler, self.state, self.dims = scaler, state, dims

    def _net(self):
        import torch
        import torch.nn as nn

        d_in = sum(self.dims)
        net = nn.Sequential(nn.Linear(d_in, 512), nn.GELU(), nn.Linear(512, 128))
        net.load_state_dict({k: torch.as_tensor(v) for k, v in self.state.items()})
        return net.eval()

    def save(self, path: Path = ADAPTER_PATH) -> None:
        path.write_bytes(pickle.dumps({"scaler": self.scaler, "state": self.state, "dims": self.dims}))


    def features(self, wbn: np.ndarray, wssl: np.ndarray) -> np.ndarray:
        return np.hstack([l2n(wbn.astype(np.float32)), l2n(self.scaler.transform(wssl.astype(np.float32)))]).astype(np.float32)

    def embed_events(self, windows: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        import torch

        net = self._net()
        out = []
        with torch.no_grad():
            for wbn, wssl in windows:
                z = net(torch.from_numpy(self.features(wbn, wssl))).numpy()
                out.append(l2n(l2n(z).mean(0)))
        return np.stack(out)


def load_adapter(path: Path = ADAPTER_PATH) -> Adapter | None:
    if not path.exists():
        return None
    d = pickle.loads(path.read_bytes())
    return Adapter(d["scaler"], d["state"], tuple(d["dims"]))


def train(windows: list[tuple[np.ndarray, np.ndarray]], train_mask: np.ndarray, steps: int = 1500,
          batch: int = 256, tau: float = 0.1, seed: int = 0) -> tuple[Adapter, dict]:
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr = np.where(train_mask)[0]
    scaler = StandardScaler().fit(np.vstack([windows[i][1] for i in tr]).astype(np.float32))
    dims = (windows[tr[0]][0].shape[1], windows[tr[0]][1].shape[1])
    ad = Adapter(scaler, {}, dims)
    feats = [ad.features(*windows[i]) for i in tr]
    net = nn.Sequential(nn.Linear(sum(dims), 512), nn.GELU(), nn.Linear(512, 128))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    losses = []
    for step in range(steps):
        pick = rng.choice(len(feats), size=min(batch, len(feats)), replace=False)
        a, b = [], []
        for j in pick:
            F = feats[j]
            i1, i2 = (rng.choice(len(F), 2, replace=False) if len(F) > 1 else (0, 0))
            a.append(F[i1])
            b.append(F[i2])
        xa, xb = torch.from_numpy(np.stack(a)), torch.from_numpy(np.stack(b))
        # light feature-space augmentation so single-window events still form a non-trivial pair
        xa = nn.functional.dropout(xa + 0.02 * torch.randn_like(xa), 0.1)
        xb = nn.functional.dropout(xb + 0.02 * torch.randn_like(xb), 0.1)
        za = nn.functional.normalize(net(xa), dim=1)
        zb = nn.functional.normalize(net(xb), dim=1)
        logits = za @ zb.T / tau
        target = torch.arange(len(pick))
        loss = 0.5 * (nn.functional.cross_entropy(logits, target) + nn.functional.cross_entropy(logits.T, target))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    ad.state = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    info = {"train_events": int(len(tr)), "steps": steps, "batch": batch, "tau": tau,
            "loss_first100": round(float(np.mean(losses[:100])), 4), "loss_last100": round(float(np.mean(losses[-100:])), 4),
            "seconds": round(time.time() - t0, 1)}
    return ad, info
