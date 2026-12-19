"""Acoustic signal processing: log-mel spectrograms, window quality metrics, event segmentation.

All functions are deterministic numpy; no learned components live here.
"""
from __future__ import annotations

import numpy as np

SR_VIEW = 32000
N_FFT = 1024
HOP = 320  # 10 ms at 32 kHz -> 100 spectrogram columns per second
N_MELS = 128
FMIN, FMAX = 50.0, 15000.0


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sr: int = SR_VIEW, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = FMIN, fmax: float = FMAX):
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (bins - lo) / max(ce - lo, 1e-9)
        dn = (hi - bins) / max(hi - ce, 1e-9)
        fb[i] = np.maximum(0, np.minimum(up, dn))
    return fb, hz[1:-1]


_FB, MEL_CENTERS_HZ = mel_filterbank()


def stft_power(y: np.ndarray, n_fft: int = N_FFT, hop: int = HOP) -> np.ndarray:
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop]
    win = np.hanning(n_fft).astype(np.float32)
    spec = np.fft.rfft(frames * win, axis=1)
    return (np.abs(spec) ** 2).astype(np.float32)  # (frames, bins)


def log_mel(y: np.ndarray) -> np.ndarray:
    p = stft_power(y)
    m = p @ _FB.T  # (frames, mels)
    return 10.0 * np.log10(m + 1e-10)


def mel_index_of_hz(f: float) -> float:
    """Fractional mel-bin index (0 = lowest) for an absolute frequency, used for axis ticks."""
    m = (hz_to_mel(f) - hz_to_mel(FMIN)) / (hz_to_mel(FMAX) - hz_to_mel(FMIN))
    return float(m * (N_MELS + 1) - 1)


def dominant_band(seg: np.ndarray, floor_db: np.ndarray, drop_db: float = 20.0, max_gap: int = 3):
    """Frequency band of the dominant source in a segment (frames x mel bands).

    Each band is scored by how far it rises above the recording's own floor PLUS how loud it is
    relative to the segment's median band. Rise alone fails for a caller that sings through the
    whole recording (its band is part of the floor); level alone is captured by low-frequency
    rumble. Returns the contiguous run of bands within drop_db of the best score (gaps up to
    max_gap bands bridged) around the peak, as (f_low, f_high, peak) in Hz."""
    ex = np.percentile(seg - floor_db[None, :], 90, axis=0)
    lev = np.percentile(seg, 90, axis=0)
    k = np.ones(5) / 5
    score = np.convolve(ex, k, mode="same") + np.convolve(lev - np.median(lev), k, mode="same")
    p = int(np.argmax(score))
    on = score > score[p] - drop_db
    lo = hi = p
    gap = 0
    for i in range(p - 1, -1, -1):
        gap = 0 if on[i] else gap + 1
        if gap > max_gap:
            break
        if on[i]:
            lo = i
    gap = 0
    for i in range(p + 1, len(score)):
        gap = 0 if on[i] else gap + 1
        if gap > max_gap:
            break
        if on[i]:
            hi = i
    return float(MEL_CENTERS_HZ[lo]), float(MEL_CENTERS_HZ[hi]), float(MEL_CENTERS_HZ[p])


def window_metrics(lm: np.ndarray, y: np.ndarray, t0: float, t1: float, floor_db: np.ndarray) -> dict:
    """Quality / signal metrics of one analysis window.

    floor_db: per-mel-band noise floor of the whole recording (20th percentile over time).
    """
    a, b = int(t0 * 100), max(int(t1 * 100), int(t0 * 100) + 1)
    seg = lm[a:b]
    ys = y[int(t0 * SR_VIEW): int(t1 * SR_VIEW)]
    if seg.size == 0 or ys.size == 0:
        return {"rms_dbfs": -120.0, "snr_db": 0.0, "flatness": 1.0, "low_ratio": 0.0, "clip_frac": 0.0,
                "f_low": None, "f_high": None, "peak_hz": None, "active_frac": 0.0}
    rms = float(np.sqrt(np.mean(ys ** 2)) + 1e-12)
    excess = seg - floor_db[None, :]  # dB above the recording's own floor
    band_ex = np.percentile(excess, 90, axis=0)  # how strongly each band rises above floor
    snr = float(np.max(np.convolve(band_ex, np.ones(5) / 5, mode="same")))
    pw = 10 ** (seg / 10.0)
    gm = np.exp(np.mean(np.log(pw + 1e-12), axis=1))
    am = np.mean(pw, axis=1) + 1e-12
    flat = float(np.median(gm / am))
    lowband = MEL_CENTERS_HZ < 600
    low_ratio = float(np.sum(pw[:, lowband]) / (np.sum(pw) + 1e-12))
    clip = float(np.mean(np.abs(ys) > 0.99))
    f_low, f_high, peak = dominant_band(seg, floor_db) if band_ex.max() > 6.0 else (None, None, None)
    frame_ex = np.max(excess, axis=1)
    return {"rms_dbfs": round(20 * np.log10(rms), 2), "snr_db": round(snr, 2), "flatness": round(flat, 4),
            "low_ratio": round(low_ratio, 4), "clip_frac": round(clip, 5), "f_low": f_low, "f_high": f_high,
            "peak_hz": peak, "active_frac": round(float(np.mean(frame_ex > 8.0)), 3)}


def refine_bounds(lm: np.ndarray, floor_db: np.ndarray, t0: float, t1: float, f_low, f_high) -> tuple[float, float]:
    """Tighten an event's time bounds to frames whose in-band energy rises above the floor."""
    a, b = int(t0 * 100), int(t1 * 100)
    seg = lm[a:b]
    if seg.size == 0:
        return t0, t1
    if f_low is not None and f_high is not None:
        band = (MEL_CENTERS_HZ >= f_low) & (MEL_CENTERS_HZ <= f_high)
    else:
        band = np.ones(lm.shape[1], bool)
    ex = (seg[:, band] - floor_db[None, band]).max(axis=1)
    on = np.where(ex > 8.0)[0]
    if len(on) == 0:
        return t0, t1
    return round(t0 + on[0] / 100.0, 2), round(t0 + (on[-1] + 1) / 100.0, 2)


def render_spectrogram_png(lm: np.ndarray, path, vmin: float | None = None, vmax: float | None = None) -> dict:
    """Write the log-mel spectrogram as an 8-bit PNG using Canopy's perceptual ramp.

    Rows: mel bins, high frequencies on top. Columns: 10 ms frames.
    """
    from PIL import Image

    if vmax is None:
        vmax = float(np.percentile(lm, 99.7))
    if vmin is None:
        vmin = max(vmax - 70.0, float(np.percentile(lm, 40)))
    z = np.clip((lm - vmin) / (vmax - vmin), 0, 1).T[::-1]  # (mels, frames)
    # graphite -> deep moss -> fern -> warm paper; monotonic in lightness
    stops = np.array([
        [0.00, 11, 16, 15], [0.30, 20, 38, 33], [0.55, 52, 92, 74],
        [0.78, 143, 196, 151], [0.92, 214, 232, 205], [1.00, 248, 246, 234]], dtype=np.float32)
    out = np.zeros(z.shape + (3,), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(z, stops[:, 0], stops[:, c + 1])
    img = Image.fromarray(out.astype(np.uint8), "RGB")
    img.save(path, compress_level=4)
    return {"vmin_db": round(vmin, 1), "vmax_db": round(vmax, 1), "width": img.width, "height": img.height}


def mel_ticks() -> list[dict]:
    ticks = []
    for f in (250, 500, 1000, 2000, 4000, 8000, 12000):
        ticks.append({"hz": f, "frac": round((mel_index_of_hz(f) + 1) / (N_MELS + 1), 4)})
    return ticks
