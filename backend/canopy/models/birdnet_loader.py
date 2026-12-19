"""Load BirdNET models (birdnet-team/birdnet, MIT code; BirdNET+ V3.0 weights Apache-2.0).

Some proxies refuse python-requests downloads from Zenodo while curl succeeds, so the
first download is routed through curl. Once cached, models load fully offline.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("BIRDNET_APP_DATA", str(ROOT / "models_cache" / "birdnet"))


def _patch_downloads() -> None:
    from birdnet.utils import downloads as d

    if getattr(d, "_canopy_patched", False) or not shutil.which("curl"):
        return

    def _curl_once(url, file_path, *, download_size=None, description=None, attempt=1, reporter=None):
        tmp = Path(str(file_path) + ".curl.tmp")
        subprocess.run(["curl", "-sSL", "--fail", "-m", "1800", "-o", str(tmp), url], check=True)
        tmp.replace(file_path)
        return Path(file_path).stat().st_size

    d._download_file_once = _curl_once
    d._canopy_patched = True


def load_acoustic(version: str = "3.0"):
    import birdnet

    _patch_downloads()
    if version == "2.4":
        return birdnet.load("acoustic", "2.4", "tf", library="litert")
    return birdnet.load("acoustic", version, "onnx")


def load_geo(version: str = "4.0"):
    import birdnet

    _patch_downloads()
    return birdnet.load("geo", version, "onnx")
