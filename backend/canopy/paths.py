"""Where Canopy reads and writes. One place, so the desktop app can point everything at a user folder.

CANOPY_HOME   folder holding data/ (manifests, raw media, work) and models_cache/; defaults to the repository.
CANOPY_DIST   built web interface; defaults to frontend/dist in the repository, or the bundled copy when frozen.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ["CANOPY_HOME"]).resolve() if os.environ.get("CANOPY_HOME") else _REPO
WORK = ROOT / "data" / "work"
CACHE = ROOT / "models_cache"
_bundled = Path(getattr(sys, "_MEIPASS", "")) / "frontend_dist" if getattr(sys, "frozen", False) else None
DIST = Path(os.environ["CANOPY_DIST"]) if os.environ.get("CANOPY_DIST") else (_bundled or _REPO / "frontend" / "dist")
