"""Bundle the Canopy server and the built web interface into one folder with PyInstaller.

    python packaging/build_server.py            ->  desktop/server/canopy-server[.exe] + its libraries

Run from the repository root after `npm run build` in frontend/. Torch and the analysis models are left out
on purpose (see README, Desktop app).
"""
import os
import shutil
import sys
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parents[1]
dist = ROOT / "frontend" / "dist"
if not (dist / "index.html").exists():
    sys.exit("Build the interface first: cd frontend && npm ci && npm run build")
out = ROOT / "desktop" / "server"
shutil.rmtree(out, ignore_errors=True)
sep = os.pathsep
PyInstaller.__main__.run([
    str(ROOT / "packaging" / "server_entry.py"),
    "--name", "canopy-server", "--onedir", "--noconfirm", "--clean",
    "--distpath", str(ROOT / "build" / "pyi-dist"), "--workpath", str(ROOT / "build" / "pyi-work"),
    "--specpath", str(ROOT / "build"),
    "--paths", str(ROOT / "backend"),
    "--add-data", f"{dist}{sep}frontend_dist",
    "--collect-submodules", "canopy",
    "--collect-submodules", "uvicorn",
    "--hidden-import", "sklearn.cluster", "--hidden-import", "sklearn.decomposition",
    "--hidden-import", "sklearn.isotonic", "--hidden-import", "sklearn.linear_model",
    "--hidden-import", "sklearn.preprocessing", "--hidden-import", "multipart",
    *sum([["--exclude-module", m] for m in ("torch", "torchaudio", "timm", "open_clip", "onnxruntime", "umap",
                                             "matplotlib", "ultralytics", "IPython", "tkinter",
                                             "numba", "llvmlite", "pyarrow", "pynndescent")], []),
])
shutil.move(str(ROOT / "build" / "pyi-dist" / "canopy-server"), str(out))
print("bundled server:", out)
