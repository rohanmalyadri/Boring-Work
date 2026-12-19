#!/usr/bin/env bash
# Canopy — one command to set up, reproduce and serve.
#
#   ./run.sh            serve the already-built study on http://127.0.0.1:8000
#   ./run.sh setup      create .venv, install Python + frontend dependencies, build the UI
#   ./run.sh data       fetch the public sample data (iNaturalist, ESC-50, LILA SWG)
#   ./run.sh pipeline   audit -> audio -> images -> build -> evaluate (CPU; ~1-2 h on 4 cores)
#   ./run.sh test       run the test suite
#
# Nothing here uploads data anywhere. Model weights are downloaded from their public sources
# on first use (BirdNET+ from Zenodo, Audio-MAE and BioCLIP 2 from Hugging Face,
# MegaDetector v6 from Zenodo).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
PY="$ROOT/.venv/bin/python"
export CANOPY_THREADS="${CANOPY_THREADS:-4}"
export HF_HOME="${HF_HOME:-$ROOT/models_cache/hf}"

case "${1:-serve}" in
  setup)
    python3 -m venv .venv
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install -r backend/requirements.txt
    # MegaDetector runs in its own environment (ultralytics pins its own torch build)
    python3 -m venv .venv-md && .venv-md/bin/pip install ultralytics
    mkdir -p models_cache/megadetector
    [ -f models_cache/megadetector/MDV6-yolov10-c.pt ] || curl -sSL -o models_cache/megadetector/MDV6-yolov10-c.pt \
      "https://zenodo.org/records/15398270/files/MDV6-yolov10-c.pt?download=1"
    (cd frontend && npm ci && npx vite build)
    ;;
  data)
    "$PY" data_tools/fetch_inat.py
    "$PY" data_tools/fetch_esc50.py
    "$PY" data_tools/fetch_lila_swg.py
    "$PY" data_tools/fetch_taxonomy.py
    "$PY" data_tools/build_manifest.py
    ;;
  pipeline)
    cd backend
    "$PY" -m canopy.cli audit
    "$PY" -m canopy.cli process-audio --threads "$CANOPY_THREADS"
    "$PY" -m canopy.cli process-images
    "$PY" -m canopy.cli build
    "$PY" -m canopy.cli evaluate
    "$PY" -m canopy.report
    "$PY" -m canopy.ecology
    ;;
  test)
    cd backend && "$PY" -m pytest -q
    ;;
  serve)
    [ -d frontend/dist ] || (cd frontend && npm ci && npx vite build)
    cd backend && exec "$PY" -m canopy.cli serve --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
    ;;
  *)
    sed -n '2,12p' "$0"; exit 1;;
esac
