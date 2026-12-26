#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# AgroTech Precision Diagnostic Engine - launcher
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")"

echo
echo "============================================================"
echo " AgroTech Precision Diagnostic Engine"
echo "============================================================"
echo

if [ ! -f "models/model_bundle.joblib" ]; then
  echo "[1/2] No trained model bundle found. Training now..."
  echo "      This builds the six-source master dataset and fits all"
  echo "      three model heads. It takes a couple of minutes."
  echo
  python -m scripts.train
else
  echo "[1/2] Trained model bundle found."
fi

echo
echo "[2/2] Starting the Streamlit dashboard..."
echo "      Open http://localhost:8501 in your browser."
echo "      Press Ctrl+C to stop."
echo
exec python -m streamlit run app.py
