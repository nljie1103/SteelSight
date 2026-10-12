"""Verify the local SteelSight model and installed Python dependencies."""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
MODEL = ROOT / "trained_models" / "steel_resnet18_best.pth"
CONFIG = ROOT / "trained_models" / "steel_resnet18_config.json"
DATA = ROOT / "NEU-CLS"

print("SteelSight 2.0 / Local health check")
print("Python:", sys.executable)
print("Project directory:", ROOT)
print("Model:", "OK" if MODEL.is_file() else "MISSING", MODEL)
print("Configuration:", "OK" if CONFIG.is_file() else "MISSING")
print("Dataset:", "OK" if DATA.is_dir() else "NOT FOUND (optional for uploads)")

try:
    import streamlit, plotly, reportlab, torch, torchvision
    print("Streamlit:",streamlit.__version__)
    print("Torch:",torch.__version__)
    print("Torchvision:",torchvision.__version__)
    print("Plotly:",plotly.__version__)
    print("ReportLab:",reportlab.Version)
except ImportError as exc:
    print("ERROR: Missing dependencies:",exc)
    raise SystemExit(2)

if not MODEL.is_file() or not CONFIG.is_file():
    raise SystemExit("ERROR: Copy the already trained model files into Project5/trained_models (not web).")

from steel_core import load_model_bundle
try:
    bundle = load_model_bundle(MODEL,CONFIG)
except Exception as exc:
    print("ERROR: Model load failed:",type(exc).__name__,str(exc))
    raise SystemExit(3)

print("Class order:",bundle["classes"])
print("Validation accuracy:",f"{bundle['validation_accuracy']:.2%}")
print("Model load: OK")
print("Ready to start: python -m streamlit run web/app.py")
