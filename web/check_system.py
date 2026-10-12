"""Check SteelSight 3.1 dependencies and all available trained models."""
from pathlib import Path
import sys

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path.insert(0,str(WEB))
print("SteelSight 3.1 / Local self-check")
print("Python:",sys.executable)
for module in ("streamlit","torch","torchvision","pandas","numpy","plotly","reportlab","sklearn"):
    try:
        imported=__import__(module)
        print(f"  {module}: OK ({getattr(imported, '__version__', 'installed')})")
    except ImportError as err:
        print(f"  {module}: MISSING ({err})")
        raise SystemExit(2)
from steel_core import load_model_bundle
ready=0
for arch in ("resnet18","cnn","vgg19"):
    mp=ROOT/"trained_models"/f"steel_{arch}_best.pth"
    cp=ROOT/"trained_models"/f"steel_{arch}_config.json"
    if not mp.exists():
        print(f"  {arch}: Not trained (web still works if another model is available)")
        continue
    try:
        model=load_model_bundle(mp,cp)
        ready+=1
        print(f"  {arch}: OK | classes={model['classes']} | val={model['validation_accuracy']:.2%}")
    except Exception as err:
        print(f"  {arch}: BROKEN: {err}")
        raise SystemExit(3)
print(f"Available: {ready}/3 models")
if not ready:
    print("No trained models available yet. Open the Training Center in the web UI.")
from training_manager import list_jobs
print("Training center available, previous jobs:", len(list_jobs()))
print("Web ready: python -m streamlit run web/app.py")
