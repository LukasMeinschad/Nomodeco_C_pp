import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# bmatrix.py (Python reference) lives in the repo root, the compiled module in build/,
# the helpers in python/.
for p in (ROOT, ROOT / "build", ROOT / "python"):
    sys.path.insert(0, str(p))
