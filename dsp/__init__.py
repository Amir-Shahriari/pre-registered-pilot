"""demo-signal-pilot: goal-reaching signal vs route knowledge in solver demonstrations.

Importing this package puts the vendored thesis code (src/qwarm, vendor/thesis_scripts) first on
sys.path and fixes the masked action space, which the thesis base module reads at import time.
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (ROOT / "vendor" / "thesis_scripts", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ["QWARM_MASK_VISITED"] = "1"
