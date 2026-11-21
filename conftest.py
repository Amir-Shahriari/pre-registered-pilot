"""Put the vendored thesis code and this repo's package first on sys.path for every test."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
for _p in (ROOT / "vendor" / "thesis_scripts", ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
