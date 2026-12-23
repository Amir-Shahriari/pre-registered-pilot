"""Amendment 14: write the text summary that the registered analysis crashed on.

Reads results/paper1_a14/analysis.json (registered, run once, unchanged) and calls the registered
dsp.paper1_a14.summary on it, after giving e1.full_width_slope_a8 the field name summary() looks up
("ci", stored as "ci95"). No statistic is computed.

  python scripts/a14_summary.py    -> results/paper1_a14_posthoc/analysis_summary.md
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsp.paper1_a14 import summary  # noqa: E402

doc = json.loads((ROOT / "results/paper1_a14/analysis.json").read_text(encoding="utf-8"))
a8 = doc["e1"]["full_width_slope_a8"]
a8["ci"] = a8["ci95"]
note = ("Written after the registered analysis from its stored analysis.json, by scripts/a14_summary.py: "
        "the registered run crashed while formatting this text. No number was recomputed.\n\n")
out = ROOT / "results/paper1_a14_posthoc/analysis_summary.md"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes((note + summary(doc)).encode("utf-8"))
