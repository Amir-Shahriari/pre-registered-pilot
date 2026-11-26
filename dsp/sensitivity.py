"""Amendment 3 (secondary, descriptive): F3 at the thesis perturbation rates.

  python -m dsp.sensitivity        (once, after the main F3 units and the sensitivity units exist)

The question is whether F3's A3 vs A4 reading depends on halving the perturbation rates. On the
selected seeds, each with the same instance and training seed in both designs, at d = 16 and 48:
- at the thesis rates: arm means, the A3 - A4 difference (paired t, 95% CI) and its TOST at
  margin 0.10 (unadjusted);
- at half the rates (the main F3 units of the same seeds and arms): the A3 - A4 difference;
- the change in the A3 - A4 difference (thesis minus half), paired by seed;
- each arm's change in reach (thesis minus half).
No multiplicity correction and no confirmatory claim.

Amendment 4 adds, at each d:
- a reading: "halving supported" (equivalent, and the change's 95% CI includes 0), "dependent on
  the perturbation rate", or "uninformative (both arms below 0.10)" when neither arm's mean reach
  at the thesis rates reaches FLOOR (the TOST margin): there, equivalence holds almost by
  construction;
- how often the training query is solvable at each rate (query_solvability.json, topology only).
The main F3 units ran under the registration at c82d53b; dsp.report.check_units accepts them
through prereg/accepted_prior.yaml.

Before reading any outcome the runner checks:
- every sensitivity unit and every main F3 unit, as dsp.report.check_units does (experiment
  mode, the registration in force, a clean tree, the registered device);
- that each pair used the same instance.
It writes results/stage_b_f3_thesis/analysis.json and analysis_summary.md, and refuses to run
twice.
"""
from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import yaml

from dsp import ROOT, analysis, report
from dsp.analysis import MARGIN, paired_t, tost_paired

CFG = "configs/stage_b_f3_thesis.yaml"
MAIN_CFG = "configs/stage_b_f3.yaml"
ARMS = ("A3_goal_adjacent", "A4_full_route")
FLOOR = MARGIN          # amendment 4: below this mean reach for both arms, the reading is uninformative
SOLVABILITY = "results/stage_b_f3_thesis/query_solvability.json"   # amendment 4, topology only
SAME_INSTANCE_KEYS = ("geonameid", "centre", "R", "graph", "weight_seed", "start", "goal", "calibration")


def reach_table(rows: list[dict]) -> dict:
    """{(D, arm): {seed: primary_reach}}"""
    t: dict = {}
    for r in rows:
        t.setdefault((int(r["target_diameter"]), r["arm"]), {})[int(r["seed"])] = float(r["primary_reach"])
    return t


def compare(thesis: dict, half: dict, diameters, seeds) -> dict:
    out = {}
    for D in diameters:
        th = {a: np.array([thesis[(D, a)][s] for s in seeds]) for a in ARMS}
        hf = {a: np.array([half[(D, a)][s] for s in seeds]) for a in ARMS}
        d_th = th[ARMS[0]] - th[ARMS[1]]
        d_hf = hf[ARMS[0]] - hf[ARMS[1]]
        tost = tost_paired(d_th)
        change = paired_t(d_th - d_hf)
        equivalent = bool(tost["p_tost"] < analysis.ALPHA)
        out[D] = {"n": len(seeds),
                  "thesis": {"mean_A3": float(th[ARMS[0]].mean()), "mean_A4": float(th[ARMS[1]].mean()),
                             "A3_minus_A4": paired_t(d_th), "tost": tost,
                             "equivalent_unadjusted": equivalent},
                  "half": {"mean_A3": float(hf[ARMS[0]].mean()), "mean_A4": float(hf[ARMS[1]].mean()),
                           "A3_minus_A4": paired_t(d_hf)},
                  "change_in_A3_minus_A4": change,
                  "arm_change_thesis_minus_half": {a: paired_t(th[a] - hf[a]) for a in ARMS},
                  "reading": reading(equivalent, change["ci95"],
                                     max(float(th[ARMS[0]].mean()), float(th[ARMS[1]].mean())))}
    return out


def reading(equivalent: bool, change_ci95, top_mean: float) -> dict:
    """Amendment 3's reading with amendment 4's floor guard: when both arms' mean reach at the
    thesis rates is below FLOOR (the TOST margin), their difference is inside the margin almost
    by construction, so equivalence there says nothing about the halving."""
    includes_0 = bool(change_ci95[0] <= 0.0 <= change_ci95[1])
    floor = bool(top_mean < FLOOR)
    supported = equivalent and includes_0 and not floor
    label = ("uninformative (both arms below 0.10)" if floor
             else "halving supported" if supported else "dependent on the perturbation rate")
    return {"equivalent": equivalent, "change_ci_includes_0": includes_0, "floor": floor,
            "halving_supported": supported, "label": label}


def _rows(folder: pathlib.Path, seeds: set[int], diameters) -> tuple[list[dict], dict]:
    rows, insts = [], {}
    for D in diameters:
        for s in sorted(seeds):
            for a in ARMS:
                u = json.loads(report.unit_path(folder, D, s, a).read_text())
                r = analysis.prepare(u["row"], int(u["config"]["train"]["n_iterations"]))
                rows.append(r)
                insts[(D, s, a)] = {k: u["instance"][k] for k in SAME_INSTANCE_KEYS}
    return rows, insts


def summary_markdown(doc: dict) -> str:
    f, ci = report._f, report._ci
    L = ["# Stage B, F3 at the thesis perturbation rates (amendment 3, secondary)", "",
         f"Analysed {doc['meta']['analysed_utc']} at commit {doc['meta'].get('git_commit', 'n/a')}; "
         f"{doc['meta']['n_seeds']} seeds (same instances and training seeds as the main F3 units). "
         "Primary metric per seed; unadjusted.", "",
         "| d | A3 / A4 at thesis rates | A3 - A4 [95% CI] | 90% CI | equivalent (±0.10, unadjusted) | "
         "A3 - A4 at half rates [95% CI] | change [95% CI] | reading (amendment 4 floor guard) |",
         "|---|---|---|---|---|---|---|---|"]
    for D, r in doc["comparison"].items():
        t, h, c = r["thesis"], r["half"], r["change_in_A3_minus_A4"]
        L.append(f"| {D} | {f(t['mean_A3'])} / {f(t['mean_A4'])} | {f(t['A3_minus_A4']['mean'])} "
                 f"{ci(t['A3_minus_A4']['ci95'])} | {ci(t['tost']['ci90'])} | "
                 f"{'yes' if t['equivalent_unadjusted'] else 'no'} | {f(h['A3_minus_A4']['mean'])} "
                 f"{ci(h['A3_minus_A4']['ci95'])} | {f(c['mean'])} {ci(c['ci95'])} | {r['reading']['label']} |")
    qs = doc.get("query_solvability")
    if qs:
        g = lambda s: f"{s['median']:.2f} [{s['min']:.2f}-{s['max']:.2f}], {s['n_below_0.10']} below 0.10"  # noqa: E731
        L += ["", f"Training query solvable: share of {qs['n_states']} perturbation states of the training "
              "stream (topology only, amendment 4); median [min-max] over the seeds.", "",
              "| d | thesis rates | half rates |", "|---|---|---|"]
        L += [f"| {D} | {g(s['thesis'])} | {g(s['half'])} |" for D, s in qs["summary"].items()]
    return "\n".join(L) + "\n"


def solvability_summary(per_instance: list[dict]) -> dict:
    """{D: {rate: median, min, max, n_below_0.10}} of the training-query solvable share."""
    out: dict = {}
    for D in sorted({int(r["D"]) for r in per_instance}):
        out[str(D)] = {}
        for rate in ("thesis", "half"):
            x = np.array([r[rate]["share"] for r in per_instance if int(r["D"]) == D])
            out[str(D)][rate] = {"median": float(np.median(x)), "min": float(x.min()),
                                 "max": float(x.max()), "n_below_0.10": int((x < 0.10).sum())}
    return out


def run(registered: dict, meta: dict) -> dict:
    cfg = yaml.safe_load(open(ROOT / CFG))
    main_cfg = yaml.safe_load(open(ROOT / MAIN_CFG))
    folder = ROOT / "results" / cfg["results_dir"]
    main_folder = ROOT / "results" / main_cfg["results_dir"]
    out = folder / "analysis.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the registered analysis runs once")
    units = report.check_units(folder, cfg, registered, CFG)
    main_units = report.check_units(main_folder, main_cfg, registered, MAIN_CFG)
    seeds = set(cfg["seeds"]["indices"])
    rows_th, inst_th = _rows(folder, seeds, cfg["diameters"])
    rows_hf, inst_hf = _rows(main_folder, seeds, cfg["diameters"])
    for k, v in inst_th.items():
        if v != inst_hf[k]:
            raise SystemExit(f"{k}: the sensitivity unit used another instance than the main F3 unit")
    comp = compare(reach_table(rows_th), reach_table(rows_hf), cfg["diameters"], sorted(seeds))
    solv = json.loads((ROOT / SOLVABILITY).read_text())
    doc = {"meta": {**meta, "units": units, "main_f3_units": main_units, "n_seeds": len(seeds),
                    "margin": MARGIN, "floor": FLOOR, "registered": registered,
                    "analysed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
           "comparison": comp,
           "query_solvability": {"file": SOLVABILITY, "n_states": solv["meta"]["n_states"],
                                 "summary": solv["summary"]}}
    text = json.dumps(doc, indent=1, default=report._jsonable)
    out.write_bytes(text.encode())
    doc = json.loads(text)
    (folder / "analysis_summary.md").write_bytes(summary_markdown(doc).encode("utf-8"))
    return doc


def main() -> None:
    from dsp import run as driver
    from dsp import stack
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    cfg = yaml.safe_load(open(ROOT / CFG))
    registered = driver.check_preregistered((CFG, cfg["instances_file"], MAIN_CFG,
                                             "results/stage_b_f3/instances.json", SOLVABILITY))
    meta = {"git_commit": stack.git_commit(), "git_dirty": False,
            "sha256sums_sha256": stack.sha256_file(ROOT / "prereg" / "SHA256SUMS")}
    print(summary_markdown(run(registered, meta)))


if __name__ == "__main__":
    main()
