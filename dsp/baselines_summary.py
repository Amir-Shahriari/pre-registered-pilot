"""Amendment 12 registered summary (prereg/amendments/2026-12-06_baselines_pilot.md), run once.

  python -m dsp.baselines_summary     (once, from a clean tree, after the units are committed)

An implementation pilot. Every number is descriptive: there are no hypothesis tests, and the reach
numbers are not used for any confirmatory claim. Cells: F2 at d = 32 (seeds 180-189) and F3 at
d = 16 (seeds 200-209), L = 2. Arms: B1 RLPD-GE, B2 RLPD-FR, B3 JSRL, and A3, A4 as references.

Registered checks, per baseline arm:
  (a) completes: all 20 units of the arm (10 per cell) exist as clean experiment units of the
      registration in force, each with one evaluation per training iteration (100), listed in its
      cell's manifest with its weights file;
  (b) learns: the arm's mean primary reach (held-out reach, mean over iterations 91-100) is above
      0.10 in at least one cell;
  (c) cost: train_s summed over the arm's 20 units divided by A4's over the same 20 (seed, cell)
      pairs (pooled ratio); also per cell;
  (d) not degenerate: in at least one cell the arm's cell-mean held-out reach curve exceeds 0.01 at
      some evaluation AND its mean primary reach is at least 0.01 (it did not collapse to 0).
Decision (fixed before running): the arm enters the Paper 1 plan if (a), (b) and (d) pass and the
pooled cost ratio is at most 3.0; otherwise it is reported as tried and excluded, with the reason.
RLPD enters with each content (GE, FR) whose arm passes; JSRL with B3.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import yaml

from dsp import ROOT, analysis, stack
from dsp import followup as fu

AMENDMENT = "prereg/amendments/2026-12-06_baselines_pilot.md"
NOTES = "prereg/amendments/2026-12-06_baselines_pilot_notes.md"
CELLS = {"F2": ("configs/baselines_pilot_f2.yaml", 32, tuple(range(180, 190))),
         "F3": ("configs/baselines_pilot_f3.yaml", 16, tuple(range(200, 210)))}
INSTANCES = {"F2": "results/baselines_pilot_f2/instances.json", "F3": "results/baselines_pilot_f3/instances.json"}
MANIFESTS = {"F2": "results/baselines_pilot_f2/units.sha256", "F3": "results/baselines_pilot_f3/units.sha256"}
A3, A4 = "A3_goal_adjacent", "A4_full_route"
BASELINES = ("B1_rlpd_goal_entering", "B2_rlpd_full_route", "B3_jsrl")
ARMS = (A3, A4) + BASELINES
LABEL = {A3: "A3 goal-entering (reference)", A4: "A4 full route (reference)", "B1_rlpd_goal_entering": "RLPD-GE",
         "B2_rlpd_full_route": "RLPD-FR", "B3_jsrl": "JSRL"}
N_ITER = 100
FLOOR = 0.10            # check (b)
DEGENERATE = 0.01       # check (d)
MAX_COST = 3.0          # decision rule
OUT = ROOT / "results" / "baselines_pilot"


def manifest(path: str) -> dict[str, str]:
    out = {}
    p = ROOT / path
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            out[name.strip().lstrip("*")] = h
    return out


def load_cell(fam: str, registered: dict) -> tuple[dict, dict]:
    """{(seed, arm): unit} of the units that pass check (a)'s per-unit conditions, and a record of
    each unit that is missing or fails one (with the reason)."""
    cfg_path, D, seeds = CELLS[fam]
    cfg = yaml.safe_load(open(ROOT / cfg_path))
    folder = ROOT / "results" / cfg["results_dir"]
    man = manifest(MANIFESTS[fam])
    insts = {i["seed_index"]: i for i in json.loads((ROOT / INSTANCES[fam]).read_text())["instances"]}
    ok, bad = {}, {}
    for s in seeds:
        for arm in ARMS:
            p = folder / "units" / f"d{D}" / f"s{s}_{arm}.json"
            rel = p.relative_to(ROOT).as_posix()
            why = None
            if not p.exists():
                why = "missing"
            elif stack.sha256_file(p) != man.get(rel):
                why = "not in the manifest or differs from it"
            else:
                u = json.loads(p.read_text())
                row = u["row"]
                wp = p.with_name(u.get("weights_file", ""))
                if u["mode"] != "experiment" or u["stack"]["git_dirty"]:
                    why = "not a clean experiment unit"
                elif u["prereg"] != registered or u["config_sha256"] != registered[cfg_path]:
                    why = "not the registration in force"
                elif (row["arm"], int(row["seed"]), int(row["target_diameter"])) != (arm, s, D):
                    why = "row does not match its file"
                elif json.dumps(u["instance"], sort_keys=True) != json.dumps(insts[s], sort_keys=True):
                    why = "instance differs from the registered instance file"
                elif len(row["curve"]) != N_ITER or [c["iterations"] for c in row["curve"]] != list(range(1, N_ITER + 1)):
                    why = f"{len(row['curve'])} evaluations, expected {N_ITER}"
                elif not u.get("weights_file") or man.get(wp.relative_to(ROOT).as_posix()) != u.get("weights_sha256"):
                    why = "weights file missing from the manifest or its hash differs"
                elif row["device_used"].split(":")[0] != cfg["device"]:
                    why = f"device {row['device_used']}"
                if why is None:
                    ok[(s, arm)] = u
            if why is not None:
                bad[f"s{s}_{arm}"] = why
    for s in seeds:                                   # the references must be complete
        for arm in (A3, A4):
            if (s, arm) not in ok:
                raise SystemExit(f"{fam} seed {s} {arm}: {bad.get(f's{s}_{arm}')}: the references are incomplete")
    return ok, bad


def measure(cells: dict) -> dict:
    """Per (cell, arm): primary reach per seed, the cell-mean held-out curve, train_s and wall_s
    per seed, training reach by iteration, and arm-specific records."""
    m = {}
    for fam, (units, _bad) in cells.items():
        seeds = CELLS[fam][2]
        for arm in ARMS:
            us = {s: units[(s, arm)] for s in seeds if (s, arm) in units}
            if not us:
                continue
            rows = {s: analysis.prepare(u["row"], N_ITER) for s, u in us.items()}
            curve = np.mean([[c["heldout_reach_rate"] for c in u["row"]["curve"]] for u in us.values()], axis=0)
            rec = {"seeds": sorted(us), "primary_reach": {s: rows[s]["primary_reach"] for s in us},
                   "curve_mean": curve.tolist(),
                   "train_s": {s: float(u["row"]["train_s"]) for s, u in us.items()},
                   "wall_s": {s: float(u["wall_s"]) for s, u in us.items()},
                   "train_reach_mean": np.mean([u["row"]["train_reach_by_iteration"] for u in us.values()], axis=0).tolist(),
                   "units_never_above_zero": int(sum(max(c["heldout_reach_rate"] for c in u["row"]["curve"]) == 0
                                                     for u in us.values())),
                   "grad_steps_total": {s: int(u["row"]["grad_steps_total"]) for s, u in us.items()}}
            if arm == "B3_jsrl":
                j = {s: u["row"]["jsrl"] for s, u in us.items()}
                rec["jsrl"] = {"h1": {s: v["h1"] for s, v in j.items()},
                               "final_h": {s: v["final_h"] for s, v in j.items()},
                               "reached_h0": int(sum(v["final_h"] == 0 for v in j.values())),
                               "iteration_reached_h0": {s: (v["advanced_at"][-1] + 1 if v["final_h"] == 0 else None)
                                                        for s, v in j.items()},
                               "mean_h_by_iteration": np.mean([v["h_by_iteration"] for v in j.values()], axis=0).tolist(),
                               "mean_guide_share_by_iteration":
                                   np.mean([v["guide_share_by_iteration"] for v in j.values()], axis=0).tolist()}
            if arm in BASELINES[:2] or arm in (A3, A4):
                d = [u["row"]["demo"] for u in us.values()]
                rec["expert_share_of_batches"] = float(np.mean([x["expert_sampled"] / max(1, 64 * x["batches_sampled"])
                                                                for x in d]))
                rec["final_demo_pool"] = float(np.mean([x["final_expert_pool"] for x in d]))
            m[(fam, arm)] = rec
    return m


def boot_ci(x: np.ndarray, rng, n: int = 10_000) -> list[float]:
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def analyse(cells: dict, m: dict) -> dict:
    rng = np.random.default_rng(20261206)
    table, checks, decisions = {}, {}, {}
    for (fam, arm), r in m.items():
        pr = np.array([r["primary_reach"][s] for s in r["seeds"]])
        a4 = m[(fam, A4)]
        common = [s for s in r["seeds"] if s in a4["train_s"]]
        table[f"{fam}|{arm}"] = {
            "cell": fam, "arm": arm, "units": len(r["seeds"]), "mean_reach": float(pr.mean()),
            "reach_ci95_bootstrap": boot_ci(pr, rng) if len(pr) > 1 else None,
            "mean_train_s": float(np.mean(list(r["train_s"].values()))),
            "mean_wall_s": float(np.mean(list(r["wall_s"].values()))),
            "cost_ratio_vs_A4": float(sum(r["train_s"][s] for s in common) / sum(a4["train_s"][s] for s in common)),
            "diff_vs_A4_mean": float(np.mean([r["primary_reach"][s] - a4["primary_reach"][s] for s in common])),
            "diff_vs_A3_mean": float(np.mean([r["primary_reach"][s] - m[(fam, A3)]["primary_reach"][s]
                                              for s in common if s in m[(fam, A3)]["primary_reach"]])),
            "units_never_above_zero": r["units_never_above_zero"]}
    for arm in BASELINES:
        bad = {fam: {k: v for k, v in cells[fam][1].items() if k.endswith(arm)} for fam in CELLS}
        n_ok = sum(len(m[(fam, arm)]["seeds"]) if (fam, arm) in m else 0 for fam in CELLS)
        a = n_ok == sum(len(CELLS[f][2]) for f in CELLS)
        reach = {fam: table[f"{fam}|{arm}"]["mean_reach"] for fam in CELLS if f"{fam}|{arm}" in table}
        b = any(v > FLOOR for v in reach.values())
        num = den = 0.0
        for fam in CELLS:
            if (fam, arm) in m:
                for s, t in m[(fam, arm)]["train_s"].items():
                    num += t
                    den += m[(fam, A4)]["train_s"][s]
        cost = num / den if den else None
        d = any(max(m[(fam, arm)]["curve_mean"]) > DEGENERATE and reach[fam] >= DEGENERATE
                for fam in CELLS if (fam, arm) in m)
        reasons = [txt for ok, txt in ((a, "(a) not every unit completed"), (b, "(b) mean reach not above 0.10 in any cell"),
                                       (d, "(d) degenerate learning curves"),
                                       (cost is not None and cost <= MAX_COST, f"cost {cost:.2f}x A4 > {MAX_COST}x" if cost else "no cost"))
                   if not ok]
        checks[arm] = {"a_completes": a, "a_failures": bad, "b_learns": b, "b_mean_reach_by_cell": reach,
                       "c_cost_ratio_pooled": cost, "d_not_degenerate": d}
        decisions[arm] = {"enters_paper1": not reasons, "reasons": reasons}
    return {"table": table, "checks": checks, "decisions": decisions,
            "per_arm": {f"{fam}|{arm}": r for (fam, arm), r in m.items()}}


def summary(doc: dict) -> str:
    L = ["# Amendment 12: baselines implementation pilot, registered summary", "",
         "Descriptive only; no hypothesis tests. Primary reach = held-out reach, mean over iterations 91-100.", "",
         "| cell | arm | units | mean reach [95% bootstrap] | − A4 | − A3 | train s/unit | cost × A4 |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in doc["table"].items():
        ci = r["reach_ci95_bootstrap"]
        L.append(f"| {r['cell']} | {LABEL[r['arm']]} | {r['units']} | {r['mean_reach']:.3f}"
                 f" [{ci[0]:.3f}, {ci[1]:.3f}] | {r['diff_vs_A4_mean']:+.3f} | {r['diff_vs_A3_mean']:+.3f} |"
                 f" {r['mean_train_s']:.0f} | {r['cost_ratio_vs_A4']:.2f} |")
    L += ["", "| baseline | (a) completes | (b) reach > 0.10 in a cell | (c) cost × A4 (pooled) | (d) not degenerate | decision |",
          "|---|---|---|---|---|---|"]
    for arm, c in doc["checks"].items():
        dec = doc["decisions"][arm]
        L.append(f"| {LABEL[arm]} | {c['a_completes']} | {c['b_learns']} | "
                 f"{c['c_cost_ratio_pooled']:.2f} | {c['d_not_degenerate']} | "
                 f"{'enters Paper 1' if dec['enters_paper1'] else 'excluded: ' + '; '.join(dec['reasons'])} |")
    j = {k: v["jsrl"] for k, v in doc["per_arm"].items() if "jsrl" in v}
    if j:
        L += ["", "JSRL curriculum: " + "; ".join(f"{k.split('|')[0]}: {v['reached_h0']} of 10 units reached h = 0"
                                                 for k, v in j.items())]
    return "\n".join(L) + "\n"


def run(registered: dict) -> dict:
    if (OUT / "analysis.json").exists():
        raise SystemExit(f"{OUT / 'analysis.json'} exists: the registered summary runs once")
    cells = {fam: load_cell(fam, registered) for fam in CELLS}
    m = measure(cells)
    doc = {"meta": {**fu._meta(registered), "manifests": MANIFESTS, "instances": INSTANCES,
                    "unit_failures": {fam: cells[fam][1] for fam in CELLS}},
           **analyse(cells, m)}
    OUT.mkdir(parents=True, exist_ok=True)
    return fu._write(OUT, doc, summary)


def main() -> None:
    from dsp import run as driver
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered summary from a dirty tree; commit first")
    registered = driver.check_preregistered((AMENDMENT, NOTES, "dsp/baselines.py", "dsp/arms.py",
                                             "dsp/baselines_summary.py", *(c[0] for c in CELLS.values()),
                                             *INSTANCES.values()))
    print(summary(run(registered)))


if __name__ == "__main__":
    main()
