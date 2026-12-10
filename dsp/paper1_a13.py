"""Amendment 13 (prereg/amendments/2026-12-10_paper1_confirmatory.md): Paper 1's confirmatory tests.

Every Delta here is A4 - A3 (full route minus goal-only; positive = full routes help). Stage A/B and
amendments 5-12 reported A3 - A4.

Data: held-out reach averaged over the last 10 iterations (the primary metric) of every unit.
- F2 d = 32, seeds 0-119: the new arms from configs/paper1_t12_f2.yaml; A3 and A4 are the registered
  stage B (seeds 0-59) and amendment 8 L = 2 (seeds 60-119) units, read only through their manifests.
- F3 d = 32, stage B's 60 places: training seed 1 is the place's stage B seed index (new arms from
  configs/paper1_t12_f3_s1.yaml; A3, A4 and A5 are stage B's units, read through their manifest);
  training seed 2 is index + 300 (every arm from configs/paper1_t12_f3_s2.yaml).
- T4: F3 d = 24 on stage B's places with an accepted ball, training seeds i and i + 300, 200 iterations.
- T5: DIMACS NY and BAY, d = 16 and 32, 120 balls per cell, one seed each.
Road cells are analysed by place: each place's value is the mean over its two training seeds.

Tests (section 4), each a two-sided 95% paired t (difference) and a TOST at 90% against its margin:
  T1 labelling     A4-1s - A4, cells F2 and F3 (place means), pooled by D3, margin 0.05
  T2 margin-off    (A4-m0 - A3-m0) - (A4 - A3), cells and pooling as T1, margin 0.05
  T4 roads d = 24  A4 - A3 per place, margin 0.07
  T5 DIMACS        A4 - A3 per ball, cells NY/BAY x d16/d32, margins 0.10 (d16) and 0.05 (d32), pooled
                   by D3 at the mean margin of the cells that enter
Pooling (D3): equal-weight mean of the per-cell means, SE sqrt(sum se_c^2) / k, Welch-Satterthwaite df.
Floor guard: a cell is on the floor when its reference arms A3 and A4 both average below 0.10. D9: a
pooled test drops floor cells and runs on the remaining cell(s), at the remaining cell's own margin
(one cell) or the mean of their margins (several), labelled; a test with every cell on the floor
(T4: its only cell) is uninformative and leaves the Holm family.
Holm runs over the informative tests among T1, T2, T4, T5, separately for the difference and the TOST
p-values; the four-way reading uses the Holm-adjusted p-values.
Secondary (descriptive, no test): A5-1s - A5 per cell; reach per arm and cell; IQM of each arm's reach
over its cells with a stratified bootstrap (seed 20261212); per-cell sign-flip p-values; the DIMACS
grid-likeness covariates per cell.

  python -m dsp.paper1_a13     (once, from a clean tree, after every unit exists)
"""
from __future__ import annotations

import copy
import json
import pathlib

import numpy as np
import yaml

from dsp import ROOT, report
from dsp import paper1_analysis as P
from dsp.followup import _meta, _write, analysis_sha256

A3, A4, A5 = "A3_goal_adjacent", "A4_full_route", "A5_matched_count"
A4_1S, A5_1S, A3_M0, A4_M0 = "A4_full_route_1s", "A5_matched_count_1s", "A3_goal_adjacent_m0", "A4_full_route_m0"
T12_ARMS = (A3, A4, A5, A4_1S, A5_1S, A3_M0, A4_M0)
SEED2_OFFSET = 300
FLOOR = 0.10
ALPHA = 0.05
BOOT_SEED = 20261212
MARGINS = {"T1": {"F2": 0.05, "F3": 0.05}, "T2": {"F2": 0.05, "F3": 0.05}, "T4": {"D24": 0.07},
           "T5": {"NY16": 0.10, "NY32": 0.05, "BAY16": 0.10, "BAY32": 0.05}}
OUT = ROOT / "results" / "paper1_a13"

CONFIGS = {"F2": "configs/paper1_t12_f2.yaml", "F3_s1": "configs/paper1_t12_f3_s1.yaml",
           "F3_s2": "configs/paper1_t12_f3_s2.yaml", "D24": "configs/paper1_roads_d24.yaml",
           "NY": "configs/paper1_dimacs_ny.yaml", "BAY": "configs/paper1_dimacs_bay.yaml"}
INSTANCES = {"F2": "results/followup_depth_f2/instances.json", "F3": "results/stage_b_f3/instances.json",
             "D24": "results/paper1_roads_d24/instances.json", "NY": "results/paper1_dimacs_ny/instances.json",
             "BAY": "results/paper1_dimacs_bay/instances.json"}
# registered units reused: (manifest, d, arms, seeds)
REUSED = {"F2_stage_b": ("results/stage_b_f2/units.sha256", 32, (A3, A4), range(0, 60)),
          "F2_a8_L2": ("results/followup_depth_f2_L2/units.sha256", 32, (A3, A4), range(60, 120)),
          "F3_stage_b": ("results/stage_b_f3/units.sha256", 32, (A3, A4, A5), range(0, 60))}

READING_TEXT = {
    "T1": {"equivalent": "return labels do not carry the advantage",
           "difference-": "return labels carry part of the advantage",
           "difference+": "one-step labels enlarge the advantage (direction not anticipated)",
           "small_difference": "a small label share, within the margin",
           "inconclusive": "inconclusive"},
    "T2": {"equivalent": "the margin loss does not carry the advantage",
           "difference-": "the margin loss carries part of the advantage",
           "difference+": "removing the margin loss enlarges the advantage (direction not anticipated)",
           "small_difference": "a small margin share, within the margin",
           "inconclusive": "inconclusive"},
    "T4": {"difference+": "counts for the prediction (full routes help on roads at d = 24)",
           "equivalent": "counts against the prediction (no advantage beyond the margin)",
           "difference-": "counts against the prediction (goal-only above full routes)",
           "small_difference": "a small difference within the margin",
           "inconclusive": "inconclusive"}}
READING_TEXT["T5"] = {**READING_TEXT["T4"],
                      "difference+": "counts for the prediction (full routes help on the DIMACS road graphs)"}


def place_of(seed: int) -> int:
    return seed - SEED2_OFFSET if seed >= SEED2_OFFSET else seed


# ---------------------------------------------------------------- statistics (pure)
def group_means(diff_by_unit: dict[int, float]) -> dict[int, float]:
    """Road cells: the mean over a place's training seeds (seed i and i + 300); other cells unchanged."""
    g: dict[int, list] = {}
    for s, v in diff_by_unit.items():
        g.setdefault(place_of(s), []).append(v)
    return {k: float(np.mean(v)) for k, v in sorted(g.items())}


def unit_diffs(cell: dict[str, dict[int, float]], plus: tuple[str, ...], minus: tuple[str, ...]) -> dict[int, float]:
    keys = None
    for arm in plus + minus:
        ks = set(cell[arm])
        if keys is not None and ks != keys:
            raise ValueError(f"arm {arm} covers other units than the rest")
        keys = ks
    return {s: sum(cell[a][s] for a in plus) - sum(cell[a][s] for a in minus) for s in sorted(keys)}


def cell_floor(cell: dict[str, dict[int, float]]) -> dict:
    m3 = float(np.mean(list(group_means(cell[A3]).values())))
    m4 = float(np.mean(list(group_means(cell[A4]).values())))
    return {"mean_A3": m3, "mean_A4": m4, "floor": P.is_floor(m3, m4, FLOOR)}


def run_test(name: str, diffs: dict[str, dict[int, float]], floors: dict[str, bool]) -> dict:
    """One confirmatory test over its cells (per-group differences), with the floor rule and D9."""
    margins = MARGINS[name]
    live = [c for c in diffs if not floors[c]]
    out = {"cells": {c: {"n": len(diffs[c]), "floor": floors[c], "margin": margins[c],
                         **P.paired_difference(list(diffs[c].values()), ALPHA)} for c in diffs},
           "cells_used": live}
    if not live:
        return {**out, "label": "uninformative (floor)", "informative": False, "p_diff": None, "p_tost": None}
    dropped = [c for c in diffs if floors[c]]
    note = f" ({', '.join(dropped)} below the floor)" if dropped else ""
    if len(live) == 1:
        c = live[0]
        v = list(diffs[c].values())
        d = P.paired_difference(v, ALPHA, signflip=False)
        t = P.tost(v, margins[c], ALPHA)
        res = {"mean": d["mean"], "se": d["se"], "df": d["df"], "p": d["p"], "ci": d["ci"], "tost": t,
               "margin": margins[c]}
        label = (f"single cell {c}, margin {margins[c]:g}{note}" if len(diffs) > 1 else f"cell {c}")
    else:
        m = float(np.mean([margins[c] for c in live]))
        res = {**P.pool_cells({c: list(diffs[c].values()) for c in live}, m, ALPHA), "margin": m}
        label = f"pooled over {', '.join(live)}, margin {m:g}{note}"
    return {**out, "label": label, "informative": True, "result": res,
            "p_diff": res["p"], "p_tost": res["tost"]["p_tost"]}


def analyse(data: dict[str, dict[str, dict[int, float]]], covariates: dict | None = None) -> dict:
    """data: {cell: {arm: {unit seed: primary reach}}} for cells F2, F3, D24, NY16, NY32, BAY16, BAY32.
    Road cells (F3, D24) hold seeds i and i + 300 per place."""
    floors = {c: cell_floor(data[c]) for c in data}
    fl = {c: floors[c]["floor"] for c in data}
    gm = lambda c, plus, minus: group_means(unit_diffs(data[c], plus, minus))  # noqa: E731
    tests = {
        "T1": run_test("T1", {c: gm(c, (A4_1S,), (A4,)) for c in ("F2", "F3")}, fl),
        "T2": run_test("T2", {c: gm(c, (A4_M0, A3), (A3_M0, A4)) for c in ("F2", "F3")}, fl),
        "T4": run_test("T4", {"D24": gm("D24", (A4,), (A3,))}, fl),
        "T5": run_test("T5", {c: gm(c, (A4,), (A3,)) for c in ("NY16", "NY32", "BAY16", "BAY32")}, fl),
    }
    fam = {k: {"p_diff": v["p_diff"], "p_tost": v["p_tost"]} for k, v in tests.items() if v["informative"]}
    holm = P.holm_family(fam, ALPHA) if fam else {}
    for k, v in tests.items():
        if not v["informative"]:
            v["reading"] = {"key": "uninformative", "text": v["label"]}
            continue
        h = holm[k]
        key = h["key"]
        sign = "+" if v["result"]["mean"] > 0 else "-"
        text_key = f"difference{sign}" if key == "difference" else key
        v["holm"] = h
        v["reading"] = {"key": key, "sign": sign, "text": READING_TEXT[k][text_key], "label": h["reading"]}
    # secondary
    sec = {"A5_1s_minus_A5": {c: P.paired_difference(list(gm(c, (A5_1S,), (A5,)).values()), ALPHA)
                              for c in ("F2", "F3")}}
    arm_cells: dict[str, dict[str, list[float]]] = {}
    means = {}
    for c, cell in data.items():
        means[c] = {}
        for arm, vals in cell.items():
            g = list(group_means(vals).values())
            means[c][arm] = {"n": len(g), "mean": float(np.mean(g)),
                             "ci95": P.paired_difference(g, ALPHA, signflip=False)["ci"]}
            arm_cells.setdefault(arm, {})[c] = g
    sec["reach"] = means
    sec["iqm"] = {arm: P.iqm_bootstrap(cells, seed=BOOT_SEED, alpha=ALPHA) for arm, cells in sorted(arm_cells.items())}
    if covariates:
        sec["dimacs_covariates"] = covariates
    return {"floors": floors, "tests": tests, "holm_family": sorted(fam), "secondary": sec,
            "constants": {"margins": MARGINS, "floor": FLOOR, "alpha": ALPHA, "boot_seed": BOOT_SEED,
                          "seed2_offset": SEED2_OFFSET, "delta": "A4 - A3", "pooling": "stratified, Welch-Satterthwaite"}}


# ---------------------------------------------------------------- loading (read only)
def _reach(u: dict) -> float:
    return P.primary_reach(u["row"], int(u["config"]["train"]["n_iterations"]), int(u["config"]["eval"]["primary_window"]))


def manifest_reach(manifest: str, D: int, arms, seeds) -> dict[str, dict[int, tuple[float, dict]]]:
    """{arm: {seed: (reach, instance)}} for the listed registered units, each checked byte for byte
    against its manifest and as a clean L = 2 experiment unit."""
    seeds, out = set(seeds), {a: {} for a in arms}
    for line in (ROOT / manifest).read_text().splitlines():
        if not line.strip():
            continue
        h, rel = line.split(maxsplit=1)
        rel = rel.strip().lstrip("*")
        name = pathlib.PurePosixPath(rel)
        if name.suffix != ".json":
            continue
        d, (s, arm) = int(name.parent.name[1:]), name.stem.split("_", 1)
        if d != D or arm not in arms or int(s[1:]) not in seeds:
            continue
        p = ROOT / rel
        if analysis_sha256(p) != h:
            raise SystemExit(f"{rel} differs from {manifest}")
        u = json.loads(p.read_text())
        if u["mode"] != "experiment" or u["stack"]["git_dirty"] or int(u["row"].get("n_layers", 2)) != 2:
            raise SystemExit(f"{rel}: not a clean L = 2 experiment unit")
        out[arm][int(s[1:])] = (_reach(u), u["instance"])
    for arm in arms:
        if set(out[arm]) != seeds:
            raise SystemExit(f"{manifest}: {arm} d{D} covers {len(out[arm])} of {len(seeds)} seeds")
    return out


def unit_seeds(cfg: dict, instances: list[dict]) -> list[int]:
    """The unit seeds a config runs: its seed indices that have an instance at every diameter, times
    its train_seed_offsets."""
    from dsp.run import seed_indices
    have = {int(i["seed_index"]) for i in instances}
    idxs = [i for i in seed_indices(cfg, None) if i in have]
    offs = [int(o) for o in cfg.get("train_seed_offsets") or [0]]
    return [i + o for o in offs for i in idxs]


def new_reach(key: str, registered: dict, instances: list[dict]) -> tuple[dict, dict]:
    """Units of one amendment 13 config, checked against the registration in force (every expected
    unit present, nothing extra, clean experiment units of the registered config), with the instance
    each must carry. Returns ({(D, arm): {seed: reach}}, the check)."""
    config = CONFIGS[key]
    cfg = yaml.safe_load(open(ROOT / config))
    folder = ROOT / "results" / cfg["results_dir"]
    seeds = unit_seeds(cfg, instances)
    flat = copy.deepcopy(cfg)
    flat["seeds"] = {"indices": seeds}
    check = report.check_units(folder, flat, registered, config, accepted=[])
    by_idx = {(int(i["target_diameter"]), int(i["seed_index"])): i for i in instances}
    offs = cfg.get("train_seed_offsets")
    out: dict = {}
    for D, s, arm in report.expected_units(flat):
        u = json.loads(report.unit_path(folder, D, s, arm).read_text())
        want = by_idx[(D, place_of(s) if offs else s)]
        if offs:
            want = {**want, "instance_index": int(want["seed_index"]), "seed_index": s}
        if json.dumps(u["instance"], sort_keys=True) != json.dumps(want, sort_keys=True):
            raise SystemExit(f"{config} d{D} seed {s} {arm}: instance differs from {INSTANCES}")
        out.setdefault((D, arm), {})[s] = _reach(u)
    return out, check


def load(registered: dict) -> tuple[dict, dict, dict]:
    inst = {k: json.loads((ROOT / p).read_text())["instances"] for k, p in INSTANCES.items()}
    checks, data = {}, {}
    reused = {k: manifest_reach(*v) for k, v in REUSED.items()}
    f2_inst = {int(i["seed_index"]): i for i in inst["F2"] if int(i["target_diameter"]) == 32}
    f3_inst = {int(i["seed_index"]): i for i in inst["F3"] if int(i["target_diameter"]) == 32}
    for k, (_, _, arms, _) in REUSED.items():
        ref = f2_inst if k.startswith("F2") else f3_inst
        for arm in arms:
            for s, (_, ins) in reused[k][arm].items():
                if json.dumps(ins, sort_keys=True) != json.dumps(ref[s], sort_keys=True):
                    raise SystemExit(f"reused {k} seed {s} {arm}: instance differs")
    f3_d32 = [i for i in inst["F3"] if int(i["target_diameter"]) == 32]
    new = {}
    for key, ins in (("F2", inst["F2"]), ("F3_s1", f3_d32), ("F3_s2", f3_d32), ("D24", inst["D24"]),
                     ("NY", inst["NY"]), ("BAY", inst["BAY"])):
        new[key], checks[key] = new_reach(key, registered, ins)
    r = lambda k, a: {s: v for s, (v, _) in reused[k][a].items()}  # noqa: E731
    data["F2"] = {a: new["F2"][(32, a)] for a in (A5, A4_1S, A5_1S, A3_M0, A4_M0)}
    for a in (A3, A4):
        data["F2"][a] = {**r("F2_stage_b", a), **r("F2_a8_L2", a)}
    data["F3"] = {}
    for a in T12_ARMS:
        s1 = r("F3_stage_b", a) if a in (A3, A4, A5) else new["F3_s1"][(32, a)]
        data["F3"][a] = {**s1, **new["F3_s2"][(32, a)]}
    data["D24"] = {a: new["D24"][(24, a)] for a in (A3, A4, A5)}
    covs = {}
    for R in ("NY", "BAY"):
        for D in (16, 32):
            data[f"{R}{D}"] = {a: new[R][(D, a)] for a in (A3, A4)}
            rows = [i for i in inst[R] if int(i["target_diameter"]) == D]
            covs[f"{R}{D}"] = {c: float(np.mean([i["covariates"][c] for i in rows]))
                               for c in ("deg4_share", "deg4_share_intersections", "right_angle_share")}
    d24_places = sorted({int(i["seed_index"]) for i in inst["D24"]})
    checks["T4_coverage"] = {"places_with_d24_ball": len(d24_places), "places_registered": 60,
                             "dropped": sorted(set(range(60)) - set(d24_places))}
    return data, checks, covs


def summary(doc: dict) -> str:
    L = ["# Amendment 13: confirmatory tests (registered analysis, run once)", "",
         f"Commit {doc['meta']['git_commit']}; Delta = A4 - A3.", "",
         "| Test | Label | Estimate | 95% CI | 90% CI | p diff (Holm) | p TOST (Holm) | Reading |",
         "|---|---|---|---|---|---|---|---|"]
    for k, t in doc["tests"].items():
        if not t["informative"]:
            L.append(f"| {k} | {t['label']} | | | | | | {t['reading']['text']} |")
            continue
        r, h = t["result"], t["holm"]
        L.append(f"| {k} | {t['label']} | {r['mean']:+.3f} | [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | "
                 f"[{r['tost']['ci'][0]:+.3f}, {r['tost']['ci'][1]:+.3f}] | {h['p_diff_holm']:.4f} | "
                 f"{h['p_tost_holm']:.4f} | {h['reading']}: {t['reading']['text']} |")
    L += ["", "## Cells", "", "| Test | Cell | n | Mean | 95% CI | Floor | Margin |", "|---|---|---|---|---|---|---|"]
    for k, t in doc["tests"].items():
        for c, v in t["cells"].items():
            L.append(f"| {k} | {c} | {v['n']} | {v['mean']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | "
                     f"{'yes' if v['floor'] else 'no'} | {v['margin']:g} |")
    L += ["", "## Reach per arm and cell (place means for road cells)", "", "| Cell | Arm | n | Mean | 95% CI |", "|---|---|---|---|---|"]
    for c, arms in doc["secondary"]["reach"].items():
        for a, v in arms.items():
            L.append(f"| {c} | {a} | {v['n']} | {v['mean']:.3f} | [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] |")
    L += ["", "## Secondary: A5-1s - A5", ""]
    for c, v in doc["secondary"]["A5_1s_minus_A5"].items():
        L.append(f"- {c}: {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}], n = {v['n']}")
    cov = doc["meta"].get("checks", {}).get("T4_coverage")
    if cov:
        L += ["", f"T4 coverage: {cov['places_with_d24_ball']} of 60 registered places have an accepted d = 24 ball."]
    return "\n".join(L) + "\n"


def run(registered: dict, out_dir: pathlib.Path = OUT) -> dict:
    if (out_dir / "analysis.json").exists():
        raise SystemExit(f"{out_dir / 'analysis.json'} exists: the registered analysis runs once")
    data, checks, covs = load(registered)
    doc = {"meta": {**_meta(registered), "checks": checks, "configs": CONFIGS, "instances": INSTANCES,
                    "reused": {k: v[0] for k, v in REUSED.items()}},
           **analyse(data, covs)}
    out_dir.mkdir(parents=True, exist_ok=True)
    return _write(out_dir, doc, summary)


def main() -> None:
    from dsp import run as driver
    from dsp import stack
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    registered = driver.check_preregistered((*CONFIGS.values(), *INSTANCES.values(),
                                             *(v[0] for v in REUSED.values()), "dsp/paper1_a13.py",
                                             "dsp/paper1_analysis.py"))
    doc = run(registered)
    import sys
    sys.stdout.buffer.write(summary(doc).encode("utf-8"))


if __name__ == "__main__":
    main()
