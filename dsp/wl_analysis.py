"""Amendment 9 analysis (prereg/amendments/2026-12-02_wl_curvature.md), run once.

  python -m dsp.wl_analysis

Part 1 (pre-registered prediction, features only): family means of the WL structural redundancy
rho_L rank lattices (F1) > random geometric graphs (F2) > road networks (F3), at every target
diameter D in (16, 32, 48) and every L in (2, 4, 8). Differences of family means with bootstrap
95% CIs (instances resampled within family and D) and Cliff's delta.

Part 2 (exploratory): rho_L and Balanced Forman curvature against the per-seed gap A4 - A3, with
amendment 6's analyses (a) Spearman pooled and within cells, (b) cell fixed effects, (c) leave one
family out, plus (e) the Spearman correlation of cell means across cells. Every unit is read
through its registered SHA-256 manifest. Refuses a dirty tree, a changed or uncommitted
registration, and an existing analysis.json.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from dsp import ROOT, analysis
from dsp import followup as fu
from dsp import route_analysis as ra
from dsp.wl import BFC_FEATURES, FEATURES, WL_FEATURES, WL_ROUNDS

AMENDMENT = "prereg/amendments/2026-12-02_wl_curvature.md"
FEATURES_FILE = "results/wl_features/features.json"
MANIFESTS = ra.MANIFESTS
COVARIATES = ("n_nodes", "deg_mean", "D")
BOOT, BOOT_SEED = 10_000, 20261202
PRED_DIAMETERS = (16, 32, 48)
ORDER = (("F1", "F2"), ("F2", "F3"))          # each pair: first > second is predicted
SECONDARY = (("F1S", "F2"),)
PREDICTED_SIGN = {**{k: -1 for k in WL_FEATURES}, **{k: -1 for k in BFC_FEATURES}}
READINGS = ("ranking confirmed", "ranking partly confirmed", "ranking not confirmed")


# ---------------------------------------------------------------- part 1
def cliffs_delta(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))


def diff_ci(x, y, rng, B: int = BOOT) -> list[float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    bx = x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)
    by = y[rng.integers(0, len(y), size=(B, len(y)))].mean(axis=1)
    return fu._pct(bx - by)


def ranking(rows: list[dict], B: int = BOOT, seed: int = BOOT_SEED) -> dict:
    """Pairwise family differences of rho_L per (L, D); the ranking holds in a (L, D) combination
    when every pair in ORDER has a 95% CI above 0."""
    rng = np.random.default_rng(seed)
    val = lambda s, D, k: [r[k] for r in rows if r["set"] == s and r["D"] == D]
    out, holds = {}, {}
    for k in WL_FEATURES:
        for D in PRED_DIAMETERS:
            combo = {}
            for a, b in ORDER + SECONDARY:
                x, y = val(a, D, k), val(b, D, k)
                combo[f"{a}-{b}"] = {"n": [len(x), len(y)], "mean": [float(np.mean(x)), float(np.mean(y))],
                                     "diff": float(np.mean(x) - np.mean(y)), "ci95": diff_ci(x, y, rng, B),
                                     "cliffs_delta": cliffs_delta(x, y)}
            out[f"{k}@{D}"] = combo
            holds[f"{k}@{D}"] = all(combo[f"{a}-{b}"]["ci95"][0] > 0 for a, b in ORDER)
    n = sum(holds.values())
    label = READINGS[0] if n == len(holds) else READINGS[1] if n > 0 else READINGS[2]
    secondary = {key: all(v[f"{a}-{b}"]["ci95"][0] > 0 for a, b in SECONDARY) for key, v in out.items()}
    return {"pairs": out, "holds": holds, "n_holds": n, "n_combinations": len(holds), "reading": label,
            "secondary_F1S_above_F2": secondary}


# ---------------------------------------------------------------- part 2
def join(outcomes: list[dict], feature_rows: list[dict]) -> list[dict]:
    f = {(x["set"], x["D"], x["seed"]): x for x in feature_rows}
    keys = [(o["set"], o["D"], o["seed"]) for o in outcomes]
    missing = [k for k in keys if k not in f]
    if missing:
        raise SystemExit(f"{len(missing)} outcomes have no feature row, e.g. {missing[:3]}")
    return [{**o, **{k: f[key][k] for k in FEATURES + ("n_nodes", "deg_mean")}} for o, key in zip(outcomes, keys)]


def cell_level(rows: list[dict], cols, B: int = BOOT, seed: int = BOOT_SEED) -> dict:
    """(e) Spearman between cell means of each feature and cell means of the gap, across cells;
    CI from resampling instances within cells."""
    cells, groups = ra._groups(rows)
    y = np.array([r["gap"] for r in rows])
    rng = np.random.default_rng(seed)
    bi = fu._boot_index(groups, rng, B)
    ym = np.array([y[groups[c]].mean() for c in cells])
    ymb = np.stack([y[bi[c]].mean(axis=1) for c in cells], axis=1)
    out = {}
    for k in cols:
        x = np.array([r[k] for r in rows], float)
        xm = np.array([x[groups[c]].mean() for c in cells])
        xmb = np.stack([x[bi[c]].mean(axis=1) for c in cells], axis=1)
        out[k] = {"spearman": fu.spearman(xm, ym), "ci95": fu._pct(fu._rowwise_spearman(xmb, ymb)),
                  "cells": {c: {"feature": float(a), "gap": float(g)} for c, a, g in zip(cells, xm, ym)}}
    return out


def analyse(tabs: dict[str, dict], feature_rows: list[dict], B: int = BOOT) -> dict:
    doc = {"part1_prediction": ranking(feature_rows, B)}
    rows = join(fu.outcome_rows(tabs), feature_rows)
    main = [r for r in rows if not r["floor_cell"]]
    cols = FEATURES + COVARIATES
    doc["n_instances_with_outcomes"] = len(rows)
    doc["floor_cells_excluded"] = sorted({r["cell"] for r in rows if r["floor_cell"]})
    for key, rs in (("main", main), ("with_floor_cells", rows)):
        doc[key] = {"n": len(rs), "a_correlations": ra.correlations(rs, cols, B),
                    "b_fe_regression": ra.fe_regression(rs, FEATURES + ("n_nodes", "deg_mean"), B),
                    "c_leave_one_family_out": ra.leave_one_family_out(rs, cols),
                    "e_cell_level": cell_level(rs, FEATURES, B)}
    doc["feature_summary"] = {
        f"{s}@{D}": {k: float(np.mean([r[k] for r in feature_rows if r["set"] == s and r["D"] == D]))
                     for k in FEATURES + ("n_nodes", "deg_mean", "diameter")}
        for s, Ds in fu.CELLS.items() for D in Ds}
    return doc


# ---------------------------------------------------------------- summary
def summary(doc: dict) -> str:
    f, ci = fu._f, fu._ci
    m, p1 = doc["meta"], doc["part1_prediction"]
    L = ["# Amendment 9: WL structural redundancy and curvature (descriptive, no training)", "",
         f"Analysed {m['analysed_utc']} at commit {m.get('git_commit', 'n/a')}.", "",
         f"## Part 1: pre-registered prediction (rho_L: F1 > F2 > F3)", "",
         f"**Registered reading: {p1['reading']}** ({p1['n_holds']} of {p1['n_combinations']} (L, D) combinations).", "",
         "| L, D | F1 / F2 / F3 mean rho | F1 - F2 [95% CI], delta | F2 - F3 [95% CI], delta | holds | F1-S - F2 [95% CI] |",
         "|---|---|---|---|---|---|"]
    for key, v in p1["pairs"].items():
        a, b, s = v["F1-F2"], v["F2-F3"], v["F1S-F2"]
        L.append(f"| {key} | {f(a['mean'][0])} / {f(a['mean'][1])} / {f(b['mean'][1])} | "
                 f"{f(a['diff'])} {ci(a['ci95'])}, {f(a['cliffs_delta'])} | {f(b['diff'])} {ci(b['ci95'])}, "
                 f"{f(b['cliffs_delta'])} | {'yes' if p1['holds'][key] else 'no'} | {f(s['diff'])} {ci(s['ci95'])} |")
    L += ["", "## Part 2 (exploratory): features against the per-seed gap A4 - A3", "",
          f"{doc['n_instances_with_outcomes']} instances; floor cells excluded from the main rows: "
          f"{', '.join(doc['floor_cells_excluded']) or 'none'}. No multiplicity correction.", "",
          "| feature | predicted sign | pooled Spearman [95% CI] | mean within cell [95% CI] | cell means, Spearman [95% CI] | FE coef per SD [95% CI] |",
          "|---|---|---|---|---|---|"]
    a, b, e = doc["main"]["a_correlations"], doc["main"]["b_fe_regression"], doc["main"]["e_cell_level"]
    for k in FEATURES:
        r = a[k]
        fe = f"{f(b['coef_per_sd'][k])} {ci(b['coef_ci95'][k])}" if k in b["coef_per_sd"] else "dropped"
        L.append(f"| {k} | - | {f(r['pooled'])} {ci(r['pooled_ci95'])} | {f(r.get('within_mean'))} "
                 f"{ci(r.get('within_mean_ci95'))} | {f(e[k]['spearman'])} {ci(e[k]['ci95'])} | {fe} |")
    L += ["", f"Within-cell R^2 of the fixed-effects model: {b['r2_within']:.3f}.", "",
          "### Leave one family out (main rows)", "",
          "| held out | instances | Spearman, instances | Spearman, cell means | MAE, cell means |", "|---|---|---|---|---|"]
    for fam, r in doc["main"]["c_leave_one_family_out"].items():
        L.append(f"| {fam} | {r['n_test']} | {f(r['spearman_instances'])} | {f(r['spearman_cell_means'])} | "
                 f"{f(r['mae_cell_means'])} |")
    L += ["", "### Cell means (main rows)", "", "| cell | gap | " + " | ".join(FEATURES) + " |",
          "|---|---|" + "---|" * len(FEATURES)]
    for c in e[FEATURES[0]]["cells"]:
        L.append(f"| {c} | {f(e[FEATURES[0]]['cells'][c]['gap'])} | "
                 + " | ".join(f(e[k]["cells"][c]["feature"]) for k in FEATURES) + " |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- runner
def run(registered: dict) -> dict:
    folder = ROOT / pathlib.Path(FEATURES_FILE).parent
    if (folder / "analysis.json").exists():
        raise SystemExit(f"{folder / 'analysis.json'} exists: the registered analysis runs once")
    tabs = {name: analysis.table(fu.manifest_rows(MANIFESTS[name], fu.a3a4)) for name in fu.CELLS}
    feature_rows = json.loads((ROOT / FEATURES_FILE).read_text())["rows"]
    doc = {"meta": {**fu._meta(registered), "features_file": FEATURES_FILE, "manifests": MANIFESTS,
                    "bootstrap": {"resamples": BOOT, "seed": BOOT_SEED}, "wl_rounds": list(WL_ROUNDS)},
           **analyse(tabs, feature_rows)}
    return fu._write(folder, doc, summary)


def main() -> None:
    from dsp import run as driver
    from dsp import stack
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    registered = driver.check_preregistered((AMENDMENT, "dsp/wl.py", "dsp/wl_analysis.py", FEATURES_FILE,
                                             *MANIFESTS.values()))
    print(summary(run(registered)))


if __name__ == "__main__":
    main()
