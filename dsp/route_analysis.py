"""Amendment 6 analysis (prereg/amendments/2026-11-27_route_features.md), run once.

  python -m dsp.route_analysis

Exploratory: route-level features against the per-seed gap A4 - A3, with the same three analyses
as amendment 5's feature analysis (dsp.followup): (a) Spearman, pooled and within cells, (b) least
squares with cell fixed effects, (c) leave one family out; plus (d) descriptive overlap with
amendment 5's features. Every unit is read through its registered SHA-256 manifest. Refuses a dirty
tree, a changed or uncommitted registration, and an existing analysis.json.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

from dsp import ROOT, analysis
from dsp import followup as fu
from dsp.features import FEATURES as A5_FEATURES
from dsp.routes import ROUTE_FEATURES

AMENDMENT = "prereg/amendments/2026-11-27_route_features.md"
FEATURES_FILE = "results/route_features/features.json"
A5_FEATURES_FILE = fu.FEATURES_FILE
A5_ANALYSIS = "results/followup_features/analysis.json"
MANIFESTS = {**fu.MANIFESTS, "F1S": "results/followup_f1_sized/units.sha256"}
COVARIATES = ("n_nodes", "mean_degree", "D")
BOOT, BOOT_SEED = 10_000, 20261128
PREDICTED_SIGN = {"log10_shortest_paths": -1, "near_optimal_corridor": -1, "edge_disjoint_paths": -1,
                  "heldout_route_sharing": +1}
READINGS = ("path multiplicity predicts the gap", "within-family signal only",
            "path multiplicity does not explain the gap")


# ---------------------------------------------------------------- rows
def join(outcomes: list[dict], route_rows: list[dict], a5_rows: list[dict]) -> list[dict]:
    """Outcome rows with the route features, covariates and amendment 5's features attached."""
    r = {(x["set"], x["D"], x["seed"]): x for x in route_rows}
    a = {(x["set"], x["D"], x["seed"]): x for x in a5_rows}
    keys = [(o["set"], o["D"], o["seed"]) for o in outcomes]
    missing = [k for k in keys if k not in r or k not in a]
    if missing:
        raise SystemExit(f"{len(missing)} outcomes have no feature row, e.g. {missing[:3]}")
    return [{**o, **{k: r[key][k] for k in ROUTE_FEATURES + ("n_nodes", "mean_degree")},
             **{k: a[key][k] for k in A5_FEATURES}} for o, key in zip(outcomes, keys)]


def _groups(rows: list[dict]) -> tuple[list[str], dict[str, np.ndarray]]:
    cells = sorted({r["cell"] for r in rows})
    return cells, {c: np.array([i for i, r in enumerate(rows) if r["cell"] == c]) for c in cells}


# ---------------------------------------------------------------- (a) Spearman
def correlations(rows: list[dict], cols, B: int = BOOT, seed: int = BOOT_SEED, chunk: int = 1000) -> dict:
    y = np.array([r["gap"] for r in rows])
    cells, groups = _groups(rows)
    out = {}
    for k in cols:
        x = np.array([r[k] for r in rows], float)
        within = {c: fu.spearman(x[idx], y[idx]) for c, idx in groups.items()}
        defined = [c for c, v in within.items() if not math.isnan(v)]
        rng = np.random.default_rng(seed)
        pooled_b, mean_b = [], []
        for start in range(0, B, chunk):
            b = min(chunk, B - start)
            bi = fu._boot_index(groups, rng, b)
            allidx = np.concatenate([bi[c] for c in cells], axis=1)
            pooled_b.append(fu._rowwise_spearman(x[allidx], y[allidx]))
            if defined:
                per = np.stack([fu._rowwise_spearman(x[bi[c]], y[bi[c]]) for c in defined], axis=1)
                with np.errstate(all="ignore"):
                    mean_b.append(np.nanmean(per, axis=1))
        res = {"pooled": fu.spearman(x, y), "pooled_ci95": fu._pct(np.concatenate(pooled_b)),
               "within_cell": within, "cells_defined": defined}
        if defined:
            res["within_mean"] = float(np.mean([within[c] for c in defined]))
            res["within_mean_ci95"] = fu._pct(np.concatenate(mean_b))
        out[k] = res
    return out


# ---------------------------------------------------------------- (b) fixed effects
def fe_regression(rows: list[dict], cols, B: int = BOOT, seed: int = BOOT_SEED) -> dict:
    cols = list(cols)
    cells, groups = _groups(rows)
    X = np.array([[r[k] for k in cols] for r in rows], float)
    keep = [j for j in range(len(cols)) if any(np.ptp(X[idx, j]) > 0 for idx in groups.values())]
    dropped = [cols[j] for j in range(len(cols)) if j not in keep]
    Z, _, _ = fu._standardise(X[:, keep])
    Dm = np.zeros((len(rows), len(cells)))
    for j, c in enumerate(cells):
        Dm[groups[c], j] = 1.0
    A = np.hstack([Z, Dm])
    y = np.array([r["gap"] for r in rows])
    full = np.linalg.lstsq(A, y, rcond=None)[0]
    rng = np.random.default_rng(seed)
    boots = np.empty((B, len(keep)))
    for b in range(B):
        idx = np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in groups.values()])
        boots[b] = np.linalg.lstsq(A[idx], y[idx], rcond=None)[0][: len(keep)]
    resid = y - A @ full
    within_y = np.concatenate([y[g] - y[g].mean() for g in groups.values()])
    return {"columns": [cols[j] for j in keep], "dropped_constant_within_cells": dropped,
            "coef_per_sd": {cols[j]: float(full[i]) for i, j in enumerate(keep)},
            "coef_ci95": {cols[j]: fu._pct(boots[:, i]) for i, j in enumerate(keep)},
            "n": len(rows), "cells": len(cells), "r2_within": float(1 - resid.var() / within_y.var())}


# ---------------------------------------------------------------- (c) leave one family out
def leave_one_family_out(rows: list[dict], cols) -> dict:
    cols = list(cols)
    X = np.array([[r[k] for k in cols] for r in rows], float)
    y = np.array([r["gap"] for r in rows])
    fam = np.array([r["family"] for r in rows])
    cellv = np.array([r["cell"] for r in rows])
    out = {}
    for held in sorted(set(fam)):
        tr, te = fam != held, fam == held
        keep = [j for j in range(len(cols)) if np.ptp(X[tr, j]) > 0]
        Ztr, mu, sd = fu._standardise(X[tr][:, keep])
        Zte, _, _ = fu._standardise(X[te][:, keep], mu, sd)
        beta = np.linalg.lstsq(np.hstack([np.ones((tr.sum(), 1)), Ztr]), y[tr], rcond=None)[0]
        pred = np.hstack([np.ones((te.sum(), 1)), Zte]) @ beta
        cs = sorted(set(cellv[te]))
        pm = np.array([pred[cellv[te] == c].mean() for c in cs])
        om = np.array([y[te][cellv[te] == c].mean() for c in cs])
        out[held] = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "columns": [cols[j] for j in keep],
                     "coef_per_sd": {cols[j]: float(beta[i + 1]) for i, j in enumerate(keep)},
                     "spearman_instances": fu.spearman(pred, y[te]),
                     "cells": {c: {"predicted": float(p), "observed": float(o)} for c, p, o in zip(cs, pm, om)},
                     "spearman_cell_means": fu.spearman(pm, om) if len(cs) > 2 else None,
                     "mae_cell_means": float(np.mean(np.abs(pm - om)))}
    return out


# ---------------------------------------------------------------- (d) overlap, and the reading
def overlap(rows: list[dict]) -> dict:
    return {k: {a: fu.spearman([r[k] for r in rows], [r[a] for r in rows]) for a in A5_FEATURES}
            for k in ROUTE_FEATURES}


def _excludes_zero_with_sign(ci, sign: int) -> bool:
    return ci is not None and ((sign > 0 and ci[0] > 0) or (sign < 0 and ci[1] < 0))


def reading(main: dict, a5_mae: dict[str, float]) -> dict:
    """Section 4 of the amendment, computed from the main analysis."""
    a, b, c = main["a_correlations"], main["b_fe_regression"], main["c_leave_one_family_out"]
    signal = {}
    for k in ROUTE_FEATURES:
        s = PREDICTED_SIGN[k]
        signal[k] = bool(k in b["coef_ci95"] and _excludes_zero_with_sign(b["coef_ci95"][k], s)
                         and _excludes_zero_with_sign(a[k].get("within_mean_ci95"), s))
    transfer_by_family = {f: bool(c[f]["mae_cell_means"] < a5_mae[f]) for f in a5_mae}
    transfer = all(transfer_by_family.values())
    if any(signal.values()):
        label = READINGS[0] if transfer else READINGS[1]
    else:
        label = READINGS[2]
    return {"within_cell_signal": signal, "transfer_by_family": transfer_by_family, "transfer": transfer,
            "amendment5_lofo_mae": a5_mae, "reading": label}


def analyse(tabs: dict[str, dict], route_rows: list[dict], a5_rows: list[dict], a5_mae: dict[str, float],
            B: int = BOOT) -> dict:
    rows = join(fu.outcome_rows(tabs), route_rows, a5_rows)
    main = [r for r in rows if not r["floor_cell"]]
    cols = ROUTE_FEATURES + COVARIATES
    doc = {"n_instances": len(rows), "floor_cells_excluded": sorted({r["cell"] for r in rows if r["floor_cell"]})}
    for key, rs in (("main", main), ("with_floor_cells", rows)):
        doc[key] = {"n": len(rs), "a_correlations": correlations(rs, cols, B),
                    "b_fe_regression": fe_regression(rs, ROUTE_FEATURES + ("n_nodes", "mean_degree"), B),
                    "c_leave_one_family_out": leave_one_family_out(rs, cols),
                    "d_overlap_with_amendment5": overlap(rs)}
    doc["reading"] = reading(doc["main"], a5_mae)
    doc["feature_summary"] = {
        f"{s}@{D}": {k: float(np.nanmean([r[k] for r in route_rows if r["set"] == s and r["D"] == D]))
                     for k in ROUTE_FEATURES}
        for s, Ds in fu.CELLS.items() for D in Ds}
    return doc


# ---------------------------------------------------------------- summary
def summary(doc: dict) -> str:
    f, ci = fu._f, fu._ci
    m = doc["meta"]
    L = ["# Amendment 6: route-level features and the A4 - A3 gap (exploratory)", "",
         f"Analysed {m['analysed_utc']} at commit {m.get('git_commit', 'n/a')}. {doc['n_instances']} instances; "
         f"floor cells excluded from the main analysis: {', '.join(doc['floor_cells_excluded']) or 'none'}. "
         "Exploratory: no confirmatory claim, no multiplicity correction.", "",
         f"**Registered reading: {doc['reading']['reading']}.**", "",
         "## (a) Spearman correlation with the gap (main analysis)", "",
         "| feature | predicted sign | pooled [95% CI] | mean within cell [95% CI] | cells with variation |",
         "|---|---|---|---|---|"]
    for k, r in doc["main"]["a_correlations"].items():
        sign = {1: "+", -1: "-"}.get(PREDICTED_SIGN.get(k), "")
        L.append(f"| {k} | {sign} | {f(r['pooled'])} {ci(r['pooled_ci95'])} | "
                 f"{f(r.get('within_mean'))} {ci(r.get('within_mean_ci95'))} | {len(r['cells_defined'])} |")
    b = doc["main"]["b_fe_regression"]
    L += ["", f"## (b) Regression with cell fixed effects (per SD; within-cell R^2 {b['r2_within']:.3f})", "",
          "| column | coefficient [95% CI] |", "|---|---|"]
    for k, v in b["coef_per_sd"].items():
        L.append(f"| {k} | {f(v)} {ci(b['coef_ci95'][k])} |")
    if b["dropped_constant_within_cells"]:
        L.append(f"\nDropped (constant within every cell): {', '.join(b['dropped_constant_within_cells'])}")
    rd = doc["reading"]
    L += ["", "## (c) Leave one family out", "",
          "| held out | instances | Spearman, instances | Spearman, cell means | MAE, cell means | amendment 5 MAE |",
          "|---|---|---|---|---|---|"]
    for fam, r in doc["main"]["c_leave_one_family_out"].items():
        L.append(f"| {fam} | {r['n_test']} | {f(r['spearman_instances'])} | {f(r['spearman_cell_means'])} | "
                 f"{f(r['mae_cell_means'])} | {f(rd['amendment5_lofo_mae'].get(fam))} |")
    L += ["", "## (d) Overlap with amendment 5's features (pooled Spearman, main rows)", "",
          "| route feature | " + " | ".join(A5_FEATURES) + " |", "|---|" + "---|" * len(A5_FEATURES)]
    for k, r in doc["main"]["d_overlap_with_amendment5"].items():
        L.append(f"| {k} | " + " | ".join(f(r[a]) for a in A5_FEATURES) + " |")
    L += ["", "## Reading (section 4 of the amendment)", "",
          "Within-cell signal in the predicted direction: "
          + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in rd["within_cell_signal"].items()) + ".",
          "Transfer (LOFO cell-mean MAE below amendment 5's): "
          + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in rd["transfer_by_family"].items()) + ".",
          f"**Reading: {rd['reading']}.**"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- runner
def run(registered: dict) -> dict:
    folder = ROOT / pathlib.Path(FEATURES_FILE).parent
    if (folder / "analysis.json").exists():
        raise SystemExit(f"{folder / 'analysis.json'} exists: the registered analysis runs once")
    tabs = {name: analysis.table(fu.manifest_rows(MANIFESTS[name], fu.a3a4)) for name in fu.CELLS}
    route_rows = json.loads((ROOT / FEATURES_FILE).read_text())["rows"]
    a5_rows = json.loads((ROOT / A5_FEATURES_FILE).read_text())["rows"]
    a5_lofo = json.loads((ROOT / A5_ANALYSIS).read_text())["main"]["c_leave_one_family_out"]
    a5_mae = {fam: float(v["mae_cell_means"]) for fam, v in a5_lofo.items()}
    doc = {"meta": {**fu._meta(registered), "features_file": FEATURES_FILE, "manifests": MANIFESTS,
                    "bootstrap": {"resamples": BOOT, "seed": BOOT_SEED}},
           **analyse(tabs, route_rows, a5_rows, a5_mae)}
    return fu._write(folder, doc, summary)


def main() -> None:
    from dsp import run as driver
    from dsp import stack
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    registered = driver.check_preregistered((AMENDMENT, "dsp/routes.py", "dsp/route_analysis.py", FEATURES_FILE,
                                             A5_FEATURES_FILE, A5_ANALYSIS, *MANIFESTS.values()))
    print(summary(run(registered)))


if __name__ == "__main__":
    main()
