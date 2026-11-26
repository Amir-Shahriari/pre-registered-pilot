"""Amendment 5 analyses (prereg/amendments/2026-11-27_size_matched_followup.md), each run once.

  python -m dsp.followup f1s        # F1-S: H1-H3, primary readings (a) structure and (b) size
  python -m dsp.followup f3l        # F3-L: H1 at iterations 191-200, convergence, gap change
  python -m dsp.followup features   # exploratory: structural features against the A4 - A3 gap

Each refuses a dirty tree, a changed or uncommitted registration, and an existing analysis.json.
- New units (F1-S, F3-L) must have run under the registration in force (dsp.report.check_units).
- Reused units (stage A, F2, F3, F3 thesis-rate) are read only through their registered SHA-256
  manifests, byte for byte, and must be clean experiment units.

The gap is A4 - A3 per seed on the primary metric: positive when full routes reach more. H1 keeps
its registered sign (A3 - A4). The floor guard: a cell where both arms' mean reach is below FLOOR
(0.10, the TOST margin) gives no H1 or gap reading.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import yaml
from scipy import stats

from dsp import ROOT, analysis, report
from dsp.analysis import ALPHA, MARGIN, holm, paired_t
from dsp.features import COVARIATES, FEATURES
from dsp.sensitivity import FLOOR

A3, A4 = "A3_goal_adjacent", "A4_full_route"
F1S_CONFIG = "configs/followup_f1_sized.yaml"
F3L_CONFIG = "configs/followup_f3_long.yaml"
FEATURES_FILE = "results/followup_features/features.json"
MANIFESTS = {"F1": "results/stage_a/units.sha256", "F2": "results/stage_b_f2/units.sha256",
             "F3": "results/stage_b_f3/units.sha256", "F3T": "results/stage_b_f3_thesis/units.sha256"}
FLOOR_H1 = "uninformative (both arms below 0.10)"
FLOOR_GAP = "uninformative (floor)"
WINDOWS = {"91-100": (91, 100), "141-150": (141, 150), "191-200": (191, 200)}
BOOT, BOOT_SEED = 10_000, 20261127
CELLS = {"F1": (6, 16, 32, 48), "F1S": (16, 32, 48), "F2": (16, 32, 48), "F3": (16, 32, 48), "F3T": (16, 48)}
FAMILY = {"F1": "F1", "F1S": "F1", "F2": "F2", "F3": "F3", "F3T": "F3"}
LABEL = {"F1": "F1 lattice, 625 nodes (stage A)", "F1S": "F1-S lattice, matched size", "F2": "F2 random geometric",
         "F3": "F3 roads"}
COLOUR = {"F1": "#6250d6", "F1S": "#2a78d6", "F2": "#1baf7a", "F3": "#eb6834"}   # validated palette, fixed per entity


# ---------------------------------------------------------------- units
def manifest_rows(manifest: str, keep=None) -> list[dict]:
    """analysis.prepare rows of the units listed in a registered manifest (those for which
    keep(D, arm) is true), each checked byte for byte and as a clean experiment unit."""
    rows = []
    for line in (ROOT / manifest).read_text().splitlines():
        if not line.strip():
            continue
        h, rel = line.split(maxsplit=1)
        rel = rel.strip().lstrip("*")
        name = pathlib.PurePosixPath(rel)
        D, arm = int(name.parent.name[1:]), name.stem.split("_", 1)[1]
        if keep is not None and not keep(D, arm):
            continue
        p = ROOT / rel
        if analysis_sha256(p) != h:
            raise SystemExit(f"{rel} differs from {manifest}")
        u = json.loads(p.read_text())
        if u["mode"] != "experiment" or u["stack"]["git_dirty"]:
            raise SystemExit(f"{rel}: not a clean experiment unit")
        rows.append(analysis.prepare(u["row"], int(u["config"]["train"]["n_iterations"])))
    return rows


def analysis_sha256(p: pathlib.Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def a3a4(D, arm) -> bool:
    return arm in (A3, A4)


# ---------------------------------------------------------------- statistics
def is_floor(mean_a3: float, mean_a4: float) -> bool:
    return mean_a3 < FLOOR and mean_a4 < FLOOR


def h1_label(r: dict) -> str:
    """The registered H1 reading with the amendment 5 floor guard."""
    if is_floor(r["mean_A3"], r["mean_A4"]):
        return FLOOR_H1
    return report.h1_reading(r)


def welch(x, y) -> dict:
    """Welch t test of mean(x) - mean(y), with the 95% CI (unpaired, unequal variances)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    vx, vy = x.var(ddof=1) / nx, y.var(ddof=1) / ny
    diff, se = float(x.mean() - y.mean()), math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (nx - 1) + vy ** 2 / (ny - 1)) if se > 0 else float(nx + ny - 2)
    if se == 0:
        return {"diff": diff, "se": 0.0, "df": df, "t": float("nan"), "p": 1.0 if diff == 0 else 0.0,
                "ci95": [diff, diff], "n": [nx, ny]}
    t = diff / se
    h = float(stats.t.ppf(0.975, df) * se)
    return {"diff": diff, "se": se, "df": float(df), "t": float(t), "p": float(2 * stats.t.sf(abs(t), df)),
            "ci95": [diff - h, diff + h], "n": [nx, ny]}


def cell(tab: dict, D: int) -> dict:
    """A3 and A4 at diameter D: means, the per-seed gap A4 - A3 and the floor flag."""
    seeds, a3, a4 = analysis.paired_values(tab, D, A3, A4)
    g = a4 - a3
    return {"n": len(seeds), "mean_A3": float(a3.mean()), "mean_A4": float(a4.mean()),
            "gap": paired_t(g), "gaps": g.tolist(), "a3": a3.tolist(), "a4": a4.tolist(),
            "floor": is_floor(float(a3.mean()), float(a4.mean()))}


def _brief(c: dict) -> dict:
    return {k: c[k] for k in ("n", "mean_A3", "mean_A4", "floor")} | {"gap_mean": c["gap"]["mean"],
                                                                        "gap_ci95": c["gap"]["ci95"]}


def structure_reading(f1s: dict, f2: dict, diameters=(16, 32, 48)) -> dict:
    """Primary reading (a): gap(F2) - gap(F1-S) per D (Welch), Holm over the D off the floor."""
    out = {}
    for D in diameters:
        c1, c2 = cell(f1s, D), cell(f2, D)
        out[D] = {"F1S": _brief(c1), "F2": _brief(c2), "welch_F2_minus_F1S": welch(c2["gaps"], c1["gaps"]),
                  "floor": c1["floor"] or c2["floor"]}
    live = {D: r["welch_F2_minus_F1S"]["p"] for D, r in out.items() if not r["floor"]}
    adj = holm(live) if live else {}
    for D, r in out.items():
        if r["floor"]:
            r["p_holm"], r["reading"] = None, FLOOR_GAP
            continue
        r["p_holm"] = adj[D]
        if adj[D] < ALPHA:
            r["reading"] = ("structure: larger gap on F2" if r["welch_F2_minus_F1S"]["diff"] > 0
                            else "structure: larger gap on the lattice")
        else:
            r["reading"] = "no structure difference detected"
    return out


def size_reading(f1s: dict, f1: dict, D: int = 48) -> dict:
    """Primary reading (b): gap(F1-S, 1,225 nodes) - gap(stage A F1, 625 nodes) at d = 48 (Welch)."""
    big, small = cell(f1s, D), cell(f1, D)
    w = welch(big["gaps"], small["gaps"])
    r = {"D": D, "F1S": _brief(big), "F1": _brief(small), "welch_F1S_minus_F1": w,
         "floor": big["floor"] or small["floor"]}
    if r["floor"]:
        r["reading"] = FLOOR_GAP
    elif w["p"] < ALPHA:
        r["reading"] = "size: larger gap at 1,225 nodes" if w["diff"] > 0 else "size: larger gap at 625 nodes"
    else:
        r["reading"] = "no size difference detected"
    return r


def reach_levels(f1s: dict, f1: dict, f2: dict) -> dict:
    """Registered secondary: d = 48 reach of A3 and A4, F1-S - stage A; A4 reach F1-S - F2 per D."""
    out = {"d48_F1S_minus_F1": {}, "A4_F1S_minus_F2": {}}
    big, small = cell(f1s, 48), cell(f1, 48)
    for arm, key in ((A3, "a3"), (A4, "a4")):
        out["d48_F1S_minus_F1"][arm] = welch(big[key], small[key])
    for D in (16, 32, 48):
        out["A4_F1S_minus_F2"][D] = welch(cell(f1s, D)["a4"], cell(f2, D)["a4"])
    return out


def descriptive_contrasts(f1s: dict, f1: dict, f3: dict) -> dict:
    return {"gap_F1S_minus_F1": {D: welch(cell(f1s, D)["gaps"], cell(f1, D)["gaps"]) for D in (16, 32)},
            "gap_F3_minus_F1S": {D: welch(cell(f3, D)["gaps"], cell(f1s, D)["gaps"]) for D in (16, 32, 48)}}


def priority1_floor_table(f2: dict, f3: dict) -> dict:
    """Post hoc (amendment 5, section 2.3): priority 1's H1 cells under the floor guard. The
    registered verdicts are unchanged; this only labels them."""
    out = {}
    for fam, tab in (("F2", f2), ("F3", f3)):
        for D, r in analysis.h1(tab).items():
            out[f"{fam}@{D}"] = {"mean_A3": r["mean_A3"], "mean_A4": r["mean_A4"],
                                 "difference_ci95": r["difference"]["ci95"], "equivalent": r["equivalent"],
                                 "registered_reading": report.h1_reading(r), "with_floor_guard": h1_label(r)}
    return out


def f1s_analyse(tab: dict, f1: dict, f2: dict, f3: dict) -> dict:
    h1 = analysis.h1(tab)
    for r in h1.values():
        r["reading"] = h1_label(r)
    sec = {"arm_means": analysis.arm_means(tab), "curves": analysis.curves(tab),
           "oscillation": analysis.oscillation(tab),
           "auc": {"arm_means": {f"{a}@{D}": {"n": len(b), **analysis._mean_ci([r["auc"] for r in b.values()])}
                                 for (D, a), b in sorted(tab.items())},
                   "H1": analysis.h1(tab, metric="auc"), "H3": analysis.h3(tab, metric="auc")},
           "final_eval": {"H1": analysis.h1(tab, metric="heldout_reach_rate"),
                          "H3": analysis.h3(tab, metric="heldout_reach_rate")}}
    return {"H1": h1, "H2": analysis.h2(tab), "H3": analysis.h3(tab),
            "primary_readings": {"a_structure": structure_reading(tab, f2), "b_size": size_reading(tab, f1)},
            "reach_levels": reach_levels(tab, f1, f2),
            "descriptive": descriptive_contrasts(tab, f1, f3),
            "gap_cells": {f"{fam}@{D}": _brief(cell(t, D)) for fam, t in (("F1", f1), ("F1S", tab), ("F2", f2), ("F3", f3))
                          for D in (16, 32, 48)},
            "priority1_floor_post_hoc": priority1_floor_table(f2, f3),
            "secondary": sec}


# ---------------------------------------------------------------- F3-L
def window_mean(row: dict, lo: int, hi: int) -> float:
    cps = [c for c in row["curve"] if lo <= c["iterations"] <= hi]
    if sorted(c["iterations"] for c in cps) != list(range(lo, hi + 1)):
        raise ValueError(f"{row['arm']} seed {row['seed']}: missing evaluations in {lo}-{hi}")
    return float(np.mean([c["heldout_reach_rate"] for c in cps]))


def f3l_reading(h: dict, convergence: dict, gap_change: dict, gap_91_mean: float) -> str:
    if is_floor(h["mean_A3"], h["mean_A4"]):
        return FLOOR_GAP
    lo, hi = gap_change["ci95"]
    if h["equivalent"] and (lo > 0 or hi < 0) and gap_change["mean"] * gap_91_mean < 0:
        return "gap closes with training"
    if not h["equivalent"] and h["difference"]["ci95"][1] < 0:
        if any(c["still_rising"] for c in convergence.values()):
            return "gap persists, training not converged"
        return "gap persists at convergence"
    return "unresolved"


def reproducibility(tab: dict, f3: dict, D: int = 16, n: int = 100) -> dict:
    """Share of F3-L units whose held-out reach after iterations 1..n equals, at every iteration,
    that of the F3 unit with the same seed and arm."""
    same, total, first_diff = 0, 0, []
    for arm in (A3, A4):
        for s, r in sorted(tab[(D, arm)].items()):
            a = [c["heldout_reach_rate"] for c in sorted(r["curve"], key=lambda c: c["iterations"])][:n]
            b = [c["heldout_reach_rate"] for c in sorted(f3[(D, arm)][s]["curve"], key=lambda c: c["iterations"])][:n]
            total += 1
            if a == b:
                same += 1
            else:
                first_diff.append(next(i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y))
    return {"identical": same, "units": total, "share": same / total,
            "first_differing_iteration": {"min": min(first_diff), "median": float(np.median(first_diff))} if first_diff else None}


def f3l_analyse(tab: dict, f3: dict, D: int = 16) -> dict:
    h = analysis.h1(tab, (D,))[D]
    h["reading"] = h1_label(h)
    seeds = sorted(tab[(D, A3)])
    w = {arm: {k: np.array([window_mean(tab[(D, arm)][s], lo, hi) for s in seeds]) for k, (lo, hi) in WINDOWS.items()}
         for arm in (A3, A4)}
    conv = {}
    for arm in (A3, A4):
        t = paired_t(w[arm]["191-200"] - w[arm]["141-150"])
        conv[arm] = {**t, "still_rising": bool(t["ci95"][0] > 0)}
    g191, g91 = w[A3]["191-200"] - w[A4]["191-200"], w[A3]["91-100"] - w[A4]["91-100"]
    change = paired_t(g191 - g91)
    return {"H1": h, "windows": {arm: {k: _mean_ci_dict(v) for k, v in w[arm].items()} for arm in (A3, A4)},
            "gap_A3_minus_A4": {"91-100": paired_t(g91), "191-200": paired_t(g191)},
            "convergence": conv, "gap_change": change,
            "reading": f3l_reading(h, conv, change, float(g91.mean())),
            "reproducibility_vs_F3": reproducibility(tab, f3, D),
            "secondary": {"arm_means": analysis.arm_means(tab), "curves": analysis.curves(tab),
                          "f3_curves": analysis.curves({k: v for k, v in f3.items() if k[0] == D})}}


def _mean_ci_dict(v) -> dict:
    return analysis._mean_ci(v)


# ---------------------------------------------------------------- exploratory: features
def outcome_rows(tabs: dict[str, dict]) -> list[dict]:
    """Per-seed gap A4 - A3 in every (set, D) cell, with the cell's floor flag."""
    out = []
    for name, tab in tabs.items():
        for D in CELLS[name]:
            c = cell(tab, D)
            seeds = sorted(tab[(D, A3)])
            for s, g in zip(seeds, c["gaps"]):
                out.append({"set": name, "D": D, "seed": s, "gap": g, "cell": f"{name}@{D}", "floor_cell": c["floor"],
                            "family": FAMILY[name]})
    return out


def join_features(outcomes: list[dict], feature_rows: list[dict]) -> list[dict]:
    f = {(r["set"], r["D"], r["seed"]): r for r in feature_rows}
    missing = [(o["set"], o["D"], o["seed"]) for o in outcomes if (o["set"], o["D"], o["seed"]) not in f]
    if missing:
        raise SystemExit(f"{len(missing)} outcomes have no feature row, e.g. {missing[:3]}")
    return [{**o, **{k: f[(o["set"], o["D"], o["seed"])][k] for k in FEATURES + COVARIATES if k != "D"}} for o in outcomes]


def _rowwise_spearman(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Spearman correlation of each row pair (average ranks); NaN where a row is constant."""
    rx, ry = stats.rankdata(X, axis=1), stats.rankdata(Y, axis=1)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rx * ry).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)


def spearman(x, y) -> float:
    return float(_rowwise_spearman(np.asarray(x, float)[None, :], np.asarray(y, float)[None, :])[0])


def _boot_index(groups: dict[str, np.ndarray], rng, B: int) -> dict[str, np.ndarray]:
    return {c: idx[rng.integers(0, len(idx), size=(B, len(idx)))] for c, idx in groups.items()}


def correlations(rows: list[dict], B: int = BOOT, seed: int = BOOT_SEED, chunk: int = 1000) -> dict:
    """(a) Spearman of each feature and covariate with the gap: pooled, within each cell, and the
    mean of the within-cell correlations; bootstrap CIs from resampling instances within cells."""
    y = np.array([r["gap"] for r in rows])
    cells = sorted({r["cell"] for r in rows})
    groups = {c: np.array([i for i, r in enumerate(rows) if r["cell"] == c]) for c in cells}
    out = {}
    for k in FEATURES + COVARIATES:
        x = np.array([r[k] for r in rows], float)
        within = {c: spearman(x[idx], y[idx]) for c, idx in groups.items()}
        defined = [c for c, v in within.items() if not math.isnan(v)]
        rng = np.random.default_rng(seed)
        pooled_b, mean_b = [], []
        for start in range(0, B, chunk):
            b = min(chunk, B - start)
            bi = _boot_index(groups, rng, b)
            allidx = np.concatenate([bi[c] for c in cells], axis=1)
            pooled_b.append(_rowwise_spearman(x[allidx], y[allidx]))
            if defined:
                per = np.stack([_rowwise_spearman(x[bi[c]], y[bi[c]]) for c in defined], axis=1)
                with np.errstate(all="ignore"):
                    mean_b.append(np.nanmean(per, axis=1))
        pooled_b = np.concatenate(pooled_b)
        res = {"pooled": spearman(x, y), "pooled_ci95": _pct(pooled_b), "within_cell": within,
               "cells_defined": defined}
        if defined:
            res["within_mean"] = float(np.mean([within[c] for c in defined]))
            res["within_mean_ci95"] = _pct(np.concatenate(mean_b))
        out[k] = res
    return out


def _pct(v: np.ndarray) -> list[float] | None:
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None


def _standardise(X: np.ndarray, mu=None, sd=None):
    mu = X.mean(axis=0) if mu is None else mu
    sd = X.std(axis=0) if sd is None else sd
    return (X - mu) / np.where(sd > 0, sd, 1.0), mu, sd


def fe_regression(rows: list[dict], B: int = BOOT, seed: int = BOOT_SEED) -> dict:
    """(b) Least squares of the gap on the standardised features, node count and mean degree,
    with cell fixed effects; features constant within every cell are dropped."""
    cols = list(FEATURES) + ["n_nodes", "mean_degree"]
    cells = sorted({r["cell"] for r in rows})
    groups = {c: np.array([i for i, r in enumerate(rows) if r["cell"] == c]) for c in cells}
    X = np.array([[r[k] for k in cols] for r in rows], float)
    keep = [j for j in range(len(cols)) if any(np.ptp(X[idx, j]) > 0 for idx in groups.values())]
    dropped = [cols[j] for j in range(len(cols)) if j not in keep]
    Z, _, _ = _standardise(X[:, keep])
    Dm = np.zeros((len(rows), len(cells)))
    for j, c in enumerate(cells):
        Dm[groups[c], j] = 1.0
    A = np.hstack([Z, Dm])
    y = np.array([r["gap"] for r in rows])
    beta = np.linalg.lstsq(A, y, rcond=None)[0][: len(keep)]
    rng = np.random.default_rng(seed)
    boots = np.empty((B, len(keep)))
    for b in range(B):
        idx = np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in groups.values()])
        boots[b] = np.linalg.lstsq(A[idx], y[idx], rcond=None)[0][: len(keep)]
    resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return {"columns": [cols[j] for j in keep], "dropped_constant_within_cells": dropped,
            "coef_per_sd": {cols[j]: float(beta[i]) for i, j in enumerate(keep)},
            "coef_ci95": {cols[j]: _pct(boots[:, i]) for i, j in enumerate(keep)},
            "n": len(rows), "cells": len(cells),
            "r2_within": float(1 - resid.var() / np.concatenate([y[g] - y[g].mean() for g in groups.values()]).var())}


def leave_one_family_out(rows: list[dict]) -> dict:
    """(c) Fit on two families (features + covariates, intercept, no cell effects), predict the third."""
    cols = list(FEATURES) + list(COVARIATES)
    X = np.array([[r[k] for k in cols] for r in rows], float)
    y = np.array([r["gap"] for r in rows])
    fam = np.array([r["family"] for r in rows])
    cellv = np.array([r["cell"] for r in rows])
    out = {}
    for held in sorted(set(fam)):
        tr, te = fam != held, fam == held
        keep = [j for j in range(len(cols)) if np.ptp(X[tr, j]) > 0]
        Ztr, mu, sd = _standardise(X[tr][:, keep])
        Zte, _, _ = _standardise(X[te][:, keep], mu, sd)
        beta = np.linalg.lstsq(np.hstack([np.ones((tr.sum(), 1)), Ztr]), y[tr], rcond=None)[0]
        pred = np.hstack([np.ones((te.sum(), 1)), Zte]) @ beta
        cs = sorted(set(cellv[te]))
        pm = np.array([pred[cellv[te] == c].mean() for c in cs])
        om = np.array([y[te][cellv[te] == c].mean() for c in cs])
        out[held] = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "columns": [cols[j] for j in keep],
                     "coef_per_sd": {cols[j]: float(beta[i + 1]) for i, j in enumerate(keep)},
                     "spearman_instances": spearman(pred, y[te]),
                     "cells": {c: {"predicted": float(p), "observed": float(o)} for c, p, o in zip(cs, pm, om)},
                     "spearman_cell_means": spearman(pm, om) if len(cs) > 2 else None,
                     "mae_cell_means": float(np.mean(np.abs(pm - om)))}
    return out


def features_analyse(tabs: dict[str, dict], feature_rows: list[dict], B: int = BOOT) -> dict:
    rows = join_features(outcome_rows(tabs), feature_rows)
    main = [r for r in rows if not r["floor_cell"]]
    floor_cells = sorted({r["cell"] for r in rows if r["floor_cell"]})
    doc = {"n_instances": len(rows), "floor_cells_excluded": floor_cells,
           "cell_gap_means": {c: float(np.mean([r["gap"] for r in rows if r["cell"] == c]))
                              for c in sorted({r["cell"] for r in rows})}}
    for key, rs in (("main", main), ("with_floor_cells", rows)):
        doc[key] = {"n": len(rs), "a_correlations": correlations(rs, B), "b_fe_regression": fe_regression(rs, B),
                    "c_leave_one_family_out": leave_one_family_out(rs)}
    doc["feature_summary"] = {f"{r_set}@{D}": {k: float(np.mean([r[k] for r in feature_rows if r["set"] == r_set and r["D"] == D]))
                                              for k in FEATURES + ("n_nodes", "mean_degree")}
                              for r_set, Ds in CELLS.items() for D in Ds}
    return doc


# ---------------------------------------------------------------- summaries
_f, _ci, _p = report._f, report._ci, report._p


def f1s_summary(doc: dict) -> str:
    m = doc["meta"]
    L = ["# Amendment 5, F1-S: lattices at F2's node counts (registered analysis)", "",
         f"Analysed {m['analysed_utc']} at commit {m.get('git_commit', 'n/a')}; {m['units']['n_units']} units. "
         "Primary metric: held-out reach per seed averaged over iterations 91-100. Gap = A4 - A3.", "",
         "## Primary reading (a): structure, F1-S against F2 at the same node count and diameter", "",
         "| D | F1-S A3 / A4 | F2 A3 / A4 | gap F1-S | gap F2 | gap F2 - gap F1-S [95% CI] | p (Holm) | reading |",
         "|---|---|---|---|---|---|---|---|"]
    for D, r in doc["primary_readings"]["a_structure"].items():
        w = r["welch_F2_minus_F1S"]
        L.append(f"| {D} | {_f(r['F1S']['mean_A3'])} / {_f(r['F1S']['mean_A4'])} | {_f(r['F2']['mean_A3'])} / "
                 f"{_f(r['F2']['mean_A4'])} | {_f(r['F1S']['gap_mean'])} | {_f(r['F2']['gap_mean'])} | "
                 f"{_f(w['diff'])} {_ci(w['ci95'])} | {'n/a' if r['p_holm'] is None else _p(r['p_holm'])} | {r['reading']} |")
    b = doc["primary_readings"]["b_size"]
    w = b["welch_F1S_minus_F1"]
    L += ["", "## Primary reading (b): size, lattices of 625 against 1,225 nodes at d = 48", "",
          "| cell | A3 / A4 | gap [95% CI] |", "|---|---|---|",
          f"| F1, 625 nodes (stage A) | {_f(b['F1']['mean_A3'])} / {_f(b['F1']['mean_A4'])} | {_f(b['F1']['gap_mean'])} {_ci(b['F1']['gap_ci95'])} |",
          f"| F1-S, 1,225 nodes | {_f(b['F1S']['mean_A3'])} / {_f(b['F1S']['mean_A4'])} | {_f(b['F1S']['gap_mean'])} {_ci(b['F1S']['gap_ci95'])} |",
          "", f"Gap difference (1,225 - 625): {_f(w['diff'])} {_ci(w['ci95'])}, p = {_p(w['p'])}. **Reading: {b['reading']}.**", "",
          "## Confirmatory tests on F1-S", "",
          "| D | A3 | A4 | A3 - A4 [95% CI] | p_TOST (Holm) | equivalent | reading (floor guard) |", "|---|---|---|---|---|---|---|"]
    for D, r in doc["H1"].items():
        L.append(f"| {D} | {_f(r['mean_A3'])} | {_f(r['mean_A4'])} | {_f(r['difference']['mean'])} {_ci(r['difference']['ci95'])} | "
                 f"{_p(r['p_tost_holm'])} | {'yes' if r['equivalent'] else 'no'} | {r['reading']} |")
    L += ["", "| D | H2 ratio A4 / A3 [95% CI] | p (Holm) | H3 A3 - A5 [95% CI] | p (Holm) |", "|---|---|---|---|---|"]
    for D in doc["H1"]:
        h2, h3 = doc["H2"][D], doc["H3"][D]
        h2s = (f"{_f(h2['ratio_geomean'])} {_ci(h2['ratio_ci95'])} | {_p(h2['p_holm'])}" if h2["tested"]
               else f"not tested ({len(h2['seeds_used'])} seeds) | ")
        L.append(f"| {D} | {h2s} | {_f(h3['t_mean'])} {_ci(h3['t_ci95'])} | {_p(h3['p_holm'])} |")
    rl = doc["reach_levels"]
    L += ["", "## Registered secondary: reach levels (Welch)", ""]
    for arm, w in rl["d48_F1S_minus_F1"].items():
        L.append(f"- d = 48, {arm}: F1-S (1,225) - F1 (625) = {_f(w['diff'])} {_ci(w['ci95'])}")
    for D, w in rl["A4_F1S_minus_F2"].items():
        L.append(f"- d = {D}, A4: F1-S - F2 = {_f(w['diff'])} {_ci(w['ci95'])}")
    de = doc["descriptive"]
    L += ["", "## Descriptive (no reading)", ""]
    for D, w in de["gap_F1S_minus_F1"].items():
        L.append(f"- d = {D}: gap F1-S - gap F1 (stage A; shortcut counts differ) = {_f(w['diff'])} {_ci(w['ci95'])}")
    for D, w in de["gap_F3_minus_F1S"].items():
        L.append(f"- d = {D}: gap F3 - gap F1-S = {_f(w['diff'])} {_ci(w['ci95'])}")
    L += ["", "## Post hoc: priority 1 H1 cells under the floor guard (registered verdicts unchanged)", "",
          "| cell | A3 / A4 | A3 - A4 95% CI | registered reading | with floor guard |", "|---|---|---|---|---|"]
    for k, r in doc["priority1_floor_post_hoc"].items():
        L.append(f"| {k} | {_f(r['mean_A3'])} / {_f(r['mean_A4'])} | {_ci(r['difference_ci95'])} | "
                 f"{r['registered_reading']} | {r['with_floor_guard']} |")
    return "\n".join(L) + "\n"


def f3l_summary(doc: dict) -> str:
    m, h = doc["meta"], doc["H1"]
    L = ["# Amendment 5, F3-L: road graphs at d = 16, 200 iterations (registered analysis)", "",
         f"Analysed {m['analysed_utc']} at commit {m.get('git_commit', 'n/a')}; {m['units']['n_units']} units. "
         "Primary metric: held-out reach per seed averaged over iterations 191-200.", "",
         f"**Reading: {doc['reading']}.**", "",
         "| quantity | value [95% CI] |", "|---|---|",
         f"| A3 / A4, iterations 191-200 | {_f(h['mean_A3'])} / {_f(h['mean_A4'])} |",
         f"| A3 - A4, 191-200 | {_f(h['difference']['mean'])} {_ci(h['difference']['ci95'])} |",
         f"| TOST (+-0.10) p / equivalent | {_p(h['tost']['p_tost'])} / {'yes' if h['equivalent'] else 'no'} |",
         f"| A3 - A4, 91-100 (same runs) | {_f(doc['gap_A3_minus_A4']['91-100']['mean'])} {_ci(doc['gap_A3_minus_A4']['91-100']['ci95'])} |",
         f"| gap change (191-200 minus 91-100) | {_f(doc['gap_change']['mean'])} {_ci(doc['gap_change']['ci95'])} |"]
    for arm, c in doc["convergence"].items():
        L.append(f"| {arm} change 141-150 to 191-200 | {_f(c['mean'])} {_ci(c['ci95'])}{' (still rising)' if c['still_rising'] else ''} |")
    r = doc["reproducibility_vs_F3"]
    L += ["", f"Reproducibility: {r['identical']} of {r['units']} units match the F3 unit of the same seed and arm "
          f"at every iteration 1-100."]
    return "\n".join(L) + "\n"


def features_summary(doc: dict) -> str:
    m = doc["meta"]
    L = ["# Amendment 5: structural features and the A4 - A3 gap (exploratory)", "",
         f"Analysed {m['analysed_utc']} at commit {m.get('git_commit', 'n/a')}. {doc['n_instances']} instances; "
         f"floor cells excluded from the main analysis: {', '.join(doc['floor_cells_excluded']) or 'none'}. "
         "Exploratory: no confirmatory claim, no multiplicity correction.", "",
         "## (a) Spearman correlation with the gap (main analysis)", "",
         "| feature | pooled [95% CI] | mean within cell [95% CI] | cells with variation |", "|---|---|---|---|"]
    for k, r in doc["main"]["a_correlations"].items():
        L.append(f"| {k} | {_f(r['pooled'])} {_ci(r['pooled_ci95'])} | "
                 f"{_f(r.get('within_mean'))} {_ci(r.get('within_mean_ci95'))} | {len(r['cells_defined'])} |")
    b = doc["main"]["b_fe_regression"]
    L += ["", f"## (b) Regression with cell fixed effects (per SD; within-cell R^2 {b['r2_within']:.3f})", "",
          "| column | coefficient [95% CI] |", "|---|---|"]
    for k, v in b["coef_per_sd"].items():
        L.append(f"| {k} | {_f(v)} {_ci(b['coef_ci95'][k])} |")
    if b["dropped_constant_within_cells"]:
        L.append(f"\nDropped (constant within every cell): {', '.join(b['dropped_constant_within_cells'])}")
    L += ["", "## (c) Leave one family out", "", "| held out | instances | Spearman, instances | Spearman, cell means | MAE, cell means |",
          "|---|---|---|---|---|"]
    for fam, r in doc["main"]["c_leave_one_family_out"].items():
        L.append(f"| {fam} | {r['n_test']} | {_f(r['spearman_instances'])} | {_f(r['spearman_cell_means'])} | {_f(r['mae_cell_means'])} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def f1s_figures(doc: dict, fig_dir: pathlib.Path) -> None:
    plt = _plt()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True, facecolor=report.SURFACE)
    for ax, D in zip(axes, (16, 32, 48)):
        report._style(ax)
        ax.axhline(0, color=report.INK2, lw=0.8)
        fams = ["F1", "F1S", "F2", "F3"]
        for i, fam in enumerate(fams):
            c = doc["gap_cells"][f"{fam}@{D}"]
            lo, hi = c["gap_ci95"]
            mk = "o" if not c["floor"] else "x"
            ax.plot([i, i], [lo, hi], color=COLOUR[fam], lw=1.6)
            ax.plot([i], [c["gap_mean"]], mk, color=COLOUR[fam], ms=6, label=LABEL[fam])
        ax.set_xticks(range(len(fams)))
        ax.set_xticklabels(["F1 625", "F1-S", "F2", "F3"], fontsize=8, color=report.INK)
        ax.set_title(f"d = {D}", color=report.INK, fontsize=10)
    axes[0].set_ylabel("gap A4 - A3 in held-out reach", color=report.INK2, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=8, labelcolor=report.INK, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.04, "Mean gap over seeds with 95% CI; x = floor cell (both arms below 0.10). F1-S matches F2's node counts.",
             ha="center", color=report.INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(fig_dir / "followup_f1s_gaps.png", dpi=160, bbox_inches="tight", facecolor=report.SURFACE)
    plt.close(fig)
    _curves(doc["secondary"]["curves"], 100, fig_dir / "followup_f1s_curves.png")


def _curves(curves: dict, n_iter: int, path: pathlib.Path, extra: dict | None = None) -> None:
    plt = _plt()
    Ds = sorted({int(k.split("@")[1]) for k in curves})
    fig, axes = plt.subplots(1, len(Ds), figsize=(3.6 * len(Ds) + 0.6, 3.4), sharey=True, facecolor=report.SURFACE)
    axes = np.atleast_1d(axes)
    for ax, D in zip(axes, Ds):
        report._style(ax)
        ax.axvspan(n_iter - analysis.PRIMARY_WINDOW + 0.5, n_iter + 0.5, color=report.GRID, alpha=0.6, lw=0)
        for arm, (col, label) in report.ARM_STYLE.items():
            for src, ls, suffix in ((curves, "-", ""), (extra or {}, (0, (3, 2)), " (F3, 100 iterations)")):
                c = src.get(f"{arm}@{D}")
                if not c:
                    continue
                x = np.array(c["iterations"])
                ax.plot(x, c["mean"], color=col, lw=1.5, ls=ls, label=label + suffix)
                if ls == "-":
                    ci = np.array([v if v else [m, m] for v, m in zip(c["ci95"], c["mean"])])
                    ax.fill_between(x, ci[:, 0], ci[:, 1], color=col, alpha=0.12, lw=0)
        ax.set_title(f"d = {D}", color=report.INK, fontsize=10)
        ax.set_xlabel("training iteration (200 episodes each)", color=report.INK2, fontsize=8)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(0.5, n_iter + 0.5)
    axes[0].set_ylabel("held-out reach rate", color=report.INK2, fontsize=9)
    h, lab = axes[-1].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=min(4, len(lab)), frameon=False, fontsize=8, labelcolor=report.INK,
               bbox_to_anchor=(0.5, 1.06))
    fig.text(0.5, -0.04, f"Mean over seeds with 95% CI. Shaded: the primary window (final {analysis.PRIMARY_WINDOW} evaluations).",
             ha="center", color=report.INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=report.SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- runners
def _write(folder: pathlib.Path, doc: dict, summary) -> dict:
    text = json.dumps(doc, indent=1, default=report._jsonable)
    (folder / "analysis.json").write_bytes(text.encode())
    doc = json.loads(text)
    (folder / "analysis_summary.md").write_bytes(summary(doc).encode("utf-8"))
    return doc


def _meta(registered: dict) -> dict:
    from dsp import stack
    return {"git_commit": stack.git_commit(), "git_dirty": False, "registered": registered,
            "sha256sums_sha256": stack.sha256_file(ROOT / "prereg" / "SHA256SUMS"),
            "analysed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _new_units(config: str, registered: dict, once: bool = True) -> tuple[dict, dict, pathlib.Path]:
    """Units of an amendment 5 design, checked against the registration in force. once: refuse
    if this design's own analysis.json exists (the features analysis reads F1-S units after the
    F1-S analysis has run, so it passes once=False)."""
    cfg = yaml.safe_load(open(ROOT / config))
    folder = ROOT / "results" / cfg["results_dir"]
    if once and (folder / "analysis.json").exists():
        raise SystemExit(f"{folder / 'analysis.json'} exists: the registered analysis runs once")
    units = report.check_units(folder, cfg, registered, config, accepted=[])
    return units, analysis.table(analysis.load_rows(folder)), folder


def run_f1s(registered: dict, fig_dir: pathlib.Path) -> dict:
    units, tab, folder = _new_units(F1S_CONFIG, registered)
    f1 = analysis.table(manifest_rows(MANIFESTS["F1"], lambda D, a: a in (A3, A4) and D in (16, 32, 48)))
    f2 = analysis.table(manifest_rows(MANIFESTS["F2"], a3a4))
    f3 = analysis.table(manifest_rows(MANIFESTS["F3"], a3a4))
    doc = {"meta": {**_meta(registered), "units": units, "config": F1S_CONFIG}, **f1s_analyse(tab, f1, f2, f3)}
    doc = _write(folder, doc, f1s_summary)
    f1s_figures(doc, fig_dir)
    return doc


def run_f3l(registered: dict, fig_dir: pathlib.Path) -> dict:
    units, tab, folder = _new_units(F3L_CONFIG, registered)
    f3 = analysis.table(manifest_rows(MANIFESTS["F3"], lambda D, a: D == 16 and a in (A3, A4)))
    doc = {"meta": {**_meta(registered), "units": units, "config": F3L_CONFIG}, **f3l_analyse(tab, f3)}
    doc = _write(folder, doc, f3l_summary)
    _curves(doc["secondary"]["curves"], 200, fig_dir / "followup_f3l_curves.png", extra=doc["secondary"]["f3_curves"])
    return doc


def run_features(registered: dict) -> dict:
    folder = ROOT / pathlib.Path(FEATURES_FILE).parent
    if (folder / "analysis.json").exists():
        raise SystemExit(f"{folder / 'analysis.json'} exists: the registered analysis runs once")
    units, f1s_tab, _ = _new_units(F1S_CONFIG, registered, once=False)
    tabs = {"F1": analysis.table(manifest_rows(MANIFESTS["F1"], a3a4)), "F1S": f1s_tab,
            "F2": analysis.table(manifest_rows(MANIFESTS["F2"], a3a4)),
            "F3": analysis.table(manifest_rows(MANIFESTS["F3"], a3a4)),
            "F3T": analysis.table(manifest_rows(MANIFESTS["F3T"], a3a4))}
    feats = json.loads((ROOT / FEATURES_FILE).read_text())
    doc = {"meta": {**_meta(registered), "features_file": FEATURES_FILE, "f1s_units": units,
                    "bootstrap": {"resamples": BOOT, "seed": BOOT_SEED}}, **features_analyse(tabs, feats["rows"])}
    return _write(folder, doc, features_summary)


def main() -> None:
    from dsp import run as driver
    from dsp import stack
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["f1s", "f3l", "features"])
    a = ap.parse_args()
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    need = {"f1s": (F1S_CONFIG, "results/followup_f1_sized/instances.json", MANIFESTS["F1"], MANIFESTS["F2"], MANIFESTS["F3"]),
            "f3l": (F3L_CONFIG, "results/stage_b_f3/instances.json", MANIFESTS["F3"]),
            "features": (F1S_CONFIG, FEATURES_FILE, *MANIFESTS.values())}[a.what]
    registered = driver.check_preregistered(need)
    figs = ROOT / "reports" / "figures"
    doc = {"f1s": lambda: run_f1s(registered, figs), "f3l": lambda: run_f3l(registered, figs),
           "features": lambda: run_features(registered)}[a.what]()
    print({"f1s": f1s_summary, "f3l": f3l_summary, "features": features_summary}[a.what](doc))


if __name__ == "__main__":
    main()
