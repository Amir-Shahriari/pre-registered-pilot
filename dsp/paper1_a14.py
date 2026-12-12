"""Amendment 14 (prereg/amendments/2026-12-11_paper1_exploratory.md): Paper 1's exploratory analyses.

Descriptive throughout: 95% CIs and IQMs, no confirmatory test, no Holm family. Delta = A4 - A3.
Readings under the four-way rule are given for orientation only, labelled "exploratory, uncorrected",
at the margin 0.2 x the earlier full-route reach of the same cell, clamped to [0.05, 0.10]
(MARGIN_RULE). Floor guard: a contrast whose two arms both average below 0.10 is "uninformative (floor)".

E1 matched depth   narrow SAGE at L = 4, 8 (new) with amendment 8's L = 2 units, F2 d32 seeds 0-119:
                   per-seed slope of Delta per doubling of L, beside amendment 8's full-width slope.
E2 GIN             Delta per cell: F1 d32, F2 d32, F3 d16 and d32 (place = unit, training seed place + 600).
E3 baselines       reach of HER, RLPD-style A3 (B1), RLPD-style A4 (B2), JSRL (B3) per cell; Delta under
                   RLPD-style replay (B2 - B1); each against stage B's registered A3/A4 reach of the same
                   cell (Welch, across registrations); JSRL's final hand-over step.
E4 share           Delta at expert_ratio 0.1 and 0.5, F2 d32 and F3 d16; does it keep its sign.
E5 transfer        per agent: mean reach over held-out targets; per arm with 95% CI; Delta under transfer
                   (paired by source seed); transfer / in-instance reach.
E6 DIMACS          amendment 13's T5 units: per-ball Delta against deg4_share and right_angle_share;
                   Spearman with a ball bootstrap (seed BOOT_SEED), quartile means, pooled over regions
                   with region as a stratum; one figure. One row per ball (region, d, ball, A3 and A4
                   reach, Delta, covariates) is saved under e6.balls.
E7 cost            per arm and cell: training wall time, A* calls x A* time per call, stored
                   demonstration transitions, inference time per query, route cost ratio; one figure.
                   Reach is the primary metric (P.primary_reach: mean held-out reach over the last
                   primary_window iterations), as everywhere else. Covers amendment 14's units and the
                   default-setting A3/A4 units of every registered cell in REG (source "registered default").

  python -m dsp.paper1_a14     (once, from a clean tree, after every unit, E5 agent and the E7 benchmark)
"""
from __future__ import annotations

import copy
import json
import math
import pathlib

import numpy as np
import yaml
from scipy import stats

from dsp import ROOT, report
from dsp import paper1_analysis as P
from dsp.followup import _meta, _write
from dsp.paper1_a13 import manifest_reach, unit_seeds

A3, A4, A5 = "A3_goal_adjacent", "A4_full_route", "A5_matched_count"
HER, B1, B2, B3 = "A1_her", "B1_rlpd_goal_entering", "B2_rlpd_full_route", "B3_jsrl"
FLOOR, ALPHA = 0.10, 0.05
BOOT_SEED = 20261213
OUT = ROOT / "results" / "paper1_a14"
FIG = ROOT / "reports" / "figures"
F3_OFFSETS = {"E2": 600, "E3": 900, "E4": 1200}

CONFIGS = {"E1_L4": "configs/paper1_narrow_L4.yaml", "E1_L8": "configs/paper1_narrow_L8.yaml",
           "E2_F1": "configs/paper1_e2_gin_f1.yaml", "E2_F2": "configs/paper1_e2_gin_f2.yaml",
           "E2_F3": "configs/paper1_e2_gin_f3.yaml", "E3_F2": "configs/paper1_e3_base_f2.yaml",
           "E3_F3": "configs/paper1_e3_base_f3.yaml", "E4_r010_F2": "configs/paper1_e4_r010_f2.yaml",
           "E4_r050_F2": "configs/paper1_e4_r050_f2.yaml", "E4_r010_F3": "configs/paper1_e4_r010_f3.yaml",
           "E4_r050_F3": "configs/paper1_e4_r050_f3.yaml"}
E5_CONFIG, E7_CONFIG = "configs/paper1_e5_transfer.yaml", "configs/paper1_e7_cost.yaml"
# registered units read through their manifests: (manifest, d, arms, seeds)
REG = {"stage_a_F1_d32": ("results/stage_a/units.sha256", 32, (A3, A4), range(60)),
       "stage_b_F2_d16": ("results/stage_b_f2/units.sha256", 16, (A3, A4), range(60)),
       "stage_b_F2_d32": ("results/stage_b_f2/units.sha256", 32, (A3, A4), range(60)),
       "stage_b_F3_d16": ("results/stage_b_f3/units.sha256", 16, (A3, A4), range(60)),
       "stage_b_F3_d32": ("results/stage_b_f3/units.sha256", 32, (A3, A4), range(60)),
       "a8_F2_L2": ("results/followup_depth_f2_L2/units.sha256", 32, (A3, A4), range(60, 120)),
       "a10_F2_L2": ("results/followup_embed_f2_L2/units.sha256", 32, (A3, A4), range(120, 180)),
       "a13_F3_s2": ("results/paper1_t12_f3_s2/units.sha256", 32, (A3, A4), range(300, 360))}
A13_T5 = {f"{R}{D}": (f"results/paper1_dimacs_{R.lower()}/units.sha256", D) for R in ("NY", "BAY") for D in (16, 32)}
A13_T5_INSTANCES = {R: f"results/paper1_dimacs_{R.lower()}/instances.json" for R in ("NY", "BAY")}
A8_ANALYSIS = "results/followup_depth/analysis.json"


# ---------------------------------------------------------------- small statistics
def mean_ci(v) -> dict:
    v = np.asarray(list(v), float)
    d = P.paired_difference(v, ALPHA, signflip=False) if len(v) > 1 else {"mean": float(v.mean()), "ci": [float("nan")] * 2}
    return {"n": len(v), "mean": float(v.mean()), "ci95": d["ci"]}


def margin_rule(earlier_a4: float) -> float:
    return float(min(0.10, max(0.05, 0.2 * earlier_a4)))


def contrast(a: dict[int, float], b: dict[int, float], margin: float | None = None) -> dict:
    """Paired a - b by key (seed or place), with the floor guard and an uncorrected orientation reading."""
    if set(a) != set(b):
        raise ValueError("contrast over different keys")
    ks = sorted(a)
    x, y = np.array([a[k] for k in ks]), np.array([b[k] for k in ks])
    out = {"n": len(ks), "mean_a": float(x.mean()), "mean_b": float(y.mean()),
           **{k: v for k, v in P.paired_difference(x - y, ALPHA, signflip=False).items() if k in ("mean", "sd", "ci", "p")}}
    out["floor"] = P.is_floor(x.mean(), y.mean(), FLOOR)
    if out["floor"]:
        out["reading"] = "uninformative (floor)"
    elif margin is not None:
        t = P.tost(x - y, margin, ALPHA)
        r = P.reading(out["p"], t["p_tost"], ALPHA)
        out.update(margin=margin, tost_ci90=t["ci"], reading=f"{r['reading']} (exploratory, uncorrected)")
    return out


def by_place(d: dict[int, float], offset: int) -> dict[int, float]:
    return {s - offset: v for s, v in d.items()}


# ---------------------------------------------------------------- loading
def registered(key: str) -> dict[str, dict[int, float]]:
    m, D, arms, seeds = REG[key]
    r = manifest_reach(m, D, arms, seeds)
    return {a: {s: v for s, (v, _) in r[a].items()} for a in arms}


def registered_rows(key: str) -> dict[tuple[int, str], dict[int, dict]]:
    """{(D, arm): {seed: row}} for a REG cell's default-setting units (E7). manifest_reach first checks every
    unit byte for byte against its manifest and as a clean L = 2 experiment unit."""
    m, D, arms, seeds = REG[key]
    manifest_reach(m, D, arms, seeds)
    folder = (ROOT / m).parent
    return {(D, a): {s: json.loads(report.unit_path(folder, D, s, a).read_text())["row"] for s in seeds}
            for a in arms}


def new_units(config: str, registered_rec: dict) -> tuple[dict, dict, dict]:
    """({(D, arm): {seed: reach}}, {(D, arm): {seed: row}}, check) for one amendment 14 config."""
    cfg = yaml.safe_load(open(ROOT / config))
    folder = ROOT / "results" / cfg["results_dir"]
    inst_path = ROOT / cfg["instances_file"] if cfg.get("instances_file") else folder / "instances.json"
    insts = json.loads(inst_path.read_text())["instances"]
    flat = copy.deepcopy(cfg)
    flat["seeds"] = {"indices": unit_seeds(cfg, insts)}
    check = report.check_units(folder, flat, registered_rec, config, accepted=[])
    reach, rows = {}, {}
    for D, s, arm in report.expected_units(flat):
        u = json.loads(report.unit_path(folder, D, s, arm).read_text())
        reach.setdefault((D, arm), {})[s] = P.primary_reach(u["row"], int(u["config"]["train"]["n_iterations"]),
                                                            int(u["config"]["eval"]["primary_window"]))
        rows.setdefault((D, arm), {})[s] = u["row"]
    return reach, rows, check


# ---------------------------------------------------------------- analyses
def e1(new: dict, reg: dict) -> dict:
    from dsp.depth import slope_per_doubling
    L2 = {a: {**reg["stage_b_F2_d32"][a], **reg["a8_F2_L2"][a]} for a in (A3, A4)}
    cells = {2: L2, 4: {a: new["E1_L4"][(32, a)] for a in (A3, A4)}, 8: {a: new["E1_L8"][(32, a)] for a in (A3, A4)}}
    seeds = sorted(L2[A3])
    g = np.array([[cells[L][A4][s] - cells[L][A3][s] for L in (2, 4, 8)] for s in seeds])
    floor = {L: P.is_floor(np.mean(list(cells[L][A3].values())), np.mean(list(cells[L][A4].values())), FLOOR) for L in cells}
    slopes = slope_per_doubling(g)
    a8 = json.loads((ROOT / A8_ANALYSIS).read_text())["primary"]["families"]["F2"]["gap_slope"]
    return {"slope_per_doubling": mean_ci(slopes), "floor": floor,
            "gap_by_L": {L: mean_ci(g[:, i]) for i, L in enumerate((2, 4, 8))},
            "reach_by_L": {L: {a: mean_ci(cells[L][a].values()) for a in (A3, A4)} for L in cells},
            "full_width_slope_a8": a8, "width": {2: 64, 4: 48, 8: 35}}


def e2(new: dict, reg: dict) -> dict:
    out = {}
    spec = {"F1_d32": ("E2_F1", 32, 0, "stage_a_F1_d32"), "F2_d32": ("E2_F2", 32, 0, "stage_b_F2_d32"),
            "F3_d16": ("E2_F3", 16, F3_OFFSETS["E2"], "stage_b_F3_d16"), "F3_d32": ("E2_F3", 32, F3_OFFSETS["E2"], "stage_b_F3_d32")}
    for cell, (k, D, off, ref) in spec.items():
        a3, a4 = by_place(new[k][(D, A3)], off), by_place(new[k][(D, A4)], off)
        earlier = float(np.mean(list(reg[ref][A4].values())))
        out[cell] = {"delta": contrast(a4, a3, margin_rule(earlier)), "reach": {a: mean_ci(v.values()) for a, v in ((A3, a3), (A4, a4))},
                     "sage_registered": {a: mean_ci(reg[ref][a].values()) for a in (A3, A4)},
                     "sage_delta_registered": contrast(reg[ref][A4], reg[ref][A3])}
    d = {c: out[c]["delta"]["mean"] for c in out}
    out["ordering"] = {"F1_near_zero": abs(d["F1_d32"]) < 0.05, "F2_positive": out["F2_d32"]["delta"]["ci"][0] > 0,
                       "F3_positive": all(out[c]["delta"]["ci"][0] > 0 for c in ("F3_d16", "F3_d32"))}
    return out


def e3(new: dict, rows: dict, reg: dict) -> dict:
    out = {}
    for fam, k, off in (("F2", "E3_F2", 0), ("F3", "E3_F3", F3_OFFSETS["E3"])):
        for D in (16, 32):
            cell = f"{fam}_d{D}"
            r = {a: by_place(new[k][(D, a)], off) for a in (HER, B1, B2, B3)}
            ref = reg[f"stage_b_{cell}"]
            earlier = float(np.mean(list(ref[A4].values())))
            jsrl_h = [rw.get("jsrl", {}).get("final_h") for rw in rows[k][(D, B3)].values()]
            out[cell] = {"reach": {a: mean_ci(v.values()) for a, v in r.items()},
                         "rlpd_delta": contrast(r[B2], r[B1], margin_rule(earlier)),
                         "vs_stage_b": {a: {ref_arm: P.welch(list(r[a].values()), list(ref[ref_arm].values()), ALPHA)
                                            for ref_arm in (A3, A4)} for a in r},
                         "stage_b": {a: mean_ci(ref[a].values()) for a in (A3, A4)},
                         "jsrl_final_h": {"values": jsrl_h,
                                          "share_h0": float(np.mean([h == 0 for h in jsrl_h if h is not None])) if any(h is not None for h in jsrl_h) else None}}
    return out


def e4(new: dict, reg: dict) -> dict:
    out = {}
    for fam, D, off, ref in (("F2", 32, 0, "stage_b_F2_d32"), ("F3", 16, F3_OFFSETS["E4"], "stage_b_F3_d16")):
        earlier = float(np.mean(list(reg[ref][A4].values())))
        for tag, share in (("r010", 0.1), ("r050", 0.5)):
            k = f"E4_{tag}_{fam}"
            a3, a4 = by_place(new[k][(D, A3)], off), by_place(new[k][(D, A4)], off)
            out[f"{fam}_d{D}_share{share}"] = {"delta": contrast(a4, a3, margin_rule(earlier)),
                                               "reach": {a: mean_ci(v.values()) for a, v in ((A3, a3), (A4, a4))}}
        out[f"{fam}_d{D}_share0.3_registered"] = {"delta": contrast(reg[ref][A4], reg[ref][A3])}
    return out


def e5(registered_rec: dict, reg: dict) -> dict:
    from dsp.run import check_preregistered  # noqa: F401  (the registration is checked in main)
    cfg = yaml.safe_load(open(ROOT / E5_CONFIG))
    root = ROOT / "results" / cfg["results_dir"]
    src_reach = {"F3": reg["a13_F3_s2"], "F2": reg["a10_F2_L2"]}
    out = {}
    for fam, spec in cfg["families"].items():
        rec = {}
        for src in spec["sources"]:
            for s in range(int(src["first"]), int(src["first"]) + int(src["n"])):
                for arm in src["arms"]:
                    p = root / "units" / fam / f"s{s}_{arm}.json"
                    u = json.loads(p.read_text())
                    if u["mode"] != "experiment" or u["git_dirty"] or u["prereg"] != registered_rec:
                        raise SystemExit(f"{p}: not a clean agent of the registration in force")
                    rec.setdefault(arm, {})[s] = u["transfer_reach"]
        earlier = float(np.mean(list(src_reach[fam][A4].values())))
        ratio = {a: [rec[a][s] / src_reach[fam][a][s] for s in rec[a] if src_reach[fam][a][s] > 0] for a in rec}
        out[fam] = {"transfer_reach": {a: mean_ci(v.values()) for a, v in rec.items()},
                    "in_instance_reach": {a: mean_ci(src_reach[fam][a].values()) for a in (A3, A4)},
                    "delta_transfer": contrast(rec[A4], rec[A3], margin_rule(earlier)),
                    "delta_in_instance": contrast(src_reach[fam][A4], src_reach[fam][A3]),
                    "ratio_transfer_to_in_instance": {a: mean_ci(v) for a, v in ratio.items() if len(v) > 1},
                    "ratio_of_means": {a: float(np.mean(list(rec[a].values())) / np.mean(list(src_reach[fam][a].values())))
                                       for a in rec if np.mean(list(src_reach[fam][a].values())) > 0}}
    return out


def _spearman_boot(x, y, strata=None, n_boot: int = 10_000, seed: int = BOOT_SEED) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if strata is None:
        strata = np.zeros(len(x), int)
    strata = np.asarray(strata)

    def rho(xx, yy, ss):
        rx = np.concatenate([stats.rankdata(xx[ss == k]) / (ss == k).sum() for k in np.unique(ss)])
        ry = np.concatenate([stats.rankdata(yy[ss == k]) / (ss == k).sum() for k in np.unique(ss)])
        return float(np.corrcoef(rx, ry)[0, 1])
    order = np.argsort(strata, kind="stable")
    x, y, strata = x[order], y[order], strata[order]
    point = rho(x, y, strata)
    rng = np.random.default_rng(seed)
    idx = {k: np.where(strata == k)[0] for k in np.unique(strata)}
    reps = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(v, len(v), replace=True) for v in idx.values()])
        reps.append(rho(x[pick], y[pick], strata[pick]))
    lo, hi = np.nanquantile(reps, [ALPHA / 2, 1 - ALPHA / 2])
    return {"rho": point, "ci95": [float(lo), float(hi)], "n": len(x), "n_boot": n_boot, "seed": seed}


def e6() -> tuple[dict, dict]:
    covs = ("deg4_share", "right_angle_share")
    per_cell, pooled = {}, {}
    for cell, (m, D) in A13_T5.items():
        R = cell.rstrip("0123456789")
        r = manifest_reach(m, D, (A3, A4), range(120))
        inst = {int(i["seed_index"]): i for i in json.loads((ROOT / A13_T5_INSTANCES[R]).read_text())["instances"]
                if int(i["target_diameter"]) == D}
        delta = {s: r[A4][s][0] - r[A3][s][0] for s in range(120)}
        rows = [{"region": R, "d": D, "ball": s, "reach_A3": r[A3][s][0], "reach_A4": r[A4][s][0],
                 "delta": delta[s], **{c: inst[s]["covariates"][c] for c in covs}} for s in range(120)]
        res = {"n": 120, "mean_delta": mean_ci(delta.values())}
        for c in covs:
            x = [row[c] for row in rows]
            y = [row["delta"] for row in rows]
            q = np.quantile(x, [0.25, 0.5, 0.75])
            bins = np.digitize(x, q, right=True)
            res[c] = {"spearman": _spearman_boot(x, y),
                      "quartile_means": {int(b) + 1: mean_ci([y[i] for i in range(len(y)) if bins[i] == b]) for b in range(4)},
                      "quartile_edges": [float(v) for v in q]}
        per_cell[cell] = res
        pooled.setdefault(D, []).extend(rows)
    out = {"cells": per_cell, "pooled": {},
           "balls": [row for D in sorted(pooled) for row in pooled[D]]}       # one row per ball (E6 figure, paper)
    for D, rows in pooled.items():
        strata = [0 if row["region"] == "NY" else 1 for row in rows]
        out["pooled"][f"d{D}"] = {c: _spearman_boot([row[c] for row in rows], [row["delta"] for row in rows], strata)
                                  for c in covs}
    return out, pooled


def _mean_or_none(v: list) -> float | None:
    return float(np.mean(v)) if v else None


def e7(rows: dict, cost: dict, reach: dict, defaults: frozenset | set = frozenset()) -> dict:
    """Per (cell key, arm): means over units of wall time, A* calls, stored transitions, route cost ratio,
    and the primary reach. rows and reach are {key: {(D, arm): {seed: row / primary reach}}}; keys in
    `defaults` are registered default-setting units. A field a unit's row does not record (older rows
    without a `demo` block) is left out of that mean; None when no unit records it."""
    out = {}
    for key, by_cell in rows.items():
        for (D, arm), units in by_cell.items():
            rr = list(units.values())
            demo = [r.get("demo") or {} for r in rr if "demo" in r]
            cr = [r["heldout_median_cost_ratio"] for r in rr if r.get("heldout_median_cost_ratio") is not None]
            ts = [r["train_s"] for r in rr if r.get("train_s") is not None]
            out[f"{key}|d{D}|{arm}"] = {
                "n": len(rr), "source": "registered default" if key in defaults else "amendment 14",
                "train_s": _mean_or_none(ts), "train_s_median": float(np.median(ts)) if ts else None,
                "astar_calls": _mean_or_none([d.get("routes", 0) for d in demo]),
                "stored_transitions": _mean_or_none([d.get("final_expert_pool", d.get("kept_transitions", 0)) or 0
                                                     for d in demo]),
                "median_route_cost_ratio": float(np.median(cr)) if cr else None,
                "reach": float(np.mean([reach[key][(D, arm)][s] for s in units]))}
    return {"units": out, "solvers": cost["cells"], "reach_metric": "primary (mean held-out reach, last primary_window iterations)"}


# ---------------------------------------------------------------- figures and summary
def figures(doc: dict, e6_rows: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    names = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (D, rows) in zip(axes, sorted(e6_rows.items())):
        for R, mk in (("NY", "o"), ("BAY", "s")):
            rr = [r for r in rows if r["region"] == R]
            x = np.array([r["right_angle_share"] for r in rr]); y = np.array([r["delta"] for r in rr])
            q = np.quantile(x, [0, 0.25, 0.5, 0.75, 1])
            b = np.clip(np.digitize(x, q[1:-1], right=True), 0, 3)
            ax.errorbar([x[b == k].mean() for k in range(4)], [y[b == k].mean() for k in range(4)],
                        yerr=[1.96 * y[b == k].std(ddof=1) / math.sqrt((b == k).sum()) for k in range(4)],
                        marker=mk, capsize=3, label=R)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_title(f"DIMACS d = {D}"); ax.set_xlabel("right-angle share (quartile means)")
    axes[0].set_ylabel("Δ = A4 − A3 (per ball)"); axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "a14_e6_dimacs_structure.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    names.append("a14_e6_dimacs_structure.png")
    u = doc["e7"]["units"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for src, mk in (("amendment 14", "o"), ("registered default", "s")):
        vv = [v for v in u.values() if v.get("source", "amendment 14") == src]
        a = [v for v in vv if v["stored_transitions"] is not None]
        b = [v for v in vv if v["train_s"] is not None]
        axes[0].scatter([v["stored_transitions"] for v in a], [v["reach"] for v in a], s=12, marker=mk, label=src)
        axes[1].scatter([v["train_s"] / 60 for v in b], [v["reach"] for v in b], s=12, marker=mk, label=src)
    axes[0].set_xlabel("stored demonstration transitions"); axes[1].set_xlabel("training wall time (min)")
    axes[0].set_ylabel("held-out reach (primary, last 10 iterations)"); axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "a14_e7_cost.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    names.append("a14_e7_cost.png")
    return names


def _f(c: dict) -> str:
    return f"{c['mean']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]" if "ci" in c else f"{c['mean']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]"


def summary(doc: dict) -> str:
    L = ["# Amendment 14: exploratory analyses (registered, run once; descriptive)", "",
         f"Commit {doc['meta']['git_commit']}; Delta = A4 - A3. Readings are exploratory and uncorrected.", ""]
    e = doc["e1"]
    L += ["## E1 matched depth (narrow SAGE, F2 d32, 120 seeds)", "",
          f"- slope of Delta per doubling: {_f(e['slope_per_doubling'])}; amendment 8 full width: "
          f"{e['full_width_slope_a8']['mean']:.3f} [{e['full_width_slope_a8']['ci'][0]:.3f}, {e['full_width_slope_a8']['ci'][1]:.3f}]"]
    L += [f"- L = {L_}: Delta {_f(v)}" for L_, v in e["gap_by_L"].items()]
    L += ["", "## E2 GIN", ""] + [f"- {c}: Delta {_f(v['delta'])}; {v['delta'].get('reading', '')}"
                                  for c, v in doc["e2"].items() if c != "ordering"]
    L += [f"- ordering: {doc['e2']['ordering']}", "", "## E3 baselines", ""]
    for c, v in doc["e3"].items():
        L.append(f"- {c}: " + "; ".join(f"{a} {_f(r)}" for a, r in v["reach"].items())
                 + f"; RLPD Delta {_f(v['rlpd_delta'])}; JSRL h = 0 share {v['jsrl_final_h']['share_h0']}")
    L += ["", "## E4 demonstration share", ""] + [f"- {c}: Delta {_f(v['delta'])}" for c, v in doc["e4"].items()]
    L += ["", "## E5 transfer", ""]
    for fam, v in doc["e5"].items():
        L.append(f"- {fam}: transfer " + "; ".join(f"{a} {_f(r)}" for a, r in v["transfer_reach"].items())
                 + f"; Delta transfer {_f(v['delta_transfer'])}; Delta in-instance {_f(v['delta_in_instance'])}")
    L += ["", "## E6 DIMACS structure (one seed per ball; planned 2026-12-09, before amendment 13 ran)", ""]
    for c, v in doc["e6"]["cells"].items():
        L.append(f"- {c}: Spearman(Delta, deg4) {v['deg4_share']['spearman']['rho']:+.2f} "
                 f"[{v['deg4_share']['spearman']['ci95'][0]:+.2f}, {v['deg4_share']['spearman']['ci95'][1]:+.2f}]; "
                 f"(Delta, right angle) {v['right_angle_share']['spearman']['rho']:+.2f} "
                 f"[{v['right_angle_share']['spearman']['ci95'][0]:+.2f}, {v['right_angle_share']['spearman']['ci95'][1]:+.2f}]")
    L += ["", "## E7 cost: see analysis.json (e7) and reports/figures/a14_e7_cost.png", ""]
    return "\n".join(L) + "\n"


def run(registered_rec: dict, out_dir: pathlib.Path = OUT) -> dict:
    if (out_dir / "analysis.json").exists():
        raise SystemExit(f"{out_dir / 'analysis.json'} exists: the registered analysis runs once")
    reg = {k: registered(k) for k in REG}
    new, rows, checks = {}, {}, {}
    for k, c in CONFIGS.items():
        new[k], rows[k], checks[k] = new_units(c, registered_rec)
    cost = json.loads((ROOT / "results" / "paper1_e7" / "cost_bench.json").read_text())
    e6_doc, e6_rows = e6()
    defaults = {f"default:{k}": registered_rows(k) for k in REG}
    default_reach = {f"default:{k}": {(REG[k][1], a): v for a, v in reg[k].items()} for k in REG}
    doc = {"meta": {**_meta(registered_rec), "checks": checks, "configs": CONFIGS, "boot_seed": BOOT_SEED,
                    "margin_rule": "0.2 x earlier full-route reach of the cell, clamped to [0.05, 0.10]"},
           "e1": e1(new, reg), "e2": e2(new, reg), "e3": e3(new, rows, reg), "e4": e4(new, reg),
           "e5": e5(registered_rec, reg), "e6": e6_doc,
           "e7": e7({**rows, **defaults}, cost, {**new, **default_reach}, defaults=set(defaults))}
    doc["meta"]["figures"] = figures(doc, e6_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    return _write(out_dir, doc, summary)


def main() -> None:
    import sys
    from dsp import run as driver
    from dsp import stack
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    need = (*CONFIGS.values(), E5_CONFIG, E7_CONFIG, *(v[0] for v in REG.values()),
            *(v[0] for v in A13_T5.values()), *A13_T5_INSTANCES.values(), A8_ANALYSIS,
            "dsp/paper1_a14.py", "dsp/paper1_analysis.py", "dsp/paper1_a13.py", "dsp/transfer_eval.py",
            "dsp/cost_bench.py")
    registered_rec = driver.check_preregistered(need)
    doc = run(registered_rec)
    sys.stdout.buffer.write(summary(doc).encode("utf-8"))


if __name__ == "__main__":
    main()
