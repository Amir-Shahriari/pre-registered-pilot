"""M2: dev learning curves -> budget B* (rule: reports/m2_budget_rule.md), runtime inputs and
the SDs of paired differences for the power table.

Usage: .venv/Scripts/python.exe scripts/dev_curves.py [results/dev]
Writes results/dev/dev_summary.json and reports/figures/m2_dev_curves.png.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsp import analysis as A  # noqa: E402

RULE_ARMS = ("A3_goal_adjacent", "A4_full_route", "A5_matched_count")
RULE_D = (16, 32, 48)
TOL = 0.03
K_GRID = range(10, 61, 5)
CONTRASTS = (("A3_goal_adjacent", "A4_full_route"), ("A3_goal_adjacent", "A5_matched_count"),
             ("A3_goal_adjacent", "A0_cold"), ("A3_goal_adjacent", "A2_pretrain_once"),
             ("A4_full_route", "A0_cold"), ("A4_full_route", "A2_pretrain_once"),
             ("A3_native", "A4_full_route"))


def load(folder: pathlib.Path) -> tuple[list[dict], dict]:
    units = [json.load(open(p)) for p in sorted(folder.glob("units/d*/s*_*.json"))]
    if not units:
        raise SystemExit(f"no units in {folder}")
    commits = {u["stack"]["git_commit"] for u in units}
    # Units that ran before the pre-seed extension (dsp.arms.preseed_routes) must not have needed
    # it: the extension acts only on an empty 3-state library, so a non-empty one is unchanged.
    for u in units:
        d = u["row"]["demo"]
        if u["row"]["arm"] not in ("A0_cold", "A1_her") and "preseed_states" not in d:
            assert d["preseed_routes"] >= 1, (u["row"]["arm"], u["row"]["target_diameter"], u["row"]["seed"])
    K = units[0]["config"]["train"]["n_iterations"]
    for u in units:
        r, st = u["row"], u["stack"]
        assert u["mode"] == "dev" and st["git_dirty"] is False
        assert r["device_used"].split(":")[0] == st["device"] == u["config"]["device"]
        assert [c["iterations"] for c in r["curve"]] == list(range(1, K + 1)), r["arm"]
        assert r["diameter"] == r["target_diameter"] and r["n_nodes"] == 625
        assert len(r["iter_train_s"]) == K
    # every arm at a (D, seed) saw the same evaluation states and held-out starts at every checkpoint
    by = defaultdict(list)
    for u in units:
        by[(u["row"]["target_diameter"], u["row"]["seed"])].append(u["row"])
    for key, rows in by.items():
        for k in range(K):
            assert len({(r["curve"][k]["eval_state_digest"], tuple(r["curve"][k]["heldout_starts"])) for r in rows}) == 1, key
    return [u["row"] for u in units], {"commits": sorted(c for c in commits if c), "K": K,
                                       "n_units": len(units), "device": units[0]["stack"]["device"]}


def curves(rows: list[dict], K: int) -> dict:
    """m[(arm, D)] = array over k = 1..K of the seed-mean held-out reach rate."""
    acc = defaultdict(list)
    for r in rows:
        acc[(r["arm"], r["target_diameter"])].append([c["heldout_reach_rate"] for c in r["curve"]])
    return {key: np.mean(np.array(v), axis=0) for key, v in acc.items()}, {key: len(v) for key, v in acc.items()}


def smooth(m: np.ndarray, k: int) -> float:
    return float(np.mean(m[k - 5:k]))          # checkpoints k-4..k (1-based)


def budget_rule(m: dict, K: int) -> dict:
    end = {key: smooth(v, K) for key, v in m.items()}
    table = {}
    B = None
    for k in K_GRID:
        ok = {f"{a}@{D}": smooth(m[(a, D)], k) >= end[(a, D)] - TOL for a in RULE_ARMS for D in RULE_D}
        table[k] = {"s": {f"{a}@{D}": smooth(m[(a, D)], k) for a in RULE_ARMS for D in RULE_D}, "pass": ok}
        if B is None and all(ok.values()):
            B = k
    peaks = {f"{a}@{D}": {"peak_s": max(smooth(v, k) for k in range(5, K + 1)), "end_s": end[(a, D)]}
             for (a, D), v in m.items()}
    flagged = {k: v for k, v in peaks.items() if v["peak_s"] > v["end_s"] + 0.05}
    still_rising = [] if B != K else [k for k, ok in table[K - 5]["pass"].items() if not ok]
    return {"B_star": B, "end_levels": {f"{a}@{D}": e for (a, D), e in end.items()}, "table": table,
            "falling_curves": flagged, "still_rising_at_K": still_rising}


def paired_sds(rows: list[dict], k: int) -> dict:
    """SD over seeds of the per-seed paired difference in held-out reach at checkpoint k, and of
    the per-seed log cost-ratio difference (A4 vs A3, jointly reached queries)."""
    tab = defaultdict(dict)
    for r in rows:
        c = r["curve"][k - 1]
        tab[(r["target_diameter"], r["arm"])][r["seed"]] = c
    out = {}
    for D in sorted({d for d, _ in tab}):
        for a, b in CONTRASTS:
            if (D, a) not in tab or (D, b) not in tab:
                continue
            seeds = sorted(tab[(D, a)])
            d = np.array([tab[(D, a)][s]["heldout_reach_rate"] - tab[(D, b)][s]["heldout_reach_rate"] for s in seeds])
            out[f"{a}-{b}@{D}"] = {"n": len(d), "mean": float(d.mean()), "sd": float(d.std(ddof=1))}
        lr = []
        for s in sorted(tab[(D, "A3_goal_adjacent")]):
            c3, c4 = tab[(D, "A3_goal_adjacent")][s], tab[(D, "A4_full_route")][s]
            joint = [i for i, (x, y) in enumerate(zip(c3["reach_300"], c4["reach_300"])) if x == y == "1"]
            if len(joint) >= A.H2_MIN_JOINT:
                r3 = np.median([c3["cost"][i] / c3["dijkstra_cost"][i] for i in joint])
                r4 = np.median([c4["cost"][i] / c4["dijkstra_cost"][i] for i in joint])
                lr.append(math.log(r4 / r3))
        out[f"logcost_A4/A3@{D}"] = {"n": len(lr), "mean": float(np.mean(lr)) if lr else None,
                                     "sd": float(np.std(lr, ddof=1)) if len(lr) > 1 else None}
    return out


def paired_sds_window(rows: list[dict], B: int) -> dict:
    """The same SDs for the registered primary metric (dsp.analysis: held-out reach averaged over
    the evaluations after the final PRIMARY_WINDOW iterations of a B-iteration run) and the H2
    statistic pooled over that window, computed with the analysis code itself."""
    tab = A.table([A.prepare(r, B) for r in rows])
    out = {}
    for D in sorted({d for d, _ in tab}):
        for a, b in CONTRASTS:
            if (D, a) not in tab or (D, b) not in tab:
                continue
            _, va, vb = A.paired_values(tab, D, a, b)
            d = va - vb
            out[f"{a}-{b}@{D}"] = {"n": len(d), "mean": float(d.mean()), "sd": float(d.std(ddof=1))}
        lr = [A.joint_log_cost_ratio(tab[(D, "A4_full_route")][s], tab[(D, "A3_goal_adjacent")][s])
              for s in sorted(tab[(D, "A3_goal_adjacent")])]
        lr = [v for v, _ in lr if v is not None]
        out[f"logcost_A4/A3@{D}"] = {"n": len(lr), "mean": float(np.mean(lr)) if lr else None,
                                     "sd": float(np.std(lr, ddof=1)) if len(lr) > 1 else None}
    return out


def timings(rows: list[dict], k: int) -> dict:
    """Seconds per unit for a k-iteration run, by (D, arm): the cumulative training time at
    iteration k (pre-seed and pretraining included), median and max over seeds."""
    acc = defaultdict(list)
    for r in rows:
        acc[f"{r['arm']}@{r['target_diameter']}"].append(r["iter_train_s"][k - 1])
    return {key: {"median": float(np.median(v)), "max": float(np.max(v)), "mean": float(np.mean(v))}
            for key, v in sorted(acc.items())}


def figure(m: dict, n: dict, B: int | None, K: int, out: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = ("A0_cold", "A1_her", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route",
            "A5_matched_count", "A3_native")
    colors = dict(zip(arms, ("#9e9e9e", "#bdbdbd", "#8d6e63", "#1e88e5", "#d81b60", "#43a047", "#90caf9")))
    styles = {"A3_native": "--", "A1_her": ":"}
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    ks = np.arange(1, K + 1)
    for ax, D in zip(axes, (6, 16, 32, 48)):
        for a in arms:
            if (a, D) in m:
                ax.plot(ks, m[(a, D)], styles.get(a, "-"), color=colors[a], lw=1.6,
                        label=a.replace("_", " "))
        if B:
            ax.axvline(B, color="k", lw=0.8, ls="--")
        ax.axvline(10, color="#bbbbbb", lw=0.6)
        ax.set_title(f"d = {D}" + ("  (descriptive)" if D == 6 else ""))
        ax.set_xlabel("iterations (x200 episodes)")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(f"held-out reach (budget 300)\nmean of {max(n.values())} dev seeds")
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Dev learning curves. Grey line: thesis budget (10). Dashed: B* = {B}", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)


def main() -> None:
    folder = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/dev")
    rows, meta = load(folder)
    K = meta["K"]
    m, n = curves(rows, K)
    rule = budget_rule(m, K)
    B = rule["B_star"]
    summary = {"meta": meta, "seeds_per_cell": {f"{a}@{D}": v for (a, D), v in n.items()},
               "rule": rule, "paired_sd_at_B": paired_sds(rows, B),
               "paired_sd_window_at_B": paired_sds_window(rows, B), "timings_at_B": timings(rows, B),
               "timings_at_K": timings(rows, K),
               "curves": {f"{a}@{D}": v.tolist() for (a, D), v in m.items()},
               "eval_redraws_max": max(c["eval_state_redraws"] for r in rows for c in r["curve"])}
    (folder / "dev_summary.json").write_bytes(json.dumps(summary, indent=1).encode())
    figure(m, n, B, K, ROOT / "reports" / "figures" / "m2_dev_curves.png")
    print(f"{meta['n_units']} units, K = {K}, commits {meta['commits']}, device {meta['device']}")
    print(f"B* = {B}  (falling curves: {list(rule['falling_curves'])}; still rising at K: {rule['still_rising_at_K']})")
    print("smoothed seed-mean held-out reach s(k), rule arms:")
    print("k   " + "  ".join(f"{a[:2]}@{D:<2}" for a in RULE_ARMS for D in RULE_D))
    for k, t in rule["table"].items():
        print(f"{k:<3} " + "  ".join(f"{t['s'][f'{a}@{D}']:.2f}{'*' if t['pass'][f'{a}@{D}'] else ' '}"
                                    for a in RULE_ARMS for D in RULE_D))
    print("end " + "  ".join(f"{rule['end_levels'][f'{a}@{D}']:.2f} " for a in RULE_ARMS for D in RULE_D))


if __name__ == "__main__":
    main()
