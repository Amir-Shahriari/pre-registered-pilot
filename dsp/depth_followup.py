"""Amendment 8 (prereg/amendments/2026-11-29_depth_retargeted.md): the depth axis retargeted to
where the A4 - A3 gap exists, F2 (random geometric graphs) and F1-S (529-node lattice) at d = 32.

Data: held-out reach averaged over iterations 91-100 (the primary metric) of A3 and A4, seeds
0-119, at L = 2, 4 and 8 message-passing layers.
- L = 2, seeds 0-59: the registered stage B (F2) and amendment 5 (F1-S) units, read only through
  their manifests, byte for byte.
- L = 2, seeds 60-119, and L = 4 and 8, seeds 0-119: this amendment's units, checked against the
  registration in force.
Every unit of a seed index must carry the same instance (scripts/depth_instances.py).

Per seed and family, g(L) = A4 - A3. The slope per doubling of L is the least-squares slope of g
on log2 L, (g(8) - g(2)) / 2 (dsp/depth.slope_per_doubling).
- P1: the mean F2 slope, one-sample t against 0, two-sided.
- P2: the mean F2 slope minus the mean F1-S slope, Welch t, two-sided.
- Holm over P1 and P2.
- Floor guard per (family, L): A3 and A4 both average below 0.10. If L = 8 is a floor cell the
  family's slope is g(4) - g(2) (labelled); if L = 4 (or L = 2) is also one, the family is
  uninformative, and so is every test that uses it.
Readings: READINGS_P1 / READINGS_P2 below. The substitution reading needs both a shrinking gap and
rising A3 reach (A3's own slope, one-sample t, CI above 0).
Secondary (no reading): arm and gap means per (family, L), H1 TOST at +-0.10 per (family, L),
A4 slopes, curvature g(2) - 2 g(4) + g(8), the H2 cost ratio per (family, L), learning curves.

  python -m dsp.depth_followup     (once, from a clean tree, after every unit exists)
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import yaml

from dsp import ROOT, analysis, report
from dsp.analysis import _mean_ci, holm, paired_t, tost_paired
from dsp.depth import slope_per_doubling, welch
from dsp.followup import _meta, _write, analysis_sha256
from dsp.sensitivity import FLOOR

A3, A4 = "A3_goal_adjacent", "A4_full_route"
ARMS = (A3, A4)
D = 32
LAYERS = (2, 4, 8)
FAMILIES = ("F2", "F1S")
SEEDS = tuple(range(120))
REUSED_SEEDS = tuple(range(60))
ALPHA = 0.05
PARTIAL_MARGIN = 0.03          # per doubling: 0.06 over L = 2 -> 8, about half the L = 2 gap (0.128)
OUT = ROOT / "results" / "followup_depth"
FIGURE = "followup_depth_gaps.png"
CONFIGS = {(f, L): f"configs/followup_depth_{f.lower()}_L{L}.yaml" for f in FAMILIES for L in LAYERS}
INSTANCES = {"F2": "results/followup_depth_f2/instances.json",
             "F1S": "results/followup_depth_f1s/instances.json"}
MANIFESTS = {"F2": "results/stage_b_f2/units.sha256", "F1S": "results/followup_f1_sized/units.sha256"}

UNINFORMATIVE = "uninformative (floor)"
READINGS_P1 = {
    "substitution": "depth substitutes for route knowledge on random geometric graphs",
    "shrinks_without_a3": "the gap shrinks with depth, but not because goal-entering steps improve",
    "widens": "depth widens the gap",
    "partial": "depth closes less than half the gap by L = 8 (at most a partial effect)",
    "inconclusive": "inconclusive",
    "uninformative": UNINFORMATIVE}
READINGS_P2 = {
    "shrinks": "the structure difference shrinks with depth",
    "grows": "the structure difference grows with depth",
    "none": "no evidence that depth changes the structure difference",
    "uninformative": UNINFORMATIVE}


# ---------------------------------------------------------------- loading
def manifest_units(manifest: str) -> dict[tuple[int, str], dict]:
    """{(seed, arm): unit} for the d = 32 A3/A4 units, seeds 0-59, listed in a registered
    manifest, each checked byte for byte and as a clean experiment unit."""
    out = {}
    for line in (ROOT / manifest).read_text().splitlines():
        if not line.strip():
            continue
        h, rel = line.split(maxsplit=1)
        rel = rel.strip().lstrip("*")
        name = pathlib.PurePosixPath(rel)
        d, (s, arm) = int(name.parent.name[1:]), name.stem.split("_", 1)
        if d != D or arm not in ARMS or int(s[1:]) not in REUSED_SEEDS:
            continue
        p = ROOT / rel
        if analysis_sha256(p) != h:
            raise SystemExit(f"{rel} differs from {manifest}")
        u = json.loads(p.read_text())
        if u["mode"] != "experiment" or u["stack"]["git_dirty"]:
            raise SystemExit(f"{rel}: not a clean experiment unit")
        if int(u["row"].get("n_layers", 2)) != 2:
            raise SystemExit(f"{rel}: not an L = 2 unit")
        out[(int(s[1:]), arm)] = u
    return out


def new_units(config: str, registered: dict) -> tuple[dict, dict[tuple[int, str], dict]]:
    cfg = yaml.safe_load(open(ROOT / config))
    folder = ROOT / "results" / cfg["results_dir"]
    check = report.check_units(folder, cfg, registered, config, accepted=[])
    units = {}
    for p in sorted(folder.glob("units/d*/s*_*.json")):
        u = json.loads(p.read_text())
        if int(u["row"]["n_layers"]) != int(cfg["model"]["n_layers"]):
            raise SystemExit(f"{p}: n_layers {u['row']['n_layers']}, config {cfg['model']['n_layers']}")
        units[(int(u["row"]["seed"]), u["row"]["arm"])] = u
    return check, units


def same_instances(units_by_cell: dict, instances: dict[str, dict[int, dict]]) -> None:
    """Every unit of (family, seed) carries the instance of that seed in the family's file."""
    for (fam, L), units in units_by_cell.items():
        for (s, arm), u in units.items():
            if json.dumps(u["instance"], sort_keys=True) != json.dumps(instances[fam][s], sort_keys=True):
                raise SystemExit(f"{fam} L = {L} seed {s} {arm}: instance differs from {INSTANCES[fam]}")


def build_table(units_by_cell: dict) -> dict:
    """{(family, L): {(D, arm): {seed: prepared row}}}, each cell with every seed and arm."""
    tab = {}
    for (fam, L), units in units_by_cell.items():
        rows = [analysis.prepare(u["row"], int(u["config"]["train"]["n_iterations"])) for u in units.values()]
        t = analysis.table(rows)
        for arm in ARMS:
            if sorted(t.get((D, arm), {})) != list(SEEDS):
                raise SystemExit(f"{fam} L = {L} {arm}: seeds are not 0-{len(SEEDS) - 1}")
        tab[(fam, L)] = t
    return tab


# ---------------------------------------------------------------- statistics
def reach(tab: dict, fam: str, L: int, arm: str) -> np.ndarray:
    return np.array([tab[(fam, L)][(D, arm)][s]["primary_reach"] for s in SEEDS])


def is_floor(a3: np.ndarray, a4: np.ndarray) -> bool:
    return float(a3.mean()) < FLOOR and float(a4.mean()) < FLOOR


def layers_used(floor: dict[int, bool]) -> tuple[int, ...] | None:
    """The registered fallback: all three depths; L = 2 and 4 if only L = 8 is a floor cell;
    otherwise None (uninformative)."""
    if not floor[2] and not floor[4] and not floor[8]:
        return (2, 4, 8)
    if not floor[2] and not floor[4]:
        return (2, 4)
    return None


def slope(m: np.ndarray, used: tuple[int, ...]) -> np.ndarray:
    """m: [seeds x 3] values at L = 2, 4, 8. Per-seed slope per doubling over the depths used."""
    if used == (2, 4, 8):
        return slope_per_doubling(m)
    if used == (2, 4):
        return m[:, 1] - m[:, 0]
    raise ValueError(used)


def family_block(tab: dict, fam: str) -> dict:
    a3 = np.column_stack([reach(tab, fam, L, A3) for L in LAYERS])
    a4 = np.column_stack([reach(tab, fam, L, A4) for L in LAYERS])
    g = a4 - a3
    floor = {L: is_floor(a3[:, i], a4[:, i]) for i, L in enumerate(LAYERS)}
    used = layers_used(floor)
    out = {"floor": {str(L): v for L, v in floor.items()}, "layers_used": list(used) if used else None}
    if used is not None:
        out["gap_slope"] = paired_t(slope(g, used))
        out["a3_slope"] = paired_t(slope(a3, used))
        out["a4_slope"] = paired_t(slope(a4, used))
        out["gap_slope_tost"] = tost_paired(slope(g, used), PARTIAL_MARGIN)
        out["_slopes"] = slope(g, used)
    return out


def reading_p1(f2: dict, p1_holm: float | None) -> str:
    if f2["layers_used"] is None:
        return "uninformative"
    t = f2["gap_slope"]
    if p1_holm < ALPHA and t["mean"] < 0:
        a3 = f2["a3_slope"]
        return "substitution" if a3["p"] < ALPHA and a3["mean"] > 0 else "shrinks_without_a3"
    if p1_holm < ALPHA and t["mean"] > 0:
        return "widens"
    if f2["gap_slope_tost"]["p_tost"] < ALPHA:
        return "partial"
    return "inconclusive"


def reading_p2(p2: dict | None, p2_holm: float | None) -> str:
    if p2 is None:
        return "uninformative"
    if p2_holm < ALPHA:
        return "shrinks" if p2["diff"] < 0 else "grows"
    return "none"


def primary(tab: dict) -> dict:
    fams = {f: family_block(tab, f) for f in FAMILIES}
    pv = {}
    if fams["F2"]["layers_used"] is not None:
        pv["P1"] = fams["F2"]["gap_slope"]["p"]
    p2 = None
    if fams["F2"]["layers_used"] is not None and fams["F1S"]["layers_used"] is not None:
        p2 = welch(fams["F2"]["_slopes"], fams["F1S"]["_slopes"])
        p2["layers_used"] = {"F2": fams["F2"]["layers_used"], "F1S": fams["F1S"]["layers_used"]}
        pv["P2"] = p2["p"]
    adj = holm(pv) if pv else {}
    for f in fams.values():
        f.pop("_slopes", None)
    r1 = reading_p1(fams["F2"], adj.get("P1"))
    r2 = reading_p2(p2, adj.get("P2"))
    return {"families": fams,
            "P1": {"test": "F2 gap slope per doubling", "p_holm": adj.get("P1"),
                   "reading_key": r1, "reading": READINGS_P1[r1]},
            "P2": {"test": "F2 minus F1-S gap slope (Welch)", **(p2 or {}), "p_holm": adj.get("P2"),
                   "reading_key": r2, "reading": READINGS_P2[r2]}}


def secondary(tab: dict) -> dict:
    out = {"arm_means": {}, "gap_means": {}, "h1_tost": {}, "curvature": {}, "h2_cost": {}, "curves": {}}
    for fam in FAMILIES:
        g = np.column_stack([reach(tab, fam, L, A4) - reach(tab, fam, L, A3) for L in LAYERS])
        out["curvature"][fam] = _mean_ci(g[:, 0] - 2 * g[:, 1] + g[:, 2])
        for i, L in enumerate(LAYERS):
            key = f"{fam}@L{L}"
            a3, a4 = reach(tab, fam, L, A3), reach(tab, fam, L, A4)
            out["arm_means"][key] = {A3: _mean_ci(a3), A4: _mean_ci(a4)}
            out["gap_means"][key] = _mean_ci(g[:, i])
            out["h1_tost"][key] = {**tost_paired(a3 - a4), "floor": is_floor(a3, a4)}
            out["h2_cost"][key] = analysis.h2(tab[(fam, L)], diameters=(D,))[D]
            out["curves"][key] = analysis.curves(tab[(fam, L)])
    return out


def analyse(tab: dict) -> dict:
    return {"primary": primary(tab), "secondary": secondary(tab)}


# ---------------------------------------------------------------- outputs
def _ci(c: dict) -> str:
    lo, hi = c["ci95"]
    return f"{c['mean']:.3f} [{lo:.3f}, {hi:.3f}]"


def summary(doc: dict) -> str:
    P, S = doc["primary"], doc["secondary"]
    lines = ["# Amendment 8: the depth axis at d = 32 (run once)", "",
             f"- **P1 (F2):** {P['P1']['reading']}",
             f"- **P2 (F2 vs F1-S):** {P['P2']['reading']}", "",
             "## Slopes per doubling of L (per seed, A4 - A3 unless named)", "",
             "| Family | Depths used | Gap slope [95% CI] | p | A3 slope | A4 slope | TOST ±0.03 p |",
             "|---|---|---|---|---|---|---|"]
    for fam in FAMILIES:
        f = P["families"][fam]
        if f["layers_used"] is None:
            lines.append(f"| {fam} | uninformative (floor) | | | | | |")
            continue
        lines.append(f"| {fam} | {f['layers_used']} | {_ci(f['gap_slope'])} | {f['gap_slope']['p']:.4f} | "
                     f"{_ci(f['a3_slope'])} | {_ci(f['a4_slope'])} | {f['gap_slope_tost']['p_tost']:.4f} |")
    lines += ["", f"- P1 Holm p: {P['P1']['p_holm']}", f"- P2 difference: "
              + (f"{P['P2']['diff']:.4f} [{P['P2']['ci95'][0]:.4f}, {P['P2']['ci95'][1]:.4f}], "
                 f"Holm p {P['P2']['p_holm']}" if "diff" in P["P2"] else "not computed"), "",
              "## Reach per depth (secondary)", "",
              "| Cell | A3 | A4 | Gap A4 - A3 | H1 TOST p (unadjusted) | floor |", "|---|---|---|---|---|---|"]
    for fam in FAMILIES:
        for L in LAYERS:
            k = f"{fam}@L{L}"
            am = S["arm_means"][k]
            lines.append(f"| {k} | {_ci(am[A3])} | {_ci(am[A4])} | {_ci(S['gap_means'][k])} | "
                         f"{S['h1_tost'][k]['p_tost']:.4f} | {S['h1_tost'][k]['floor']} |")
    lines += ["", "Curvature g(2) - 2g(4) + g(8): "
              + "; ".join(f"{fam} {_ci(S['curvature'][fam])}" for fam in FAMILIES), ""]
    return "\n".join(lines) + "\n"


def figure(doc: dict, fig_dir: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dsp.followup import COLOUR, LABEL
    S = doc["secondary"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for fam in FAMILIES:
        c = COLOUR[fam]
        g = [S["gap_means"][f"{fam}@L{L}"] for L in LAYERS]
        axes[0].errorbar(LAYERS, [x["mean"] for x in g],
                         yerr=[[x["mean"] - x["ci95"][0] for x in g], [x["ci95"][1] - x["mean"] for x in g]],
                         color=c, lw=2, marker="o", ms=8, capsize=3, label=LABEL[fam])
        for arm, ls in ((A3, "--"), (A4, "-")):
            m = [S["arm_means"][f"{fam}@L{L}"][arm]["mean"] for L in LAYERS]
            axes[1].plot(LAYERS, m, color=c, ls=ls, lw=2, marker="o", ms=8,
                         label=f"{LABEL[fam]}, {'goal-entering (A3)' if arm == A3 else 'full routes (A4)'}")
    axes[0].axhline(0, color="#888888", lw=1)
    axes[0].set_ylabel("A4 - A3, held-out reach")
    axes[1].set_ylabel("held-out reach (iterations 91-100)")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(LAYERS, [str(L) for L in LAYERS])
        ax.set_xlabel("message-passing layers L")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=7)
    fig.text(0.5, -0.03, "d = 32, 120 seeds per cell. Means with 95% CI.", ha="center", fontsize=8)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / FIGURE, dpi=150, bbox_inches="tight")
    plt.close(fig)


def load(registered: dict) -> tuple[dict, dict]:
    instances = {f: {int(i["seed_index"]): i for i in json.loads((ROOT / p).read_text())["instances"]}
                 for f, p in INSTANCES.items()}
    checks, cells = {}, {}
    for fam in FAMILIES:
        reused = manifest_units(MANIFESTS[fam])
        if len(reused) != len(REUSED_SEEDS) * len(ARMS):
            raise SystemExit(f"{MANIFESTS[fam]}: {len(reused)} d = 32 A3/A4 units, expected 120")
        for L in LAYERS:
            checks[f"{fam}@L{L}"], units = new_units(CONFIGS[(fam, L)], registered)
            if L == 2:
                if set(units) & set(reused):
                    raise SystemExit(f"{fam} L = 2: new units overlap the reused seeds")
                units = {**reused, **units}
            cells[(fam, L)] = units
    same_instances(cells, instances)
    return checks, build_table(cells)


def run(registered: dict, fig_dir: pathlib.Path, out_dir: pathlib.Path = OUT) -> dict:
    if (out_dir / "analysis.json").exists():
        raise SystemExit(f"{out_dir / 'analysis.json'} exists: the registered analysis runs once")
    checks, tab = load(registered)
    doc = {"meta": {**_meta(registered), "units": checks, "manifests": MANIFESTS, "instances": INSTANCES},
           **analyse(tab)}
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = _write(out_dir, doc, summary)
    figure(doc, fig_dir)
    return doc


def main() -> None:
    from dsp import run as driver
    from dsp import stack
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    registered = driver.check_preregistered((*CONFIGS.values(), *INSTANCES.values(), *MANIFESTS.values(),
                                             "dsp/depth_followup.py"))
    doc = run(registered, ROOT / "reports" / "figures")
    print(summary(doc))


if __name__ == "__main__":
    main()
