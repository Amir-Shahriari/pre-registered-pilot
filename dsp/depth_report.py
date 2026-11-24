"""The registered depth-axis analysis (H5, exploratory; amendment 2), run once.

  python -m dsp.depth_report

1. Refuses a dirty tree, a changed or uncommitted registration, or an existing
   results/stage_b_depth/analysis.json.
2. L = 4 and L = 8: every unit of configs/stage_b_depth_L4.yaml and _L8.yaml exists. Each ran
   in experiment mode under the registration in force, from a clean tree, on the registered
   device (dsp.report.check_units).
3. L = 2: the stage A units of arms A0, A3 and A4 at d = 16 and 48 match the committed manifest
   results/stage_a/units.sha256 byte for byte. They ran under the stage A registration
   (amendment 1), which their own records carry.
4. The three depths used the same instance for every (diameter, seed).
5. Runs dsp.depth.h5 and writes results/stage_b_depth/analysis.json, analysis_summary.md and
   reports/figures/stage_b_depth_gaps.png.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time

import numpy as np
import yaml

from dsp import ROOT, analysis, depth, report

CONFIGS = {4: "configs/stage_b_depth_L4.yaml", 8: "configs/stage_b_depth_L8.yaml"}
STAGE_A = ROOT / "results" / "stage_a"
OUT = ROOT / "results" / "stage_b_depth"
FIGURE = "stage_b_depth_gaps.png"


def stage_a_units(manifest: pathlib.Path = STAGE_A / "units.sha256") -> list[pathlib.Path]:
    want = {f"results/stage_a/units/d{D}/s{s}_{arm}.json"
            for D in depth.DIAMETERS for s in range(60) for arm in depth.ARMS}
    sums = dict(reversed(line.split(maxsplit=1)) for line in manifest.read_text().splitlines())
    sums = {k.strip(): v for k, v in sums.items()}
    missing = sorted(want - set(sums))
    if missing:
        raise SystemExit(f"stage A manifest lacks {len(missing)} units, e.g. {missing[:2]}")
    for rel in sorted(want):
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != sums[rel]:
            raise SystemExit(f"{rel} differs from results/stage_a/units.sha256")
    return [ROOT / r for r in sorted(want)]


def rows_of(paths) -> list[dict]:
    out = []
    for p in paths:
        u = json.loads(pathlib.Path(p).read_text())
        if u["mode"] != "experiment" or u["stack"]["git_dirty"]:
            raise SystemExit(f"{p}: not a clean experiment unit")
        r = analysis.prepare(u["row"], int(u["config"]["train"]["n_iterations"]))
        r["_instance"] = u["instance"]
        out.append(r)
    return out


def same_instances(rows_by_L: dict[int, list[dict]]) -> None:
    ref = {(int(r["target_diameter"]), int(r["seed"])): r["_instance"] for r in rows_by_L[2]}
    for L, rows in rows_by_L.items():
        for r in rows:
            if r["_instance"] != ref[(int(r["target_diameter"]), int(r["seed"]))]:
                raise SystemExit(f"L = {L}: d{r['target_diameter']} seed {r['seed']} used another instance")


def summary_markdown(doc: dict) -> str:
    f = report._f
    L = ["# Stage B, depth axis: registered analysis (H5, exploratory)", "",
         f"Analysed {doc['meta']['analysed_utc']} at commit {doc['meta'].get('git_commit', 'n/a')}. "
         "Primary metric per seed: held-out reach averaged over iterations 91-100. Gap slopes are "
         "per doubling of depth (L = 2, 4, 8); p-values unadjusted (Holm, descriptive, in the JSON).", "",
         "| contrast @ d | gap at L = 2 | L = 4 | L = 8 | slope per doubling [95% CI] | p |",
         "|---|---|---|---|---|---|"]
    h = doc["H5"]
    for k, s in h["slopes"].items():
        g = h["gap_means"][k]
        L.append(f"| {k} | {f(g['2']['mean'])} | {f(g['4']['mean'])} | {f(g['8']['mean'])} | "
                 f"{f(s['mean'])} {report._ci(s['ci95'])} | {report._p(s['p'])} |")
    L += ["", "| contrast | slope d = 48 minus d = 16 [95% CI] | p (Welch) |", "|---|---|---|"]
    for k, w in h["slope_difference_48_minus_16"].items():
        L.append(f"| {k} | {f(w['diff'])} {report._ci(w['ci95'])} | {report._p(w['p'])} |")
    L += ["", "| arm @ d @ L | mean reach [95% CI] |", "|---|---|"]
    for k, m in h["arm_means"].items():
        L.append(f"| {k} | {f(m['mean'])} {report._ci(m['ci95'])} |")
    return "\n".join(L) + "\n"


def figure(doc: dict, fig_dir: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True, facecolor=report.SURFACE)
    colours = {"A4-A0": report.ARM_STYLE["A0_cold"][0], "A4-A3": report.ARM_STYLE["A3_goal_adjacent"][0]}
    for ax, D in zip(axes, depth.DIAMETERS):
        report._style(ax)
        ax.axhline(0, color=report.INK2, lw=0.8)
        for name, col in colours.items():
            g = doc["H5"]["gap_means"][f"{name}@{D}"]
            x = np.log2(depth.LAYERS)
            m = [g[str(Lr)]["mean"] for Lr in depth.LAYERS]
            ci = np.array([g[str(Lr)]["ci95"] for Lr in depth.LAYERS])
            ax.plot(x, m, "o-", color=col, lw=1.5, ms=5, label=name)
            ax.fill_between(x, ci[:, 0], ci[:, 1], color=col, alpha=0.12, lw=0)
        ax.set_xticks(np.log2(depth.LAYERS))
        ax.set_xticklabels([str(Lr) for Lr in depth.LAYERS])
        ax.set_title(f"d = {D}", color=report.INK, fontsize=10)
        ax.set_xlabel("message-passing layers L", color=report.INK2, fontsize=8)
    axes[0].set_ylabel("gap in held-out reach", color=report.INK2, fontsize=9)
    axes[-1].legend(frameon=False, fontsize=8, labelcolor=report.INK)
    fig.text(0.5, -0.04, "Mean gap over 60 seeds with 95% CI (exploratory).", ha="center",
             color=report.INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / FIGURE, dpi=160, bbox_inches="tight", facecolor=report.SURFACE)
    plt.close(fig)


def run(registered: dict, fig_dir: pathlib.Path, meta: dict, out_dir: pathlib.Path = OUT) -> dict:
    out = out_dir / "analysis.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the registered analysis runs once")
    units, rows_by_L = {}, {2: rows_of(stage_a_units())}
    for L, cfg_name in CONFIGS.items():
        cfg = yaml.safe_load(open(ROOT / cfg_name))
        folder = ROOT / "results" / cfg["results_dir"]
        units[L] = report.check_units(folder, cfg, registered, cfg_name)
        rows_by_L[L] = rows_of(sorted(folder.glob("units/d*/s*_*.json")))
    same_instances(rows_by_L)
    res = depth.h5(depth.depth_table(rows_by_L))
    doc = {"meta": {**meta, "units": {str(k): v for k, v in units.items()},
                    "stage_a_units_verified": len(rows_by_L[2]), "registered": registered,
                    "analysed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, "H5": res}
    text = json.dumps(doc, indent=1, default=report._jsonable)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode())
    doc = json.loads(text)
    figure(doc, fig_dir)
    (out_dir / "analysis_summary.md").write_bytes(summary_markdown(doc).encode("utf-8"))
    return doc


def main() -> None:
    from dsp import run as driver
    from dsp import stack
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    registered = driver.check_preregistered(tuple(CONFIGS.values()))
    meta = {"git_commit": stack.git_commit(), "git_dirty": False,
            "sha256sums_sha256": stack.sha256_file(ROOT / "prereg" / "SHA256SUMS")}
    doc = run(registered, ROOT / "reports" / "figures", meta)
    print(summary_markdown(doc))


if __name__ == "__main__":
    main()
