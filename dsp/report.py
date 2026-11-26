"""The registered analysis of stage A or of one stage B family, run once (prereg/pilot.md
section 5, amendments 1 and 2).

  python -m dsp.report                                   # stage A (configs/stage_a.yaml)
  python -m dsp.report --config configs/stage_b_f2.yaml  # stage B, F2 (likewise F3)

1. Refuses a dirty tree, a changed or uncommitted registration, or an existing analysis.json.
2. Checks that every unit of the registered design exists, and that each one ran in experiment
   mode under the registration in force (same SHA256SUMS record and config hash), from a clean
   tree, on the registered device. No outcome is read before these checks pass.
3. Runs dsp.analysis.analyse once and writes results/stage_a/analysis.json (with the analysis
   commit and the unit provenance), results/stage_a/analysis_summary.md, and the figures
   reports/figures/m3_curves.png and m3_contrasts.png.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import time
from collections import Counter

import numpy as np
import yaml

from dsp import ROOT, analysis

CONFIG = "configs/stage_a.yaml"
FIGURES = ("m3_curves.png", "m3_contrasts.png")
# Fixed entity -> colour (validated categorical palette, light mode); the key pair A3/A4 first.
ARM_STYLE = {"A3_goal_adjacent": ("#2a78d6", "A3 goal-adjacent"), "A4_full_route": ("#eb6834", "A4 full-route"),
             "A5_matched_count": ("#1baf7a", "A5 matched-count"), "A1_her": ("#eda100", "A1 HER"),
             "A0_cold": ("#e87ba4", "A0 cold"), "A2_pretrain_once": ("#008300", "A2 pretrain-once"),
             "A3_native": ("#6250d6", "A3-native (secondary)")}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#1f1f1e", "#5f5e5a", "#e1e0d9"


def expected_units(cfg: dict) -> list[tuple[int, int, str]]:
    from dsp.arms import arm_runs_at
    from dsp.run import seed_indices
    return [(D, s, a) for D in cfg["diameters"] for s in seed_indices(cfg, None)
            for a in cfg["arms"] if arm_runs_at(cfg, a, D)]


def unit_path(folder, D: int, seed: int, arm: str) -> pathlib.Path:
    return pathlib.Path(folder) / "units" / f"d{D}" / f"s{seed}_{arm}.json"


ACCEPTED_PRIOR = "prereg/accepted_prior.yaml"


def accepted_priors(registered: dict) -> list[dict]:
    """Earlier registrations whose units an analysis may still use (amendment 4). Read only from
    a file the registration in force covers; each entry's record is SHA256SUMS at its commit,
    taken from git and checked against the hash the entry declares."""
    if ACCEPTED_PRIOR not in registered:
        return []
    out = []
    for e in yaml.safe_load((ROOT / ACCEPTED_PRIOR).read_text()):
        blob = subprocess.check_output(["git", "show", f"{e['commit']}:prereg/SHA256SUMS"], cwd=ROOT)
        if hashlib.sha256(blob).hexdigest() != e["sha256sums_sha256"]:
            raise SystemExit(f"{ACCEPTED_PRIOR}: SHA256SUMS at {e['commit']} does not match its declared hash")
        record = {line.split()[1]: line.split()[0] for line in blob.decode().splitlines() if line.strip()}
        out.append({**e, "record": record, "changed": list(e["changed"])})
    return out


def _earlier_registration(prereg: dict, registered: dict, config_name: str, accepted: list[dict]) -> str | None:
    """The commit of a declared earlier registration this unit ran under, or None. The unit's
    record must equal it exactly, it must cover this config, and every file whose hash differs
    from the registration in force must be declared as changed."""
    for e in accepted:
        if config_name not in e["configs"] or prereg != e["record"]:
            continue
        diff = {f for f in set(prereg) | set(registered) if prereg.get(f) != registered.get(f)}
        if diff == set(e["changed"]) and config_name not in diff:
            return e["commit"]
    return None


def check_units(folder, cfg: dict, registered: dict, config_name: str = CONFIG,
                accepted: list[dict] | None = None) -> dict:
    if accepted is None:
        accepted = accepted_priors(registered)
    regs = Counter({"in_force": 0})
    exp = expected_units(cfg)
    paths = {unit_path(folder, *u) for u in exp}
    missing = [u for u in exp if not unit_path(folder, *u).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(exp)} units missing, e.g. {missing[:3]}")
    extra = sorted(set(pathlib.Path(folder).glob("units/d*/s*_*.json")) - paths)
    if extra:
        raise SystemExit(f"unexpected unit files: {[p.name for p in extra[:5]]}")
    commits, devices, wall = Counter(), Counter(), 0.0
    for D, s, arm in exp:
        u = json.loads(unit_path(folder, D, s, arm).read_text())
        where = f"d{D} seed {s} {arm}"
        row = u["row"]
        if u["mode"] != "experiment":
            raise SystemExit(f"{where}: not an experiment unit ({u['mode']})")
        if u["prereg"] == registered:
            regs["in_force"] += 1
        else:
            prior = _earlier_registration(u["prereg"], registered, config_name, accepted)
            if prior is None:
                raise SystemExit(f"{where}: ran under a different registration than the one in force")
            regs[f"earlier:{prior}"] += 1
        if u["config_sha256"] != registered[config_name]:
            raise SystemExit(f"{where}: config hash differs from the registered config")
        if u["stack"]["git_dirty"]:
            raise SystemExit(f"{where}: ran from a dirty tree")
        if (row["arm"], int(row["target_diameter"]), int(row["seed"])) != (arm, D, s):
            raise SystemExit(f"{where}: row does not match its file")
        if row["device_used"].split(":")[0] != cfg["device"]:
            raise SystemExit(f"{where}: ran on device {row['device_used']}, registered {cfg['device']}")
        commits[u["stack"]["git_commit"]] += 1
        devices[row["device_used"]] += 1
        wall += float(u.get("wall_s", 0.0))
    return {"n_units": len(exp), "unit_git_commits": dict(commits), "devices": dict(devices),
            "registrations": dict(regs), "summed_unit_hours": wall / 3600}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def is_stage_a(cfg: dict) -> bool:
    return cfg.get("results_dir") is None


def figure_names(cfg: dict) -> tuple[str, str]:
    return FIGURES if is_stage_a(cfg) else (f"{cfg['results_dir']}_curves.png", f"{cfg['results_dir']}_contrasts.png")


def run(folder, cfg: dict, registered: dict, fig_dir, meta: dict | None = None,
        config_name: str = CONFIG) -> dict:
    """Checks, then the analysis, once. Returns the saved document (JSON keys are strings)."""
    folder = pathlib.Path(folder)
    out = folder / "analysis.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the registered analysis runs once")
    units = check_units(folder, cfg, registered, config_name)
    res = analysis.analyse(folder, original_window=is_stage_a(cfg))
    doc = {"meta": {**(meta or {}), "units": units, "registered": registered,
                    "analysed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, **res}
    text = json.dumps(doc, indent=1, default=_jsonable)
    out.write_bytes(text.encode())
    doc = json.loads(text)
    figures(doc, pathlib.Path(fig_dir), cfg)
    title = "Stage A" if is_stage_a(cfg) else f"Stage B, {cfg['family']}"
    (folder / "analysis_summary.md").write_bytes(summary_markdown(doc, title).encode("utf-8"))
    return doc


# ---------------------------------------------------------------- summary
def _f(x, nd=3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _p(x) -> str:
    return "<0.0001" if x < 1e-4 else f"{x:.4f}"


def _ci(c, nd=3) -> str:
    return "n/a" if c is None else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def h1_reading(r: dict) -> str:
    """The registered reading (prereg/pilot.md section 4)."""
    if r["equivalent"]:
        return "goal-reaching signal (equivalent)"
    if r["difference"]["ci95"][1] < 0:
        return "route knowledge needed (A3 below A4)"
    return "inconclusive"


def summary_markdown(doc: dict, title: str = "Stage A") -> str:
    L = [f"# {title}: registered analysis", "",
         f"Analysed {doc['meta']['analysed_utc']} at commit {doc['meta'].get('git_commit', 'n/a')}; "
         f"{doc['meta']['units']['n_units']} units. Primary metric: held-out reach per seed averaged over "
         f"the evaluations after the final {analysis.PRIMARY_WINDOW} iterations; paired over seeds; Holm.", "",
         "## H1: A3 vs A4 reach equivalence (TOST, margin 0.10)", "",
         "| D | A3 | A4 | A3 - A4 [95% CI] | 90% CI | p_TOST (Holm) | equivalent | sign-flip agrees | reading |",
         "|---|---|---|---|---|---|---|---|---|"]
    for D, r in doc["H1"].items():
        L.append(f"| {D} | {_f(r['mean_A3'])} | {_f(r['mean_A4'])} | {_f(r['difference']['mean'])} "
                 f"{_ci(r['difference']['ci95'])} | {_ci(r['tost']['ci90'])} | {_p(r['p_tost_holm'])} | "
                 f"{'yes' if r['equivalent'] else 'no'} | {'yes' if r['signflip_equivalent'] == r['equivalent'] else 'NO'} "
                 f"| {h1_reading(r)} |")
    L += ["", "## H2: route cost, A4 / A3 (geometric-mean ratio of median cost ratios)", "",
          "| D | seeds used | ratio [95% CI] | p (Holm) | significant | direction |", "|---|---|---|---|---|---|"]
    for D, r in doc["H2"].items():
        if r["tested"]:
            L.append(f"| {D} | {len(r['seeds_used'])} | {_f(r['ratio_geomean'])} {_ci(r['ratio_ci95'])} | "
                     f"{_p(r['p_holm'])} | {'yes' if r['significant'] else 'no'} | {r['direction']} |")
        else:
            L.append(f"| {D} | {len(r['seeds_used'])} | not tested (< {analysis.H2_MIN_SEEDS} seeds) | | | |")
    for name, title in (("H3", "H3: goal end, A3 vs A5"), ("H4", "H4: persistence")):
        L += ["", f"## {title} (paired t)", "", "| contrast | mean a | mean b | a - b [95% CI] | p (Holm) | significant | sign-flip p (Holm) |",
              "|---|---|---|---|---|---|---|"]
        for k, r in doc[name].items():
            label = f"{r['a']} - {r['b']} @ {r['D']}"
            L.append(f"| {label} | {_f(r['mean_a'])} | {_f(r['mean_b'])} | {_f(r['t_mean'])} {_ci(r['t_ci95'])} | "
                     f"{_p(r['p_holm'])} | {'yes' if r['significant'] else 'no'} | {_p(r['signflip_p_holm'])} |")
    sec = doc["secondary"]
    L += ["", "## Secondary (descriptive)", ""]
    if sec.get("registered_60"):
        L += ["H1 on the originally registered 60-iteration window (iterations 51-60):", "",
              "| D | A3 - A4 [95% CI] | p_TOST (Holm) | equivalent |", "|---|---|---|---|"]
        for D, r in sec["registered_60"]["H1"].items():
            L.append(f"| {D} | {_f(r['difference']['mean'])} {_ci(r['difference']['ci95'])} | {_p(r['p_tost_holm'])} | "
                     f"{'yes' if r['equivalent'] else 'no'} |")
        L.append("")
    L += ["Arm means (primary metric, AUC over all iterations, within-window SD):", "",
          "| arm @ D | primary reach [95% CI] | AUC [95% CI] | window SD | swing rate |", "|---|---|---|---|---|"]
    for k, m in sec["arm_means"].items():
        a, o = sec["auc"]["arm_means"][k], sec["oscillation"][k]
        L.append(f"| {k} | {_f(m['primary_reach_mean'])} {_ci(m['primary_reach_ci95'])} | {_f(a['mean'])} "
                 f"{_ci(a['ci95'])} | {_f(o['window_sd']['mean'])} | {_f(o['swing_rate']['mean'])} |")
    for D, r in sec.get("a3_native", {}).items():
        L.append(f"\nA3-native vs A4 at d = {D}: {_f(r['A3native-A4']['difference']['mean'])} "
                 f"{_ci(r['A3native-A4']['difference']['ci95'])}; vs A3: {_f(r['A3native-A3']['mean'])} "
                 f"{_ci(r['A3native-A3']['ci95'])}")
    if sec.get("h1_trend"):
        t = sec["h1_trend"]
        L.append(f"\nH1 diameter trend: slope {t['slope_per_hop']:.5f} per hop {_ci(t['ci95'], 5)}, p = {t['p']:.4f}")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- figures
def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figures(doc: dict, fig_dir: pathlib.Path, cfg: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    n_iter = int(cfg["train"]["n_iterations"])
    curves = doc["secondary"]["curves"]

    # 1. Learning curves, one panel per diameter.
    Ds = sorted({int(k.split("@")[1]) for k in curves})
    fig, axes = plt.subplots(1, len(Ds), figsize=(3.4 * len(Ds), 3.4), sharey=True, facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, D in zip(axes, Ds):
        _style(ax)
        ax.axvspan(n_iter - analysis.PRIMARY_WINDOW + 0.5, n_iter + 0.5, color=GRID, alpha=0.6, lw=0)
        if is_stage_a(cfg) and n_iter > analysis.ORIGINAL_N_ITERATIONS:
            ax.axvline(analysis.ORIGINAL_N_ITERATIONS, color=INK2, lw=0.8, ls=(0, (3, 3)))
        for arm, (col, label) in ARM_STYLE.items():
            c = curves.get(f"{arm}@{D}")
            if not c:
                continue
            x = np.array(c["iterations"])
            ax.plot(x, c["mean"], color=col, lw=1.5, label=label)
            ci = np.array([v if v else [m, m] for v, m in zip(c["ci95"], c["mean"])])
            ax.fill_between(x, ci[:, 0], ci[:, 1], color=col, alpha=0.12, lw=0)
        ax.set_title(f"d = {D}" + (" (descriptive)" if D not in analysis.PRIMARY_D else ""), color=INK, fontsize=10)
        ax.set_xlabel("training iteration (200 episodes each)", color=INK2, fontsize=8)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(0.5, n_iter + 0.5)
    axes[0].set_ylabel("held-out reach rate", color=INK2, fontsize=9)
    h, lab = axes[-1].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=8, labelcolor=INK,
               bbox_to_anchor=(0.5, 1.02))
    note = (f" Dashed: the originally registered budget ({analysis.ORIGINAL_N_ITERATIONS} iterations)."
            if is_stage_a(cfg) else "")
    fig.text(0.5, -0.04, f"Mean over seeds with 95% CI. Shaded: the primary window (final {analysis.PRIMARY_WINDOW} "
             f"evaluations).{note}", ha="center", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(fig_dir / figure_names(cfg)[0], dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    # 2. Contrasts: H1 with its 90% (TOST) and 95% CIs and the margin; H3; H4.
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1, 1, 1.4]})
    panels = [("H1: A3 - A4", [(f"d = {D}", r["difference"]["mean"], r["difference"]["ci95"], r["tost"]["ci90"])
                               for D, r in doc["H1"].items()]),
              ("H3: A3 - A5", [(f"d = {r['D']}", r["t_mean"], r["t_ci95"], None) for r in doc["H3"].values()]),
              ("H4: persistent - non-persistent",
               [(f"{r['a'].split('_')[0]} - {r['b'].split('_')[0]}, d = {r['D']}", r["t_mean"], r["t_ci95"], None)
                for r in doc["H4"].values()])]
    for ax, (title, rows) in zip(axes, panels):
        _style(ax)
        y = np.arange(len(rows))[::-1]
        if title.startswith("H1"):
            ax.axvspan(-analysis.MARGIN, analysis.MARGIN, color=GRID, alpha=0.7, lw=0)
        ax.axvline(0, color=INK2, lw=0.8)
        for yi, (lab, m, c95, c90) in zip(y, rows):
            ax.plot(c95, [yi, yi], color=INK, lw=1.0)
            if c90:
                ax.plot(c90, [yi, yi], color=INK, lw=3.0, solid_capstyle="round")
            ax.plot([m], [yi], "o", color=INK, ms=5)
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=INK)
        ax.set_title(title, color=INK, fontsize=10)
        ax.set_xlabel("difference in held-out reach rate", color=INK2, fontsize=8)
    fig.text(0.5, -0.05, f"Paired over seeds; dot = mean, thin line = 95% CI, thick line (H1) = 90% CI used by the TOST; "
             f"shaded (H1) = equivalence margin +-{analysis.MARGIN:.2f}.", ha="center", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / figure_names(cfg)[1], dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    from dsp import run as driver
    from dsp import stack
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--figures", default="reports/figures")
    a = ap.parse_args()
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    config = a.config.replace("\\", "/")
    cfg = yaml.safe_load(open(ROOT / config))
    if cfg.get("instances_file") or int(cfg.get("model", {}).get("n_layers", 2)) != 2:
        raise SystemExit("the depth axis has its own runner: python -m dsp.depth_report")
    folder = f"results/{cfg.get('results_dir', 'stage_a')}"
    registered = driver.check_preregistered((config, f"{folder}/instances.json"))
    meta = {"git_commit": stack.git_commit(), "git_dirty": False, "config": config,
            "sha256sums_sha256": stack.sha256_file(ROOT / "prereg" / "SHA256SUMS")}
    doc = run(ROOT / folder, cfg, registered, ROOT / a.figures, meta, config_name=config)
    print(summary_markdown(doc, "Stage A" if is_stage_a(cfg) else f"Stage B, {cfg['family']}"))


if __name__ == "__main__":
    main()
