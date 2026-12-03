"""Amendment 11 analysis (prereg/amendments/2026-12-03_goal_marker.md), run once.

  python -m dsp.marker_analysis     (once, from a clean tree, after every unit exists)

Units: F2 at d = 32, L = 2, 4, 8, arms A3 and A4, seeds 0-119 (amendment 8's instances), under two
marker conditions: "on" (a fifth node feature, 1 at the instance's goal) and "zero" (the same
column fixed at 0: same input shape, so the same initial weights for a seed). Every unit saves its
final weights (checked against its manifest and its recorded SHA-256).

Gap = A4 - A3 on the primary metric (held-out reach, mean over iterations 91-100), per seed.
  Primary (H3): d_s = slope_on(gap) - slope_zero(gap), per seed, slope per doubling of L over the
    depths used (amendment 8's floor rule, which must select the same depths in both conditions).
    One-sample t on d_s, two-sided, alpha 0.05; bootstrap 95% CIs of mean d_s and mean slope_on.
    Readings:
      removes      p < 0.05, mean d_s < 0, and the CI of slope_on includes 0 or lies below it
      reduces      p < 0.05, mean d_s < 0, and the CI of slope_on lies above 0
      widens       p < 0.05, mean d_s > 0 (the opposite direction)
      no evidence  otherwise
      uninformative (floor)  if the floor rule leaves no usable depths or different depths
  Secondary (S1): with the marker, kappa (mean over the two arms) falls with L: per-seed slope per
    doubling, one-sample t, two-sided, alpha 0.05 (falls / rises / no evidence).
Descriptive: reach and gap per cell; kappa in both conditions; the zero-marker control against
amendment 8's 4-feature units on the same seeds and instances (the initialisation change alone).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch
import yaml

from dsp import ROOT, analysis, report, stack
from dsp import embed as em
from dsp import followup as fu
from dsp.analysis import paired_t
from dsp.depth import slope_per_doubling
from dsp.depth_followup import is_floor, layers_used, manifest_units

AMENDMENT = "prereg/amendments/2026-12-03_goal_marker.md"
A3, A4 = "A3_goal_adjacent", "A4_full_route"
ARMS = (A3, A4)
D = 32
LAYERS = (2, 4, 8)
CONDS = ("on", "zero")
SEEDS = tuple(range(120))
CONFIGS = {(c, L): f"configs/followup_marker_{c}_L{L}.yaml" for c in CONDS for L in LAYERS}
INSTANCES = "results/followup_depth_f2/instances.json"
MANIFESTS = {k: f"results/followup_marker_{k[0]}_L{k[1]}/units.sha256" for k in CONFIGS}
A8_MANIFESTS = {2: ("results/stage_b_f2/units.sha256", "results/followup_depth_f2_L2/units.sha256"),
                4: ("results/followup_depth_f2_L4/units.sha256",),
                8: ("results/followup_depth_f2_L8/units.sha256",)}
OUT = ROOT / "results" / "followup_marker"
ALPHA = 0.05
BOOT, BOOT_SEED = 10_000, 20261204
READINGS = {"removes": "goal marking removes the depth widening",
            "reduces": "goal marking reduces the depth widening",
            "widens": "goal marking widens the depth widening (opposite direction)",
            "none": "no evidence that goal marking changes the depth widening",
            "uninformative": "uninformative (floor)"}
READINGS_S1 = {"falls": "with the marker, kappa falls with depth",
               "rises": "with the marker, kappa rises with depth (opposite direction)",
               "none": "no evidence that kappa changes with depth"}


# ---------------------------------------------------------------- loading
def manifest(path: str) -> dict[str, str]:
    out = {}
    for line in (ROOT / path).read_text().splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            out[name.strip().lstrip("*")] = h
    return out


def load_cell(cond: str, L: int, registered: dict) -> tuple[dict, dict]:
    cfg_path = CONFIGS[(cond, L)]
    cfg = yaml.safe_load(open(ROOT / cfg_path))
    folder = ROOT / "results" / cfg["results_dir"]
    check = report.check_units(folder, cfg, registered, cfg_path, accepted=[])
    man = manifest(MANIFESTS[(cond, L)])
    units = {}
    for s in SEEDS:
        for arm in ARMS:
            p = folder / "units" / f"d{D}" / f"s{s}_{arm}.json"
            rel = p.relative_to(ROOT).as_posix()
            if stack.sha256_file(p) != man.get(rel):
                raise SystemExit(f"{rel}: differs from {MANIFESTS[(cond, L)]}")
            u = json.loads(p.read_text())
            wp = p.with_name(u["weights_file"])
            if man.get(wp.relative_to(ROOT).as_posix()) != u["weights_sha256"]:
                raise SystemExit(f"{wp}: manifest and unit record disagree")
            if int(u["row"]["n_layers"]) != L or u["config"]["model"].get("goal_marker") != cond:
                raise SystemExit(f"{rel}: n_layers or goal_marker differs from {cfg_path}")
            w = em.load_weights(wp, u["weights_sha256"])
            if w.get("goal_marker") != cond:
                raise SystemExit(f"{wp}: goal_marker {w.get('goal_marker')!r}")
            units[(s, arm)] = {"unit": u, "weights": w}
    return check, units


def a8_units() -> dict[tuple[int, int, str], dict]:
    """Amendment 8's F2 units (4 node features) on the same seeds, each checked against its
    committed manifest. Descriptive comparison only."""
    out = {}
    for s_arm, u in manifest_units(A8_MANIFESTS[2][0]).items():          # stage B: L = 2, seeds 0-59
        out[(2, *s_arm)] = u
    for L, mans in A8_MANIFESTS.items():
        man = mans[-1]
        for rel, h in manifest(man).items():
            p = ROOT / rel
            if fu.analysis_sha256(p) != h:
                raise SystemExit(f"{rel} differs from {man}")
            u = json.loads(p.read_text())
            out[(L, int(u["row"]["seed"]), u["row"]["arm"])] = u
    return out


def same_instances(cells: dict, a8: dict) -> None:
    inst = {int(i["seed_index"]): i for i in json.loads((ROOT / INSTANCES).read_text())["instances"]}
    items = [((c, L, s, arm), x["unit"]) for (c, L), us in cells.items() for (s, arm), x in us.items()]
    items += [(("a8", *k), u) for k, u in a8.items()]
    for key, u in items:
        if json.dumps(u["instance"], sort_keys=True) != json.dumps(inst[key[-2]], sort_keys=True):
            raise SystemExit(f"{key}: instance differs from {INSTANCES}")


# ---------------------------------------------------------------- measures
def encoder_from(w: dict):
    """As dsp.embed.encoder_from, with the input width taken from the saved node features."""
    from dsp.fastdqn import FastGNNDQN
    agent = FastGNNDQN(node_in_dim=int(w["eval_state"]["x"].shape[1]), hidden_dim=w["hidden_dim"], lr=1e-4,
                       gamma=0.99, target_update_interval=100, seed=0, device=torch.device("cpu"),
                       n_layers=w["n_layers"], goal_marker=w.get("goal_marker"),
                       marker_goal=w["goal"] if w.get("goal_marker") else None)
    enc = agent._encoder_raw
    enc.load_state_dict(w["encoder"])
    enc.eval()
    return enc


def unit_kappa(w: dict) -> float:
    with torch.no_grad():
        H = encoder_from(w)(w["eval_state"]["x"].float(), w["eval_state"]["edge_index"].long())
    H = H.numpy().astype(np.float64)
    ids = w["eval_state"]["node_ids"]
    g = ids.index(w["goal"])
    nodes = sorted(em.goal_component(w["eval_state"]["edge_index"].numpy(), len(ids), g))
    return em.kappa(H, nodes, g)


def measure(cells: dict, a8: dict) -> dict:
    """{(cond, L): {"reach_A3", "reach_A4", "gap", "kappa", "kappa_A3", "kappa_A4"}: [seeds]};
    cond "a8" holds amendment 8's reach and gap (no weights, so no kappa)."""
    out = {}
    for (c, L), units in cells.items():
        rec = {k: [] for k in ("reach_A3", "reach_A4", "gap", "kappa", "kappa_A3", "kappa_A4")}
        for s in SEEDS:
            ra = analysis.prepare(units[(s, A3)]["unit"]["row"], 100)["primary_reach"]
            rb = analysis.prepare(units[(s, A4)]["unit"]["row"], 100)["primary_reach"]
            ka, kb = unit_kappa(units[(s, A3)]["weights"]), unit_kappa(units[(s, A4)]["weights"])
            for k, v in (("reach_A3", ra), ("reach_A4", rb), ("gap", rb - ra), ("kappa", (ka + kb) / 2),
                         ("kappa_A3", ka), ("kappa_A4", kb)):
                rec[k].append(v)
        out[(c, L)] = {k: np.asarray(v, float) for k, v in rec.items()}
    for L in LAYERS:
        ra = np.array([analysis.prepare(a8[(L, s, A3)]["row"], 100)["primary_reach"] for s in SEEDS])
        rb = np.array([analysis.prepare(a8[(L, s, A4)]["row"], 100)["primary_reach"] for s in SEEDS])
        out[("a8", L)] = {"reach_A3": ra, "reach_A4": rb, "gap": rb - ra}
    return out


# ---------------------------------------------------------------- statistics
def boot_mean(v, rng, B: int = BOOT) -> list[float]:
    v = np.asarray(v, float)
    return fu._pct(v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1))


def gap_slope(m: dict, cond: str, used: tuple[int, ...]) -> np.ndarray:
    G = np.column_stack([m[(cond, L)]["gap"] for L in LAYERS])
    if used == (2, 4, 8):
        return slope_per_doubling(G)
    if used == (2, 4):
        return G[:, 1] - G[:, 0]
    raise ValueError(used)


def floor_layers(m: dict, cond: str) -> tuple[int, ...] | None:
    return layers_used({L: is_floor(m[(cond, L)]["reach_A3"], m[(cond, L)]["reach_A4"]) for L in LAYERS})


def primary(m: dict, rng) -> dict:
    used = {c: floor_layers(m, c) for c in CONDS}
    out = {"layers_used": {c: list(u) if u else None for c, u in used.items()}}
    if used["on"] is None or used["on"] != used["zero"]:
        return {**out, "reading_key": "uninformative", "reading": READINGS["uninformative"]}
    s_on, s_zero = gap_slope(m, "on", used["on"]), gap_slope(m, "zero", used["on"])
    d = s_on - s_zero
    t = paired_t(d)
    sd = float(np.std(d, ddof=1))
    ci_on = boot_mean(s_on, rng)
    if t["p"] < ALPHA and d.mean() < 0:
        key = "removes" if ci_on[0] <= 0 else "reduces"
    elif t["p"] < ALPHA and d.mean() > 0:
        key = "widens"
    else:
        key = "none"
    return {**out, "mean_diff": float(d.mean()), "t": t, "p": float(t["p"]),
            "d_z": float(d.mean() / sd) if sd > 0 else float("nan"), "boot_ci95_diff": boot_mean(d, rng),
            "slope_on": float(s_on.mean()), "boot_ci95_slope_on": ci_on,
            "slope_zero": float(s_zero.mean()), "boot_ci95_slope_zero": boot_mean(s_zero, rng),
            "corr_on_zero": float(np.corrcoef(s_on, s_zero)[0, 1]),
            "reading_key": key, "reading": READINGS[key]}


def secondary(m: dict, rng) -> dict:
    K = np.column_stack([m[("on", L)]["kappa"] for L in LAYERS])
    sl = slope_per_doubling(K)
    t = paired_t(sl)
    sd = float(np.std(sl, ddof=1))
    key = ("falls" if sl.mean() < 0 else "rises") if t["p"] < ALPHA else "none"
    return {"S1": {"mean_slope": float(sl.mean()), "t": t, "p": float(t["p"]),
                   "d_z": float(sl.mean() / sd) if sd > 0 else float("nan"), "boot_ci95": boot_mean(sl, rng),
                   "kappa_means": {str(L): float(m[("on", L)]["kappa"].mean()) for L in LAYERS},
                   "reading_key": key, "reading": READINGS_S1[key]}}


def descriptive(m: dict, rng) -> dict:
    cells = {}
    for c in (*CONDS, "a8"):
        for L in LAYERS:
            v = m[(c, L)]
            cells[f"{c}@L{L}"] = {k: {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                                      **({"boot_ci95": boot_mean(x, rng)} if k == "gap" else {})}
                                  for k, x in v.items()}
    slopes = {c: {"mean": float(gap_slope(m, c, (2, 4, 8)).mean()),
                  "boot_ci95": boot_mean(gap_slope(m, c, (2, 4, 8)), rng)} for c in (*CONDS, "a8")}
    Kz = np.column_stack([m[("zero", L)]["kappa"] for L in LAYERS])
    zero_vs_a8 = gap_slope(m, "zero", (2, 4, 8)) - gap_slope(m, "a8", (2, 4, 8))
    marked_minus_zero_gap = {f"L{L}": {"mean": float((m[("on", L)]["gap"] - m[("zero", L)]["gap"]).mean()),
                                       "boot_ci95": boot_mean(m[("on", L)]["gap"] - m[("zero", L)]["gap"], rng)}
                             for L in LAYERS}
    return {"cells": cells, "gap_slope_per_doubling": slopes,
            "kappa_zero_slope": {"mean": float(slope_per_doubling(Kz).mean()),
                                 "boot_ci95": boot_mean(slope_per_doubling(Kz), rng)},
            "zero_minus_a8_gap_slope": {"mean": float(zero_vs_a8.mean()), "boot_ci95": boot_mean(zero_vs_a8, rng)},
            "marked_minus_zero_gap": marked_minus_zero_gap}


def analyse(m: dict) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    return {"primary": primary(m, rng), "secondary": secondary(m, rng), "descriptive": descriptive(m, rng)}


# ---------------------------------------------------------------- summary
def summary(doc: dict) -> str:
    f, ci = fu._f, fu._ci
    p, s1, de = doc["primary"], doc["secondary"]["S1"], doc["descriptive"]
    L_ = ["# Amendment 11: goal marker against a zero-marker control (run once)", "",
          f"Analysed {doc['meta']['analysed_utc']} at commit {doc['meta'].get('git_commit', 'n/a')}.", "",
          f"**Primary (H3): {p['reading']}.** Depths used: {p['layers_used']}."]
    if "mean_diff" in p:
        L_ += ["", "| quantity | mean [boot 95% CI] |", "|---|---|",
               f"| gap slope per doubling, marker on | {f(p['slope_on'])} {ci(p['boot_ci95_slope_on'])} |",
               f"| gap slope per doubling, zero-marker control | {f(p['slope_zero'])} {ci(p['boot_ci95_slope_zero'])} |",
               f"| difference, on - zero (paired by seed) | {f(p['mean_diff'])} {ci(p['boot_ci95_diff'])} |", "",
               f"Paired t: p {p['p']:.4g}, d_z {f(p['d_z'])}; correlation of the two slopes across seeds {f(p['corr_on_zero'])}."]
    km = ", ".join(f"L{L} {f(x)}" for L, x in s1["kappa_means"].items())
    L_ += ["", f"**Secondary (S1): {s1['reading']}.** kappa with the marker: {km}; slope per doubling "
           f"{f(s1['mean_slope'])} {ci(s1['boot_ci95'])}, p {s1['p']:.4g}, d_z {f(s1['d_z'])}.", "",
           "## Cells (descriptive)", "", "| cell | A3 | A4 | gap [boot 95% CI] | kappa |", "|---|---|---|---|---|"]
    for c, v in de["cells"].items():
        k = f(v["kappa"]["mean"]) if "kappa" in v else "n/a"
        L_.append(f"| {c} | {f(v['reach_A3']['mean'])} | {f(v['reach_A4']['mean'])} | {f(v['gap']['mean'])} "
                  f"{ci(v['gap']['boot_ci95'])} | {k} |")
    sl = de["gap_slope_per_doubling"]
    L_ += ["", "Gap slope per doubling: " + "; ".join(f"{c} {f(v['mean'])} {ci(v['boot_ci95'])}" for c, v in sl.items()) + ".",
           f"Zero-marker control minus amendment 8 (initialisation change alone), gap slope: "
           f"{f(de['zero_minus_a8_gap_slope']['mean'])} {ci(de['zero_minus_a8_gap_slope']['boot_ci95'])}.",
           f"kappa slope per doubling, zero-marker control: {f(de['kappa_zero_slope']['mean'])} "
           f"{ci(de['kappa_zero_slope']['boot_ci95'])}.",
           "Marked minus zero gap: " + "; ".join(f"{L} {f(v['mean'])} {ci(v['boot_ci95'])}"
                                                for L, v in de["marked_minus_zero_gap"].items()) + "."]
    return "\n".join(L_) + "\n"


# ---------------------------------------------------------------- runner
def run(registered: dict) -> dict:
    if (OUT / "analysis.json").exists():
        raise SystemExit(f"{OUT / 'analysis.json'} exists: the registered analysis runs once")
    checks, cells = {}, {}
    for c in CONDS:
        for L in LAYERS:
            checks[f"{c}@L{L}"], cells[(c, L)] = load_cell(c, L, registered)
    a8 = a8_units()
    if len(a8) != len(LAYERS) * len(SEEDS) * len(ARMS):
        raise SystemExit(f"amendment 8: {len(a8)} F2 units, expected 720")
    same_instances(cells, a8)
    m = measure(cells, a8)
    doc = {"meta": {**fu._meta(registered), "unit_checks": checks,
                    "manifests": {f"{k[0]}@L{k[1]}": v for k, v in MANIFESTS.items()},
                    "amendment8_manifests": A8_MANIFESTS, "bootstrap": {"resamples": BOOT, "seed": BOOT_SEED}},
           **analyse(m)}
    OUT.mkdir(parents=True, exist_ok=True)
    return fu._write(OUT, doc, summary)


def main() -> None:
    from dsp import run as driver
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    registered = driver.check_preregistered((AMENDMENT, "dsp/fastdqn.py", "dsp/arms.py", "dsp/marker_analysis.py",
                                             *CONFIGS.values(), INSTANCES))
    print(summary(run(registered)))


if __name__ == "__main__":
    main()
