"""Amendment 10 analysis (prereg/amendments/2026-12-02_embedding_measures.md), run once.

  python -m dsp.embed_analysis     (once, from a clean tree, after every unit exists)

Units: F2 and F1-S at d = 32, L = 2, 4, 8, arms A3 and A4, seeds 120-149, each with its saved final
weights (checked against the unit's recorded SHA-256). Measures per unit (dsp.embed): sigma and
kappa; per (family, L, seed): linear CKA between the A3 and A4 embeddings.

Per seed, sigma and kappa are averaged over the two arms (the registered unit of analysis).
  P1 (H1): sigma(F1-S) > sigma(F2) at each L          Welch, two-sided         3 tests
  P2 (H3): kappa decreases with L, in each family       slope per doubling, t    2 tests
  P3 (H1): CKA(A3, A4)(F1-S) > CKA(F2) at each L        Welch, two-sided         3 tests
Holm over all 8. A test supports its prediction when its Holm-adjusted p < 0.05 and the estimate
has the predicted sign. Reading per prediction: confirmed (every test supports it), not confirmed
(none does), mixed (otherwise). Effect sizes: Hedges' g (Welch) and d_z (slopes); bootstrap 95%
CIs of the mean differences (10,000 resamples, seed 20261203).
Exploratory: the per-seed gap A4 - A3 against sigma and kappa (Spearman within the 6 cells, and
across cell means). Sanity (report only): the new gaps' direction against amendment 8's.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import yaml

from dsp import ROOT, analysis, report, stack
from dsp import embed as em
from dsp import followup as fu
from dsp.analysis import holm, paired_t
from dsp.depth import slope_per_doubling, welch

AMENDMENT = "prereg/amendments/2026-12-02_embedding_measures.md"
A3, A4 = "A3_goal_adjacent", "A4_full_route"
ARMS = (A3, A4)
D = 32
LAYERS = (2, 4, 8)
FAMILIES = ("F2", "F1S")
SEEDS = tuple(range(120, 150))
CONFIGS = {(f, L): f"configs/followup_embed_{f.lower()}_L{L}.yaml" for f in FAMILIES for L in LAYERS}
INSTANCES = {"F2": "results/followup_embed_f2/instances.json", "F1S": "results/followup_embed_f1s/instances.json"}
MANIFESTS = {k: f"results/followup_embed_{k[0].lower()}_L{k[1]}/units.sha256" for k in CONFIGS}
A8_ANALYSIS = "results/followup_depth/analysis.json"
OUT = ROOT / "results" / "followup_embed"
ALPHA = 0.05
BOOT, BOOT_SEED = 10_000, 20261203
READINGS = ("confirmed", "mixed", "not confirmed")


# ---------------------------------------------------------------- loading
def manifest(path: str) -> dict[str, str]:
    out = {}
    for line in (ROOT / path).read_text().splitlines():
        h, name = line.split()
        out[name] = h
    return out


def load_cell(fam: str, L: int, registered: dict) -> tuple[dict, dict]:
    cfg_path = CONFIGS[(fam, L)]
    cfg = yaml.safe_load(open(ROOT / cfg_path))
    folder = ROOT / "results" / cfg["results_dir"]
    check = report.check_units(folder, cfg, registered, cfg_path, accepted=[])
    man = manifest(MANIFESTS[(fam, L)])
    units = {}
    for s in SEEDS:
        for arm in ARMS:
            p = folder / "units" / f"d{D}" / f"s{s}_{arm}.json"
            rel = p.relative_to(ROOT).as_posix()
            if stack.sha256_file(p) != man.get(rel):
                raise SystemExit(f"{rel}: differs from {MANIFESTS[(fam, L)]}")
            u = json.loads(p.read_text())
            wp = p.with_name(u["weights_file"])
            wrel = wp.relative_to(ROOT).as_posix()
            if man.get(wrel) != u["weights_sha256"]:
                raise SystemExit(f"{wrel}: manifest and unit record disagree")
            if int(u["row"]["n_layers"]) != L:
                raise SystemExit(f"{rel}: n_layers {u['row']['n_layers']}")
            units[(s, arm)] = {"unit": u, "weights": em.load_weights(wp, u["weights_sha256"])}
    return check, units


def same_instances(cells: dict) -> None:
    inst = {f: {int(i["seed_index"]): i for i in json.loads((ROOT / p).read_text())["instances"]}
            for f, p in INSTANCES.items()}
    for (fam, L), units in cells.items():
        for (s, arm), x in units.items():
            if json.dumps(x["unit"]["instance"], sort_keys=True) != json.dumps(inst[fam][s], sort_keys=True):
                raise SystemExit(f"{fam} L {L} seed {s} {arm}: instance differs from {INSTANCES[fam]}")


# ---------------------------------------------------------------- measures
def measure_cells(cells: dict) -> dict:
    """{(fam, L): {"sigma": [seeds], "kappa": [seeds], "cka": [seeds], "gap": [seeds], per-arm ...}}"""
    out = {}
    for (fam, L), units in cells.items():
        rec = {k: [] for k in ("sigma", "kappa", "cka", "gap", "sigma_A3", "sigma_A4", "kappa_A3",
                               "kappa_A4", "n_common", "same_eval_state", "reach_A3", "reach_A4")}
        for s in SEEDS:
            va, vb = em.unit_view(units[(s, A3)]["weights"]), em.unit_view(units[(s, A4)]["weights"])
            ma, mb = em.unit_measures(va), em.unit_measures(vb)
            c = em.pair_cka(va, vb)
            ra = analysis.prepare(units[(s, A3)]["unit"]["row"], 100)["primary_reach"]
            rb = analysis.prepare(units[(s, A4)]["unit"]["row"], 100)["primary_reach"]
            rec["sigma"].append((ma["sigma"] + mb["sigma"]) / 2)
            rec["kappa"].append((ma["kappa"] + mb["kappa"]) / 2)
            rec["cka"].append(c["cka"])
            rec["gap"].append(rb - ra)
            rec["sigma_A3"].append(ma["sigma"]); rec["sigma_A4"].append(mb["sigma"])
            rec["kappa_A3"].append(ma["kappa"]); rec["kappa_A4"].append(mb["kappa"])
            rec["n_common"].append(c["n_common"])
            rec["reach_A3"].append(ra); rec["reach_A4"].append(rb)
            rec["same_eval_state"].append(units[(s, A3)]["weights"]["eval_state_digest"]
                                          == units[(s, A4)]["weights"]["eval_state_digest"])
        out[(fam, L)] = {k: np.asarray(v, float) for k, v in rec.items()}
    return out


# ---------------------------------------------------------------- statistics
def hedges_g(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    j = 1 - 3 / (4 * (na + nb) - 9)
    return float(j * (a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def boot_diff(a, b, rng, B: int = BOOT) -> list[float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = a[rng.integers(0, len(a), size=(B, len(a)))].mean(axis=1)
    bb = b[rng.integers(0, len(b), size=(B, len(b)))].mean(axis=1)
    return fu._pct(ba - bb)


def boot_mean(v, rng, B: int = BOOT) -> list[float]:
    v = np.asarray(v, float)
    return fu._pct(v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1))


def tests(m: dict) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    t = {}
    for L in LAYERS:
        for key, meas in ((f"P1@L{L}", "sigma"), (f"P3@L{L}", "cka")):
            a, b = m[("F1S", L)][meas], m[("F2", L)][meas]
            w = welch(a, b)
            t[key] = {"measure": meas, "F1S_mean": float(a.mean()), "F2_mean": float(b.mean()),
                      "diff": float(a.mean() - b.mean()), "p": float(w["p"]), "welch": w,
                      "hedges_g": hedges_g(a, b), "boot_ci95": boot_diff(a, b, rng), "predicted_sign": 1}
    for fam in FAMILIES:
        K = np.column_stack([m[(fam, L)]["kappa"] for L in LAYERS])
        sl = slope_per_doubling(K)
        pt = paired_t(sl)
        sd = float(np.std(sl, ddof=1))
        t[f"P2@{fam}"] = {"measure": "kappa slope per doubling", "mean_slope": float(sl.mean()), "p": float(pt["p"]),
                          "t": pt, "d_z": float(sl.mean() / sd) if sd > 0 else float("nan"),
                          "boot_ci95": boot_mean(sl, rng), "predicted_sign": -1,
                          "kappa_means": {str(L): float(m[(fam, L)]["kappa"].mean()) for L in LAYERS}}
    adj = holm({k: v["p"] for k, v in t.items()})
    for k, v in t.items():
        est = v["diff"] if "diff" in v else v["mean_slope"]
        v["p_holm"] = adj[k]
        v["supports"] = bool(adj[k] < ALPHA and np.sign(est) == v["predicted_sign"])
        v["opposite_significant"] = bool(adj[k] < ALPHA and np.sign(est) == -v["predicted_sign"])
    return t


def readings(t: dict) -> dict:
    out = {}
    for P in ("P1", "P2", "P3"):
        sup = [v["supports"] for k, v in t.items() if k.startswith(P + "@")]
        out[P] = READINGS[0] if all(sup) else READINGS[2] if not any(sup) else READINGS[1]
    return out


def exploratory(m: dict) -> dict:
    cells = {f"{f}@L{L}": m[(f, L)] for f in FAMILIES for L in LAYERS}
    within = {c: {k: fu.spearman(v[k], v["gap"]) for k in ("sigma", "kappa", "cka")} for c, v in cells.items()}
    means = {c: {k: float(v[k].mean()) for k in ("sigma", "kappa", "cka", "gap")} for c, v in cells.items()}
    across = {k: fu.spearman([x[k] for x in means.values()], [x["gap"] for x in means.values()])
              for k in ("sigma", "kappa", "cka")}
    return {"within_cell_spearman": within, "cell_means": means, "across_cell_means_spearman": across}


def sanity(m: dict) -> dict:
    a8 = json.loads((ROOT / A8_ANALYSIS).read_text())
    rng = np.random.default_rng(BOOT_SEED + 1)
    out = {}
    for f in FAMILIES:
        for L in LAYERS:
            g = m[(f, L)]["gap"]
            out[f"{f}@L{L}"] = {"gap_mean": float(g.mean()), "boot_ci95": boot_mean(g, rng),
                                "reach_A3": float(m[(f, L)]["reach_A3"].mean()),
                                "reach_A4": float(m[(f, L)]["reach_A4"].mean())}
    for f in FAMILIES:
        G = np.column_stack([m[(f, L)]["gap"] for L in LAYERS])
        out[f"{f}_gap_slope"] = {"mean": float(slope_per_doubling(G).mean()),
                                 "boot_ci95": boot_mean(slope_per_doubling(G), rng)}
    ref = a8["secondary"]["gap_means"]
    for k in [k for k in out if "@" in k]:
        out[k]["amendment8_gap_mean"] = float(ref[k]["mean"])
        out[k]["same_direction_as_amendment8"] = bool(np.sign(out[k]["gap_mean"]) == np.sign(ref[k]["mean"]))
    return out


def analyse(m: dict) -> dict:
    t = tests(m)
    return {"tests": t, "readings": readings(t), "exploratory": exploratory(m), "sanity": sanity(m),
            "descriptive": {f"{f}@L{L}": {k: {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
                                          for k, v in m[(f, L)].items()}
                            for f in FAMILIES for L in LAYERS}}


# ---------------------------------------------------------------- summary
def summary(doc: dict) -> str:
    f, ci = fu._f, fu._ci
    t, r = doc["tests"], doc["readings"]
    L_ = ["# Amendment 10: embedding measures with saved weights (run once)", "",
          f"Analysed {doc['meta']['analysed_utc']} at commit {doc['meta'].get('git_commit', 'n/a')}.", "",
          "| Prediction | Reading |", "|---|---|",
          f"| P1 (H1): sigma higher on F1-S than F2, each L | **{r['P1']}** |",
          f"| P2 (H3): kappa decreases with L, each family | **{r['P2']}** |",
          f"| P3 (H1): A3-A4 CKA higher on F1-S than F2, each L | **{r['P3']}** |", "",
          "| Test | F1-S / F2 (or slope) | difference [boot 95% CI] | effect size | p | Holm p | supports |",
          "|---|---|---|---|---|---|---|"]
    for k, v in t.items():
        if "diff" in v:
            L_.append(f"| {k} ({v['measure']}) | {f(v['F1S_mean'])} / {f(v['F2_mean'])} | {f(v['diff'])} "
                      f"{ci(v['boot_ci95'])} | g {f(v['hedges_g'])} | {v['p']:.4g} | {v['p_holm']:.4g} | "
                      f"{'yes' if v['supports'] else 'no'} |")
        else:
            km = ", ".join(f"L{L} {f(x)}" for L, x in v["kappa_means"].items())
            L_.append(f"| {k} (kappa: {km}) | slope {f(v['mean_slope'])} | {ci(v['boot_ci95'])} | "
                      f"d_z {f(v['d_z'])} | {v['p']:.4g} | {v['p_holm']:.4g} | {'yes' if v['supports'] else 'no'} |")
    s = doc["sanity"]
    L_ += ["", "## Sanity: new gaps A4 - A3 (report only)", "", "| cell | A3 | A4 | gap [boot 95% CI] | amendment 8 gap | same direction |", "|---|---|---|---|---|---|"]
    for k, v in s.items():
        if "@" in k:
            L_.append(f"| {k} | {f(v['reach_A3'])} | {f(v['reach_A4'])} | {f(v['gap_mean'])} {ci(v['boot_ci95'])} | {f(v['amendment8_gap_mean'])} | {'yes' if v['same_direction_as_amendment8'] else 'no'} |")
    L_ += ["", f"Gap slope per doubling: F2 {f(s['F2_gap_slope']['mean'])} {ci(s['F2_gap_slope']['boot_ci95'])}; "
           f"F1-S {f(s['F1S_gap_slope']['mean'])} {ci(s['F1S_gap_slope']['boot_ci95'])}. Amendment 8: F2 +0.027 per doubling.",
           "", "## Exploratory: measures against the gap", "",
           "| cell | gap | sigma | kappa | CKA | rho(sigma, gap) | rho(kappa, gap) |", "|---|---|---|---|---|---|---|"]
    e = doc["exploratory"]
    for c, v in e["cell_means"].items():
        w = e["within_cell_spearman"][c]
        L_.append(f"| {c} | {f(v['gap'])} | {f(v['sigma'])} | {f(v['kappa'])} | {f(v['cka'])} | {f(w['sigma'])} | {f(w['kappa'])} |")
    a = e["across_cell_means_spearman"]
    L_ += ["", f"Across the 6 cell means: rho(sigma, gap) {f(a['sigma'])}, rho(kappa, gap) {f(a['kappa'])}, "
           f"rho(CKA, gap) {f(a['cka'])}."]
    return "\n".join(L_) + "\n"


# ---------------------------------------------------------------- runner
def run(registered: dict) -> dict:
    if (OUT / "analysis.json").exists():
        raise SystemExit(f"{OUT / 'analysis.json'} exists: the registered analysis runs once")
    checks, cells = {}, {}
    for fam in FAMILIES:
        for L in LAYERS:
            checks[f"{fam}@L{L}"], cells[(fam, L)] = load_cell(fam, L, registered)
    same_instances(cells)
    m = measure_cells(cells)
    doc = {"meta": {**fu._meta(registered), "unit_checks": checks, "manifests": {f"{k[0]}@L{k[1]}": v for k, v in MANIFESTS.items()},
                    "bootstrap": {"resamples": BOOT, "seed": BOOT_SEED}},
           **analyse(m)}
    OUT.mkdir(parents=True, exist_ok=True)
    return fu._write(OUT, doc, summary)


def main() -> None:
    from dsp import run as driver
    if stack.git_dirty():
        raise SystemExit("refusing to run the registered analysis from a dirty tree; commit first")
    registered = driver.check_preregistered((AMENDMENT, "dsp/embed.py", "dsp/embed_analysis.py", A8_ANALYSIS,
                                             *CONFIGS.values(), *INSTANCES.values(), *MANIFESTS.values()))
    print(summary(run(registered)))


if __name__ == "__main__":
    main()
