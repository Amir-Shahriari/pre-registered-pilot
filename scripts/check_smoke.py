"""Check the M1 smoke unit files against the pipeline invariants and print a pipeline table.

Prints no reach outcomes: smoke runs use a tiny budget on dev instances and are not analysed.
Usage: .venv/Scripts/python.exe scripts/check_smoke.py [results/smoke ...]
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARMS = ("A0_cold", "A1_her", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route", "A5_matched_count")


def check(folder: pathlib.Path) -> list[dict]:
    units = [json.load(open(p)) for p in sorted((folder / "units").rglob("*.json"))]
    if not units:
        raise SystemExit(f"no units in {folder}")
    out = []
    by_d: dict = {}
    for u in units:
        r, st, inst = u["row"], u["stack"], u["instance"]
        assert u["mode"] == "smoke"
        assert st["device"] == u["config"]["device"] and r["device_used"].split(":")[0] == st["device"]
        assert st["git_commit"] and st["git_dirty"] is False and st["seeds"] == [inst["seed_index"]]
        assert r["diameter"] == inst["diameter"] == inst["target_diameter"] == inst["query_hops"]
        assert r["n_nodes"] == 625 and r["heldout_n"] == u["config"]["eval"]["n_heldout_starts"]
        assert all(h["solvable"] for h in r["heldout"])
        by_d.setdefault(r["target_diameter"], {})[r["arm"]] = r
    for D, rows in sorted(by_d.items()):
        assert set(rows) == set(ARMS), (D, sorted(rows))
        assert len({(x["final_state_digest"], x["eval_state_digest"]) for x in rows.values()}) == 1
        assert len({tuple(h["start"] for h in x["heldout"]) for x in rows.values()}) == 1
        d3, d4, d5 = (rows[a]["demo"] for a in ("A3_goal_adjacent", "A4_full_route", "A5_matched_count"))
        assert d3["routes"] == d4["routes"] == d5["routes"]
        assert d3["kept_transitions"] == d5["kept_transitions"] == d3["routes_reaching_goal"]
        assert d4["kept_transitions"] == d4["route_transitions"]
        assert rows["A2_pretrain_once"]["demo"]["pretrain_pool"] == d4["kept_preseed"]
        for a in ("A0_cold", "A1_her", "A2_pretrain_once"):
            assert rows[a]["demo"]["expert_sampled"] == 0 and rows[a]["demo"]["final_expert_pool"] == 0
        for a in ARMS:
            x = rows[a]
            out.append({"d": D, "arm": a, "device": x["device_used"], "routes": x["demo"].get("routes", 0),
                        "demo_kept": x["demo"]["kept_transitions"] if a != "A2_pretrain_once"
                        else x["demo"]["pretrain_pool"],
                        "expert_sampled": x["demo"]["expert_sampled"],
                        "expert_share": x["demo"]["expert_sampled"] / max(1, 64 * x["demo"]["batches_sampled"]),
                        "grad_steps": x["grad_steps_total"], "train_s": round(x["train_s"], 1),
                        "eval_redraws": x["eval_state_redraws"]})
    return out


def main() -> None:
    folders = [ROOT / f for f in (sys.argv[1:] or ["results/smoke", "results/smoke_cuda"])]
    for f in folders:
        rows = check(f)
        print(f"\n{f.relative_to(ROOT)}: {len(rows)} units, all invariants hold")
        print(f"{'d':>3} {'arm':<18}{'device':<8}{'routes':>7}{'demo':>6}{'exp.samp':>9}{'share':>7}"
              f"{'grad':>6}{'train_s':>8}{'redraw':>7}")
        for r in rows:
            print(f"{r['d']:>3} {r['arm']:<18}{r['device']:<8}{r['routes']:>7}{r['demo_kept']:>6}"
                  f"{r['expert_sampled']:>9}{r['expert_share']:>7.2f}{r['grad_steps']:>6}{r['train_s']:>8}"
                  f"{r['eval_redraws']:>7}")


if __name__ == "__main__":
    main()
