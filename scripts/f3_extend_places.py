"""Paper 1, F3: continue stage B's forward place walk to find more places (development only, not registered).

Stage B (amendment 2) walked a fixed list. It took the GeoNames frame (data/f3/frame.tsv),
shuffled it once with `places.order_seed`, and walked the shuffled list forward. A place within
`min_separation_km` of an earlier kept place was skipped. The first 100 kept places got a
network (data/f3/places/, data/f3/manifest.json). Stage B then tried those places in order and
accepted 60 that host an accepted ball (dsp.instances._f3_place) at d = 16, 32 and 48. The 60th
was the 93rd place it tried. Amendment 12 used 10 of the rejected ones for the baselines pilot.

This script continues that same walk:

1. walk: recompute the forward walk from frame.tsv, the order seed and the separation rule
   (scripts/f3_fetch.walk). It checks that the frame hash, the permutation and every entry of
   the registered manifest's forward walk come out the same. The separation rule is applied
   once over the whole walk. A new place is therefore checked against EVERY earlier kept place
   of the walk: the 60 registered, the 10 pilot, the 23 other places stage B rejected, and the
   7 built places stage B never reached. This is the rule as registered. Nothing is re-decided.
2. networks (OSMnx env, as f3_fetch): build drive networks for the next kept places after the
   registered 100. It uses f3_fetch's own extract() and build_place() on the same Geofabrik
   extract, and writes them only to data/f3/places_paper1/ with manifest_paper1.json.
3. accept (.venv): go along the kept places, in walk order, that have a network and are not
   used. Test each against a parameterised criterion: an accepted ball, by stage B's rule
   (_f3_place: first centre attempt with an exact ball that passes _eval_ok), at every diameter
   in --require. Stop at --n accepted places. Writes
   data/f3/places_paper1/acceptance_<tag>.json.

Excluded ("used"): every geonameid in results/*f3*/instances.json (registered stage B, its
thesis and bench subsets, the baselines pilot), and the dev places (kept places of the
backward walk). By default the places stage B tried and rejected are also excluded, so the
extension starts at the first place stage B never tried. --include-stageb-rejected admits the
rejected places that are not otherwise used; this is an open decision.

  uv run --no-project --python 3.11 --with osmnx==2.1.1 --with osmium==4.0.2 --with pyyaml \
      python scripts/f3_extend_places.py networks --n-new 80
  .venv/Scripts/python.exe scripts/f3_extend_places.py accept --require 24 32 --n 60
  .venv/Scripts/python.exe scripts/f3_extend_places.py walk

OpenStreetMap data (c) OpenStreetMap contributors, ODbL 1.0 (data/f3/places_paper1/DATA_SOURCES.md).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(1, str(ROOT))                    # dsp (accept only; networks runs without it)
import f3_fetch  # noqa: E402  (read-only use: walk, haversine, extract, build_place)

CFG = ROOT / "configs" / "stage_b_f3.yaml"
F3 = ROOT / "data" / "f3"
REG_PLACES = F3 / "places"
OUT = F3 / "places_paper1"
MANIFEST = F3 / "manifest.json"
NEW_MANIFEST = OUT / "manifest_paper1.json"
STAGE_B = ROOT / "results" / "stage_b_f3" / "instances.json"


def load_cfg() -> dict:
    return yaml.safe_load(open(CFG, encoding="utf-8"))


def _json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: pathlib.Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(payload, indent=1).encode())          # LF on every OS


# ---------------------------------------------------------------- the walk
def frame_rows() -> list[dict]:
    """frame.tsv as written by f3_fetch.frame(), checked against the registered manifest."""
    raw = (F3 / "frame.tsv").read_bytes()
    want = _json(MANIFEST)["frame"]["frame_tsv_sha256"]
    if hashlib.sha256(raw).hexdigest() != want:
        raise SystemExit("data/f3/frame.tsv differs from the registered frame hash")
    return list(csv.DictReader(raw.decode("utf-8").splitlines(), delimiter="\t"))


def forward_walk(cfg: dict | None = None) -> list[dict]:
    """The whole forward walk: [{pos, geonameid, name, status, place}], identical to the
    registered manifest on its prefix (checked)."""
    P = (cfg or load_cfg())["places"]
    places = frame_rows()
    order = [int(i) for i in np.random.default_rng(int(P["order_seed"])).permutation(len(places))]
    man = _json(MANIFEST)
    if [places[i]["geonameid"] for i in order] != man["order_geonameids"]:
        raise SystemExit("permutation differs from the registered manifest")
    w = f3_fetch.walk(places, order, float(P["min_separation_km"]))
    out = [{"pos": k, "geonameid": p["geonameid"], "name": p["name"], "status": s, "place": p}
           for k, (p, s) in enumerate(w)]
    for e, r in zip(man["walks"]["forward"], out):
        reg = "kept" if e["status"].startswith("kept") else e["status"]
        if (e["geonameid"], reg) != (r["geonameid"], r["status"]):
            raise SystemExit(f"walk differs from the registered manifest at {r['pos']}: {e} vs {r['status']}")
    return out


def registered_built() -> list[str]:
    """Forward places with a registered network file, in walk order (= dsp.families.f3_order)."""
    return [e["geonameid"] for e in _json(MANIFEST)["walks"]["forward"] if "file_sha256" in e]


def dev_places() -> list[str]:
    return [e["geonameid"] for e in _json(MANIFEST)["walks"]["backward"] if e["status"].startswith("kept")]


def used_places() -> dict[str, list[str]]:
    """geonameid -> where it is used: every results/*f3*/instances.json, and the dev places."""
    used: dict[str, list[str]] = {}
    for f in sorted(glob.glob(str(ROOT / "results" / "*f3*" / "instances*.json"))):
        rel = pathlib.Path(f).relative_to(ROOT).as_posix()
        if rel.startswith("results/dev_paper1"):
            continue
        for i in _json(pathlib.Path(f)).get("instances", []):
            if "geonameid" in i:
                used.setdefault(str(i["geonameid"]), [])
                if rel not in used[str(i["geonameid"])]:
                    used[str(i["geonameid"])].append(rel)
    for g in dev_places():
        used.setdefault(g, []).append("dev (backward walk)")
    return used


def stage_b_tried() -> list[str]:
    return [w["geonameid"] for w in _json(STAGE_B)["place_walk"]]


def candidates(walk: list[dict], include_stageb_rejected: bool = False) -> list[dict]:
    """Kept forward places, in walk order, that may be accepted for Paper 1."""
    used = used_places()
    tried = set(stage_b_tried())
    out = []
    for e in walk:
        if e["status"] != "kept" or e["geonameid"] in used:
            continue
        if e["geonameid"] in tried and not include_stageb_rejected:
            continue
        out.append(e)
    return out


# ---------------------------------------------------------------- places and acceptance
def place_file(gid: str) -> pathlib.Path | None:
    for d in (OUT, REG_PLACES):
        f = d / f"{gid}.json"
        if f.exists():
            return f
    return None


def load_place_any(gid: str) -> dict:
    f = place_file(gid)
    if f is None:
        raise FileNotFoundError(f"no network for place {gid}")
    return json.loads(f.read_text(encoding="utf-8"))


def place_balls(gid: str, D: int, max_attempts: int):
    """dsp.families.f3_balls on a place file from either folder."""
    from dsp.families import adjacency, hop_ball, place_centres, subgraph_record
    place = load_place_any(gid)
    xy = np.asarray(place["xy"], dtype=float)
    adj = adjacency(len(xy), place["edges"])
    for a, c in enumerate(place_centres(place, max_attempts)):
        res = hop_ball(adj, c, D)
        if res:
            yield a, c, res["R"], subgraph_record(xy, adj, res["nodes"]), [int(i) for i in res["nodes"]]


def place_instance(cfg: dict, gid: str, D: int) -> tuple[dict | None, list[dict]]:
    """Stage B's rule at one diameter (dsp.instances._f3_place): the first centre attempt with
    an exact ball that passes _eval_ok. Random draws are keyed by the place, as in stage B."""
    from dsp.instances import _eval_ok, _finish, _weight_seed
    ic = cfg["instances"]
    key = int(gid)
    log = []
    for a, c, R, graph, base in place_balls(gid, D, int(ic["max_attempts"])):
        rec = {"family": "F3", "target_diameter": D, "geonameid": gid, "attempt": a,
               "centre": c, "R": R, "diameter": D, "graph": graph, "base_node_index": base,
               "weight_seed": _weight_seed(ic["master_seed"], key, 3),
               "master_seed": ic["master_seed"]}
        inst = _finish(cfg, rec, key, D)
        ev = _eval_ok(cfg, inst, key)
        log.append({"attempt": a, **{k: ev[k] for k in ("band_candidates_base", "share_states_ok", "ok")}})
        if ev["ok"]:
            inst["eval_feasibility"] = ev
            return inst, log
    return None, log


def place_accept(cfg: dict, gid: str, require: list[int]) -> tuple[dict[int, dict] | None, dict]:
    """Accepted instance at every diameter in `require` (ascending), or None at the first
    diameter without one."""
    out, log = {}, {}
    for D in sorted(int(d) for d in require):
        inst, log[D] = place_instance(cfg, gid, D)
        if inst is None:
            return None, log
        out[D] = inst
    return out, log


def tag(require: list[int]) -> str:
    return "d" + "_".join(str(d) for d in sorted(require))


# ---------------------------------------------------------------- commands
def cmd_walk(a) -> None:
    w = forward_walk()
    kept = [e for e in w if e["status"] == "kept"]
    reg = registered_built()
    cand = candidates(w, a.include_stageb_rejected)
    print(f"forward walk: {len(w)} places, {len(kept)} kept; registered networks {len(reg)} "
          f"(walk positions 0-{max(e['pos'] for e in w if e['geonameid'] in set(reg))})")
    print(f"used places: {len(used_places())}; candidates {len(cand)}; first 10: "
          f"{[(e['pos'], e['geonameid']) for e in cand[:10]]}")


def cmd_networks(a) -> None:
    cfg = load_cfg()
    half = float(cfg["places"]["bbox_half_m"])
    w = forward_walk(cfg)
    reg = set(registered_built())
    last_reg = max(e["pos"] for e in w if e["geonameid"] in reg)
    dev = set(dev_places())
    new = [e for e in w if e["pos"] > last_reg and e["status"] == "kept" and e["geonameid"] not in dev]
    todo = new[: a.n_new]
    OUT.mkdir(parents=True, exist_ok=True)
    need = {e["geonameid"]: e["place"] for e in todo if not (OUT / f"{e['geonameid']}.json").exists()}
    snap = f3_fetch.snapshot_record()
    if snap["sha256"] != _json(MANIFEST)["snapshot"]["sha256"]:
        raise SystemExit("OSM extract differs from the registered snapshot")
    failed = {}
    if need:
        t0 = time.time()
        elems = f3_fetch.extract(list(need.values()), half)
        print(f"extract pass {time.time() - t0:.0f}s for {len(need)} places", flush=True)
        for g, p in need.items():
            t1 = time.time()
            try:
                rec = f3_fetch.build_place(p, half, elems[g], snap)
                (OUT / f"{g}.json").write_bytes(json.dumps(rec).encode())
                print(f"{p['name']} ({g}): {rec['n_nodes']} nodes, {rec['n_edges']} edges, "
                      f"{time.time() - t1:.1f}s", flush=True)
            except Exception as ex:                 # e.g. no drive network in the box
                failed[g] = f"{type(ex).__name__}: {ex}"
                print(f"{p['name']} ({g}) failed: {failed[g]}", flush=True)
        print(f"networks: {time.time() - t0:.0f}s in all", flush=True)
    # the walk from the first entry after the registered prefix to the last place built here
    end = todo[-1]["pos"] if todo else last_reg
    prev = _json(NEW_MANIFEST) if NEW_MANIFEST.exists() else {}
    prev_fail = {e["geonameid"]: e.get("error") for e in prev.get("walk_continued", []) if e.get("error")}
    entries = []
    for e in w[len(_json(MANIFEST)["walks"]["forward"]): end + 1]:
        r = {"pos": e["pos"], "geonameid": e["geonameid"], "name": e["name"], "status": e["status"]}
        f = OUT / f"{e['geonameid']}.json"
        if e["status"] == "kept" and e["geonameid"] in dev:
            r["status"] = "kept; dev place (backward walk), not built"
        elif e["status"] == "kept" and f.exists():
            r["file"] = f"data/f3/places_paper1/{f.name}"
            r["file_sha256"] = f3_fetch.sha256_file(f)
        elif e["status"] == "kept":
            r["status"] = "kept; no network"
            err = failed.get(e["geonameid"]) or prev_fail.get(e["geonameid"])
            if err:
                r["error"] = err
        entries.append(r)
    _write(NEW_MANIFEST, {
        "purpose": "Paper 1 development: continuation of stage B's registered forward walk (not registered)",
        "frame": _json(MANIFEST)["frame"], "snapshot": snap,
        "rule": {k: cfg["places"][k] for k in ("order_seed", "direction", "min_separation_km", "bbox_half_m")},
        "registered_prefix": {"manifest": "data/f3/manifest.json", "entries": len(_json(MANIFEST)["walks"]["forward"]),
                              "last_registered_network_pos": last_reg, "check": "identical"},
        "separation": "applied over the whole walk: each place against every earlier kept place, "
                      "registered or new (scripts/f3_fetch.walk)",
        "walk_continued": entries,
        "attribution": "(c) OpenStreetMap contributors, ODbL 1.0; GeoNames CC BY 4.0"})
    n_files = sum("file_sha256" in e for e in entries)
    print(f"walk positions {len(_json(MANIFEST)['walks']['forward'])}-{end}: {len(entries)} entries, "
          f"{sum(e['status'].startswith('kept') for e in entries)} kept, {n_files} networks")


def cmd_accept(a) -> None:
    cfg = load_cfg()
    req = sorted(int(d) for d in a.require)
    w = forward_walk(cfg)
    cand = candidates(w, a.include_stageb_rejected)
    t0 = time.time()
    # kept places whose network build was attempted and failed (skipped, as stage B's "kept; no network")
    no_net_known = {x["geonameid"] for x in _json(MANIFEST)["walks"]["forward"] if x["status"] == "kept; no network"}
    if NEW_MANIFEST.exists():
        no_net_known |= {x["geonameid"] for x in _json(NEW_MANIFEST)["walk_continued"] if x["status"] == "kept; no network"
                         and "error" in x}
    accepted, log, no_net = [], [], []
    for e in cand:
        g = e["geonameid"]
        if place_file(g) is None:
            if g in no_net_known:
                no_net.append(g)
                continue
            print(f"walk position {e['pos']} ({g}): no network built yet; stopping")
            break
        t1 = time.time()
        res, lg = place_accept(cfg, g, req)
        ent = {"pos": e["pos"], "geonameid": g, "name": e["name"],
               "network": place_file(g).relative_to(ROOT).as_posix(),
               "paper1_index": len(accepted) if res else None,
               "attempts": {str(D): v for D, v in lg.items()}, "seconds": round(time.time() - t1, 2)}
        if res:
            ent["accepted"] = {str(D): {"attempt": i["attempt"], "R": i["R"], "n_nodes": len(i["graph"]["coords"]),
                                        "share_states_ok": i["eval_feasibility"]["share_states_ok"]}
                               for D, i in res.items()}
            accepted.append(g)
        log.append(ent)
        print(f"pos {e['pos']:>4} {g:>9} {e['name'][:24]:<24} "
              f"{'ACCEPT #' + str(len(accepted) - 1) if res else 'reject'} "
              f"{ {D: [x['attempt'] for x in v if x['ok']] for D, v in lg.items()} }", flush=True)
        if len(accepted) >= a.n:
            break
    tried = len(log)
    out = OUT / f"acceptance_{tag(req)}{'_withrejected' if a.include_stageb_rejected else ''}.json"
    _write(out, {
        "purpose": "Paper 1 development: places accepted along the continued forward walk (not registered)",
        "criterion": {"require_diameters": req, "rule": "dsp.instances._f3_place per diameter: first centre "
                      "attempt with an exact ball passing _eval_ok (stage B config)",
                      "include_stageb_rejected": a.include_stageb_rejected},
        "excluded": used_places(), "stage_b_tried": stage_b_tried(),
        "n_wanted": a.n, "n_accepted": len(accepted), "n_tried": tried, "no_network_skipped": no_net,
        "acceptance_rate": round(len(accepted) / tried, 4) if tried else None,
        "last_walk_pos": log[-1]["pos"] if log else None,
        "accepted_geonameids": accepted, "log": log, "seconds": round(time.time() - t0, 1),
        "attribution": "(c) OpenStreetMap contributors, ODbL 1.0; GeoNames CC BY 4.0"})
    print(f"accepted {len(accepted)}/{tried} tried ({time.time() - t0:.0f}s); last walk position "
          f"{log[-1]['pos'] if log else None}; written {out.relative_to(ROOT).as_posix()}")
    if len(accepted) < a.n:
        print(f"NOT ENOUGH: need {a.n - len(accepted)} more; build more networks (networks --n-new)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("walk")
    p.add_argument("--include-stageb-rejected", action="store_true")
    p = sub.add_parser("networks")
    p.add_argument("--n-new", type=int, default=80, help="kept places after the registered 100 to build")
    p = sub.add_parser("accept")
    p.add_argument("--require", type=int, nargs="+", default=[24, 32],
                   help="diameters at which a place must host an accepted ball (open decision)")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--include-stageb-rejected", action="store_true")
    a = ap.parse_args()
    {"walk": cmd_walk, "networks": cmd_networks, "accept": cmd_accept}[a.cmd](a)


if __name__ == "__main__":
    main()
