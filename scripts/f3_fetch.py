"""F3 data: the place frame (GeoNames) and one OpenStreetMap drive network per candidate place,
built from a single dated Geofabrik extract of Australia.

Runs outside the experiment environment, so the registered venv is unchanged:

  uv run --no-project --python 3.11 --with osmnx==2.1.1 --with osmium==4.0.2 --with pyyaml \
      python scripts/f3_fetch.py [--forward N] [--backward M]

1. Frame: GeoNames cities5000.zip (CC BY 4.0), the rows of the configured country, feature
   class and minimum population, sorted by geonameid (data/f3/frame.tsv), permuted with
   `places.order_seed`.
2. Walks: the permutation forward (experiment) and backward (dev). A place is skipped if it lies
   within `min_separation_km` of an earlier kept place of the same walk. This is decided from
   coordinates only, before any network is built. The first N kept places forward and M
   backward get a network.
3. Networks: OSMnx's own graph_from_point(dist = `bbox_half_m`, dist_type "bbox", network_type
   "drive", simplify, largest weakly connected component). The single Overpass download step
   is replaced by the same elements read from the Geofabrik extract
   (data/f3/raw/australia-latest.osm.pbf): every way passing OSMnx's "drive" filter with a node
   inside the buffered query polygon, and all of those ways' nodes. Every other step (graph
   creation, truncation, components, simplification) is OSMnx's code.
   - The public Overpass server asks automated bulk users to run their own instance. The
     extract also gives every place the same snapshot date.
   - The graph is projected to UTM, made undirected and simple, and saved as
     data/f3/places/<geonameid>.json, with node coordinates in metres, the edge list, OSM ids
     and the gazetteer point in the same projection.

Feasibility (an exact hop diameter of 16, 32 and 48) is decided later by the instance builder
(dsp/families.py) from these files alone. Resumable: existing place files are kept.
OpenStreetMap data (c) OpenStreetMap contributors, ODbL 1.0 (data/f3/DATA_SOURCES.md).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import pathlib
import re
import time
import zipfile

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "stage_b_f3.yaml"
OUT = ROOT / "data" / "f3"
PBF = OUT / "raw" / "australia-latest.osm.pbf"
PBF_URL = "https://download.geofabrik.de/australia-oceania/australia-latest.osm.pbf"
GEONAMES_URL = "https://download.geonames.org/export/dump/cities5000.zip"
COLS = ["geonameid", "name", "asciiname", "alternatenames", "latitude", "longitude",
        "feature_class", "feature_code", "country_code", "cc2", "admin1", "admin2", "admin3",
        "admin4", "population", "elevation", "dem", "timezone", "modification_date"]

# OSMnx 2.1.1 _overpass._get_network_filter("drive") with settings.default_access, as Overpass
# evaluates it: `!~` is an unanchored, case-sensitive regex test that a missing key passes.
DRIVE_EXCLUDE = [("area", "yes"), ("access", "private"),
                 ("highway", "abandoned|bridleway|bus_guideway|construction|corridor|cycleway|"
                             "elevator|escalator|footway|no|path|pedestrian|planned|platform|"
                             "proposed|raceway|razed|rest_area|service|services|steps|track"),
                 ("motor_vehicle", "no"), ("motorcar", "no"),
                 ("service", "alley|driveway|emergency_access|parking|parking_aisle|private")]
DRIVE_RE = [(k, re.compile(v)) for k, v in DRIVE_EXCLUDE]


def drive_way(tags: dict) -> bool:
    return "highway" in tags and not any(k in tags and rx.search(tags[k]) for k, rx in DRIVE_RE)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def frame(P: dict) -> tuple[list[dict], dict]:
    raw = OUT / "raw" / "cities5000.zip"
    if not raw.exists():
        import urllib.request
        raw.parent.mkdir(parents=True, exist_ok=True)
        t = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        req = urllib.request.Request(GEONAMES_URL, headers={"User-Agent": "Mozilla/5.0 (compatible; data-fetch)"})
        raw.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        (OUT / "raw" / "cities5000.downloaded_utc").write_text(t)
    zb = raw.read_bytes()
    txt = zipfile.ZipFile(io.BytesIO(zb)).read("cities5000.txt").decode("utf-8")
    rows = [dict(zip(COLS, r)) for r in csv.reader(io.StringIO(txt), delimiter="\t", quoting=csv.QUOTE_NONE)]
    keep = [r for r in rows if r["country_code"] == P["country"] and r["feature_class"] == P["feature_class"]
            and int(r["population"] or 0) >= int(P["min_population"])]
    keep.sort(key=lambda r: int(r["geonameid"]))
    fields = ["geonameid", "name", "latitude", "longitude", "feature_code", "admin1", "population"]
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(fields)
    for r in keep:
        w.writerow([r[f] for f in fields])
    (OUT / "frame.tsv").write_bytes(buf.getvalue().encode())
    meta = {"url": GEONAMES_URL, "zip_sha256": hashlib.sha256(zb).hexdigest(),
            "downloaded_utc": (OUT / "raw" / "cities5000.downloaded_utc").read_text().strip(),
            "licence": "CC BY 4.0 (GeoNames, https://www.geonames.org)",
            "filter": {k: P[k] for k in ("country", "feature_class", "min_population")},
            "frame_size": len(keep), "frame_tsv_sha256": hashlib.sha256(buf.getvalue().encode()).hexdigest()}
    return [{f: r[f] for f in fields} for r in keep], meta


def haversine_km(a: dict, b: dict) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (float(a["latitude"]), float(a["longitude"]),
                                            float(b["latitude"]), float(b["longitude"])))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def walk(places: list[dict], order: list[int], min_km: float) -> list[tuple[dict, str]]:
    """(place, 'kept' | 'skipped: within X km of <id>') along `order`, from coordinates only."""
    kept: list[dict] = []
    out = []
    for i in order:
        p = places[i]
        near = next((q for q in kept if haversine_km(p, q) < min_km), None)
        if near is None:
            kept.append(p)
            out.append((p, "kept"))
        else:
            out.append((p, f"skipped: within {min_km:g} km of {near['geonameid']}"))
    return out


def query_polygons(p: dict, half_m: float):
    """OSMnx's query polygon for graph_from_point(dist_type="bbox") and its 500 m buffer."""
    from osmnx import projection, utils_geo
    poly = utils_geo.bbox_to_poly(utils_geo.bbox_from_point((float(p["latitude"]), float(p["longitude"])), half_m))
    proj, crs = projection.project_geometry(poly)
    buff, _ = projection.project_geometry(proj.buffer(500), crs=crs, to_latlong=True)
    return poly, buff


def extract(places: list[dict], half_m: float) -> dict[str, list[dict]]:
    """One pass over the extract: per place, Overpass-style elements of the drive ways with a
    node inside the place's buffered polygon, and all nodes of those ways."""
    import osmium
    from shapely import contains_xy
    polys = {p["geonameid"]: query_polygons(p, half_m)[1] for p in places}
    boxes = {g: b.bounds for g, b in polys.items()}           # (minx, miny, maxx, maxy) = lon/lat
    gids = list(boxes)
    B = np.array([boxes[g] for g in gids])
    ways: dict[str, list] = {g: [] for g in gids}
    nodes: dict[str, dict] = {g: {} for g in gids}
    n_seen = 0
    fp = osmium.FileProcessor(str(PBF)).with_locations().with_filter(osmium.filter.KeyFilter("highway"))
    for obj in fp:
        if not obj.is_way():
            continue
        tags = {t.k: t.v for t in obj.tags}
        if not drive_way(tags):
            continue
        n_seen += 1
        refs, lon, lat = [], [], []
        for n in obj.nodes:
            if not n.location.valid():
                continue
            refs.append(n.ref)
            lon.append(n.location.lon)
            lat.append(n.location.lat)
        if len(refs) < 2:
            continue
        lon_a, lat_a = np.asarray(lon), np.asarray(lat)
        hit = np.flatnonzero((B[:, 0] <= lon_a.max()) & (B[:, 2] >= lon_a.min()) &
                             (B[:, 1] <= lat_a.max()) & (B[:, 3] >= lat_a.min()))
        for k in hit:
            g = gids[k]
            if not contains_xy(polys[g], lon_a, lat_a).any():
                continue
            ways[g].append({"type": "way", "id": int(obj.id), "nodes": [int(r) for r in refs], "tags": tags})
            for r, x, y in zip(refs, lon, lat):
                nodes[g][int(r)] = (y, x)
    print(f"extract: {n_seen} drive ways in Australia", flush=True)
    return {g: [{"type": "node", "id": i, "lat": y, "lon": x, "tags": {}} for i, (y, x) in nodes[g].items()]
            + ways[g] for g in gids}


def build_place(p: dict, half_m: float, elements: list[dict], snapshot: dict) -> dict:
    import networkx as nx
    import osmnx as ox
    from osmnx import _overpass
    from shapely.geometry import Point
    real = _overpass._download_overpass_network
    _overpass._download_overpass_network = lambda polygon, network_type, custom_filter: iter([{"elements": elements}])
    try:
        G = ox.graph_from_point((float(p["latitude"]), float(p["longitude"])), dist=half_m,
                                dist_type="bbox", network_type="drive", simplify=True, retain_all=False)
    finally:
        _overpass._download_overpass_network = real
    Gp = ox.project_graph(G)
    centre, _ = ox.projection.project_geometry(Point(float(p["longitude"]), float(p["latitude"])),
                                               to_crs=Gp.graph["crs"])
    U = nx.Graph()
    for u, v in Gp.edges():
        if u != v:
            U.add_edge(u, v)
    comp = max(nx.connected_components(U), key=len)
    ids = sorted(comp)
    idx = {n: i for i, n in enumerate(ids)}
    edges = sorted({tuple(sorted((idx[u], idx[v]))) for u, v in U.subgraph(comp).edges()})
    return {"geonameid": p["geonameid"], "name": p["name"], "latitude": float(p["latitude"]),
            "longitude": float(p["longitude"]), "population": int(p["population"]),
            "feature_code": p["feature_code"], "admin1": p["admin1"], "bbox_half_m": half_m,
            "crs": str(Gp.graph["crs"]), "centre_xy": [round(centre.x, 3), round(centre.y, 3)],
            "n_nodes": len(ids), "n_edges": len(edges), "osm_ids": [int(n) for n in ids],
            "xy": [[round(float(Gp.nodes[n]["x"]), 3), round(float(Gp.nodes[n]["y"]), 3)] for n in ids],
            "edges": [list(e) for e in edges], "source": snapshot, "osmnx_version": ox.__version__,
            "attribution": "(c) OpenStreetMap contributors, ODbL 1.0"}


def snapshot_record() -> dict:
    import osmium
    hdr = osmium.io.Reader(str(PBF), osmium.osm.osm_entity_bits.NOTHING).header()
    headers = (OUT / "raw" / "australia-latest.headers.txt").read_text(errors="replace")
    last_mod = [l.split(":", 1)[1].strip() for l in headers.splitlines() if l.lower().startswith("last-modified")]
    return {"url": PBF_URL, "sha256": sha256_file(PBF), "bytes": PBF.stat().st_size,
            "last_modified": last_mod[-1] if last_mod else None,
            "osmosis_replication_timestamp": hdr.get("osmosis_replication_timestamp"),
            "licence": "ODbL 1.0, (c) OpenStreetMap contributors"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forward", type=int, default=100, help="kept forward places to build")
    ap.add_argument("--backward", type=int, default=12, help="kept backward places to build")
    a = ap.parse_args()
    P = yaml.safe_load(open(CFG))["places"]
    half = float(P["bbox_half_m"])
    places, meta = frame(P)
    order = [int(i) for i in np.random.default_rng(int(P["order_seed"])).permutation(len(places))]
    walks = {"forward": walk(places, order, float(P["min_separation_km"])),
             "backward": walk(places, order[::-1], float(P["min_separation_km"]))}
    want = {"forward": a.forward, "backward": a.backward}
    todo = {d: [p for p, s in w if s == "kept"][: want[d]] for d, w in walks.items()}
    (OUT / "places").mkdir(parents=True, exist_ok=True)
    snap = snapshot_record()
    need = {p["geonameid"]: p for d in todo for p in todo[d]
            if not (OUT / "places" / f"{p['geonameid']}.json").exists()}
    if need:
        t0 = time.time()
        elems = extract(list(need.values()), half)
        print(f"extract pass {time.time() - t0:.0f}s for {len(need)} places", flush=True)
        for g, p in need.items():
            try:
                rec = build_place(p, half, elems[g], snap)
                (OUT / "places" / f"{g}.json").write_bytes(json.dumps(rec).encode())
                print(f"{p['name']} ({g}): {rec['n_nodes']} nodes, {rec['n_edges']} edges", flush=True)
            except Exception as ex:                 # e.g. no drive network in the box
                print(f"{p['name']} ({g}) failed: {type(ex).__name__}: {ex}", flush=True)
    log = {"frame": meta, "snapshot": snap, "order_geonameids": [places[i]["geonameid"] for i in order],
           "walks": {}}
    for d, w in walks.items():
        entries, n_built = [], 0
        for p, status in w:
            e = {"geonameid": p["geonameid"], "name": p["name"], "status": status}
            f = OUT / "places" / f"{p['geonameid']}.json"
            if status == "kept" and n_built < want[d] and f.exists():
                e["file_sha256"] = sha256_file(f)
                n_built += 1
            elif status == "kept" and n_built < want[d]:
                e["status"] = "kept; no network"
            entries.append(e)
            if n_built >= want[d]:
                break
        log["walks"][d] = entries
    (OUT / "manifest.json").write_bytes(json.dumps(log, indent=1).encode())
    print(f"frame {meta['frame_size']} places; networks forward "
          f"{sum('file_sha256' in e for e in log['walks']['forward'])}, backward "
          f"{sum('file_sha256' in e for e in log['walks']['backward'])}", flush=True)


if __name__ == "__main__":
    main()
