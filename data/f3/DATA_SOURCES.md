# F3 data sources

Family F3 (stage B, amendment 2): OpenStreetMap drive networks of Australian places. They are
built by `scripts/f3_fetch.py`; `manifest.json` records every step.

## Place frame: GeoNames

- **Source:** `https://download.geonames.org/export/dump/cities5000.zip`, downloaded
  2026-11-24T13:16:47Z. SHA-256 `a032af7a…98e22d`.
- **Licence:** CC BY 4.0. Attribution: GeoNames, https://www.geonames.org.
- **Frame:** `frame.tsv` holds the rows with country AU, feature class P (populated places) and
  population ≥ 5,000. There are 1,495 places, sorted by geonameid.
- **Order:** the places are permuted with seed 20261125. Then:
  - the experiment walks the permutation forward, and dev walks it backward;
  - a place within 20 km of an earlier kept place in the same walk is skipped.
- **Networks built:** for the first 100 kept places forward and the first 12 backward.

## Road networks: OpenStreetMap, via Geofabrik

- **Source:** `https://download.geofabrik.de/australia-oceania/australia-latest.osm.pbf`.
  - Last-Modified: Mon, 23 Nov 2026 23:40:06 GMT.
  - Replication timestamp: 2026-11-23T21:21:17Z.
  - Size: 977,558,492 bytes.
  - MD5 matches Geofabrik's `.md5`. SHA-256 `356efea9…33a53`.
- **Why a local extract:** the public Overpass server refused automated bulk queries
  (2026-11-25, Sydney time) and asks such users to run their own instance. A single extract also gives every
  place the same snapshot date.
- **Build:** OSMnx 2.1.1's own `graph_from_point(dist = 5000 m, dist_type "bbox",
  network_type "drive", simplify = True, retain_all = False)`.
  - Its one Overpass download is replaced by the same elements read from the extract: drive
    ways (OSMnx's filter) with a node in the 500 m-buffered query polygon, plus all their nodes.
  - Checked against three places fetched from Overpass on 2026-11-25 (Sydney time) before the switch (Cairns
    City, Mooloolaba, Glenvale). Node counts, edge counts and OSM node ids are identical.
- **Raw files:** the extract and the GeoNames zip are under `raw/` and are not committed.
  - Their hashes are recorded above and in `manifest.json`.
  - Geofabrik keeps dated copies of past extracts for a while. Otherwise, reproduce from the
    committed place files.
- **Licence:** OpenStreetMap data © OpenStreetMap contributors, Open Database License (ODbL)
  1.0 (https://www.openstreetmap.org/copyright).
  - The files in `places/` and the stage B instance files derived from them are derived
    databases.
  - If they are ever released publicly, they must be offered under the ODbL.
  - Figures and papers need the attribution.

## Files

| File | Content |
|---|---|
| `frame.tsv` | the place frame (geonameid, name, coordinates, feature code, state code, population) |
| `manifest.json` | frame and snapshot records, the permutation, both walks with every skip reason, and each place file's SHA-256 |
| `places/<geonameid>.json` | one network per place, holding the following: |
| | • UTM node coordinates in metres |
| | • the undirected simple edge list (largest component) |
| | • OSM node ids |
| | • the gazetteer point in the same projection |
| `fetch.log` | the build log |
