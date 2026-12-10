# F3 Paper 1 extension: data sources (addendum to ../DATA_SOURCES.md)

This folder is for Paper 1 development and is not registered. It holds drive networks for the
kept places of stage B's forward walk that come after the 100 registered networks. The walk
continues under the same rule: frame, order seed 20261125 and 20 km separation against every
earlier kept place. The files are built by `scripts/f3_extend_places.py networks`, which calls
`scripts/f3_fetch.py`'s own `extract()` and `build_place()`.

- **Place frame:** GeoNames `cities5000.zip`, the same file and the same `frame.tsv`, with the
  hash checked against `../manifest.json`. Licence CC BY 4.0. Attribution: GeoNames,
  https://www.geonames.org.
- **Road networks:** the same Geofabrik extract `../raw/australia-latest.osm.pbf`. Its SHA-256
  `356efea9…33a53` is checked before any build, and the replication timestamp is
  2026-11-23T21:21:17Z. OSMnx 2.1.1, with the same build as `../DATA_SOURCES.md`.
- **Licence:** OpenStreetMap data © OpenStreetMap contributors, Open Database License (ODbL)
  1.0 (https://www.openstreetmap.org/copyright).
  - The `<geonameid>.json` files here, and any instance files derived from them, are derived
    databases.
  - If they are released publicly, they must be offered under the ODbL.
  - Figures and papers need the attribution.

| File | Content |
|---|---|
| `<geonameid>.json` | one network per place, in the same format as `../places/` |
| `manifest_paper1.json` | the walk from entry 349 (after the registered manifest's prefix) to the last place built, with skip reasons and file SHA-256 |
| `acceptance_<tag>.json` | places accepted along the continued walk under a criterion (`d24_32`: an accepted ball at d = 24 and d = 32), with every attempt |
