"""Paper 1 DIMACS benchmark data: the New York City (NY) and San Francisco Bay Area (BAY) road
networks of the 9th DIMACS Implementation Challenge on shortest paths.

For each region it fetches three files, linked from the challenge download page
(http://www.diag.uniroma1.it/challenge9/download.shtml):
  data/USA-road-d/USA-road-d.<R>.gr.gz   distance graph
  data/USA-road-t/USA-road-t.<R>.gr.gz   travel-time graph
  data/USA-road-d/USA-road-d.<R>.co.gz   node coordinates (the same for both graphs)

The official URL is tried first. If it does not answer 200 (on 2026-12-10 the whole
/challenge9/ tree of www.diag.uniroma1.it answered 404), the file is fetched byte for byte
(Wayback `id_` mode) from the Internet Archive's newest 200 capture of the official URL, or
of its former host www.dis.uniroma1.it. The capture actually used is recorded.

Each file is checked (gzip readable, problem line counts as the download page lists) and its
size, MD5 and SHA-256 are written to data/dimacs/manifest.json and data/dimacs/DATA_SOURCES.md.
The compressed originals are kept in data/dimacs/raw/ (not committed); the loader
(dsp/dimacs.py) reads them directly. A generic User-Agent is sent; no personal data.

  .venv/Scripts/python.exe scripts/dimacs_fetch.py [--force]
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "dimacs"
RAW = OUT / "raw"
UA = "Mozilla/5.0 (compatible; research-data-fetch)"
PAGE = "http://www.diag.uniroma1.it/challenge9/download.shtml"
BASE = "http://www.diag.uniroma1.it/challenge9/"
OLD_HOST = ("www.diag.uniroma1.it", "www.dis.uniroma1.it")
REGIONS = {"NY": {"nodes": 264346, "arcs": 733846}, "BAY": {"nodes": 321270, "arcs": 800172}}
KINDS = {"d.gr": "data/USA-road-d/USA-road-d.{r}.gr.gz",
         "t.gr": "data/USA-road-t/USA-road-t.{r}.gr.gz",
         "co": "data/USA-road-d/USA-road-d.{r}.co.gz"}
# Quoted from the download page (archived capture recorded in the manifest).
LICENCE = ("Unless otherwise stated, the files available at this page contain data/software in "
           "the public domain and can be freely downloaded.")
KNOWN_ISSUES = ("Known issues : the data has numerous errors, in particular gaps in major highways "
                "and bridges. This may result in routes that are very different from real-life ones. "
                "One should take this into consideration when experimenting with the data.")


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get(url: str, tries: int = 4) -> tuple[int, bytes]:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}),
                                        timeout=120) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return e.code, b""
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"{url}: {err}")


def wayback(url: str) -> tuple[str, str] | None:
    """(timestamp, raw-capture URL) of the newest 200 capture of `url` or its old-host twin."""
    for host in OLD_HOST:
        u = url.replace(OLD_HOST[0], host)
        q = (f"https://web.archive.org/cdx/search/cdx?url={u.split('://', 1)[1]}"
             "&filter=statuscode:200&fl=timestamp,original&output=json")
        st, body = get(q)
        try:
            rows = json.loads(body)[1:] if st == 200 and body.strip() else []
        except json.JSONDecodeError:
            rows = []
        if rows:
            ts, orig = rows[-1]
            return ts, f"https://web.archive.org/web/{ts}id_/{orig}"
    return None


def fetch(url: str) -> dict:
    st, body = get(url)
    rec = {"official_url": url, "official_status": st}
    if st == 200 and body:
        rec.update(source_url=url, via="official")
    else:
        wb = wayback(url)
        if wb is None:
            raise RuntimeError(f"{url}: HTTP {st} and no Internet Archive capture")
        rec.update(source_url=wb[1], via="internet_archive", capture_timestamp=wb[0])
        st, body = get(wb[1])
        if st != 200:
            raise RuntimeError(f"{wb[1]}: HTTP {st}")
    rec.update(downloaded_utc=now(), size_bytes=len(body), md5=hashlib.md5(body).hexdigest(),
               sha256=hashlib.sha256(body).hexdigest())
    return rec, body


def problem_line(path: pathlib.Path) -> list[str]:
    with gzip.open(path, "rt", encoding="ascii") as f:
        for line in f:
            if line.startswith("p"):
                return line.split()
    raise ValueError(f"{path}: no problem line")


def check(region: str, kind: str, path: pathlib.Path) -> None:
    p = problem_line(path)
    exp = REGIONS[region]
    if kind == "co":
        ok = p[:4] == ["p", "aux", "sp", "co"] and int(p[4]) == exp["nodes"]
    else:
        ok = p[:2] == ["p", "sp"] and int(p[2]) == exp["nodes"] and int(p[3]) == exp["arcs"]
    if not ok:
        raise ValueError(f"{path.name}: problem line {p} does not match the page's counts {exp}")
    with gzip.open(path, "rb") as f:          # whole stream readable (CRC checked at the end)
        while f.read(1 << 20):
            pass


def write_sources(man: dict) -> None:
    pg = man["download_page"]
    lines = [
        "# DIMACS data sources",
        "",
        "Paper 1 public benchmark: the New York City (NY) and San Francisco Bay Area (BAY) road",
        "networks of the 9th DIMACS Implementation Challenge on shortest paths",
        "(Demetrescu, Goldberg and Johnson, eds.). Fetched by `scripts/dimacs_fetch.py`;",
        "`manifest.json` holds the same records in machine form.",
        "",
        "## Download page",
        "",
        f"- **Official page:** {pg['official_url']} (answered HTTP {pg['official_status']} on "
        f"{pg['checked_utc']}).",
    ]
    if pg.get("capture_url"):
        lines.append(f"- **Archived capture read instead:** {pg['capture_url']} (Internet Archive, "
                     f"capture {pg['capture_timestamp']}).")
    lines += [
        "- **Licence / terms of use, as stated on the page (quoted):**",
        f"  > {LICENCE}",
        "",
        "  No other licence or terms are stated for the road-network files on the page.",
        "- **Data caveat stated on the page (quoted):**",
        f"  > {KNOWN_ISSUES}",
        "- **File format** (http://www.diag.uniroma1.it/challenge9/format.shtml): `.gr` has a",
        "  problem line `p sp n m` and arc lines `a U V W` (tail, head, integer weight); \"Graphs",
        "  can be interpreted as directed or undirected, depending on the problem being studied\"",
        "  and \"can have parallel arcs and self-loops\". `.co` has `p aux sp co n` and lines",
        "  `v id x y` (longitude and latitude times 10^6). The distance and travel-time graphs share",
        "  one coordinate file.",
        "",
        "## Files",
        "",
        "| Region | File | Official URL | Fetched from | Downloaded (UTC) | Bytes | MD5 | SHA-256 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in man["files"]:
        src = "official" if f["via"] == "official" else f"[IA {f['capture_timestamp']}]({f['source_url']})"
        lines.append(f"| {f['region']} | `{f['file']}` | {f['official_url']} | {src} | {f['downloaded_utc']} | "
                     f"{f['size_bytes']:,} | `{f['md5']}` | `{f['sha256']}` |")
    lines += [
        "",
        "Every file was checked: gzip stream complete, and the problem line's node and arc counts",
        "equal the download page's table (NY 264,346 nodes, 733,846 arcs; BAY 321,270 and 800,172).",
        "",
        "## Notes",
        "",
        "- **Why the Internet Archive:** when fetched, the official page and every official file URL",
        "  answered HTTP 404 (the /challenge9/ tree of www.diag.uniroma1.it was offline). Each file",
        "  was taken byte for byte (`id_` mode) from the newest Internet Archive capture of its",
        "  official URL with status 200, or of the same path on the former host www.dis.uniroma1.it.",
        "  Captures differ in date (2016 to 2026); each passed the count and gzip checks.",
        "- The compressed originals are in `raw/`. They are not committed (about 20 MB); the hashes",
        "  above identify them. `dsp/dimacs.py` reads the `.gz` files directly and caches the parsed",
        "  base graph in `work/<region>.npz` (derived, not committed).",
        "- Graph interpretation used by `dsp/dimacs.py`: undirected and simple. Arcs are listed in",
        "  both directions in these files; an undirected edge {u, v} is kept for every pair with an",
        "  arc in either direction, self-loops are dropped, and for parallel or antiparallel arcs",
        "  the minimum weight is kept, separately for distance and travel time.",
        "",
    ]
    (OUT / "DATA_SOURCES.md").write_bytes("\n".join(lines).encode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download files that exist")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "manifest.json"
    old = {f["file"]: f for f in json.loads(man_path.read_text())["files"]} if man_path.exists() else {}

    st, body = get(PAGE)
    page = {"official_url": PAGE, "official_status": st, "checked_utc": now()}
    if st != 200:
        wb = wayback(PAGE)
        if wb:
            page.update(capture_timestamp=wb[0], capture_url=wb[1])
            st2, body = get(wb[1])
            if body[:2] == b"\x1f\x8b":
                body = gzip.decompress(body)
    text = body.decode("latin-1")
    page["licence_statement_found"] = " ".join(LICENCE.split()) in " ".join(text.split())
    if not page["licence_statement_found"]:
        print("WARNING: licence sentence not found verbatim on the page; check DATA_SOURCES.md", file=sys.stderr)

    files = []
    for r in REGIONS:
        for kind, tpl in KINDS.items():
            rel = tpl.format(r=r)
            name = rel.rsplit("/", 1)[1]
            path = RAW / name
            if path.exists() and name in old and not a.force:
                rec = old[name]
                if hashlib.md5(path.read_bytes()).hexdigest() != rec["md5"]:
                    raise SystemExit(f"{path}: MD5 differs from the manifest; use --force")
                print(f"{name}: kept ({rec['size_bytes']:,} bytes)")
            else:
                rec, data = fetch(BASE + rel)
                path.write_bytes(data)
                rec.update(region=r, kind=kind, file=name)
                print(f"{name}: {rec['size_bytes']:,} bytes via {rec['via']} md5 {rec['md5']}", flush=True)
            check(r, kind, path)
            files.append(rec)
    man = {"download_page": page, "licence_quoted": LICENCE, "files": files}
    man_path.write_bytes(json.dumps(man, indent=1).encode())
    write_sources(man)


if __name__ == "__main__":
    main()
