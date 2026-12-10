# DIMACS data sources

Paper 1 public benchmark: the New York City (NY) and San Francisco Bay Area (BAY) road
networks of the 9th DIMACS Implementation Challenge on shortest paths
(Demetrescu, Goldberg and Johnson, eds.). Fetched by `scripts/dimacs_fetch.py`;
`manifest.json` holds the same records in machine form.

## Download page

- **Official page:** http://www.diag.uniroma1.it/challenge9/download.shtml (answered HTTP 404 on 2026-12-09T15:34:53Z).
- **Archived capture read instead:** https://web.archive.org/web/20261008070953id_/http://www.diag.uniroma1.it//challenge9/download.shtml (Internet Archive, capture 20261008070953).
- **Licence / terms of use, as stated on the page (quoted):**
  > Unless otherwise stated, the files available at this page contain data/software in the public domain and can be freely downloaded.

  No other licence or terms are stated for the road-network files on the page.
- **Data caveat stated on the page (quoted):**
  > Known issues : the data has numerous errors, in particular gaps in major highways and bridges. This may result in routes that are very different from real-life ones. One should take this into consideration when experimenting with the data.
- **File format** (http://www.diag.uniroma1.it/challenge9/format.shtml): `.gr` has a
  problem line `p sp n m` and arc lines `a U V W` (tail, head, integer weight); "Graphs
  can be interpreted as directed or undirected, depending on the problem being studied"
  and "can have parallel arcs and self-loops". `.co` has `p aux sp co n` and lines
  `v id x y` (longitude and latitude times 10^6). The distance and travel-time graphs share
  one coordinate file.

## Files

| Region | File | Official URL | Fetched from | Downloaded (UTC) | Bytes | MD5 | SHA-256 |
|---|---|---|---|---|---|---|---|
| NY | `USA-road-d.NY.gr.gz` | http://www.diag.uniroma1.it/challenge9/data/USA-road-d/USA-road-d.NY.gr.gz | [IA 20260505164342](https://web.archive.org/web/20260505164342id_/https://www.diag.uniroma1.it/challenge9/data/USA-road-d/USA-road-d.NY.gr.gz) | 2026-12-09T14:52:17Z | 3,667,907 | `66f4bfb48892ab46ca8e213e4034f35f` | `7b2446c7ffe6179efbc42af6812448e8cb782f12968ca2bb1d50d979343056d4` |
| NY | `USA-road-t.NY.gr.gz` | http://www.diag.uniroma1.it/challenge9/data/USA-road-t/USA-road-t.NY.gr.gz | [IA 20240123141344](https://web.archive.org/web/20240123141344id_/http://www.diag.uniroma1.it/challenge9/data/USA-road-t/USA-road-t.NY.gr.gz) | 2026-12-09T14:52:31Z | 3,767,743 | `5125b94e861c1bf72b4e54a12f24cf9a` | `de902573142dbf12c42b065d9a6a679e4794372eb91d2748ee78089720377156` |
| NY | `USA-road-d.NY.co.gz` | http://www.diag.uniroma1.it/challenge9/data/USA-road-d/USA-road-d.NY.co.gz | [IA 20161221090215](https://web.archive.org/web/20161221090215id_/http://www.dis.uniroma1.it/challenge9/data/USA-road-d/USA-road-d.NY.co.gz) | 2026-12-09T14:53:04Z | 2,058,598 | `9998f4496c3ac797717e0384e737c14f` | `02547a628742164e02bd73f59e33a65d23dfac8fc54c09275c8b9169c38eafdf` |
| BAY | `USA-road-d.BAY.gr.gz` | http://www.diag.uniroma1.it/challenge9/data/USA-road-d/USA-road-d.BAY.gr.gz | [IA 20240122163700](https://web.archive.org/web/20240122163700id_/http://www.diag.uniroma1.it/challenge9/data/USA-road-d/USA-road-d.BAY.gr.gz) | 2026-12-09T14:53:16Z | 4,130,672 | `0d23edd1bd36f258b3168edb44b1981c` | `630c4a96869b3ecdd631ceb0f63923fb954ee4c7c26d983863612e2c4442462e` |
| BAY | `USA-road-t.BAY.gr.gz` | http://www.diag.uniroma1.it/challenge9/data/USA-road-t/USA-road-t.BAY.gr.gz | [IA 20240122164126](https://web.archive.org/web/20240122164126id_/http://www.diag.uniroma1.it/challenge9/data/USA-road-t/USA-road-t.BAY.gr.gz) | 2026-12-09T14:53:28Z | 4,237,427 | `a5cb8ba5b4bd896d1ebb7646a75e703c` | `85d597078d13907e60ff826d8c7fe0b18ca4c690d003751e27e30ee4011091c3` |
| BAY | `USA-road-d.BAY.co.gz` | http://www.diag.uniroma1.it/challenge9/data/USA-road-d/USA-road-d.BAY.co.gz | [IA 20161221081605](https://web.archive.org/web/20161221081605id_/http://www.dis.uniroma1.it/challenge9/data/USA-road-d/USA-road-d.BAY.co.gz) | 2026-12-09T14:54:09Z | 2,581,007 | `7c43195d90052055a453014164593bae` | `67330855e3082dae03609f5b3012fe13ad2d982139d79c3040e77dad55ffd338` |

Every file was checked: gzip stream complete, and the problem line's node and arc counts
equal the download page's table (NY 264,346 nodes, 733,846 arcs; BAY 321,270 and 800,172).

## Notes

- **Why the Internet Archive:** when fetched, the official page and every official file URL
  answered HTTP 404 (the /challenge9/ tree of www.diag.uniroma1.it was offline). Each file
  was taken byte for byte (`id_` mode) from the newest Internet Archive capture of its
  official URL with status 200, or of the same path on the former host www.dis.uniroma1.it.
  Captures differ in date (2016 to 2026); each passed the count and gzip checks.
- The compressed originals are in `raw/`. They are not committed (about 20 MB); the hashes
  above identify them. `dsp/dimacs.py` reads the `.gz` files directly and caches the parsed
  base graph in `work/<region>.npz` (derived, not committed).
- Graph interpretation used by `dsp/dimacs.py`: undirected and simple. Arcs are listed in
  both directions in these files; an undirected edge {u, v} is kept for every pair with an
  arc in either direction, self-loops are dropped, and for parallel or antiparallel arcs
  the minimum weight is kept, separately for distance and travel time.
