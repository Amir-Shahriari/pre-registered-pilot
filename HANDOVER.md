# Handover: demo-signal-pilot (state at 2026-12-09)

This file is for a new agent session taking over this repo. Read it first, then `README.md`,
then the latest report (`reports/amendment12_report.md`). Everything below is either in the repo
or pointed to by path.

## 1. What this project is

- **What it is:** a pre-registered PhD pilot behind **Paper 1** (target venue ICDM). The plan is
  to stop experimenting and write Paper 1 from January 2027.
- **Question:** do solver (A*) demonstrations replayed into a GraphSAGE GNN-DQN router supply
  - a **goal-reaching signal**, which goal-adjacent transitions alone can provide (arm **A3**), or
  - **route knowledge**, which needs full routes (arm **A4**)?

  And how does the answer change with graph diameter, graph family and encoder depth?
- **Repo:** `C:\Users\amirh\Desktop\demo-signal-pilot`. Private remote:
  `https://github.com/Amir-Shahriari/demo-signal-pilot.git`, branch `main`.
- **Vendored code:** the thesis code lives in `src/qwarm/`, `vendor/thesis_scripts/` and
  `tests_thesis/` (see `VENDORED.md`). The pilot's own code is in `dsp/`.

## 2. Working rules (follow exactly)

**The investigator's rules:**
- **Never push.** The investigator pushes themselves. As of `6368fb8` the repo is **32 commits
  ahead of `origin/main`**, all unpushed by design.
- **Wait when told to wait.** If the investigator says "don't start until I say", do nothing to
  the repo until they say so (for example "RESUME").
- **Pausing runs:** the investigator may ask to pause or resume a running experiment. Use
  `C:\Users\amirh\Desktop\run-tools\pause_run.ps1`, which suspends the `dsp.run units` process
  tree, and the same script with `-Resume`. Don't change CPU or hardware settings, and leave the
  game-mode watcher off.
- **Device:** experiments run on **CPU** with 31 workers. A GPU exists, but registered designs
  say `device: cpu`.
- **Amendment 7 (path-multiplicity intervention) is ON HOLD.** Don't register or run it unless
  the investigator says so.
- **Pasted advisor notes:** check any factual claims in them against the record before acting.
- **Framing:** in abstracts and headlines, keep wording confident (no p-values or undercutting
  caveats). Still flag any claim the results contradict.
- **Literature or novelty checks:** use `/novelty-check`. Every claim needs a URL or DOI and a
  read-status tag, and references must never be invented.

**The pre-registration protocol** (every amendment so far has followed it):
1. Write the amendment text in `prereg/amendments/<date>_<name>.md`: status, who decided and on
   what information, question, design, seeds rationale, implementation, registered readings or
   checks, decision rules, CPU estimate from measured rates, run order, and checks before
   registration.
2. Implement behind config switches. The default path must stay bit-for-bit unchanged: rerun one
   or two earlier registered units and compare rows, ignoring the timing fields. Add
   `tests/test_amendmentN.py`, and run the full suite with
   `.venv/Scripts/python.exe -m pytest tests tests_thesis -q`.
3. Commit the design and code. Build instance files **from a clean tree** (they record
   `git_dirty`), then commit them.
4. Register:
   - add the new files to `prereg/SHA256SUMS` (format `hash  path`, LF);
   - extend `prereg/accepted_prior.yaml`'s `c82d53b` entry, so that its `changed:` list equals
     exactly the set of files whose hash differs from that old registration (new files go in as
     `# added:` lines; changed files get a comment);
   - verify with `dsp.report.accepted_priors` (diff == changed);
   - commit **before any unit runs**.
5. Run blind: `.venv/Scripts/python.exe -m dsp.run units --config configs/<x>.yaml --workers 31`.
   The driver refuses a dirty tree, overrides and hash mismatches. It resumes safely, because
   writes are atomic and finished units are skipped.
6. Write `units.sha256` per results folder, listing every unit `.json` and weight `.pt`
   (`hash  results/<folder>/units/dX/<file>`). Verify the weight hashes against the unit
   records. Commit.
7. Run the registered analysis or summary **once**, from a clean tree, and commit its output
   unchanged. If anything went wrong, document it in the commit message; never rerun.
8. Write `reports/amendmentN_report.md` in the style of amendments 11 and 12 (commits, bottom
   line table, descriptive tables, surprises, what it decides). Add a README status row. Stop and
   report.

**Standing rule (2026-12-02):** every amendment that trains units sets `save.final_weights: true`,
so each unit's final `state_dict` is stored next to it and listed in the manifest.

## 3. Gotchas

- **Line endings:** write registered files with LF (`pathlib.write_bytes`). `write_text` on
  Windows gives CRLF, and then the hash differs from the git blob (`.gitattributes` sets
  `eol=lf`).
- **Changing SHA256SUMS:** any change makes old units fail `check_units` unless
  `accepted_prior.yaml` declares them.
- **Dirty-tree runs:** editing anything under `prereg/` while a script runs makes that run record
  `git_dirty=True`.
- **GPU check script:** `scripts/verify_gpu.py` overwrites the tracked
  `results/m0/gpu_check.json`. Restore it with git.
- **Python:** use `.venv/Scripts/python.exe`, not bare `python`, especially for heredocs.
- **Windows console:** it is cp1252. Printing "−" (U+2212) crashes. `dsp/baselines_summary.py`
  crashed this way *after* writing its outputs. A later fix should print with UTF-8; it changes
  no number.
- **Timing under pauses:** a pause inflates `train_s` for in-flight units. `iter_train_s` is
  cumulative, so the pause shows up as one large increment. See amendment 12's units commit
  `d8507d3` for the correction rule.
- **Latency test under load:** `tests_thesis/test_batch_infer.py::test_batch_infer_gpu2_1000q_under_100ms`
  is a wall-clock bound. It fails when the machine is loaded with training runs and passes when
  idle.
- **`proposal/`** (`main.tex`, `main.pdf`, `references.bib`) is untracked. Leave it alone unless
  asked. It makes `git status` non-empty, but the driver checks only tracked files.
- **Environment rebuild** (after the 2026-11-28 factory reset):
  `uv venv --python 3.11.15 .venv`, then
  `uv pip install --python .venv/Scripts/python.exe --index-strategy unsafe-best-match -r requirements-lock.txt`.

## 4. Status of every stage and amendment

The README status table is the authoritative list of commits. Headline results:

| Stage | Result |
|---|---|
| **Stage A** (F1 lattices, 1,560 units; analysis `2668272`; `reports/m3_report.md`) | A3 ≈ A4: a goal-reaching signal, not route knowledge, at every diameter, on lattices. |
| **Stage B priority 1** (F2 random geometric, F3 OSM roads of 60 Australian places; `reports/stage_b_p1_report.md`) | H1 (A3 ≈ A4) **fails to replicate** on F2 d32 and F3 d16/d32: full routes help on irregular graphs. d48 cells are at the floor. H3 does not replicate; H2 (cost) and H4 (persistence) do. |
| **Amendment 4** | Pre-seed cap of 200 for the F3 thesis-rate arm, a floor guard, and `accepted_prior.yaml`. |
| **Amendment 5** (size-matched; `reports/followup_a5_report.md`) | A structure gap at d32 (F2 0.128 against F1-S 0.018), and a size gap at d48. F3 at 200 iterations is "unresolved". |
| **Amendment 6** (route features; `reports/amendment6_report.md`) | Path multiplicity does not explain the gap. |
| **Amendment 7** | ON HOLD (see section 2). |
| **Amendment 8** (depth L = 2, 4, 8 on F2 and F1-S at d32, 120 seeds) | P1: depth widens the A4 − A3 gap (+0.027 per doubling, Holm p 0.002). P2: no evidence of a family difference. Agreed mechanism wording: "full routes compensate for structure a shallow encoder can't represent". The goal is not in the node features, only in the Q head. |
| **Amendment 9** (WL redundancy and curvature; `reports/amendment9_report.md`) | Ranking partly confirmed (2 of 9). |
| **Amendment 10** (embedding measures with saved weights; `reports/amendment10_report.md`) | P1 mixed (σ only at L8), P2 not confirmed, P3 confirmed: A3 and A4 representations differ more on F2 than on lattices. |
| **Amendment 11** (goal-marker node feature against a zero control; `reports/amendment11_report.md`) | H3: marking the goal removes the depth widening, but the flip comes from L = 2. Do **not** claim goal identifiability explains the widening. S1 is borderline. |
| **Amendment 12** (baselines pilot; `reports/amendment12_report.md`) | See section 5. |

## 5. Amendment 12 in detail (the most recent work)

**Brief from the investigator:** a small implementation and sanity pilot of two external
baselines, to decide only whether each enters Paper 1, and with which settings. Reach is
descriptive only.

**Files:**
- `prereg/amendments/2026-12-06_baselines_pilot.md` (the amendment);
- `..._notes.md` (method notes with verbatim quotes from Ball et al. ICML 2023, arXiv 2302.02948,
  and Uchendu et al. ICML 2023, arXiv 2204.02372; deviations D-R1–D-R8 and D-J1–D-J7);
- `dsp/baselines.py`, `dsp/baselines_summary.py`, `dsp/arms.py` (dispatch only);
- `configs/baselines_pilot_f{2,3}.yaml`, `scripts/baselines_instances.py`,
  `tests/test_amendment12.py` (22 tests).

**Arms:**
- **B1 RLPD-GE and B2 RLPD-FR:**
  - 50/50 symmetric sampling, a LayerNorm Q head, and 10 ensemble heads on a shared encoder with
    a random target subset of 1;
  - gradient steps × 1.5: ×2 cost 3.3× A4, and the paper's UTD of 20 is unaffordable;
  - one-step demonstrations and no margin loss.
- **B3 JSRL:** the A* guide rolls in for h steps; H1 is the guide's mean solve length; 10 stages;
  moving average over 5 evaluations; 5% tolerance; no demonstration pool.

**Cells and seeds:**
- F2 at d32: new seeds 180–189 (seeds 0–179 are all used by registered tests).
- F3 at d16: 10 new walk places as seed indices 200–209.
- **Paper 1 must not reuse these, or must say that it does.**

**Commits:** `f0d6338` design and code, `e2d20c0` instances, `19a3833` registration, `d8507d3`
units, `018ab84` summary (run once), `6368fb8` report.

**Results** (mean held-out reach, iterations 91–100):

| Cell | A3 | A4 | RLPD-GE | RLPD-FR | JSRL |
|---|---|---|---|---|---|
| F2 | 0.146 | 0.278 | 0.109 | 0.331 | 0.165 |
| F3 | 0.491 | 0.626 | 0.521 | 0.628 | 0.552 |

- **Pause-corrected cost against A4:** RLPD-GE 1.59×, RLPD-FR 1.85×, JSRL 0.93×. The registered
  figures, distorted by the pause, are 1.22, 1.31 and 0.97.
- **Decision:** all three baselines enter the Paper 1 plan.

**Open follow-ups noted in the report:**
- JSRL rarely reaches h = 0 (2 of 10 units in F2, 4 of 10 in F3). The likely cause is the noisy
  score from one evaluation episode per iteration. Report the final h, and consider a variant
  with more evaluation episodes.
- RLPD-GE on F2 sits at the floor.
- The F3 pilot places are easier than stage B's.

## 6. What is open or next

1. The investigator pushes the 32 local commits. Don't push.
2. The next step is the investigator's decision: Paper 1 design or registration (with baselines
   B1–B3 and fresh seeds), Amendment 7 (on hold), or writing.
3. Optional small fix: make `dsp/baselines_summary.py` print with UTF-8. It is registered code,
   so change it only with an amendment or with the investigator's approval.
4. **Novelty:** the depth novelty is Part 2 of the novelty run
   "demo-goal-signal-vs-route-knowledge" (report
   `C:\Users\amirh\Desktop\reports\demo-goal-signal-vs-route-knowledge.md`). Refresh it before
   submission.
5. **The proposal pitch** lives at `C:\Users\amirh\Desktop\PhD_Research\01_proposal\proposal_pitch.md`
   (not under git). It was updated to the stage B and follow-up results on 2026-11-27, with
   wording the supervisor accepted. Later results (amendments 8–12) are not yet in it.

## 7. Useful commands

```
cd C:\Users\amirh\Desktop\demo-signal-pilot
.venv/Scripts/python.exe -m pytest tests -q                       # pilot tests (~254)
.venv/Scripts/python.exe -m pytest tests tests_thesis -q          # full suite (~7 min)
.venv/Scripts/python.exe -m dsp.run units --config configs/<x>.yaml --workers 31
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\amirh\Desktop\run-tools\pause_run.ps1 [-Resume]
git log --oneline -15
```

## 8. Agent memory

Claude's notes for this project are in
`C:\Users\amirh\.claude\projects\C--Users-amirh-Desktop\memory\demo-signal-pilot.md`. The index
is `MEMORY.md` in the same folder. A new Claude Code session started from `C:\Users\amirh\Desktop`
loads that index automatically. An agent other than Claude Code should read this handover and
that file.
