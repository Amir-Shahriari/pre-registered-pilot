# Amendment 14 report: Paper 1 exploratory analyses (E1 to E7)

**Commits:**
- instances: `54a63b2`;
- registration: `6ca6bc4`;
- units: `77d2ab9` (2,400 training units with weights, 240 transfer records, the cost benchmark,
  manifests and run logs);
- registered analysis, run once: `5f170d5` (run at `77d2ab9`; exit 1 after its results were written,
  see deviation 1);
- text summary, written afterwards from the stored results: this report's commit,
  `scripts/a14_summary.py` → `results/paper1_a14_posthoc/analysis_summary.md`.

All numbers come from `results/paper1_a14/analysis.json`. **Everything here is exploratory and
uncorrected**: no test in this report is confirmatory. Δ = A4 − A3 (full route minus goal-entering).
Reach is held-out reach over the last 10 iterations.

## Bottom line

| Item | Question | Answer |
|---|---|---|
| **E1 matched depth** | Does Δ still widen with depth at a fixed parameter count? | Yes: +0.045 per doubling [+0.029, +0.061]; at full width it was +0.027 [+0.011, +0.044]. |
| **E2 GIN** | Does the family ordering hold with a second encoder? | Yes: about zero on lattices, positive on random geometric graphs and roads. |
| **E3 baselines** | Does Δ appear under RLPD-style replay? | Yes, in all four cells. |
| **E4 share** | Does Δ keep its sign at shares 0.1 and 0.5? | Yes, in all four cells. |
| **E5 transfer** | Do agents reach goals on unseen graphs? | **No.** Reach is below 0.01 for both arms, so Δ under transfer is uninformative. |
| **E6 DIMACS structure** | Is Δ smaller on grid-like road balls? | Weakly at D = 16; less clear at D = 32, and absent for the Bay Area at D = 32. |
| **E7 cost** | What do the arms cost? | Full routes store 19 to 41 times more transitions and train 2 to 36% longer (registered default cells, median). Dijkstra is faster per query than the agent in every timed cell. |

## E1 Matched depth (F2, d = 32, 120 seeds)

| L | Width | A3 | A4 | Δ | 95% CI |
|---|---|---|---|---|---|
| 2 | 64 | 0.183 | 0.299 | +0.116 | [+0.089, +0.143] |
| 4 | 48 | 0.182 | 0.335 | +0.153 | [+0.126, +0.180] |
| 8 | 35 | 0.106 | 0.312 | +0.206 | [+0.180, +0.232] |

The L = 2 row is amendment 8's registered units. From L = 4 to L = 8 the goal-entering arm falls from
0.182 to 0.106, while the full-route arm stays near 0.3. So the widening is not a side effect of deeper
encoders having more parameters.

## E2 GIN encoder (width 59, 60 seeds or places per cell)

| Cell | A3 | A4 | Δ (GIN) | 95% CI | Reading | Δ (GraphSAGE, registered) |
|---|---|---|---|---|---|---|
| F1 d = 32 | 0.582 | 0.568 | −0.014 | [−0.043, +0.016] | equivalent | +0.016 [−0.022, +0.054] |
| F2 d = 32 | 0.218 | 0.426 | +0.208 | [+0.163, +0.253] | difference | +0.128 [+0.088, +0.168] |
| F3 d = 16 | 0.474 | 0.615 | +0.141 | [+0.095, +0.188] | difference | +0.079 [+0.040, +0.119] |
| F3 d = 32 | 0.054 | 0.255 | +0.201 | [+0.158, +0.244] | difference | +0.104 [+0.072, +0.137] |

Δ is larger under GIN than under GraphSAGE in all three irregular cells. The two encoders were run under
different registrations and mostly on different seeds, so this difference is not a paired test.

## E3 External baselines (60 seeds or places per cell)

| Cell | A3 (stage B) | A4 (stage B) | HER | JSRL | RLPD-GE | RLPD-FR | Δ under RLPD | 95% CI | Reading |
|---|---|---|---|---|---|---|---|---|---|
| F2 d = 16 | 0.606 | 0.642 | 0.669 | 0.647 | 0.635 | 0.703 | +0.068 | [+0.020, +0.116] | difference |
| F2 d = 32 | 0.181 | 0.309 | 0.073 | 0.194 | 0.174 | 0.328 | +0.153 | [+0.116, +0.191] | difference |
| F3 d = 16 | 0.472 | 0.551 | 0.419 | 0.514 | 0.471 | 0.547 | +0.075 | [+0.027, +0.124] | difference |
| F3 d = 32 | 0.050 | 0.155 | 0.031 | 0.108 | 0.043 | 0.215 | +0.172 | [+0.139, +0.205] | difference |

- Stage B's A3 and A4 come from an earlier registration, so comparisons with them are across
  registrations (Welch, in `analysis.json`).
- RLPD-style full routes beat stage B's A4 on F2 d = 16 (+0.061 [+0.010, +0.113]) and F3 d = 32
  (+0.060 [+0.005, +0.115]). They take about 2.6 to 3.1 times A4's median training time.
- HER matches demonstration replay on F2 at d = 16, and falls below 0.10 at d = 32 on both families.
- JSRL handed over fully to the learner (h = 0) in only 22 to 52% of runs, as amendment 12 warned.

## E4 Demonstration share

| Cell | Share | A3 | A4 | Δ | 95% CI | Reading |
|---|---|---|---|---|---|---|
| F2 d = 32 | 0.1 | 0.149 | 0.276 | +0.127 | [+0.085, +0.168] | difference |
| F2 d = 32 | 0.3 (stage B) | 0.181 | 0.309 | +0.128 | [+0.088, +0.168] | – |
| F2 d = 32 | 0.5 | 0.133 | 0.329 | +0.196 | [+0.148, +0.244] | difference |
| F3 d = 16 | 0.1 | 0.471 | 0.546 | +0.076 | [+0.031, +0.120] | difference |
| F3 d = 16 | 0.3 (stage B) | 0.472 | 0.551 | +0.079 | [+0.040, +0.119] | – |
| F3 d = 16 | 0.5 | 0.475 | 0.535 | +0.060 | [+0.023, +0.097] | small difference within the margin |

## E5 Zero-shot transfer (60 agents per arm and family, 60 unseen graphs each)

| Family (d = 32) | A3 transfer | A4 transfer | Δ transfer | Reading | A3 in-instance | A4 in-instance | Δ in-instance |
|---|---|---|---|---|---|---|---|
| F3 | 0.0027 | 0.0048 | +0.0021 | uninformative (floor) | 0.048 | 0.181 | +0.133 |
| F2 | 0.0058 | 0.0061 | +0.0003 | uninformative (floor) | 0.168 | 0.290 | +0.121 |

Trained agents reach the goal on unseen graphs in about 0.3 to 0.6% of queries. The F3 difference has a
CI above zero, but both arms are far below the 0.10 floor, so the registered reading is uninformative.
**These agents learn to route on the graph they were trained on. They do not transfer to new graphs.**
No random-policy reference was registered, so it is not known whether 0.3 to 0.6% is above chance.

## E6 DIMACS advantage against grid-likeness (480 balls, one seed each)

| Cell | n | ρ(Δ, deg4 share) | ρ(Δ, right-angle share) |
|---|---|---|---|
| NY16 | 120 | −0.27 [−0.43, −0.10] | −0.26 [−0.42, −0.09] |
| NY32 | 120 | −0.24 [−0.41, −0.06] | −0.15 [−0.32, +0.04] |
| BAY16 | 120 | −0.15 [−0.33, +0.03] | −0.19 [−0.36, −0.01] |
| BAY32 | 120 | −0.07 [−0.26, +0.11] | −0.07 [−0.26, +0.13] |
| pooled d16 | 240 | −0.21 [−0.34, −0.09] | −0.23 [−0.35, −0.10] |
| pooled d32 | 240 | −0.16 [−0.28, −0.03] | −0.11 [−0.23, +0.02] |

This was planned on 2026-12-09, before amendment 13 ran. All correlations are negative, the direction
expected if grid-like graphs need full routes less, but all are weak. Pooled intervals exclude zero for
both measures at d = 16 and for the degree-4 share only at d = 32.

## E7 Cost

**Time per query** (single thread, idle machine, median; the agent's time is averaged over 40 queries
that share one encoding pass, and includes queries that failed):

| Cell | Median nodes | Dijkstra (ms) | A* (ms) | Trained A4 agent (ms) |
|---|---|---|---|---|
| F1 d = 32 | 625 | 0.56 | 1.13 | – |
| F2 d = 16 | 146 | 0.16 | 0.34 | – |
| F2 d = 32 | 540 | 0.56 | 1.16 | 0.71 |
| F3 d = 16 | 108 | 0.06 | 0.13 | – |
| F3 d = 24 | 228 | 0.13 | 0.28 | 0.40 |
| F3 d = 32 | 462 | 0.26 | 0.54 | 0.69 |
| NY d = 16 | 126 | 0.07 | 0.15 | 0.40 |
| NY d = 32 | 519 | 0.34 | 0.72 | 0.59 |
| BAY d = 16 | 116 | 0.05 | 0.12 | 0.37 |
| BAY d = 32 | 486 | 0.25 | 0.54 | 0.54 |

**Arms at the default setting:**

| Registered default cell | Arm | Stored transitions | Training (min, median) | Route cost / optimal (median) | Reach |
|---|---|---|---|---|---|
| stage_a_F1_d32 | A3 | 91 | 22.1 | 1.87 | 0.516 |
| stage_a_F1_d32 | A4 | 3,291 | 22.6 | 1.72 | 0.532 |
| stage_b_F2_d16 | A3 | 70 | 16.5 | 2.07 | 0.606 |
| stage_b_F2_d16 | A4 | 1,400 | 17.0 | 1.78 | 0.642 |
| stage_b_F2_d32 | A3 | 64 | 20.3 | 2.44 | 0.181 |
| stage_b_F2_d32 | A4 | 2,658 | 22.2 | 2.14 | 0.309 |
| stage_b_F3_d16 | A3 | 69 | 12.1 | 1.21 | 0.472 |
| stage_b_F3_d16 | A4 | 1,292 | 13.2 | 1.16 | 0.551 |
| stage_b_F3_d32 | A3 | 62 | 12.8 | 1.52 | 0.050 |
| stage_b_F3_d32 | A4 | 2,390 | 16.6 | 1.63 | 0.155 |

- Dijkstra answers a query faster than the trained agent in all seven cells where both were timed. The
  agent is faster than A* in only two of them (F2 d = 32 and NY d = 32).
- When an agent does reach the goal, the median cost of its route is 1.1 to 2.7 times the optimum, depending on arm and cell.
- Training times from different registrations were measured under different machine loads, so compare
  them only roughly.
- The stored `astar_calls` is 0 for JSRL because the field counts demonstration routes. JSRL does call
  A*, as its guide, and those calls were not counted.

## Surprises

1. **Zero-shot transfer fails almost completely (E5).** Paper 1 must not suggest that these agents
   generalise to unseen graphs. The supported statement is about new start nodes and new perturbations of
   the training graph, with the same goal.
2. **The depth effect is stronger with matched parameters, not weaker (E1).**
3. **The agents have no speed advantage over Dijkstra at these sizes (E7).** The paper's case rests on
   what demonstrations teach, not on replacing solvers here.

## Deviations and run notes

1. **The registered analysis crashed after saving its results.** `analysis.json` and both figures were
   written. The function that formats the text summary then failed with `KeyError: 'ci'`, because
   amendment 8's stored slope calls that field `ci95`. The analysis was not rerun and the registered code
   was not changed. `scripts/a14_summary.py` ran the registered formatter on the stored file afterwards.
2. **One interruption.** The console window was closed on 2026-12-22 at 20:44, with `paper1_narrow_L4` at
   221 of 240. The run resumed on 2026-12-23 at 01:23 at the same commit and settings. Finished units were
   skipped, and units cut off partway were rerun from scratch with the same seeds.
3. **Checks.** All 2,400 units and 240 transfer records ran at `6ca6bc4` in experiment mode from a clean
   tree, and every weight file matches the hash in its unit. After the analysis, all 14 Δ values from new
   units (E1 to E4) were recomputed from the raw units with separate code and match.
4. **Time.** Training took 1,040 unit-hours. Amendment 14 ran for about 35 hours on 31 workers, from
   2026-12-22 12:59 to 2026-12-24 04:45, excluding the interruption. No outcome was read before the units
   were committed.

## What this decides, and what it does not

- **Supports, as exploratory evidence:** the full-route advantage survives a matched parameter count, a
  second encoder, RLPD-style replay and demonstration shares from 0.1 to 0.5.
- **Limits:** no transfer to unseen graphs, no speed advantage over Dijkstra, and only a weak link to
  grid-likeness within DIMACS.
- **Does not decide:** anything confirmatory. Paper 1's confirmatory results are amendment 13's.
