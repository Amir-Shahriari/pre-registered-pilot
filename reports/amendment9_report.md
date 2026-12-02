# Amendment 9 report: WL structural redundancy and curvature (descriptive, no training)

**Commits:**
- design and code: `b0f0487`;
- features: `b3b0f8b` (820 instances, computed from a clean tree);
- registration: `39ee012` (SHA256SUMS: 130 files);
- analysis, run once: `8badaef`.

All numbers come from `results/wl_features/analysis.json` and `analysis_summary.md`.

## Bottom line

1. **The pre-registered ranking is only partly confirmed: 2 of 9 (L, D) combinations.**
   - Lattices are far more WL-redundant than random geometric graphs at almost every setting.
   - **Road networks are not the least redundant.** At L = 2 and L = 4 they sit between lattices
     and random geometric graphs. Roads drop below random geometric graphs only at L = 8, where the
     full ranking holds at D = 32 and 48.
2. **Neither WL redundancy nor curvature explains the gap within cells.**
   - The fixed-effects within-cell R² is 0.028, and every within-cell mean Spearman CI includes 0.
3. **Across cells, the expected direction holds for only one feature.**
   - `bfc_p10` (the curvature of the most negatively curved edges) is negatively related to the
     gap: cell-mean Spearman −0.273 [−0.336, −0.123].
   - rho_8 goes the **wrong** way: +0.228 [0.074, 0.326].
4. **Consequence for Paper 2.** As operationalised here (topology plus goal marker), WL redundancy
   is not the quantity that orders the gap across families. Random geometric graphs have the
   lowest redundancy and a large gap; roads have high short-range redundancy and a large gap.
   Section 4 gives the implications.

## 1. Pre-registered prediction (rho_L: F1 > F2 > F3)

Family means; differences with bootstrap 95% CIs (10,000 resamples within family and D); Cliff's δ.

| L, D | F1 / F2 / F3 | F1 − F2 [95% CI], δ | F2 − F3 [95% CI], δ | holds |
|---|---|---|---|---|
| 2, 16 | 0.921 / 0.153 / 0.772 | 0.768 [0.758, 0.778], 1.00 | −0.618 [−0.634, −0.602], −1.00 | no |
| 2, 32 | 0.970 / 0.204 / 0.914 | 0.766 [0.759, 0.772], 1.00 | −0.710 [−0.719, −0.702], −1.00 | no |
| 2, 48 | 0.984 / 0.274 / 0.954 | 0.710 [0.703, 0.717], 1.00 | −0.680 [−0.688, −0.673], −1.00 | no |
| 4, 16 | 0.091 / 0.105 / 0.179 | −0.014 [−0.029, 0.002], −0.25 | −0.074 [−0.105, −0.043], −0.41 | no |
| 4, 32 | 0.821 / 0.099 / 0.312 | 0.722 [0.709, 0.734], 1.00 | −0.213 [−0.242, −0.184], −0.99 | no |
| 4, 48 | 0.962 / 0.097 / 0.396 | 0.865 [0.862, 0.868], 1.00 | −0.300 [−0.327, −0.271], −1.00 | no |
| 8, 16 | 0.000 / 0.105 / 0.063 | −0.105 [−0.112, −0.098], −1.00 | 0.042 [0.028, 0.055], 0.57 | no |
| 8, 32 | 0.166 / 0.099 / 0.056 | 0.067 [0.045, 0.089], 0.61 | 0.043 [0.035, 0.051], 0.81 | yes |
| 8, 48 | 0.888 / 0.097 / 0.050 | 0.791 [0.789, 0.794], 1.00 | 0.046 [0.041, 0.052], 0.96 | yes |

**Lattices against random geometric graphs** (F1 > F2): this holds in 7 of 9 combinations. It fails
at D = 16 for L = 4 (n.s.) and L = 8 (reversed).
- **Why it fails at D = 16:** the D = 16 lattice instances are 625-node grids with chords. Eight
  rounds from the goal marker separate nearly every node (rho_8 = 0.000).
- **Size-matched lattices** (F1-S, secondary): F1-S − F2 is positive in 8 of 9 combinations. The
  exception is L = 8 at D = 16: −0.102 [−0.110, −0.095].

**Roads against random geometric graphs** (F2 > F3): this fails at L = 2 and 4 in every D, with a
large reversal (δ ≈ −1).
- **Why roads look redundant at short range:** they have mean degree about 2.6 and long chains of
  degree-2 nodes. Two to four rounds of refinement cannot tell those nodes apart.
- **Why random geometric graphs do not:** their mean degree is about 5.8, with heterogeneous
  degrees, so they refine almost completely within two rounds (rho_2 0.15–0.27).
- **At L = 8,** roads' chains are resolved and they fall below random geometric graphs.

## 2. Features against the per-seed gap A4 − A3 (exploratory)

These are the main rows (floor cells F2@48, F3@48 and F3T@48 excluded), with no multiplicity
correction. The expected sign was negative for every feature.

| Feature | Pooled Spearman | Mean within cell | Cell means, Spearman | FE coef per SD |
|---|---|---|---|---|
| wl_rho_2 | 0.009 [−0.061, 0.078] | −0.041 [−0.124, 0.041] | −0.105 [−0.252, 0.070] | 0.056 [−0.088, 0.216] |
| wl_rho_4 | 0.086 [0.017, 0.153] | −0.023 [−0.110, 0.066] | 0.098 [−0.021, 0.259] | −0.031 [−0.109, 0.045] |
| wl_rho_8 | 0.154 [0.087, 0.220] | 0.027 [−0.064, 0.116] | 0.228 [0.074, 0.326] | 0.016 [−0.040, 0.074] |
| bfc_mean | 0.116 [0.049, 0.181] | 0.028 [−0.055, 0.111] | 0.119 [−0.042, 0.203] | 0.041 [−0.053, 0.127] |
| bfc_min | 0.174 [0.111, 0.237] | 0.058 [−0.025, 0.136] | 0.329 [0.249, 0.538] | 0.056 [−0.027, 0.140] |
| bfc_p10 | −0.049 [−0.116, 0.018] | −0.051 [−0.143, 0.045] | −0.273 [−0.336, −0.123] | −0.041 [−0.128, 0.053] |

- **Within-cell R²:** 0.028, the same as amendment 5's features (0.031).
- **Leave one family out:** MAE of cell means is F1 0.191, F2 0.037, F3 0.127. Amendment 5's were
  0.095, 0.073 and 0.210, so these features do worse on F1 and better on F2 and F3.
- **With the floor cells included,** the cell-level picture is similar: rho_8 +0.309 [0.102,
  0.391]; bfc_p10 −0.204 [−0.334, −0.050]; rho_2 −0.171 [−0.321, −0.029].
- **Caveats:**
  - Only 12 cells.
  - Cells are confounded with family, size and D.
  - The cell-level CIs resample instances within cells, not cells.

## 3. What rho_L does and does not measure (from the amendment, section 1)

- **The agent's encoder sees coordinates,** the active flag and the penalty for every node, so in
  principle it can distinguish all nodes. The goal enters only the Q head.
- **What rho_L describes:** the topology with the goal marked. It does not describe what the trained
  encoder actually fails to distinguish.
- **Why the null result is informative:** the topological equivalence that H1 appeals to does not
  order the families the way their gaps are ordered.

## 4. Implications for the proposal (for the investigator; nothing has been edited)

- **The sentence the proposal hoped to add** ("the theory's key quantity already lines up with the
  results") is **not supported**. Do not add it.
- **What is supported, descriptively:** the gap is larger in families whose most negatively curved
  edges are more negative. That is the cell-level `bfc_p10` result: bottleneck-like structure, the
  over-squashing reading. But it is exploratory, it rests on 12 confounded cells, and nothing
  supports it within cells.
- **Options for H1 in Paper 2, for the investigator to choose:**
  - define redundancy with the agent's actual inputs, for example WL with coordinate-derived colours
    or the goal-relative features of the Q head;
  - or reframe H1 around the measured action gap and goal identifiability (H3), not topology alone;
  - or keep H1 as a prediction to test, reporting this result as the baseline it must beat.

## 5. Provenance

- Stack and instance-file hashes: `results/wl_features/features.json` meta.
- The analysis records the registration it ran under (`registered`, `sha256sums_sha256`).
- Tests: `tests/test_amendment9.py`, 12 passed; full suite 361 passed (known GPU timing test
  deselected).
