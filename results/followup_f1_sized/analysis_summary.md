# Amendment 5, F1-S: lattices at F2's node counts (registered analysis)

Analysed 2026-11-27T00:42:50Z at commit 823ae19f0b643e285f4db68077854ab37005d4d0; 720 units. Primary metric: held-out reach per seed averaged over iterations 91-100. Gap = A4 - A3.

## Primary reading (a): structure, F1-S against F2 at the same node count and diameter

| D | F1-S A3 / A4 | F2 A3 / A4 | gap F1-S | gap F2 | gap F2 - gap F1-S [95% CI] | p (Holm) | reading |
|---|---|---|---|---|---|---|---|
| 16 | 0.728 / 0.732 | 0.606 / 0.642 | 0.004 | 0.035 | 0.031 [-0.011, 0.073] | 0.1422 | no structure difference detected |
| 32 | 0.566 / 0.584 | 0.181 / 0.309 | 0.018 | 0.128 | 0.109 [0.056, 0.162] | 0.0002 | structure: larger gap on F2 |
| 48 | 0.397 / 0.454 | 0.013 / 0.098 | 0.057 | 0.085 | 0.028 [-0.011, 0.067] | n/a | uninformative (floor) |

## Primary reading (b): size, lattices of 625 against 1,225 nodes at d = 48

| cell | A3 / A4 | gap [95% CI] |
|---|---|---|
| F1, 625 nodes (stage A) | 0.466 / 0.474 | 0.008 [-0.019, 0.035] |
| F1-S, 1,225 nodes | 0.397 / 0.454 | 0.057 [0.024, 0.091] |

Gap difference (1,225 - 625): 0.049 [0.006, 0.092], p = 0.0246. **Reading: size: larger gap at 1,225 nodes.**

## Confirmatory tests on F1-S

| D | A3 | A4 | A3 - A4 [95% CI] | p_TOST (Holm) | equivalent | reading (floor guard) |
|---|---|---|---|---|---|---|
| 16 | 0.728 | 0.732 | -0.004 [-0.030, 0.021] | <0.0001 | yes | goal-reaching signal (equivalent) |
| 32 | 0.566 | 0.584 | -0.018 [-0.054, 0.017] | <0.0001 | yes | goal-reaching signal (equivalent) |
| 48 | 0.397 | 0.454 | -0.057 [-0.091, -0.024] | 0.0069 | yes | goal-reaching signal (equivalent) |

| D | H2 ratio A4 / A3 [95% CI] | p (Holm) | H3 A3 - A5 [95% CI] | p (Holm) |
|---|---|---|---|---|
| 16 | 0.936 [0.910, 0.963] | <0.0001 | 0.013 [-0.018, 0.044] | 0.3937 |
| 32 | 0.917 [0.896, 0.938] | <0.0001 | 0.037 [0.000, 0.074] | 0.0971 |
| 48 | 0.943 [0.915, 0.972] | 0.0003 | 0.044 [0.005, 0.083] | 0.0799 |

## Registered secondary: reach levels (Welch)

- d = 48, A3_goal_adjacent: F1-S (1,225) - F1 (625) = -0.069 [-0.113, -0.026]
- d = 48, A4_full_route: F1-S (1,225) - F1 (625) = -0.020 [-0.061, 0.021]
- d = 16, A4: F1-S - F2 = 0.090 [0.043, 0.137]
- d = 32, A4: F1-S - F2 = 0.275 [0.233, 0.318]
- d = 48, A4: F1-S - F2 = 0.356 [0.321, 0.391]

## Descriptive (no reading)

- d = 16: gap F1-S - gap F1 (stage A; shortcut counts differ) = 0.052 [0.016, 0.088]
- d = 32: gap F1-S - gap F1 (stage A; shortcut counts differ) = 0.002 [-0.049, 0.054]
- d = 16: gap F3 - gap F1-S = 0.075 [0.028, 0.121]
- d = 32: gap F3 - gap F1-S = 0.086 [0.038, 0.134]
- d = 48: gap F3 - gap F1-S = -0.007 [-0.046, 0.031]

## Post hoc: priority 1 H1 cells under the floor guard (registered verdicts unchanged)

| cell | A3 / A4 | A3 - A4 95% CI | registered reading | with floor guard |
|---|---|---|---|---|
| F2@16 | 0.606 / 0.642 | [-0.069, -0.002] | goal-reaching signal (equivalent) | goal-reaching signal (equivalent) |
| F2@32 | 0.181 / 0.309 | [-0.168, -0.088] | route knowledge needed (A3 below A4) | route knowledge needed (A3 below A4) |
| F2@48 | 0.013 / 0.098 | [-0.105, -0.066] | route knowledge needed (A3 below A4) | uninformative (both arms below 0.10) |
| F3@16 | 0.472 / 0.551 | [-0.119, -0.040] | route knowledge needed (A3 below A4) | route knowledge needed (A3 below A4) |
| F3@32 | 0.050 / 0.155 | [-0.137, -0.072] | route knowledge needed (A3 below A4) | route knowledge needed (A3 below A4) |
| F3@48 | 0.001 / 0.051 | [-0.070, -0.030] | goal-reaching signal (equivalent) | uninformative (both arms below 0.10) |
