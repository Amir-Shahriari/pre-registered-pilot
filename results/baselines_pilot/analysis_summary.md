# Amendment 12: baselines implementation pilot, registered summary

Descriptive only; no hypothesis tests. Primary reach = held-out reach, mean over iterations 91-100.

| cell | arm | units | mean reach [95% bootstrap] | − A4 | − A3 | train s/unit | cost × A4 |
|---|---|---|---|---|---|---|---|
| F2 | A3 goal-entering (reference) | 10 | 0.146 [0.055, 0.258] | -0.132 | +0.000 | 1365 | 0.93 |
| F2 | A4 full route (reference) | 10 | 0.278 [0.206, 0.367] | +0.000 | +0.132 | 1468 | 1.00 |
| F2 | RLPD-GE | 10 | 0.109 [0.054, 0.164] | -0.169 | -0.037 | 2350 | 1.60 |
| F2 | RLPD-FR | 10 | 0.331 [0.250, 0.422] | +0.053 | +0.185 | 2707 | 1.84 |
| F2 | JSRL | 10 | 0.165 [0.090, 0.252] | -0.113 | +0.019 | 1369 | 0.93 |
| F3 | A3 goal-entering (reference) | 10 | 0.491 [0.362, 0.603] | -0.135 | +0.000 | 5353 | 0.98 |
| F3 | A4 full route (reference) | 10 | 0.626 [0.520, 0.733] | +0.000 | +0.135 | 5456 | 1.00 |
| F3 | RLPD-GE | 10 | 0.521 [0.362, 0.664] | -0.105 | +0.030 | 6083 | 1.11 |
| F3 | RLPD-FR | 10 | 0.628 [0.516, 0.725] | +0.002 | +0.137 | 6381 | 1.17 |
| F3 | JSRL | 10 | 0.552 [0.459, 0.641] | -0.075 | +0.060 | 5366 | 0.98 |

| baseline | (a) completes | (b) reach > 0.10 in a cell | (c) cost × A4 (pooled) | (d) not degenerate | decision |
|---|---|---|---|---|---|
| RLPD-GE | True | True | 1.22 | True | enters Paper 1 |
| RLPD-FR | True | True | 1.31 | True | enters Paper 1 |
| JSRL | True | True | 0.97 | True | enters Paper 1 |

JSRL curriculum: F2: 2 of 10 units reached h = 0; F3: 4 of 10 units reached h = 0
