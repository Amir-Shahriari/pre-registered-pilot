# Amendment 10: embedding measures with saved weights (run once)

Analysed 2026-12-03T00:58:51Z at commit 9cbd377cd4f33c3df0ee3e1eac1dc05b375a81b0.

| Prediction | Reading |
|---|---|
| P1 (H1): sigma higher on F1-S than F2, each L | **mixed** |
| P2 (H3): kappa decreases with L, each family | **not confirmed** |
| P3 (H1): A3-A4 CKA higher on F1-S than F2, each L | **confirmed** |

| Test | F1-S / F2 (or slope) | difference [boot 95% CI] | effect size | p | Holm p | supports |
|---|---|---|---|---|---|---|
| P1@L2 (sigma) | 0.697 / 0.672 | 0.025 [0.005, 0.044] | g 0.437 | 0.01744 | 0.05231 | no |
| P3@L2 (cka) | 0.918 / 0.880 | 0.038 [0.011, 0.066] | g 0.492 | 0.00798 | 0.03192 | yes |
| P1@L4 (sigma) | 0.614 / 0.612 | 0.002 [-0.022, 0.027] | g 0.032 | 0.8611 | 1 | no |
| P3@L4 (cka) | 0.861 / 0.780 | 0.081 [0.049, 0.113] | g 0.878 | 4.652e-06 | 3.256e-05 | yes |
| P1@L8 (sigma) | 0.710 / 0.616 | 0.094 [0.070, 0.119] | g 1.355 | 1.531e-11 | 1.225e-10 | yes |
| P3@L8 (cka) | 0.690 / 0.601 | 0.089 [0.051, 0.127] | g 0.833 | 1.112e-05 | 6.671e-05 | yes |
| P2@F2 (kappa: L2 1.354, L4 1.357, L8 1.360) | slope 0.003 | [-0.019, 0.024] | d_z 0.032 | 0.8053 | 1 | no |
| P2@F1S (kappa: L2 1.496, L4 1.416, L8 1.597) | slope 0.051 | [0.022, 0.078] | d_z 0.456 | 0.0008064 | 0.004032 | no |

## Sanity: new gaps A4 - A3 (report only)

| cell | A3 | A4 | gap [boot 95% CI] | amendment 8 gap | same direction |
|---|---|---|---|---|---|
| F2@L2 | 0.168 | 0.290 | 0.121 [0.087, 0.156] | 0.116 | yes |
| F2@L4 | 0.158 | 0.334 | 0.176 [0.138, 0.212] | 0.167 | yes |
| F2@L8 | 0.146 | 0.338 | 0.192 [0.150, 0.234] | 0.171 | yes |
| F1S@L2 | 0.562 | 0.571 | 0.010 [-0.022, 0.042] | 0.012 | yes |
| F1S@L4 | 0.519 | 0.519 | 0.001 [-0.034, 0.037] | 0.046 | yes |
| F1S@L8 | 0.404 | 0.463 | 0.059 [0.025, 0.093] | 0.049 | yes |

Gap slope per doubling: F2 0.035 [0.015, 0.057]; F1-S 0.025 [0.001, 0.048]. Amendment 8: F2 +0.027 per doubling.

## Exploratory: measures against the gap

| cell | gap | sigma | kappa | CKA | rho(sigma, gap) | rho(kappa, gap) |
|---|---|---|---|---|---|---|
| F2@L2 | 0.121 | 0.672 | 1.354 | 0.880 | 0.244 | 0.070 |
| F2@L4 | 0.176 | 0.612 | 1.357 | 0.780 | 0.167 | 0.178 |
| F2@L8 | 0.192 | 0.616 | 1.360 | 0.601 | 0.340 | 0.273 |
| F1S@L2 | 0.010 | 0.697 | 1.496 | 0.918 | 0.215 | 0.390 |
| F1S@L4 | 0.001 | 0.614 | 1.416 | 0.861 | -0.028 | 0.013 |
| F1S@L8 | 0.059 | 0.710 | 1.597 | 0.690 | 0.075 | 0.057 |

Across the 6 cell means: rho(sigma, gap) -0.257, rho(kappa, gap) -0.543, rho(CKA, gap) -0.600.
