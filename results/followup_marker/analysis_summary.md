# Amendment 11: goal marker against a zero-marker control (run once)

Analysed 2026-12-04T14:04:37Z at commit 11dfe867a9dd966b825a7edd2bb067e066068db7.

**Primary (H3): goal marking removes the depth widening.** Depths used: {'on': [2, 4, 8], 'zero': [2, 4, 8]}.

| quantity | mean [boot 95% CI] |
|---|---|
| gap slope per doubling, marker on | -0.036 [-0.053, -0.020] |
| gap slope per doubling, zero-marker control | 0.018 [0.001, 0.035] |
| difference, on - zero (paired by seed) | -0.055 [-0.078, -0.031] |

Paired t: p 1.483e-05, d_z -0.412; correlation of the two slopes across seeds 0.045.

**Secondary (S1): with the marker, kappa falls with depth.** kappa with the marker: L2 1.435, L4 1.347, L8 1.378; slope per doubling -0.029 [-0.054, 0.000], p 0.04158, d_z -0.188.

## Cells (descriptive)

| cell | A3 | A4 | gap [boot 95% CI] | kappa |
|---|---|---|---|---|
| on@L2 | 0.139 | 0.372 | 0.233 [0.204, 0.263] | 1.435 |
| on@L4 | 0.182 | 0.371 | 0.189 [0.159, 0.219] | 1.347 |
| on@L8 | 0.183 | 0.344 | 0.161 [0.132, 0.189] | 1.378 |
| zero@L2 | 0.183 | 0.323 | 0.140 [0.109, 0.170] | 1.263 |
| zero@L4 | 0.172 | 0.352 | 0.180 [0.152, 0.209] | 1.274 |
| zero@L8 | 0.150 | 0.327 | 0.176 [0.149, 0.204] | 1.308 |
| a8@L2 | 0.183 | 0.299 | 0.116 [0.089, 0.143] | n/a |
| a8@L4 | 0.179 | 0.346 | 0.167 [0.136, 0.199] | n/a |
| a8@L8 | 0.148 | 0.319 | 0.171 [0.144, 0.197] | n/a |

Gap slope per doubling: on -0.036 [-0.053, -0.019]; zero 0.018 [0.001, 0.036]; a8 0.027 [0.012, 0.043].
Zero-marker control minus amendment 8 (initialisation change alone), gap slope: -0.009 [-0.029, 0.011].
kappa slope per doubling, zero-marker control: 0.023 [0.004, 0.041].
Marked minus zero gap: L2 0.093 [0.058, 0.129]; L4 0.009 [-0.023, 0.040]; L8 -0.016 [-0.049, 0.017].
