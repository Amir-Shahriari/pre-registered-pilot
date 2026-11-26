# Stage B, F3 at the thesis perturbation rates (amendment 3, secondary)

Analysed 2026-11-26T04:17:18Z at commit ea337872d00c5478fb8ec25855046d34834a72d6; 20 seeds (same instances and training seeds as the main F3 units). Primary metric per seed; unadjusted.

| d | A3 / A4 at thesis rates | A3 - A4 [95% CI] | 90% CI | equivalent (±0.10, unadjusted) | A3 - A4 at half rates [95% CI] | change [95% CI] | reading (amendment 4 floor guard) |
|---|---|---|---|---|---|---|---|
| 16 | 0.178 / 0.359 | -0.181 [-0.270, -0.092] | [-0.255, -0.107] | no | -0.057 [-0.113, -0.000] | -0.124 [-0.215, -0.033] | dependent on the perturbation rate |
| 48 | 0.000 / 0.011 | -0.011 [-0.021, -0.001] | [-0.020, -0.003] | yes | -0.072 [-0.126, -0.017] | 0.060 [0.014, 0.107] | uninformative (both arms below 0.10) |

Training query solvable: share of 200 perturbation states of the training stream (topology only, amendment 4); median [min-max] over the seeds.

| d | thesis rates | half rates |
|---|---|---|
| 16 | 0.34 [0.12-0.64], 0 below 0.10 | 0.71 [0.34-0.95], 0 below 0.10 |
| 48 | 0.10 [0.01-0.64], 10 below 0.10 | 0.53 [0.20-0.92], 0 below 0.10 |
