# M2 report: pre-registration, budget, benchmark, runtime, power

Date: 2026-11-22. Local repo only; nothing pushed; no existing repository touched.
**No stage A (test-condition) unit has run.**

## 1. Pre-registration

- **Commit `a3e7c50`** adds `prereg/pilot.yaml`, `prereg/pilot.md` and `prereg/SHA256SUMS`.
- **SHA-256 of the registration files:**
  - `prereg/SHA256SUMS`: `84ce31cdca4797c0948f8d46df1ef14f32a1a9aac79975210e7b0a47d3c965d9`
  - `prereg/pilot.yaml`: `8e18a76c0f8ced784ac4b97a320a78a2127935780c01802deb3a60137149b52e`
  - `prereg/pilot.md`: `06404cce00802441f852571bf20d97b282a61de3db0b6bd8ef4fadbba3d37d10`
- **What SHA256SUMS covers (68 files):**
  - the two registration files;
  - `configs/stage_a.yaml`;
  - `results/stage_a/instances.json`, built at `264e8e9`;
  - the environment lock;
  - the planning outputs: budget rule, dev summary, power, benchmark, runtime estimate;
  - every Python file under `dsp/`, `src/qwarm/` and `vendor/thesis_scripts/`.
- **Checks:**
  - Every listed file was checked to be LF on disk, so its hash equals the committed blob's.
  - `check_preregistered()` passes on the clean tree.
  - The driver refuses an experiment run with any command-line override (checked).
  - Any code or config change now needs a dated amendment that updates SHA256SUMS.

From your M1 answers:
- **`expert_fill: true`** for A3, A4 and A5.
- **A3-native** (the thesis sampler, no fill) at d = 32 and 48 only. It is secondary, with the
  difference vs A4 and vs A3 and a TOST vs A4.
- **Primary tests at d = 16, 32 and 48.** d = 6 is descriptive only, and the degree confound
  (6.10–6.96 vs 3.84–4.06) is stated.
- **The d = 48 note:** all d = 48 instances are the bare lattice, so seed variation there comes
  from weights, perturbations, the corner pair and training only.
- **The budget** came from learning curves on dev instances only.

## 2. Decisions I made that you should check

1. **The primary metric averages the held-out reach over the evaluations after the final 10
   iterations**, rather than taking one evaluation at the end. It is still the held-out reach rate
   per seed with paired tests, over 400 rollouts instead of 40.
   - **The problem with one evaluation.** In the dev runs a seed's greedy policy flips, between
     consecutive iterations, between reaching from nearly every start and reaching from almost
     none. Within one seed, reach over iterations 51–60 has SD of about 0.4.
   - **Effect on H1.** With a single end evaluation, the A3 − A4 per-seed SD is 0.24, 0.63 and
     0.64 at d = 16, 32 and 48, so H1 power is 0.11, 0.00 and 0.00. With the 10-evaluation
     average the SD is 0.08, 0.16 and 0.16, and H1 power is 1.00, 0.76 and 0.79.
   - **The single final evaluation** is kept as a secondary metric, with H1, H3 and H4 repeated
     on it.
   - **To revert:** a one-line amendment, committed before any run.
2. **Epsilon schedule:** the thesis decay (0.40 to 0.05) over the first 10 iterations, then held
   at 0.05.
   - So the first 2,000 episodes of every budget are the thesis run, and a longer budget only
     adds training.
   - It also makes the learning curve exact: the evaluation after k iterations equals the result
     of a k-iteration run (tested).
   - It needed one keyword in the vendored trainer; the default keeps thesis behaviour.
     Documented in `VENDORED.md`.
3. **Evaluation after every iteration.** It is needed for the window and gives the learning
   curves. It costs about 25 s per unit and leaves training bit-identical. The test fails if
   the step that guarantees this is removed.
4. **Pre-seed fallback**, found when the dev run crashed after 56 units.
   - **The case:** dev instance d = 32 seed 3 has a corner goal that is cut off in perturbation
     states 1–4. So the thesis 3-state pre-seed library was empty, and A2 pretrained on nothing.
   - **The rule:** the library now uses the smallest number of states, up to 20, that yields a
     route.
   - **Scope:** it is a no-op whenever the 3-state library is non-empty. All 120 stage A
     instances have at least 3 routes in 3 states (checked). The 56 dev units that ran before
     the fix all had non-empty libraries (checked by `scripts/dev_curves.py`).
5. **SHA256SUMS covers all code**, not only the two registration files.

## 3. Training budget

`reports/m2_budget_rule.md` was committed at `6d92997`, before any curve ran.

- **The dev runs:** all 7 arms, 8 dev seeds and 4 diameters, master seed 99991122, never the
  experiment's instances. Each unit ran 60 iterations (12,000 episodes) with an evaluation after
  every iteration. That made 208 units, about 2 h on CPU.
- **The rule's result: B\* = 60 iterations (12,000 episodes, 6x the thesis), the largest it
  allows.**
  - At 55 iterations, 7 of the 9 rule cells (A3, A4, A5 at d = 16, 32, 48) were still more than
    0.03 below their end level.
  - Reach was still rising at 12,000 episodes, so **stage A describes a 12,000-episode budget,
    not converged agents.**
- **The dev curves** (`reports/figures/m2_dev_curves.png`; dev instances, not test conditions):
  - At d = 32 and 48, cold (A0) and pretrain-once (A2) stay near 0.
  - The persistent arms and HER climb to about 0.4–0.6 by 60 iterations.
  - Every curve oscillates strongly from one iteration to the next.

![Dev learning curves](figures/m2_dev_curves.png)

## 4. Device benchmark

- **Setup:** the same 78 short units (profile `bench`: d = 16 and 48, all arms, 6 dev seeds,
  3 iterations) on each configuration, alone on the machine.
- **GPU state:** idle before every CUDA run (5–13% use, 1.8 GB, desktop processes only).
- **Results:** `results/benchmark.json`, with logs and `nvidia-smi` snapshots in
  `results/bench_*`.

| Configuration | Units/h | Median s per unit |
|---|---|---|
| CPU, 31 workers | **3,510** | 22.4 |
| CPU, 24 workers | 3,343 | 18.7 |
| CPU, 16 workers | 2,726 | 16.1 |
| CUDA (RTX 5080), 4 workers | 257 | 55.8 |
| CUDA, 8 workers | 260 | 113.0 |
| CUDA, 16 workers | 257 | 228.8 |

- **Why CUDA is slow here:** CUDA throughput stays flat from 4 to 16 workers, so the GPU is
  the bottleneck. This model is small (hidden 64, 625 nodes) and each environment step is one
  tiny forward pass.
- **Chosen: CPU, 31 workers, one thread each.** Written into the config and the registration;
  every unit file records the device used.
- **Thesis GPU timing gates:** the two that failed at M0 and M1 pass on the idle GPU
  (`results/m2_gpu_gates.log`: 9 of 9 batch-inference tests). So those failures were caused by
  the game holding the GPU.

## 5. Runtime estimate (`results/runtime_estimate.json`)

- **Stage A:** 780 units (30 seeds x 26 arm-diameter cells) at 60 iterations.
- **Measured unit times:** from the dev runs at 24 CPU workers, 143.8 h summed. The longest dev
  unit took 896 s.

| Configuration | Wall clock |
|---|---|
| **CPU, 31 workers (chosen)** | **5.7 h** |
| CPU, 24 workers | 6.0 h |
| CUDA, 4–16 workers | 77–78 h |

- Well under the ~48 h threshold, so no cut is needed.
- Part of the dev run overlapped the game, so the dev unit times, and with them this estimate,
  are if anything slightly high.

## 6. Power table

- **Basis:** n = 30, with each test at its conservative Holm level (alpha/3 for H1–H3, alpha/12
  for H4). SDs come from the 8 dev seeds, on the registered metric.
- **Sources:** `results/dev/power.json`, `scripts/power_table.py`. The formulas are exact and
  were checked against simulation in the tests.

| D | SD, A3 − A4 (80% upper bound) | H1 power, true difference 0 / 0.05 | H1 power at the upper bound | H3: difference detectable with 80% power | H4: detectable difference (largest SD) | H2: detectable cost ratio |
|---|---|---|---|---|---|---|
| 16 | 0.076 (0.102) | 1.00 / 0.91 | 1.00 | 0.067 | 0.285 | < 0.94 or > 1.06 |
| 32 | 0.159 (0.215) | 0.76 / 0.32 | 0.27 | 0.118 | 0.118 | < 0.95 or > 1.06 |
| 48 | 0.156 (0.211) | 0.79 / 0.33 | 0.30 | 0.073 | 0.155 | < 0.96 or > 1.04 |

**H1 at d = 32 and 48 is the weak point.**
- Its power is about 0.8 if the dev SD is right, but about 0.3 at the SD's 80% upper bound, or if
  the true difference is 0.05 rather than 0.
- 55–57 seeds would give 80% power even at the upper bound. 60 seeds would give 0.84–0.86 there
  and 0.99 at the point estimate, for about 11.4 h of compute instead of 5.7 h.
- I kept 30 seeds as you specified.
- H2, H3 and H4 are powered for differences well under those seen on dev at d = 32 and 48.

## 7. Tests

- **Pilot tests:** 57 passed (`results/m2_pytest_pilot.log`). New at M2:
  - `test_checkpoints.py` (10): checkpoints are bit-identical to training without them; the
    checkpoint after k iterations equals a k-iteration run; checkpoint states are shared across
    arms; the epsilon schedule; A3-native's diameters.
  - `test_analysis.py` (14): TOST, paired t and Holm against scipy and simulation; the window
    metric; H2 pooling; H1–H4 on synthetic tables.
  - Driver tests: the pre-registration must cover the config and instances; profiles never use
    the experiment's master seed.
  - The pre-seed fallback test.
- **Full suite** (before the last pilot-only changes, `results/m2_pytest_full.log`): 206 passed,
  2 failed (the GPU gates, run while the game held the GPU; both pass now), 6 skipped (qiskit),
  1 xfailed.

## 8. Novelty run

`research_notes/demo-goal-signal-vs-route-knowledge/verdict_context.md`, finding 8:
- It now gives the matched-rerun counts per arm and diameter, the trend tests (Holm p = 1.00),
  the still-rising caveat and the source.
- A dated correction note quotes the old cloud-pilot wording.
- The original is backed up at
  `C:\WINDOWS\TEMP\claude\dea2dfade2257966\d9f72c64-e2cd-40ec-926b-55eb43d64fe9\scratchpad\novelty_backup\verdict_context.md.orig`.
- The rerun counts were checked against `pdr-diameter/reports/matched_rerun.md`.

## 9. Before stage A runs: your decisions

Stage A is ready. The command is `python -m dsp.run units --workers 31`, about 5.7 h on CPU.

Any change below is a dated amendment committed before the run:
1. **The window metric** (section 2, item 1): keep it, or revert to the single final evaluation.
2. **Seeds:** keep 30 (H1 power about 0.3–0.8 at d = 32/48), or go to 60 (0.84–0.99, about
   11.4 h). Seeds 30–59 would need their instances built first, topology only.
3. **Budget:** keep 60 iterations from the rule, or extend because reach was still rising (for
   example 100 iterations, about 9.5 h at 30 seeds).
