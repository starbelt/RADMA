# Reviewer experiments (RADMA journal revision)

All code is in `src/scripts/dynamic_selection_sims/reviewer_experiments/`. It imports the existing simulator
(`selection_case_studies.ContinuousSatSim`, `switching_costs`, `stk_utils`) and does not modify any existing file.
RADMA always runs through the unmodified `run_case_study()`. The wrapper (`revsim.py`) subclasses the simulator and
hooks two methods that `run_case_study()` calls once per epoch. Through those hooks it (i) adds all 36 library models
as static hysteresis baselines (the parent's own `_process_naive_step`), (ii) steps "paced static" agents
(single-model RADMA: `n = min(dt/tau, b/e, N)`, where `b(t)` comes from the parent's `_get_step_conditions` evaluated
on the agent's own battery, with the same E_dis/E_en latch RADMA uses), and (iii) optionally charges payload idle power.
In every run the paced Grid A1.25 D06 agent was cross-checked against the parent's `_process_dynamic_step`: the
maximum absolute difference is 0.

Tables: `summary_table.md` / `summary_table.json` (experiment 8), `experiments.json` (all variants),
`static_sweep.json`, `oracle_lp.json`, `verify_items.json`, `idle_power.json`.
Per-run outputs: `sims/<orbit>/<variant>/{summary.json (parent's full summary incl. all 36 statics), compact.json,
radma_timeseries.csv, epoch_inputs.npz}`.

## Sanity check: the current headline numbers are reproduced exactly

The eLEO window is 3 x 5560.869 s nodal period = 16,682.6 s (16,683 epochs). The SSO window is 3 x 5561.138 s =
16,683.4 s (16,684 epochs).

| | RADMA | served | vs A0.25 D2 | vs A1.25 D6 | vs A1.5 D10 |
|:--|--:|--:|--:|--:|--:|
| eLEO | 543,834 | 89.5% | +44.3% | +6.3% | +875% |
| SSO | 326,818 | 99.5% | +48.8% | +26.6% | +970% |

In SSO, static A1.25 D6 first falls below E_dis at t = 4375 s (eclipse entry at 3401 s) and spends 4448 s latched
off. RADMA with hysteresis and k=1 also matches the existing switching suite: 538,603 (eLEO) and 327,025 (SSO).

## Key finding: α=1.25 D=6 is not the best static model (`static_sweep.py`)

All 36 models were run as static baselines with the standard treatment: hard cap, latch off below 45% SoC,
re-enable above 65%.

**SSO (current simulator). α=1.25 D=6 ranks 20th of 36.**

| rank | model | correct | RADMA gain | shutdown (s) | min SoC |
|--:|:--|--:|--:|--:|--:|
| 1 | A1.0 D2 | 325,486 | +0.41% | 0 | 45.11% |
| 2 | A0.75 D4 | 321,065 | +1.79% | 0 | 45.11% |
| 3 | A0.75 D2 | 313,532 | +4.24% | 0 | 45.11% |
| 4 | A1.0 D4 | 303,893 | +7.54% | 1745 | 44.08% |
| 5 | A0.5 D8 | 302,904 | +7.89% | 0 | 45.11% |
| 20 | A1.25 D6 | 258,074 | +26.64% | 4448 | 41.71% |

**eLEO (current simulator).** A1.25 D6 ranks 7th and A0.75 D2 ranks 8th; they are within 0.04% of each other.

| rank | model | correct | RADMA gain | shutdown (s) |
|--:|:--|--:|--:|--:|
| 1 | A1.5 D2 | 523,807 | +3.82% | 0 |
| 2 | A1.0 D4 | 520,725 | +4.44% | 0 |
| 3 | A1.25 D2 | 519,262 | +4.73% | 0 |
| 4 | A1.25 D4 | 516,978 | +5.19% | 0 |
| 5 | A1.0 D6 | 514,630 | +5.67% | 0 |
| 7 | A1.25 D6 | 511,681 | +6.28% | 0 |
| 8 | A0.75 D2 | 511,498 | +6.32% | 0 |

Charging the first load (k=1) leaves the ranking unchanged. RADMA (hysteresis, k=1) gains +0.48% over the best static
model in SSO and +2.84% in eLEO. Static A0.75 D2 never goes below 45% SoC in either orbit: its minimum SoC is 45.11%
in SSO and 45.12% in eLEO, with 0 s below E_dis.

**The older simulator gives the same result.** In the committed git-HEAD simulator (exported with `git show` and run
unmodified), α=1.25 D=6 is also 20th in SSO and 9th in eLEO. The same holds in every intermediate setting: legacy
ground speed without R_E/|r|, legacy 334.4-tile demand, legacy baseline, and the perigee-pass window. The HEAD run
reproduces the current simulator's `legacy_all` mode exactly. So no earlier simulator version ranked A1.25 D6 first.
The code hard-codes it as the `High_Accuracy` baseline (`self.models['Model name'] == 'Grid A1.25 D06'`; the max-acc
expression is commented out). The `High_Throughput` baseline (A0.75 D2, +4.2% in SSO) has been in every report.

## 1. Paced-static ablation (`run_experiments.py base_free hyst_k1`)

Paced = single-model library under RADMA's own b(t).

| | paced A1.25 D6 | RADMA gain | best paced of 36 | RADMA gain |
|:--|--:|--:|--:|--:|
| eLEO, free switching | 500,260 | +8.71% | A1.0 D4, 520,725 | +4.44% |
| SSO, free switching | 255,948 | +27.69% | A1.0 D2, 325,306 | +0.46% |
| eLEO, k=1, RADMA hysteresis | 500,189 | +7.68% | A1.0 D4, 520,687 | +3.44% |
| SSO, k=1, RADMA hysteresis | 255,875 | +27.81% | A1.0 D2, 325,275 | +0.54% |

No paced static ever latches off or goes below E_dis in either orbit; all have minimum SoC 45.11%. Pacing alone does
not help A1.25 D6: paced is 0.8% (SSO) and 2.2% (eLEO) below its hysteresis static. Measured against A1.25 D6,
essentially all of RADMA's gain comes from model choice. Measured against a well-chosen single model, the remaining
gain from switching is 0.4–0.5% in SSO and 3.4–4.4% in eLEO.

## 2. Offline LP upper bound (`oracle_lp.py`)

The LP uses HiGHS (scipy 1.18.1) at the simulator's 1 s epochs, with no aggregation: about 250k variables, 50k rows
and 0.7M non-zeros, solving in about 2 min. It is restricted to the 13 non-dominated models. Re-solving with all 36
models gives the same objective to 1e-10.

| | LP bound | RADMA | best static | best paced | A1.25 D6 static | A1.25 D6 paced |
|:--|--:|--:|--:|--:|--:|--:|
| eLEO | 545,196 | **99.75%** | 96.08% | 95.51% | 93.85% | 91.76% |
| SSO | 329,810 | **99.09%** | 98.69% | 98.63% | 78.25% | 77.60% |

The bound uses the floor E ≥ E_dis. RADMA never goes below E_dis, so its trajectory is LP-feasible and the bound is
rigorous for RADMA. Hysteresis statics dip below E_dis while latched off, so a second bound uses the lowest SoC any
compared policy reached (39.0% in SSO). That bound is 334,741 in SSO (RADMA at 97.6% of it) and unchanged in eLEO.
The LP mixes A0.75 D4 and A1.0 D4 in SSO, and A0.75 D2, A1.25 D6, A1.5 D2 and A1.5 D6 in eLEO.

## 3. Fault injection: κ = 0.6 from the start of orbit 2 to the end

The fault is `events=[{start: P_nodal, duration: 1e9, solar_scale: 0.6}]`. RADMA sees it only through the current
P_sol. One caveat: the parent's sunlit budget scales the forecast eclipse residual by the same κ, which is equivalent
to estimating κ from the measured-to-nominal P_sol ratio.

| | RADMA | static A1.25 D6 (hysteresis) | paced A1.25 D6 | best static of 36 | best paced of 36 |
|:--|--:|--:|--:|--:|--:|
| SSO correct | 213,556 | 162,088 (RADMA +31.8%) | 155,901 (+37.0%) | A0.5 D4 231,489 (**RADMA −7.7%**) | A0.5 D2 230,076 (−7.2%) |
| SSO served | 70.2% | 46.1% | 44.3% | 77.0% | 81.3% |
| SSO shutdown | 0 s | 9030 s (first at 4376 s) | 0 s | 3850 s | 0 s |
| SSO min SoC | 45.11% | 41.71% | 45.11% | 42.49% | 45.11% |
| eLEO correct | 466,720 | 376,612 (RADMA +23.9%) | 369,675 (+26.3%) | A0.75 D2 511,498 (**RADMA −8.8%**) | A0.5 D4 488,236 (−4.4%) |
| eLEO served | 81.2% | 58.8% | 57.7% | 89.6% | 89.2% |
| eLEO shutdown | 0 s | 4877 s (first at 8934 s) | 0 s | 0 s | 0 s |
| eLEO min SoC | 45.12% | 39.08% | 45.12% | 45.12% | 45.12% |

The cause, from the SSO trace: during orbit 1, b(t) spends everything above about 1.02·E_dis by the end of each
eclipse. RADMA uses that energy on higher-accuracy, lower-a/e models (A1.0 D2/D4). After the fault RADMA settles
correctly on the max-a/e model (A0.5 D2) at the sustainable 0.177 J/s, but it starts the faulted orbits with about
500 J less in the battery than a cheap static, which carries the surplus forward by accident.

## 4. Idle power

**Measured idle power** (`measure_idle_power.py`). The conversion is P = (5 V − V_sh)·V_sh/R with V_sh = Ch1 − Ch2.
The characterization energies use R = 0.2 Ω: recomputing MobileNet V1 (1.0) with R = 0.2 Ω gives 11.37386 mJ, which
matches the JSON exactly.

- `idle_power_EdgeTPU/analog.csv`: 2.07 s long, no GPIO edges, mean V_sh = 10.55 mV. That gives **0.263 W at 0.2 Ω**
  (0.526 W at 0.1 Ω). The stored `idle.csv` value of 0.7067 W matches neither; `find_idle_power()` hard-codes 0.1 Ω.
- Between inferences (GPIO low) in the 12 pretrained captures at 0.2 Ω: **0.517 W** mean, 0.476–0.576 W range.

Following the coordinator's instruction, the primary case is **0.5 W** and the secondary case is 0.26 W. The firmware
never power-gates the TPU, so the primary model is **always-on** (`idle_on:<W>`). Every policy pays
P_idle·(1 − Σnτ/Δt) in every epoch, including while latched off. This is implemented as P_idle added to P_base (so
RADMA's b(t) is aware of it) plus a marginal per-inference energy e' = e − P_idle·τ for every agent. A secondary
power-gated model (`idle:<W>`) is also run: statics pay idle only while not latched, and RADMA and paced agents power
the payload only in epochs where they run, paying P_idle·Δt out of b.

| (correct inferences, RADMA gain) | RADMA | A0.25 D2 | A1.25 D6 | A1.5 D10 | paced A1.25 D6 | best static |
|:--|--:|--:|--:|--:|--:|--:|
| eLEO always-on 0.5 W | 543,195 | +44.1% | +15.4% | +874% | +19.0% | A1.5 D2 +3.70% |
| eLEO always-on 0.26 W | 543,648 | +44.3% | +6.2% | +875% | +11.3% | A1.5 D2 +3.79% |
| SSO always-on 0.5 W | **0** | 55,531 | 70,267 | 11,253 | 0 | A0.75 D4 76,317 |
| SSO always-on 0.26 W | 221,046 | +20.2% | +45.5% | +997% | +64.5% | A0.5 D4 **−7.8%** |
| SSO gated 0.5 W | 3,553 | −97.7% | −98.1% | −88.3% | +16% | A0.75 D4 −98.3% |
| SSO gated 0.26 W | 221,046 | +12.3% | +1.0% | +624% | +64.5% | A0.5 D4 **−16.6%** |

eLEO is unaffected: it has plenty of energy. SSO with an always-on 0.5 W payload is infeasible: the orbit-average
solar input of 0.63 W is below P_base + P_idle = 0.70 W. Every policy drains, RADMA's b(t) is 0 throughout, and the
statics score only before their first latch. With 0.26 W idle, or with power gating, RADMA's per-epoch pacing
(continuous low-rate operation) loses to on/off duty cycling at full demand, which amortises idle energy better. In
the gated 0.5 W case b(t) stays near the 0.5 J/epoch idle threshold, so RADMA powers on and pays idle to process a
sliver.

## 5. η = 0 (no residual eclipse generation)

| | RADMA | A0.25 D2 | A1.25 D6 | A1.5 D10 | paced A1.25 D6 | best static | best paced |
|:--|--:|--:|--:|--:|--:|--:|--:|
| eLEO | 543,398 | +44.2% | +6.2% | +875% | +10.6% | A1.5 D2 +3.74% | A1.0 D4 +4.99% |
| SSO | 322,943 | +47.0% | +30.4% | +997% | +32.1% | A0.75 D4 +0.58% | A0.75 D4 +0.60% |

## 6. Accuracy compression a' = a_max − 0.5(a_max − a), all 36 swept

| | RADMA | A0.25 D2 | A1.25 D6 | A1.5 D10 | paced A1.25 D6 | best static (sweep) | best paced |
|:--|--:|--:|--:|--:|--:|--:|--:|
| eLEO | 568,496 | +14.7% | +10.1% | +920% | +12.6% | A0.75 D2 +3.78% | A0.75 D2 +3.78% |
| SSO | 342,649 | +18.6% | +31.6% | +1022% | +32.7% | A1.0 D2 +0.27% | A1.0 D2 +0.32% |

## 7. Verification items (`verify_items.py`)

**(a) Tie-breaking.**
- Python: `_select_model` uses pandas `idxmax()` and the switching path uses `np.argmax`. Both return the first
  maximum in the order of `data/compiled_characterization.json`, which is ascending α, then D.
- Firmware: `src/libs/radma_scheduler.cc::SelectOptimalModel` uses a strict `score > best_score` over
  `kAvailableModels` (same ascending order), so the first model wins. Its integer n = min(⌊T/τ⌋, ⌊E/e⌋, kNumTiles)
  makes ties possible there. Models with n ≤ 0 are skipped, and it returns −1 if none fits.
- Observed runs: 0 exact ties in all 16,683 active epochs in each orbit. However, the top two scores are within 1% in
  62% (SSO) and 64% (eLEO) of epochs, with a median margin of 0.6% and 0.5%.

**(b) The A1.25 D6 bump near t ≈ 5550 s in SSO.** The reviewer's guess is confirmed. A1.25 D6 is selected at
5510–5560 s, 5 s after a brief A1.5 D2 run at 5504–5509 s; eclipse ends at 5561 s. The same pattern recurs at the end
of every eclipse (11070–11121 s and 16631–16682 s). It is the β(T_h) relaxation in the last 60 s of eclipse, which
lowers the buffer from 2% to 0.5% of E_dis, releasing about 36 J over ≤ 60 s.
- With the relaxation removed (counterfactual run), the A1.25 D6 segments disappear. Only short A1.5 D2 segments
  remain, at the end of eclipses 2 and 3. RADMA's total falls by 138 (−0.04%).
- Disabling the spillway changes nothing.

**(c) Target size and resolvability gate.**
- SSO: L = 1 km with n_px = 5 (all altitudes are below the 2000 km threshold). L/GSD ranges from 58.5 to 61.6.
- eLEO: L = 200 km below 600 km altitude (n_px = 5), and L = 600 km above it (n_px = 2; 32 epochs). L/GSD is
  ≥ 12,879.
- The gate is never false in either orbit (0 blind epochs).
- Note that the eLEO "target sizes" equal the altitude bounds (200/600 km). This looks like a config slip
  (`low_alt_target_km: 200.0`), but it has no effect because the gate is always open.

**(d) Break-even energy term.** Yes. `_should_switch` (selection_case_studies.py, around lines 408–418) computes
`lost = C_i·s_j/Δt` and adds `a_i·σ_j/e_i` when the incumbent is energy-limited
(`b/e_i ≤ min(Δt/τ_i, N)`). It then uses `T_be = lost/(gain/Δt)`, i.e.
T_be = (C_i s_j + Δt·a_i σ_j/e_i)/(C_j − C_i), so the Δt·a_i·σ_j/e_i term is included.

**(e) Reference frame.** The export files are `*_Sat_Fixed_Position_Velocity.csv` (columns
`x,y,z (km), vx,vy,vz (km/sec)`; the frame is not stated in the header, but STK's "Fixed" means Earth-fixed). Three
numerical checks confirm it is Earth-fixed:
- |v + ω×r| matches the inertial vis-viva speed to 2.4e-7 km/s, while |v| alone is 0.07 km/s off.
- The orbit normal r×v rotates 22.8° per nodal period; Earth's rotation over one period is 23.2°.
- The simulator's v_g agrees with the ground speed derived from STK LLA rates (median relative difference 1e-4).

So v is Earth-relative, as the v_g formula needs.

## 8. Summary table for the paper

See `summary_table.md` (rendered) and `summary_table.json`. It covers RADMA (free), RADMA (hysteresis, k=1),
A0.25 D2, A1.25 D6, A1.5 D10, paced A1.25 D6, and the best static and best paced from the 36-model sweep. For each
it gives correct inferences, % of demand served, shutdown s, min SoC, and RADMA's gain. Shutdown is the time latched
off by hysteresis; every RADMA and paced run has 0 s.

## Reproduce

```bash
cd src/scripts/dynamic_selection_sims/reviewer_experiments
PY=$HOME/projects/RADMA/.simvenv/bin/python      # python 3.14, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1
$PY measure_idle_power.py
$PY run_experiments.py --orbit SSO eLEO --variant base_free hyst_k1 fault eta0 acc_compress \
    idle_on:0.5 idle_on:0.26 idle:0.5 idle:0.26          # ~15-20 s per run
$PY oracle_lp.py --orbit SSO eLEO --all-models           # ~12 min total (6 LP solves)
$PY verify_items.py                                       # needs sims/*/base_free
$PY static_sweep.py                                       # needs sims/*/hyst_k1; exports git HEAD sim to a temp dir
$PY make_report.py                                        # summary_table.{md,json}, experiments.json
```
