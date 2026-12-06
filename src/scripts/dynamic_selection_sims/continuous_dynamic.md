# Satellite Edge Computing: Continuous Simulation Logic

This document outlines the mathematical models and control logic used in the `ContinuousSatSim` Python class
(`selection_case_studies.py`). The simulation steps through STK-derived orbit telemetry in fixed epochs
($\Delta t$) to track orbital geometry, imaging demand, energy balance, model selection, and (optionally) the
time/energy cost of switching models. Every equation below names the config key it reads.

---

## 1. System Configuration & Constants

| Parameter | Symbol | Config key | Unit | Description |
| :--- | :---: | :--- | :--- | :--- |
| **Epoch** | $\Delta t$ | `sim_dt_s` | s | Integration step (1.0 s). |
| **Peak solar** | $P_{peak}$ | `solar_generation_mw` | mW | Array output in full sunlight. |
| **Eclipse illumination** | $\eta$ | `eclipse_illumination_pct` | – | Fraction of $P_{peak}$ available in eclipse (0.05). |
| **Baseload** | $P_{base}$ | `system_baseload_mw` | mW | Idle power (OBC + radio RX). |
| **Battery capacity** | $E_{max}$ | `battery_capacity_wh` | Wh | Total energy storage. |
| **Initial SoC** | – | `initial_charge_pct` | – | 0.451. |
| **Disable / enable** | $\gamma_{dis}, \gamma_{en}$ | `compute_disable_pct`, `compute_enable_pct` | – | Hysteresis thresholds (0.45 / 0.65). |
| **Optics** | $p, f, R, D_{in}$ | `pixel_pitch_um`, `focal_length_mm`, `sensor_res`, `tpu_dim` | µm, mm, px, px | Pixel pitch, focal length, sensor width, model input width. |
| **Resolvability gate** | – | `alt_threshold_km`, `{low,high}_alt_target_km`, `{low,high}_alt_min_px` | – | Target size and minimum pixels on target below/above the altitude threshold. |

---

## 2. Workload: Geometry & Tiling

$$GSD(t) = \frac{h(t)\, p}{f}, \qquad W(t) = \frac{GSD(t)\, R}{1000}\ \text{[km]}, \qquad T_{dwell}(t) = \frac{W(t)}{v_g(t)}$$

Ground-track speed (`ground_speed_mode='surface'`, default): the component of the Earth-fixed velocity
perpendicular to the position vector, scaled from the orbit radius down to the surface,

$$v_g = \left\lVert \mathbf{v} - (\mathbf{v}\cdot\hat{\mathbf{r}})\,\hat{\mathbf{r}} \right\rVert \frac{R_E}{\lVert \mathbf{r} \rVert}, \qquad R_E = 6378.137\ \text{km (WGS-84 equatorial, \texttt{earth\_radius\_km})}$$

with $\mathbf{r}, \mathbf{v}$ from the STK `*_Fixed_Position_Velocity.csv` (Earth-fixed) export. The legacy model
(`'orbital'`) omitted the $R_E/\lVert\mathbf{r}\rVert$ factor (3–9% faster for 200–600 km).

$$N_{tile} = \left\lceil \frac{R}{D_{in}} \right\rceil^2 \;(= 19^2 = 361 \text{ for } 4096/224), \qquad
\lambda(t) = \mathbb{1}\!\left[\frac{L_{target}}{GSD(t)} \ge n_{min}\right] \cdot \frac{N_{tile}}{T_{dwell}(t)}$$

The same 361 tiles per frame is used to group epochs into the exported frame budgets (`tile_count_mode='ceil'`;
the legacy `'continuous'` mode used $(R/D_{in})^2 = 334.4$ for demand). The firmware's `kNumTiles` is
$\lfloor R^2/D_{in}^2 \rfloor = 334$.

Per-epoch demand is $N(t) = \lambda(t)\,\Delta t$ (continuous, not rounded). For the eLEO and SSO presets the
resolvability indicator is always 1 (no blind epochs).

---

## 3. Power & Battery

$$P_{sol}(t) = P_{peak}\, \kappa(t) \left[\ell(t) + \eta\,(1-\ell(t))\right]$$

$\ell(t) \in \{0, 1\}$ is 1 inside an STK *sunlight* interval (penumbra counts as eclipse) and $\kappa(t)$ is the
product of the `solar_scale` of active events (1 by default).

$$E(t+\Delta t) = \text{clip}\Big(E(t) + (P_{sol} - P_{base})\Delta t - n_i e_i - \sigma(t),\; 0,\; E_{max}\Big)$$

$\sigma(t)$ is the model-load energy charged in the epoch (section 7; zero without switching costs).
Hysteresis: compute is latched off when $E < \gamma_{dis} E_{max}$ and re-enabled when $E > \gamma_{en} E_{max}$.

---

## 4. Predictive Energy Budget

Let $t_{rem}$ be the time to the end of the current lighting phase. The horizon $T_h$ runs to the end of the
*next* eclipse in sunlight and of the *current* eclipse in eclipse:

| Phase | $T_h$ | Forecast generation $\hat G$ |
| :--- | :--- | :--- |
| Sunlight | $t_{rem} + T_{ecl,next}$ | $P_{sol}\,t_{rem} + P_{peak}\kappa\eta\,T_{ecl,next}$ |
| Eclipse | $t_{rem}$ | $P_{sol}\,t_{rem}$ |

($T_{ecl,next}$ is the next phase's simulated duration, or 2400 s if the run ends before it.)

$$S = E + \hat G - P_{base}T_h - (1+\beta)E_{dis}, \qquad
\beta = \begin{cases} 0.02 & T_h \ge 60\,\text{s} \\ 0.005 + 0.015\,T_h/60 & T_h < 60\,\text{s (eclipse only)}\end{cases}$$

$$b_0 = \frac{\max(0, S)}{T_h}\Delta t$$

* **Spillway:** if $E > 0.95E_{max}$, $b = \max\!\big(b_0,\ \max(0, (P_{sol}-P_{base})\Delta t)\cdot\min(1, \tfrac{E-0.95E_{max}}{0.05E_{max}})\big)$.
* **Hard cap:** $b = \min\!\big(b,\ \max(0, E + (P_{sol}-P_{base})\Delta t - E_{dis})\big)$, so no epoch can cross $E_{dis}$ through compute.

---

## 5. Selection Rule (original, cost-free)

$$n_i = \min\!\left(\frac{\Delta t}{\tau_i},\ \frac{b}{e_i},\ N\right), \qquad i^* = \arg\max_i\ a_i n_i$$

$n_i$ is continuous. If the hysteresis latch is set or $b \le 10^{-6}$ J the epoch is idle ("recharge").
Demand that is not processed is attributed to the time limit if $\Delta t/\tau_{i^*}$ was the binding
constraint, otherwise to the energy limit.

---

## 6. Static Baselines

Each static baseline runs one fixed model on its own battery with the same environment, the same per-inference
cost and the same hysteresis latch as RADMA (`baseline_mode='paper'`, default). In an enabled epoch it processes

$$n = \min\!\left(N,\ \frac{\Delta t}{\tau},\ \frac{\max\!\big(0,\ E + (P_{sol}-P_{base})\Delta t - E_{dis}\big)}{e}\right)$$

i.e. the same hard cap RADMA uses (including this epoch's net solar input) but no predictive budget. The latch
is set only when the battery actually falls below $E_{dis}$ (which, with the cap, only happens through the
baseload while idle in eclipse) and released above $E_{en}$. With switching costs on, a baseline pays one
initial load, like RADMA's first load. (`'legacy'`: energy limit $E - E_{dis}$ without this epoch's solar input,
and the latch set as soon as the energy limit binds.)

Baselines: `True_Naive` (max accuracy, Grid A1.5 D10), `High_Accuracy` (fixed Grid A1.25 D06),
`High_Throughput` (max $a/\tau$), `High_Efficiency` (max $a/e$), `Fastest` (min $\tau$), `Cheapest` (min $e$;
with the current table `Fastest` = `Cheapest` = Grid A0.25 D02).

---

## 7. Model Switching Cost (optional)

Enabled by passing a switching table to `run_case_study(..., switching=...)` (`run_sim.py --switching measured`).

**Cost per load of model $j$** (`switching_costs.py`): measured $s_j$, $\sigma_j$ from
`model_switching_results.json` (flash → SDRAM load, GPIO delimited; excludes the parameter transfer to the TPU on
the first inference after a switch, so a lower bound). Models missing from the JSON fall back to
$s_j = 0.325\,m_j + 0.001$ s, $\sigma_j = 0.275\,m_j + 0.010$ J ($m_j$ = compiled `.tflite` size in MB = $10^6$ B).
Sensitivity knobs: $s_j \leftarrow k\,s_j + s_{add}$, $\sigma_j \leftarrow k\,\sigma_j + \sigma_{add}$
(`--switch-mult`, `--switch-add-s`, `--switch-add-j`).

**Load mechanics.**
* Starting a load evicts the resident model (the firmware has a single cached model buffer); nothing runs until it
  completes. A load lasts $s_j$ seconds and can span several epochs; it is not pre-empted and progresses through
  idle/recharge epochs too.
* Energy is charged evenly over the load time ($\sigma_j \cdot$ fraction of $s_j$ in the epoch), from the battery.
  In the epoch, inference may use $\max(0, b - \sigma(t))$ and the remaining time $\Delta t - t_{load}$.
* Demand arriving while the TPU is blocked is lost: the epoch's demand cap becomes $N(\Delta t - t_{load})/\Delta t$
  (no cross-epoch buffer, consistent with section 5); it is reported as `dropped_infs.switching`.
* A load is only started if $E + (P_{sol}-P_{base})\Delta t - E_{dis} \ge \sigma_j$.
* No selection decision is taken in an epoch in which a load was in progress at the start of the epoch.
* First load: with `charge_initial_load=True` (default) RADMA and **every** static baseline pay for loading their
  first model at their first enabled epoch; with `False` (`--no-initial-load-charge`) all start preloaded for free.

**Policies** (`switch_policy`). In a decision epoch the candidate is the original greedy argmax $j$ over the full
epoch ($C_k = a_k n_k$ with $\Delta t$, $b$, $N$); $i$ is the resident model, $C$ is per epoch.

* `greedy`: switch whenever $j \ne i$ (original rule, now paying for every switch).
* `breakeven` (primary switching-aware rule): switch iff $\text{margin}\cdot T_{be} < T_{pred}$, where

  $$T_{be} = \frac{C_i\, s_j}{C_j - C_i} \;+\; \mathbb{1}[\text{$i$ energy-limited}]\;\frac{\Delta t\; a_i\,\sigma_j / e_i}{C_j - C_i}$$

  The first term is the paper's time break-even: the $s_j$ seconds of blocked TPU forgo $C_i s_j/\Delta t$ correct
  inferences, recovered at $(C_j-C_i)/\Delta t$ per second. The second term is the energy analogue: when the
  incumbent is energy-limited ($b/e_i \le \min(\Delta t/\tau_i, N)$), the $\sigma_j$ joules spent loading would
  have bought $a_i\sigma_j/e_i$ correct inferences with the incumbent.

  $T_{pred}$ is the predicted time over which $j$ keeps beating $i$: the rule is replayed over the upcoming
  trajectory-derived demand $N(t+k\Delta t)$ (known from the ephemeris), holding the current budget $b$ constant,
  and $T_{pred}$ is the time until $C_j \le C_i$ (`breakeven_stay='pairwise'`, default) or until $j$ is no longer the
  argmax (`'argmax'`, more conservative). It is truncated at the next lighting boundary (where the budget regime
  changes) and at `breakeven_lookahead_s` (6000 s). If nothing is resident or $C_i = 0$ the switch is taken.
* `hysteresis` (simple alternative): switch iff $C_j \ge (1+h)C_i$ and $i$ has been resident for at least
  `switch_min_dwell_s` (defaults $h = 0.05$, 30 s).

With all costs zero the `greedy` switching path reproduces section 5 exactly (checked by every `run_sim.py suite`).

---

## 8. Simulated Window

`stk_utils.load_orbit_data(..., window='periods')` (default) starts the timeline exactly at the beginning of the
first *full* sunlight interval of the STK lighting export (if the first interval starts at the export's first
sample it skips to the second one) and simulates exactly `num_orbits` x the nodal period:

* nodal period = mean interval between ascending-node crossings ($z$: $-\to+$, linearly interpolated) over the
  whole Earth-fixed position export; the Keplerian $2\pi\sqrt{a^3/\mu}$ is also reported
  (`summary.json` -> `sim.window`).
* eLEO: start EpSec 3897.222, nodal period 5560.869 s (Keplerian 5553.624 s), 3 periods = 16,682.606 s.
* SSO: start EpSec 1356.331, nodal period 5561.138 s (Keplerian 5553.624 s), 3 periods = 16,683.415 s.

`window='perigee_passes'` (`run_sim.py --window perigee_passes`) restores the legacy cut at the
`num_orbits`-th true-anomaly wrap after the start (eLEO 3 -> 12,774 s, SSO 3 -> 15,320 s, HEO 1 -> 600 s);
together with `--legacy-model` it reproduces the pre-journal numbers exactly.
