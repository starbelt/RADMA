# dynamic_selection_sims

Replays real orbit telemetry (from STK) through the RADMA model-selection policy to evaluate energy and
throughput tradeoffs for a given orbit, and compares it against static/naive baselines.

- `selection_case_studies.py`: the simulation engine (`ContinuousSatSim`). The control policy, energy
  budgeting, workload model, and model-switching cost model it implements are documented in detail in
  [`continuous_dynamic.md`](continuous_dynamic.md).
- `run_sim.py`: single CLI entry point (argparse) for any case study / variant; writes a `summary.json` per run.
- `switching_costs.py`: per-model switching (load) cost table from
  [`../../../model_switching_results.json`](../../../model_switching_results.json), with a linear-fit fallback.
- `firmware_compare.py`: firmware-vs-simulator agreement check (compiles `src/libs/radma_scheduler.cc` for the
  host with the system `g++` and replays exported frame budgets through it).
- `eLEO_Cases.py`, `SSO_Cases.py`, `HEO_Cases.py`: legacy entry points that configure and run case studies for the
  elliptical-LEO (200 x 600 km, i = 97.5 deg), sun-synchronous (400 km), and highly-elliptical orbit regimes.
- `stk_utils.py`: loads and cleans the STK CSV exports in [`../../../data/stk`](../../../data/stk).
- `plotting_utils.py`: shared plotting helpers for case study output.

See [`../scripts.md`](../scripts.md#dynamic_selection_sims) for full per-script documentation of inputs and outputs.

## Setup (simulation only)

The simulations only need numpy, pandas and matplotlib — not the firmware toolchain, `setup.sh`, or the Saleae
packages from the top-level `requirements.txt`:

```bash
cd <repo root>
python3 -m venv .simvenv            # gitignored
.simvenv/bin/pip install numpy pandas matplotlib openpyxl adjustText
```

## Running

All commands below are run from this directory (paths resolve from the repo root regardless of cwd).

```bash
PY=../../../.simvenv/bin/python

# one case study, original cost-free rule (same numbers as SSO_Cases.py / eLEO_Cases.py)
$PY run_sim.py run --orbit SSO
$PY run_sim.py run --orbit eLEO --num-orbits 2

# charge measured switching cost, with the switching-aware break-even rule
$PY run_sim.py run --orbit SSO --switching measured --policy breakeven
# sensitivity: 2x the measured cost plus 0.5 s / 0.4 J per switch for the unmeasured TPU parameter transfer
$PY run_sim.py run --orbit SSO --switching measured --policy breakeven --switch-mult 2 --switch-add-s 0.5 --switch-add-j 0.4

# config overrides and events (e.g. a permanent 50% solar-array failure at t = 10000 s)
$PY run_sim.py run --orbit SSO --events '[{"start": 10000, "duration": 1e9, "solar_scale": 0.5}]'

# paper figures (EVAL_eLEO_case, EVAL_SSO_case, MOTIVATION_variable) -> results/plots/paper_figures/
$PY run_sim.py figures

# pre-journal model and window (reproduces the old numbers exactly)
$PY run_sim.py run --orbit SSO --window perigee_passes --legacy-model

# switching study: (a) cost-free greedy, (b) greedy + cost, (c) break-even + cost [, (h) hysteresis + cost],
# swept over cost multipliers, plus a comparison figure and a suite-level JSON
$PY run_sim.py suite --orbit eLEO SSO --policies greedy breakeven hysteresis --mults 1 2 5
```

`run_sim.py <cmd> --help` lists every option. `--set KEY=VALUE` accepts any key of the orbit preset config
(`ContinuousSatSim.get_eleo_config()`, `get_sso_config()`, `get_heo_config()`); `--num-orbits` is the number of
nodal periods simulated from the start of the first full sunlight interval (default 3 for eLEO/SSO, 1 for HEO;
see `continuous_dynamic.md`, section 8).

The legacy scripts still work: `python SSO_Cases.py` (from any directory).

## Outputs

- `run`: `results/case_studies/<orbit>/runs/<case>/` (or `--out-dir`), containing `summary.json`, the standard figure set
  (`*_cumulative_yield.pdf`, `*_delivered_yield.pdf`, `*_energy_margin.pdf`, `*_throughput_margin.pdf`, `*_STATIC.pdf`,
  `*_static_failure_motivation.pdf`, `*_orbit_dynamics.png`), the `*_frame_budgets.csv` firmware replay input, and
  with `--save-timeseries` the full per-epoch log as CSV.
- `suite`: `results/case_studies/<orbit>/switching_suite/` (or `<--out-dir>/<orbit>/`), one run directory per
  variant, `<orbit>_switching_suite.json` (one row per variant plus a consistency check that the switching code path
  with zero-cost loads reproduces variant (a) exactly), and `<orbit>_switching_comparison.pdf`. Full figure sets
  are produced for the multipliers in `--plot-mults` (default 1).

Outputs are deterministic: the same inputs give byte-identical JSON/CSV/PDF (PDF timestamps are pinned with
`SOURCE_DATE_EPOCH`); only `run_meta.command` / `git_*` record how and from what commit a run was produced.

### `summary.json`

| key | meaning |
| :-- | :-- |
| `config`, `events`, `switching` | exact inputs used (including the per-model `s`/`sigma` actually charged) |
| `run_meta` | command line, git commit / dirty flag, SHA-256 of every input file |
| `sim` | epochs, duration, sunlit/eclipse totals and per-phase durations, altitude / dwell (GTFP) / demand ranges |
| `total_demand_infs` | sum of per-epoch demand `lambda * dt` |
| `radma.cum_correct_infs` | cumulative expected correct inferences (`sum a_i n_i`) |
| `radma.demand_served_frac` | processed / total demand |
| `radma.dropped_infs` | demand dropped by cause: `recharge_or_no_budget`, `time_limit`, `energy_limit`, `switching` |
| `radma.time_in_state_s` | seconds in `active`, `blind` (no demand), `blocked`, `recharge_lock` (hysteresis), `no_budget` (b = 0), `switching` (TPU blocked by a load) |
| `radma.active_time_limited_s` / `active_energy_limited_s` | active epochs that still dropped demand for time / energy |
| `radma.model_loads`, `model_selection_changes` | loads performed (incl. the first), and changes of the active model |
| `radma.switch_time_total_s`, `switch_energy_total_j` | total load time and energy charged |
| `radma.min_soc_frac`, `time_below_disable_s`, `t_first_below_disable_s` | battery safety metrics |
| `radma.model_utilization_*_pct` | % of active epochs per model (all / sunlit / eclipse) |
| `radma.at_max_alt`, `at_min_alt` | selection, dwell time and demand at the highest / lowest altitude epoch |
| `baselines.<name>` | the same block for each static baseline plus `model` and `radma_improvement_pct = (R - B) / B * 100` |

Static baselines: `True_Naive` (max accuracy, Grid A1.5 D10), `High_Accuracy` (fixed Grid A1.25 D06),
`High_Throughput` (max `a/tau`), `High_Efficiency` (max `a/e`), `Fastest` (min `tau`), `Cheapest` (min `e`).

## Firmware agreement

```bash
python3 firmware_compare.py ../../../results/case_studies/sso/switching_suite/SSO_a_greedy_nocost/SSO_a_greedy_nocost_frame_budgets.csv \
    --json-out ../../../results/case_studies/firmware_agreement.json
```

Builds `tests/host_harness/frame_budget_harness.cc` + `src/libs/radma_scheduler.cc` with `g++` (into the gitignored
`tests/build_test/`) and compares per-frame selections with the Python rule on the same 8-model firmware table.
