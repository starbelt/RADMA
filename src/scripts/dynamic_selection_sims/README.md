# dynamic_selection_sims

Replays real orbit telemetry (from STK) through the RADMA model-selection policy to evaluate energy and
throughput tradeoffs for a given orbit, and compares it against static/naive baselines.

- `selection_case_studies.py`: the simulation engine (`ContinuousSatSim`). The control policy, energy
  budgeting, and workload model it implements are documented in detail in
  [`continuous_dynamic.md`](continuous_dynamic.md).
- `eLEO_Cases.py`, `SSO_Cases.py`, `HEO_Cases.py`: entry points that configure and run case studies for the
  equatorial-LEO, sun-synchronous, and highly-elliptical orbit regimes.
- `stk_utils.py`: loads and cleans the STK CSV exports in [`../../../data/stk`](../../../data/stk).
- `plotting_utils.py`: shared plotting helpers for case study output.

See [`../scripts.md`](../scripts.md#dynamic_selection_sims) for full per-script documentation of inputs and
outputs, and run e.g. `python SSO_Cases.py` from this directory to reproduce a case study.
