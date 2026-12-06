# tests

GoogleTest unit tests for the RADMA scheduler in [`../src/libs`](../src/libs).

- [`test_scheduler.cc`](test_scheduler.cc): exercises `RadmaScheduler::SelectOptimalModel` against a fixed
  set of `ModelProfile`s — e.g. that it picks the highest-yield model that fits a given `FrameBudget`, and
  that it returns `-1` when no model fits.
- [`CMakeLists.txt`](CMakeLists.txt): a standalone host-side CMake project (`RADMA_Host_Tests`, separate
  from the firmware build in [`../src`](../src)) that fetches GoogleTest and compiles `test_scheduler.cc`
  against the scheduler source directly, so the scheduler logic can be tested on your dev machine without
  cross-compiling or flashing a board.

Build and run from this directory:

```bash
cmake -B build -S .
cmake --build build
ctest --test-dir build
```

## Host harness (no GoogleTest)

[`host_harness/frame_budget_harness.cc`](host_harness/frame_budget_harness.cc) compiles the scheduler with the
system `g++` alone and replays a simulator-exported `*_frame_budgets.csv` (stdin) through
`RadmaScheduler::SelectOptimalModel` with the firmware's `kAvailableModels` table, printing the selected model and
inference count per frame:

```bash
g++ -std=c++17 -O2 -I ../src/libs host_harness/frame_budget_harness.cc ../src/libs/radma_scheduler.cc \
    -o build_test/frame_budget_harness
build_test/frame_budget_harness < ../results/case_studies/sso/SSO_01_Baseline_frame_budgets.csv
```

[`../src/scripts/dynamic_selection_sims/firmware_compare.py`](../src/scripts/dynamic_selection_sims/firmware_compare.py)
builds it automatically and compares the result with the Python selection rule.

Note: `test_scheduler.cc` currently does not compile — the `test_models[3]` initializer is missing a comma after
the third entry and lists 11 entries for a 3-element array.
