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
