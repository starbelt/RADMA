// frame_budget_harness.cc
//
// Host-side harness for RadmaScheduler::SelectOptimalModel (no coralmicro / ARM toolchain needed).
// Reads the simulator's exported per-frame budgets (CSV with a header row, columns
// Frame_Time_Budget_s,Frame_Energy_Budget_j) on stdin and prints, per frame, the model index the
// firmware scheduler selects from kAvailableModels (radma_data.h) and the inference count it would run.
//
//   g++ -std=c++17 -O2 -I ../../src/libs frame_budget_harness.cc ../../src/libs/radma_scheduler.cc \
//       -o frame_budget_harness
//   ./frame_budget_harness < SSO_01_Baseline_frame_budgets.csv
#include <cstdio>

#include "radma_data.h"
#include "radma_scheduler.h"

int main()
{
    char line[256];
    if (!fgets(line, sizeof line, stdin))
        return 1; // header

    printf("frame,idx,model,n,time_budget_ms,energy_budget_mj\n");
    int frame = 0;
    while (fgets(line, sizeof line, stdin))
    {
        double time_s = 0.0, energy_j = 0.0;
        if (sscanf(line, "%lf,%lf", &time_s, &energy_j) != 2)
            continue;

        // same units and float conversion as main.cc's kSimulationScenario
        const FrameBudget budget{static_cast<float>(time_s * 1000.0), static_cast<float>(energy_j * 1000.0)};
        const int idx = RadmaScheduler::SelectOptimalModel(budget, kAvailableModels, kNumModels);

        // same allocation as main.cc
        int n = 0;
        if (idx >= 0)
        {
            const ModelProfile &m = kAvailableModels[idx];
            const int n_time = static_cast<int>(budget.time_budget_ms / m.time_ms);
            const int n_energy = static_cast<int>(budget.energy_budget_mj / m.energy_mj);
            n = n_time < n_energy ? n_time : n_energy;
            if (n > kNumTiles)
                n = kNumTiles;
        }
        printf("%d,%d,%s,%d,%.6f,%.6f\n", frame++, idx, idx >= 0 ? kAvailableModels[idx].name : "none", n,
               budget.time_budget_ms, budget.energy_budget_mj);
    }
    fprintf(stderr, "kNumModels=%d kNumTiles=%d frames=%d\n", kNumModels, kNumTiles, frame);
    return 0;
}
