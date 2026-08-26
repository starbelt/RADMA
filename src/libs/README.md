# src/libs

The RADMA scheduler: the core "pick the best model for the current frame budget" logic, shared between the
firmware ([`main.cc`](../main.cc)) and the GoogleTest suite ([`../../tests`](../../tests)).

- [`radma_types.h`](radma_types.h): core data structures.
  - `ModelProfile`: a candidate model's name, firmware path, measured inference time (ms), energy per
    inference (mJ), and accuracy (0.0–1.0). These are the per-model numbers produced by offline
    characterization (see [`../scripts/hardware_characterization`](../scripts/hardware_characterization)).
  - `FrameBudget`: the time and energy budget available for the current frame.
- [`radma_scheduler.h`](radma_scheduler.h) / [`radma_scheduler.cc`](radma_scheduler.cc): `RadmaScheduler`, a
  static `SelectOptimalModel(budget, models, num_models)` that returns the index of the highest-yield model
  that fits within a given `FrameBudget`, or `-1` if none fit.
- [`inference_model_config.h`](inference_model_config.h): `#define`d firmware paths for the 36-model
  alpha/depth grid search used in the model-switching case studies (see
  [`../../data/models/coral_target`](../../data/models/coral_target)).
- [`radma_data.h`](radma_data.h): frame/model data definitions used by the firmware to load the compiled
  characterization data at runtime.
- [`sensor_configs.h`](sensor_configs.h): fixed physical parameters of the imaging sensor and optics
  (sensor width/pitch, model input size, focal length) used to derive ground sample distance and dwell time
  in the scheduler and simulations.
