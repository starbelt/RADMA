# data/models

Candidate `.tflite` models for onboard inference, grouped by task and origin. Files ending `_edgetpu.tflite`
are compiled for the Edge TPU (via the Edge TPU Compiler); their `CPU_ref/` siblings, where present, are the
uncompiled reference models used for CPU-side evaluation or as compiler input.

- [`coral_target/`](coral_target): the 36-model alpha/depth grid search (`Grid_A<alpha>_D<depth>_quant_edgetpu.tflite`,
  alpha ∈ {0.25, 0.5, 0.75, 1.0, 1.25, 1.5}, depth ∈ {2, 4, 6, 8, 10, 12}) — RADMA's primary custom model
  family, deployed onto the Coral Pico. Referenced by
  [`../../src/libs/inference_model_config.h`](../../src/libs/inference_model_config.h).
- [`custom/`](custom): CPU-reference (`tfliteCPU/`, uncompiled) versions of the same grid-search models, plus
  `param_counts.json` (parameter counts produced by
  [`../../src/scripts/utils/ParamCounts.py`](../../src/scripts/utils/ParamCounts.py)).
- `Image_Classification/`: pretrained ImageNet classification models used as a comparison baseline —
  EfficientNet-EdgeTPU (S/M/L), Inception (V1/V3), and MobileNet (V1/V2/V3, including several MobileNetV1
  width multipliers and TF1/TF2 variants). **Gitignored** — not distributed in this repository; re-download
  from the [Coral pretrained model zoo](https://coral.ai/models/) if you need to regenerate results that
  depend on them.
- `Object_Detection/`: pretrained COCO object detection models (SSD-MobileNet V1/V2 in TF1/TF2, SSDLite
  MobileDet, an SSD-MobileNet V2 face-detection variant). **Gitignored** for the same reason as
  `Image_Classification/` above.

Model performance numbers derived from these files (accuracy, measured latency/energy) live in
[`../compiled_characterization.json`](../compiled_characterization.json) and
[`../tpunet_acc`](../tpunet_acc), not alongside the model files themselves.
