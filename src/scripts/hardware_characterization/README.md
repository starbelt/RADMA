# hardware_characterization

Python tooling that drives offline hardware-in-the-loop (HIL) characterization of candidate models on a
Coral Pico / Coral Micro Dev Board: build + flash the firmware, trigger a timed Saleae Logic 2 capture of
the board's inference and switching signals, and turn the raw capture into latency/power/energy metrics.

- `bench_mark_sweep.py`: end-to-end sweep — build, flash, and capture one run per compiled `_edgetpu.tflite`
  model.
- `model_swaps.py`: parses captures from the `model_swaps.cc` firmware app into model-switching cost data.
- `plotting/`: turns the resulting measurements (plus JSON accuracy/param-count data) into comparison plots.

See [`../scripts.md`](../scripts.md#hardware_characterization) for full per-script documentation of inputs,
outputs, and behavior.
