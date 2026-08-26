# utils

Shared helpers used by both the hardware characterization scripts and the orbit simulations.

- `saleae_parsing.py`: parses raw Saleae Logic 2 digital/analog CSVs into inference time, power, and energy.
- `ParamCounts.py`: counts parameters in `.tflite` models via the FlatBuffers TFLite schema.
- `model_data_manager.py` / `characterization_ouput.py`: merge Saleae measurements with Excel/JSON metadata
  into unified DataFrames — `characterization_ouput.py` is what produces
  [`data/compiled_characterization.json`](../../../data/compiled_characterization.json).
- `path_utils.py`: `get_repo_root()`, the canonical way scripts in this repo resolve absolute paths.

See [`../scripts.md`](../scripts.md#utils) for full per-script documentation.
