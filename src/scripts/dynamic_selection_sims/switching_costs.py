## switching_costs.py
#
# Per-model switching (model load) cost table for ContinuousSatSim.
#
# Measured values come from model_switching_results.json (repo root), produced by
# hardware_characterization/model_swaps.py from model_swaps.cc captures. They time the
# flash -> SDRAM load only (GPIO delimited). The parameter transfer to the TPU that happens
# on the first Invoke() after a switch is NOT included, so they are a lower bound. Use
# `multiplier` / `add_s` / `add_j` to model that unmeasured component for sensitivity runs:
#
#     s_eff     = multiplier * s_j     + add_s
#     sigma_eff = multiplier * sigma_j + add_j
#
# Models missing from the JSON fall back to the linear fit against compiled .tflite size
# (m_j in MB = 1e6 bytes): s_j ~ 0.325 s/MB * m_j + 0.001 s, sigma_j ~ 0.275 J/MB * m_j + 0.010 J.

import json
import re
from pathlib import Path

FIT_S_PER_MB = 0.325
FIT_S_OFFSET = 0.001
FIT_J_PER_MB = 0.275
FIT_J_OFFSET = 0.010


def _grid_keys(model_name):
    # 'Grid A1.25 D06' -> ('A125', 'depth_06', 'Grid_A1.25_D06')
    m = re.match(r"Grid A([\d.]+) D(\d+)", str(model_name))
    if not m:
        return None, None, None
    alpha_str, depth_str = m.group(1), m.group(2)
    alpha_key = f"A{int(round(float(alpha_str) * 100))}"
    depth_key = f"depth_{int(depth_str):02d}"
    file_stem = f"Grid_A{alpha_str}_D{int(depth_str):02d}"
    return alpha_key, depth_key, file_stem


def load_switching_costs(json_path, model_names, model_dir=None,
                        multiplier=1.0, add_s=0.0, add_j=0.0):
    """
    Returns {model_name: {'s': s_eff, 'sigma': sigma_eff, 's_meas': ..., 'sigma_meas': ...,
                          'size_mb': ..., 'source': 'measured' | 'fit'}}.
    """
    json_path = Path(json_path)
    measured = json.loads(json_path.read_text()) if json_path.exists() else {}
    if not measured:
        print(f"[warn] switching cost json not found or empty at {json_path}; using linear fit only")

    table = {}
    for name in model_names:
        alpha_key, depth_key, file_stem = _grid_keys(name)

        size_mb = None
        if model_dir is not None and file_stem is not None:
            tfl = Path(model_dir) / f"{file_stem}_quant_edgetpu.tflite"
            if tfl.exists():
                size_mb = tfl.stat().st_size / 1e6

        entry = measured.get(alpha_key, {}).get(depth_key) if alpha_key else None
        if entry is not None:
            s_meas = float(entry['switching_time_s'])
            j_meas = float(entry['energy_J'])
            source = 'measured'
        elif size_mb is not None:
            s_meas = FIT_S_PER_MB * size_mb + FIT_S_OFFSET
            j_meas = FIT_J_PER_MB * size_mb + FIT_J_OFFSET
            source = 'fit'
            print(f"[warn] no measured switching cost for {name}; using linear fit on {size_mb:.3f} MB")
        else:
            raise ValueError(f"no measured switching cost and no compiled .tflite size for model '{name}'")

        table[name] = {
            's': multiplier * s_meas + add_s,
            'sigma': multiplier * j_meas + add_j,
            's_meas': s_meas,
            'sigma_meas': j_meas,
            'size_mb': size_mb,
            'source': source,
        }
    return table
