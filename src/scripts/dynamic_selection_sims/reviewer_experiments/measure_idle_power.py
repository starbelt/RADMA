"""
Idle-power estimate from the Saleae captures, using the same conversion as
src/scripts/utils/saleae_parsing.py::SaleaeOutputParsing.avg_power_measurement:

    V_shunt = Ch1 - Ch2,  I = V_shunt / R_shunt,  P = (V_psu - V_shunt) * I,  V_psu = 5 V

(1) results/captures/idle_power_EdgeTPU/analog.csv: no GPIO edges -> time-weighted (trapezoid) mean over the
    whole capture, reported for R_shunt = 0.2 ohm (the value that reproduces the per-inference energies in
    data/compiled_characterization.json, see check below) and 0.1 ohm (bench_mark_sweep.py CLI default and
    the value find_idle_power() hard-codes).
(2) Between-inference power (GPIO low) in every results/captures/Img_Class_EdgeTPU/<model>/ capture at 0.2 ohm.
(3) Check: re-derive MobileNet V1 (1.0) energy/inference at 0.2 ohm and compare with the characterization json.
Writes results/reviewer_experiments/idle_power.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revsim import ROOT_DIR, RESULTS, MODEL_JSON

CAP = ROOT_DIR / 'results/captures'
V_PSU = 5.0


def power(df, r):
    vs = (df['Channel 1'] - df['Channel 2']).to_numpy()
    return (V_PSU - vs) * vs / r


def gpio_state(t_analog, dig):
    tg = dig['Time [s]'].to_numpy()
    s = dig['Channel 0'].to_numpy()
    idx = np.clip(np.searchsorted(tg, t_analog, side='right') - 1, 0, len(s) - 1)
    return s[idx]


def main():
    out = {'formula': 'P = (5 V - (Ch1-Ch2)) * (Ch1-Ch2) / R_shunt; time-weighted trapezoid mean'}
    a = pd.read_csv(CAP / 'idle_power_EdgeTPU/analog.csv')
    t = a['Time [s]'].to_numpy()
    out['idle_capture'] = {
        'n_samples': int(len(a)), 'duration_s': float(t[-1] - t[0]),
        'sample_period_s': float(np.median(np.diff(t))),
        'mean_v_shunt_mV': float((a['Channel 1'] - a['Channel 2']).mean() * 1e3),
        'digital_edges': int(len(pd.read_csv(CAP / 'idle_power_EdgeTPU/digital.csv')) - 2),
        'stored_idle_csv_W': float(pd.read_csv(CAP / 'idle_power_EdgeTPU/idle.csv').iloc[0, 0]),
    }
    for r in (0.2, 0.1):
        p = power(a, r)
        out['idle_capture'][f'mean_W_R{r}'] = float(np.trapezoid(p, t) / (t[-1] - t[0]))

    between = {}
    for d in sorted((CAP / 'Img_Class_EdgeTPU').iterdir()):
        an, dg = pd.read_csv(d / 'analog.csv'), pd.read_csv(d / 'digital.csv')
        st = gpio_state(an['Time [s]'].to_numpy(), dg)
        p = power(an, 0.2)
        between[d.name] = {'gpio_low_mean_W': float(p[st == 0].mean()), 'gpio_high_mean_W': float(p[st == 1].mean()),
                           'busy_frac': float((st == 1).mean())}
    out['between_inference_R0.2'] = between
    lows = [v['gpio_low_mean_W'] for v in between.values()]
    out['between_inference_R0.2_mean_W'] = float(np.mean(lows))
    out['between_inference_R0.2_range_W'] = [float(np.min(lows)), float(np.max(lows))]

    # check which shunt value the characterization energies used
    d = CAP / 'Img_Class_EdgeTPU/MobileNet V1 (1.0)'
    an, dg = pd.read_csv(d / 'analog.csv'), pd.read_csv(d / 'digital.csv')
    ta = an['Time [s]'].to_numpy()[1:-2]
    p = power(an, 0.2)[1:-2]
    tg, s = dg['Time [s]'].to_numpy()[1:-2], dg['Channel 0'].to_numpy()[1:-2]
    ri = np.where((s[1:] == 1) & (s[:-1] == 0))[0] + 1
    fi = np.where((s[1:] == 0) & (s[:-1] == 1))[0] + 1
    rise, fall = tg[ri], tg[fi]
    if fall[0] < rise[0]:
        fall = fall[1:]
    n = min(len(rise), len(fall))
    keep = (fall[:n] - rise[:n]) >= 1e-3
    rise, fall = rise[:n][keep], fall[:n][keep]
    E = [np.trapezoid(p[a0:b0], ta[a0:b0]) for a0, b0 in zip(np.searchsorted(ta, rise), np.searchsorted(ta, fall))
         if b0 - a0 >= 2]
    js = pd.read_json(MODEL_JSON)
    ref = float(js.loc[js['Model name'] == 'MobileNet V1 (1.0)', 'Energy per Inference (mJ)'].iloc[0])
    out['shunt_check'] = {'MobileNetV1_1.0_mJ_recomputed_R0.2': float(np.mean(E) * 1e3), 'json_mJ': ref}
    (RESULTS).mkdir(parents=True, exist_ok=True)
    (RESULTS / 'idle_power.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'between_inference_R0.2'}, indent=2))


if __name__ == '__main__':
    main()
