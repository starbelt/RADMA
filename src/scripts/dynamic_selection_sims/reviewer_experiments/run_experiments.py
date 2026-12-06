"""
Simulation variants for the reviewer experiments. Every variant runs RADMA through the unmodified
ContinuousSatSim.run_case_study() and, alongside it, all 36 library models as (i) static hysteresis baselines
and (ii) paced statics (single-model RADMA under the same b(t)); see revsim.py.

    python run_experiments.py --orbit SSO eLEO --variant base_free hyst_k1 fault eta0 acc_compress idle:0.55

Variants
  base_free     headline setup: free switching, greedy argmax rule
  hyst_k1       measured switching cost k=1, RADMA hysteresis policy, first load charged to everyone
  fault         base_free + kappa=0.6 from the start of the 2nd nodal period to the end
  eta0          base_free with eclipse_illumination_pct = 0
  acc_compress  base_free with a' = a_max - 0.5 (a_max - a)
  idle:<W>      base_free with payload idle draw P_idle*(1 - busy) whenever powered; RADMA/paced power-gate
                the payload in epochs they do not run and pay the idle draw out of b(t) (revsim.apply_idle_power)
  idle_on:<W>   TPU never power-gated (firmware behaviour): everyone pays P_idle*(1 - busy) in every epoch, incl.
                while latched off; P_idle is added to P_base so RADMA's b(t) accounts for it
Outputs: results/reviewer_experiments/sims/<orbit>/<variant>/{summary.json, compact.json[, radma_timeseries.csv,
epoch_inputs.npz]}
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from revsim import RevSim, ORBIT_CFG, RESULTS, compact, save_json, switching_table


def run_variant(orbit, variant):
    out_dir = RESULTS / 'sims' / orbit / variant.replace(':', '_')
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ORBIT_CFG[orbit]()
    cfg['switch_policy'] = 'greedy'
    events = None
    switching = None
    p_idle = 0.0
    p_idle_on = 0.0
    if variant.startswith('idle:'):
        p_idle = float(variant.split(':', 1)[1])
    if variant.startswith('idle_on:'):
        p_idle_on = float(variant.split(':', 1)[1])

    sim = RevSim(orbit, out_dir, p_idle_w=p_idle, log_paced=('Grid A1.25 D06',))
    names = sim.models['Model name'].tolist()
    sim.extra_static = names
    sim.paced_names = names

    if variant == 'base_free' or variant.startswith('idle:') or variant.startswith('idle_on:'):
        pass
    elif variant == 'hyst_k1':
        cfg['switch_policy'] = 'hysteresis'
        cfg['charge_initial_load'] = True
        switching = switching_table(sim, 1.0)
    elif variant == 'fault':
        period = sim.window_meta['nodal_period_s']
        events = [{'start': float(period), 'duration': 1e9, 'solar_scale': 0.6}]
    elif variant == 'eta0':
        cfg['eclipse_illumination_pct'] = 0.0
    elif variant == 'acc_compress':
        sim.compress_accuracy(0.5)
    else:
        raise SystemExit(f"unknown variant {variant}")

    if p_idle > 0:
        sim.apply_idle_power()   # e' = e - P_idle*tau; idle P_idle*dt charged per powered epoch (revsim.py)
    if p_idle_on > 0:
        # TPU never power-gated (firmware behaviour): every agent pays P_idle*(dt - n tau) in every epoch, also
        # while latched off or out of budget == P_idle added to the baseload (so RADMA's b(t) forecast includes
        # it) + marginal e' = e - P_idle tau for every agent
        sim.apply_idle_power(p_idle_on)
        cfg['system_baseload_mw'] = cfg['system_baseload_mw'] + 1000.0 * p_idle_on

    t0 = time.time()
    logs, summary = sim.run(f"{orbit}_{variant.replace(':', '_')}", cfg, events=events, switching=switching,
                            summary_path=out_dir / 'summary.json')
    c = compact(sim, summary)
    c['variant'] = variant
    c['p_idle_w'] = p_idle or p_idle_on
    c['idle_mode'] = 'always_on' if p_idle_on > 0 else ('gated' if p_idle > 0 else None)
    c['wall_s'] = time.time() - t0
    if variant == 'acc_compress':
        c['accuracy_map'] = dict(zip(sim.models['Model name'], sim.models['acc_decimal'].round(6)))
    if p_idle > 0 or p_idle_on > 0:
        c['eng_j_effective'] = dict(zip(sim.models['Model name'], sim.models['eng_j'].round(8)))
    save_json(c, out_dir / 'compact.json')

    # per-epoch traces for the LP / trace analyses
    ts = pd.DataFrame({k: logs[k] for k in ('time_rel', 'battery_wh', 'throughput_infs', 'model_name',
                                             'avg_accuracy', 'is_lit', 'demand_infs', 'alt_km', 'step_budget_j',
                                             'state', 'cum_correct', 'switch_energy_j')})
    pac = sim._paced.get('Grid A1.25 D06')
    if pac and pac['battery_log']:
        ts['paced_A125_D06_battery_wh'] = np.array(pac['battery_log']) / 3600.0
    st = sim.last_naive_states.get('S|Grid A1.25 D06')
    if st:
        ts['static_A125_D06_battery_wh'] = st['logs_battery_wh']
    ts.to_csv(out_dir / 'radma_timeseries.csv', index=False)
    np.savez(out_dir / 'epoch_inputs.npz', env_j=np.array(sim.env_log), demand=np.array(sim.demand_log),
             is_lit=np.array(sim.lit_log), blocked=np.array(sim.blocked_log),
             e0_j=cfg['battery_capacity_wh'] * 3600.0 * cfg['initial_charge_pct'],
             cap_j=cfg['battery_capacity_wh'] * 3600.0,
             edis_j=cfg['battery_capacity_wh'] * 3600.0 * cfg['compute_disable_pct'], dt=cfg['sim_dt_s'])
    r = c['radma']
    print(f"[{orbit} {variant}] RADMA {r['cum_correct_infs']:.1f} served {r['demand_served_frac']:.4f} | "
          f"best static {c['best_static']} | best paced {c['best_paced']} | "
          f"paced check diff {c['paced_check_max_abs_diff_vs_process_dynamic_step']:.3g} | {c['wall_s']:.0f}s")
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orbit', nargs='+', default=['SSO', 'eLEO'])
    ap.add_argument('--variant', nargs='+', default=['base_free'])
    args = ap.parse_args()
    for orbit in args.orbit:
        for v in args.variant:
            run_variant(orbit, v)


if __name__ == '__main__':
    main()
