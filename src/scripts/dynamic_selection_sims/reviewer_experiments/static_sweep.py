"""
Which static model is best? Sweeps all 36 library models as static hysteresis baselines (hard cap, latch off
below 45% SoC, re-enable above 65%) and ranks them, (1) in the current simulator under several workload/baseline
model settings, to attribute any ranking change to a specific simulator change, and (2) in the committed
simulator version at git HEAD (exported with `git show` into a temporary directory and run unmodified apart from
disabling its plots).

    python static_sweep.py            -> results/reviewer_experiments/static_sweep.json

Current-simulator settings (all with 3 orbits, free switching i.e. statics preloaded):
  current          : window=periods, ground_speed_mode=surface (R_E/|r|), tile_count_mode=ceil (361), baseline=paper
  speed_orbital    : current but ground_speed_mode='orbital' (no R_E/|r| factor)
  tiles_continuous : current but tile_count_mode='continuous' ((R/D)^2 = 334.4 tiles)
  baseline_legacy  : current but baseline_mode='legacy'
  window_perigee   : current but window='perigee_passes'
  legacy_all       : window_perigee + all three legacy model switches (README: reproduces the pre-journal numbers)
The first-load-charged sweep (k=1) is in sims/<orbit>/hyst_k1/compact.json (run_experiments.py).
"""
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from revsim import RevSim, ORBIT_CFG, RESULTS, ROOT_DIR, STK_DIR, MODEL_JSON, compact

SETTINGS = {
    'current': ({}, 'periods'),
    'speed_orbital': ({'ground_speed_mode': 'orbital'}, 'periods'),
    'tiles_continuous': ({'tile_count_mode': 'continuous'}, 'periods'),
    'baseline_legacy': ({'baseline_mode': 'legacy'}, 'periods'),
    'window_perigee': ({}, 'perigee_passes'),
    'legacy_all': ({'ground_speed_mode': 'orbital', 'tile_count_mode': 'continuous', 'baseline_mode': 'legacy'},
                   'perigee_passes'),
}


def rank(static, r_total):
    rows = sorted(static.items(), key=lambda kv: -kv[1]['cum_correct_infs'])
    out = []
    for k, (n, b) in enumerate(rows, 1):
        out.append({'rank': k, 'model': n, 'correct_infs': b['cum_correct_infs'],
                    'radma_gain_pct': (r_total - b['cum_correct_infs']) / b['cum_correct_infs'] * 100
                    if b['cum_correct_infs'] > 0 else None,
                    'shutdown_s': b.get('shutdown_s'), 'min_soc_frac': b.get('min_soc_frac'),
                    'time_below_disable_s': b.get('time_below_disable_s'),
                    'demand_served_frac': b.get('demand_served_frac')})
    return out


def run_current(orbit, setting):
    over, window = SETTINGS[setting]
    out_dir = RESULTS / 'static_sweep' / orbit / setting
    sim = RevSim(orbit, out_dir, window=window)
    sim.extra_static = sim.models['Model name'].tolist()
    cfg = ORBIT_CFG[orbit]()
    cfg.update(over)
    logs, summ = sim.run(f'{orbit}_{setting}', cfg)
    c = compact(sim, summ)
    r = c['radma']['cum_correct_infs']
    return {'radma_correct_infs': r, 'duration_s': c['duration_s'], 'ranking': rank(c['static'], r)}


def run_head(orbit):
    """Committed simulator (git HEAD) with every model injected as an extra static baseline."""
    # HEAD's module does sys.path.insert(0, parents[5]) at import, so it needs a deep enough directory
    tmp = Path(tempfile.mkdtemp(prefix='radma_head_sim_')) / 'a' / 'b' / 'c' / 'd' / 'e'
    tmp.mkdir(parents=True)
    rev = subprocess.run(['git', '-C', str(ROOT_DIR), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                         check=True).stdout.strip()
    for f in ('selection_case_studies.py', 'stk_utils.py', 'plotting_utils.py'):
        src = subprocess.run(['git', '-C', str(ROOT_DIR), 'show', f'HEAD:src/scripts/dynamic_selection_sims/{f}'],
                             capture_output=True, text=True, check=True).stdout
        (tmp / f).write_text(src)
    saved = {m: sys.modules.pop(m) for m in ('selection_case_studies', 'stk_utils', 'plotting_utils')
             if m in sys.modules}
    sys.path.insert(0, str(tmp))
    try:
        mod = importlib.import_module('selection_case_studies')
        for name in dir(mod):
            if name.startswith('plot_'):
                setattr(mod, name, lambda *a, **k: None)

        class HeadSweep(mod.ContinuousSatSim):
            def _process_naive_step(self, naive_states, env, infs, dt, blocked, ldis, len_, cap):
                if not getattr(self, '_added', False):
                    for n in self.models['Model name']:
                        m = self.models[self.models['Model name'] == n].iloc[0]
                        naive_states[f'S|{n}'] = {'battery_j': naive_states['True_Naive']['battery_j'],
                                                  'recharging': False, 'total_correct': 0.0, 'model': m,
                                                  'power_w': m['eng_j'] / m['lat_s'], 'ips': 1.0 / m['lat_s'],
                                                  'logs_battery_wh': [], 'logs_cum_correct': []}
                    self._added = True
                    self._ns = naive_states
                super()._process_naive_step(naive_states, env, infs, dt, blocked, ldis, len_, cap)

        sim = HeadSweep(STK_DIR, MODEL_JSON, tmp / 'out', sat_prefix=orbit, num_orbits=3)
        # same orbit parameters as HEAD's SSO_Cases.py / eLEO_Cases.py; keys HEAD does not read are ignored by it
        cfg = ORBIT_CFG[orbit]()
        logs = sim.run_case_study(f'{orbit}_HEAD', config_overrides=cfg)
        r = float(logs['cum_correct'][-1])
        cap = cfg['battery_capacity_wh'] * 3600.0
        ldis = cap * cfg['compute_disable_pct']
        static = {}
        for k, ns in sim._ns.items():
            if not k.startswith('S|'):
                continue
            batt = np.array(ns['logs_battery_wh']) * 3600.0
            static[k[2:]] = {'cum_correct_infs': float(ns['total_correct']), 'min_soc_frac': float(batt.min() / cap),
                             'time_below_disable_s': float((batt < ldis).sum())}
        return {'git_rev': rev, 'radma_correct_infs': r, 'n_epochs': len(logs['cum_correct']),
                'ranking': rank(static, r)}
    finally:
        sys.path.remove(str(tmp))
        for m in ('selection_case_studies', 'stk_utils', 'plotting_utils'):
            sys.modules.pop(m, None)
        sys.modules.update(saved)


def main():
    out = {}
    for orbit in ('SSO', 'eLEO'):
        out[orbit] = {s: run_current(orbit, s) for s in SETTINGS}
        out[orbit]['git_HEAD_simulator'] = run_head(orbit)
        hk = json.loads((RESULTS / 'sims' / orbit / 'hyst_k1' / 'compact.json').read_text())
        out[orbit]['current_first_load_charged_k1'] = {
            'radma_hysteresis_k1_correct_infs': hk['radma']['cum_correct_infs'],
            'ranking': rank(hk['static'], hk['radma']['cum_correct_infs'])}
    (RESULTS / 'static_sweep.json').write_text(json.dumps(out, indent=2) + '\n')
    for orbit, d in out.items():
        for s, v in d.items():
            top = ', '.join(f"{r['model']} {r['correct_infs']:.0f}" for r in v['ranking'][:5])
            pos = {r['model']: r['rank'] for r in v['ranking']}
            print(f"{orbit:5s} {s:30s} RADMA {v.get('radma_correct_infs', v.get('radma_hysteresis_k1_correct_infs')):.0f} | "
                  f"rank A1.25D06={pos['Grid A1.25 D06']} A0.75D02={pos['Grid A0.75 D02']} | top5: {top}")


if __name__ == '__main__':
    main()
