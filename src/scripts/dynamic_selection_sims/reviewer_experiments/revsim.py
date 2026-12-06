"""
Reviewer-experiment wrapper around ContinuousSatSim (selection_case_studies.py). Nothing in the parent
directory is modified: RevSim subclasses the simulator and only hooks two methods that run_case_study()
already calls once per epoch:

  * _get_step_conditions  -> stashes the epoch's arguments/results so that additional agents can compute
                             their own eclipse-horizon budget b(t) from *their own* battery state with the
                             unmodified parent implementation;
  * _process_naive_step   -> (1) adds every model of the library as an extra static (hysteresis) baseline,
                             (2) steps "paced static" agents (single-model RADMA: n = min(dt/tau, b/e, N) with
                             the same b(t) rule and the same E_dis/E_en latch RADMA uses), and
                             (3) optionally charges payload idle power while powered (idle-power experiment).
  * _process_dynamic_step -> only when p_idle_w > 0: RADMA pays the idle draw out of its own budget b(t) and
                             power-gates the payload in epochs where it does not run (see apply_idle_power).

RADMA itself always runs through the unmodified run_case_study() code path.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('SOURCE_DATE_EPOCH', '0')

HERE = Path(__file__).resolve().parent
SIM_DIR = HERE.parent
sys.path.insert(0, str(SIM_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from selection_case_studies import ContinuousSatSim, ROOT_DIR, write_summary_json  # noqa: E402
from switching_costs import load_switching_costs  # noqa: E402

RESULTS = ROOT_DIR / 'results' / 'reviewer_experiments'
MODEL_JSON = ROOT_DIR / 'data/compiled_characterization.json'
STK_DIR = ROOT_DIR / 'data/stk'
SWITCHING_JSON = ROOT_DIR / 'model_switching_results.json'
MODEL_DIR = ROOT_DIR / 'data/models/coral_target'

ORBIT_CFG = {'eLEO': ContinuousSatSim.get_eleo_config, 'SSO': ContinuousSatSim.get_sso_config}

STATES = ('active', 'blind', 'blocked', 'recharge_lock', 'no_budget', 'switching')


def _new_agent(model, battery_j):
    return {
        'model': model, 'name': model['Model name'],
        'acc': float(model['acc_decimal']), 'lat': float(model['lat_s']), 'eng': float(model['eng_j']),
        'battery_j': battery_j, 'recharging': False, 'total_correct': 0.0, 'processed': 0.0,
        'state_s': {s: 0.0 for s in STATES}, 'min_battery_j': np.inf, 'time_below_disable_s': 0.0,
        't_first_below_disable_s': None, 't_first_lock_s': None, 'energy_limited_s': 0.0,
        'load_energy_j': 0.0, 'battery_log': [],
    }


class RevSim(ContinuousSatSim):
    def __init__(self, orbit, out_dir, extra_static=None, paced=None, p_idle_w=0.0, log_paced=(),
                 check_paced_model='Grid A1.25 D06', num_orbits=3, window='periods'):
        super().__init__(STK_DIR, MODEL_JSON, out_dir, sat_prefix=orbit, num_orbits=num_orbits, window=window)
        self.extra_static = list(extra_static or [])
        self.paced_names = list(paced or [])
        self.p_idle_w = float(p_idle_w)
        self.log_paced = set(log_paced)
        self.check_paced_model = check_paced_model
        self._reset_hooks()

    def _reset_hooks(self):
        self._stash = None
        self._paced = None
        self._extras_added = False
        self.env_log, self.demand_log, self.lit_log, self.blocked_log = [], [], [], []
        self.paced_check_max_abs_diff = 0.0

    # ---- model-table manipulation (no files touched) -------------------------------------------------
    def _refresh_derived(self):
        m = self.models
        m['correct_infs_per_sec'] = (1.0 / m['lat_s']) * m['acc_decimal']
        m['correct_infs_per_joule'] = (1.0 / m['eng_j']) * m['acc_decimal']

    def compress_accuracy(self, factor=0.5):
        """a' = a_max - factor * (a_max - a) over the loaded library."""
        a = self.models['acc_decimal']
        a_max = a.max()
        self.models['acc_orig'] = a
        self.models['acc_decimal'] = a_max - factor * (a_max - a)
        self._refresh_derived()

    def apply_idle_power(self, p_idle_w=None):
        """
        Idle draw P_idle * (dt - sum n_i tau_i) whenever the payload is powered in an epoch. Written as
        P_idle * dt + n_i * e_i' with the marginal per-inference energy e_i' = e_i - P_idle * tau_i (e_i is total
        board energy over the inference window, idle included, so e_i' > 0). Every agent uses e_i'.
          * static baselines: powered unless latched off (recharge lock) -> pay P_idle*dt + n e'
          * RADMA / paced: the payload is powered only in epochs where it runs; it then pays P_idle*dt + n e' out
            of b(t): n_i = min(dt/tau_i, (b - P_idle dt)/e_i', N), argmax a_i n_i; if b <= P_idle dt it stays off.
            b(t) itself (selection_case_studies._get_step_conditions) is unchanged: P_base stays 0.2 W.
        """
        p = self.p_idle_w if p_idle_w is None else p_idle_w
        self.models['eng_j_orig'] = self.models['eng_j']
        self.models['eng_j'] = self.models['eng_j'] - p * self.models['lat_s']
        assert (self.models['eng_j'] > 0).all(), "P_idle exceeds some model's active power"
        self._refresh_derived()

    # ---- hooks --------------------------------------------------------------------------------------
    def _get_step_conditions(self, t_rel, t_abs, dt, row, cfg, events, current_battery_j, limit_disable_j,
                             limit_enable_j):
        out = super()._get_step_conditions(t_rel, t_abs, dt, row, cfg, events, current_battery_j,
                                           limit_disable_j, limit_enable_j)
        rowd = row.to_dict()
        self._stash = (t_rel, t_abs, dt, rowd, cfg, events, limit_disable_j, limit_enable_j)
        env_j, base_w, infs, budget, blocked = out
        self.env_log.append(env_j)
        self.demand_log.append(infs)
        self.lit_log.append(rowd['is_lit'])
        self.blocked_log.append(blocked)
        return out

    def _add_extra_statics(self, naive_states, cfg, switching, battery_cap_j):
        preloaded = switching is None or not cfg['charge_initial_load']
        for name in self.extra_static:
            model = self.models[self.models['Model name'] == name].iloc[0]
            naive_states[f"S|{name}"] = {
                'battery_j': battery_cap_j * cfg['initial_charge_pct'],
                'recharging': False,
                'total_correct': 0.0,
                'model': model,
                'power_w': model['eng_j'] / model['lat_s'],
                'ips': 1.0 / model['lat_s'],
                'logs_battery_wh': [],
                'logs_cum_correct': [],
                'stats': self._new_run_stats(),
                **self._new_load_state(loaded=model['Model name'] if preloaded else None),
            }
        self._paced = {}
        for name in self.paced_names:
            model = self.models[self.models['Model name'] == name].iloc[0]
            ag = _new_agent(model, battery_cap_j * cfg['initial_charge_pct'])
            ag.update(self._new_load_state(loaded=name if preloaded else None))
            ag['mv'] = {'names': [name], 'acc': np.array([ag['acc']]), 'lat': np.array([ag['lat']]),
                        'eng': np.array([ag['eng']]), 'idx': {name: 0}}
            ag['df'] = self.models[self.models['Model name'] == name].copy()
            self._paced[name] = ag
        self._extras_added = True

    def _process_naive_step(self, naive_states, env_energy_j, infs_for_sec, dt, cpu_blocked, limit_disable_j,
                            limit_enable_j, bat_cap_j, switching=None, t_rel=0.0, baseline_mode='paper'):
        cfg = self._stash[4]
        if not self._extras_added:
            self._add_extra_statics(naive_states, cfg, switching, bat_cap_j)

        if self.p_idle_w <= 0:
            super()._process_naive_step(naive_states, env_energy_j, infs_for_sec, dt, cpu_blocked, limit_disable_j,
                                        limit_enable_j, bat_cap_j, switching=switching, t_rel=t_rel,
                                        baseline_mode=baseline_mode)
        else:
            # the payload draws P_idle*dt (plus n*e' through the modified e) unless latched off / blocked;
            # the latch is evaluated with the parent's own rule before the step
            for name, ns in naive_states.items():
                rech = ns['recharging']
                if ns['battery_j'] < limit_disable_j:
                    rech = True
                elif rech and ns['battery_j'] > limit_enable_j:
                    rech = False
                env_i = env_energy_j - (0.0 if (rech or cpu_blocked) else self.p_idle_w * dt)
                super()._process_naive_step({name: ns}, env_i, infs_for_sec, dt, cpu_blocked, limit_disable_j,
                                            limit_enable_j, bat_cap_j, switching=switching, t_rel=t_rel,
                                            baseline_mode=baseline_mode)

        self._step_paced(env_energy_j, infs_for_sec, dt, cpu_blocked, limit_disable_j, limit_enable_j, bat_cap_j,
                         switching, t_rel)

    def _step_paced(self, env_energy_j, infs, dt, cpu_blocked, ldis, len_, cap, switching, t_rel):
        t_rel_s, t_abs, dt_s, rowd, cfg, events, _, _ = self._stash
        for name, ag in self._paced.items():
            # same latch as RADMA (run_case_study), evaluated at the top of the epoch
            if ag['battery_j'] < ldis:
                ag['recharging'] = True
            elif ag['recharging'] and ag['battery_j'] > len_:
                ag['recharging'] = False
            if ag['recharging'] and ag['t_first_lock_s'] is None:
                ag['t_first_lock_s'] = t_rel
            # the agent's own eclipse-horizon budget from the unmodified parent implementation
            env_a, _, infs_a, budget, blocked = ContinuousSatSim._get_step_conditions(
                self, t_rel_s, t_abs, dt_s, rowd, cfg, events, ag['battery_j'], ldis, len_)
            load_j = 0.0
            idle_j = self.p_idle_w * dt
            if switching is None:
                # single-model _process_dynamic_step (with idle: pay P_idle*dt out of b, else stay off)
                budget_n = budget - idle_j
                if infs_a <= 0:
                    state, n = 'blind', 0.0
                elif blocked:
                    state, n = 'blocked', 0.0
                elif ag['recharging'] or budget_n <= 1e-6:
                    state, n = ('recharge_lock' if ag['recharging'] else 'no_budget'), 0.0
                else:
                    budget = budget_n
                    n_t, n_e = dt / ag['lat'], budget / ag['eng']
                    n = min(infs_a, n_t, n_e)
                    state = 'active'
                    if n_e < min(infs_a, n_t):
                        ag['energy_limited_s'] += dt
                if name == self.check_paced_model and self.p_idle_w <= 0:
                    res = self._process_dynamic_step(ag['df'], infs_a, budget, dt, blocked, ag['recharging'])
                    self.paced_check_max_abs_diff = max(self.paced_check_max_abs_diff, abs(res[2] - n))
                proc_j = n * ag['eng'] + (idle_j if state == 'active' else 0.0)
            else:
                res = self._process_switching_step(ag['mv'], infs_a, budget, dt, blocked, ag['recharging'], ag,
                                                   switching, cfg, ag['battery_j'], ldis, env_a, None)
                n, proc_j, load_j, state = res[2], res[3], res[7], res[8]
                if res[4].get('energy', 0.0) > 0:
                    ag['energy_limited_s'] += dt
            ag['battery_j'] = float(np.clip(ag['battery_j'] - proc_j - load_j + env_a, 0, cap))
            ag['total_correct'] += n * ag['acc']
            ag['processed'] += n
            ag['load_energy_j'] += load_j
            ag['state_s'][state] += dt
            ag['min_battery_j'] = min(ag['min_battery_j'], ag['battery_j'])
            if ag['battery_j'] < ldis:
                ag['time_below_disable_s'] += dt
                if ag['t_first_below_disable_s'] is None:
                    ag['t_first_below_disable_s'] = t_rel
            if name in self.log_paced:
                ag['battery_log'].append(ag['battery_j'])

    def _process_dynamic_step(self, viable_models, infs_for_sec, step_budget_j, dt, cpu_blocked, dynamic_recharging):
        if self.p_idle_w <= 0:
            return super()._process_dynamic_step(viable_models, infs_for_sec, step_budget_j, dt, cpu_blocked,
                                                 dynamic_recharging)
        idle_j = self.p_idle_w * dt
        budget_n = step_budget_j - idle_j
        if infs_for_sec > 0 and not cpu_blocked and not dynamic_recharging and budget_n <= 1e-6:
            # cannot afford to power the payload this epoch -> stays off (reported as no_budget)
            return ("recharge", 0.0, 0.0, 0.0, {'power': infs_for_sec, 'time': 0.0, 'energy': 0.0}, 0.0, 0.0)
        out = super()._process_dynamic_step(viable_models, infs_for_sec, budget_n, dt, cpu_blocked,
                                            dynamic_recharging)
        if out[2] > 0:
            out = out[:3] + (out[3] + idle_j,) + out[4:]
        return out

    # ---- run ----------------------------------------------------------------------------------------
    def run(self, case_name, cfg, events=None, switching=None, summary_path=None):
        self._reset_hooks()
        logs = self.run_case_study(case_name, config_overrides=cfg, events=events, switching=switching,
                                   make_plots=False, summary_path=summary_path)
        return logs, self.last_summary


def agent_block(ag, total_demand, cap_j, r_total):
    return {
        'model': ag['name'],
        'cum_correct_infs': ag['total_correct'],
        'processed_infs': ag['processed'],
        'demand_served_frac': ag['processed'] / total_demand,
        'time_in_state_s': dict(ag['state_s']),
        'shutdown_s': ag['state_s']['recharge_lock'],
        'no_budget_s': ag['state_s']['no_budget'],
        'energy_limited_active_s': ag['energy_limited_s'],
        'min_soc_frac': ag['min_battery_j'] / cap_j,
        'time_below_disable_s': ag['time_below_disable_s'],
        't_first_below_disable_s': ag['t_first_below_disable_s'],
        't_first_recharge_lock_s': ag['t_first_lock_s'],
        'load_energy_j': ag['load_energy_j'],
        'radma_improvement_pct': (r_total - ag['total_correct']) / ag['total_correct'] * 100.0
        if ag['total_correct'] > 0 else None,
    }


def static_block(b):
    return {
        'model': b['model'],
        'cum_correct_infs': b['cum_correct_infs'],
        'processed_infs': b['processed_infs'],
        'demand_served_frac': b['demand_served_frac'],
        'time_in_state_s': b['time_in_state_s'],
        'shutdown_s': b['time_in_state_s']['recharge_lock'],
        'min_soc_frac': b['min_soc_frac'],
        'time_below_disable_s': b['time_below_disable_s'],
        't_first_below_disable_s': b['t_first_below_disable_s'],
        't_first_recharge_lock_s': b['t_first_recharge_lock_s'],
        'radma_improvement_pct': b['radma_improvement_pct'],
    }


def compact(sim, summary):
    """RADMA + all-36 static + all-36 paced blocks in one dict."""
    cfg = summary['config']
    cap_j = cfg['battery_capacity_wh'] * 3600.0
    r = summary['radma']
    r_total = r['cum_correct_infs']
    out = {
        'case_name': summary['case_name'],
        'total_demand_infs': summary['total_demand_infs'],
        'duration_s': summary['sim']['duration_s'],
        'n_epochs': summary['sim']['n_epochs'],
        'window': summary['sim']['window'],
        'events': summary['events'],
        'config': cfg,
        'radma': {k: r[k] for k in ('cum_correct_infs', 'processed_infs', 'demand_served_frac', 'time_in_state_s',
                                    'min_soc_frac', 'time_below_disable_s', 't_first_recharge_lock_s',
                                    'model_loads', 'model_selection_changes', 'switch_time_total_s',
                                    'switch_energy_total_j', 'model_utilization_pct')},
        'baselines_by_role': {k: static_block(b) | {'role': k} for k, b in summary['baselines'].items()
                              if not k.startswith('S|')},
        'static': {k[2:]: static_block(b) for k, b in summary['baselines'].items() if k.startswith('S|')},
        'paced': {n: agent_block(ag, summary['total_demand_infs'], cap_j, r_total) for n, ag in sim._paced.items()},
        'paced_check_max_abs_diff_vs_process_dynamic_step': sim.paced_check_max_abs_diff,
    }
    out['radma']['shutdown_s'] = r['time_in_state_s']['recharge_lock']
    best_s = max(out['static'].values(), key=lambda b: b['cum_correct_infs']) if out['static'] else None
    best_p = max(out['paced'].values(), key=lambda b: b['cum_correct_infs']) if out['paced'] else None
    out['best_static'] = best_s and {'model': best_s['model'], 'cum_correct_infs': best_s['cum_correct_infs'],
                                     'radma_improvement_pct': best_s['radma_improvement_pct']}
    out['best_paced'] = best_p and {'model': best_p['model'], 'cum_correct_infs': best_p['cum_correct_infs'],
                                    'radma_improvement_pct': best_p['radma_improvement_pct']}
    out['paced_any_shutdown'] = {n: b['shutdown_s'] for n, b in out['paced'].items() if b['shutdown_s'] > 0}
    out['paced_any_below_disable'] = {n: b['time_below_disable_s'] for n, b in out['paced'].items()
                                      if b['time_below_disable_s'] > 0}
    return out


def switching_table(sim, mult=1.0):
    return load_switching_costs(SWITCHING_JSON, sim.models['Model name'].tolist(), model_dir=MODEL_DIR,
                                multiplier=mult)


def save_json(obj, path):
    write_summary_json(obj, path)
