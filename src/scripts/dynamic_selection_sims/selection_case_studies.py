## selection_case_studies.py

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

from stk_utils import load_orbit_data, interpolate_orbit
from plotting_utils import *

current_file = Path(__file__).resolve()
project_root = None
for parent in current_file.parents:
    if parent.name == "CoralGUI":
        project_root = parent
        break

if project_root:
    sys.path.insert(0, str(project_root))
else:
    
    sys.path.insert(0, str(current_file.parents[5]))

# src/scripts, so utils.path_utils resolves the repo root regardless of the working directory
sys.path.insert(0, str(current_file.parents[1]))
try:
    from utils.path_utils import get_repo_root
    ROOT_DIR = get_repo_root()
except (ImportError, FileNotFoundError):
    ROOT_DIR = Path(".").resolve()

def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _to_jsonable(obj):
    # numpy scalars/arrays and inf/nan -> plain JSON types (inf/nan become null)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_summary_json(summary, path):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(summary), indent=2) + "\n")


class ContinuousSatSim:
    BASE_SYSTEM = {
        'pixel_pitch_um': 3.45,
        'sensor_res': 4096,
        'tpu_dim': 224,
        'system_baseload_mw': 200.0,
        'sim_dt_s': 1.0,
        
        'alt_threshold_km': 2000.0,
        'low_alt_target_km': 1.0,
        'low_alt_min_px': 5,
        'high_alt_target_km': 200.0, 
        'high_alt_min_px': 2,        
        
        'initial_charge_pct': 0.451,
        'compute_enable_pct': 0.65,
        'compute_disable_pct': 0.45,
        
        'budget_horizon_frames': 3,
        'eclipse_illumination_pct': 0.05, 
        
        'hard_min_infs': 0.0,
        'hard_min_infj': 0.0,

        # workload / baseline model (see continuous_dynamic.md). The 'legacy' alternatives reproduce the
        # pre-journal simulator: horizontal speed at orbit radius, fractional (R/D)^2 tiles, and static
        # baselines limited by E - E_dis (no current-epoch solar) that latch off as soon as energy binds.
        'earth_radius_km': 6378.137,        # WGS-84 equatorial radius (STK's a = R_E + h convention)
        'ground_speed_mode': 'surface',     # 'surface': |v - (v.r)r| * R_E/|r|  |  'orbital' (legacy)
        'tile_count_mode': 'ceil',          # 'ceil': ceil(R/D_in)^2 = 361  |  'continuous' (legacy): (R/D_in)^2
        'baseline_mode': 'paper',           # 'paper' | 'legacy'

        # model switching policy (see continuous_dynamic.md, section 7). 'greedy' is the original
        # per-epoch argmax rule; switching *costs* are only charged when run_case_study() is given
        # a switching table (see switching_costs.py).
        'switch_policy': 'greedy',          # 'greedy' | 'breakeven' | 'hysteresis'
        'breakeven_margin': 1.0,            # switch iff margin * T_be < T_pred
        'breakeven_lookahead_s': 6000.0,    # cap on the trajectory lookahead used for T_pred
        'breakeven_stay': 'pairwise',       # T_pred = time until C_j <= C_i ('pairwise') or until j is no longer the argmax ('argmax')
        'switch_hysteresis_frac': 0.05,     # 'hysteresis': required relative gain C_j/C_i - 1
        'switch_min_dwell_s': 30.0,         # 'hysteresis': minimum residence before switching away
        'charge_initial_load': True,        # charge the first load (RADMA and every static baseline)
    }

    @staticmethod
    def get_heo_config():
        cfg = ContinuousSatSim.BASE_SYSTEM.copy()
        cfg.update({
            'focal_length_mm': 300.0,
            'battery_capacity_wh': 2.0,
            'solar_generation_mw': 1500.0, 
            'alt_threshold_km': 5000.0,    
            'low_alt_target_km': 0.5,      
        })
        return cfg

    @staticmethod
    def get_sso_config():
        cfg = ContinuousSatSim.BASE_SYSTEM.copy()
        cfg.update({
            'focal_length_mm': 85.0,
            'battery_capacity_wh': 1.5,
            'solar_generation_mw': 1000.0, 
        })
        return cfg

    @staticmethod
    def get_eleo_config():
        # same values as eLEO_Cases.py: elliptical LEO (200 x 600 km), 2.2 um pitch, 1.8 W peak solar
        cfg = ContinuousSatSim.get_sso_config()
        cfg.update({
            'focal_length_mm': 85.0,
            'pixel_pitch_um': 2.2,
            'sensor_res': 4096,
            'tpu_dim': 224,
            'alt_threshold_km': 600.0,
            'low_alt_target_km': 200.0,
            'high_alt_target_km': 600.0,
            'battery_capacity_wh': 1.5,
            'solar_generation_mw': 1800.0,
        })
        return cfg

    def __init__(self, orbit_data_path, model_json_path, output_dir, sat_prefix='HEO', num_orbits=1, model_source='Custom',
                 window='periods'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sat_prefix = sat_prefix
        self.num_orbits = num_orbits
        self.model_source = model_source
        
        print(f"--- loading models (source={model_source}) & orbit data for {sat_prefix} ---")
        self.models = self._load_models(model_json_path, model_source)
        self.window = window
        self.raw_orbit, self.sunlight_intervals = load_orbit_data(orbit_data_path, sat_prefix, num_orbits, window=window)
        self.window_meta = dict(self.raw_orbit.attrs.get('window', {}))
        
    def _load_models(self, json_path, source_filter):
        if not Path(json_path).exists():
            raise FileNotFoundError(f"model json not found at: {json_path}")
        df = pd.read_json(json_path)
        if df.empty: raise ValueError("model data json is empty")

        if 'Source' in df.columns and source_filter is not None:
            df = df[df['Source'] == source_filter].copy()

        df['acc_decimal'] = df['Top-1 Accuracy'] / 100.0
        df['lat_s'] = df['Measured Inference Time (ms)'] / 1000.0
        df['eng_j'] = df['Energy per Inference (mJ)'] / 1000.0
        
        df['correct_infs_per_sec'] = (1.0 / df['lat_s']) * df['acc_decimal']
        df['correct_infs_per_joule'] = (1.0 / df['eng_j']) * df['acc_decimal']
        
        return df

    def _select_model(self, viable_models, energy_budget_j, time_budget_s, total_inferences):
        if energy_budget_j <= 0 or time_budget_s <= 0: 
            return None, "depleted"
        
        max_time_infs = time_budget_s / viable_models['lat_s']
        max_eng_infs = energy_budget_j / viable_models['eng_j']
        
        infs_possible = np.minimum(max_time_infs, max_eng_infs)
        usable_infs = np.minimum(infs_possible, total_inferences)
        
        expected_correct = usable_infs * viable_models['acc_decimal']
        
        best_idx = expected_correct.idxmax()
        best_model = viable_models.loc[best_idx]
        
        reason = "clears_frame" if infs_possible[best_idx] >= total_inferences else "partial_frame"
        
        return best_model, reason
        

    def _get_step_conditions(self, t_rel, t_abs, dt, row, cfg, events, current_battery_j, limit_disable_j, limit_enable_j):
        disturb_power_w = 0.0
        extra_demand_ips = 0.0
        cpu_blocked = False
        solar_scale = 1.0 

        if events:
            for e in events:
                if e['start'] <= t_rel < (e['start'] + e['duration']):
                    disturb_power_w += e.get('power_w', 0.0)
                    extra_demand_ips += e.get('extra_demand_ips', 0.0)
                    solar_scale *= e.get('solar_scale', 1.0)  
                    if e.get('blocked', False): cpu_blocked = True

        eclipse_pct = cfg.get('eclipse_illumination_pct', 0.0)
        effective_light = row['is_lit'] + (1.0 - row['is_lit']) * eclipse_pct
        
        solar_w = (cfg['solar_generation_mw'] / 1000.0) * effective_light * solar_scale
        base_w = (cfg['system_baseload_mw'] / 1000.0) + disturb_power_w
        env_energy_j = (solar_w - base_w) * dt 
        
        infs_for_this_second = (row['demand_infs_per_sec'] + extra_demand_ips) * dt
        battery_cap_j = cfg['battery_capacity_wh'] * 3600.0
        
        t_rem = max(dt, row['phase_end_time'] - t_abs)
        eclipse_solar_w = (cfg['solar_generation_mw'] / 1000.0) * eclipse_pct * solar_scale

        if row['is_lit'] > 0.5:
            # Sunlight: Target the end of the NEXT eclipse
            t_eclipse = row['next_eclipse_duration_s']
            T_horizon = max(dt, t_rem + t_eclipse)
            future_gen_j = (solar_w * t_rem) + (eclipse_solar_w * t_eclipse)
            
            # In sunlight, we have a long horizon, use the standard 2% safety buffer
            dynamic_safe_disable_j = limit_disable_j * 1.02
        else:
            # Eclipse: Target the end of the CURRENT eclipse
            T_horizon = max(dt, t_rem)
            future_gen_j = solar_w * t_rem
            
            # --- THE FIX: Margin Relaxation ---
            # As the horizon collapses in the final seconds of the eclipse, the math becomes 
            # infinitely sensitive to tiny quantization errors from chunky model energy costs.
            # We smoothly relax the safety buffer from 2% down to 0.5% in the final 60 seconds 
            # to absorb these floating-point errors without instantly zeroing the budget.
            if T_horizon < 60.0:
                relax_factor = T_horizon / 60.0
                dynamic_safe_disable_j = limit_disable_j * (1.005 + 0.015 * relax_factor)
            else:
                dynamic_safe_disable_j = limit_disable_j * 1.02

        future_base_j = base_w * T_horizon

        # Pure physics: available energy over the horizon using the dynamic buffer
        projected_surplus_j = current_battery_j + future_gen_j - future_base_j - dynamic_safe_disable_j
        
        # True Horizon distribution
        base_budget_per_sec = max(0.0, projected_surplus_j) / T_horizon
        step_energy_budget_j = base_budget_per_sec * dt

        # Solar Spillway
        if current_battery_j > (battery_cap_j * 0.95):
            spill_factor = (current_battery_j - (battery_cap_j * 0.95)) / (battery_cap_j * 0.05)
            spill_budget_j = max(0.0, env_energy_j) * min(1.0, spill_factor)
            step_energy_budget_j = max(step_energy_budget_j, spill_budget_j)

        # Hard safety cap guarantees we never actually dip below the true physical death line
        hard_surplus_j = max(0.0, current_battery_j + env_energy_j - limit_disable_j)
        step_energy_budget_j = min(step_energy_budget_j, hard_surplus_j)

        return env_energy_j, base_w, infs_for_this_second, step_energy_budget_j, cpu_blocked

    def _process_dynamic_step(self, viable_models, infs_for_sec, step_budget_j, dt, cpu_blocked, dynamic_recharging):
        drops = {'power': 0.0, 'time': 0.0, 'energy': 0.0}

        # Return 0.0 for active_ips and active_eng_j when idle, blocked, or recharging
        if infs_for_sec <= 0:
            return "blind", 0.0, 0.0, 0.0, drops, 0.0, 0.0

        if cpu_blocked:
            drops['power'] += infs_for_sec
            return "blocked", 0.0, 0.0, 0.0, drops, 0.0, 0.0

        if dynamic_recharging or step_budget_j <= 1e-6:
            drops['power'] += infs_for_sec
            return "recharge", 0.0, 0.0, 0.0, drops, 0.0, 0.0

        model, reason = self._select_model(viable_models, step_budget_j, dt, infs_for_sec)
        
        if model is None:
            drops['power'] += infs_for_sec
            return "recharge", 0.0, 0.0, 0.0, drops, 0.0, 0.0

        active_model = model['Model name']
        current_acc = model['acc_decimal']
        
        active_ips = 1.0 / model['lat_s']
        active_eng_j = model['eng_j'] 
        
        max_t_infs = dt / model['lat_s']
        max_e_infs = step_budget_j / model['eng_j']
        
        processed_infs = min(infs_for_sec, max_t_infs, max_e_infs)
        dropped = infs_for_sec - processed_infs
        
        if dropped > 0:
            if max_t_infs < max_e_infs and max_t_infs < infs_for_sec:
                drops['time'] += dropped
            else:
                drops['energy'] += dropped
                
        proc_energy_j = processed_infs * model['eng_j']


        return active_model, current_acc, processed_infs, proc_energy_j, drops, active_ips, active_eng_j
    
    ## Model switching (load) costs

    @staticmethod
    def _new_load_state(loaded=None):
        # bookkeeping for the model currently resident in SDRAM and any in-flight load
        return {
            'loaded': loaded,
            'load_target': None,
            'load_remaining_s': 0.0,
            'load_remaining_j': 0.0,
            'resident_epochs': 0,
            'n_loads': 0,
            'switch_time_s': 0.0,
            'switch_energy_j': 0.0,
        }

    @staticmethod
    def _start_load(state, model_name, switching):
        # the firmware overwrites its single cached model buffer, so nothing is runnable until the load ends
        cost = switching[model_name]
        state['loaded'] = None
        state['load_target'] = model_name
        state['load_remaining_s'] = cost['s']
        state['load_remaining_j'] = cost['sigma']
        state['n_loads'] += 1

    @staticmethod
    def _advance_load(state, dt):
        # progress an in-flight load by up to dt seconds; energy is spread evenly over the load time
        if state['load_target'] is None:
            return 0.0, 0.0
        if state['load_remaining_s'] <= dt:
            t_used = state['load_remaining_s']
            j_used = state['load_remaining_j']
            state['loaded'] = state['load_target']
            state['load_target'] = None
            state['load_remaining_s'] = 0.0
            state['load_remaining_j'] = 0.0
            state['resident_epochs'] = 0
        else:
            t_used = dt
            j_used = state['load_remaining_j'] * (dt / state['load_remaining_s'])
            state['load_remaining_s'] -= t_used
            state['load_remaining_j'] -= j_used
        state['switch_time_s'] += t_used
        state['switch_energy_j'] += j_used
        return t_used, j_used

    @staticmethod
    def _epoch_scores(mv, time_s, energy_j, n_demand):
        # C_k = a_k * min(time / tau_k, energy / e_k, N) for every viable model (same rule as _select_model)
        n = np.minimum(np.minimum(time_s / mv['lat'], energy_j / mv['eng']), n_demand)
        return n * mv['acc'], n

    @staticmethod
    def _predict_stay_s(mv, i, j, dt, energy_j, lookahead, mode='pairwise'):
        """
        Predicted time over which switching i -> j keeps paying off: replay the selection rule over the
        upcoming trajectory-derived demand, holding the current epoch budget constant, and return the time
        until candidate j stops beating incumbent i (mode 'pairwise', default) or until some other model
        becomes the argmax (mode 'argmax', more conservative). Truncated at the next lighting boundary
        (the budget regime changes there) and at cfg['breakeven_lookahead_s'].
        """
        horizon_s = min(lookahead['t_light_rem_s'], lookahead['max_s'])
        h = int(horizon_s // dt)
        if h <= 0:
            return 0.0
        idx = lookahead['idx']
        n_future = lookahead['demand'][idx + 1: idx + 1 + h]
        if len(n_future) == 0:
            return 0.0
        cap = np.minimum(dt / mv['lat'], energy_j / mv['eng'])
        if mode == 'pairwise':
            c_i = np.minimum(cap[i], n_future) * mv['acc'][i]
            c_j = np.minimum(cap[j], n_future) * mv['acc'][j]
            ends = c_j <= c_i
        elif mode == 'argmax':
            ends = np.argmax(np.minimum(cap[:, None], n_future[None, :]) * mv['acc'][:, None], axis=0) != j
        else:
            raise ValueError(f"unknown breakeven_stay '{mode}'")
        # epochs with no demand (blind) don't express a preference
        changed = np.nonzero(ends & (n_future > 0))[0]
        return float(changed[0] if len(changed) else len(n_future)) * dt

    def _should_switch(self, mv, i, j, scores, n_demand, budget_j, dt, rs, switching, cfg, lookahead):
        policy = cfg['switch_policy']
        if policy == 'greedy' or i is None or scores[i] <= 0:
            return True
        c_i, c_j = scores[i], scores[j]
        gain = c_j - c_i
        if gain <= 0:
            return False

        if policy == 'hysteresis':
            return (c_j >= (1.0 + cfg['switch_hysteresis_frac']) * c_i and
                    rs['resident_epochs'] * dt >= cfg['switch_min_dwell_s'])

        if policy != 'breakeven':
            raise ValueError(f"unknown switch_policy '{policy}'")

        # Break-even residence time T_be = (correct inferences forgone by switching) / (gain rate).
        # Time: the incumbent's output during the s_j seconds the load blocks the TPU -> C_i * s_j / dt.
        # Energy: if the incumbent is energy-limited, sigma_j joules would otherwise have bought
        # a_i * sigma_j / e_i correct inferences. Gain rate = (C_j - C_i) / dt per second.
        cost = switching[mv['names'][j]]
        lost = c_i * cost['s'] / dt
        if budget_j / mv['eng'][i] <= min(dt / mv['lat'][i], n_demand):
            lost += mv['acc'][i] * cost['sigma'] / mv['eng'][i]
        t_be = lost / (gain / dt)
        t_pred = self._predict_stay_s(mv, i, j, dt, budget_j, lookahead, cfg['breakeven_stay'])
        return cfg['breakeven_margin'] * t_be < t_pred

    def _process_switching_step(self, mv, infs_for_sec, step_budget_j, dt, cpu_blocked, dynamic_recharging,
                                rs, switching, cfg, battery_j, limit_disable_j, env_energy_j, lookahead):
        """
        Dynamic step with model load costs. Returns the same tuple as _process_dynamic_step plus
        (load energy this epoch [J], state label, switch-rejected flag).
        """
        drops = {'power': 0.0, 'time': 0.0, 'energy': 0.0, 'switch': 0.0}

        # an in-flight load always progresses (a flash read is not pre-empted) and blocks inference
        was_loading = rs['load_target'] is not None
        t_load, j_load = self._advance_load(rs, dt)
        rejected = False

        if infs_for_sec <= 0:
            return "blind", 0.0, 0.0, 0.0, drops, 0.0, 0.0, j_load, 'blind', rejected

        if cpu_blocked:
            drops['power'] += infs_for_sec
            return "blocked", 0.0, 0.0, 0.0, drops, 0.0, 0.0, j_load, 'blocked', rejected

        if dynamic_recharging or step_budget_j <= 1e-6:
            drops['power'] += infs_for_sec
            state = 'recharge_lock' if dynamic_recharging else 'no_budget'
            return "recharge", 0.0, 0.0, 0.0, drops, 0.0, 0.0, j_load, state, rejected

        if not was_loading:
            # decision epoch: candidate = original greedy argmax over the full epoch
            scores, _ = self._epoch_scores(mv, dt, step_budget_j, infs_for_sec)
            j = int(np.argmax(scores))
            i = mv['idx'][rs['loaded']] if rs['loaded'] is not None else None

            if i is None and rs['n_loads'] == 0 and not cfg['charge_initial_load']:
                # first model is assumed preloaded for free
                rs['loaded'] = mv['names'][j]
                rs['n_loads'] += 1
            elif i is None or j != i:
                if self._should_switch(mv, i, j, scores, infs_for_sec, step_budget_j, dt, rs, switching, cfg, lookahead):
                    # physical feasibility: never let a load push the battery through the disable floor
                    if battery_j + env_energy_j - limit_disable_j >= switching[mv['names'][j]]['sigma']:
                        self._start_load(rs, mv['names'][j], switching)
                        t2, j2 = self._advance_load(rs, dt)
                        t_load += t2
                        j_load += j2
                else:
                    rejected = True

        avail_t = max(0.0, dt - t_load)
        m_name = rs['loaded']
        if m_name is None or avail_t <= 1e-9:
            if t_load > 0 or rs['load_target'] is not None:
                drops['switch'] += infs_for_sec
                return "switching", 0.0, 0.0, 0.0, drops, 0.0, 0.0, j_load, 'switching', rejected
            drops['power'] += infs_for_sec
            return "recharge", 0.0, 0.0, 0.0, drops, 0.0, 0.0, j_load, 'no_budget', rejected

        k = mv['idx'][m_name]
        lat, eng, acc = mv['lat'][k], mv['eng'][k], mv['acc'][k]

        # tiles that arrive while the TPU is blocked by a load are lost (no cross-epoch buffer)
        n_demand = infs_for_sec * (avail_t / dt)
        max_t_infs = avail_t / lat
        max_e_infs = max(0.0, step_budget_j - j_load) / eng
        processed_infs = min(n_demand, max_t_infs, max_e_infs)

        drops['switch'] += infs_for_sec - n_demand
        dropped = n_demand - processed_infs
        if dropped > 0:
            if max_t_infs < max_e_infs and max_t_infs < n_demand:
                drops['time'] += dropped
            else:
                drops['energy'] += dropped

        if not was_loading and t_load == 0.0:
            rs['resident_epochs'] += 1

        if processed_infs > 0:
            state = 'active'
        else:
            state = 'switching' if t_load > 0 else 'no_budget'
        return m_name, acc, processed_infs, processed_infs * eng, drops, 1.0 / lat, eng, j_load, state, rejected

    @staticmethod
    def _new_run_stats():
        return {
            'processed_infs': 0.0,
            'correct_infs': 0.0,
            'dropped_power_infs': 0.0,
            'dropped_time_infs': 0.0,
            'dropped_energy_infs': 0.0,
            'dropped_switch_infs': 0.0,
            'state_s': {s: 0.0 for s in ('active', 'blind', 'blocked', 'recharge_lock', 'no_budget', 'switching')},
            'active_time_limited_s': 0.0,
            'active_energy_limited_s': 0.0,
            'min_battery_j': np.inf,
            'time_below_disable_s': 0.0,
            't_first_below_disable_s': None,
            't_first_lock_s': None,
        }

    ## Continuous Time Naive Comparison

    # def _process_naive_step(self, naive_states, env_energy_j, infs_for_sec, dt, cpu_blocked, limit_disable_j, limit_enable_j, bat_cap_j):
    #     # execute all naive baselines for the current timestep
    #     for name, ns in naive_states.items():
    #         if ns['battery_j'] < limit_disable_j: 
    #             ns['recharging'] = True
    #         elif ns['recharging'] and ns['battery_j'] > limit_enable_j: 
    #             ns['recharging'] = False
            
    #         if cpu_blocked or ns['recharging']:
    #             ns['battery_j'] = np.clip(ns['battery_j'] + env_energy_j, 0, bat_cap_j)
    #         else:
    #             available_energy_j = max(0, ns['battery_j'] - limit_disable_j)
    #             step_energy_demand_j = dt * ns['power_w']
                
    #             time_runnable_s = dt
    #             if available_energy_j < step_energy_demand_j:
    #                 time_runnable_s = available_energy_j / ns['power_w']
    #                 ns['recharging'] = True 
                
    #             ns['battery_j'] -= (time_runnable_s * ns['power_w'])
    #             potential_infs = time_runnable_s * ns['ips']
    #             taken = min(potential_infs, infs_for_sec)
                
    #             ns['battery_j'] = np.clip(ns['battery_j'] + env_energy_j, 0, bat_cap_j)
    #             ns['total_correct'] += taken * ns['model']['acc_decimal']
            
    #         ns['logs_battery_wh'].append(ns['battery_j'] / 3600.0)
    #         ns['logs_cum_correct'].append(ns['total_correct'])

    def _process_naive_step(self, naive_states, env_energy_j, infs_for_sec, dt, cpu_blocked, limit_disable_j, limit_enable_j, bat_cap_j,
                            switching=None, t_rel=0.0, baseline_mode='paper'):
        # execute all naive baselines for the current timestep
        for name, ns in naive_states.items():
            st = ns['stats']
            # Evaluate hysteresis state (same as dynamic)
            if ns['battery_j'] < limit_disable_j:
                ns['recharging'] = True
            elif ns['recharging'] and ns['battery_j'] > limit_enable_j:
                ns['recharging'] = False

            # a static deployment loads its one model once (only charged when switching costs are on)
            t_load, j_load = self._advance_load(ns, dt) if switching is not None else (0.0, 0.0)

            # Check if we are physically capable of processing
            if cpu_blocked or ns['recharging'] or infs_for_sec <= 0:
                # Idle/Recharge: apply only environmental energy changes
                ns['battery_j'] = np.clip(ns['battery_j'] - j_load + env_energy_j, 0, bat_cap_j)
                if infs_for_sec <= 0:
                    state = 'blind'
                else:
                    st['dropped_power_infs'] += infs_for_sec
                    state = 'blocked' if cpu_blocked else 'recharge_lock'
            else:
                if switching is not None and ns['loaded'] is None and ns['load_target'] is None:
                    self._start_load(ns, ns['model']['Model name'], switching)
                    t2, j2 = self._advance_load(ns, dt)
                    t_load += t2
                    j_load += j2
                avail_t = dt - t_load

                # Calculate inference limits
                max_t_infs = avail_t * ns['ips'] if ns['loaded'] is not None else 0.0

                # Available energy before hitting the hard lock limit. 'paper': same hard cap as RADMA,
                # including this epoch's net solar input; 'legacy': battery only.
                if baseline_mode == 'paper':
                    available_energy_j = max(0.0, ns['battery_j'] + env_energy_j - j_load - limit_disable_j)
                else:
                    available_energy_j = max(0.0, ns['battery_j'] - j_load - limit_disable_j)
                max_e_infs = available_energy_j / ns['model']['eng_j']

                # tiles that arrive while the model is still loading are lost
                n_demand = infs_for_sec * (avail_t / dt)

                # We can only process up to the tightest constraint: demand, time, or energy
                taken = min(n_demand, max_t_infs, max_e_infs)

                # legacy only: hitting the energy barrier immediately latches the recharge lock. In 'paper' mode
                # the latch is set only once the battery actually falls below E_dis (top of the step).
                if baseline_mode == 'legacy' and taken == max_e_infs and taken < n_demand:
                    ns['recharging'] = True

                # Apply exact per-inference energy penalties
                proc_energy_j = taken * ns['model']['eng_j']

                ns['battery_j'] = np.clip(ns['battery_j'] - j_load - proc_energy_j + env_energy_j, 0, bat_cap_j)
                ns['total_correct'] += taken * ns['model']['acc_decimal']

                st['processed_infs'] += taken
                st['dropped_switch_infs'] += infs_for_sec - n_demand
                dropped = n_demand - taken
                if dropped > 0:
                    if max_t_infs < max_e_infs and max_t_infs < n_demand:
                        st['dropped_time_infs'] += dropped
                        st['active_time_limited_s'] += dt
                    else:
                        st['dropped_energy_infs'] += dropped
                        st['active_energy_limited_s'] += dt
                if taken > 0:
                    state = 'active'
                else:
                    state = 'switching' if t_load > 0 else 'no_budget'

            st['state_s'][state] += dt
            if ns['recharging'] and st['t_first_lock_s'] is None:
                st['t_first_lock_s'] = t_rel
            st['min_battery_j'] = min(st['min_battery_j'], ns['battery_j'])
            if ns['battery_j'] < limit_disable_j:
                st['time_below_disable_s'] += dt
                if st['t_first_below_disable_s'] is None:
                    st['t_first_below_disable_s'] = t_rel

            # Log states
            ns['logs_battery_wh'].append(ns['battery_j'] / 3600.0)
            ns['logs_cum_correct'].append(ns['total_correct'])

    def run_case_study(self, case_name, config_overrides=None, events=None, switching=None,
                       make_plots=True, summary_path=None, run_meta=None):
        """
        switching: optional {model_name: {'s': seconds, 'sigma': joules, ...}} table from
            switching_costs.load_switching_costs(). None reproduces the original cost-free simulation.
        summary_path: optional path for the machine-readable JSON summary (see _build_summary).
        Returns the per-epoch logs; the summary dict is also kept in self.last_summary.
        """
        if self.raw_orbit.empty: return

        print(f"\n>>> running case study: {case_name}")
        cfg = self.BASE_SYSTEM.copy()
        if config_overrides: cfg.update(config_overrides)

        viable_models = self.models[
            ((1.0 / self.models['lat_s']) >= cfg['hard_min_infs']) &
            (self.models['correct_infs_per_joule'] >= cfg['hard_min_infj'])
        ].copy()

        if viable_models.empty:
            print("[error] no models meet the hard barriers. check config.")
            return

        use_switch_path = switching is not None or cfg['switch_policy'] != 'greedy'
        if use_switch_path and switching is None:
            # policy comparison with free switches
            switching = {m: {'s': 0.0, 'sigma': 0.0} for m in self.models['Model name']}

        # model table as aligned arrays for the switching-aware step
        mv = {
            'names': viable_models['Model name'].tolist(),
            'acc': viable_models['acc_decimal'].to_numpy(dtype=float),
            'lat': viable_models['lat_s'].to_numpy(dtype=float),
            'eng': viable_models['eng_j'].to_numpy(dtype=float),
        }
        mv['idx'] = {n: k for k, n in enumerate(mv['names'])}

        sim_data = interpolate_orbit(self.raw_orbit, self.sunlight_intervals, cfg['sim_dt_s'], cfg)
        if sim_data.empty: return

        sim_data['is_lit_bool'] = sim_data['is_lit'] > 0.5
        sim_data['phase_id'] = (sim_data['is_lit_bool'] != sim_data['is_lit_bool'].shift()).cumsum()
        sim_data['phase_end_time'] = sim_data.groupby('phase_id')['Time (EpSec)'].transform('max')

        phase_durations = sim_data.groupby('phase_id')['Time (EpSec)'].agg(lambda x: x.max() - x.min())
        sim_data['next_eclipse_duration_s'] = sim_data['phase_id'].apply(
            lambda pid: phase_durations.get(pid + 1, 2400.0)
        )

        # trajectory-derived demand per epoch, used by the break-even rule's lookahead
        demand_per_epoch = sim_data['demand_infs_per_sec'].to_numpy(dtype=float) * cfg['sim_dt_s']

        naive_configs = {
            'True_Naive': self.models.loc[self.models['acc_decimal'].idxmax()],
            'High_Accuracy': self.models[self.models['Model name'] == 'Grid A1.25 D06'].iloc[0], #viable_models.loc[viable_models['acc_decimal'].idxmax()],
            'High_Throughput': viable_models.loc[viable_models['correct_infs_per_sec'].idxmax()],
            'High_Efficiency': viable_models.loc[viable_models['correct_infs_per_joule'].idxmax()],
            'Fastest':viable_models.loc[viable_models['lat_s'].idxmin()],
            'Cheapest':viable_models.loc[viable_models['eng_j'].idxmin()]
        }

        battery_cap_j = cfg['battery_capacity_wh'] * 3600.0
        limit_disable_j = battery_cap_j * cfg['compute_disable_pct']
        limit_enable_j = battery_cap_j * cfg['compute_enable_pct']

        naive_states = {}
        for name, model in naive_configs.items():
            preloaded = switching is None or not cfg['charge_initial_load']
            naive_states[name] = {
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

        current_battery_j = battery_cap_j * cfg['initial_charge_pct']
        total_infs_correct = 0

        report_stats = {
            'total_demand_infs': 0.0,
            'dropped_power_infs': 0.0,
            'dropped_time_infs': 0.0,
            'dropped_energy_infs': 0.0,
            'dropped_switch_infs': 0.0,
            'processed_infs': 0.0
        }
        run_stats = self._new_run_stats()
        rs = self._new_load_state()
        n_rejected = 0

        logs = {
            'time_rel': [], 'battery_wh': [], 'throughput_infs': [], 'backlog_infs': [], 'model_name': [],
            'avg_accuracy': [], 'active_power_w': [], 'is_lit': [],
            'demand_infs': [], 'alt_km': [], 'speed_km_s': [], 'cum_correct': [], 'dwell_time_s': [],
            'active_ips': [], 'active_eng_j': [], 'step_budget_j': [], 'state': [], 'switch_energy_j': []
        }

        t_start = sim_data['Time (EpSec)'].iloc[0]
        dynamic_recharging = False

        frame_budgets = []

        # Calculate tiles per frame (e.g., ceil(4096 / 224)^2 = 361 tiles per frame)
        tiles_per_frame = np.ceil(cfg['sensor_res'] / cfg['tpu_dim'])**2

        tile_accumulator = 0.0
        time_accumulator = 0.0
        energy_accumulator = 0.0

        for step_idx, (i, row) in enumerate(sim_data.iterrows()):
            t_rel = row['Time (EpSec)'] - t_start
            t_abs = row['Time (EpSec)']
            dt = cfg['sim_dt_s']

            # pass t_abs and limit_enable_j into the conditions check
            env_energy_j, base_w, infs_for_sec, step_budget_j, cpu_blocked = self._get_step_conditions(
                t_rel, t_abs, dt, row, cfg, events, current_battery_j, limit_disable_j, limit_enable_j
            )
            report_stats['total_demand_infs'] += infs_for_sec

            if infs_for_sec > 0:
                tile_accumulator += infs_for_sec
                time_accumulator += dt
                energy_accumulator += step_budget_j

                # Whenever we have enough tiles for a full frame, cash it out
                while tile_accumulator >= tiles_per_frame:
                    fraction = tiles_per_frame / tile_accumulator

                    frame_time_budget = time_accumulator * fraction
                    frame_energy_budget = energy_accumulator * fraction

                    frame_budgets.append((frame_time_budget, frame_energy_budget))

                    # Subtract the processed frame from the accumulators
                    tile_accumulator -= tiles_per_frame
                    time_accumulator -= frame_time_budget
                    energy_accumulator -= frame_energy_budget

            if current_battery_j < limit_disable_j:
                dynamic_recharging = True
            elif dynamic_recharging and current_battery_j > limit_enable_j:
                dynamic_recharging = False
            if dynamic_recharging and run_stats['t_first_lock_s'] is None:
                run_stats['t_first_lock_s'] = t_rel

            # run dynamic step
            if not use_switch_path:
                active_model, acc, processed, proc_energy_j, drops, active_ips, active_eng_j = self._process_dynamic_step(
                    viable_models, infs_for_sec, step_budget_j, dt, cpu_blocked, dynamic_recharging
                )
                load_j = 0.0
                state = {'blind': 'blind', 'blocked': 'blocked'}.get(active_model, 'active')
                if active_model == 'recharge':
                    state = 'recharge_lock' if dynamic_recharging else 'no_budget'
                drops.setdefault('switch', 0.0)
            else:
                lookahead = {
                    'idx': step_idx,
                    'demand': demand_per_epoch,
                    't_light_rem_s': max(0.0, row['phase_end_time'] - t_abs),
                    'max_s': cfg['breakeven_lookahead_s'],
                }
                (active_model, acc, processed, proc_energy_j, drops, active_ips, active_eng_j,
                 load_j, state, rejected) = self._process_switching_step(
                    mv, infs_for_sec, step_budget_j, dt, cpu_blocked, dynamic_recharging, rs, switching, cfg,
                    current_battery_j, limit_disable_j, env_energy_j, lookahead
                )
                n_rejected += int(rejected)

            # update dynamic states
            report_stats['dropped_power_infs'] += drops['power']
            report_stats['dropped_time_infs'] += drops['time']
            report_stats['dropped_energy_infs'] += drops['energy']
            report_stats['dropped_switch_infs'] += drops['switch']
            report_stats['processed_infs'] += processed

            run_stats['state_s'][state] += dt
            if state == 'active' and drops['time'] > 0:
                run_stats['active_time_limited_s'] += dt
            elif state == 'active' and drops['energy'] > 0:
                run_stats['active_energy_limited_s'] += dt

            total_load_w = base_w + ((proc_energy_j + load_j) / dt)
            current_battery_j = np.clip(current_battery_j - proc_energy_j - load_j + env_energy_j, 0, battery_cap_j)
            total_infs_correct += processed * acc

            run_stats['min_battery_j'] = min(run_stats['min_battery_j'], current_battery_j)
            if current_battery_j < limit_disable_j:
                run_stats['time_below_disable_s'] += dt
                if run_stats['t_first_below_disable_s'] is None:
                    run_stats['t_first_below_disable_s'] = t_rel

            # process naive/static deployments
            self._process_naive_step(
                naive_states, env_energy_j, infs_for_sec, dt, cpu_blocked,
                limit_disable_j, limit_enable_j, battery_cap_j,
                switching=switching if use_switch_path else None, t_rel=t_rel,
                baseline_mode=cfg['baseline_mode']
            )

            # logs
            logs['time_rel'].append(t_rel)
            logs['battery_wh'].append(current_battery_j / 3600.0)
            logs['backlog_infs'].append(0)
            logs['throughput_infs'].append(processed)
            logs['model_name'].append(active_model)
            logs['avg_accuracy'].append(acc if processed > 0 else np.nan)
            logs['active_power_w'].append(total_load_w)
            logs['is_lit'].append(row['is_lit'])
            logs['demand_infs'].append(infs_for_sec)
            logs['alt_km'].append(row['Alt (km)'])
            logs['speed_km_s'].append(row['v_ground_km_s'])
            logs['dwell_time_s'].append(row['dwell_time_s'])
            logs['cum_correct'].append(total_infs_correct)
            logs['active_ips'].append(active_ips)
            logs['active_eng_j'].append(active_eng_j)
            logs['step_budget_j'].append(step_budget_j)
            logs['state'].append(state)
            logs['switch_energy_j'].append(load_j)

        self._print_verbose_report(case_name, report_stats, logs, sim_data, cfg, naive_states)

        run_stats['correct_infs'] = total_infs_correct
        self.last_summary = self._build_summary(
            case_name, cfg, events, logs, report_stats, run_stats, rs, n_rejected, naive_states,
            sim_data, switching if use_switch_path else None, limit_disable_j, run_meta
        )
        if summary_path is not None:
            write_summary_json(self.last_summary, summary_path)
            print(f"Wrote summary: {summary_path}")

        if make_plots:
            plot_orbit_dynamics(logs, case_name, self.output_dir)
            plot_inference_margin(logs, naive_states, case_name, self.output_dir,
                                plot_accuracy_baseline=True,
                                plot_cheapest_baseline=True
                                )
            plot_energy(logs, naive_states, case_name, cfg, self.output_dir,
                        plot_accuracy_baseline=True,
                        plot_cheapest_baseline =True)

            plot_energy_margin(logs, naive_states, case_name, self.output_dir,
                                plot_accuracy_baseline=True,
                                plot_cheapest_baseline=True)

            plot_delivered_yield(logs, naive_states, case_name, self.output_dir,
                                plot_accuracy_baseline=True,
                                plot_fastest_baseline=True,
                                plot_cheapest_baseline=True
            )

            plot_cumulative_yield(logs, naive_states, case_name, self.output_dir,
                                plot_accuracy_baseline=True,
                                plot_fastest_baseline=True,
                                plot_cheapest_baseline=True
            )


            ## Some one-off plots for motivation and whatnot :)
            # plot_naive_blitz(logs, naive_states, case_name, cfg, self.output_dir)
            #plot_single(logs, case_name, self.output_dir)
            solar_events = [e['start'] for e in (events or []) if e.get('solar_scale', 1.0) != 1.0]
            plot_static_failure_motivation(logs, naive_states, case_name, cfg, self.output_dir,
                                           failure_time_s=min(solar_events) if solar_events else None)

        if frame_budgets:
            budget_df = pd.DataFrame(frame_budgets, columns=['Frame_Time_Budget_s', 'Frame_Energy_Budget_j'])
            csv_path = self.output_dir / f"{case_name}_frame_budgets.csv"
            budget_df.to_csv(csv_path, index=False)
            print(f"Exported exactly {len(budget_df)} frame budgets to: {csv_path}")

        self.last_logs = logs
        self.last_naive_states = naive_states
        return logs

    def _build_summary(self, case_name, cfg, events, logs, report_stats, run_stats, rs, n_rejected,
                       naive_states, sim_data, switching, limit_disable_j, run_meta=None):
        """Headline metrics for one run, as plain JSON-serializable types."""
        dt = cfg['sim_dt_s']
        battery_cap_j = cfg['battery_capacity_wh'] * 3600.0
        total_demand = report_stats['total_demand_infs']

        def frac(x):
            return x / total_demand if total_demand > 0 else None

        names = np.array(logs['model_name'], dtype=object)
        states = np.array(logs['state'], dtype=object)
        lit = np.array(logs['is_lit']) > 0.5
        alt = np.array(logs['alt_km'])
        active = states == 'active'

        # selection changes between consecutive active epochs (= loads after the first one)
        active_seq = names[active]
        n_changes = int(np.sum(active_seq[1:] != active_seq[:-1])) if len(active_seq) > 1 else 0

        def utilization(mask):
            sel = pd.Series(names[mask & active])
            if sel.empty:
                return {}
            return {k: float(v) for k, v in (sel.value_counts(normalize=True) * 100.0).items()}

        def at_index(k):
            return {
                't_rel_s': float(logs['time_rel'][k]),
                'alt_km': float(logs['alt_km'][k]),
                'dwell_time_s': float(logs['dwell_time_s'][k]),
                'demand_infs_per_s': float(logs['demand_infs'][k] / dt),
                'model': str(names[k]),
                'state': str(states[k]),
            }

        def run_block(stats, correct, battery_wh_log):
            batt = np.array(battery_wh_log) * 3600.0
            return {
                'cum_correct_infs': float(correct),
                'processed_infs': float(stats['processed_infs']),
                'demand_served_frac': frac(stats['processed_infs']),
                'dropped_infs': {
                    'recharge_or_no_budget': float(stats['dropped_power_infs']),
                    'time_limit': float(stats['dropped_time_infs']),
                    'energy_limit': float(stats['dropped_energy_infs']),
                    'switching': float(stats['dropped_switch_infs']),
                },
                'time_in_state_s': {k: float(v) for k, v in stats['state_s'].items()},
                'active_time_limited_s': float(stats['active_time_limited_s']),
                'active_energy_limited_s': float(stats['active_energy_limited_s']),
                'min_soc_frac': float(batt.min() / battery_cap_j),
                'min_battery_wh': float(batt.min() / 3600.0),
                'final_soc_frac': float(batt[-1] / battery_cap_j),
                'time_below_disable_s': float(stats['time_below_disable_s']),
                't_first_below_disable_s': stats['t_first_below_disable_s'] and float(stats['t_first_below_disable_s']),
                't_first_recharge_lock_s': stats['t_first_lock_s'] and float(stats['t_first_lock_s']),
            }

        radma_stats = dict(run_stats)
        for k in ('processed_infs', 'dropped_power_infs', 'dropped_time_infs', 'dropped_energy_infs', 'dropped_switch_infs'):
            radma_stats[k] = report_stats[k]
        radma = run_block(radma_stats, logs['cum_correct'][-1], logs['battery_wh'])
        radma.update({
            'model_selection_changes': n_changes,
            'model_loads': int(rs['n_loads']) if switching is not None else n_changes + (1 if len(active_seq) else 0),
            'switch_time_total_s': float(rs['switch_time_s']),
            'switch_energy_total_j': float(rs['switch_energy_j']),
            'switches_rejected_epochs': int(n_rejected),
            'model_utilization_pct': utilization(np.ones_like(active)),
            'model_utilization_sunlit_pct': utilization(lit),
            'model_utilization_eclipse_pct': utilization(~lit),
        })
        k_max = int(np.argmax(alt))
        k_min = int(np.argmin(alt))
        radma['at_max_alt'] = at_index(k_max)
        radma['at_min_alt'] = at_index(k_min)

        baselines = {}
        r_total = radma['cum_correct_infs']
        for name, ns in naive_states.items():
            b = run_block(ns['stats'], ns['total_correct'], ns['logs_battery_wh'])
            b['model'] = str(ns['model']['Model name'])
            b['model_acc'] = float(ns['model']['acc_decimal'])
            b['model_lat_s'] = float(ns['model']['lat_s'])
            b['model_eng_j'] = float(ns['model']['eng_j'])
            b['switch_time_total_s'] = float(ns['switch_time_s'])
            b['switch_energy_total_j'] = float(ns['switch_energy_j'])
            b['radma_improvement_pct'] = ((r_total - b['cum_correct_infs']) / b['cum_correct_infs'] * 100.0
                                          if b['cum_correct_infs'] > 0 else None)
            if b['t_first_below_disable_s'] is not None:
                k = int(round(b['t_first_below_disable_s'] / dt))
                b['first_below_disable_is_lit'] = bool(lit[min(k, len(lit) - 1)])
            baselines[name] = b

        # lighting phases actually simulated (penumbra counts as eclipse)
        phases = []
        for _, grp in sim_data.groupby('phase_id'):
            phases.append({'lit': bool(grp['is_lit_bool'].iloc[0]),
                           'duration_s': float(len(grp) * dt)})
        interior = phases[1:-1] if len(phases) > 2 else phases

        summary = {
            'case_name': case_name,
            'sat_prefix': self.sat_prefix,
            'num_orbits_arg': self.num_orbits,
            'model_source': self.model_source,
            'run_meta': run_meta or {},
            'config': {k: (v.item() if hasattr(v, 'item') else v) for k, v in cfg.items()},
            'events': events or [],
            'switching': None if switching is None else {
                'policy': cfg['switch_policy'],
                'charge_initial_load': bool(cfg['charge_initial_load']),
                'per_model': {m: {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                  for k, v in c.items()} for m, c in switching.items()},
            },
            'sim': {
                'window': {k: (float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v)
                           for k, v in self.window_meta.items()},
                'dt_s': dt,
                'n_epochs': len(logs['time_rel']),
                'duration_s': float(len(logs['time_rel']) * dt),
                'sunlit_s_total': float(lit.sum() * dt),
                'eclipse_s_total': float((~lit).sum() * dt),
                'lighting_phases': phases,
                'sunlit_phase_s_interior_mean': _mean([p['duration_s'] for p in interior if p['lit']]),
                'eclipse_phase_s_interior_mean': _mean([p['duration_s'] for p in interior if not p['lit']]),
                'alt_km_min': float(alt.min()),
                'alt_km_max': float(alt.max()),
                'dwell_time_s_min': float(np.min(logs['dwell_time_s'])),
                'dwell_time_s_max': float(np.max(logs['dwell_time_s'])),
                'max_demand_infs_per_s': float(np.max(logs['demand_infs']) / dt),
            },
            'total_demand_infs': float(total_demand),
            'radma': radma,
            'baselines': baselines,
        }
        return summary

    def _print_verbose_report(self, case_name, stats, logs, sim_data, cfg, naive_states=None):
        print(f"\n{'='*60}")
        print(f"case report: {case_name}")
        print(f"{'='*60}")

        min_alt = sim_data['Alt (km)'].min()
        max_alt = sim_data['Alt (km)'].max()
        
        min_spd = sim_data['v_ground_km_s'].min()
        max_spd = sim_data['v_ground_km_s'].max()
        
        # Calculate swath (km) = Altitude (km) * Sensor Width (mm) / Focal Length (mm)
        focal_length = cfg.get('focal_length_mm', 85.0) # Fallback to 85mm if missing
        sensor_width_mm = cfg['sensor_res'] * (cfg['pixel_pitch_um'] / 1000.0)
        min_swath = min_alt * (sensor_width_mm / focal_length)
        max_swath = max_alt * (sensor_width_mm / focal_length)
        
        # Use logged demand to account for any dynamic event injections
        max_demand_ips = max(logs['demand_infs']) if logs['demand_infs'] else 0.0

        print("orbital & system parameters:")
        print(f"  * altitude range:          {min_alt:.2f} km - {max_alt:.2f} km")
        print(f"  * ground track speed:      {min_spd:.2f} km/s - {max_spd:.2f} km/s")
        print(f"  * sensor swath range:      {min_swath:.2f} km - {max_swath:.2f} km")
        print(f"  * max active demand:       {max_demand_ips:.1f} inf/sec")
        print(f"  * hard limit inf/sec:      {cfg.get('hard_min_infs', 0.0):.1f} inf/sec")
        print(f"  * hard limit inf/joule:    {cfg.get('hard_min_infj', 0.0):.1f} inf/joule")
        print("-" * 60)
        
        best_throughput = self.models.loc[self.models['correct_infs_per_sec'].idxmax()]
        best_efficiency = self.models.loc[self.models['correct_infs_per_joule'].idxmax()]
        best_acc = self.models.loc[self.models['acc_decimal'].idxmax()]
        
        print("model landscape:")
        print(f"  * highest throughput: {best_throughput['Model name']:<20} ({best_throughput['correct_infs_per_sec']:.1f} correct inf/s)")
        print(f"  * best efficiency:    {best_efficiency['Model name']:<20} ({best_efficiency['correct_infs_per_joule']:.1f} correct inf/j)")
        print(f"  * max accuracy:       {best_acc['Model name']:<20} ({best_acc['acc_decimal']*100:.1f}%)")
        print("-" * 60)
        
        total_demand = stats['total_demand_infs']
        print("inference processing statistics:")
        if total_demand > 0:
            print(f"  * total demand:          {total_demand:,.0f} infs")
            print(f"  * processed:             {stats['processed_infs']:,.0f} ({stats['processed_infs']/total_demand*100:5.1f}%)")
            print(f"  * dropped (power lock):  {stats['dropped_power_infs']:,.0f} ({stats['dropped_power_infs']/total_demand*100:5.1f}%)")
            print(f"  * dropped (time limit):  {stats['dropped_time_infs']:,.0f} ({stats['dropped_time_infs']/total_demand*100:5.1f}%)")
            print(f"  * dropped (eng limit):   {stats['dropped_energy_infs']:,.0f} ({stats['dropped_energy_infs']/total_demand*100:5.1f}%)")
        print("-" * 60)

        if naive_states:
            print("dynamic vs naive performance gain:")
            dynamic_total = logs['cum_correct'][-1] if logs['cum_correct'] else 0
            
            for name, ns in naive_states.items():
                clean_name = name.replace('_', ' ').lower()
                naive_total = ns['total_correct']
                if naive_total > 0:
                    gain_pct = ((dynamic_total - naive_total) / naive_total) * 100.0
                    print(f"  * vs {clean_name:<20}: +{gain_pct:.1f}%")
                else:
                    print(f"  * vs {clean_name:<20}: +inf% (baseline scored 0)")
                    
        print(f"{'='*60}\n")

        print("model utilization (% of active processing time):")
        df_log = pd.DataFrame({'model': logs['model_name']})
        compute_models = df_log[~df_log['model'].str.lower().isin(['idle', 'recharge', 'blocked', 'blind'])] 
        
        if not compute_models.empty:
            breakdown = compute_models['model'].value_counts(normalize=True) * 100
            for name, pct in breakdown.items():
                print(f"  * {name:<30}: {pct:5.1f}%")
        else:
            print("  (no models executed)")
        print(f"{'='*60}\n")

if __name__ == "__main__":
    model_json = ROOT_DIR / "data/compiled_characterization.json" 
    orbit_path = ROOT_DIR / "data/stk"
    out_dir = ROOT_DIR / "results/case_studies"

    sim_sso = ContinuousSatSim(orbit_path, model_json, out_dir, sat_prefix='SSO', num_orbits=30)
    sso_cfg = ContinuousSatSim.get_sso_config()
    
    sim_sso.run_case_study("SSO_01_Baseline", config_overrides=sso_cfg, events=None)

    burst_events = [
        # Sustained data collection over a massive target area
        {'start': 2000, 'duration': 3000, 'extra_demand_ips': 80.0},
        {'start': 15000, 'duration': 3000, 'extra_demand_ips': 80.0},
    ]
    sim_sso.run_case_study("SSO_02_Time_Crunch", config_overrides=sso_cfg, events=burst_events)

    # case 3: early power drain
    drain_events = [
        {'start': 1000, 'duration': 1500, 'power_w': 0.5},
    ]
    sim_sso.run_case_study("SSO_03_Power_Starved", config_overrides=sso_cfg, events=drain_events)

    # case 4 remains the same
    strict_cfg = sso_cfg.copy()
    strict_cfg['hard_min_infs'] = 70.0 
    sim_sso.run_case_study("SSO_04_Strict_Limits", config_overrides=strict_cfg, events=None)

    # case 5: storm hits early while it is trying to use fast models
    storm_events = [
        {'start': 2000, 'duration': 1000, 'power_w': 0.4},                     
        {'start': 2500, 'duration': 200, 'extra_demand_ips': 150.0},           
        {'start': 2600, 'duration': 50, 'power_w': 0.0, 'blocked': True},     
    ]
    sim_sso.run_case_study("SSO_05_Perfect_Storm", config_overrides=strict_cfg, events=storm_events)