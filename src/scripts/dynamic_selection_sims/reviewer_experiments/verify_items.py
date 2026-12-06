"""
Experiment 7 checks (needs sims/<orbit>/base_free from run_experiments.py):
  (a) argmax tie handling: how often the per-epoch argmax is tied / nearly tied in the actual runs
  (b) SSO: why Grid A1.25 D06 is selected near t ~ 5550 s; counterfactual run without the end-of-eclipse
      safety-buffer relaxation (beta(T_h)) and without the solar spillway
  (c) target size L, n_px and the resolvability gate per orbit
  (e) frame of the STK trajectory export (Earth-fixed vs inertial) and whether v is Earth-relative
Writes results/reviewer_experiments/verify_items.json.
"""
import json

import numpy as np
import pandas as pd

from revsim import RevSim, ORBIT_CFG, RESULTS, STK_DIR, MODEL_JSON, ContinuousSatSim
from stk_utils import interpolate_orbit, load_orbit_data

MU = 398600.4418
OMEGA_E = 7.2921159e-5
R_E = 6378.137


class Counterfactual(RevSim):
    """Same as the parent budget rule except that selected features can be switched off."""
    no_relax = False
    no_spill = False

    def _get_step_conditions(self, t_rel, t_abs, dt, row, cfg, events, current_battery_j, limit_disable_j,
                             limit_enable_j):
        env, base_w, infs, budget, blocked = super()._get_step_conditions(
            t_rel, t_abs, dt, row, cfg, events, current_battery_j, limit_disable_j, limit_enable_j)
        if not (self.no_relax or self.no_spill):
            return env, base_w, infs, budget, blocked
        # re-derive with the selected feature(s) disabled (mirrors selection_case_studies.py lines 206-262)
        solar_scale = 1.0
        disturb = 0.0
        for e in events or []:
            if e['start'] <= t_rel < e['start'] + e['duration']:
                solar_scale *= e.get('solar_scale', 1.0)
                disturb += e.get('power_w', 0.0)
        eta = cfg.get('eclipse_illumination_pct', 0.0)
        solar_w = cfg['solar_generation_mw'] / 1000.0 * (row['is_lit'] + (1 - row['is_lit']) * eta) * solar_scale
        t_rem = max(dt, row['phase_end_time'] - t_abs)
        ecl_w = cfg['solar_generation_mw'] / 1000.0 * eta * solar_scale
        if row['is_lit'] > 0.5:
            T_h = max(dt, t_rem + row['next_eclipse_duration_s'])
            gen = solar_w * t_rem + ecl_w * row['next_eclipse_duration_s']
            safe = limit_disable_j * 1.02
        else:
            T_h = max(dt, t_rem)
            gen = solar_w * t_rem
            if T_h < 60.0 and not self.no_relax:
                safe = limit_disable_j * (1.005 + 0.015 * T_h / 60.0)
            else:
                safe = limit_disable_j * 1.02
        surplus = current_battery_j + gen - base_w * T_h - safe
        b = max(0.0, surplus) / T_h * dt
        cap = cfg['battery_capacity_wh'] * 3600.0
        if current_battery_j > cap * 0.95 and not self.no_spill:
            sf = (current_battery_j - cap * 0.95) / (cap * 0.05)
            b = max(b, max(0.0, env) * min(1.0, sf))
        b = min(b, max(0.0, current_battery_j + env - limit_disable_j))
        return env, base_w, infs, b, blocked


def segments(names, t):
    segs = []
    start = 0
    for k in range(1, len(names) + 1):
        if k == len(names) or names[k] != names[start]:
            segs.append((names[start], float(t[start]), float(t[k - 1]), k - start))
            start = k
    return segs


def item_a(out):
    res = {}
    for orbit in ('SSO', 'eLEO'):
        ts = pd.read_csv(RESULTS / 'sims' / orbit / 'base_free' / 'radma_timeseries.csv')
        sim_models = pd.read_json(MODEL_JSON)
        m = sim_models[sim_models['Source'] == 'Custom']
        a = m['Top-1 Accuracy'].to_numpy() / 100
        tau = m['Measured Inference Time (ms)'].to_numpy() / 1000
        e = m['Energy per Inference (mJ)'].to_numpy() / 1000
        act = ts['state'] == 'active'
        b = ts.loc[act, 'step_budget_j'].to_numpy()[:, None]
        N = ts.loc[act, 'demand_infs'].to_numpy()[:, None]
        sc = np.minimum(np.minimum(1.0 / tau[None, :], b / e[None, :]), N) * a[None, :]
        srt = np.sort(sc, axis=1)
        top, second = srt[:, -1], srt[:, -2]
        rel = (top - second) / top
        res[orbit] = {
            'active_epochs': int(act.sum()),
            'exact_ties': int(np.sum(top == second)),
            'ties_rel_lt_1e-9': int(np.sum(rel < 1e-9)),
            'near_ties_rel_lt_1e-3': int(np.sum(rel < 1e-3)),
            'near_ties_rel_lt_1e-2': int(np.sum(rel < 1e-2)),
            'median_rel_margin_top1_vs_top2': float(np.median(rel)),
        }
    out['a_ties'] = {
        'python_rule': "selection_case_studies.py _select_model: pandas Series.idxmax() over the viable-model "
                       "DataFrame -> first maximal row in data/compiled_characterization.json order "
                       "(ascending alpha, then depth). Switching path (_process_switching_step): np.argmax -> "
                       "first maximal index, same order. Scores are continuous (n not floored).",
        'firmware_rule': "src/libs/radma_scheduler.cc SelectOptimalModel: loop over kAvailableModels with strict "
                         "'score > best_score' -> first model in table order (ascending alpha, then depth) wins a "
                         "tie; n = min(floor(T/tau), floor(E/e), kNumTiles) is an integer, so ties are possible "
                         "there; models with n <= 0 are skipped; returns -1 if none fits.",
        'observed_in_runs': res,
    }


def item_b(out):
    ts = pd.read_csv(RESULTS / 'sims' / 'SSO' / 'base_free' / 'radma_timeseries.csv')
    t = ts['time_rel'].to_numpy()
    names = ts['model_name'].astype(str).to_numpy()
    segs = [s for s in segments(names, t) if s[0] in ('Grid A1.25 D06', 'Grid A1.5 D02')]
    lit = ts['is_lit'].to_numpy() > 0.5
    edges = [float(t[k]) for k in range(1, len(t)) if lit[k] != lit[k - 1]]
    win = ts[(t >= 5480) & (t <= 5600)][['time_rel', 'is_lit', 'battery_wh', 'step_budget_j', 'demand_infs',
                                         'model_name', 'throughput_infs']]
    cf = {}
    for label, nr, ns in (('no_relax', True, False), ('no_spill', False, True)):
        sim = Counterfactual('SSO', RESULTS / 'sims' / 'SSO' / f'counterfactual_{label}')
        sim.no_relax, sim.no_spill = nr, ns
        cfg = ORBIT_CFG['SSO']()
        logs, summ = sim.run(f'SSO_cf_{label}', cfg)
        nm = np.array(logs['model_name'], dtype=object)
        cf[label] = {
            'radma_cum_correct': summ['radma']['cum_correct_infs'],
            'segments_A125_D06_or_A15_D02': [s for s in segments(nm, np.array(logs['time_rel']))
                                             if s[0] in ('Grid A1.25 D06', 'Grid A1.5 D02')],
            'min_soc_frac': summ['radma']['min_soc_frac'],
        }
    out['b_sso_bump'] = {
        'lighting_edges_s': edges,
        'segments_high_acc_models_baseline': segs,
        'window_5480_5600': win.round(5).to_dict(orient='list'),
        'counterfactuals': cf,
    }


def item_c(out):
    res = {}
    for orbit in ('SSO', 'eLEO'):
        cfg = ORBIT_CFG[orbit]()
        raw, sun = load_orbit_data(STK_DIR, orbit, 3)
        sd = interpolate_orbit(raw, sun, cfg['sim_dt_s'], cfg)
        low = sd['Alt (km)'] <= cfg['alt_threshold_km']
        min_px = np.where(low, cfg['low_alt_min_px'], cfg['high_alt_min_px'])
        res[orbit] = {
            'alt_threshold_km': cfg['alt_threshold_km'],
            'L_low_alt_km': cfg['low_alt_target_km'], 'n_px_low_alt': cfg['low_alt_min_px'],
            'L_high_alt_km': cfg['high_alt_target_km'], 'n_px_high_alt': cfg['high_alt_min_px'],
            'alt_km_range': [float(sd['Alt (km)'].min()), float(sd['Alt (km)'].max())],
            'epochs_above_threshold': int((~low).sum()),
            'gsd_m_range': [float(sd['gsd_m'].min()), float(sd['gsd_m'].max())],
            'L_over_GSD_min': float(sd['px_per_object'].min()),
            'L_over_GSD_max': float(sd['px_per_object'].max()),
            'gate_false_epochs': int((sd['px_per_object'] < min_px).sum()),
            'n_epochs': int(len(sd)),
            'v_ground_km_s_range': [float(sd['v_ground_km_s'].min()), float(sd['v_ground_km_s'].max())],
        }
    out['c_gate'] = res


def item_e(out):
    res = {}
    for orbit in ('SSO', 'eLEO'):
        f = STK_DIR / f'{orbit}_Sat_Fixed_Position_Velocity.csv'
        header = f.read_text().splitlines()[0]
        p = pd.read_csv(f)
        p.columns = p.columns.str.strip()
        lla = pd.read_csv(STK_DIR / f'{orbit}_Sat_LLA_Position.csv')
        lla.columns = lla.columns.str.strip()
        r = p[['x (km)', 'y (km)', 'z (km)']].to_numpy()
        v = p[['vx (km/sec)', 'vy (km/sec)', 'vz (km/sec)']].to_numpy()
        t = p['Time (EpSec)'].to_numpy()
        rn = np.linalg.norm(r, axis=1)
        vn = np.linalg.norm(v, axis=1)
        k = pd.read_csv(STK_DIR / f'{orbit}_Sat_Classical_Orbit_Elements.csv')
        k.columns = k.columns.str.strip()
        sma = float(k['Semi-major Axis (km)'].iloc[0])
        v_visviva = np.sqrt(MU * (2 / rn - 1 / sma))
        # inertial velocity reconstructed assuming the export is Earth-fixed: v_I = v + omega x r
        w = np.array([0, 0, OMEGA_E])
        v_inertial = v + np.cross(w, r)
        # finite-difference consistency of the exported v with the exported r
        fd = np.gradient(r, t, axis=0)
        # orbit-normal drift over ~1 period
        h = np.cross(r, v)
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        n1 = int(np.searchsorted(t, t[0] + 5561.0))
        drift = float(np.degrees(np.arccos(np.clip(np.dot(h[0], h[n1]), -1, 1))))
        # ground speed: sim formula vs LLA rates
        rh = r / rn[:, None]
        vh = v - np.sum(v * rh, axis=1, keepdims=True) * rh
        vg_sim = np.linalg.norm(vh, axis=1) * R_E / rn
        m = lla.merge(p[['Time (EpSec)']].assign(vg=vg_sim), on='Time (EpSec)')
        lat = np.radians(m['Lat (deg)'])
        vg_lla = R_E * np.sqrt(np.radians(m['Lat Rate (deg/sec)']) ** 2 +
                               (np.cos(lat) * np.radians(m['Lon Rate (deg/sec)'])) ** 2)
        rel = (m['vg'] - vg_lla) / vg_lla
        res[orbit] = {
            'file': f.name, 'header': header,
            'abs_v_vs_visviva_inertial_mean_diff_km_s': float(np.mean(vn - v_visviva)),
            'abs(v + omega x r)_vs_visviva_mean_abs_diff_km_s': float(np.mean(np.abs(np.linalg.norm(v_inertial, axis=1) - v_visviva))),
            'finite_difference_dr_dt_vs_v_max_abs_km_s': float(np.max(np.abs(fd[1:-1] - v[1:-1]))),
            'orbit_normal_drift_deg_per_5561s': drift,
            'expected_drift_if_earth_fixed_deg': float(np.degrees(OMEGA_E * 5561.0)),
            'vg_sim_vs_lla_rate_ground_speed_rel_diff_median': float(np.median(rel)),
            'vg_sim_vs_lla_rate_ground_speed_rel_diff_max_abs': float(np.max(np.abs(rel))),
        }
    out['e_frame'] = res


def main():
    out = {}
    item_a(out)
    item_c(out)
    item_e(out)
    item_b(out)
    (RESULTS / 'verify_items.json').write_text(json.dumps(out, indent=2, default=float) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'b_sso_bump'}, indent=1, default=float))
    b = out['b_sso_bump']
    print('edges', b['lighting_edges_s'])
    print('segments', b['segments_high_acc_models_baseline'])
    print(json.dumps(b['counterfactuals'], indent=1, default=float))


if __name__ == '__main__':
    main()
