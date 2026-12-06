import pandas as pd
import numpy as np
from pathlib import Path

MU_EARTH_KM3_S2 = 398600.4418

def estimate_orbital_period(df):
    """
    Orbital period from the STK exports (unshifted EpSec timeline):
      * nodal period: mean interval between ascending-node crossings (z: - -> +, linearly
        interpolated) of the Earth-fixed position export (the z axis is shared with the inertial frame);
        this is the period the lighting cycle and ground track repeat with, and is what the
        simulation window uses.
      * Keplerian period 2*pi*sqrt(a^3/mu) from the classical elements, for reference.
    """
    out = {'nodal_period_s': None, 'keplerian_period_s': None, 'n_node_crossings': 0}
    t = df['Time (EpSec)'].to_numpy(dtype=float)
    z = df['z (km)'].to_numpy(dtype=float)
    idx = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]
    if len(idx) > 1:
        tc = t[idx] - z[idx] * (t[idx + 1] - t[idx]) / (z[idx + 1] - z[idx])
        out['nodal_period_s'] = float((tc[-1] - tc[0]) / (len(tc) - 1))
        out['n_node_crossings'] = int(len(tc))
    if 'Semi-major Axis (km)' in df.columns:
        a = float(df['Semi-major Axis (km)'].iloc[0])
        out['keplerian_period_s'] = float(2.0 * np.pi * np.sqrt(a ** 3 / MU_EARTH_KM3_S2))
    return out

def parse_lighting_schedule(file_path):
    # grab the start and stop times for sunlight intervals
    intervals = []
    with open(file_path, 'r') as f:
        lines = f.readlines()
    capture = False
    header_found_count = 0
    for line in lines:
        if "Start Time (EpSec)" in line:
            header_found_count += 1
            if header_found_count > 1: break
            capture = True
            continue
        if capture:
            if "Statistics" in line or line.strip() == "": break 
            parts = line.split(',')
            if len(parts) >= 3:
                try:
                    start = float(parts[0].replace('"', ''))
                    stop = float(parts[1].replace('"', ''))
                    intervals.append((start, stop))
                except ValueError: continue
    return intervals

def load_orbit_data(data_path, sat_prefix, num_orbits, window='periods'):
    """
    Merge position, velocity, LLA and classical orbital elements, start the timeline at the beginning of
    the first full sunlight interval, and cut the run window:
      window='periods'        : exactly num_orbits x the nodal period (estimate_orbital_period), starting
                                exactly at the sunlight start (default)
      window='perigee_passes' : legacy behaviour -- stop at the num_orbits-th true-anomaly wrap after the start
    The window metadata is attached as df.attrs['window'].
    """
    # merge position, velocity, and classical orbital elements
    root = Path(data_path)
    p_path = root / f'{sat_prefix}_Sat_Fixed_Position_Velocity.csv'
    c_path = root / f'{sat_prefix}_Sat_Classical_Orbit_Elements.csv'
    l_path = root / f'{sat_prefix}_Sat_LLA_Position.csv'
    
    if not p_path.exists() or not c_path.exists() or not l_path.exists():
        print(f"[warn] missing stk files for {sat_prefix}. simulation skipped.")
        return pd.DataFrame(), []

    v = pd.read_csv(p_path)
    k = pd.read_csv(c_path)
    l = pd.read_csv(l_path)
    
    for d in [v, k, l]: 
        d.columns = d.columns.str.strip()
        if "Time (EpSec)" in d.columns:
            d["Time (EpSec)"] = d["Time (EpSec)"].round(4)

    try:
        df = v.merge(k, on="Time (EpSec)").merge(l, on="Time (EpSec)")
    except Exception as e:
        print(f"[error] merge failed for {sat_prefix}: {e}")
        return pd.DataFrame(), []

    if df.empty: return pd.DataFrame(), []

    if window == 'periods':
        return _load_window_periods(df, root, sat_prefix, num_orbits)
    if window != 'perigee_passes':
        raise ValueError(f"unknown window mode '{window}'")
    
    light_path = root / f'{sat_prefix}_Sat_Lighting_Times.csv'
    if light_path.exists():
        sunlight_intervals = parse_lighting_schedule(light_path)
        
        if len(sunlight_intervals) > 0:
            t_min_orig = df['Time (EpSec)'].min()
            first_sun_start = sunlight_intervals[0][0]
            
            if first_sun_start <= t_min_orig and len(sunlight_intervals) > 1:
                t_new_start = sunlight_intervals[1][0]
            else:

                t_new_start = first_sun_start

            df = df[df['Time (EpSec)'] >= t_new_start].copy()
            
            df['Time (EpSec)'] = df['Time (EpSec)'] - t_new_start
            
            shifted_intervals = []
            for s, e in sunlight_intervals:
                if e > t_new_start:

                    shifted_intervals.append((max(0.0, s - t_new_start), e - t_new_start))
            sunlight_intervals = shifted_intervals
    else:
        # Fallback if no lighting file exists: zero out the timeline anyway
        t_min = df['Time (EpSec)'].min()
        df['Time (EpSec)'] = df['Time (EpSec)'] - t_min
        t_max = df['Time (EpSec)'].max()
        sunlight_intervals = [(0.0, t_max)]
    if 'True Anomaly (deg)' in df.columns:
        ta = df['True Anomaly (deg)'].values
        diffs = np.diff(ta) 
        # Wraps from ~360 back to 0 will result in a large negative difference
        wrap_indices = np.where(diffs < -300)[0]
        if len(wrap_indices) > 0 and len(wrap_indices) >= num_orbits:
            cutoff_idx = wrap_indices[num_orbits - 1]
            df = df.iloc[:cutoff_idx+1].copy()
            t_max_new = df['Time (EpSec)'].max()
            sunlight_intervals = [(s, min(e, t_max_new)) for s, e in sunlight_intervals if s <= t_max_new]

    print(f"[info] loaded {len(df)} rows of orbit data for {sat_prefix}, synchronized to first full sunlight.")
    df.attrs['window'] = {'mode': 'perigee_passes', 'num_orbits': num_orbits}
    return df, sunlight_intervals

def _load_window_periods(df, root, sat_prefix, num_orbits):
    period = estimate_orbital_period(df)
    if period['nodal_period_s'] is None:
        raise ValueError(f"could not estimate the orbital period for {sat_prefix} (fewer than 2 node crossings)")

    light_path = root / f'{sat_prefix}_Sat_Lighting_Times.csv'
    sunlight_intervals = parse_lighting_schedule(light_path) if light_path.exists() else []
    t_min_orig = df['Time (EpSec)'].min()
    if sunlight_intervals:
        # same start convention as the legacy loader: the first *full* sunlight interval
        first_sun_start = sunlight_intervals[0][0]
        t0 = sunlight_intervals[1][0] if (first_sun_start <= t_min_orig and len(sunlight_intervals) > 1) else first_sun_start
    else:
        t0 = t_min_orig
        sunlight_intervals = [(t_min_orig, df['Time (EpSec)'].max())]

    window_s = num_orbits * period['nodal_period_s']
    times = df['Time (EpSec)'].to_numpy()
    # keep one sample on each side of [t0, t0 + window_s] so interpolation never extrapolates
    i0 = max(0, int(np.searchsorted(times, t0, side='right')) - 1)
    i1 = min(len(times) - 1, int(np.searchsorted(times, t0 + window_s, side='left')))
    if times[i1] < t0 + window_s:
        print(f"[warn] {sat_prefix} export ends {t0 + window_s - times[i1]:.1f} s before the requested window; truncating")
        window_s = times[i1] - t0
    df = df.iloc[i0:i1 + 1].copy()
    df['Time (EpSec)'] = df['Time (EpSec)'] - t0

    shifted = [(max(0.0, s - t0), min(e - t0, window_s)) for s, e in sunlight_intervals if e > t0 and s - t0 < window_s]
    df.attrs['window'] = {
        'mode': 'periods',
        'num_orbits': num_orbits,
        'start_epsec': float(t0),
        'window_s': float(window_s),
        **period,
    }
    print(f"[info] {sat_prefix}: start EpSec {t0:.3f} (first full sunlight), nodal period {period['nodal_period_s']:.3f} s "
          f"(Keplerian {period['keplerian_period_s']:.3f} s), window {num_orbits} x period = {window_s:.3f} s")
    return df, shifted

def interpolate_orbit(df, sunlight_intervals, dt, cfg):
    # generate a high resolution timeline matching the sim dt
    if df.empty: return pd.DataFrame()
    
    win = df.attrs.get('window', {})
    if win.get('mode') == 'periods':
        # epochs [0, window) starting exactly at the sunlight start
        new_times = np.arange(0.0, win['window_s'], dt)
    else:
        t_start = df['Time (EpSec)'].min()
        t_end = df['Time (EpSec)'].max()
        new_times = np.arange(t_start, t_end, dt)
    
    cols = ['x (km)', 'y (km)', 'z (km)', 'vx (km/sec)', 'vy (km/sec)', 'vz (km/sec)', 'Alt (km)']
    new_data = {'Time (EpSec)': new_times}
    for c in cols:
        new_data[c] = np.interp(new_times, df['Time (EpSec)'], df[c])
    
    is_lit = np.zeros_like(new_times)
    for s, e in sunlight_intervals:
        mask = (new_times >= s) & (new_times <= e)
        is_lit[mask] = 1.0
    new_data['is_lit'] = is_lit
    new_df = pd.DataFrame(new_data)

    # calc optical and dynamic properties
    new_df['gsd_m'] = (new_df['Alt (km)'] * cfg['pixel_pitch_um']) / cfg['focal_length_mm']
    new_df['swath_km'] = (new_df['gsd_m'] * cfg['sensor_res']) / 1000.0
    
    r = new_df[['x (km)', 'y (km)', 'z (km)']].values
    v = new_df[['vx (km/sec)', 'vy (km/sec)', 'vz (km/sec)']].values
    r_norm = np.linalg.norm(r, axis=1, keepdims=True)
    v_vert = np.sum(v * (r/r_norm), axis=1, keepdims=True) * (r/r_norm)
    v_horiz = np.linalg.norm(v - v_vert, axis=1)
    if cfg.get('ground_speed_mode', 'surface') == 'surface':
        # ground-track speed: horizontal Earth-fixed velocity scaled from the orbit radius to the surface
        v_ground = v_horiz * cfg.get('earth_radius_km', 6378.137) / r_norm[:, 0]
    else:
        # legacy: horizontal Earth-fixed speed at the satellite's radius
        v_ground = v_horiz
    
    new_df['v_ground_km_s'] = v_ground
    new_df['dwell_time_s'] = new_df['swath_km'] / (v_ground + 1e-9)

    # set logic for altitude thresholds
    is_low_alt = new_df['Alt (km)'] <= cfg['alt_threshold_km']
    target_size_km = np.where(is_low_alt, cfg['low_alt_target_km'], cfg['high_alt_target_km'])
    min_px = np.where(is_low_alt, cfg['low_alt_min_px'], cfg['high_alt_min_px'])
    
    target_size_m = target_size_km * 1000.0
    new_df['px_per_object'] = target_size_m / new_df['gsd_m']
    
    if cfg.get('tile_count_mode', 'ceil') == 'ceil':
        # whole tiles: ceil(R / D_in)^2 (= 19 x 19 = 361 for 4096 / 224), same count the frame grouping uses
        max_tiles_per_frame = np.ceil(cfg['sensor_res'] / cfg['tpu_dim'])**2
    else:
        # legacy: fractional tile count (R / D_in)^2
        max_tiles_per_frame = (cfg['sensor_res'] / cfg['tpu_dim'])**2 
    
    new_df['tiles_per_frame'] = np.where(new_df['px_per_object'] < min_px, 0.0, max_tiles_per_frame)
    new_df['demand_infs_per_sec'] = new_df['tiles_per_frame'] / new_df['dwell_time_s'] 
    new_df['current_target_km'] = target_size_km
    
    return new_df