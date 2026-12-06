"""
Offline (clairvoyant) upper bound on cumulative expected correct inferences, free switching.

    max  sum_{i,t} a_i x_{i,t}
    s.t. sum_i tau_i x_{i,t} <= dt                      (time)
         sum_i x_{i,t}       <= N(t)                    (demand)
         E_{t+1} = E_t + (P_sol(t) - P_base) dt - sum_i e_i x_{i,t} - spill_t
         E_dis <= E_{t+1} <= E_max,  spill_t >= 0,  x >= 0,  E_0 = initial_charge_pct * E_max

at the simulator's own 1 s epochs (no aggregation). (P_sol - P_base) dt and N(t) are read from the per-epoch
values the simulator itself used (epoch_inputs.npz written by run_experiments.py), so the LP sees exactly the
same environment. Models are restricted to the Pareto set in (a up, tau down, e down); a dominated model's
x can always be moved to its dominator without violating any constraint or lowering the objective, so the
restriction does not change the optimum (checked with --all-models).

    python oracle_lp.py --orbit SSO eLEO [--variant base_free] [--all-models]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog

from revsim import RESULTS, MODEL_JSON


def load_models():
    df = pd.read_json(MODEL_JSON)
    df = df[df['Source'] == 'Custom'].copy()
    df['a'] = df['Top-1 Accuracy'] / 100.0
    df['tau'] = df['Measured Inference Time (ms)'] / 1000.0
    df['e'] = df['Energy per Inference (mJ)'] / 1000.0
    return df.reset_index(drop=True)


def pareto(df):
    keep = []
    for i, r in df.iterrows():
        dom = ((df['a'] >= r['a']) & (df['tau'] <= r['tau']) & (df['e'] <= r['e']) &
               ((df['a'] > r['a']) | (df['tau'] < r['tau']) | (df['e'] < r['e'])))
        if not dom.any():
            keep.append(i)
    return df.loc[keep].reset_index(drop=True)


def solve(models, env_j, demand, e0, emin, emax, dt):
    T = len(env_j)
    M = len(models)
    a, tau, e = (models[c].to_numpy() for c in ('a', 'tau', 'e'))
    nx = M * T
    # variable order: x[t*M + i], E[1..T] (T), spill (T)
    iE, iS = nx, nx + T
    nv = nx + 2 * T
    c = np.zeros(nv)
    c[:nx] = -np.tile(a, T)

    rows = np.repeat(np.arange(T), M)
    cols = np.arange(nx)
    A_time = sp.csr_matrix((np.tile(tau, T), (rows, cols)), shape=(T, nv))
    A_dem = sp.csr_matrix((np.ones(nx), (rows, cols)), shape=(T, nv))
    A_ub = sp.vstack([A_time, A_dem]).tocsr()
    b_ub = np.concatenate([np.full(T, dt), demand])

    # E_{t+1} - E_t + sum e x + spill = env_t   (E_0 is a constant moved to the rhs)
    r_x = np.repeat(np.arange(T), M)
    data = [np.tile(e, T), np.ones(T), -np.ones(T - 1), np.ones(T)]
    rr = [r_x, np.arange(T), np.arange(1, T), np.arange(T)]
    cc = [np.arange(nx), iE + np.arange(T), iE + np.arange(T - 1), iS + np.arange(T)]
    A_eq = sp.csr_matrix((np.concatenate(data), (np.concatenate(rr), np.concatenate(cc))), shape=(T, nv))
    b_eq = env_j.copy()
    b_eq[0] += e0

    bounds = np.zeros((nv, 2))
    bounds[:, 1] = np.inf
    bounds[iE:iE + T] = (emin, emax)
    t0 = time.time()
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    wall = time.time() - t0
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    x = res.x[:nx].reshape(T, M)
    E = res.x[iE:iE + T]
    spill = res.x[iS:]
    return {
        'objective': float(-res.fun), 'status': res.message, 'wall_s': wall, 'n_vars': int(nv),
        'n_rows': int(A_ub.shape[0] + A_eq.shape[0]), 'nnz': int(A_ub.nnz + A_eq.nnz),
        'processed_infs': float(x.sum()), 'demand_served_frac': float(x.sum() / demand.sum()),
        'spill_j': float(spill.sum()), 'final_E_j': float(E[-1]), 'min_E_j': float(E.min()),
        'model_share_of_infs': {n: float(v) for n, v in zip(models['Model name'], x.sum(0) / x.sum()) if v > 1e-4},
    }, x, E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orbit', nargs='+', default=['SSO', 'eLEO'])
    ap.add_argument('--variant', default='base_free')
    ap.add_argument('--all-models', action='store_true', help="also solve with all 36 models (dominance check)")
    args = ap.parse_args()

    allm = load_models()
    nd = pareto(allm)
    print(f"non-dominated models: {len(nd)}: {nd['Model name'].tolist()}")
    out = {'scipy_version': scipy.__version__, 'method': 'highs (scipy.optimize.linprog)',
           'aggregation': 'none (1 s epochs, identical to the simulator)',
           'non_dominated_models': nd['Model name'].tolist(), 'orbits': {}}
    for orbit in args.orbit:
        d = RESULTS / 'sims' / orbit / args.variant
        z = np.load(d / 'epoch_inputs.npz')
        comp = json.loads((d / 'compact.json').read_text())
        env_j, demand = z['env_j'].astype(float), z['demand'].astype(float)
        e0, emin, emax, dt = float(z['e0_j']), float(z['edis_j']), float(z['cap_j']), float(z['dt'])
        res, x, E = solve(nd, env_j, demand, e0, emin, emax, dt)
        o = {'lp_E_dis_floor': res}
        if args.all_models:
            res_all, _, _ = solve(allm, env_j, demand, e0, emin, emax, dt)
            o['lp_all36_E_dis_floor'] = res_all
        # rigorous common bound for policies that dip below E_dis while latched off: floor = lowest battery
        # any compared policy reached
        mins = [comp['radma']['min_soc_frac']] + [b['min_soc_frac'] for b in comp['static'].values()] + \
               [b['min_soc_frac'] for b in comp['paced'].values()]
        floor = min(mins) * emax
        res_f, _, _ = solve(nd, env_j, demand, e0, min(floor, emin), emax, dt)
        res_f['floor_soc_frac'] = min(mins)
        o['lp_lowest_policy_floor'] = res_f
        ub = res['objective']
        r = comp['radma']['cum_correct_infs']
        bs, bp = comp['best_static'], comp['best_paced']
        o['pct_of_bound'] = {
            'radma_free': 100 * r / ub,
            f"best_static ({bs['model']})": 100 * bs['cum_correct_infs'] / ub,
            f"best_paced ({bp['model']})": 100 * bp['cum_correct_infs'] / ub,
            'static Grid A1.25 D06': 100 * comp['static']['Grid A1.25 D06']['cum_correct_infs'] / ub,
            'paced Grid A1.25 D06': 100 * comp['paced']['Grid A1.25 D06']['cum_correct_infs'] / ub,
            'static Grid A0.25 D02': 100 * comp['static']['Grid A0.25 D02']['cum_correct_infs'] / ub,
            'static Grid A1.5 D10': 100 * comp['static']['Grid A1.5 D10']['cum_correct_infs'] / ub,
        }
        o['pct_of_lowest_floor_bound'] = {k: v * ub / res_f['objective'] for k, v in o['pct_of_bound'].items()}
        o['sim_reference'] = {'radma_free': r, 'best_static': bs, 'best_paced': bp,
                              'total_demand': float(demand.sum())}
        out['orbits'][orbit] = o
        pd.DataFrame(x, columns=nd['Model name']).assign(E_j=E).to_csv(RESULTS / f'oracle_lp_{orbit}_solution.csv.gz',
                                                                      index=False, float_format='%.6g')
        print(orbit, json.dumps({k: v for k, v in o.items() if k != 'sim_reference'}, indent=1))
    (RESULTS / 'oracle_lp.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
