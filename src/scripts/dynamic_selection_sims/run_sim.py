## run_sim.py
#
# Single CLI entry point for the dynamic-selection case studies. Every run writes a machine-readable
# summary.json (headline metrics for RADMA and every static baseline) next to its figures, so paper
# numbers can be cited straight from the JSON. See README.md in this directory for examples.
#
#   python run_sim.py run   --orbit SSO                                   # original cost-free rule
#   python run_sim.py run   --orbit eLEO --switching measured --policy breakeven
#   python run_sim.py suite --orbit eLEO SSO --mults 1 2 5                 # (a)/(b)/(c) + multiplier sweep
#   python run_sim.py figures                                              # paper figures (EVAL_*, MOTIVATION_variable)

import os
# reproducible PDF metadata (matplotlib honours SOURCE_DATE_EPOCH); must be set before plotting
os.environ.setdefault('SOURCE_DATE_EPOCH', '0')

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from selection_case_studies import ContinuousSatSim, ROOT_DIR, write_summary_json
from switching_costs import load_switching_costs
from plotting_utils import plot_switching_comparison, plot_case_eval, plot_motivation_variable

ORBITS = {
    'eLEO': {'cfg': ContinuousSatSim.get_eleo_config, 'num_orbits': 3, 'dir': 'eleo'},
    'SSO': {'cfg': ContinuousSatSim.get_sso_config, 'num_orbits': 3, 'dir': 'sso'},
    'HEO': {'cfg': ContinuousSatSim.get_heo_config, 'num_orbits': 1, 'dir': 'heo'},
}

POLICY_TAGS = {'greedy': 'b_greedy', 'breakeven': 'c_breakeven', 'hysteresis': 'h_hysteresis'}
POLICY_LABELS = {'greedy': 'Greedy + switch cost', 'breakeven': 'Break-even + switch cost',
                 'hysteresis': 'Hysteresis + switch cost'}


def _parse_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _parse_events(text):
    if text is None:
        return None
    p = Path(text)
    raw = p.read_text() if p.exists() else text
    events = json.loads(raw)
    if not isinstance(events, list):
        raise SystemExit("--events must be a JSON list of event dicts")
    return events


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _git_info():
    try:
        commit = subprocess.run(['git', '-C', str(ROOT_DIR), 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', str(ROOT_DIR), 'status', '--porcelain', '--', 'src', 'data',
                                     'model_switching_results.json'],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {'git_commit': commit, 'git_dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'git_commit': None, 'git_dirty': None}


def build_config(args):
    orbit = ORBITS[args.orbit]
    cfg = orbit['cfg']()
    for item in args.set or []:
        if '=' not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got '{item}'")
        key, val = item.split('=', 1)
        if key not in cfg:
            raise SystemExit(f"--set: unknown config key '{key}' (known: {', '.join(sorted(cfg))})")
        cfg[key] = _parse_value(val)
    if getattr(args, 'legacy_model', False):
        cfg.update({'ground_speed_mode': 'orbital', 'tile_count_mode': 'continuous', 'baseline_mode': 'legacy'})
    return cfg


def make_sim(args, orbit_name, out_dir):
    return ContinuousSatSim(
        orbit_data_path=args.stk_dir,
        model_json_path=args.model_json,
        output_dir=out_dir,
        sat_prefix=orbit_name,
        num_orbits=args.num_orbits or ORBITS[orbit_name]['num_orbits'],
        model_source=args.model_source,
        window=args.window,
    )


def make_switching(args, sim, multiplier, add_s, add_j):
    return load_switching_costs(args.switching_json, sim.models['Model name'].tolist(), model_dir=args.model_dir,
                                multiplier=multiplier, add_s=add_s, add_j=add_j)


def run_meta(args, orbit_name, extra=None):
    inputs = {
        'model_json': (args.model_json, _sha256(args.model_json)),
        'switching_json': (args.switching_json, _sha256(args.switching_json) if Path(args.switching_json).exists() else None),
    }
    for f in sorted(Path(args.stk_dir).glob(f"{orbit_name}_Sat_*.csv")):
        inputs[f.name] = (f, _sha256(f))
    meta = {
        'command': ' '.join([Path(sys.argv[0]).name] + sys.argv[1:]),
        'inputs': {k: {'path': os.path.relpath(p, ROOT_DIR), 'sha256': h} for k, (p, h) in inputs.items()},
        **_git_info(),
    }
    meta.update(extra or {})
    return meta


def save_timeseries(logs, path):
    pd.DataFrame(logs).to_csv(path, index=False)


def run_one(sim, args, orbit_name, case_name, cfg, events, run_dir, switching, make_plots, meta_extra):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sim.output_dir = run_dir
    logs = sim.run_case_study(case_name, config_overrides=cfg, events=events, switching=switching,
                              make_plots=make_plots, summary_path=run_dir / 'summary.json',
                              run_meta=run_meta(args, orbit_name, meta_extra))
    if args.save_timeseries:
        save_timeseries(logs, run_dir / f"{case_name}_timeseries.csv")
    return logs, sim.last_summary


def cmd_run(args):
    orbit = ORBITS[args.orbit]
    cfg = build_config(args)
    cfg['switch_policy'] = args.policy
    cfg['charge_initial_load'] = not args.no_initial_load_charge
    events = _parse_events(args.events)

    if args.switching == 'off':
        tag = 'nocost'
    else:
        tag = f"cost_x{args.switch_mult:g}" + (f"_add{args.switch_add_s:g}s{args.switch_add_j:g}J"
                                                if (args.switch_add_s or args.switch_add_j) else '')
    case_name = args.case_name or f"{args.orbit}_{args.policy}_{tag}"
    out_root = Path(args.out_dir) if args.out_dir else ROOT_DIR / 'results/case_studies' / orbit['dir'] / 'runs'
    run_dir = out_root / case_name

    sim = make_sim(args, args.orbit, run_dir)
    switching = None
    if args.switching == 'measured':
        switching = make_switching(args, sim, args.switch_mult, args.switch_add_s, args.switch_add_j)
    meta_extra = {'switch_multiplier': args.switch_mult if switching else None,
                  'switch_add_s': args.switch_add_s if switching else None,
                  'switch_add_j': args.switch_add_j if switching else None}
    run_one(sim, args, args.orbit, case_name, cfg, events, run_dir, switching, not args.no_plots, meta_extra)


def _row(summary, label, policy, mult):
    r = summary['radma']
    return {
        'case_name': summary['case_name'],
        'variant': label,
        'policy': policy,
        'switch_multiplier': mult,
        'cum_correct_infs': r['cum_correct_infs'],
        'processed_infs': r['processed_infs'],
        'demand_served_frac': r['demand_served_frac'],
        'model_loads': r['model_loads'],
        'model_selection_changes': r['model_selection_changes'],
        'switch_time_total_s': r['switch_time_total_s'],
        'switch_energy_total_j': r['switch_energy_total_j'],
        'time_in_state_s': r['time_in_state_s'],
        'dropped_infs': r['dropped_infs'],
        'min_soc_frac': r['min_soc_frac'],
        'time_below_disable_s': r['time_below_disable_s'],
        'improvement_pct_vs_baseline': {k: b['radma_improvement_pct'] for k, b in summary['baselines'].items()},
        'baseline_cum_correct_infs': {k: b['cum_correct_infs'] for k, b in summary['baselines'].items()},
    }


def cmd_suite(args):
    for orbit_name in args.orbit:
        orbit = ORBITS[orbit_name]
        args_orbit = argparse.Namespace(**{**vars(args), 'orbit': orbit_name})
        base_cfg = build_config(args_orbit)
        base_cfg['charge_initial_load'] = not args.no_initial_load_charge
        events = _parse_events(args.events)
        out_root = (Path(args.out_dir) / orbit['dir']) if args.out_dir else \
            ROOT_DIR / 'results/case_studies' / orbit['dir'] / 'switching_suite'
        out_root.mkdir(parents=True, exist_ok=True)

        sim = make_sim(args, orbit_name, out_root)
        rows, series_logs, sweep = [], {}, {}

        # (a) original greedy rule, no switching cost
        cfg_a = dict(base_cfg, switch_policy='greedy')
        case_a = f"{orbit_name}_a_greedy_nocost"
        logs_a, sum_a = run_one(sim, args, orbit_name, case_a, cfg_a, events, out_root / case_a, None,
                                not args.no_plots, {'variant': 'a'})
        rows.append(_row(sum_a, 'a', 'greedy', 0.0))
        series_logs['a'] = (logs_a, sim.last_naive_states)
        ref_total = sum_a['radma']['cum_correct_infs']

        # consistency check: the switching code path with zero-cost loads must reproduce (a)
        zero = make_switching(args, sim, 0.0, 0.0, 0.0)
        case_z = f"{orbit_name}_a_greedy_zerocost_switchpath"
        _, sum_z = run_one(sim, args, orbit_name, case_z, cfg_a, events, out_root / case_z, zero, False,
                           {'variant': 'a-check'})
        consistency = {
            'a_cum_correct_infs': ref_total,
            'zero_cost_switch_path_cum_correct_infs': sum_z['radma']['cum_correct_infs'],
            'abs_diff': abs(sum_z['radma']['cum_correct_infs'] - ref_total),
        }

        # (b)/(c)[/(h)] with measured switching cost, swept over the multiplier
        for mult in args.mults:
            switching = make_switching(args, sim, mult, args.switch_add_s, args.switch_add_j)
            for policy in args.policies:
                cfg_p = dict(base_cfg, switch_policy=policy)
                case = f"{orbit_name}_{POLICY_TAGS[policy]}_cost_x{mult:g}"
                plots = (not args.no_plots) and mult in args.plot_mults
                logs_p, sum_p = run_one(sim, args, orbit_name, case, cfg_p, events, out_root / case, switching, plots,
                                        {'variant': POLICY_TAGS[policy][0], 'switch_multiplier': mult,
                                         'switch_add_s': args.switch_add_s, 'switch_add_j': args.switch_add_j})
                rows.append(_row(sum_p, POLICY_TAGS[policy][0], policy, mult))
                sweep.setdefault(POLICY_LABELS[policy], {})[mult] = (sum_p['radma']['cum_correct_infs'],
                                                                     sum_p['radma']['model_loads'])
                if mult == args.mults[0]:
                    series_logs[policy] = (logs_p, None)

        suite = {
            'orbit': orbit_name,
            'mults': args.mults,
            'policies': args.policies,
            'switch_add_s': args.switch_add_s,
            'switch_add_j': args.switch_add_j,
            'charge_initial_load': not args.no_initial_load_charge,
            'consistency_check': consistency,
            'runs': rows,
            'run_meta': run_meta(args, orbit_name),
        }
        write_summary_json(suite, out_root / f"{orbit_name}_switching_suite.json")
        print(f"Wrote suite summary: {out_root / f'{orbit_name}_switching_suite.json'}")

        if not args.no_plots:
            logs_a, naive_a = series_logs['a']
            series = [{'label': 'RADMA, no switch cost (a)', 't': logs_a['time_rel'], 'cum': logs_a['cum_correct'],
                       'color': 'black', 'linestyle': '-'}]
            styles = {'greedy': ('#E5751F', '--'), 'breakeven': ('#861F41', '-'), 'hysteresis': ('#51c29b', '-.')}
            for policy in args.policies:
                lg, _ = series_logs[policy]
                c, ls = styles[policy]
                series.append({'label': f"{POLICY_LABELS[policy]} ({args.mults[0]:g}x)", 't': lg['time_rel'],
                               'cum': lg['cum_correct'], 'color': c, 'linestyle': ls})
            if 'High_Accuracy' in naive_a:
                series.append({'label': f"Static {naive_a['High_Accuracy']['model']['Model name']}",
                               't': logs_a['time_rel'], 'cum': naive_a['High_Accuracy']['logs_cum_correct'],
                               'color': 'tab:blue', 'linestyle': ':', 'alpha': 0.8})
            bar_colors = {POLICY_LABELS[p]: styles[p][0] for p in args.policies}
            fig = plot_switching_comparison(series, sweep, ref_total, orbit_name, out_root, bar_colors=bar_colors)
            print(f"Wrote comparison figure: {fig}")


def cmd_figures(args):
    """Paper figures from the cost-free reference rule (variant a) at the preset window."""
    out_root = Path(args.out_dir) if args.out_dir else ROOT_DIR / 'results/plots/paper_figures'
    out_root.mkdir(parents=True, exist_ok=True)
    runs = {}
    for orbit_name in ('eLEO', 'SSO'):
        a = argparse.Namespace(**{**vars(args), 'orbit': orbit_name})
        cfg = build_config(a)
        cfg['switch_policy'] = 'greedy'
        sim = make_sim(a, orbit_name, out_root)
        case = f"{orbit_name}_figures_a_greedy_nocost"
        logs = sim.run_case_study(case, config_overrides=cfg, events=_parse_events(args.events), make_plots=False,
                                  summary_path=out_root / f"{case}_summary.json", run_meta=run_meta(a, orbit_name))
        runs[orbit_name] = (sim, cfg, logs, sim.last_naive_states)

    sim, cfg, logs, naive = runs['eLEO']
    period = sim.window_meta.get('nodal_period_s') or logs['time_rel'][-1]
    # epochs are 1 s (sim_dt_s), so per-epoch counts are per-second rates; the dotted curve is total demand,
    # every other curve is expected correct inferences (throughput x top-1 accuracy)
    case_kw = dict(ylabel='Inferences per second', demand_label='Demand\n(total inferences)',
                   sel_title='RADMA, expected correct', spread_colors=True)
    f = plot_case_eval(logs, naive, 'Maximizing Correct Inferences under\nVariable Workloads in eLEO', out_root,
                       'EVAL_eLEO_case.pdf',
                       [('High_Accuracy', 'Static α=1.25 D=6\n(accurate on-chip)', 'tab:green', (0, (4, 2.5))),
                        ('True_Naive', 'Static α=1.50 D=10\n(max. accuracy)', 'tab:blue', '-.'),
                        ('Fastest', 'Static α=0.25 D=2\n(max. inf./s)', 'tab:red', (0, (1, 1)))],
                       xlim=(0, period), annotate='apsides', **case_kw)
    print(f"Wrote {f}")
    eleo_logs = logs

    sim, cfg, logs, naive = runs['SSO']
    period = sim.window_meta.get('nodal_period_s') or logs['time_rel'][-1]
    f = plot_case_eval(logs, naive, 'Maximizing Correct Inferences under\nPower Constraints in a Polar Orbit', out_root,
                       'EVAL_SSO_case.pdf',
                       [('High_Accuracy', 'Static α=1.25 D=6', 'tab:green', (0, (4, 2.5))),
                        ('Cheapest', 'Static α=0.25 D=2\n(max. inf./J)', 'tab:blue', '-.')],
                       xlim=(0, 1.17 * period), annotate='eclipse', **case_kw)
    print(f"Wrote {f}")
    f = plot_motivation_variable(eleo_logs, naive['High_Accuracy']['logs_battery_wh'], logs, cfg, out_root,
                                 filename='MOTIVATION_variable.pdf')
    print(f"Wrote {f}")


def main():
    parser = argparse.ArgumentParser(description="RADMA dynamic model-selection orbit simulations")
    sub = parser.add_subparsers(dest='command', required=True)

    def common(p):
        p.add_argument('--num-orbits', type=int, default=None,
                       help="orbital periods to simulate (default: orbit preset); with --window perigee_passes, "
                            "the number of true-anomaly wraps instead")
        p.add_argument('--window', choices=['periods', 'perigee_passes'], default='periods',
                       help="'periods' (default): exactly num_orbits x nodal period from the first full sunlight; "
                            "'perigee_passes': legacy cut at the num_orbits-th true-anomaly wrap")
        p.add_argument('--legacy-model', action='store_true',
                       help="pre-journal workload/baseline model: speed at orbit radius, (R/D)^2 tiles, legacy static baselines")
        p.add_argument('--model-source', default='Custom', help="'Source' filter on the characterization json")
        p.add_argument('--set', action='append', metavar='KEY=VALUE', help="override a config key (JSON value), repeatable")
        p.add_argument('--events', default=None, help="JSON list (inline or path) of events: start, duration, "
                                                       "power_w, extra_demand_ips, solar_scale, blocked")
        p.add_argument('--out-dir', default=None, help="output root (default: results/case_studies/<orbit>/...)")
        p.add_argument('--no-plots', action='store_true')
        p.add_argument('--save-timeseries', action='store_true', help="also write the per-epoch log as CSV")
        p.add_argument('--no-initial-load-charge', action='store_true',
                       help="start RADMA and every static baseline with their first model preloaded for free")
        p.add_argument('--switching-json', default=str(ROOT_DIR / 'model_switching_results.json'))
        p.add_argument('--model-dir', default=str(ROOT_DIR / 'data/models/coral_target'),
                       help="compiled .tflite models (sizes for the linear-fit fallback)")
        p.add_argument('--model-json', default=str(ROOT_DIR / 'data/compiled_characterization.json'))
        p.add_argument('--stk-dir', default=str(ROOT_DIR / 'data/stk'))
        p.add_argument('--switch-add-s', type=float, default=0.0, help="additive load time per switch [s]")
        p.add_argument('--switch-add-j', type=float, default=0.0, help="additive load energy per switch [J]")

    p_run = sub.add_parser('run', help="run one case study")
    p_run.add_argument('--orbit', choices=sorted(ORBITS), required=True)
    p_run.add_argument('--case-name', default=None)
    p_run.add_argument('--policy', choices=sorted(POLICY_TAGS), default='greedy')
    p_run.add_argument('--switching', choices=['off', 'measured'], default='off')
    p_run.add_argument('--switch-mult', type=float, default=1.0, help="multiplier on measured s_j and sigma_j")
    common(p_run)
    p_run.set_defaults(func=cmd_run)

    p_suite = sub.add_parser('suite', help="(a) no cost, (b) greedy + cost, (c) break-even + cost, multiplier sweep")
    p_suite.add_argument('--orbit', nargs='+', choices=sorted(ORBITS), default=['eLEO', 'SSO'])
    p_suite.add_argument('--mults', nargs='+', type=float, default=[1.0, 2.0, 5.0])
    p_suite.add_argument('--policies', nargs='+', choices=sorted(POLICY_TAGS), default=['greedy', 'breakeven'])
    p_suite.add_argument('--plot-mults', nargs='+', type=float, default=[1.0],
                         help="multipliers that also get the full per-run figure set")
    common(p_suite)
    p_suite.set_defaults(func=cmd_suite)

    p_fig = sub.add_parser('figures', help="paper figures: EVAL_eLEO_case, EVAL_SSO_case, MOTIVATION_variable")
    common(p_fig)
    p_fig.set_defaults(func=cmd_figures)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
