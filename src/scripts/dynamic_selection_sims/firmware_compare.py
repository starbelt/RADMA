## firmware_compare.py
#
# Firmware-vs-simulator agreement check. Feeds a simulator-exported *_frame_budgets.csv through the
# firmware scheduler (src/libs/radma_scheduler.cc, compiled for the host with the system g++ via
# tests/host_harness/frame_budget_harness.cc) and compares its per-frame choice against the Python
# selection rule (ContinuousSatSim._select_model) evaluated on the same budgets and the same model table
# (kAvailableModels in src/libs/radma_data.h).
#
# Two Python variants are compared:
#   python_rule      : the simulator's rule as-is -- continuous n = min(T/tau, E/e, N), N = ceil(R/D)^2
#                      tiles per frame (what the simulator's frame accumulator assumes)
#   python_fw_discrete: same argmax, but with the firmware's discretization -- n = floor(.) and
#                      N = kNumTiles = floor(R^2 / D^2)
#
#   python firmware_compare.py ../../../results/case_studies/sso/SSO_01_Baseline_frame_budgets.csv
#
# Standard library only (no numpy/pandas needed).

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LIBS = REPO / 'src/libs'
HARNESS_SRC = REPO / 'tests/host_harness/frame_budget_harness.cc'
HARNESS_BIN = REPO / 'tests/build_test/frame_budget_harness'


def parse_firmware_models(radma_data_h):
    # first (active) kAvailableModels table; the commented-out full table follows it
    text = Path(radma_data_h).read_text()
    start = text.index('constexpr ModelProfile kAvailableModels[] = {')
    body = text[start:text.index('};', start)]
    pat = re.compile(r'\{"([^"]+)",\s*\w+,\s*([\d.]+)f,\s*([\d.]+)f,\s*([\d.]+)f\}')
    return [{'name': n, 'time_ms': float(t), 'energy_mj': float(e), 'acc': float(a)} for n, t, e, a in pat.findall(body)]


def parse_sensor(sensor_h):
    text = Path(sensor_h).read_text()
    width = int(re.search(r'kSensorWidth\s*=\s*(\d+)', text).group(1))
    dim = int(re.search(r'kModelInputWidth\s*=\s*(\d+)', text).group(1))
    return width, dim


def build_harness(tiles=None):
    """Build the harness against src/libs, or (tiles=N) against a temporary copy of src/libs whose
    kNumTiles is replaced by N -- a what-if that leaves the firmware sources untouched."""
    HARNESS_BIN.parent.mkdir(parents=True, exist_ok=True)
    if tiles is None:
        libs, out = LIBS, HARNESS_BIN
    else:
        libs = Path(tempfile.mkdtemp(prefix='radma_libs_'))
        for f in LIBS.iterdir():
            if f.is_file():
                shutil.copy(f, libs / f.name)
        data_h = libs / 'radma_data.h'
        text, n = re.subn(r'const int kNumTiles\s*=[^;]*;', f'const int kNumTiles = {int(tiles)};', data_h.read_text())
        if n != 1:
            raise RuntimeError('could not patch kNumTiles in radma_data.h copy')
        data_h.write_text(text)
        out = HARNESS_BIN.with_name(f'{HARNESS_BIN.name}_tiles{int(tiles)}')
    cmd = ['g++', '-std=c++17', '-O2', '-I', str(libs), str(HARNESS_SRC), str(libs / 'radma_scheduler.cc'), '-o', str(out)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    if tiles is not None:
        shutil.rmtree(libs, ignore_errors=True)
        cmd = [c.replace(str(libs), f'<copy of src/libs with kNumTiles={int(tiles)}>') for c in cmd]
    cmd = [c.replace(str(REPO) + '/', '') for c in cmd]
    return cmd, out


def python_pick(models, time_ms, energy_mj, n_cap, discrete):
    best_i, best_score = -1, -1.0
    for i, m in enumerate(models):
        n = min(time_ms / m['time_ms'], energy_mj / m['energy_mj'])
        if discrete:
            n = math.floor(n)
        n = min(n, n_cap)
        if discrete and n <= 0:
            continue
        score = n * m['acc']
        if score > best_score:
            best_i, best_score = i, score
    return best_i


def compare_file(path, harness, models, n_sim, n_cap):
    with open(path) as f:
        fw = list(csv.DictReader(subprocess.run([str(harness)], stdin=f, capture_output=True, text=True,
                                                check=True).stdout.splitlines()))
    agree_rule = agree_disc = 0
    mismatches, fw_counts, py_counts = [], {}, {}
    for k, row in enumerate(fw):
        fw_idx = int(row['idx'])
        # the float32-rounded budgets the firmware actually saw
        t_ms, e_mj = float(row['time_budget_ms']), float(row['energy_budget_mj'])
        p_rule = python_pick(models, t_ms, e_mj, n_sim, discrete=False)
        p_disc = python_pick(models, t_ms, e_mj, n_cap, discrete=True)
        agree_rule += int(p_rule == fw_idx)
        agree_disc += int(p_disc == fw_idx)
        fw_name = models[fw_idx]['name'] if fw_idx >= 0 else 'none'
        fw_counts[fw_name] = fw_counts.get(fw_name, 0) + 1
        py_counts[models[p_rule]['name']] = py_counts.get(models[p_rule]['name'], 0) + 1
        if p_rule != fw_idx and len(mismatches) < 5:
            mismatches.append({'frame': k, 'time_ms': t_ms, 'energy_mj': e_mj, 'firmware': fw_name,
                               'python_rule': models[p_rule]['name']})
    n = len(fw)
    return {
        'frames': n,
        'firmware_tile_cap': n_cap,
        'agree_python_rule': agree_rule, 'agree_python_rule_frac': agree_rule / n if n else None,
        'agree_python_fw_discrete': agree_disc, 'agree_python_fw_discrete_frac': agree_disc / n if n else None,
        'firmware_selection_counts': fw_counts,
        'python_rule_selection_counts': py_counts,
        'first_mismatches_vs_python_rule': mismatches,
    }


def main():
    ap = argparse.ArgumentParser(description="Firmware scheduler vs simulator selection rule on exported frame budgets")
    ap.add_argument('budgets_csv', nargs='+')
    ap.add_argument('--json-out', default=None)
    ap.add_argument('--what-if-tiles', type=int, nargs='*', default=[361],
                    help="also build the harness from a temporary copy of src/libs with kNumTiles = N")
    args = ap.parse_args()

    models = parse_firmware_models(LIBS / 'radma_data.h')
    width, dim = parse_sensor(LIBS / 'sensor_configs.h')
    n_sim = math.ceil(width / dim) ** 2              # simulator's tiles per frame
    n_fw = math.floor(width * width / (dim * dim))    # firmware kNumTiles

    harnesses = {'firmware_as_is': build_harness() + (n_fw,)}
    for n in args.what_if_tiles or []:
        harnesses[f'firmware_kNumTiles_{n}'] = build_harness(tiles=n) + (n,)

    report = {'firmware_models': [m['name'] for m in models],
              'tiles_per_frame_simulator': n_sim, 'kNumTiles_firmware': n_fw,
              'python_rule': 'continuous n = min(T/tau, E/e, N_sim), argmax a*n (selection_case_studies._select_model)',
              'python_fw_discrete': 'floor(n), capped at the harness tile count, skip n <= 0 (RadmaScheduler logic)',
              'builds': {k: ' '.join(v[0]) for k, v in harnesses.items()}, 'files': {}}
    for path in args.budgets_csv:
        report['files'][str(path)] = {}
        for name, (_, binary, cap) in harnesses.items():
            r = compare_file(path, binary, models, n_sim, cap)
            report['files'][str(path)][name] = r
            print(f"{Path(path).name} [{name}]: {r['frames']} frames | == python rule: {r['agree_python_rule']}/{r['frames']} | "
                  f"== python rule w/ firmware discretization (cap {cap}): {r['agree_python_fw_discrete']}/{r['frames']}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {args.json_out}")


if __name__ == '__main__':
    main()
