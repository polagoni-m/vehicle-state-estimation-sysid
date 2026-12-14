"""Compare the C++ EKF with the Python EKF on full recorded logs and time both.

Writes results/cpp_vs_python.json and results/runtime.json.
Requires build/cpp/ekf_replay (cmake -S cpp -B build/cpp && cmake --build build/cpp).
"""

import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vse import DATA_DIR, REPO_ROOT, RESULTS_DIR  # noqa: E402
from vse.logio import load_log  # noqa: E402
from vse.replay import run_estimator  # noqa: E402
from export_replay_csv import export  # noqa: E402

BIN = os.path.join(REPO_ROOT, 'build', 'cpp', 'ekf_replay')
WORK = os.path.join(REPO_ROOT, 'build', 'replay')
LOGS = ('haul_outage_s0', 'haul_nominal_s0')


def cpu_name():
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    os.makedirs(WORK, exist_ok=True)
    cmp_out, rt = {}, {}
    for name in LOGS:
        log = load_log(os.path.join(DATA_DIR, 'logs', name + '.npz'))
        inp = os.path.join(WORK, name + '_in.csv')
        out = os.path.join(WORK, name + '_cpp.csv')
        export(log, inp)
        res = subprocess.run([BIN, inp, out, '5'], capture_output=True, text=True, check=True)
        cpp_info = json.loads(res.stdout)
        xc = np.loadtxt(out, delimiter=',', skiprows=1)[:, 1:]
        best = {}
        for est in ('ekf', 'ukf'):
            times = []
            for _ in range(3):
                r = run_estimator(est, log, keep_P_every=0)
                times.append(r['us_per_step'])
            best[est] = min(times)
            if est == 'ekf':
                xp = r['x']
        d = np.abs(xc - xp)
        d[:, 2] = np.abs((xc[:, 2] - xp[:, 2] + np.pi) % (2 * np.pi) - np.pi)
        cmp_out[name] = {'steps': int(len(xp)), 'max_abs_diff': float(d.max()),
                         'max_abs_diff_per_state': dict(zip(
                             ['px', 'py', 'psi', 'v', 'bg', 'ba', 's'], d.max(0).tolist()))}
        rt[name] = {'python_ekf_us_per_step': best['ekf'], 'python_ukf_us_per_step': best['ukf'],
                    'cpp_ekf_us_per_step': cpp_info['us_per_step_best']}
        os.remove(inp)
        os.remove(out)
    summary = {'max_abs_diff': max(v['max_abs_diff'] for v in cmp_out.values()), 'logs': cmp_out}
    runtime = {
        'cpp_ekf_step_us_mean': float(np.mean([v['cpp_ekf_us_per_step'] for v in rt.values()])),
        'python_ekf_step_us_mean': float(np.mean([v['python_ekf_us_per_step'] for v in rt.values()])),
        'python_ukf_step_us_mean': float(np.mean([v['python_ukf_us_per_step'] for v in rt.values()])),
        'per_log': rt,
        'definition': 'wall time of the whole replay loop / number of 100 Hz samples '
                      '(predict + any due odometry/GNSS update); best of repeated passes',
        'machine': {'cpu': cpu_name(), 'kernel': platform.release(), 'python': platform.python_version(),
                    'note': 'WSL2 on a laptop (Ryzen 5 8645HS); other simulation jobs were running '
                            'on the same machine, so timings are indicative only',
                    'measured_at': time.strftime('%Y-%m-%d %H:%M:%S')}}
    with open(os.path.join(RESULTS_DIR, 'cpp_vs_python.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(RESULTS_DIR, 'runtime.json'), 'w') as f:
        json.dump(runtime, f, indent=1)
    print(json.dumps({'max_abs_diff': summary['max_abs_diff'],
                      **{k: v for k, v in runtime.items() if k.endswith('mean')}}, indent=1))


if __name__ == '__main__':
    main()
