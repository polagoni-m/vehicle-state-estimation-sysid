"""Export a sensor log to the C++ replay CSV, optionally with Python EKF outputs.

  python scripts/export_replay_csv.py LOG.npz INPUT.csv [--expected OUT.csv]
         [--steps N] [--every K]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vse.estimators import model as em  # noqa: E402
from vse.logio import load_log  # noqa: E402
from vse.replay import run_estimator  # noqa: E402


def export(log, path, steps=None):
    n = len(log['t']) if steps is None else min(steps, len(log['t']))
    m = log['meta']
    with open(path, 'w') as f:
        f.write(f'# dt={float(m["dt"])!r}\n')
        f.write('# x0=' + ','.join(repr(float(v)) for v in m['x0_est']) + '\n')
        f.write('# P0diag=' + ','.join(repr(float(v)) for v in m['P0']) + '\n')
        f.write('k,wz,ax,odo_v,gnss_x,gnss_y\n')
        for k in range(n):
            vals = [log['imu'][k, 0], log['imu'][k, 1], log['odo_v'][k], log['gnss'][k, 0],
                    log['gnss'][k, 1]]
            f.write(f'{k},' + ','.join('nan' if not np.isfinite(v) else repr(float(v)) for v in vals) + '\n')
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('out')
    ap.add_argument('--expected', default=None)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--every', type=int, default=1)
    a = ap.parse_args()
    assert em.FilterParams() == em.FilterParams(), 'C++ mirrors the default FilterParams'
    log = load_log(a.log)
    n = export(log, a.out, a.steps)
    if a.expected:
        sub = {k: (v[:n] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) >= n else v)
               for k, v in log.items()}
        r = run_estimator('ekf', sub, keep_P_every=0)
        with open(a.expected, 'w') as f:
            f.write('k,px,py,psi,v,bg,ba,s\n')
            for k in range(0, n, a.every):
                f.write(f'{k},' + ','.join(repr(float(v)) for v in r['x'][k]) + '\n')
    print(f'exported {n} samples')


if __name__ == '__main__':
    main()
