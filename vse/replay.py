"""Deterministic log replay: re-run an estimator on a recorded sensor log.

Order per sample k (same as the closed-loop simulator):
  odometry update (if a sample exists at k) -> GNSS update (if a fix exists)
  -> record posterior at t_k -> predict with IMU sample k over [t_k, t_k+1]

CLI:
  python -m vse.replay LOG.npz --estimator ekf ukf dr [--out results/replay] [--json]
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from vse.estimators import make, model as em
from vse.logio import load_log


def run_estimator(name, log, params=None, keep_P_every=10):
    meta = log['meta']
    dt = float(meta['dt'])
    x0 = np.array(meta['x0_est'], float)
    P0 = np.diag(np.array(meta['P0'], float))
    est = make(name, x0, P0, params)
    n = len(log['t'])
    X = np.zeros((n, em.N_STATE))
    Pd = np.zeros((n, em.N_STATE))
    Pfull = {}
    gnss_nis = np.full(n, np.nan)
    gnss_acc = np.full(n, -1, dtype=np.int8)
    gnss_forced = np.zeros(n, dtype=bool)
    odo_nis = np.full(n, np.nan)
    odo = log['odo_v']
    gnss = log['gnss']
    imu = log['imu']
    t0 = time.perf_counter()
    for k in range(n):
        if np.isfinite(odo[k]):
            odo_nis[k] = est.update_odo(float(odo[k]))['nis']
        if np.isfinite(gnss[k, 0]):
            r = est.update_gnss(gnss[k])
            gnss_nis[k] = r['nis']
            gnss_acc[k] = int(r['accepted'])
            gnss_forced[k] = r['forced']
        X[k] = est.x
        Pd[k] = np.diag(est.P)
        if keep_P_every and k % keep_P_every == 0:
            Pfull[k] = est.P.copy()
        if k < n - 1 and np.isfinite(imu[k, 0]):
            est.predict(float(imu[k, 0]), float(imu[k, 1]), dt)
    wall = time.perf_counter() - t0
    return {'name': name, 'x': X, 'Pdiag': Pd, 'P': Pfull, 'gnss_nis': gnss_nis,
            'gnss_acc': gnss_acc, 'gnss_forced': gnss_forced, 'odo_nis': odo_nis,
            'wall_s': wall, 'us_per_step': wall / n * 1e6}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log')
    ap.add_argument('--estimator', nargs='+', default=['ekf'], choices=['ekf', 'ukf', 'dr'])
    ap.add_argument('--out', default=None, help='directory for <log>_<est>.csv outputs')
    ap.add_argument('--json', action='store_true', help='print a JSON summary')
    a = ap.parse_args(argv)
    log = load_log(a.log)
    truth = log.get('truth')
    summary = {}
    for name in a.estimator:
        r = run_estimator(name, log)
        s = {'us_per_step': r['us_per_step'], 'n': int(len(r['x']))}
        if truth is not None:
            e = np.hypot(*(r['x'][:, :2] - truth[:, :2]).T)
            k0 = int(10.0 / float(log['meta']['dt']))
            s['pos_rmse'] = float(np.sqrt(np.mean(e[k0:] ** 2)))
        summary[name] = s
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            base = os.path.splitext(os.path.basename(a.log))[0]
            np.savetxt(os.path.join(a.out, f'{base}_{name}.csv'),
                       np.column_stack([log['t'], r['x']]), delimiter=',',
                       header='t,px,py,psi,v,bg,ba,s', comments='', fmt='%.17g')
    if a.json:
        print(json.dumps(summary, indent=1))
    else:
        for k, v in summary.items():
            print(k, ' '.join(f'{kk}={vv:.6g}' for kk, vv in v.items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
