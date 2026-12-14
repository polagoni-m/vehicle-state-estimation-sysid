"""Root-cause check for PR-001 / PR-002 -> results/consistency/gnss_noise_model_check.json.

The simulated Gauss-Markov GNSS error is reproducible from the seed
(vse/sensors.py), so it can be removed from the logged fixes of the
haul_nominal Monte Carlo logs (logs/loc, written by run_localization.py).
The EKF is then re-run on the same logs in three variants:

  baseline      logged fixes, filter R = 0.50^2 (the delivered filter)
  no_gm_R050    Gauss-Markov error removed, R = 0.50^2
  no_gm_R040    Gauss-Markov error removed, R = 0.40^2 (the white part)

and the same consistency metrics as run_localization.py are computed (NEES on
the 1 Hz grid after 10 s, 25-run average, two-sided 95 % bounds; mean NIS of
accepted fixes), plus the per-state mean of e_i^2 / P_ii (1 = consistent).
Analysis only: the delivered filter and the requirement results are unchanged.

  python scripts/check_gnss_noise_model.py [--seeds 25] [--jobs 4]
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vse import LOG_DIR, RESULTS_DIR, metrics as M, sim  # noqa: E402
from vse.estimators import model as em  # noqa: E402
from vse.logio import load_log  # noqa: E402
from vse.replay import run_estimator  # noqa: E402
from vse.sensors import SensorConfig, SensorSuite  # noqa: E402

VARIANTS = {'baseline': (False, 0.50), 'no_gm_R050': (True, 0.50), 'no_gm_R040': (True, 0.40)}
STATES = ['px', 'py', 'psi', 'v', 'bg', 'ba', 's']
CONV_K = 1000
NEES_EVERY = 100


def one(args):
    seed, variant = args
    remove_gm, sigma = VARIANTS[variant]
    log = load_log(os.path.join(LOG_DIR, 'loc', f'haul_nominal_s{seed}.npz'))
    if remove_gm:
        cfg = SensorConfig()
        sens = SensorSuite(cfg, int(400.0 / sim.DT) + 1, seed)   # same draw as run_closed_loop
        g = log['gnss'].copy()
        k = np.flatnonzero(np.isfinite(g[:, 0]))
        g[k] -= sens.gnss_gm[k // cfg.gnss_every]
        log = dict(log)
        log['gnss'] = g
    r = run_estimator('ekf', log, params=em.FilterParams(gnss_sigma=sigma))
    x, truth = r['x'], log['truth']
    ks = [kk for kk in sorted(r['P']) if kk >= CONV_K and kk % NEES_EVERY == 0]
    e = np.array([M.state_error(x[kk], truth[kk]) for kk in ks])
    P = [r['P'][kk] for kk in ks]
    ne = np.array([M.nees(ei, Pi) for ei, Pi in zip(e, P)])
    nep = np.array([M.nees(ei[:2], Pi[:2, :2]) for ei, Pi in zip(e, P)])
    per_state = (e ** 2 / np.array([np.diag(Pi) for Pi in P])).mean(0)
    acc = np.isfinite(r['gnss_nis']) & (r['gnss_acc'] == 1)
    nis = r['gnss_nis'][CONV_K:][acc[CONV_K:]]
    ep = M.pos_error(x, truth)[CONV_K:]
    return ne, nep, per_state, float(nis.sum()), int(nis.size), M.rmse(ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=25)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    out = {'scenario': 'haul_nominal', 'seeds': a.seeds, 'estimator': 'ekf',
           'variants': {k: {'gauss_markov_removed': v[0], 'filter_gnss_sigma_m': v[1]}
                        for k, v in VARIANTS.items()}}
    lo, hi = M.chi2_bounds(em.N_STATE, a.seeds)
    lo2, hi2 = M.chi2_bounds(2, a.seeds)
    with Pool(a.jobs) as pool:
        for name in VARIANTS:
            runs = pool.map(one, [(s, name) for s in range(a.seeds)])
            n = min(len(r[0]) for r in runs)
            ne = np.mean([r[0][:n] for r in runs], 0)
            nep = np.mean([r[1][:n] for r in runs], 0)
            out['variants'][name].update(
                nees_mean=float(ne.mean()), nees_bounds=[lo, hi],
                nees_in_bounds=float(np.mean((ne >= lo) & (ne <= hi))),
                nees_above=float(np.mean(ne > hi)), nees_below=float(np.mean(ne < lo)),
                nees_pos_mean=float(nep.mean()), nees_pos_bounds=[lo2, hi2],
                nees_pos_in_bounds=float(np.mean((nep >= lo2) & (nep <= hi2))),
                per_state_e2_over_P=dict(zip(STATES, np.mean([r[2] for r in runs], 0).round(4).tolist())),
                gnss_nis_mean=sum(r[3] for r in runs) / sum(r[4] for r in runs),
                pos_rmse_mean=float(np.mean([r[5] for r in runs])))
            v = out['variants'][name]
            print(name, {k: round(v[k], 3) for k in ('nees_mean', 'nees_in_bounds', 'nees_below',
                                                     'nees_pos_mean', 'gnss_nis_mean', 'pos_rmse_mean')},
                  v['per_state_e2_over_P'])
    os.makedirs(os.path.join(RESULTS_DIR, 'consistency'), exist_ok=True)
    with open(os.path.join(RESULTS_DIR, 'consistency', 'gnss_noise_model_check.json'), 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
