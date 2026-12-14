"""Closed-loop control study and loop margins -> results/control.json, margins.json.

Controllers: stanley, pure_pursuit, mpc (lateral) + PID with identified
feed-forward (longitudinal). Feedback from the EKF (main runs) or ground truth
(reference). Seeds 0-4 on the haul-road scenarios, seed 0 elsewhere.
"""

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vse import LOG_DIR, RESULTS_DIR, metrics as M, sim  # noqa: E402
from vse.control import lateral as lat  # noqa: E402
from vse.control.margins import margins  # noqa: E402
from vse.vehicle import VehicleParams  # noqa: E402

CONTROLLERS = ('stanley', 'pure_pursuit', 'mpc')
SCEN = ('figure8', 'lane_change', 'haul_nominal', 'haul_outage')


def models():
    with open(os.path.join(RESULTS_DIR, 'sysid.json')) as f:
        s = json.load(f)
    return s, s['throttle_speed'], {'K_us': s['bicycle']['K_us'], 'tau_steer': s['bicycle']['tau_steer']}


def one(job):
    scen, ctrl, fb, seed = job
    _, lm, latm = models()
    L = sim.run_closed_loop(scen, ctrl, fb, seed, long_model=lm, lat_model=latm)
    t = L['t']
    xte = L['xte']
    om = M.outage_mask(t, L['meta']['outages'])
    d = {'scenario': scen, 'controller': ctrl, 'feedback': fb, 'seed': seed,
         'duration_s': float(t[-1]),
         'xte_rms': M.rmse(xte), 'xte_max': float(np.abs(xte).max()),
         'heading_rms_deg': float(np.degrees(M.rmse(L['heading_err']))),
         'speed_rms': M.rmse(L['truth'][:, 3] - L['v_ref']),
         'xte_max_outage': float(np.abs(xte[om]).max()) if om.any() else None,
         'completed': bool(L['s'][-1] >= L['meta']['path_length'] - 3.0)}
    st = L['meta']['mpc_solve_times']
    if st:
        st = np.array(st) * 1e3
        d['mpc_solve_ms_mean'] = float(st.mean())
        d['mpc_solve_ms_p99'] = float(np.percentile(st, 99))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--haul-seeds', type=int, default=5)
    a = ap.parse_args()
    jobs = []
    for c in CONTROLLERS:
        for s in SCEN:
            seeds = range(a.haul_seeds) if s.startswith('haul') else [0]
            for k in seeds:
                jobs.append((s, c, 'ekf', k))
            jobs.append((s, c, 'truth', 0))
    with Pool(a.jobs) as pool:
        runs = pool.map(one, jobs)
    cols = ['scenario', 'controller', 'feedback', 'seed', 'duration_s', 'xte_rms', 'xte_max',
            'heading_rms_deg', 'speed_rms', 'xte_max_outage', 'completed', 'mpc_solve_ms_mean',
            'mpc_solve_ms_p99']
    with open(os.path.join(RESULTS_DIR, 'control_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in runs:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})
    summary = {}
    for c in CONTROLLERS:
        for fb in ('ekf', 'truth'):
            for s in SCEN:
                rr = [r for r in runs if r['controller'] == c and r['feedback'] == fb and r['scenario'] == s]
                e = {'n_runs': len(rr),
                     'xte_rms_mean': float(np.mean([r['xte_rms'] for r in rr])),
                     'xte_rms_max': float(np.max([r['xte_rms'] for r in rr])),
                     'xte_max': float(np.max([r['xte_max'] for r in rr])),
                     'heading_rms_deg_mean': float(np.mean([r['heading_rms_deg'] for r in rr])),
                     'speed_rms_max': float(np.max([r['speed_rms'] for r in rr])),
                     'all_completed': all(r['completed'] for r in rr)}
                if rr[0]['xte_max_outage'] is not None:
                    e['xte_max_outage'] = float(np.max([r['xte_max_outage'] for r in rr]))
                if 'mpc_solve_ms_mean' in rr[0]:
                    e['mpc_solve_ms_mean'] = float(np.mean([r['mpc_solve_ms_mean'] for r in rr]))
                    e['mpc_solve_ms_p99'] = float(np.max([r['mpc_solve_ms_p99'] for r in rr]))
                summary.setdefault(c, {}).setdefault(fb, {})[s] = e
    ekf_runs = [r for r in runs if r['feedback'] == 'ekf']
    out = {'summary': summary,
           'speed_rms_max': float(max(r['speed_rms'] for r in ekf_runs)),
           'xte_max_outage_all_controllers': float(max(
               r['xte_max_outage'] for r in ekf_runs if r['xte_max_outage'] is not None)),
           'haul_seeds': a.haul_seeds}
    with open(os.path.join(RESULTS_DIR, 'control.json'), 'w') as f:
        json.dump(out, f, indent=1)

    # --- stability margins at 10 m/s on the identified and on the true model
    s, lm, latm = models()
    p = VehicleParams()
    b = s['bicycle']
    mg = {'speed_mps': 10.0, 'delay_s': 0.05,
          'plant_identified': {'Cf': b['Cf'], 'Cr': b['Cr'], 'tau_steer': b['tau_steer']},
          'plant_true': {'Cf': p.Cf, 'Cr': p.Cr, 'tau_steer': p.tau_steer}}
    for c in CONTROLLERS:
        ctrl = lat.make(c, p.L, K_us=latm['K_us'], tau=latm['tau_steer'])
        mg[c] = margins(b['Cf'], b['Cr'], b['tau_steer'], 10.0, ctrl, p)
        mg[c + '_true_plant'] = margins(p.Cf, p.Cr, p.tau_steer, 10.0, ctrl, p)
    # sensitivity of the Stanley margins to its cross-track gain (analysis only;
    # the delivered controller keeps k = 0.8)
    mg['stanley_gain_sweep'] = []
    for k in (0.2, 0.4, 0.6, 0.8, 1.0, 1.5):
        r = margins(b['Cf'], b['Cr'], b['tau_steer'], 10.0,
                    lat.Stanley(p.L, k=k, K_us=latm['K_us']), p)
        mg['stanley_gain_sweep'].append({'k': k, 'gm_db': r['gm_db'], 'pm_deg': r['pm_deg']})
    with open(os.path.join(RESULTS_DIR, 'margins.json'), 'w') as f:
        json.dump(mg, f, indent=1)
    for c in CONTROLLERS:
        for fb in ('ekf', 'truth'):
            print(c, fb, {k: {kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)}
                          for k, v in summary[c][fb].items()})
    print({c: {k: mg[c][k] for k in ('gm_db', 'pm_deg', 'closed_loop_stable')} for c in CONTROLLERS})
    print('speed_rms_max', out['speed_rms_max'], 'xte_max_outage', out['xte_max_outage_all_controllers'])


if __name__ == '__main__':
    main()
