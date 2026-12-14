"""Compare robot_localization ekf_node output with the project's estimators on the
same logs -> results/robot_localization_compare.json (project venv).

  python ros_compare/compare.py haul_outage_s0 haul_nominal_s0
"""

import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from vse import DATA_DIR, RESULTS_DIR, metrics as M  # noqa: E402
from vse.estimators import model as em  # noqa: E402
from vse.logio import load_log  # noqa: E402
from vse.replay import run_estimator  # noqa: E402

T_OFF = 1.0  # stamp offset used by write_bag.py
CONV_S = 10.0


def evaluate(x, truth, t, outages):
    ep = M.pos_error(x, truth)
    el = M.lateral_error(x, truth)
    ey = M.yaw_error(x, truth)
    post = t >= CONV_S
    om = M.outage_mask(t, outages)
    d = {'pos_rmse': M.rmse(ep[post]), 'yaw_rmse_deg': float(np.degrees(M.rmse(ey[post]))),
         'cep50': M.cep(ep[post], 50), 'cep95': M.cep(ep[post], 95),
         'lat_p95': M.cep(np.abs(el[post]), 95), 'lat_p99': M.cep(np.abs(el[post]), 99),
         'pos_max': float(ep[post].max())}
    if om.any():
        d.update(pos_rmse_outage=M.rmse(ep[om]), cep95_outage=M.cep(ep[om], 95),
                 lat_p99_outage=M.cep(np.abs(el[om]), 99))
    return d


def main(names):
    out = {'note': 'single seed (0) per scenario; robot_localization 3.8.4 ekf_node (ROS 2 Jazzy) '
                   'replaying a rosbag2 written from the same sensor log; RL output is '
                   'interpolated to the log time base; samples before the first RL output '
                   'are excluded from all estimators.'}
    for name in names:
        log = load_log(os.path.join(DATA_DIR, 'logs', name + '.npz'))
        t, truth = log['t'], log['truth']
        rl = np.loadtxt(os.path.join(REPO, 'ros_compare', 'work', name, 'rl_odom.csv'),
                        delimiter=',', skiprows=1)
        rl = rl[np.argsort(rl[:, 0])]
        tr = rl[:, 0] - T_OFF
        valid = (t >= tr[0]) & (t <= tr[-1])
        x_rl = np.zeros((len(t), em.N_STATE))
        x_rl[:, 0] = np.interp(t, tr, rl[:, 1])
        x_rl[:, 1] = np.interp(t, tr, rl[:, 2])
        x_rl[:, 2] = np.interp(t, tr, np.unwrap(rl[:, 3]))
        x_rl[:, 3] = np.interp(t, tr, rl[:, 4])
        outages = log['meta']['outages']
        res = {'rl_messages': int(len(rl)), 'rl_rate_hz': float(len(rl) / (tr[-1] - tr[0])),
               'rl_first_output_s': float(tr[0])}
        sl = valid
        res['robot_localization'] = evaluate(x_rl[sl], truth[sl], t[sl], outages)
        for est in ('ekf', 'ukf', 'dr'):
            r = run_estimator(est, log, keep_P_every=0)
            res[est] = evaluate(r['x'][sl], truth[sl], t[sl], outages)
        out[name] = res
    with open(os.path.join(RESULTS_DIR, 'robot_localization_compare.json'), 'w') as f:
        json.dump(out, f, indent=1)
    for name in names:
        for est in ('robot_localization', 'ekf', 'ukf', 'dr'):
            print(name, est, {k: round(v, 3) for k, v in out[name][est].items()})


if __name__ == '__main__':
    main(sys.argv[1:] or ['haul_outage_s0', 'haul_nominal_s0'])
