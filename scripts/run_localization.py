"""Monte Carlo localization study -> results/localization.json and friends.

For each scenario (haul_nominal, haul_outage) and seed: drive the haul loop
with Stanley on ground truth (so the trajectory is the same for every seed),
record all sensors, then replay EKF, UKF and dead reckoning on the log.

  python scripts/run_localization.py [--seeds 25] [--jobs 4]
"""

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vse import DATA_DIR, LOG_DIR, RESULTS_DIR, metrics as M, sim  # noqa: E402
from vse.estimators import model as em  # noqa: E402
from vse.logio import load_log, save_log  # noqa: E402
from vse.replay import run_estimator  # noqa: E402

SCENARIOS = ('haul_nominal', 'haul_outage')
ESTIMATORS = ('ekf', 'ukf', 'dr')
CONV_S = 10.0
NEES_EVERY = 100        # 1 Hz grid
OUTLIER_MIN = 4.0


def models():
    with open(os.path.join(RESULTS_DIR, 'sysid.json')) as f:
        s = json.load(f)
    return s['throttle_speed'], {'K_us': s['bicycle']['K_us'], 'tau_steer': s['bicycle']['tau_steer']}


def log_path(scenario, seed):
    return os.path.join(LOG_DIR, 'loc', f'{scenario}_s{seed}.npz')


def one(args):
    scenario, seed = args
    path = log_path(scenario, seed)
    if not os.path.exists(path):
        lm, latm = models()
        sim.run_closed_loop(scenario, 'stanley', 'truth', seed, long_model=lm, lat_model=latm,
                            log_path=path)
    log = load_log(path)
    truth = log['truth']
    t = log['t']
    dt = float(log['meta']['dt'])
    k0 = int(CONV_S / dt)
    outages = log['meta']['outages']
    om = M.outage_mask(t, outages)
    post = t >= CONV_S
    res = {'scenario': scenario, 'seed': seed, 'n': len(t)}
    series = {}
    for name in ESTIMATORS:
        r = run_estimator(name, log)
        x = r['x']
        ep = M.pos_error(x, truth)
        el = M.lateral_error(x, truth)
        ey = M.yaw_error(x, truth)
        ev = x[:, em.V] - truth[:, em.V]
        d = {'pos_rmse': M.rmse(ep[post]), 'yaw_rmse_deg': float(np.degrees(M.rmse(ey[post]))),
             'v_rmse': M.rmse(ev[post]), 'pos_max': float(ep[post].max()),
             'us_per_step': r['us_per_step']}
        if om.any():
            d['pos_rmse_outage'] = M.rmse(ep[om])
            d['pos_max_outage'] = float(ep[om].max())
            rec = []
            for t0, t1 in outages:
                kr = int(round((t1 + 5.0) / dt))
                if kr < len(t):
                    rec.append(float(ep[kr]))
            d['recovery_err_5s'] = rec
        if name != 'dr':
            d['bg_err_end'] = float(x[-1, em.BG] - truth[-1, em.BG])
            d['s_err_end'] = float(x[-1, em.S] - truth[-1, em.S])
            # NEES on the 1 Hz grid
            ks = [k for k in sorted(r['P']) if k >= k0 and k % NEES_EVERY == 0]
            ne = np.array([M.nees(M.state_error(x[k], truth[k]), r['P'][k]) for k in ks])
            ne_pos = np.array([M.nees(M.state_error(x[k], truth[k])[:2], r['P'][k][:2, :2]) for k in ks])
            # GNSS innovations
            mp = log['gnss_mp']
            valid = np.isfinite(r['gnss_nis'])
            is_out = valid & (np.nan_to_num(mp) >= OUTLIER_MIN)
            clean = valid & (np.nan_to_num(mp) == 0.0)
            d.update(n_outliers=int(is_out.sum()),
                     n_outliers_rejected=int((is_out & (r['gnss_acc'] == 0)).sum()),
                     n_clean=int(clean.sum()),
                     n_clean_rejected=int((clean & (r['gnss_acc'] == 0)).sum()),
                     n_forced=int(r['gnss_forced'].sum()))
            acc = valid & (r['gnss_acc'] == 1)
            nis_acc = np.where(acc, r['gnss_nis'], np.nan)
            d['gnss_nis_sum'] = float(np.nansum(nis_acc[k0:]))
            d['gnss_nis_n'] = int(np.isfinite(nis_acc[k0:]).sum())
            series[name] = {'nees': ne, 'nees_pos': ne_pos, 'nees_k': np.array(ks),
                            'nis': nis_acc, 'odo_nis': r['odo_nis']}
        series[name + '_err'] = {'ep': ep, 'el': el}
        res[name] = d
    return res, series, om, post


def aggregate(scenario, outs):
    nr = len(outs)
    agg = {'n_runs': nr}
    oms = [o[2] for o in outs]
    posts = [o[3] for o in outs]
    for name in ESTIMATORS:
        runs = [o[0][name] for o in outs]
        ep = np.concatenate([o[1][name + '_err']['ep'][p] for o, p in zip(outs, posts)])
        el = np.concatenate([o[1][name + '_err']['el'][p] for o, p in zip(outs, posts)])
        a = {'pos_rmse_mean': float(np.mean([r['pos_rmse'] for r in runs])),
             'pos_rmse_max': float(np.max([r['pos_rmse'] for r in runs])),
             'yaw_rmse_deg_mean': float(np.mean([r['yaw_rmse_deg'] for r in runs])),
             'v_rmse_mean': float(np.mean([r['v_rmse'] for r in runs])),
             'cep50': M.cep(ep, 50), 'cep95': M.cep(ep, 95),
             'lat_p95': M.cep(np.abs(el), 95), 'lat_p99': M.cep(np.abs(el), 99),
             'us_per_step_mean': float(np.mean([r['us_per_step'] for r in runs]))}
        if any(m.any() for m in oms):
            epo = np.concatenate([o[1][name + '_err']['ep'][m] for o, m in zip(outs, oms)])
            elo = np.concatenate([o[1][name + '_err']['el'][m] for o, m in zip(outs, oms)])
            a.update(pos_rmse_outage=M.rmse(epo), cep50_outage=M.cep(epo, 50),
                     cep95_outage=M.cep(epo, 95), lat_p95_outage=M.cep(np.abs(elo), 95),
                     lat_p99_outage=M.cep(np.abs(elo), 99), pos_max_outage=float(epo.max()),
                     recovery_err_5s_max=float(max(max(r['recovery_err_5s']) for r in runs)))
        if name != 'dr':
            no = sum(r['n_outliers'] for r in runs)
            nc = sum(r['n_clean'] for r in runs)
            a.update(outliers=no, outliers_rejected=sum(r['n_outliers_rejected'] for r in runs),
                     outlier_rejection_rate=(sum(r['n_outliers_rejected'] for r in runs) / no) if no else float('nan'),
                     clean_false_rejection_rate=sum(r['n_clean_rejected'] for r in runs) / nc,
                     forced_accepts=sum(r['n_forced'] for r in runs),
                     gnss_nis_mean=sum(r['gnss_nis_sum'] for r in runs) / sum(r['gnss_nis_n'] for r in runs),
                     bg_err_end_rms=M.rmse([r['bg_err_end'] for r in runs]),
                     s_err_end_rms=M.rmse([r['s_err_end'] for r in runs]))
            n = min(len(o[1][name]['nees']) for o in outs)
            ne = np.mean([o[1][name]['nees'][:n] for o in outs], axis=0)
            nep = np.mean([o[1][name]['nees_pos'][:n] for o in outs], axis=0)
            lo, hi = M.chi2_bounds(em.N_STATE, nr)
            lo2, hi2 = M.chi2_bounds(2, nr)
            # NIS: per GNSS epoch, average over the runs that accepted it
            ln = min(len(o[1][name]['nis']) for o in outs)
            NIS = np.array([o[1][name]['nis'][:ln] for o in outs])
            cnt = np.isfinite(NIS).sum(0)
            sel = cnt >= max(1, nr // 2)
            sel[:int(CONV_S / 0.01)] = False
            avg = np.nansum(NIS[:, sel], 0) / cnt[sel]
            blo = np.array([M.chi2_bounds(2, c)[0] for c in cnt[sel]])
            bhi = np.array([M.chi2_bounds(2, c)[1] for c in cnt[sel]])
            a.update(nees_mean=float(ne.mean()), nees_bounds=[lo, hi],
                     nees_in_bounds=float(np.mean((ne >= lo) & (ne <= hi))),
                     nees_above=float(np.mean(ne > hi)), nees_below=float(np.mean(ne < lo)),
                     nees_pos_mean=float(nep.mean()), nees_pos_bounds=[lo2, hi2],
                     nees_pos_in_bounds=float(np.mean((nep >= lo2) & (nep <= hi2))),
                     nis_epochs=int(sel.sum()),
                     nis_in_bounds=float(np.mean((avg >= blo) & (avg <= bhi))))
            k = outs[0][1][name]['nees_k'][:n]
            with open(os.path.join(RESULTS_DIR, 'consistency', f'nees_{name}_{scenario}.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['t_s', 'nees_avg', 'lo95', 'hi95', 'nees_pos_avg', 'lo95_pos', 'hi95_pos'])
                for i in range(n):
                    w.writerow([f'{k[i]*0.01:.2f}', f'{ne[i]:.4f}', f'{lo:.4f}', f'{hi:.4f}',
                                f'{nep[i]:.4f}', f'{lo2:.4f}', f'{hi2:.4f}'])
        agg[name] = a
    # DR ratio
    agg['ekf_over_dr_rmse_ratio'] = agg['ekf']['pos_rmse_mean'] / agg['dr']['pos_rmse_mean']
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=25)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(os.path.join(RESULTS_DIR, 'consistency'), exist_ok=True)
    jobs = [(s, k) for s in SCENARIOS for k in range(a.seeds)]
    with Pool(a.jobs) as pool:
        outs = pool.map(one, jobs)
    result = {'seeds': a.seeds, 'convergence_excluded_s': CONV_S, 'nees_grid_hz': 1.0,
              'outlier_min_offset_m': OUTLIER_MIN, 'outages': sim.OUTAGES_HAUL}
    rows = []
    for s in SCENARIOS:
        o = [x for x, j in zip(outs, jobs) if j[0] == s]
        result[s] = aggregate(s, o)
        for r in (x[0] for x in o):
            for name in ESTIMATORS:
                d = r[name]
                rows.append([s, r['seed'], name, f'{d["pos_rmse"]:.4f}', f'{d["yaw_rmse_deg"]:.4f}',
                             f'{d["v_rmse"]:.4f}', f'{d["pos_max"]:.4f}',
                             f'{d.get("pos_rmse_outage", float("nan")):.4f}'])
    with open(os.path.join(RESULTS_DIR, 'localization_runs.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scenario', 'seed', 'estimator', 'pos_rmse_m', 'yaw_rmse_deg', 'v_rmse_mps',
                    'pos_max_m', 'pos_rmse_outage_m'])
        w.writerows(rows)
    with open(os.path.join(RESULTS_DIR, 'localization.json'), 'w') as f:
        json.dump(result, f, indent=1)
    # Keep two small logs in the repo for the replay tests (float32, compressed).
    os.makedirs(os.path.join(DATA_DIR, 'logs'), exist_ok=True)
    for s in SCENARIOS:
        save_log(os.path.join(DATA_DIR, 'logs', f'{s}_s0.npz'), load_log(log_path(s, 0)), float32=True)
    for s in SCENARIOS:
        print(s)
        for name in ESTIMATORS:
            print(' ', name, {k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in result[s][name].items() if not isinstance(v, list)})


if __name__ == '__main__':
    main()
