"""Accuracy-qualification report, results summary, test counts and plots.

Reads the JSON files in results/ and writes
  results/accuracy_qualification.md / .json
  results/summary.md
  results/test_counts.json
  results/plots/*.png
"""

import csv
import json
import os
import platform
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vse import RESULTS_DIR  # noqa: E402

R = RESULTS_DIR


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def junit_counts(path):
    if not os.path.exists(path):
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == 'testsuite' else list(root.iter('testsuite'))
    c = {'tests': 0, 'failures': 0, 'errors': 0, 'skipped': 0}
    for s in suites:
        if s.tag != 'testsuite' or s.find('testsuite') is not None:
            continue
        for k in c:
            c[k] += int(s.get(k, s.get('disabled', 0) if k == 'skipped' else 0) or 0)
    c['passed'] = c['tests'] - c['failures'] - c['errors'] - c['skipped']
    return c


def f(x, n=3):
    return 'n/a' if x is None else f'{x:.{n}f}'


def qualification(loc, rl):
    q = {'definition': {
        'horizontal_error': 'Euclidean rear-axle position error',
        'CEP50/CEP95': '50th / 95th percentile of horizontal error, all Monte Carlo samples pooled',
        'lateral_p95/p99': '95th / 99th percentile of |error perpendicular to true heading|',
        'no_outage': 'haul_nominal, all samples after 10 s convergence',
        'outage': 'haul_outage, samples inside the GNSS outage windows (20 s + 30 s)',
        'runs': f'{loc["seeds"]} seeds per scenario'}, 'estimators': {}}
    for est in ('ekf', 'ukf', 'dr'):
        n, o = loc['haul_nominal'][est], loc['haul_outage'][est]
        q['estimators'][est] = {
            'no_outage': {k: n[k] for k in ('cep50', 'cep95', 'lat_p95', 'lat_p99', 'pos_rmse_mean')},
            'outage': {'cep50': o['cep50_outage'], 'cep95': o['cep95_outage'],
                       'lat_p95': o['lat_p95_outage'], 'lat_p99': o['lat_p99_outage'],
                       'pos_rmse': o['pos_rmse_outage']},
            'haul_outage_full_run': {k: o[k] for k in ('cep50', 'cep95', 'lat_p95', 'lat_p99',
                                                       'pos_rmse_mean')}}
    if rl:
        q['robot_localization_seed0'] = {
            'note': 'single seed (0); same log replayed through robot_localization ekf_node; '
                    'project EKF on the same log for reference',
            'haul_nominal_s0': {'robot_localization': rl['haul_nominal_s0']['robot_localization'],
                                'ekf': rl['haul_nominal_s0']['ekf']},
            'haul_outage_s0': {'robot_localization': rl['haul_outage_s0']['robot_localization'],
                               'ekf': rl['haul_outage_s0']['ekf']}}
    md = ['# Accuracy qualification (simulation)', '',
          'Simulated vehicle and sensors only. Horizontal error = rear-axle position error; '
          f'{loc["seeds"]} Monte Carlo seeds per scenario, first 10 s excluded. '
          'Outage = samples inside the two GNSS outage windows of haul_outage.', '',
          '| Estimator | Condition | CEP50 (m) | CEP95 (m) | lateral p95 (m) | lateral p99 (m) | RMSE (m) |',
          '|---|---|---|---|---|---|---|']
    names = {'ekf': 'EKF', 'ukf': 'UKF', 'dr': 'Dead reckoning (IMU + odometry)'}
    for est, d in q['estimators'].items():
        for cond, label in (('no_outage', 'no outage (haul_nominal)'),
                            ('outage', 'inside outage windows'),
                            ('haul_outage_full_run', 'haul_outage, whole run')):
            x = d[cond]
            rm = x.get('pos_rmse_mean', x.get('pos_rmse'))
            md.append(f'| {names[est]} | {label} | {f(x["cep50"])} | {f(x["cep95"])} | '
                      f'{f(x["lat_p95"])} | {f(x["lat_p99"])} | {f(rm)} |')
    if rl:
        md += ['', '## robot_localization comparison (seed 0 only)', '',
               '| Log | Estimator | CEP50 (m) | CEP95 (m) | lateral p99 (m) | RMSE (m) | RMSE in outage (m) |',
               '|---|---|---|---|---|---|---|']
        for lg in ('haul_nominal_s0', 'haul_outage_s0'):
            for est in ('robot_localization', 'ekf', 'ukf', 'dr'):
                x = rl[lg][est]
                md.append(f'| {lg} | {est} | {f(x["cep50"])} | {f(x["cep95"])} | {f(x["lat_p99"])} | '
                          f'{f(x["pos_rmse"])} | {f(x.get("pos_rmse_outage"))} |')
    with open(os.path.join(R, 'accuracy_qualification.json'), 'w') as fh:
        json.dump(q, fh, indent=1)
    with open(os.path.join(R, 'accuracy_qualification.md'), 'w') as fh:
        fh.write('\n'.join(md) + '\n')
    return q


def plots(loc):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out = os.path.join(R, 'plots')
    os.makedirs(out, exist_ok=True)
    # NEES
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), dpi=80)
    for ax, est in zip(axs, ('ekf', 'ukf')):
        p = os.path.join(R, 'consistency', f'nees_{est}_haul_nominal.csv')
        if not os.path.exists(p):
            continue
        d = np.genfromtxt(p, delimiter=',', names=True)
        ax.plot(d['t_s'], d['nees_avg'], lw=1, label='average NEES')
        ax.plot(d['t_s'], d['lo95'], 'k--', lw=0.8, label='95 % bounds')
        ax.plot(d['t_s'], d['hi95'], 'k--', lw=0.8)
        ax.set_title(f'{est.upper()} NEES, haul_nominal, {loc["seeds"]} runs')
        ax.set_xlabel('t (s)')
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'nees.png'))
    plt.close(fig)
    # Frequency response
    p = os.path.join(R, 'sysid_freq_response.csv')
    if os.path.exists(p):
        d = np.genfromtxt(p, delimiter=',', names=True)
        fig, axs = plt.subplots(2, 1, figsize=(6, 5), dpi=80, sharex=True)
        m = d['in_band'] > 0
        axs[0].semilogx(d['f_hz'], d['H_mag_db'], '.', ms=3, label='Welch estimate')
        axs[0].semilogx(d['f_hz'][m], d['H_mag_db'][m], 'o', ms=4, mfc='none', label='coherence >= 0.9')
        axs[0].semilogx(d['f_hz'], d['model_mag_db'], lw=1.2, label='identified bicycle model')
        axs[0].set_ylabel('|r/delta_cmd| (dB)')
        axs[0].legend(fontsize=7)
        axs[1].semilogx(d['f_hz'], d['H_phase_deg'], '.', ms=3)
        axs[1].semilogx(d['f_hz'], d['model_phase_deg'], lw=1.2)
        axs[1].set_ylabel('phase (deg)')
        axs[1].set_xlabel('f (Hz)')
        axs[1].set_xlim(0.01, 2.0)
        fig.tight_layout()
        fig.savefig(os.path.join(out, 'steer_yaw_bode.png'))
        plt.close(fig)


def main():
    loc = load('localization.json')
    rl = load('robot_localization_compare.json')
    sid = load('sysid.json')
    ctl = load('control.json')
    mg = load('margins.json')
    cpp = load('cpp_vs_python.json')
    rt = load('runtime.json')
    mat = load('vnv/matrix_summary.json')
    tests = {'pytest': junit_counts(os.path.join(R, 'tests', 'pytest.xml')),
             'gtest': junit_counts(os.path.join(R, 'tests', 'gtest.xml'))}
    # pytest per level
    pj = os.path.join(R, 'vnv', 'pytest.json')
    if os.path.exists(pj):
        with open(pj) as fh:
            recs = json.load(fh)['records']
        lv = {}
        for r in recs:
            d = lv.setdefault(r['level'], {'passed': 0, 'failed': 0, 'skipped': 0})
            d[r['outcome']] = d.get(r['outcome'], 0) + 1
        tests['pytest_by_level'] = lv
    with open(os.path.join(R, 'test_counts.json'), 'w') as fh:
        json.dump(tests, fh, indent=1)
    q = qualification(loc, rl) if loc else None
    plots(loc)

    s = ['# Results summary', '',
         'All numbers come from the files named in each section (simulation only).', '']
    if loc:
        s += ['## Localization (results/localization.json)', '',
              f'{loc["seeds"]} seeds per scenario; first 10 s excluded.', '',
              '| Scenario | Estimator | pos RMSE mean (m) | yaw RMSE (deg) | speed RMSE (m/s) | RMSE in outage (m) | NEES mean | NEES in 95 % bounds | GNSS NIS mean |',
              '|---|---|---|---|---|---|---|---|---|']
        for sc in ('haul_nominal', 'haul_outage'):
            for est in ('ekf', 'ukf', 'dr'):
                x = loc[sc][est]
                s.append(f'| {sc} | {est} | {f(x["pos_rmse_mean"])} | {f(x["yaw_rmse_deg_mean"])} | '
                         f'{f(x["v_rmse_mean"])} | {f(x.get("pos_rmse_outage"))} | {f(x.get("nees_mean"), 2)} | '
                         f'{f(x.get("nees_in_bounds"))} | {f(x.get("gnss_nis_mean"), 2)} |')
        e = loc['haul_nominal']['ekf']
        s += ['', f'EKF outlier rejection (haul_nominal): {e["outliers_rejected"]}/{e["outliers"]} '
              f'multipath epochs rejected ({f(e["outlier_rejection_rate"])}); clean fixes rejected: '
              f'{f(e["clean_false_rejection_rate"], 4)}; forced accepts: {e["forced_accepts"]}.', '']
    if sid:
        b, t = sid['bicycle'], sid['throttle_speed']
        s += ['## System identification (results/sysid.json)', '',
              '| Model | fit train (%) | fit held-out (%) |', '|---|---|---|',
              f'| steer -> yaw rate, dynamic bicycle (Cf, Cr, tau) | {f(b["fit_train_r_pct"], 1)} | {f(b["fit_val_r_pct"], 1)} |',
              f'| steer -> yaw rate, kinematic bicycle + lag | {f(sid["kinematic"]["fit_train_pct"], 1)} | {f(sid["kinematic"]["fit_val_pct"], 1)} |',
              f'| steer -> yaw rate, ARX(2,2) 20 Hz | {f(sid["arx"]["fit_train_pct"], 1)} | {f(sid["arx"]["fit_val_pct"], 1)} |',
              f'| throttle -> speed, FOPDT | {f(t["fit_train_pct"], 1)} | {f(t["fit_val_pct"], 1)} |', '',
              f'Cf = {b["Cf"]:.4g} N/rad (sim {b["Cf_true"]:.4g}, error {100*b["Cf_rel_err"]:.1f} %), '
              f'Cr = {b["Cr"]:.4g} N/rad (sim {b["Cr_true"]:.4g}, error {100*b["Cr_rel_err"]:.1f} %), '
              f'tau_steer = {b["tau_steer"]:.3f} s (sim {b["tau_true"]}).',
              f'FOPDT: K = {t["K"]:.2f} m/s per unit throttle, tau = {t["tau"]:.2f} s, dead time = {t["theta"]:.2f} s '
              f'(simulator linearized at v0: K = {t["K_linearized_sim"]:.2f}, tau = {t["tau_linearized_sim"]:.2f}).',
              f'Frequency response: magnitude RMS error {f(sid["steer_yaw"]["freq_mag_rms_err_db"], 2)} dB, phase RMS error '
              f'{f(sid["steer_yaw"]["freq_phase_rms_err_deg"], 2)} deg over {sid["steer_yaw"]["freq_points_in_band"]} '
              f'frequencies with coherence >= 0.9.', '']
    if ctl:
        s += ['## Control (results/control.json, results/control_runs.csv)', '',
              'xte = cross-track error of the true rear axle; EKF rows: worst of seeds 0-4 on haul_*, seed 0 elsewhere.', '',
              '| Controller | Feedback | Scenario | xte RMS (m) | xte max (m) | heading RMS (deg) | speed RMS (m/s) | xte max in outage (m) |',
              '|---|---|---|---|---|---|---|---|']
        for c in ('stanley', 'pure_pursuit', 'mpc'):
            for fb in ('ekf', 'truth'):
                for sc, x in ctl['summary'][c][fb].items():
                    s.append(f'| {c} | {fb} | {sc} | {f(x["xte_rms_max"])} | {f(x["xte_max"])} | '
                             f'{f(x["heading_rms_deg_mean"], 2)} | {f(x["speed_rms_max"])} | {f(x.get("xte_max_outage"))} |')
        m = ctl['summary']['mpc']['ekf']['haul_nominal']
        s += ['', f'MPC solve time (OSQP, haul_nominal): mean {f(m["mpc_solve_ms_mean"], 2)} ms, '
              f'p99 {f(m["mpc_solve_ms_p99"], 2)} ms.', '']
    if mg:
        s += ['## Stability margins (results/margins.json)', '',
              'Linearized lateral loop at 10 m/s on the identified model, 50 ms delay (Pade 2).', '',
              '| Controller | GM (dB) | PM (deg) | GM true plant (dB) | PM true plant (deg) |', '|---|---|---|---|---|']
        for c in ('stanley', 'pure_pursuit', 'mpc'):
            s.append(f'| {c} | {f(mg[c]["gm_db"], 1)} | {f(mg[c]["pm_deg"], 1)} | '
                     f'{f(mg[c + "_true_plant"]["gm_db"], 1)} | {f(mg[c + "_true_plant"]["pm_deg"], 1)} |')
        s += ['', 'Stanley gain sweep (analysis only): ' + ', '.join(
            f'k={x["k"]}: GM {x["gm_db"]:.1f} dB / PM {x["pm_deg"]:.1f} deg' for x in mg['stanley_gain_sweep']), '']
    if cpp and rt:
        s += ['## C++ port and runtime (results/cpp_vs_python.json, results/runtime.json)', '',
              f'Max |C++ - Python| over all states and samples: {cpp["max_abs_diff"]:.3g}.',
              f'Mean time per 100 Hz step: C++ EKF {rt["cpp_ekf_step_us_mean"]:.3f} us, Python EKF '
              f'{rt["python_ekf_step_us_mean"]:.1f} us, Python UKF {rt["python_ukf_step_us_mean"]:.1f} us '
              f'({rt["machine"]["cpu"]}; {rt["machine"]["note"]}).', '']
    if q and 'robot_localization_seed0' in q:
        s += ['## robot_localization (results/robot_localization_compare.json)', '',
              'See results/accuracy_qualification.md (seed 0 only).', '']
    s += ['## Tests (results/test_counts.json)', '', '```', json.dumps(tests, indent=1), '```', '']
    if mat:
        s += ['## Requirements (results/vnv/traceability_matrix.md)', '',
              f'{mat["requirements"]} requirements: {mat["pass"]} PASS, {mat["fail"]} FAIL, '
              f'{mat["not_tested"]} NOT TESTED.', '']
    s += ['## Machine', '', f'{platform.platform()} / Python {platform.python_version()}; '
          'WSL2 on a Ryzen 5 8645HS laptop with other simulation jobs running at the same time.', '']
    with open(os.path.join(R, 'summary.md'), 'w') as fh:
        fh.write('\n'.join(s) + '\n')
    print('\n'.join(s))


if __name__ == '__main__':
    main()
