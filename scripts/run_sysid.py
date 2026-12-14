"""Run the identification experiments and fit the models -> results/sysid.json."""

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vse import LOG_DIR, RESULTS_DIR, sim, sysid  # noqa: E402
from vse.logio import load_log  # noqa: E402
from vse.vehicle import VehicleParams  # noqa: E402


def get_log(name, seed):
    path = os.path.join(LOG_DIR, 'sysid', f'{name}_s{seed}.npz')
    if not os.path.exists(path):
        sim.run_sysid(name, seed, log_path=path)
    return load_log(path)


def main():
    p = VehicleParams()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    # Different seeds for training and validation experiments (independent noise).
    chirp = sysid.prepare_steer(get_log('sysid_steer_chirp', 1))
    prbs = sysid.prepare_steer(get_log('sysid_steer_prbs', 2))
    thr_train = sysid.prepare_throttle(get_log('sysid_throttle_prbs', 3))
    thr_val = sysid.prepare_throttle(get_log('sysid_throttle_steps', 4))

    # --- steering -> yaw rate, physical bicycle model (primary)
    b = sysid.fit_bicycle(chirp, p)
    th = (b['Cf'], b['Cr'], b['tau_steer'])
    Ytr = sysid.sim_bicycle(th, chirp, p)
    Yva = sysid.sim_bicycle(th, prbs, p)
    bic = dict(b, Cf_true=p.Cf, Cr_true=p.Cr, tau_true=p.tau_steer,
               Cf_rel_err=abs(b['Cf'] - p.Cf) / p.Cf, Cr_rel_err=abs(b['Cr'] - p.Cr) / p.Cr,
               tau_rel_err=abs(b['tau_steer'] - p.tau_steer) / p.tau_steer,
               K_us=sysid.understeer_gradient(b['Cf'], b['Cr'], p),
               K_us_true=p.understeer_gradient(),
               fit_train_r_pct=sysid.nrmse_fit(chirp['r'], Ytr[:, 0]),
               fit_val_r_pct=sysid.nrmse_fit(prbs['r'], Yva[:, 0]),
               fit_train_ay_pct=sysid.nrmse_fit(chirp['ay'], Ytr[:, 1]),
               fit_val_ay_pct=sysid.nrmse_fit(prbs['ay'], Yva[:, 1]),
               v_train=chirp['v'], v_val=prbs['v'])
    bic['max_cornering_stiffness_rel_err'] = max(bic['Cf_rel_err'], bic['Cr_rel_err'])

    # --- comparison models
    tau_k, ksim = sysid.fit_kinematic(chirp, p.L)
    kin = {'tau_steer': tau_k,
           'fit_train_pct': sysid.nrmse_fit(chirp['r'], ksim(tau_k, chirp)),
           'fit_val_pct': sysid.nrmse_fit(prbs['r'], ksim(tau_k, prbs))}
    th_arx, q = sysid.fit_arx(chirp)
    arx = {'theta': th_arx.tolist(), 'dt': chirp['dt'] * q,
           'fit_train_pct': sysid.nrmse_fit(chirp['r'][::q], sysid.sim_arx(th_arx, q, chirp)),
           'fit_val_pct': sysid.nrmse_fit(prbs['r'][::q], sysid.sim_arx(th_arx, q, prbs))}

    # --- frequency response vs identified model
    f, H, coh = sysid.freq_response(chirp)
    G = sysid.bicycle_freq(th, chirp['v'], f, p)
    band = (f >= 0.02) & (f <= 1.0) & (coh >= 0.9)
    mag_err = 20 * np.log10(np.abs(H[band])) - 20 * np.log10(np.abs(G[band]))
    ph_err = np.degrees(np.angle(H[band] / G[band]))
    with open(os.path.join(RESULTS_DIR, 'sysid_freq_response.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['f_hz', 'H_mag_db', 'H_phase_deg', 'coherence', 'model_mag_db',
                    'model_phase_deg', 'in_band'])
        for i in range(len(f)):
            w.writerow([f'{f[i]:.5f}', f'{20*np.log10(abs(H[i])):.4f}',
                        f'{np.degrees(np.angle(H[i])):.3f}', f'{coh[i]:.4f}',
                        f'{20*np.log10(abs(G[i])):.4f}', f'{np.degrees(np.angle(G[i])):.3f}',
                        int(band[i])])

    steer_yaw = {'model': 'dynamic bicycle + 1st-order actuator (output-error LS)',
                 'fit_train_pct': bic['fit_train_r_pct'], 'fit_val_pct': bic['fit_val_r_pct'],
                 'freq_mag_rms_err_db': float(np.sqrt(np.mean(mag_err ** 2))),
                 'freq_phase_rms_err_deg': float(np.sqrt(np.mean(ph_err ** 2))),
                 'freq_points_in_band': int(band.sum()),
                 'freq_band_hz': [float(f[band].min()), float(f[band].max())] if band.any() else None}

    # --- throttle -> speed FOPDT
    fo = sysid.fit_fopdt(thr_train)
    v_tr = sysid.sim_fopdt(fo['K'], fo['tau'], fo['theta'], thr_train)
    v_va = sysid.sim_fopdt(fo['K'], fo['tau'], fo['theta'], thr_val, u0=fo['u0'],
                           v0=thr_val['v0'])
    # model-derived reference values (linearization of the simulator at v0, for comparison)
    v0 = fo['v0']
    dFdv = p.c1 + 2 * p.c2 * v0
    thr = dict(fo, fit_train_pct=sysid.nrmse_fit(thr_train['v'], v_tr),
               fit_val_pct=sysid.nrmse_fit(thr_val['v'], v_va),
               K_linearized_sim=p.F_max / dFdv, tau_linearized_sim=p.m / dFdv,
               delay_sim=p.delay_drive, drive_lag_sim=p.tau_drive)

    out = {'bicycle': bic, 'kinematic': kin, 'arx': arx, 'steer_yaw': steer_yaw,
           'throttle_speed': thr,
           'experiments': {'train_steer': 'sysid_steer_chirp seed 1',
                           'val_steer': 'sysid_steer_prbs seed 2',
                           'train_throttle': 'sysid_throttle_prbs seed 3',
                           'val_throttle': 'sysid_throttle_steps seed 4'}}
    with open(os.path.join(RESULTS_DIR, 'sysid.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    np.savez_compressed(os.path.join(LOG_DIR, 'sysid', 'fits.npz'), t_val=np.arange(len(prbs['r'])) * prbs['dt'],
                        r_val=prbs['r'], r_hat=Yva[:, 0], v_val=thr_val['v'], v_hat=v_va)
    print(json.dumps({'bicycle': {k: bic[k] for k in ('Cf', 'Cr', 'tau_steer', 'Cf_rel_err', 'Cr_rel_err',
                                                      'fit_train_r_pct', 'fit_val_r_pct')},
                      'kinematic': kin, 'arx_fit': [arx['fit_train_pct'], arx['fit_val_pct']],
                      'steer_yaw': steer_yaw,
                      'throttle': {k: thr[k] for k in ('K', 'tau', 'theta', 'fit_train_pct', 'fit_val_pct',
                                                       'K_linearized_sim', 'tau_linearized_sim')}},
                     indent=1))


if __name__ == '__main__':
    main()
