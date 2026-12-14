"""Closed-loop and open-loop simulation runs; everything is logged to .npz.

Closed loop (path scenarios): truth vehicle -> sensors -> EKF -> lateral +
longitudinal controllers (20 Hz). The controllers use either the EKF output
(feedback='ekf') or the true state (feedback='truth').

Open loop (system-identification scenarios): scripted steering / throttle
inputs (chirp, PRBS, steps) with an experiment speed loop where needed.
"""

import copy
import math
import os

import numpy as np

from vse import paths as P
from vse.control import lateral as lat
from vse.control.longitudinal import SpeedPID
from vse.estimators import EKF, model as em
from vse.logio import save_log
from vse.sensors import SensorConfig, SensorSuite
from vse.vehicle import Vehicle, VehicleParams, from_rear_axle, rear_axle

DT = 0.01
CTRL_EVERY = 5          # 20 Hz control
OUTAGES_HAUL = [(60.0, 80.0), (150.0, 180.0)]

PATH_SCENARIOS = {
    'figure8': dict(path=P.figure8, outages=[]),
    'lane_change': dict(path=P.lane_change, outages=[]),
    'haul_nominal': dict(path=P.haul_loop, outages=[]),
    'haul_outage': dict(path=P.haul_loop, outages=OUTAGES_HAUL),
}
SYSID_SCENARIOS = ('sysid_steer_chirp', 'sysid_steer_prbs', 'sysid_throttle_prbs',
                   'sysid_throttle_steps')

# Longitudinal model used before identification results exist (experiment driver
# only); the closed-loop runs load results/sysid.json instead.
DEFAULT_LONG_MODEL = {'K': 30.0, 'tau': 20.0, 'theta': 0.5, 'u0': 0.4, 'v0': 10.0}


def _initial_estimate(truth_x, seed, fp: em.FilterParams):
    rng = np.random.default_rng(seed + 100000)
    P0 = fp.P0()
    x0 = truth_x + rng.multivariate_normal(np.zeros(em.N_STATE), P0)
    x0[em.YAW] = em.wrap(x0[em.YAW])
    return x0, P0


def _truth_filter_state(veh, sens, k, p):
    xr, yr = rear_axle(veh.state, p)
    s = veh.s
    return np.array([xr, yr, s[2], s[3], sens.gyro_bias(k), sens.accel_bias(k), sens.odo_scale])


class _Logger:
    def __init__(self):
        self.rows = {}

    def add(self, **kw):
        for k, v in kw.items():
            self.rows.setdefault(k, []).append(v)

    def arrays(self):
        return {k: np.array(v) for k, v in self.rows.items()}


def run_closed_loop(scenario, controller='stanley', feedback='ekf', seed=0,
                    long_model=None, lat_model=None, t_max=400.0, log_path=None,
                    fparams=None, vparams=None):
    """Run one closed-loop path scenario. Returns the log dict.

    long_model: dict K, tau, theta, u0, v0 (identified throttle->speed model)
    lat_model:  dict K_us, tau_steer (from identified bicycle model)
    """
    sc = PATH_SCENARIOS[scenario]
    p = vparams or VehicleParams()
    fp = fparams or em.FilterParams()
    path_ctrl = sc['path']()
    path_eval = copy.deepcopy(path_ctrl)
    path_long = copy.deepcopy(path_ctrl)
    long_model = long_model or DEFAULT_LONG_MODEL
    lat_model = lat_model or {'K_us': 0.0, 'tau_steer': 0.25}
    n_max = int(t_max / DT) + 1
    sens = SensorSuite(SensorConfig(outages=list(sc['outages'])), n_max, seed)
    v0 = float(path_ctrl.v[0])
    st = from_rear_axle(path_ctrl.x[0], path_ctrl.y[0], float(path_ctrl.psi[0]), v0, p)
    u_init = long_model['u0'] + (v0 - long_model['v0']) / long_model['K']
    st.Fx = u_init * p.F_max
    veh = Vehicle(p, st, dt=DT)
    veh._u_buf = [u_init] * len(veh._u_buf)
    x0, P0 = _initial_estimate(_truth_filter_state(veh, sens, 0, p), seed, fp)
    ekf = EKF(x0, P0, fp)
    ctrl = lat.make(controller, p.L, K_us=lat_model['K_us'], tau=lat_model['tau_steer'])
    lon = SpeedPID.from_sysid(long_model)
    log = _Logger()
    u_cmd, d_cmd = u_init, 0.0
    ax_prev = 0.0
    for k in range(n_max):
        t = k * DT
        truth = _truth_filter_state(veh, sens, k, p)
        # --- measurements at t_k (state k) ---
        odo_v = np.nan
        if sens.odo_due(k):
            odo_v = sens.odo(k, veh.s[3], ax_prev)
            ekf.update_odo(odo_v)
        gz, mp_mag, nis, acc = (np.nan, np.nan), np.nan, np.nan, -1
        if sens.gnss_due(k):
            z, mp_mag = sens.gnss(k, truth[0], truth[1])
            gz = tuple(z)
            r = ekf.update_gnss(z)
            nis, acc = r['nis'], int(r['accepted'])
        # --- control (20 Hz) ---
        fb = truth if feedback == 'truth' else ekf.x
        i_e, s_e, xte, psi_p, kap, _ = path_eval.project(truth[0], truth[1])
        if k % CTRL_EVERY == 0:
            d_cmd = ctrl(path_ctrl, fb[0], fb[1], fb[2], fb[3])
            i_l, s_l, _, _, _, v_ref = path_long.project(fb[0], fb[1])
            j = min(i_l + 1, len(path_long.v) - 1)
            dvds = (path_long.v[j] - path_long.v[i_l]) / max(path_long.s[j] - path_long.s[i_l], 1e-6)
            a_ref = v_ref * dvds
            u_cmd = lon(fb[3], v_ref, a_ref, DT * CTRL_EVERY)
        v_ref_eval = float(path_eval.v[i_e])
        log.add(t=t, truth=truth, veh=veh.s.copy(), est=ekf.x.copy(),
                Pdiag=np.diag(ekf.P).copy(), odo_v=odo_v, gnss=gz, gnss_mp=mp_mag,
                gnss_nis=nis, gnss_acc=acc, cmd=(u_cmd, d_cmd), xte=xte,
                heading_err=float(P.wrap(truth[2] - psi_p)), v_ref=v_ref_eval, s=s_e)
        if s_e >= path_eval.length - 3.0:
            break
        # --- propagate truth and IMU over [t_k, t_k+1] ---
        r0 = veh.s[5]
        veh.step(u_cmd, d_cmd)
        ax_prev = veh.accel_body[0]
        wz, ax, ay = sens.imu(k, 0.5 * (r0 + veh.s[5]), veh.accel_body)
        log.rows.setdefault('imu', []).append((wz, ax, ay))
        ekf.predict(wz, ax, DT)
    out = log.arrays()
    n = len(out['t'])
    out['imu'] = out['imu'][:n] if len(out['imu']) >= n else np.vstack(
        [out['imu'], np.full((n - len(out['imu']), 3), np.nan)])
    out['meta'] = dict(kind='closed_loop', scenario=scenario, controller=controller,
                       feedback=feedback, seed=seed, dt=DT, outages=sc['outages'],
                       x0_est=x0.tolist(), P0=np.diag(P0).tolist(), path_length=path_eval.length,
                       mpc_solve_times=getattr(ctrl, 'solve_times', []))
    if log_path:
        save_log(log_path, out)
    return out


# ---------------------------------------------------------------------- sysID
def _prbs(rng, T, dt, amp, hold_min, hold_max):
    n = int(T / dt)
    u = np.zeros(n)
    i, sgn = 0, 1.0
    while i < n:
        h = int(rng.uniform(hold_min, hold_max) / dt)
        u[i:i + h] = sgn * amp
        sgn = -sgn
        i += h
    return u


def sysid_inputs(name, seed=0):
    """Scripted input sequences: returns (steer_cmd or None, throttle_cmd or None, T)."""
    rng = np.random.default_rng(seed + 500)
    lead = 10.0
    if name == 'sysid_steer_chirp':
        T = lead + 150.0
        t = np.arange(int(T / DT)) * DT
        tc = np.clip(t - lead, 0.0, None)
        f0, f1, Tc = 0.02, 1.0, 150.0
        beta = (f1 / f0) ** (1.0 / Tc)
        phase = 2 * math.pi * f0 * (beta ** tc - 1.0) / math.log(beta)
        steer = np.where(t >= lead, 0.03 * np.sin(phase), 0.0)
        return steer, None, T
    if name == 'sysid_steer_prbs':
        T = lead + 90.0
        n = int(T / DT)
        steer = np.zeros(n)
        steer[int(lead / DT):] = _prbs(rng, T - lead, DT, 0.03, 0.3, 2.0)[:n - int(lead / DT)]
        return steer, None, T
    if name == 'sysid_throttle_prbs':
        T = 400.0
        n = int(T / DT)
        thr = 0.415 + np.concatenate([np.zeros(int(lead / DT)),
                                      _prbs(rng, T - lead, DT, 0.04, 5.0, 40.0)])[:n]
        return None, thr, T
    if name == 'sysid_throttle_steps':
        T = 340.0
        t = np.arange(int(T / DT)) * DT
        thr = np.full_like(t, 0.415)
        for t0, du in ((20.0, 0.05), (100.0, -0.08), (180.0, 0.05), (260.0, -0.04)):
            thr[t >= t0] += du
        return None, thr, T
    raise KeyError(name)


def run_sysid(name, seed=0, log_path=None, vparams=None):
    """Open-loop identification experiment on a flat open area."""
    p = vparams or VehicleParams()
    steer, thr, T = sysid_inputs(name, seed)
    n = int(T / DT)
    sens = SensorSuite(SensorConfig(), n, seed)
    v0 = 10.0
    st = from_rear_axle(0.0, 0.0, 0.0, v0, p)
    u_hold = 0.415
    st.Fx = u_hold * p.F_max
    veh = Vehicle(p, st, dt=DT)
    veh._u_buf = [u_hold] * len(veh._u_buf)
    log = _Logger()
    integ = 0.0
    v_meas = v0
    ax_prev = 0.0
    for k in range(n):
        if sens.odo_due(k):
            v_meas = sens.odo(k, veh.s[3], ax_prev)
            odo_v = v_meas
        else:
            odo_v = np.nan
        if thr is None:        # experiment speed hold (PI on wheel speed)
            e = 10.0 - v_meas
            integ += 0.01 * e * DT
            u = u_hold + 0.15 * e + integ
        else:
            u = thr[k]
        d = steer[k] if steer is not None else 0.0
        truth = veh.s.copy()
        r0 = veh.s[5]
        veh.step(u, d)
        ax_prev = veh.accel_body[0]
        imu = sens.imu(k, 0.5 * (r0 + veh.s[5]), veh.accel_body)
        log.add(t=k * DT, veh=truth, cmd=(u, d), imu=imu, odo_v=odo_v,
                ay_true=veh.accel_body[1], r_true=0.5 * (r0 + veh.s[5]))
    out = log.arrays()
    out['meta'] = dict(kind='sysid', scenario=name, seed=seed, dt=DT, lead=10.0)
    if log_path:
        save_log(log_path, out)
    return out
