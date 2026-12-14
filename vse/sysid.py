"""System identification from the chirp / PRBS / step experiment logs.

Steering -> yaw rate
  primary:  linear dynamic bicycle model with first-order steering actuator;
            unknowns Cf, Cr, tau_steer (m, Iz, lf, lr known from the vehicle
            spec sheet); output-error nonlinear least squares on measured
            yaw rate (gyro) and lateral acceleration (IMU), chirp = training,
            PRBS = held-out validation.
  compare:  kinematic bicycle (r = v delta / L, actuator lag fitted) and a
            black-box ARX(2,2) fitted by linear least squares (20 Hz).
  non-parametric: Welch cross-spectral estimate H = Pxy / Pxx with coherence.

Throttle -> speed
  first order plus dead time (FOPDT) on deviations from the operating point,
  dead time by grid search, K and tau by least squares on the simulated
  response; PRBS = training, steps = held-out validation.

Measured signals only: gyro and accelerometer biases are removed with the
mean of the 10 s straight lead-in; speed is the wheel-speed sensor (so its
scale error is part of the identified gain).
"""

import math

import numpy as np
from scipy import linalg, optimize, signal

from vse.vehicle import VehicleParams


def nrmse_fit(y, yhat):
    """NRMSE fit in percent: 100 (1 - ||y - yhat|| / ||y - mean(y)||)."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float(100.0 * (1.0 - np.linalg.norm(y - yhat) / np.linalg.norm(y - y.mean())))


def _fill(x):
    """Fill NaNs (sensor not sampled) by linear interpolation."""
    x = np.asarray(x, float).copy()
    i = np.arange(len(x))
    ok = np.isfinite(x)
    x[~ok] = np.interp(i[~ok], i[ok], x[ok])
    return x


def prepare_steer(log):
    dt = float(log['meta']['dt'])
    lead = float(log['meta']['lead'])
    t = log['t']
    k_lead = (t > 1.0) & (t < lead - 0.5)
    gyro, ay = log['imu'][:, 0], log['imu'][:, 2]
    r = gyro - gyro[k_lead].mean()
    a = ay - ay[k_lead].mean()
    v = _fill(log['odo_v'])
    k = t >= lead - 2.0
    return dict(dt=dt, u=log['cmd'][k, 1], r=r[k], ay=a[k], v=float(v[k].mean()))


# ---------------------------------------------------------------- bicycle model
def bicycle_ss(Cf, Cr, tau, vx, p: VehicleParams):
    """States [vy, r, delta], input delta_cmd, outputs [r, ay]."""
    a11 = -(Cf + Cr) / (p.m * vx)
    a12 = -(p.lf * Cf - p.lr * Cr) / (p.m * vx) - vx
    a21 = -(p.lf * Cf - p.lr * Cr) / (p.Iz * vx)
    a22 = -(p.lf ** 2 * Cf + p.lr ** 2 * Cr) / (p.Iz * vx)
    A = np.array([[a11, a12, Cf / p.m], [a21, a22, p.lf * Cf / p.Iz], [0, 0, -1 / tau]])
    B = np.array([[0.0], [0.0], [1 / tau]])
    C = np.array([[0, 1, 0], [a11, a12 + vx, Cf / p.m]])
    return A, B, C


def _dsim(A, B, C, u, dt):
    n = A.shape[0]
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = A * dt
    M[:n, n:] = B * dt
    E = linalg.expm(M)
    Ad, Bd = E[:n, :n], E[:n, n]
    x = np.zeros(n)
    Y = np.zeros((len(u), C.shape[0]))
    for k in range(len(u)):
        Y[k] = C @ x
        x = Ad @ x + Bd * u[k]
    return Y


def sim_bicycle(theta, d, p):
    Cf, Cr, tau = theta
    A, B, C = bicycle_ss(Cf, Cr, tau, d['v'], p)
    return _dsim(A, B, C, d['u'], d['dt'])


def fit_bicycle(train, p: VehicleParams = None):
    p = p or VehicleParams()
    sr, sa = np.std(train['r']), np.std(train['ay'])

    def res(th):
        Y = sim_bicycle((th[0] * 1e6, th[1] * 1e6, th[2]), train, p)
        return np.concatenate([(Y[:, 0] - train['r']) / sr, (Y[:, 1] - train['ay']) / sa])
    sol = optimize.least_squares(res, x0=[1.0, 1.0, 0.1], bounds=([0.05, 0.05, 0.01], [10, 10, 2.0]),
                                 x_scale=[1.0, 1.0, 0.1])
    Cf, Cr, tau = sol.x[0] * 1e6, sol.x[1] * 1e6, sol.x[2]
    return {'Cf': Cf, 'Cr': Cr, 'tau_steer': tau, 'cost': float(sol.cost)}


def fit_kinematic(train, L):
    def sim(tau, d):
        A = np.array([[-1 / tau]])
        B = np.array([[1 / tau]])
        C = np.array([[d['v'] / L]])
        return _dsim(A, B, C, d['u'], d['dt'])[:, 0]
    sol = optimize.least_squares(lambda th: sim(th[0], train) - train['r'], x0=[0.2],
                                 bounds=([0.01], [2.0]))
    return float(sol.x[0]), sim


def fit_arx(train, na=2, nb=2, q=5):
    """ARX(na, nb) with one-sample delay at dt*q, linear least squares."""
    u = train['u'][::q]
    y = train['r'][::q]
    n0 = max(na, nb)
    Phi = np.column_stack([-y[n0 - i - 1:len(y) - i - 1] for i in range(na)] +
                          [u[n0 - i - 1:len(u) - i - 1] for i in range(nb)])
    th, *_ = np.linalg.lstsq(Phi, y[n0:], rcond=None)
    return th, q


def sim_arx(th, q, d, na=2, nb=2):
    u = d['u'][::q]
    y = np.zeros(len(u))
    a, b = th[:na], th[na:]
    for k in range(max(na, nb), len(u)):
        y[k] = -sum(a[i] * y[k - i - 1] for i in range(na)) + sum(b[i] * u[k - i - 1] for i in range(nb))
    return y


# ---------------------------------------------------------------- frequency response
def freq_response(d, q=10, nperseg=512, noverlap=448):
    u = signal.decimate(d['u'], q)
    y = signal.decimate(d['r'], q)
    fs = 1.0 / (d['dt'] * q)
    f, Pxy = signal.csd(u, y, fs=fs, nperseg=nperseg, noverlap=noverlap)
    _, Pxx = signal.welch(u, fs=fs, nperseg=nperseg, noverlap=noverlap)
    _, coh = signal.coherence(u, y, fs=fs, nperseg=nperseg, noverlap=noverlap)
    return f, Pxy / Pxx, coh


def bicycle_freq(theta, v, f, p):
    A, B, C = bicycle_ss(*theta, v, p)
    out = []
    for fi in f:
        s = 2j * math.pi * fi
        out.append((C[0] @ np.linalg.solve(s * np.eye(3) - A, B))[0])
    return np.array(out)


# ---------------------------------------------------------------- throttle -> speed
def prepare_throttle(log, t_op=5.0):
    dt = float(log['meta']['dt'])
    v = _fill(log['odo_v'])
    u = log['cmd'][:, 0]
    k_op = log['t'] < t_op
    return dict(dt=dt, u=u, v=v, u0=float(u[0]), v0=float(v[k_op].mean()))


def sim_fopdt(K, tau, theta, d, u0=None, v0=None):
    u0 = d['u0'] if u0 is None else u0
    v0 = d['v0'] if v0 is None else v0
    dt = d['dt']
    nd = int(round(theta / dt))
    du = np.concatenate([np.zeros(nd), d['u'] - u0])[:len(d['u'])]
    a = math.exp(-dt / tau)
    y = signal.lfilter([0.0, (1 - a) * K], [1.0, -a], du)
    return v0 + y


def fit_fopdt(train):
    best = None
    for theta in np.arange(0.0, 1.55, 0.05):
        sol = optimize.least_squares(
            lambda th: sim_fopdt(th[0], th[1], theta, train) - train['v'],
            x0=[30.0, 20.0], bounds=([0.1, 0.1], [500.0, 500.0]))
        if best is None or sol.cost < best[0]:
            best = (sol.cost, sol.x[0], sol.x[1], theta)
    _, K, tau, theta = best
    return {'K': float(K), 'tau': float(tau), 'theta': float(theta),
            'u0': train['u0'], 'v0': train['v0']}


def understeer_gradient(Cf, Cr, p: VehicleParams):
    return p.m / p.L * (p.lr / Cf - p.lf / Cr)
