"""Shared process and measurement models of the GNSS + IMU + odometry filters.

State (rear-axle reference, local ENU):
    x = [px, py, psi, v, bg, ba, s]
    px, py  rear-axle position (m)
    psi     yaw (rad)
    v       longitudinal speed (m/s)
    bg      gyro z bias (rad/s)
    ba      longitudinal accelerometer bias (m/s^2)
    s       wheel-speed scale factor (-)

Process model (IMU-driven, discrete step dt, inputs wz, ax):
    px+  = px + v cos(psi) dt
    py+  = py + v sin(psi) dt
    psi+ = psi + (wz - bg) dt
    v+   = v + (ax - ba) dt
    bg+  = bg,  ba+ = ba,  s+ = s        (random walks via Q)

Measurements:
    GNSS      z = [px, py] + n,          R = sigma_gnss^2 I2
    odometry  z = s * v + n,             R = sigma_odo^2
"""

from dataclasses import dataclass
import math

import numpy as np

PX, PY, YAW, V, BG, BA, S = range(7)
N_STATE = 7
CHI2_2DOF_99 = 9.210340371976182   # scipy.stats.chi2.ppf(0.99, 2)


@dataclass
class FilterParams:
    gnss_sigma: float = 0.5          # m (sensor 0.40 white + 0.15 correlated, inflated)
    odo_sigma: float = 0.06          # m/s
    gyro_sigma: float = 0.002        # rad/s per IMU sample
    accel_sigma: float = 0.05        # m/s^2 per IMU sample
    q_pos: float = 0.01              # m^2/s, rear-axle side slip and model mismatch
    q_yaw: float = 1.0e-6            # rad^2/s
    q_v: float = 0.02                # (m/s)^2/s, unmodelled accel (v*r cross term, slip)
    bg_rw: float = 2.0e-5            # rad/s/sqrt(s)
    ba_rw: float = 2.0e-4            # m/s^2/sqrt(s)
    s_rw: float = 1.0e-5             # 1/sqrt(s)
    gate: float = CHI2_2DOF_99       # NIS gate for GNSS
    max_consecutive_rejects: int = 10  # accept anyway after this many rejections (1 s)
    p0_pos: float = 0.5
    p0_yaw: float = math.radians(2.0)
    p0_v: float = 0.2
    p0_bg: float = 0.005
    p0_ba: float = 0.05
    p0_s: float = 0.02

    def P0(self):
        return np.diag(np.array([self.p0_pos, self.p0_pos, self.p0_yaw, self.p0_v,
                                 self.p0_bg, self.p0_ba, self.p0_s]) ** 2)

    def Q(self, dt):
        return np.diag([self.q_pos * dt, self.q_pos * dt,
                        (self.gyro_sigma * dt) ** 2 + self.q_yaw * dt,
                        (self.accel_sigma * dt) ** 2 + self.q_v * dt,
                        self.bg_rw ** 2 * dt, self.ba_rw ** 2 * dt, self.s_rw ** 2 * dt])


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def f(x, wz, ax, dt):
    """Process model for one state vector."""
    px, py, psi, v, bg, ba, s = x
    return np.array([px + v * math.cos(psi) * dt,
                     py + v * math.sin(psi) * dt,
                     wrap(psi + (wz - bg) * dt),
                     v + (ax - ba) * dt,
                     bg, ba, s])


def f_batch(X, wz, ax, dt):
    """Process model for a (7, m) matrix of state columns (UKF sigma points)."""
    Y = X.copy()
    Y[PX] = X[PX] + X[V] * np.cos(X[YAW]) * dt
    Y[PY] = X[PY] + X[V] * np.sin(X[YAW]) * dt
    Y[YAW] = X[YAW] + (wz - X[BG]) * dt
    Y[V] = X[V] + (ax - X[BA]) * dt
    return Y


def F_jacobian(x, dt):
    """Jacobian of f with respect to the state."""
    psi, v = x[YAW], x[V]
    F = np.eye(N_STATE)
    F[PX, YAW] = -v * math.sin(psi) * dt
    F[PX, V] = math.cos(psi) * dt
    F[PY, YAW] = v * math.cos(psi) * dt
    F[PY, V] = math.sin(psi) * dt
    F[YAW, BG] = -dt
    F[V, BA] = -dt
    return F


H_GNSS = np.zeros((2, N_STATE))
H_GNSS[0, PX] = 1.0
H_GNSS[1, PY] = 1.0


def h_odo(x):
    return x[S] * x[V]


def H_odo(x):
    H = np.zeros((1, N_STATE))
    H[0, V] = x[S]
    H[0, S] = x[V]
    return H
