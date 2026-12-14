"""Simulated GNSS, IMU and wheel-speed sensors with seeded error processes.

All error sequences are drawn up front from one numpy Generator seeded with
`seed`, so a (scenario, seed) pair always gives the same measurements.

Timeline convention (also used by the estimators and the log files):
  index k of imu covers the interval [t_k, t_k+1]  (gyro = mean yaw rate,
  accel = mean body specific force over the step)
  index k of odo / gnss is a sample of the state at t_k
"""

from dataclasses import dataclass, field
import math
from typing import List, Tuple

import numpy as np

from vse.vehicle import G


@dataclass
class SensorConfig:
    dt: float = 0.01                 # s, IMU period (100 Hz)
    gnss_every: int = 10             # 10 Hz
    odo_every: int = 2               # 50 Hz
    # GNSS (antenna at the rear axle, local ENU metres)
    gnss_sigma: float = 0.40         # m, white noise per axis
    gnss_gm_sigma: float = 0.15      # m, Gauss-Markov (correlated) error per axis
    gnss_gm_tau: float = 30.0        # s
    multipath_rate: float = 0.008    # probability per epoch that a multipath event starts
    multipath_len: Tuple[int, int] = (1, 5)       # epochs
    multipath_mag: Tuple[float, float] = (4.0, 15.0)  # m
    # IMU (at the CG)
    gyro_sigma: float = 0.002        # rad/s per sample
    gyro_bias0_sigma: float = 0.005  # rad/s, turn-on bias
    gyro_bias_rw: float = 2.0e-5     # rad/s/sqrt(s)
    accel_sigma: float = 0.05        # m/s^2 per sample
    accel_bias0_sigma: float = 0.05  # m/s^2
    accel_bias_rw: float = 2.0e-4    # m/s^2/sqrt(s)
    # Wheel speed (rear axle)
    odo_sigma: float = 0.05          # m/s
    odo_scale_sigma: float = 0.02    # tire radius / calibration error (1 sigma)
    odo_slip_gain: float = 0.03      # longitudinal slip per g of acceleration
    outages: List[Tuple[float, float]] = field(default_factory=list)  # GNSS outages (t0, t1) s


class SensorSuite:
    def __init__(self, cfg: SensorConfig, n_steps: int, seed: int):
        self.cfg = cfg
        self.n = n_steps
        rng = np.random.default_rng(seed)
        dt = cfg.dt
        n = n_steps
        # Draw everything in a fixed order (do not reorder: changes all logs).
        self.gyro_noise = rng.normal(0.0, cfg.gyro_sigma, n)
        self.accel_noise = rng.normal(0.0, cfg.accel_sigma, (n, 2))
        bg0 = rng.normal(0.0, cfg.gyro_bias0_sigma)
        ba0 = rng.normal(0.0, cfg.accel_bias0_sigma)
        self.bg = bg0 + np.concatenate([[0.0], np.cumsum(
            rng.normal(0.0, cfg.gyro_bias_rw * math.sqrt(dt), n - 1))])
        self.ba = ba0 + np.concatenate([[0.0], np.cumsum(
            rng.normal(0.0, cfg.accel_bias_rw * math.sqrt(dt), n - 1))])
        self.ba_y = rng.normal(0.0, cfg.accel_bias0_sigma)
        self.odo_scale = 1.0 + rng.normal(0.0, cfg.odo_scale_sigma)
        self.odo_noise = rng.normal(0.0, cfg.odo_sigma, n)
        self.gnss_white = rng.normal(0.0, cfg.gnss_sigma, (n, 2))
        # Gauss-Markov error, propagated at the GNSS rate.
        ne = n // cfg.gnss_every + 1
        dtg = dt * cfg.gnss_every
        phi = math.exp(-dtg / cfg.gnss_gm_tau)
        qd = cfg.gnss_gm_sigma * math.sqrt(1.0 - phi * phi)
        gm = np.zeros((ne, 2))
        gm[0] = rng.normal(0.0, cfg.gnss_gm_sigma, 2)
        drive = rng.normal(0.0, qd, (ne, 2))
        for i in range(1, ne):
            gm[i] = phi * gm[i - 1] + drive[i]
        self.gnss_gm = gm
        # Multipath events (per GNSS epoch).
        mp = np.zeros((ne, 2))
        starts = rng.random(ne) < cfg.multipath_rate
        lens = rng.integers(cfg.multipath_len[0], cfg.multipath_len[1] + 1, ne)
        mags = rng.uniform(cfg.multipath_mag[0], cfg.multipath_mag[1], ne)
        angs = rng.uniform(-math.pi, math.pi, ne)
        for i in np.flatnonzero(starts):
            off = mags[i] * np.array([math.cos(angs[i]), math.sin(angs[i])])
            mp[i:i + lens[i]] = off
        self.multipath = mp

    # ------------------------------------------------------------------ truth
    def gyro_bias(self, k):
        return self.bg[k]

    def accel_bias(self, k):
        return self.ba[k]

    # ------------------------------------------------------------------ measure
    def imu(self, k, r_mean, accel_body):
        """IMU sample for interval k: (gyro_z, accel_x, accel_y)."""
        return (r_mean + self.bg[k] + self.gyro_noise[k],
                accel_body[0] + self.ba[k] + self.accel_noise[k, 0],
                accel_body[1] + self.ba_y + self.accel_noise[k, 1])

    def odo_due(self, k):
        return k % self.cfg.odo_every == 0

    def odo(self, k, vx, ax_long):
        slip = self.cfg.odo_slip_gain * ax_long / G
        return self.odo_scale * vx * (1.0 + slip) + self.odo_noise[k]

    def gnss_due(self, k):
        if k % self.cfg.gnss_every != 0:
            return False
        t = k * self.cfg.dt
        return not any(t0 <= t < t1 for t0, t1 in self.cfg.outages)

    def gnss(self, k, x_rear, y_rear):
        """GNSS fix at sample k: (x, y, multipath offset magnitude)."""
        e = k // self.cfg.gnss_every
        off = self.multipath[e]
        z = (np.array([x_rear, y_rear]) + self.gnss_white[k] + self.gnss_gm[e] + off)
        return z, float(np.hypot(*off))
