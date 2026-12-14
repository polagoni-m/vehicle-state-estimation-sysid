"""Extended Kalman filter: GNSS + IMU + wheel odometry (7 states, see model.py).

Predict with every IMU sample, update with wheel speed (50 Hz) and GNSS
(10 Hz). GNSS updates pass a NIS chi-square gate; after
`max_consecutive_rejects` rejections in a row the next fix is accepted anyway
so that the filter cannot lock itself out after drifting during an outage.
Covariance updates use the Joseph form.
"""

import numpy as np

from vse.estimators import model as m


class EKF:
    name = 'ekf'

    def __init__(self, x0, P0=None, params: m.FilterParams = None):
        self.p = params or m.FilterParams()
        self.x = np.array(x0, dtype=float)
        self.P = np.array(P0 if P0 is not None else self.p.P0(), dtype=float)
        self.consecutive_rejects = 0
        self._R_gnss = np.eye(2) * self.p.gnss_sigma ** 2
        self._Q_cache = {}

    def _Q(self, dt):
        Q = self._Q_cache.get(dt)
        if Q is None:
            Q = self._Q_cache[dt] = self.p.Q(dt)
        return Q

    def predict(self, wz, ax, dt):
        F = m.F_jacobian(self.x, dt)
        self.x = m.f(self.x, wz, ax, dt)
        self.P = F @ self.P @ F.T + self._Q(dt)

    def _update(self, y, H, R):
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T        # P H^T S^-1 (S symmetric)
        self.x = self.x + K @ y
        self.x[m.YAW] = m.wrap(self.x[m.YAW])
        IKH = np.eye(m.N_STATE) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T

    def update_odo(self, z):
        H = m.H_odo(self.x)
        y = np.array([z - m.h_odo(self.x)])
        R = np.array([[self.p.odo_sigma ** 2]])
        S = float((H @ self.P @ H.T + R)[0, 0])
        self._update(y, H, R)
        return {'nis': float(y[0] ** 2 / S)}

    def update_gnss(self, z):
        H = m.H_GNSS
        y = np.asarray(z, float) - self.x[:2]
        S = self.P[:2, :2] + self._R_gnss
        nis = float(y @ np.linalg.solve(S, y))
        forced = False
        if nis > self.p.gate:
            if self.consecutive_rejects < self.p.max_consecutive_rejects:
                self.consecutive_rejects += 1
                return {'nis': nis, 'accepted': False, 'forced': False}
            forced = True
        self.consecutive_rejects = 0
        self._update(y, H, self._R_gnss)
        return {'nis': nis, 'accepted': True, 'forced': forced}
